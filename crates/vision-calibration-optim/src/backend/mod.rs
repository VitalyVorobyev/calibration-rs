//! The solver of an IR: the evaluation of its residuals and Jacobians
//! ([`linearizer`]), the Levenberg–Marquardt loop over them ([`lm`]) and the
//! covariance at the solution ([`covariance`]).

pub(crate) mod covariance;
#[cfg(test)]
mod covariance_tests;
#[cfg(test)]
mod factor_fixtures;
mod kernels;
pub(crate) mod linearizer;
pub(crate) mod lm;
mod normal_equations;
mod probe;
mod retraction;
mod s2;

use crate::Error;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use vision_calibration_core::RunControl;

use crate::ir::ProblemIR;
use linearizer::Linearizer;

/// What a solve runs with.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendSolveOptions {
    /// Maximum number of iterations for the optimizer.
    pub max_iters: usize,
    /// Verbosity level.
    pub verbosity: usize,
    /// Stop once the Gauss–Newton step left to the minimum of the local
    /// model is at most this many of the solution's standard deviations
    /// (Mahalanobis length under `σ̂² = Σρ / (m − n)`, so the same bound
    /// holds for every parameter), [`SolveTermination::SigmaStep`]. `0`
    /// turns the rule off. Default `0.01`: a stop's distance from the
    /// minimum is then a hundredth of the noise it is reported with.
    #[serde(default = "default_sigma_tolerance")]
    pub sigma_tolerance: f64,
    /// Stop when an accepted step lowers the cost by less than this,
    /// [`SolveTermination::MinAbsDecrease`]; `None` (the default) turns the
    /// rule off. The cost is in the residuals' squared units, so the rule
    /// has no scale of its own: it is for tests that set one.
    pub min_abs_decrease: Option<f64>,
    /// Stop when an accepted step lowers the cost by less than this
    /// fraction of it, [`SolveTermination::MinRelDecrease`]; `None` (the
    /// default) turns the rule off. A fraction of the cost is
    /// `(m − n)·fraction` standard deviations squared, so the rule loosens
    /// as residuals are added.
    pub min_rel_decrease: Option<f64>,
    /// Stop when the cost falls below this, [`SolveTermination::MinError`]:
    /// an exact fit.
    pub min_error: Option<f64>,
    /// Progress reports and cancellation: polled before every iteration,
    /// told each finished one. Not configuration, so never serialized.
    #[serde(skip)]
    pub control: RunControl,
}

impl Default for BackendSolveOptions {
    fn default() -> Self {
        Self {
            max_iters: 100,
            verbosity: 0,
            sigma_tolerance: default_sigma_tolerance(),
            min_abs_decrease: None,
            min_rel_decrease: None,
            min_error: Some(1e-10),
            control: RunControl::default(),
        }
    }
}

fn default_sigma_tolerance() -> f64 {
    lm::DEFAULT_SIGMA_TOLERANCE
}

/// Why a Levenberg–Marquardt solve stopped.
///
/// Every reason but [`MaxIters`](Self::MaxIters) and
/// [`StalledStep`](Self::StalledStep) counts as convergence for
/// [`is_converged`](Self::is_converged), and only then is the solution's
/// covariance computed. [`NoAcceptedStep`](Self::NoAcceptedStep) keeps the
/// last accepted state and does not by itself certify stationarity. A
/// cancelled solve, or one whose cost is not finite, returns an error
/// instead of a solution. The cost the thresholds are compared with is the robust
/// objective `Σᵢ ρᵢ(‖rᵢ‖²)`, twice the report's
/// [`final_cost`](SolveReport::final_cost).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SolveTermination {
    /// The step became negligible next to the parameters,
    /// `‖dx‖ ≤ 10⁻⁸ (‖x‖ + 10⁻⁸)`: it can no longer change them.
    RelativeStep,
    /// The cost fell below its floor, `min_error` (10⁻¹⁰).
    MinError,
    /// An accepted step lowered the cost by less than `min_abs_decrease`.
    /// Off by default.
    MinAbsDecrease,
    /// An accepted step lowered the cost by less than `min_rel_decrease`
    /// of the cost before it. Off by default.
    MinRelDecrease,
    /// None of the 32 damping attempts produced an acceptable LM update.
    /// The solver retains its last accepted state (or the initial state if
    /// none was accepted). This can happen at a minimum to working precision,
    /// at a parameter bound, or when candidate steps fail the numerical or
    /// cost-decrease checks. Callers who require positive evidence of
    /// convergence can distinguish this outcome from the tolerance stops.
    NoAcceptedStep,
    /// The iteration budget, `max_iters`, ran out before a stopping rule
    /// was met; the solution has no covariance.
    MaxIters,
    /// Every parameter is fixed: no iteration ran.
    AllParametersFixed,
    /// The solution is within a hundredth of its standard deviation of the
    /// minimum: the Gauss–Newton step left to it, in the Mahalanobis norm
    /// of the solution's covariance, is at most `0.01`, and so is the
    /// change it would make to any one parameter in units of that
    /// parameter's σ. The step is taken when it lowers the cost.
    SigmaStep,
    /// An accepted step moved the solution by less than a thousandth of its
    /// standard deviation while the step to the minimum was still longer
    /// than a hundredth: progress has stalled, along a long curved valley
    /// of a weakly determined parameter, or because the damping held the
    /// step short. Not convergence: the solution has no covariance, as for
    /// [`MaxIters`](Self::MaxIters).
    StalledStep,
}

impl SolveTermination {
    /// Whether the solve stopped on a convergence rule: every reason but
    /// [`MaxIters`](Self::MaxIters) and [`StalledStep`](Self::StalledStep)
    /// (see [`NoAcceptedStep`](Self::NoAcceptedStep) for what that stop
    /// does not certify).
    /// The covariance of a solution is computed only then.
    pub fn is_converged(self) -> bool {
        !matches!(self, Self::MaxIters | Self::StalledStep)
    }
}

/// Summary of a solve's outcome.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct SolveReport {
    /// The objective at the solution: `½ Σᵢ ρᵢ(‖rᵢ‖²)` over the residual
    /// blocks, where `ρᵢ` is the block's robust loss (`ρ(s) = s` without
    /// one) — so `½‖r‖²` for a plain least-squares problem.
    pub final_cost: f64,
    /// Number of outer solver iterations executed.
    #[serde(default)]
    pub num_iters: usize,
    /// Why the solve stopped. `None` when that is unknown: a report written
    /// before the reason was recorded, or one that no solve produced (a
    /// result taken from a scored initial guess).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination: Option<SolveTermination>,
}
impl SolveReport {
    /// A [`SolveReport`] with the given fields and no
    /// [`termination`](Self::termination).
    pub fn new(final_cost: f64, num_iters: usize) -> Self {
        Self {
            final_cost,
            num_iters,
            termination: None,
        }
    }
}

/// A solved IR.
///
/// The `params` map uses the IR parameter block names.
#[derive(Debug, Clone)]
pub(crate) struct BackendSolution {
    /// Optimized parameter vectors keyed by block name.
    pub params: HashMap<String, DVector<f64>>,
    /// The solve's report.
    pub solve_report: SolveReport,
    /// Noise level of each residual family at the solution, whether or
    /// not the covariance is available.
    pub noise: Vec<covariance::FamilyNoise>,
    /// Covariance of the free parameters at the solution.
    pub uncertainty: covariance::ParamUncertainty,
    /// For a solve stopped by its iteration budget, the first-order
    /// covariance at its last iterate: not an uncertainty (the iterate is
    /// not a minimum) but what the normal equations there say about which
    /// parameters the data separates. `None` otherwise, or when it cannot be
    /// formed.
    pub last_iterate: Option<Box<covariance::CovarianceEstimate>>,
}

/// A finished solve whose covariance is still to be computed, if at all
/// ([`solve_deferred`]).
pub(crate) struct DeferredSolution {
    /// Optimized parameter vectors keyed by block name.
    pub params: HashMap<String, DVector<f64>>,
    /// The solve's report.
    pub solve_report: SolveReport,
    linearization: AtSolution,
}

/// The loss-free linearization at a solution, all a covariance needs of it.
enum AtSolution {
    /// Not evaluated: the solve's covariance is never wanted.
    Skipped,
    /// Evaluated and finite; `None` when every coordinate is fixed.
    Linearized(Option<covariance::RawLinearization>),
}

impl DeferredSolution {
    /// The solution of `ir` with its noise levels and covariance, the
    /// second-order prediction only when `second_order` says so; without
    /// either when the solution was not linearized.
    pub(crate) fn finish(self, ir: &ProblemIR, second_order: bool) -> BackendSolution {
        let Self {
            params,
            solve_report,
            linearization,
        } = self;
        let AtSolution::Linearized(raw) = linearization else {
            return BackendSolution {
                noise: Vec::new(),
                uncertainty: covariance::ParamUncertainty::Unavailable(
                    covariance::UnavailableReason::NotComputed,
                ),
                last_iterate: None,
                params,
                solve_report,
            };
        };
        let converged = solve_report
            .termination
            .is_some_and(SolveTermination::is_converged);
        let noise = covariance::noise(ir, raw.as_ref());
        let (uncertainty, last_iterate) = if converged {
            let uncertainty = covariance::estimate(ir, &params, raw, true, second_order);
            (uncertainty, None)
        } else {
            // The same estimate at the last iterate, kept apart: a diagnostic of
            // conditioning for a solve that did not reach its minimum.
            let at_last = match covariance::estimate(ir, &params, raw, true, false) {
                covariance::ParamUncertainty::Available(estimate) => Some(estimate),
                covariance::ParamUncertainty::Unavailable(_) => None,
            };
            (
                covariance::ParamUncertainty::Unavailable(
                    covariance::UnavailableReason::NotConverged,
                ),
                at_last,
            )
        };
        BackendSolution {
            noise,
            uncertainty,
            last_iterate,
            params,
            solve_report,
        }
    }

    /// This solution without its linearization: [`Self::finish`] then
    /// computes no covariance.
    pub(crate) fn without_covariance(self) -> Self {
        Self {
            linearization: AtSolution::Skipped,
            ..self
        }
    }
}

/// The loss-free residual and Jacobian of `ir` at `params`, with each IR
/// block's columns; `None` when every coordinate is fixed.
pub(crate) fn raw_linearization(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
) -> Result<Option<covariance::RawLinearization>, Error> {
    let engine = Linearizer::new(ir, params)?;
    Ok(engine.raw(&engine.values(params)))
}

/// The loss-free residuals of `ir` at `params` moved by tangent steps, a
/// step given per [`covariance::Coordinate`].
pub(crate) fn residual_probe<'ir>(
    ir: &'ir ProblemIR,
    params: &'ir HashMap<String, DVector<f64>>,
) -> Result<probe::ResidualProbe<'ir>, Error> {
    probe::ResidualProbe::new(ir, params)
}

/// [`solve`] without the covariance's second-order prediction, for a solve
/// whose covariance only steers the next one; [`add_second_order`] adds it
/// to the one kept.
pub(crate) fn solve_first_order(
    ir: &ProblemIR,
    initial: &HashMap<String, DVector<f64>>,
    opts: &BackendSolveOptions,
) -> Result<BackendSolution, Error> {
    Ok(solve_deferred(ir, initial, opts, true)?.finish(ir, false))
}

/// [`solve`] skipping linearization and covariance completely, for intermediate
/// warm-start stages whose uncertainty is discarded.
pub(crate) fn solve_without_covariance(
    ir: &ProblemIR,
    initial: &HashMap<String, DVector<f64>>,
    opts: &BackendSolveOptions,
) -> Result<BackendSolution, Error> {
    Ok(solve_deferred(ir, initial, opts, false)?.finish(ir, false))
}

/// Adds the second-order prediction to a [`solve_first_order`] solution of
/// `ir`, from a fresh loss-free linearization at its parameters; the
/// covariance itself is kept as solved.
pub(crate) fn add_second_order(
    ir: &ProblemIR,
    solution: &mut BackendSolution,
) -> Result<(), Error> {
    let covariance::ParamUncertainty::Available(estimate) = &mut solution.uncertainty else {
        return Ok(());
    };
    let raw = raw_linearization(ir, &solution.params)?;
    if let covariance::ParamUncertainty::Available(full) =
        covariance::estimate(ir, &solution.params, raw, true, true)
    {
        estimate.second_order = full.second_order;
    }
    Ok(())
}

/// Solve `ir` from `initial`: the entry point every problem uses.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for an invalid IR or initial value and
/// [`Error::Numerical`] if the solve fails.
pub(crate) fn solve(
    ir: &ProblemIR,
    initial: &HashMap<String, DVector<f64>>,
    opts: &BackendSolveOptions,
) -> Result<BackendSolution, Error> {
    Ok(solve_deferred(ir, initial, opts, true)?.finish(ir, true))
}

/// [`solve`] leaving the covariance to [`DeferredSolution::finish`], for a
/// solve that may be discarded or whose covariance nothing reads.
///
/// With `linearize` it fails exactly where [`solve`] does. Without, there is
/// no covariance to finish, and the problem is not checked to be
/// differentiable at the solution.
pub(crate) fn solve_deferred(
    ir: &ProblemIR,
    initial: &HashMap<String, DVector<f64>>,
    opts: &BackendSolveOptions,
    linearize: bool,
) -> Result<DeferredSolution, Error> {
    let engine = Linearizer::new(ir, initial)?;
    let lm::LmSolution {
        state,
        cost,
        num_iters,
        termination,
    } = lm::levenberg_marquardt(&engine, engine.values(initial), opts).map_err(|failure| {
        match failure {
            lm::LmFailure::NonFiniteCost => {
                Error::numerical("the cost at the initial parameters is not finite")
            }
            lm::LmFailure::NonFiniteLinearization { iteration } => Error::numerical(format!(
                "a residual or its Jacobian is not finite at the parameters of iteration \
                 {iteration}; a residual is not differentiable there"
            )),
            lm::LmFailure::Failed => Error::numerical("the normal equations cannot be allocated"),
            lm::LmFailure::Cancelled => Error::Cancelled,
        }
    })?;

    let linearization = if linearize {
        let raw = engine.raw(&state);
        if let Some(raw) = &raw
            && !raw
                .residual
                .col(0)
                .iter()
                .chain(raw.jacobian.val())
                .all(|v| v.is_finite())
        {
            return Err(Error::numerical(
                "a residual or its Jacobian is not finite at the solution; a residual is not \
                 differentiable there",
            ));
        }
        AtSolution::Linearized(raw)
    } else {
        AtSolution::Skipped
    };
    Ok(DeferredSolution {
        params: engine.read_back(&state),
        solve_report: SolveReport {
            final_cost: 0.5 * cost,
            num_iters,
            termination: Some(termination),
        },
        linearization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_json_round_trips() {
        let opts = BackendSolveOptions {
            max_iters: 7,
            ..BackendSolveOptions::default()
        };
        let json = serde_json::to_string(&opts).unwrap();
        let back: BackendSolveOptions = serde_json::from_str(&json).unwrap();
        assert_eq!(back.max_iters, 7);
        assert_eq!(back.min_rel_decrease, opts.min_rel_decrease);
    }

    #[test]
    fn options_json_with_a_linear_solver_still_loads() {
        let json = r#"{"max_iters": 5, "verbosity": 0, "linear_solver": "SparseQR",
            "min_abs_decrease": null, "min_rel_decrease": null, "min_error": null}"#;
        let opts: BackendSolveOptions = serde_json::from_str(json).unwrap();
        assert_eq!(opts.max_iters, 5);
    }
}
