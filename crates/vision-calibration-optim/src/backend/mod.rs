//! Backend adapters that compile the IR into solver-specific problems.
//!
//! Backends are responsible for translating the IR into solver-native graphs,
//! applying manifolds and constraints, and returning a solved parameter map.

pub(crate) mod covariance;
#[cfg(test)]
mod covariance_tests;
mod factrs_backend;
mod kernels;
// Differentiates with tiny-solver's manifolds and dual numbers.
#[cfg(not(target_family = "wasm"))]
mod linearizer;
mod lm;
mod normal_equations;
#[cfg(test)]
mod parity_tests;
mod probe;
mod retraction;
mod s2;
// tiny-solver does not build for WebAssembly: the dependency is absent there.
#[cfg(not(target_family = "wasm"))]
mod tiny_solver_backend;
#[cfg(not(target_family = "wasm"))]
mod tiny_solver_manifolds;

use crate::Error;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use vision_calibration_core::RunControl;

use crate::ir::ProblemIR;

use factrs_backend::FactrsBackend;
#[cfg(not(target_family = "wasm"))]
use tiny_solver_backend::TinySolverBackend;

/// Which engine linearizes the problem.
///
/// Both run the same Levenberg–Marquardt loop over the same residual
/// kernels and reach the same minimizer; they differ in how they build the
/// Jacobian and how they fold in a robust loss.
///
/// A WebAssembly build has [`Factrs`](Self::Factrs) only, and it is the
/// default there; asking for [`TinySolver`](Self::TinySolver) in one is an
/// error, never a silent change of backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SolverBackend {
    /// `tiny-solver`: forward-mode dual numbers on the stack, each residual
    /// block differentiated in passes of eight directions (four for a
    /// residual of your own); a robust loss enters through the Triggs correction (second-order exact) where
    /// `ρ″ > 0`, and as iterative reweighting where `ρ″ ≤ 0`, as in Ceres.
    /// The default, except in a WebAssembly build, which does not have it.
    TinySolver,
    /// `factrs`: static-size forward-mode dual numbers; a robust loss enters
    /// through iterative reweighting (each block scaled by `√ρ′`).
    Factrs,
}

/// `TinySolver`; `Factrs` in a WebAssembly build, which has no other.
impl Default for SolverBackend {
    fn default() -> Self {
        if cfg!(target_family = "wasm") {
            Self::Factrs
        } else {
            Self::TinySolver
        }
    }
}

impl SolverBackend {
    /// Fails when this build does not have the backend. A config is checked
    /// with it before any work; every solve checks it too.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for [`TinySolver`](Self::TinySolver) in a
    /// WebAssembly build.
    #[doc(hidden)]
    pub fn ensure_available(self) -> Result<(), Error> {
        if cfg!(target_family = "wasm") && self == Self::TinySolver {
            return Err(Error::invalid_input(
                "the tiny-solver backend is not available in a WebAssembly build; \
                 factrs, the default there, is",
            ));
        }
        Ok(())
    }
}

/// Backend-agnostic solver options.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendSolveOptions {
    /// Linearization engine.
    #[serde(default)]
    pub backend: SolverBackend,
    /// Maximum number of iterations for the optimizer.
    pub max_iters: usize,
    /// Verbosity level (backend-specific).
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
            backend: SolverBackend::default(),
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

/// The error for a problem only tiny-solver solves: `why`, and what to do
/// about it in this build.
pub(crate) fn needs_tiny_solver(why: &str) -> Error {
    if cfg!(target_family = "wasm") {
        Error::invalid_input(format!(
            "{why}; it needs the tiny-solver backend, which a WebAssembly build does not have"
        ))
    } else {
        Error::invalid_input(format!("{why}; use the tiny-solver backend"))
    }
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

/// Summary of backend solve outcome.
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

/// Solver output from a backend.
///
/// The `params` map uses the IR parameter block names.
#[derive(Debug, Clone)]
pub(crate) struct BackendSolution {
    /// Optimized parameter vectors keyed by block name.
    pub params: HashMap<String, DVector<f64>>,
    /// Final robustified cost if supported by the backend.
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

/// A backend's [`lm::LinearizationEngine`], with what the shared solve
/// ([`solve_on`]) needs beyond the LM loop.
trait SolveEngine: lm::LinearizationEngine {
    /// The backend's name, for the error message.
    const NAME: &'static str;

    /// The IR parameter blocks at `x`.
    fn read_back(&self, ir: &ProblemIR, x: &Self::State) -> HashMap<String, DVector<f64>>;

    /// The engine's own linearization at `x`, with each IR block's columns,
    /// for an engine whose problem has no robust loss; `None` when every
    /// coordinate is fixed.
    fn raw_at(&self, ir: &ProblemIR, x: &Self::State) -> Option<covariance::RawLinearization>;

    /// The loss-free linearization of `ir` at `params`, from a fresh compile
    /// on this backend; `None` when every coordinate is fixed.
    fn raw_linearization(
        ir: &ProblemIR,
        params: &HashMap<String, DVector<f64>>,
    ) -> Result<Option<covariance::RawLinearization>, Error>;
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

/// Solve `ir` on `engine` from `x0` with the shared LM and read the solution
/// back; with `linearize`, also linearize there for a covariance, which
/// fails when the problem is not differentiable at the solution.
fn solve_on<E: SolveEngine>(
    ir: &ProblemIR,
    engine: &E,
    x0: E::State,
    opts: &BackendSolveOptions,
    linearize: bool,
) -> Result<DeferredSolution, Error> {
    let lm::LmSolution {
        state,
        cost,
        num_iters,
        termination,
    } = lm::levenberg_marquardt(engine, x0, opts).map_err(|failure| match failure {
        lm::LmFailure::NonFiniteCost => Error::numerical(format!(
            "{}: the cost at the initial parameters is not finite",
            E::NAME
        )),
        lm::LmFailure::NonFiniteLinearization { iteration } => Error::numerical(format!(
            "{}: a residual or its Jacobian is not finite at the parameters of iteration \
             {iteration}; a residual is not differentiable there",
            E::NAME
        )),
        lm::LmFailure::Failed => Error::numerical(format!(
            "{}: the normal equations cannot be allocated",
            E::NAME
        )),
        lm::LmFailure::Cancelled => Error::Cancelled,
    })?;

    let params = engine.read_back(ir, &state);
    let linearization = if linearize {
        // Without a robust loss the solve's own linearization is the raw one.
        let raw = if ir.has_robust_loss() {
            E::raw_linearization(ir, &params)?
        } else {
            engine.raw_at(ir, &state)
        };
        if let Some(raw) = &raw
            && !raw
                .residual
                .col(0)
                .iter()
                .chain(raw.jacobian.val())
                .all(|v| v.is_finite())
        {
            return Err(Error::numerical(format!(
                "{}: a residual or its Jacobian is not finite at the solution; a residual is \
                 not differentiable there",
                E::NAME
            )));
        }
        AtSolution::Linearized(raw)
    } else {
        AtSolution::Skipped
    };
    Ok(DeferredSolution {
        params,
        solve_report: SolveReport {
            final_cost: 0.5 * cost,
            num_iters,
            termination: Some(termination),
        },
        linearization,
    })
}

/// The loss-free residual and Jacobian of `ir` at `params`, with each IR
/// block's columns; `None` when every coordinate is fixed. The tiny-solver
/// engine linearizes every factor kind, whichever backend solved; a
/// WebAssembly build has the factrs engine, which linearizes all it solves.
pub(crate) fn raw_linearization(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
) -> Result<Option<covariance::RawLinearization>, Error> {
    #[cfg(not(target_family = "wasm"))]
    return TinySolverBackend.raw_linearization(ir, params);
    #[cfg(target_family = "wasm")]
    return factrs_backend::raw_linearization(ir, params);
}

/// The loss-free residuals of `ir` at `params` moved by tangent steps, a
/// step given per [`covariance::Coordinate`]; the same whichever backend
/// solved.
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

/// Solve `ir` from `initial` with the backend `opts.backend` selects.
///
/// This is the backend-agnostic entry point every problem uses.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for an IR the backend cannot compile and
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
    opts.backend.ensure_available()?;
    match opts.backend {
        #[cfg(not(target_family = "wasm"))]
        SolverBackend::TinySolver => TinySolverBackend.solve_with(ir, initial, opts, linearize),
        #[cfg(target_family = "wasm")]
        SolverBackend::TinySolver => unreachable!("ensure_available rejects it"),
        SolverBackend::Factrs => FactrsBackend.solve_with(ir, initial, opts, linearize),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The WebAssembly test checks the other half: factrs alone, tiny-solver
    /// refused.
    #[test]
    fn a_native_build_has_both_backends_and_defaults_to_tiny_solver() {
        assert_eq!(SolverBackend::default(), SolverBackend::TinySolver);
        for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
            backend.ensure_available().unwrap();
        }
    }

    #[test]
    fn options_json_round_trips() {
        let opts = BackendSolveOptions {
            backend: SolverBackend::Factrs,
            max_iters: 7,
            ..BackendSolveOptions::default()
        };
        let json = serde_json::to_string(&opts).unwrap();
        let back: BackendSolveOptions = serde_json::from_str(&json).unwrap();
        assert_eq!(back.backend, SolverBackend::Factrs);
        assert_eq!(back.max_iters, 7);
        assert_eq!(back.min_rel_decrease, opts.min_rel_decrease);
    }

    #[test]
    fn options_json_with_a_linear_solver_still_loads() {
        let json = r#"{"max_iters": 5, "verbosity": 0, "linear_solver": "SparseQR",
            "min_abs_decrease": null, "min_rel_decrease": null, "min_error": null}"#;
        let opts: BackendSolveOptions = serde_json::from_str(json).unwrap();
        assert_eq!(opts.max_iters, 5);
        assert_eq!(opts.backend, SolverBackend::TinySolver);
    }
}
