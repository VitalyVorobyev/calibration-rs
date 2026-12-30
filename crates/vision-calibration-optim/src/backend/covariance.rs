//! The covariance of a solve's free parameters at its optimum.
//!
//! A backend supplies a [`RawLinearization`]: the residual and Jacobian of the
//! IR with every robust loss removed, at the solution, and the Jacobian
//! column of each IR block coordinate. From there [`estimate`] works on IR
//! terms alone, so both backends report the same covariance.
//!
//! The estimate is Huber's asymptotic covariance of an M-estimator, pooled
//! per residual family `f` (reprojection, laser plane, laser line, or a
//! family of residuals defined outside the library):
//!
//! ```text
//! Σ = H⁻¹ G H⁻¹,   H = Σ_f κ_f A_f + A_p,   G = Σ_f s_f A_f + B_p
//! A_f = Σ_{i∈f} JᵢᵀJᵢ,   A_p = Σ_priors JᵢᵀJᵢ,   B_p = Σ_priors σᵢ² JᵢᵀJᵢ
//! κ_f = E_f[ψ′],   s_f = E_f[ψ²] · m_obs / (m − n)
//! ```
//!
//! with `ψ = ρ′ r` the residual's influence and `ψ′ = tr(ρ′ I + 2ρ″ r rᵀ)`
//! its derivative, both averaged over the family's scalar residuals. `H` is
//! the curvature of the objective the solver minimized and `G` the scatter
//! of its gradient, so the sandwich holds for the weights the solve used,
//! with priors as known information. `σᵢ` is a prior's residual standard
//! deviation: 1 for a prior in its own unit or a whitened residual of known
//! noise, the pixel noise for a robot-pose prior weighed against the
//! reprojection residuals. `m` counts every scalar residual and `m_obs` the
//! observations' (the families'): a prior holds the coordinates it is over,
//! so its rows and those coordinates leave the observations their `m − n`
//! degrees of freedom. With one family and no priors it is
//! `σ_f² A_f⁻¹`, `σ_f² = s_f / κ_f²`, and without a robust loss the classical
//! `Σ‖r‖² / (m − n) · (JᵀJ)⁻¹`. With a loss, the outliers' bounded influence
//! enters as it scatters the estimate: the IRLS form `σ̂² (JᵀWJ)⁻¹`
//! overstates `σ` about twofold under Huber with 5 % outliers, and a
//! per-residual sandwich, though calibrated in `σ`, is too noisy run to run.
//! `H` is normalized to a unit diagonal and factored with the sparse
//! Cholesky plan; a singular or near-singular `H` is diagnosed with a dense
//! eigendecomposition and reported, not inverted.
//!
//! Reprojection residuals whitened by stated point covariances
//! ([`crate::ir::ReprojSqrtInfo::Whitened`]) are one family with unit
//! covariance up to a common factor: nothing above changes, and the family's
//! `σ` is that factor, the dimensionless `σ̂₀` ([`FamilyNoise::whitened`]).
//!
//! Coordinates are those of the IR blocks: a Euclidean block's components,
//! the right-perturbation tangent `[δθ, δt]` of an SE3 block, and the ambient
//! components of an S² unit vector (its tangent covariance mapped through the
//! tangent basis).

use std::collections::HashMap;

use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, SparseColMatRef};
use nalgebra::{DMatrix, DVector, SymmetricEigen, Vector3};

use crate::Error;
use crate::backend::normal_equations::NormalEquations;
use crate::backend::s2;
use crate::ir::{CustomNoise, FactorKind, ManifoldKind, ProblemIR, ReprojSqrtInfo};
use rayon::prelude::*;
use vision_calibration_core::stats::chi_square_quantile;
use vision_calibration_core::{ParameterGroup, ResidualKind};

/// `H` is rank-deficient when its unit-diagonal form has an eigenvalue below
/// this fraction of the largest.
const RANK_TOLERANCE: f64 = 1e-12;
/// A null vector's coordinates of at least this fraction of its largest
/// component are reported as unobservable.
const NULL_VECTOR_SHARE: f64 = 0.1;
/// `σ̂ = MAD_TO_SIGMA · median |rᵢⱼ|`: the median absolute residual of a
/// zero-mean Gaussian is `0.6745 σ`.
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;
/// Fewest views [`view_scatter`] is estimated from: below it the scatter of
/// per-view scores is too noisy to rescale a covariance by.
pub(crate) const MIN_VIEWS: usize = 6;
/// The covariance is scaled by the view scatter only when that exceeds its
/// distribution under the noise model at this standard-normal quantile
/// (1.96: a 2.5 % chance of scaling data that fit the model).
const SCATTER_SIGNIFICANCE: f64 = 1.96;
/// A view's whitened leverage within this of 1 marks a direction only that
/// view observes: leaving it out has no finite step, so the view keeps its
/// first-order term there.
const LEVERAGE_TOLERANCE: f64 = 1e-9;
/// Bound tolerance relative to `max(1, |bound|)`.
const BOUND_TOLERANCE: f64 = 1e-10;

/// The residual and Jacobian of a loss-free IR at the solution.
pub(crate) struct RawLinearization {
    /// Residuals, IR residual blocks in order, each block's rows consecutive.
    pub residual: Mat<f64>,
    /// Jacobian over the backend's columns.
    pub jacobian: SparseColMat<usize, f64>,
    /// Per IR parameter block (by id), the Jacobian column of each tangent
    /// coordinate; `None` where the coordinate is fixed.
    pub columns: Vec<Vec<Option<usize>>>,
}

/// How a factor's noise enters: the residual family (one noise level each)
/// it is pooled into, or, for known information such as a prior, the
/// standard deviation of each of its scalar residuals.
fn noise_role(factor: &FactorKind) -> Result<&ResidualKind, f64> {
    match factor {
        FactorKind::ReprojPoint { sqrt_info, .. }
        | FactorKind::ReprojFreePoint { sqrt_info, .. } => match sqrt_info {
            ReprojSqrtInfo::Stated { .. } => Err(1.0),
            _ => Ok(&ResidualKind::Reprojection),
        },
        FactorKind::LaserPointToPlane { .. } => Ok(&ResidualKind::LaserPlane),
        FactorKind::LaserLineDistance { .. } => Ok(&ResidualKind::LaserLine),
        FactorKind::Se3TangentPrior { residual_sigma, .. } => Err(*residual_sigma),
        FactorKind::Custom(custom) => match &custom.noise {
            CustomNoise::Family(family) => Ok(family),
            CustomNoise::Whitened => Err(1.0),
        },
    }
}

/// One estimated scalar: coordinate `index` of IR parameter block `block`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Coordinate {
    /// IR parameter block id.
    pub block: usize,
    /// Euclidean: the component. SE3: the tangent `[δθ, δt]`. S²: the
    /// ambient component.
    pub index: usize,
}

/// The noise level of one residual family, estimated from its residuals.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FamilyNoise {
    pub family: ResidualKind,
    /// Scalar residuals in the family.
    pub num_residuals: usize,
    /// `σ̂_f`, in the family's residual unit: the Gaussian-equivalent
    /// standard deviation of one scalar residual from the median absolute
    /// residual, so outliers do not inflate it.
    pub sigma: f64,
    /// Whether the family's residuals are whitened by stated covariances,
    /// which makes `sigma` the dimensionless `σ̂₀`.
    pub whitened: bool,
}

/// The covariance of a solve's free coordinates.
#[derive(Debug, Clone)]
pub(crate) struct CovarianceEstimate {
    /// The coordinates, in matrix order: IR block order, then coordinate.
    pub coordinates: Vec<Coordinate>,
    /// Their covariance.
    pub matrix: DMatrix<f64>,
    /// Scalar residuals, priors included.
    pub num_residuals: usize,
    /// Residuals minus free tangent coordinates.
    pub dof: usize,
    /// How much more the shared parameters scatter across views than the
    /// residual noise predicts (see [`view_scatter`]), when significantly
    /// more; `matrix` is scaled by it.
    pub view_scatter: Option<f64>,
    /// The scatter of each group of shared parameters; empty with fewer than
    /// two groups or where the view scatter is not measured.
    pub group_scatter: Vec<GroupScatterEstimate>,
    /// `c` of `matrix = view_scatter · c · (JᵀJ)⁻¹`, `J` the Jacobian of the
    /// (whitened) residuals, when every residual is of one family and no
    /// prior enters: `σ̂²` under least squares, the sandwich's `s / κ²`
    /// (`E[ψ²] · m/(m − n) / E[ψ′]²`) under a robust loss. `None` otherwise.
    pub variance_factor: Option<f64>,
    /// The error's predicted departure from `matrix` at second order (see
    /// [`second_order`]); `None` without shared coordinates or with too many,
    /// for noise-free data, or when the residuals cannot be evaluated at its
    /// steps.
    pub second_order: Option<SecondOrder>,
}

/// The second-order error of the shared coordinates, against their
/// covariance: what [`second_order`] predicts.
#[derive(Debug, Clone)]
pub(crate) struct SecondOrder {
    /// The mean squared whitened error over the shared coordinates as
    /// predicted, divided by their number: the expected NEES per
    /// coordinate, 1 when the first order holds.
    pub mean_variance_ratio: f64,
    /// The largest predicted variance of the whitened error along one
    /// combination of the shared coordinates, 1 when the first order holds.
    pub max_variance_ratio: f64,
    /// That combination as a linear function of the coordinates of
    /// [`CovarianceEstimate::coordinates`] (zero for a per-view one), scaled
    /// to unit variance: `φ = Σ aᵢ δᵢ`. A coefficient times its
    /// coordinate's σ is how much one σ of that coordinate moves it.
    pub combination: DVector<f64>,
}

/// How much more one group of shared parameters scatters across views than
/// the residual noise predicts (see [`group_scatter`]); `None` where it is
/// not significantly more.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GroupScatterEstimate {
    pub group: ParameterGroup,
    /// Of the group's own (marginal) error.
    pub total: Option<f64>,
    /// Of the part of its error that the groups before it do not explain.
    pub added: Option<f64>,
}

/// Why a solve has no covariance.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum UnavailableReason {
    /// The solve stopped on its iteration budget.
    NotConverged,
    /// These coordinates are (nearly) unobservable.
    RankDeficient { unobservable: Vec<Coordinate> },
    /// These coordinates sit on a bound.
    AtBound { coordinates: Vec<Coordinate> },
    /// No more observation residuals than free coordinates.
    NoRedundancy,
    /// Covariance estimation was intentionally skipped (e.g., warm-start stage).
    NotComputed,
}

/// The uncertainty of a solve.
#[derive(Debug, Clone)]
pub(crate) enum ParamUncertainty {
    Available(Box<CovarianceEstimate>),
    Unavailable(UnavailableReason),
}

/// Tangent dimension of a block.
pub(crate) fn tangent_dim(manifold: ManifoldKind, dim: usize) -> usize {
    match manifold {
        ManifoldKind::Euclidean => dim,
        ManifoldKind::SE3 => 6,
        ManifoldKind::SO3 => 3,
        ManifoldKind::S2 => 2,
    }
}

/// The covariance of `ir`'s free coordinates at the solution `params`.
///
/// `raw` is `None` when every coordinate is fixed. The second-order
/// prediction ([`second_order`]) is made only when `second_order` is set: a
/// solve whose covariance only steers the next one (a reweighting
/// iteration) skips it.
pub(crate) fn estimate(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
    raw: Option<RawLinearization>,
    converged: bool,
    second_order: bool,
) -> ParamUncertainty {
    if !converged {
        return ParamUncertainty::Unavailable(UnavailableReason::NotConverged);
    }
    let at_bound = coordinates_at_bounds(ir, params);
    if !at_bound.is_empty() {
        return ParamUncertainty::Unavailable(UnavailableReason::AtBound {
            coordinates: at_bound,
        });
    }
    let Some(raw) = raw else {
        let mut unreferenced = Vec::new();
        for block in &ir.params {
            let td = tangent_dim(block.manifold, block.dim);
            for index in 0..td {
                let is_fixed = match block.manifold {
                    ManifoldKind::SE3 | ManifoldKind::S2 | ManifoldKind::SO3 => {
                        !block.fixed.is_empty()
                    }
                    ManifoldKind::Euclidean => block.fixed.contains(index),
                };
                if !is_fixed {
                    unreferenced.push(Coordinate {
                        block: block.id.0,
                        index,
                    });
                }
            }
        }
        if !unreferenced.is_empty() {
            return ParamUncertainty::Unavailable(UnavailableReason::RankDeficient {
                unobservable: unreferenced,
            });
        }
        let m = ir.residuals.iter().map(|r| r.residual_dim).sum();
        return ParamUncertainty::Available(Box::new(CovarianceEstimate {
            coordinates: Vec::new(),
            matrix: DMatrix::zeros(0, 0),
            num_residuals: m,
            dof: m,
            view_scatter: None,
            group_scatter: Vec::new(),
            variance_factor: None,
            second_order: None,
        }));
    };

    // Unreferenced free IR parameter blocks have zero information regardless of
    // whether a backend keeps zero columns for them.
    let mut referenced = vec![false; ir.params.len()];
    for res in &ir.residuals {
        for pid in &res.params {
            referenced[pid.0] = true;
        }
    }
    let mut unreferenced = Vec::new();
    for block in &ir.params {
        if referenced[block.id.0] {
            continue;
        }
        let td = tangent_dim(block.manifold, block.dim);
        for index in 0..td {
            let is_fixed = match block.manifold {
                ManifoldKind::SE3 | ManifoldKind::S2 | ManifoldKind::SO3 => !block.fixed.is_empty(),
                ManifoldKind::Euclidean => block.fixed.contains(index),
            };
            if !is_fixed {
                unreferenced.push(Coordinate {
                    block: block.id.0,
                    index,
                });
            }
        }
    }
    if !unreferenced.is_empty() {
        return ParamUncertainty::Unavailable(UnavailableReason::RankDeficient {
            unobservable: unreferenced,
        });
    }

    // Free tangent coordinates in IR order, and the backend column of each.
    let free: Vec<(Coordinate, usize)> = raw
        .columns
        .iter()
        .enumerate()
        .flat_map(|(block, cols)| {
            cols.iter()
                .enumerate()
                .filter_map(move |(index, col)| col.map(|c| (Coordinate { block, index }, c)))
        })
        .collect();
    let n = free.len();

    let blocks = residual_blocks(ir, &raw.residual);
    let m: usize = blocks.iter().map(|b| b.rows.len()).sum();
    let m_obs: usize = blocks
        .iter()
        .filter(|b| b.family.is_some())
        .map(|b| b.rows.len())
        .sum();
    if m_obs > 0 && m <= n {
        return ParamUncertainty::Unavailable(UnavailableReason::NoRedundancy);
    }

    // Work in the backend's columns; columns that are not free coordinates
    // (fixed components a backend keeps, with zero Jacobian) are decoupled
    // and get a unit diagonal. `κ` depends only on the residuals and loss, not
    // on `dof_scale`, so form and invert `H` before sizing the effective DoF
    // of the estimated-noise residuals.
    let mut normal = NormalEquations::new(raw.jacobian.symbolic())
        .expect("the solve planned a normal matrix of this pattern");
    let kappa_moments = family_moments(&blocks, 1.0);
    let mut h = weighted_normal(&mut normal, &raw.jacobian, &blocks, |b| {
        kappa_moments.kappa(b)
    });
    let ncols = raw.jacobian.ncols();
    let mut is_free = vec![false; ncols];
    for &(_, c) in &free {
        is_free[c] = true;
    }
    {
        let pattern = normal.pattern();
        for (c, _) in is_free.iter().enumerate().filter(|(_, free)| !**free) {
            h[pattern.col_range(c).start] = 1.0;
        }
    }

    let h_inverse = match covariance(&normal, &mut h, ncols) {
        Ok(inverse) => inverse,
        Err(null) => {
            let by_column: HashMap<usize, Coordinate> =
                free.iter().map(|&(c, col)| (col, c)).collect();
            return ParamUncertainty::Unavailable(UnavailableReason::RankDeficient {
                unobservable: ambient_coordinates(
                    ir,
                    null.iter().filter_map(|col| by_column.get(col).copied()),
                ),
            });
        }
    };

    // Effective DoF of estimated-noise residuals: `m_obs - tr(H⁻¹ H_obs)`.
    // For pure estimated noise (`m == m_obs`) this simplifies exactly to `m - n`,
    // and for mixed `Noise::Stated` + `Noise::Estimated` it excludes stated
    // constraints rather than shrinking `dof_scale` below 1.
    let dof_scale = if m_obs == 0 {
        1.0
    } else if m_obs == m {
        m_obs as f64 / (m - n) as f64
    } else {
        let h_obs = weighted_normal(&mut normal, &raw.jacobian, &blocks, |b| {
            if b.family.is_some() {
                kappa_moments.kappa(b)
            } else {
                0.0
            }
        });
        let pattern = normal.pattern();
        let mut tr_h_obs = 0.0;
        for j in 0..ncols {
            if !is_free[j] {
                continue;
            }
            for (pos, &i) in pattern.col_range(j).zip(pattern.row_idx_of_col_raw(j)) {
                if !is_free[i] {
                    continue;
                }
                let weight = if i == j { 1.0 } else { 2.0 };
                tr_h_obs += weight * h_inverse[(i, j)] * h_obs[pos];
            }
        }
        let dof_obs = m_obs as f64 - tr_h_obs;
        if !dof_obs.is_finite() || dof_obs <= 1e-9 {
            return ParamUncertainty::Unavailable(UnavailableReason::NoRedundancy);
        }
        m_obs as f64 / dof_obs
    };

    let moments = family_moments(&blocks, dof_scale);
    // `G ∝ H` when every block has the same `s / κ` (one family and no
    // priors, or priors whose residual variance is the family's): then
    // `Σ = (s / κ) H⁻¹` and `G` need not be formed.
    let ratios: Vec<f64> = blocks
        .iter()
        .map(|b| moments.s(b) / moments.kappa(b))
        .collect();
    let proportional = ratios
        .iter()
        .all(|r| (r - ratios[0]).abs() <= 1e-12 * ratios[0].abs());
    let g = (!proportional)
        .then(|| weighted_normal(&mut normal, &raw.jacobian, &blocks, |b| moments.s(b)));
    let sigma = match g {
        None => &h_inverse * ratios[0],
        Some(g) => {
            let g = dense_symmetric(&normal, &g, ncols);
            &h_inverse * g * &h_inverse
        }
    };
    // `Σ = c (JᵀJ)⁻¹` with `c = s / κ²` when every residual is of one
    // family and no prior enters (`H = κ JᵀJ`): the variance factor a
    // comparison of nested solves needs to put both on one noise level.
    let one_family = m_obs == m
        && blocks
            .first()
            .and_then(|b| b.family)
            .is_some_and(|f| blocks.iter().all(|b| b.family == Some(f)));
    let variance_factor = (proportional && one_family)
        .then(|| ratios[0] / moments.kappa(&blocks[0]))
        .filter(|c| c.is_finite() && *c > 0.0);
    let (view_scatter, group_scatter) =
        match view_scatter(ir, &raw, &blocks, &moments, &h_inverse, &sigma, &free) {
            Some(scatter) => (scatter.ratio, scatter.groups),
            None => (None, Vec::new()),
        };
    let scale = view_scatter.unwrap_or(1.0);
    let tangent_coords: Vec<Coordinate> = free.iter().map(|&(c, _)| c).collect();
    let sigma_tangent = DMatrix::from_fn(n, n, |a, b| scale * sigma[(free[a].1, free[b].1)]);
    let mut kappa = vec![0.0; m];
    for block in &blocks {
        kappa[block.rows.clone()].fill(moments.kappa(block));
    }
    let second = if second_order {
        self::second_order(ir, params, &raw, &h_inverse, &sigma_tangent, &free, &kappa)
    } else {
        None
    };
    let (coordinates, matrix) = to_ambient(ir, params, &tangent_coords, &sigma_tangent);
    let second_order = second.map(|(combination, mean, max)| SecondOrder {
        mean_variance_ratio: mean,
        max_variance_ratio: max,
        combination: ambient_vector(ir, params, &tangent_coords, &combination),
    });
    ParamUncertainty::Available(Box::new(CovarianceEstimate {
        coordinates,
        matrix,
        num_residuals: m,
        dof: m.saturating_sub(n),
        view_scatter,
        group_scatter,
        variance_factor,
        second_order,
    }))
}

/// The share of the covariance that parameters held fixed in the solve
/// bring in, for a solution that would move with them ("consider"
/// parameters).
///
/// `ir` is the solved IR with the consider coordinates `consider` free and
/// `raw` its loss-free linearization at the solution `params`. With `H`
/// the Gauss–Newton matrix weighted as [`estimate`] weights it (each
/// family's `κ`, priors at 1) over the other free coordinates `x`, and
/// `H_xc` its block against the consider coordinates, the solution moves
/// with them as `S = ∂x̂/∂c = −H⁻¹ H_xc`, and their covariance `sigma_c`
/// adds `S Σ_c Sᵀ` to `x`'s. Returns `x`'s coordinates, as [`estimate`]
/// reports them, and that addition.
///
/// # Errors
///
/// [`Error::Numerical`] when `H` over `x` is not positive definite.
///
/// A consider coordinate no residual depends on (a camera of the rig that
/// observes nothing in this problem) has no column: the solution does not
/// move with it and it adds nothing.
pub(crate) fn consider_share(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
    raw: &RawLinearization,
    consider: &[Coordinate],
    sigma_c: &DMatrix<f64>,
) -> Result<(Vec<Coordinate>, DMatrix<f64>), Error> {
    debug_assert_eq!(sigma_c.nrows(), consider.len());
    let (coordinates, s) = tangent_sensitivity(ir, raw, consider)?;
    let share = &s * sigma_c * s.transpose();
    Ok(to_ambient(ir, params, &coordinates, &share))
}

/// The sensitivity `S = ∂x̂/∂c = −H⁻¹ H_xc` of [`consider_share`] itself,
/// for a caller that assembles `Σ_c` from parts or needs the solution's
/// cross-covariance with the consider parameters (`S Σ_c`). Rows are `x`'s
/// coordinates as [`estimate`] reports them (an S² block by its three
/// ambient components), columns the coordinates `consider`, in their order.
///
/// # Errors
///
/// As [`consider_share`].
pub(crate) fn consider_sensitivity(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
    raw: &RawLinearization,
    consider: &[Coordinate],
) -> Result<(Vec<Coordinate>, DMatrix<f64>), Error> {
    let (coordinates, s) = tangent_sensitivity(ir, raw, consider)?;
    let (ambient, rows) = ambient_rows(ir, params, &coordinates);
    let lifted = DMatrix::from_fn(rows.len(), s.ncols(), |a, j| {
        rows[a].iter().map(|&(p, cp)| cp * s[(p, j)]).sum()
    });
    Ok((ambient, lifted))
}

/// `S = −H⁻¹ H_xc` over the tangent coordinates `x`: every free coordinate
/// of `raw` other than `consider`, in column order.
fn tangent_sensitivity(
    ir: &ProblemIR,
    raw: &RawLinearization,
    consider: &[Coordinate],
) -> Result<(Vec<Coordinate>, DMatrix<f64>), Error> {
    let column = |c: &Coordinate| raw.columns[c.block].get(c.index).copied().flatten();
    let c_cols: Vec<Option<usize>> = consider.iter().map(column).collect();
    let x: Vec<(Coordinate, usize)> = raw
        .columns
        .iter()
        .enumerate()
        .flat_map(|(block, cols)| {
            cols.iter()
                .enumerate()
                .filter_map(move |(index, col)| col.map(|c| (Coordinate { block, index }, c)))
        })
        .filter(|(c, _)| !consider.contains(c))
        .collect();

    let blocks = residual_blocks(ir, &raw.residual);
    // `κ` does not depend on the degrees of freedom.
    let moments = family_moments(&blocks, 1.0);
    let mut normal = NormalEquations::new(raw.jacobian.symbolic())
        .expect("a linearization's pattern plans a normal matrix");
    let h = weighted_normal(&mut normal, &raw.jacobian, &blocks, |b| moments.kappa(b));
    let h = dense_symmetric(&normal, &h, raw.jacobian.ncols());
    let h_xx = DMatrix::from_fn(x.len(), x.len(), |a, b| h[(x[a].1, x[b].1)]);
    let h_xc = DMatrix::from_fn(x.len(), c_cols.len(), |a, b| {
        c_cols[b].map_or(0.0, |col| h[(x[a].1, col)])
    });
    let s = -h_xx
        .cholesky()
        .ok_or_else(|| Error::numerical("the Gauss–Newton matrix is not positive definite"))?
        .solve(&h_xc);
    Ok((x.iter().map(|&(c, _)| c).collect(), s))
}

/// The noise level of each residual family in `raw`'s residuals; empty
/// without a linearization (every coordinate fixed).
pub(crate) fn noise(ir: &ProblemIR, raw: Option<&RawLinearization>) -> Vec<FamilyNoise> {
    let whitened = ir.reprojection_whitened();
    raw.map(|raw| family_noise(&residual_blocks(ir, &raw.residual), &raw.residual, whitened))
        .unwrap_or_default()
}

/// Free coordinates within [`BOUND_TOLERANCE`] of a bound.
fn coordinates_at_bounds(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
) -> Vec<Coordinate> {
    let mut out = Vec::new();
    for (block, param) in ir.params.iter().enumerate() {
        let (Some(bounds), Some(values)) = (&param.bounds, params.get(&param.name)) else {
            continue;
        };
        for bound in bounds {
            if param.fixed.contains(bound.idx) {
                continue;
            }
            let v = values[bound.idx];
            let near = |b: f64| (v - b).abs() <= BOUND_TOLERANCE * b.abs().max(1.0);
            if near(bound.lower) || near(bound.upper) {
                out.push(Coordinate {
                    block,
                    index: bound.idx,
                });
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// One residual block: its rows, family, squared norm and loss weights.
struct BlockTerms<'ir> {
    rows: std::ops::Range<usize>,
    /// `None` for a prior.
    family: Option<&'ir ResidualKind>,
    /// A prior's residual variance, `residual_sigma²`; 1 for an
    /// observation, whose variance its family's moments carry.
    prior_variance: f64,
    /// `s = ‖rᵢ‖²`, and `ρ′`, `ρ″` there.
    s: f64,
    rho1: f64,
    rho2: f64,
}

/// Every residual block's terms. Rows are the IR's residual blocks in order.
fn residual_blocks<'ir>(ir: &'ir ProblemIR, residual: &Mat<f64>) -> Vec<BlockTerms<'ir>> {
    let mut out = Vec::with_capacity(ir.residuals.len());
    let mut start = 0;
    for block in &ir.residuals {
        let rows = start..start + block.residual_dim;
        start = rows.end;
        let s: f64 = rows.clone().map(|r| residual[(r, 0)].powi(2)).sum();
        let (family, prior_variance) = match noise_role(&block.factor) {
            Ok(family) => (Some(family), 1.0),
            Err(sigma) => (None, sigma * sigma),
        };
        out.push(BlockTerms {
            rows,
            family,
            prior_variance,
            s,
            rho1: block.loss.rho_prime(s),
            rho2: block.loss.rho_second(s),
        });
    }
    debug_assert_eq!(
        start,
        residual.nrows(),
        "one row per scalar residual, in IR order"
    );
    out
}

/// One residual family and its pooled moments.
struct Group<'ir> {
    family: &'ir ResidualKind,
    /// `κ = E[ψ′]`.
    kappa: f64,
    /// `s = E[ψ²] · m / (m − n)`.
    s: f64,
}

struct Moments<'ir> {
    groups: Vec<Group<'ir>>,
}

impl Moments<'_> {
    fn group(&self, family: &ResidualKind) -> &Group<'_> {
        self.groups
            .iter()
            .find(|g| g.family == family)
            .expect("every family is grouped")
    }

    /// The block's weight in `H`: its family's `κ`, 1 for a prior.
    fn kappa(&self, block: &BlockTerms) -> f64 {
        block.family.map_or(1.0, |f| self.group(f).kappa)
    }

    /// The block's weight in `G`: its family's `s`, a prior's residual
    /// variance.
    fn s(&self, block: &BlockTerms) -> f64 {
        block
            .family
            .map_or(block.prior_variance, |f| self.group(f).s)
    }
}

/// Huber's pooled moments per group, for i.i.d. residuals within a family:
/// `ψ = ρ′ r` and `ψ′` the trace of `ρ′ I + 2ρ″ r rᵀ` per scalar residual,
/// with `E[ψ²]` scaled by `m / (m − n)` for the degrees of freedom the fit
/// absorbs.
fn family_moments<'ir>(blocks: &[BlockTerms<'ir>], dof_scale: f64) -> Moments<'ir> {
    // (family, Σψ², Σψ′, scalar residuals)
    let mut sums: Vec<(&'ir ResidualKind, f64, f64, usize)> = Vec::new();
    for block in blocks {
        let Some(family) = block.family else {
            continue;
        };
        let i = match sums.iter().position(|g| g.0 == family) {
            Some(i) => i,
            None => {
                sums.push((family, 0.0, 0.0, 0));
                sums.len() - 1
            }
        };
        let g = &mut sums[i];
        g.1 += block.rho1 * block.rho1 * block.s;
        g.2 += block.rows.len() as f64 * block.rho1 + 2.0 * block.rho2 * block.s;
        g.3 += block.rows.len();
    }
    let groups = sums
        .into_iter()
        .map(|(family, psi2, dpsi, count)| Group {
            family,
            kappa: (dpsi / count as f64).max(f64::MIN_POSITIVE),
            s: (dof_scale * psi2 / count as f64).max(f64::MIN_POSITIVE),
        })
        .collect();
    Moments { groups }
}

/// `Σ wᵢ JᵢᵀJᵢ` as a lower triangle on `normal`'s pattern, with the weight
/// `w` of each block.
fn weighted_normal(
    normal: &mut NormalEquations,
    jac: &SparseColMat<usize, f64>,
    blocks: &[BlockTerms],
    weight: impl Fn(&BlockTerms) -> f64,
) -> Vec<f64> {
    // `√w` per row, so the assembled `J̃ᵀJ̃` is `Σ wᵢ JᵢᵀJᵢ`.
    let mut row_scale = vec![0.0; jac.nrows()];
    for block in blocks {
        row_scale[block.rows.clone()].fill(weight(block).sqrt());
    }
    let symbolic = jac.symbolic();
    let mut values = jac.val().to_vec();
    for col in 0..jac.ncols() {
        for (pos, &row) in symbolic
            .col_range(col)
            .zip(symbolic.row_idx_of_col_raw(col))
        {
            values[pos] *= row_scale[row];
        }
    }
    let unit = vec![1.0; jac.ncols()];
    let zero = Mat::<f64>::zeros(jac.nrows(), 1);
    normal.assemble(SparseColMatRef::new(symbolic, &values), &zero, &unit);
    normal.hessian().to_vec()
}

/// `σ̂` per residual family present, from the median absolute scalar
/// residual.
fn family_noise(blocks: &[BlockTerms], residual: &Mat<f64>, whitened: bool) -> Vec<FamilyNoise> {
    let mut by_family: Vec<(&ResidualKind, Vec<f64>)> = Vec::new();
    for block in blocks {
        let Some(family) = block.family else {
            continue;
        };
        let values = match by_family.iter_mut().find(|(f, _)| *f == family) {
            Some((_, values)) => values,
            None => {
                by_family.push((family, Vec::new()));
                &mut by_family.last_mut().expect("just pushed").1
            }
        };
        values.extend(block.rows.clone().map(|r| residual[(r, 0)].abs()));
    }
    by_family.sort_by_key(|(f, _)| *f);
    by_family
        .into_iter()
        .map(|(family, mut values)| {
            let mid = values.len() / 2;
            let (_, &mut upper, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
            let median = if values.len() % 2 == 0 {
                let lower = values[..mid].iter().copied().fold(f64::MIN, f64::max);
                0.5 * (lower + upper)
            } else {
                upper
            };
            FamilyNoise {
                family: family.clone(),
                num_residuals: values.len(),
                sigma: MAD_TO_SIGMA * median,
                whitened: whitened && *family == ResidualKind::Reprojection,
            }
        })
        .collect()
}

/// `H⁻¹` for `H` given by its lower triangle, or the columns that make it
/// singular. Inverted in the unit-diagonal frame `D H D`.
fn covariance(
    normal: &NormalEquations,
    h: &mut [f64],
    n: usize,
) -> Result<DMatrix<f64>, Vec<usize>> {
    let pattern = normal.pattern();
    let d: Vec<f64> = (0..n)
        .map(|j| {
            let v = h[pattern.col_range(j).start];
            if v > 0.0 { 1.0 / v.sqrt() } else { 1.0 }
        })
        .collect();
    for j in 0..n {
        for (pos, &i) in pattern.col_range(j).zip(pattern.row_idx_of_col_raw(j)) {
            h[pos] *= d[i] * d[j];
        }
    }
    let inverse = invert(normal, h, n)?;
    Ok(DMatrix::from_fn(n, n, |i, j| d[i] * d[j] * inverse[(i, j)]))
}

/// `Ĥₙ⁻¹` for the unit-diagonal `Ĥₙ` given by its lower triangle, or the
/// tangent coordinates that make it singular.
fn invert(normal: &NormalEquations, lower: &[f64], n: usize) -> Result<DMatrix<f64>, Vec<usize>> {
    let inverse = normal.factor(lower).and_then(|llt| {
        let inv = llt.solve(&Mat::<f64>::identity(n, n));
        let well_posed = (0..n).all(|i| {
            let v = inv[(i, i)];
            v.is_finite() && v < 1.0 / ((n as f64).max(1.0) * RANK_TOLERANCE)
        });
        well_posed.then(|| DMatrix::from_fn(n, n, |i, j| inv[(i, j)]))
    });
    match inverse {
        Some(inv) => Ok(inv),
        None => eigen_inverse(&dense_symmetric(normal, lower, n)),
    }
}

/// The dense symmetric matrix with lower triangle `lower`.
fn dense_symmetric(normal: &NormalEquations, lower: &[f64], n: usize) -> DMatrix<f64> {
    let pattern = normal.pattern();
    let mut dense = DMatrix::zeros(n, n);
    for j in 0..n {
        for (pos, &i) in pattern.col_range(j).zip(pattern.row_idx_of_col_raw(j)) {
            dense[(i, j)] = lower[pos];
            dense[(j, i)] = lower[pos];
        }
    }
    dense
}

/// The inverse through an eigendecomposition, or the coordinates carrying
/// the eigenvectors whose eigenvalues fall below [`RANK_TOLERANCE`].
fn eigen_inverse(h: &DMatrix<f64>) -> Result<DMatrix<f64>, Vec<usize>> {
    let eigen = SymmetricEigen::new(h.clone());
    let max = eigen.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let mut null: Vec<usize> = Vec::new();
    for (k, &lambda) in eigen.eigenvalues.iter().enumerate() {
        if lambda.is_finite() && lambda > RANK_TOLERANCE * max {
            continue;
        }
        let v = eigen.eigenvectors.column(k);
        let largest = v.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
        null.extend(
            v.iter()
                .enumerate()
                .filter(|(_, x)| x.abs() >= NULL_VECTOR_SHARE * largest)
                .map(|(i, _)| i),
        );
    }
    if !null.is_empty() {
        null.sort_unstable();
        null.dedup();
        return Err(null);
    }
    let inv_lambda = eigen.eigenvalues.map(|l| 1.0 / l);
    Ok(&eigen.eigenvectors * DMatrix::from_diagonal(&inv_lambda) * eigen.eigenvectors.transpose())
}

/// Tangent coordinates as reported: an S² block's tangent coordinates
/// become its three ambient components.
fn ambient_coordinates(
    ir: &ProblemIR,
    coords: impl Iterator<Item = Coordinate>,
) -> Vec<Coordinate> {
    let mut out: Vec<Coordinate> = coords
        .flat_map(|c| {
            if ir.params[c.block].manifold == ManifoldKind::S2 {
                (0..3)
                    .map(|index| Coordinate {
                        block: c.block,
                        index,
                    })
                    .collect::<Vec<_>>()
            } else {
                vec![c]
            }
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Map the tangent covariance to the reported coordinates: S² blocks go
/// through their tangent basis `[b₁ b₂]` at the solution.
fn to_ambient(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
    tangent: &[Coordinate],
    sigma: &DMatrix<f64>,
) -> (Vec<Coordinate>, DMatrix<f64>) {
    if tangent
        .iter()
        .all(|c| ir.params[c.block].manifold != ManifoldKind::S2)
    {
        return (tangent.to_vec(), sigma.clone());
    }
    let (coords, rows) = ambient_rows(ir, params, tangent);
    let matrix = DMatrix::from_fn(rows.len(), rows.len(), |a, b| {
        rows[a]
            .iter()
            .flat_map(|&(p, cp)| rows[b].iter().map(move |&(q, cq)| cp * cq * sigma[(p, q)]))
            .sum()
    });
    (coords, matrix)
}

/// Each reported coordinate of the tangent coordinates `tangent` as a
/// combination of them, `(position in tangent, weight)`: an S² block's two
/// tangent coordinates give its three ambient components through the
/// tangent basis `[b₁ b₂]` at the solution, every other coordinate is
/// itself.
fn ambient_rows(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
    tangent: &[Coordinate],
) -> (Vec<Coordinate>, Vec<Vec<(usize, f64)>>) {
    let mut coords = Vec::new();
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut i = 0;
    while i < tangent.len() {
        let c = tangent[i];
        let block = &ir.params[c.block];
        if block.manifold != ManifoldKind::S2 {
            coords.push(c);
            rows.push(vec![(i, 1.0)]);
            i += 1;
            continue;
        }
        let x = &params[&block.name];
        let (b1, b2) = s2::tangent_basis(&Vector3::new(x[0], x[1], x[2]).normalize());
        for axis in 0..3 {
            coords.push(Coordinate {
                block: c.block,
                index: axis,
            });
            rows.push(vec![(i, b1[axis]), (i + 1, b2[axis])]);
        }
        i += 2;
    }
    (coords, rows)
}

/// [`second_order`] is skipped above this many shared coordinates: its
/// `s (s + 1)` residual evaluations (4160 here) would outweigh the solve. A
/// rig of four cameras with eight parameters each and their poses has 50; a
/// bundle adjustment's points count as shared and exceed it.
const SECOND_ORDER_MAX_SHARED: usize = 64;

/// [`second_order`] needs some shared coordinate's σ above this share of
/// its value (or of 1, for a tangent coordinate or a value below 1): below
/// it the data is noise-free, and steps of one σ are lost in the rounding of
/// the residuals (about 1e-13 px for an image coordinate of 1000 px).
const SECOND_ORDER_MIN_SIGMA: f64 = 1e-9;

/// The second-order error of the shared coordinates against their
/// covariance: returns the worst combination's coefficients over the free
/// coordinates (see [`SecondOrder::combination`]), the mean and the
/// largest predicted variance ratio.
///
/// The covariance is the first term of the estimate's error in the noise:
/// `δ₁ = H⁻¹ Jᵀ ψ(ε)`, Gaussian with covariance `Σ`. The next term comes from
/// the residuals' curvature along `δ₁` itself, `r(θ̂ ⊕ δ₁) ≈ r̂ + J δ₁ +
/// ½ a(δ₁, δ₁)`, which the solve absorbs as `δ₂ = −H⁻¹ Jᵀ K ½ a(δ₁, δ₁)`
/// (`K` the families' `κ`, `kappa` per row). It is quadratic in the noise,
/// so uncorrelated with `δ₁`, and adds its second moment to the error's
/// covariance: in the whitened shared coordinates `w = L⁻¹ δ`
/// (`L Lᵀ = Σ_shared`) the error's covariance is `I + M`, `M = E[w₂ w₂ᵀ]`,
/// and its expected NEES `s + tr M`. That is Bates and Watts'
/// parameter-effects curvature at the result's noise level, summed over
/// every pair of directions: a combination the views pin down only through
/// large errors of other parameters that cancel in it (a camera's rotation
/// against its principal point, from centred, mildly tilted views) has a
/// large `δ₂`, though each parameter's σ still holds.
///
/// Only the part of `δ₁` the shared error explains drives `w₂`: a view's
/// own error moves its block rigidly, and its curvature stays in that
/// block (on the stereo rig of the tests, dropping the rest changed `M` in
/// the fourth digit). That part is `δ₁ = U z`, `z ~ N(0, I_s)`, with the
/// columns `uᵢ` of `U = Σ_{·,shared} L⁻ᵀ`, so `w₂ = ½ Σᵢⱼ zᵢ zⱼ Cᵢⱼ` with
/// `Cᵢⱼ = P a(uᵢ, uⱼ)`, `P = −L⁻¹ [H⁻¹ Jᵀ K]_shared`, and by Isserlis
/// `M = ¼ (b bᵀ + 2 Σᵢⱼ Cᵢⱼ Cᵢⱼᵀ)`, `b = Σᵢ Cᵢᵢ`: exact, without sampling.
/// `a(v, v) = r(θ̂ ⊕ v) + r(θ̂ ⊖ v) − 2 r̂` at the scale of the noise (the
/// odd orders cancel), and `a(uᵢ, uⱼ)` by polarization from `v = uᵢ + uⱼ`:
/// `s (s + 1)` residual evaluations, reduced by `P` as they are made. The
/// intrinsic curvature (out of the model's tangent space, met by the noise
/// out of it) is left out; on the scenes measured the parameter effects
/// alone predicted the NEES within its Monte-Carlo standard error.
///
/// `None` without shared coordinates or with more than
/// [`SECOND_ORDER_MAX_SHARED`], for noise-free data (see
/// [`SECOND_ORDER_MIN_SIGMA`]), or when the residuals cannot be evaluated or
/// are not finite at a step.
fn second_order(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
    raw: &RawLinearization,
    h_inverse: &DMatrix<f64>,
    sigma: &DMatrix<f64>,
    free: &[(Coordinate, usize)],
    kappa: &[f64],
) -> Option<(DVector<f64>, f64, f64)> {
    let shared: Vec<usize> = (0..free.len())
        .filter(|&p| ir.params[free[p].0.block].view().is_none())
        .collect();
    let s = shared.len();
    if s == 0 || s > SECOND_ORDER_MAX_SHARED {
        return None;
    }
    // Noise-free data: steps this small are lost in the rounding of the
    // residuals, and the second differences would be noise.
    let resolvable = shared.iter().any(|&p| {
        let c = free[p].0;
        let block = &ir.params[c.block];
        let value = match block.manifold {
            ManifoldKind::Euclidean => params.get(&block.name).map_or(0.0, |v| v[c.index]),
            _ => 0.0,
        };
        sigma[(p, p)].max(0.0).sqrt() > SECOND_ORDER_MIN_SIGMA * value.abs().max(1.0)
    });
    if !resolvable {
        return None;
    }
    let n = free.len();
    let m = raw.residual.nrows();
    let sigma_shared = DMatrix::from_fn(s, s, |a, b| sigma[(shared[a], shared[b])]);
    let l = sigma_shared.cholesky()?.l();
    // `Uᵀ = L⁻¹ Σ_{shared,·}`: column `i` of `U` is the first-order error
    // along the `i`-th whitened shared coordinate.
    let u = l
        .solve_lower_triangular(&DMatrix::from_fn(s, n, |a, p| sigma[(shared[a], p)]))?
        .transpose();
    // `Pᵀ = −K J [H⁻¹]_{·,shared} L⁻ᵀ`, assembled column by column of `J`.
    let mut jh = DMatrix::<f64>::zeros(m, s);
    let symbolic = raw.jacobian.symbolic();
    let values = raw.jacobian.val();
    for col in 0..raw.jacobian.ncols() {
        for (pos, &row) in symbolic
            .col_range(col)
            .zip(symbolic.row_idx_of_col_raw(col))
        {
            for a in 0..s {
                jh[(row, a)] -= kappa[row] * values[pos] * h_inverse[(col, free[shared[a]].1)];
            }
        }
    }
    let projection = l.solve_lower_triangular(&jh.transpose())?;

    // Steps: zero, ±uᵢ, then ±(uᵢ + uⱼ) for i < j.
    let pairs: Vec<(usize, usize)> = (0..s)
        .flat_map(|i| (i + 1..s).map(move |j| (i, j)))
        .collect();
    let mut steps = DMatrix::<f64>::zeros(n, 1 + 2 * s + 2 * pairs.len());
    for i in 0..s {
        steps.set_column(1 + 2 * i, &u.column(i));
        steps.set_column(2 + 2 * i, &-u.column(i));
    }
    for (k, &(i, j)) in pairs.iter().enumerate() {
        let v = u.column(i) + u.column(j);
        steps.set_column(1 + 2 * s + 2 * k, &v);
        steps.set_column(2 + 2 * s + 2 * k, &-v);
    }
    let coordinates: Vec<Coordinate> = free.iter().map(|&(c, _)| c).collect();
    let probe = super::residual_probe(ir, params).ok()?;
    let y = probe.project(&coordinates, &steps, &projection)?;
    let curvature = |plus: usize| y.column(plus) + y.column(plus + 1) - 2.0 * y.column(0);
    let diagonal: Vec<DVector<f64>> = (0..s).map(|i| curvature(1 + 2 * i)).collect();
    let mut trace_term = DVector::<f64>::zeros(s);
    let mut moment = DMatrix::<f64>::zeros(s, s);
    for c in &diagonal {
        trace_term += c;
        moment += 2.0 * c * c.transpose();
    }
    for (k, &(i, j)) in pairs.iter().enumerate() {
        let c = 0.5 * (curvature(1 + 2 * s + 2 * k) - &diagonal[i] - &diagonal[j]);
        // `Cᵢⱼ` and `Cⱼᵢ`.
        moment += 4.0 * &c * c.transpose();
    }
    moment += &trace_term * trace_term.transpose();
    moment *= 0.25;

    let eigen = SymmetricEigen::new(moment.clone());
    let (top, largest) = eigen.eigenvalues.iter().copied().enumerate().fold(
        (0, f64::NEG_INFINITY),
        |best, (i, v)| {
            if v > best.1 { (i, v) } else { best }
        },
    );
    // The whitened coordinate along `e` is `eᵀ L⁻¹ δ`: coefficients `L⁻ᵀ e`.
    let coefficients = l
        .transpose()
        .solve_upper_triangular(&eigen.eigenvectors.column(top).into_owned())?;
    let mut combination = DVector::zeros(n);
    for (a, &p) in shared.iter().enumerate() {
        combination[p] = coefficients[a];
    }
    Some((
        combination,
        1.0 + moment.trace() / s as f64,
        1.0 + largest.max(0.0),
    ))
}

/// A linear function's coefficients over the tangent coordinates `tangent`
/// as coefficients over the reported coordinates: an S² block's tangent
/// coordinates are `Bᵀ δ` of its ambient ones, `B = [b₁ b₂]` orthonormal, so
/// `aᵀ δ_t = (B a)ᵀ δ`.
fn ambient_vector(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
    tangent: &[Coordinate],
    v: &DVector<f64>,
) -> DVector<f64> {
    let (_, rows) = ambient_rows(ir, params, tangent);
    DVector::from_iterator(
        rows.len(),
        rows.iter()
            .map(|row| row.iter().map(|&(p, cp)| cp * v[p]).sum::<f64>()),
    )
}

/// The scatter of the shared parameters across views.
struct ViewScatter {
    /// `k` over every shared coordinate, when significant.
    ratio: Option<f64>,
    /// Per group of shared parameters (see [`group_scatter`]).
    groups: Vec<GroupScatterEstimate>,
}

/// One view's delete-one step on the shared coordinates.
struct ViewStep {
    /// The eigenvectors of its whitened leverage `W_v`.
    u: DMatrix<f64>,
    /// `W_v`'s eigenvalues.
    leverage: DVector<f64>,
    /// `1 / (1 − λ)`, or 1 where `λ` is 1.
    inflation: DVector<f64>,
    /// `δ_v`.
    delta: DVector<f64>,
}

/// How much more the shared parameters scatter across views than the
/// residual noise predicts, when significantly more: the factor `k` the
/// covariance is scaled by, and the same per group of parameters.
///
/// `Σ` (the covariance from the residual noise) treats every residual as
/// independent. The delete-one-view jackknife `Σ_J` measures the scatter
/// of the estimate under a change of views, whatever correlates the
/// residuals within a view (a lens model or target that does not fit
/// exactly, a detector bias). On real images it is several times `Σ`.
///
/// The jackknife takes one Gauss–Newton step per left-out view. With each
/// view's own coordinates (its pose) profiled out, view `v` contributes the
/// information `H̃_v` and the score `g̃_v` (`Σ ρ′ Jᵢᵀ rᵢ` over its residuals,
/// priors on its blocks included) on the shared coordinates, whose total
/// information is `H̃ = L Lᵀ = ([H⁻¹]_shared)⁻¹`. Leaving `v` out moves them
/// by `δ_v = (H̃ − H̃_v)⁻¹ g̃_v = L⁻ᵀ (I − W_v)⁻¹ L⁻¹ g̃_v`, with the view's
/// whitened leverage `W_v = L⁻¹ H̃_v L⁻ᵀ`, and `Σ_J = (V−1)/V · Σ_v δ_v
/// δ_vᵀ`. In a direction that only one view observes (an eigenvalue of
/// `W_v` at 1), that view keeps its first-order term `H̃⁻¹ g̃_v`.
///
/// The jackknife errs high: under the noise model `E[Σ_J]` exceeds `Σ`
/// where a few views carry most of the information. That expectation is
/// known from the leverages (`W_v`'s eigenvalues `λ` give the step's
/// whitened variances `λ / (1 − λ)`), so
/// `k = 1 + tr(Σ⁻¹ (Σ_J − E[Σ_J])) / s` over the `s` shared coordinates
/// has mean 1 under the noise model and counts only the excess. The
/// view-clustered sandwich `V/(V−1) · H̃⁻¹ (Σ_v g̃_v g̃_vᵀ) H̃⁻¹` (the
/// jackknife without the leverage terms) is biased low where the jackknife
/// is high: on real images it left the split-half scatter at 1.4–3.4 times
/// the stated variance, `k` at about 1.
///
/// `k` is noisy with few views (a standard deviation of about 0.6 with
/// eight), so the covariance is scaled only when `k` is significant: above
/// its distribution under the noise model at [`SCATTER_SIGNIFICANCE`].
/// There the whitened steps are jointly Gaussian (see [`NullStepMoments`]),
/// so the sum of their squares is a weighted sum of χ²₁ terms with known
/// cumulants, taken as a shifted, scaled χ² with the same first three
/// (Pearson). With few views a handful of leverages dominate and that sum
/// is skewed: a two-moment fit (Satterthwaite) underestimates its upper
/// tail. On synthetic two-camera rigs with exactly modelled noise (the
/// rig-extrinsics solve, and the hand-eye solve with corrected robot
/// poses), it scaled 3.75 % of the solves with eight views or fewer, and
/// three moments 2.75 % (2400 solves over 6–24 views: 3.0 % and 2.3 %).
/// Scaling by every `k > 1` would inflate the covariance of data that fit
/// the noise model.
///
/// The ratio is `None` when `k` is not significantly above 1. The whole
/// result is `None` when fewer than [`MIN_VIEWS`] views carry residuals, no
/// free coordinate is shared, a residual reads two views' blocks, or `Σ`
/// restricted to the shared coordinates is singular.
fn view_scatter(
    ir: &ProblemIR,
    raw: &RawLinearization,
    blocks: &[BlockTerms],
    moments: &Moments,
    h_inverse: &DMatrix<f64>,
    sigma: &DMatrix<f64>,
    free: &[(Coordinate, usize)],
) -> Option<ViewScatter> {
    let block_view: Vec<Option<usize>> = ir.params.iter().map(|p| p.view()).collect();
    // The residual blocks of each view: those reading one of its blocks.
    let mut views: Vec<usize> = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (index, block) in ir.residuals.iter().enumerate() {
        let Some(view) = block.params.iter().find_map(|p| block_view[p.0]) else {
            continue;
        };
        match views.iter().position(|&v| v == view) {
            Some(slot) => members[slot].push(index),
            None => {
                views.push(view);
                members.push(vec![index]);
            }
        }
    }
    if views.len() < MIN_VIEWS {
        return None;
    }
    let shared: Vec<usize> = free
        .iter()
        .filter(|(c, _)| block_view[c.block].is_none())
        .map(|&(_, col)| col)
        .collect();
    let s = shared.len();
    if s == 0 {
        return None;
    }

    // Each free column's place in its view's local Jacobian: the shared
    // coordinates first, then the view's own (`owner` is its view slot).
    let mut local: Vec<Option<(Option<usize>, usize)>> = vec![None; raw.jacobian.ncols()];
    for (i, &col) in shared.iter().enumerate() {
        local[col] = Some((None, i));
    }
    let mut own = vec![0_usize; views.len()];
    for &(c, col) in free {
        let Some(view) = block_view[c.block] else {
            continue;
        };
        // A per-view block that no residual reads would leave `H` singular.
        let slot = views.iter().position(|&v| v == view)?;
        local[col] = Some((Some(slot), s + own[slot]));
        own[slot] += 1;
    }
    // Each view's rows: `ψ = ρ′ r` (the score weight) and `κ` (the weight
    // in `H`).
    let mut row_of: Vec<Option<(usize, usize)>> = vec![None; raw.residual.nrows()];
    let mut psi: Vec<Vec<f64>> = vec![Vec::new(); views.len()];
    let mut kappa: Vec<Vec<f64>> = vec![Vec::new(); views.len()];
    for (slot, list) in members.iter().enumerate() {
        for &b in list {
            let terms = &blocks[b];
            let weight = moments.kappa(terms);
            for row in terms.rows.clone() {
                row_of[row] = Some((slot, psi[slot].len()));
                psi[slot].push(terms.rho1 * raw.residual[(row, 0)]);
                kappa[slot].push(weight);
            }
        }
    }
    let mut jac: Vec<DMatrix<f64>> = (0..views.len())
        .map(|slot| DMatrix::zeros(psi[slot].len(), s + own[slot]))
        .collect();
    let symbolic = raw.jacobian.symbolic();
    let values = raw.jacobian.val();
    for (col, place) in local.iter().enumerate() {
        let Some((owner, j)) = *place else {
            continue;
        };
        for (pos, &row) in symbolic
            .col_range(col)
            .zip(symbolic.row_idx_of_col_raw(col))
        {
            let Some((slot, i)) = row_of[row] else {
                continue;
            };
            if owner.is_some_and(|o| o != slot) {
                // A residual reads two views' blocks: views are not
                // independent clusters.
                return None;
            }
            jac[slot][(i, j)] = values[pos];
        }
    }

    // `H̃ = L Lᵀ`, the information on the shared coordinates.
    let marginal = DMatrix::from_fn(s, s, |a, b| h_inverse[(shared[a], shared[b])]);
    let l = marginal.clone().cholesky()?.inverse().cholesky()?.l();
    let l_inv = l.try_inverse()?;
    // Per view, its eigenvectors, leverages, their inflation and its step.
    let step = |slot: usize| {
        let j = &jac[slot];
        let weighted = DMatrix::from_fn(j.nrows(), j.ncols(), |r, c| kappa[slot][r] * j[(r, c)]);
        let h = j.transpose() * weighted;
        let g = j.transpose() * DVector::from_column_slice(&psi[slot]);
        // `H̃_v` and `g̃_v`: the view's own coordinates profiled out.
        let (info_v, score) = if own[slot] == 0 {
            (
                h.view((0, 0), (s, s)).into_owned(),
                g.rows(0, s).into_owned(),
            )
        } else {
            let o = own[slot];
            let pose = h.view((s, s), (o, o)).into_owned().cholesky()?;
            let cross = h.view((0, s), (s, o));
            let x = pose.solve(&h.view((s, 0), (o, s)).into_owned());
            let y = pose.solve(&g.rows(s, o).into_owned());
            (h.view((0, 0), (s, s)) - cross * x, g.rows(0, s) - cross * y)
        };
        // `(H̃ − H̃_v)⁻¹ = L⁻ᵀ (I − W)⁻¹ L⁻¹` with the view's whitened
        // leverage `W = L⁻¹ H̃_v L⁻ᵀ`, whose eigenvalues lie in [0, 1]; an
        // eigenvalue of 1 is a direction only this view observes.
        let w = &l_inv * info_v * l_inv.transpose();
        let eigen = SymmetricEigen::new((&w + w.transpose()) * 0.5);
        let inflation = eigen.eigenvalues.map(|lambda| {
            let rest = 1.0 - lambda.clamp(0.0, 1.0);
            if rest > LEVERAGE_TOLERANCE {
                1.0 / rest
            } else {
                1.0
            }
        });
        let u = &eigen.eigenvectors;
        let leverage = eigen.eigenvalues.map(|lambda| lambda.clamp(0.0, 1.0));
        let delta = l_inv.transpose()
            * u
            * DMatrix::from_diagonal(&inflation)
            * u.transpose()
            * &l_inv
            * score;
        Some(ViewStep {
            u: eigen.eigenvectors,
            leverage,
            inflation,
            delta,
        })
    };
    let steps: Vec<Option<ViewStep>> = (0..views.len()).into_par_iter().map(step).collect();
    let steps: Vec<ViewStep> = steps.into_iter().collect::<Option<_>>()?;
    let mut jackknife = DMatrix::<f64>::zeros(s, s);
    let mut null = NullStepMoments::new(s);
    for view in &steps {
        null.add_view(&view.u, &view.leverage, &view.inflation);
        jackknife += &view.delta * view.delta.transpose();
    }
    let v = views.len() as f64;
    jackknife *= (v - 1.0) / v;

    let model = DMatrix::from_fn(s, s, |a, b| sigma[(shared[a], shared[b])]);
    let k = model.clone().cholesky()?.solve(&jackknife).trace() / s as f64;
    // `k` is `factor` times the sum of the squared whitened steps, whose
    // mean under the noise model is `tr C`.
    let traces = null.traces();
    let factor = (v - 1.0) / v / s as f64;
    let k = 1.0 + k - factor * traces[0];
    let threshold = 1.0 + factor * (null_quantile(traces) - traces[0]);
    let ratio = (k.is_finite() && k > threshold).then_some(k);
    let groups: Option<Vec<ParameterGroup>> = free
        .iter()
        .filter(|(c, _)| block_view[c.block].is_none())
        .map(|(c, _)| ir.params[c.block].group())
        .collect();
    let groups = groups
        .and_then(|of| group_scatter(&of, &steps, &l_inv, &marginal, &model, &jackknife))
        .unwrap_or_default();
    Some(ViewScatter { ratio, groups })
}

/// The scatter ratio of each group of shared parameters, `of` naming the
/// group of each shared coordinate. Empty with fewer than two groups.
///
/// A set of `r` directions `R_σ δ` that is white under the noise model
/// (`R_σ Σ R_σᵀ = I_r`) has the ratio `1 + tr(R_σ (Σ_J − E[Σ_J]) R_σᵀ) / r`,
/// as [`view_scatter`] has for all of them. Its null distribution is that of
/// `Σ_v ‖R w_v‖²`, `w_v = Lᵀ δ_v` the whitened steps and `R = R_σ L⁻ᵀ` with
/// orthonormal rows, whose moments are [`NullStepMoments`]' under the
/// projection. Two sets are taken per group `g`:
///
/// - **total**: `R_σ = Σ_gg^{-1/2} P_g`, the group's marginal error. It says
///   by how much the σ² of the group's own parameters fall short.
/// - **added**: with the groups in order and `Σ = C Cᵀ` its Cholesky
///   factor, the group's rows of `C⁻¹`: the part of its error that is not
///   the regression on the groups before it. These rows partition the
///   whitened space, so the size-weighted mean of the ratios is `k`
///   exactly, and `C D² Cᵀ` with each group's columns scaled by the root of
///   its ratio is a covariance with that scatter. Scaling the groups' own
///   rows and columns instead, `D Σ D`, is not: correlated groups' errors
///   cancel in combinations (a principal point and a camera's rotation in
///   the rig), and two different factors undo the cancellation.
fn group_scatter(
    of: &[ParameterGroup],
    steps: &[ViewStep],
    l_inv: &DMatrix<f64>,
    marginal: &DMatrix<f64>,
    model: &DMatrix<f64>,
    jackknife: &DMatrix<f64>,
) -> Option<Vec<GroupScatterEstimate>> {
    let s = of.len();
    // The shared coordinates by group, in the groups' order.
    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by_key(|&i| (of[i], i));
    let mut groups: Vec<(ParameterGroup, std::ops::Range<usize>)> = Vec::new();
    for (at, &i) in order.iter().enumerate() {
        match groups.last_mut() {
            Some((group, range)) if *group == of[i] => range.end = at + 1,
            _ => groups.push((of[i], at..at + 1)),
        }
    }
    if groups.len() < 2 {
        return Some(Vec::new());
    }
    let sorted = |m: &DMatrix<f64>| DMatrix::from_fn(s, s, |a, b| m[(order[a], order[b])]);
    let (marginal, model, jackknife) = (sorted(marginal), sorted(model), sorted(jackknife));
    // `L⁻ᵀ` with the coordinates in the groups' order.
    let lift = DMatrix::from_fn(s, s, |a, j| l_inv[(j, order[a])]);
    // The ratio of the directions `at` of a sub-matrix whitened as a whole.
    let ratio = |within: std::ops::Range<usize>, at: std::ops::Range<usize>| {
        let sub = |m: &DMatrix<f64>| {
            m.view((within.start, within.start), (within.len(), within.len()))
                .into_owned()
        };
        let white = |m: &DMatrix<f64>, x: &DMatrix<f64>| {
            let c = sub(m).cholesky()?.l();
            let x = c.solve_lower_triangular(x)?;
            Some(x.rows(at.start - within.start, at.len()).into_owned())
        };
        let r = white(
            &marginal,
            &lift.rows(within.start, within.len()).into_owned(),
        )?;
        let mut null = NullStepMoments::new(s);
        for view in steps {
            null.add_view_projected(&r, &view.u, &view.leverage, &view.inflation);
        }
        // `R_σ Σ_J R_σᵀ`, whitened by the model covariance from both sides.
        let half = white(&model, &DMatrix::identity(within.len(), within.len()))?;
        let excess = (&half * sub(&jackknife)).component_mul(&half).sum();
        let traces = null.traces();
        let v = steps.len() as f64;
        let factor = (v - 1.0) / v / at.len() as f64;
        let k = 1.0 + excess / at.len() as f64 - factor * traces[0];
        let threshold = 1.0 + factor * (null_quantile(traces) - traces[0]);
        Some((k.is_finite() && k > threshold).then_some(k))
    };
    groups
        .into_iter()
        .map(|(group, range)| {
            Some(GroupScatterEstimate {
                group,
                total: ratio(range.clone(), range.clone())?,
                added: ratio(0..range.end, range)?,
            })
        })
        .collect()
}

/// The joint covariance `C` of the views' whitened jackknife steps under
/// the noise model, through the traces of its first three powers.
///
/// View `v`'s whitened score at the solution is `z̃_v = z_v − W_v Σ_u z_u`
/// (the scores sum to zero there), with independent `z_v ~ N(0, W_v)` and
/// `Σ_v W_v = I`, and its step is `F_v z̃_v` (`F_v = (I − W_v)⁻¹`, 1 where
/// a leverage is 1). So the steps have the covariances
/// `F_v (W_v − W_v²) F_v` and, between views, `−A_u A_v` (`A_v = F_v W_v`):
/// `C = B − a aᵀ`, with `B` block-diagonal in `B_v = F_v² W_v` and `a` the
/// `A_v` stacked. Every `B_v` and `A_v` shares `W_v`'s eigenvectors, so with
/// `M = Σ_v A_v²` and `P_j = Σ_v A_v B_vʲ A_v` (all `s × s`):
///
/// - `tr C = Σ_v tr B_v − tr M`,
/// - `tr C² = Σ_v tr B_v² − 2 tr P₁ + tr M²`,
/// - `tr C³ = Σ_v tr B_v³ − 3 tr P₂ + 3 tr(P₁ M) − tr M³`.
pub(crate) struct NullStepMoments {
    /// `Σ_v tr B_vʲ`, `j = 1, 2, 3`.
    b: [f64; 3],
    m: DMatrix<f64>,
    p1: DMatrix<f64>,
    p2: DMatrix<f64>,
}

impl NullStepMoments {
    pub(crate) fn new(s: usize) -> Self {
        Self {
            b: [0.0; 3],
            m: DMatrix::zeros(s, s),
            p1: DMatrix::zeros(s, s),
            p2: DMatrix::zeros(s, s),
        }
    }

    /// Adds a view whose whitened leverage `W_v` has the eigenvectors `u`
    /// and eigenvalues `leverage` (in [0, 1]), with the step inflations
    /// `inflation` (`1 / (1 − λ)`, or 1 where `λ` is 1).
    pub(crate) fn add_view(
        &mut self,
        u: &DMatrix<f64>,
        leverage: &DVector<f64>,
        inflation: &DVector<f64>,
    ) {
        let n = leverage.len();
        let mut m = DVector::zeros(n);
        let mut p1 = DVector::zeros(n);
        let mut p2 = DVector::zeros(n);
        for i in 0..n {
            let (lambda, f) = (leverage[i], inflation[i]);
            let a = f * lambda;
            let b = f * f * lambda;
            self.b[0] += b;
            self.b[1] += b * b;
            self.b[2] += b * b * b;
            m[i] = a * a;
            p1[i] = a * a * b;
            p2[i] = a * a * b * b;
        }
        let ut = u.transpose();
        self.m += u * DMatrix::from_diagonal(&m) * &ut;
        self.p1 += u * DMatrix::from_diagonal(&p1) * &ut;
        self.p2 += u * DMatrix::from_diagonal(&p2) * &ut;
    }

    /// [`Self::add_view`] for the steps seen through `r`, whose rows are
    /// orthonormal: the traces are then those of `R C Rᵀ` (each view's block
    /// projected), with `R B_v Rᵀ` in place of `B_v` and `R A_v` in place of
    /// `A_v`.
    pub(crate) fn add_view_projected(
        &mut self,
        r: &DMatrix<f64>,
        u: &DMatrix<f64>,
        leverage: &DVector<f64>,
        inflation: &DVector<f64>,
    ) {
        let ru = r * u;
        let a = leverage.component_mul(inflation);
        let b = a.component_mul(inflation);
        let scaled = |d: &DVector<f64>| {
            let mut m = ru.clone();
            for (j, mut column) in m.column_iter_mut().enumerate() {
                column *= d[j];
            }
            m
        };
        let b_v = scaled(&b) * ru.transpose();
        let a_v = scaled(&a) * u.transpose();
        let b_a = &b_v * &a_v;
        let b2 = &b_v * &b_v;
        self.b[0] += b_v.trace();
        self.b[1] += b2.trace();
        self.b[2] += b2.component_mul(&b_v).sum();
        self.m += a_v.transpose() * &a_v;
        self.p1 += a_v.transpose() * &b_a;
        self.p2 += b_a.transpose() * &b_a;
    }

    /// `[tr C, tr C², tr C³]`.
    pub(crate) fn traces(&self) -> [f64; 3] {
        let m2 = &self.m * &self.m;
        [
            self.b[0] - self.m.trace(),
            self.b[1] - 2.0 * self.p1.trace() + m2.trace(),
            self.b[2] - 3.0 * self.p2.trace() + 3.0 * (&self.p1 * &self.m).trace()
                - (&m2 * &self.m).trace(),
        ]
    }
}

/// The upper [`SCATTER_SIGNIFICANCE`] quantile of `Q = zᵀ z` for
/// `z ~ N(0, C)`, from `traces = [tr C, tr C², tr C³]`: `Q`'s cumulants are
/// `tr C`, `2 tr C²` and `8 tr C³`, and `β + α χ²_d` has the same three with
/// `α = tr C³ / tr C²`, `d = (tr C²)³ / (tr C³)²` and `β = tr C − α d`
/// (Pearson's approximation; exact when `C` is a projection). Not finite
/// when `C` is zero.
pub(crate) fn null_quantile(traces: [f64; 3]) -> f64 {
    let [c1, c2, c3] = traces;
    let alpha = c3 / c2;
    let dof = c2 * c2 * c2 / (c3 * c3);
    c1 - alpha * dof + alpha * chi_square_quantile(SCATTER_SIGNIFICANCE, dof)
}
