//! The default backend ([`SolverBackend::TinySolver`]): residuals and
//! Jacobians of an IR by forward-mode automatic differentiation, what its
//! solves spend their time in.
//!
//! A calibration's residual blocks come in runs that read the same parameter
//! blocks through the same chain (the corners one camera sees in one view),
//! so
//!
//! - each parameter block is retracted once per linearization ([`Lifted`]:
//!   its value and the Jacobian of its retraction, as Ceres does);
//! - what a run's residuals share (the camera and the composed pose,
//!   [`Frame`]) is evaluated once per run;
//! - only free coordinates get a derivative direction, [`LANES`] of them per
//!   pass ([`CUSTOM_LANES`] for a residual from outside the crate);
//! - a chain of poses reaches a run's residuals only through the one pose it
//!   composes, so where that saves passes they are differentiated by the six
//!   coordinates of that pose, and the chain rule gives the columns of the
//!   chain's blocks ([`Run::direct`]).
//!
//! Forward-mode derivatives are computed direction by direction with the same
//! operations whatever the other directions are, so but for the chain rule's
//! rounding the result is, bit for bit, that of evaluating each block on its
//! own. The conventions (column order, retractions, fixed coordinates, loss
//! correction) are tiny-solver's, whose own evaluation is the independent
//! reference in `tests`.
//!
//! [`SolverBackend::TinySolver`]: crate::SolverBackend::TinySolver

use std::collections::HashMap;
use std::ops::Range;

use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use nalgebra::{
    Const, DMatrix, DVector, DVectorView, Quaternion, SVector, U1, UnitQuaternion, Vector3, Vector4,
};
use num_dual::{Derivative, DualSVec64};
use rayon::prelude::*;

use crate::Error;
use crate::backend::covariance::{RawLinearization, tangent_dim};
use crate::backend::kernels::{Frame, cam_se3_target};
use crate::backend::lm::LinearizationEngine;
use crate::backend::retraction::retract;
use crate::backend::{BackendSolveOptions, DeferredSolution, SolveEngine, solve_on};
use crate::factors::chain::Pose;
use crate::ir::{
    CUSTOM_LANES, CustomDual, FactorKind, ManifoldKind, ParamBlock, ProblemIR, ResidualBlock,
    RobustLoss,
};

/// Derivative directions per pass over a run of built-in residuals. Fewer
/// repeat the values more often; 12 and 16 measured half as fast, as the
/// compiler no longer keeps the lanes in vector registers.
const LANES: usize = 8;

/// Residual blocks in a run at most: the unit of work a thread takes.
const MAX_RUN: usize = 64;

/// Coordinates of a chain's composed pose: a small rotation and a small
/// translation in the camera frame, `Exp(ω)·R` and `t + τ`.
const POSE_DIM: usize = 6;

/// Solve `ir` from `initial`, linearizing at the solution for a covariance
/// when `linearize` says so.
pub(super) fn solve_with(
    ir: &ProblemIR,
    initial: &HashMap<String, DVector<f64>>,
    opts: &BackendSolveOptions,
    linearize: bool,
) -> Result<DeferredSolution, Error> {
    let engine = Linearizer::new(ir, initial)?;
    solve_on(ir, &engine, engine.values(initial), opts, linearize)
}

/// The loss-free residual and Jacobian of `ir` at `params`, with each IR
/// block's columns; `None` when every coordinate is fixed.
pub(super) fn raw_linearization(
    ir: &ProblemIR,
    params: &HashMap<String, DVector<f64>>,
) -> Result<Option<RawLinearization>, Error> {
    let engine = Linearizer::new(ir, params)?;
    Ok(engine.raw(&engine.values(params)))
}

/// Residual, dense Jacobian and robust cost `Σρ` of `ir` at `initial`, as
/// the shared LM sees them.
#[cfg(test)]
pub(super) fn linearize_at(
    ir: &ProblemIR,
    initial: &HashMap<String, DVector<f64>>,
) -> (DVector<f64>, DMatrix<f64>, f64) {
    use faer_ext::IntoNalgebra;
    let engine = Linearizer::new(ir, initial).expect("compile IR");
    let x = engine.values(initial);
    let (r, j) = engine.linearize(&x);
    (
        r.as_ref().into_nalgebra().column(0).clone_owned(),
        j.to_dense().as_ref().into_nalgebra().clone_owned(),
        engine.cost(&x),
    )
}

/// Consecutive residual blocks that read the same parameter blocks through
/// the same [`Frame`].
struct Run {
    /// Its residual blocks, by index in the IR.
    blocks: Range<usize>,
    /// First row of its first block.
    row: usize,
    /// Residual dimension of each block.
    dim: usize,
    /// The free coordinates its blocks read, in column order within each
    /// parameter block.
    lanes: Vec<Lane>,
    /// The first `direct` lanes are derivative directions of the residuals
    /// themselves; the others, all of the chain's pose blocks, are directions
    /// of the composed pose. All are direct unless this saves a pass.
    direct: usize,
}

/// One derivative direction of a run: a free tangent coordinate.
struct Lane {
    /// Parameter block, by index in the IR.
    param: usize,
    /// Tangent coordinate within it.
    tangent: usize,
    /// Position in the Jacobian's values of the run's first row in this
    /// coordinate's column; its other rows follow.
    start: usize,
}

/// A parameter block's value and the Jacobian (ambient × tangent) of its
/// retraction there; no Jacobian for a block whose tangent coordinates are
/// its components.
struct Lifted {
    value: DVector<f64>,
    jacobian: Option<DMatrix<f64>>,
}

/// An IR compiled for repeated evaluation. The state of a solve holds each
/// block's value, by index in the IR.
pub(super) struct Linearizer<'ir> {
    ir: &'ir ProblemIR,
    runs: Vec<Run>,
    rows: usize,
    /// Per parameter block, the Jacobian column of each tangent coordinate:
    /// `None` for a fixed one, and for every one of a block no residual reads.
    columns: Vec<Vec<Option<usize>>>,
    /// Number of free coordinates.
    free: usize,
    /// The blocks the solve can move, by name: the order their norms are
    /// summed in.
    by_name: Vec<usize>,
    pattern: SymbolicSparseColMat<usize>,
}

/// Whether `block` moves on its manifold: a manifold block is free whole or
/// held whole, and a held one keeps its stored value.
fn on_manifold(block: &ParamBlock) -> bool {
    block.manifold != ManifoldKind::Euclidean && block.fixed.is_empty()
}

impl<'ir> Linearizer<'ir> {
    /// Plan the evaluation of `ir`, checked together with its initial values.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for an invalid IR or initial value, or a
    /// partly fixed manifold block.
    pub(super) fn new(
        ir: &'ir ProblemIR,
        initial: &HashMap<String, DVector<f64>>,
    ) -> Result<Self, Error> {
        ir.validate()?;
        ir.check_initial(initial)?;
        for param in &ir.params {
            if param.manifold != ManifoldKind::Euclidean
                && !param.fixed.is_empty()
                && !param.fixed.is_all_fixed(param.dim)
            {
                return Err(Error::invalid_input(format!(
                    "tiny-solver cannot partially fix {:?} manifold {}",
                    param.manifold, param.name
                )));
            }
        }

        // Columns in the order the residuals first read each block.
        let mut columns: Vec<Vec<Option<usize>>> = ir
            .params
            .iter()
            .map(|block| vec![None; tangent_dim(block.manifold, block.dim)])
            .collect();
        let mut seen = vec![false; ir.params.len()];
        let mut free = 0;
        for id in ir.residuals.iter().flat_map(|r| &r.params) {
            if std::mem::replace(&mut seen[id.0], true) {
                continue;
            }
            let block = &ir.params[id.0];
            let held = block.manifold != ManifoldKind::Euclidean && !on_manifold(block);
            for (i, column) in columns[id.0].iter_mut().enumerate() {
                if !held && !block.fixed.contains(i) {
                    *column = Some(free);
                    free += 1;
                }
            }
        }

        // Runs, and per run the free coordinates it reads.
        let mut runs: Vec<Run> = Vec::new();
        let mut rows = 0;
        for (b, residual) in ir.residuals.iter().enumerate() {
            let continues = runs.last().is_some_and(|run| {
                let first = &ir.residuals[run.blocks.start];
                run.blocks.len() < MAX_RUN
                    && first.params == residual.params
                    && share_frame(&first.factor, &residual.factor)
            });
            if continues {
                runs.last_mut().expect("a run to continue").blocks.end = b + 1;
            } else {
                let mut lanes: Vec<Lane> = Vec::new();
                for (slot, id) in residual.params.iter().enumerate() {
                    // A block read twice has one set of columns.
                    if residual.params[..slot].contains(id) {
                        continue;
                    }
                    for (tangent, column) in columns[id.0].iter().enumerate() {
                        if column.is_some() {
                            lanes.push(Lane {
                                param: id.0,
                                tangent,
                                start: 0,
                            });
                        }
                    }
                }
                let direct = split_chain(residual, &mut lanes);
                runs.push(Run {
                    blocks: b..b + 1,
                    row: rows,
                    dim: residual.residual_dim,
                    lanes,
                    direct,
                });
            }
            rows += residual.residual_dim;
        }

        // The pattern, column by column: the runs are in row order.
        let column_of =
            |lane: &Lane| columns[lane.param][lane.tangent].expect("a lane is a free coordinate");
        let mut col_ptr = vec![0_usize; free + 1];
        for run in &runs {
            for lane in &run.lanes {
                col_ptr[column_of(lane) + 1] += run.blocks.len() * run.dim;
            }
        }
        for c in 0..free {
            col_ptr[c + 1] += col_ptr[c];
        }
        let mut row_idx = vec![0_usize; col_ptr[free]];
        let mut next = col_ptr.clone();
        for run in &mut runs {
            let height = run.blocks.len() * run.dim;
            for lane in &mut run.lanes {
                let column = column_of(lane);
                lane.start = next[column];
                next[column] += height;
                for (i, row) in row_idx[lane.start..next[column]].iter_mut().enumerate() {
                    *row = run.row + i;
                }
            }
        }
        let pattern = SymbolicSparseColMat::new_checked(rows, free, col_ptr, None, row_idx);

        let mut by_name: Vec<usize> = (0..ir.params.len())
            .filter(|&p| columns[p].iter().any(Option::is_some))
            .collect();
        by_name.sort_unstable_by_key(|&p| &ir.params[p].name);

        Ok(Self {
            ir,
            runs,
            rows,
            columns,
            free,
            by_name,
            pattern,
        })
    }

    /// Whether the solve can move parameter block `p`.
    fn varies(&self, p: usize) -> bool {
        self.columns[p].iter().any(Option::is_some)
    }

    /// The block values of `params`, by index in the IR.
    pub(super) fn values(&self, params: &HashMap<String, DVector<f64>>) -> Vec<DVector<f64>> {
        self.ir
            .params
            .iter()
            .map(|block| params[&block.name].clone())
            .collect()
    }

    /// The values a run's blocks read, in slot order.
    fn inputs(&self, run: &Run, x: &[DVector<f64>]) -> Vec<DVector<f64>> {
        self.ir.residuals[run.blocks.start]
            .params
            .iter()
            .map(|id| x[id.0].clone())
            .collect()
    }

    /// Calls `f` with each of the run's residuals at `params`, in order, and
    /// its loss.
    fn each_residual(
        &self,
        run: &Run,
        params: &[DVector<f64>],
        mut f: impl FnMut(&[f64], RobustLoss),
    ) {
        let blocks = &self.ir.residuals[run.blocks.clone()];
        if let FactorKind::Custom(custom) = &blocks[0].factor {
            debug_assert_eq!(blocks.len(), 1);
            f(custom.factor.eval_f64(params).as_slice(), blocks[0].loss);
            return;
        }
        let pose = cam_se3_target(&blocks[0].factor, params);
        let frame = Frame::new(&blocks[0].factor, params, pose);
        let mut residual = Vec::with_capacity(run.dim);
        for block in blocks {
            residual.clear();
            frame.eval(&block.factor, &mut residual);
            f(&residual, block.loss);
        }
    }

    /// The residual and Jacobian at `x`, with the robust losses folded in
    /// (each block scaled by `√ρ′`, as in Ceres) when `losses` is set. A
    /// residual with a derivative that is not finite is NaN.
    fn evaluate(
        &self,
        x: &[DVector<f64>],
        losses: bool,
    ) -> (faer::Mat<f64>, SparseColMat<usize, f64>) {
        let lifted: Vec<Option<Lifted>> = self
            .ir
            .params
            .iter()
            .zip(x)
            .enumerate()
            .map(|(p, (block, x))| self.varies(p).then(|| lift(block, x)))
            .collect();
        let per_run: Vec<(Vec<f64>, Vec<f64>)> = self
            .runs
            .par_iter()
            .map(|run| self.linearize_run(run, x, &lifted, losses))
            .collect();

        let mut residual = faer::Mat::<f64>::zeros(self.rows, 1);
        let mut values = vec![0.0; self.pattern.row_idx().len()];
        let rows = residual.col_as_slice_mut(0);
        for (run, (r, j)) in self.runs.iter().zip(&per_run) {
            rows[run.row..run.row + r.len()].copy_from_slice(r);
            for (lane, column) in run.lanes.iter().zip(j.chunks_exact(r.len())) {
                values[lane.start..lane.start + r.len()].copy_from_slice(column);
            }
        }
        let jacobian = SparseColMat::new(self.pattern.clone(), values);
        (residual, jacobian)
    }

    /// The run's stacked residual and its dense Jacobian, one column of the
    /// run's rows per lane.
    fn linearize_run(
        &self,
        run: &Run,
        x: &[DVector<f64>],
        lifted: &[Option<Lifted>],
        losses: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let blocks = &self.ir.residuals[run.blocks.clone()];
        let height = blocks.len() * run.dim;
        let mut residual = vec![0.0; height];
        // The columns of the direct lanes, then those of the pose's coordinates.
        let (direct, chain) = run.lanes.split_at(run.direct);
        let columns = direct.len() + if chain.is_empty() { 0 } else { POSE_DIM };
        let mut jacobian = vec![0.0; height * columns];

        // One pass always runs, for the residual: also at dual numbers, whose
        // real part may round differently from plain numbers' (a quotient is a
        // product with the reciprocal).
        if let FactorKind::Custom(custom) = &blocks[0].factor {
            debug_assert_eq!(blocks.len(), 1);
            for (pass, lanes) in passes::<CUSTOM_LANES>(&run.lanes).enumerate() {
                let inputs: Vec<DVector<CustomDual>> = self.dual_inputs(run, lanes, x, lifted);
                let r = custom.factor.eval_dual(&inputs);
                assert_eq!(
                    r.len(),
                    run.dim,
                    "a custom residual returns as many values as it declares"
                );
                let at = pass * CUSTOM_LANES * height;
                store(
                    r.as_slice(),
                    lanes.len(),
                    height,
                    0,
                    &mut residual,
                    &mut jacobian[at..],
                );
            }
        } else {
            let moves = (!chain.is_empty()).then(|| self.chain_pose(run, chain, x, lifted));
            let mut r = Vec::with_capacity(run.dim);
            for first in (0..columns.max(1)).step_by(LANES) {
                let used = LANES.min(columns - first);
                let lanes = &direct[first.min(direct.len())..(first + used).min(direct.len())];
                let inputs: Vec<DVector<DualSVec64<LANES>>> =
                    self.dual_inputs(run, lanes, x, lifted);
                let at = first * height;
                beside_dual_ops::<LANES, _>(|| {
                    let factor = &blocks[0].factor;
                    let pose = match &moves {
                        Some((pose, _)) => Some(moving_pose(pose, first, direct.len())),
                        None => cam_se3_target(factor, &inputs),
                    };
                    let frame = Frame::new(factor, &inputs, pose);
                    for (k, block) in blocks.iter().enumerate() {
                        r.clear();
                        frame.eval(&block.factor, &mut r);
                        let row = k * run.dim;
                        store(&r, used, height, row, &mut residual, &mut jacobian[at..]);
                    }
                });
            }
            if let Some((_, moves)) = moves {
                if moves.iter().flatten().any(|d| !d.is_finite()) {
                    residual.fill(f64::NAN);
                }
                let by_pose = jacobian.split_off(direct.len() * height);
                jacobian.extend(chain_columns(&by_pose, &moves, height));
            }
        }

        if losses {
            for (k, block) in blocks.iter().enumerate() {
                if block.loss == RobustLoss::None {
                    continue;
                }
                let rows = k * run.dim..(k + 1) * run.dim;
                // The losses have `ρ″ ≤ 0`, where the clamped correction
                // scales the residual and its Jacobian by `√ρ′` alone.
                let scale = block
                    .loss
                    .rho_prime(squared_norm(&residual[rows.clone()]))
                    .sqrt();
                for column in jacobian.chunks_exact_mut(height) {
                    column[rows.clone()].iter_mut().for_each(|v| *v *= scale);
                }
                residual[rows].iter_mut().for_each(|v| *v *= scale);
            }
        }
        (residual, jacobian)
    }

    /// The pose the run's chain composes at `x`, and how it moves with each
    /// of `lanes`: the derivative of its [`POSE_DIM`] coordinates.
    fn chain_pose(
        &self,
        run: &Run,
        lanes: &[Lane],
        x: &[DVector<f64>],
        lifted: &[Option<Lifted>],
    ) -> (Pose<f64>, Vec<[f64; POSE_DIM]>) {
        let factor = &self.ir.residuals[run.blocks.start].factor;
        let mut value = None;
        let mut moves = Vec::with_capacity(lanes.len());
        for lanes in lanes.chunks(LANES) {
            let inputs: Vec<DVector<DualSVec64<LANES>>> = self.dual_inputs(run, lanes, x, lifted);
            let (q, t) = beside_dual_ops::<LANES, _>(|| cam_se3_target(factor, &inputs))
                .expect("a factor with a chain");
            let q = q.into_inner().coords;
            let eps = |v: DualSVec64<LANES>| v.eps.unwrap_generic(Const::<LANES>, U1);
            let (dq, dt) = (q.map(eps), t.map(eps));
            let pose = value.get_or_insert_with(|| {
                let q = Quaternion::from(q.map(|v| v.re));
                (UnitQuaternion::new_unchecked(q), t.map(|v| v.re))
            });
            for lane in 0..lanes.len() {
                // Exp(ω)·q moves q by (0, ω/2)·q, so ω is twice the
                // imaginary part of dq·q⁻¹.
                let dq = Quaternion::from(Vector4::from_fn(|i, _| dq[i][lane]));
                let w = (dq * pose.0.conjugate().into_inner()).imag() * 2.0;
                moves.push([w.x, w.y, w.z, dt[0][lane], dt[1][lane], dt[2][lane]]);
            }
        }
        (value.expect("a lane"), moves)
    }

    /// The run's blocks as dual numbers with the directions `lanes`.
    fn dual_inputs<const N: usize>(
        &self,
        run: &Run,
        lanes: &[Lane],
        x: &[DVector<f64>],
        lifted: &[Option<Lifted>],
    ) -> Vec<DVector<DualSVec64<N>>> {
        self.ir.residuals[run.blocks.start]
            .params
            .iter()
            .map(|id| {
                let Some(lift) = &lifted[id.0] else {
                    return x[id.0].map(DualSVec64::from_re);
                };
                if lanes.iter().all(|lane| lane.param != id.0) {
                    return lift.value.map(DualSVec64::from_re);
                }
                DVector::from_fn(lift.value.len(), |i, _| {
                    let mut eps = SVector::<f64, N>::zeros();
                    for (lane, eps) in lanes.iter().zip(eps.iter_mut()) {
                        if lane.param == id.0 {
                            *eps = match &lift.jacobian {
                                Some(jacobian) => jacobian[(i, lane.tangent)],
                                None => f64::from(u8::from(i == lane.tangent)),
                            };
                        }
                    }
                    DualSVec64::new(lift.value[i], Derivative::some(eps))
                })
            })
            .collect()
    }

    /// The loss-free linearization at `x` with each block's columns; `None`
    /// when every coordinate is fixed.
    fn raw(&self, x: &[DVector<f64>]) -> Option<RawLinearization> {
        if self.free == 0 {
            return None;
        }
        let (residual, jacobian) = self.evaluate(x, false);
        Some(RawLinearization {
            residual,
            jacobian,
            columns: self.columns.clone(),
        })
    }
}

/// `pose` with its [`POSE_DIM`] coordinates as the derivative directions
/// `at..at + POSE_DIM`, those of the pass that starts at direction `first`.
#[inline]
fn moving_pose<const N: usize>(
    (rotation, translation): &Pose<f64>,
    first: usize,
    at: usize,
) -> Pose<DualSVec64<N>> {
    let lane = |coordinate: usize| (at + coordinate).checked_sub(first).filter(|&l| l < N);
    let along = |lane: usize, d: f64| {
        Derivative::some(SVector::<f64, N>::from_fn(
            |i, _| if i == lane { d } else { 0.0 },
        ))
    };
    let mut dq = [Derivative::none(); 4];
    let mut dt = [Derivative::none(); 3];
    for (axis, dt) in dt.iter_mut().enumerate() {
        if let Some(lane) = lane(axis) {
            let half = Quaternion::from_imag(Vector3::ith(axis, 0.5));
            let moved = half * rotation.quaternion();
            for (dq, &d) in dq.iter_mut().zip(moved.coords.iter()) {
                *dq += along(lane, d);
            }
        }
        if let Some(lane) = lane(3 + axis) {
            *dt = along(lane, 1.0);
        }
    }
    let q = Vector4::from_fn(|i, _| DualSVec64::new(rotation.coords[i], dq[i]));
    let t = Vector3::from_fn(|i, _| DualSVec64::new(translation[i], dt[i]));
    (UnitQuaternion::new_unchecked(Quaternion::from(q)), t)
}

/// The columns, `height` rows each, of the coordinates that move a chain's
/// pose by `moves`, from its own [`POSE_DIM`] columns `by_pose`.
fn chain_columns(by_pose: &[f64], moves: &[[f64; POSE_DIM]], height: usize) -> Vec<f64> {
    let mut columns = vec![0.0; height * moves.len()];
    for (column, step) in columns.chunks_exact_mut(height).zip(moves) {
        for (by_coordinate, step) in by_pose.chunks_exact(height).zip(step) {
            for (out, d) in column.iter_mut().zip(by_coordinate) {
                *out += step * d;
            }
        }
    }
    columns
}

/// Moves the lanes of the pose blocks of `residual`'s chain behind the others,
/// where differentiating by the pose they compose takes fewer passes, and
/// returns how many stay in front ([`Run::direct`]).
fn split_chain(residual: &ResidualBlock, lanes: &mut [Lane]) -> usize {
    let shares_pose = matches!(
        residual.factor,
        FactorKind::ReprojPoint { .. }
            | FactorKind::LaserPointToPlane { .. }
            | FactorKind::LaserLineDistance { .. }
    );
    if !shares_pose {
        return lanes.len();
    }
    // The chain's blocks are the poses and the correction of the robot's.
    let slots = residual.factor.param_layout();
    let in_chain = |lane: &Lane| {
        let mut read = residual.params.iter().zip(&slots);
        read.any(|(id, slot)| {
            id.0 == lane.param && (slot.manifold == ManifoldKind::SE3 || slot.role == "robot_delta")
        })
    };
    let direct = lanes.iter().filter(|lane| !in_chain(lane)).count();
    if (direct + POSE_DIM).div_ceil(LANES) >= lanes.len().div_ceil(LANES) {
        return lanes.len();
    }
    lanes.sort_by_key(|lane| in_chain(lane));
    direct
}

/// Runs `f`, which computes with [`DualSVec64<N>`], compiled where the
/// operators of that type are.
///
/// num-dual's operators on the derivative part are generic and not
/// `#[inline]`, so rustc compiles them once, in the codegen unit of the
/// module that defines them. With several units per crate, the default of a
/// `release` profile, a loop in any other unit calls each `+` and `-`, and a
/// solve takes about twice as long. rustc puts a trait's method in the unit of
/// its `Self` type's module, and compiles closures and `#[inline]` functions
/// again in each unit that uses them: so `f`, and what it calls that is
/// `#[inline]`, are compiled in the operators' unit, which then inlines them.
/// The residuals of this crate and the camera models of
/// `vision-calibration-core` are `#[inline]` for this.
///
/// It decides where code is compiled, not what it computes. If rustc comes
/// to partition crates in another way, solves get slower, not wrong.
fn beside_dual_ops<const N: usize, R>(f: impl FnOnce() -> R) -> R {
    Derivative::<f64, f64, Const<N>, U1>::run(f)
}

/// The method that [`beside_dual_ops`] places.
trait Beside {
    // Inlined, it would take `f` back to its caller's unit.
    #[inline(never)]
    fn run<R>(f: impl FnOnce() -> R) -> R {
        f()
    }
}

impl<const N: usize> Beside for Derivative<f64, f64, Const<N>, U1> {}

impl LinearizationEngine for Linearizer<'_> {
    type State = Vec<DVector<f64>>;

    fn free_dim(&self) -> usize {
        self.free
    }

    fn linearize(&self, x: &Self::State) -> (faer::Mat<f64>, SparseColMat<usize, f64>) {
        self.evaluate(x, true)
    }

    /// `x ⊕ dx`, clamped to the bounds; fixed components keep their value.
    fn retract(&self, x: &Self::State, dx: &DVector<f64>) -> Vec<DVector<f64>> {
        self.ir
            .params
            .iter()
            .zip(x)
            .zip(&self.columns)
            .map(|((block, x), columns)| {
                if columns.iter().all(Option::is_none) {
                    return x.clone();
                }
                let tangent = DVector::from_iterator(
                    columns.len(),
                    columns.iter().map(|c| c.map_or(0.0, |c| dx[c])),
                );
                let mut moved = retract(block.manifold, x, &tangent);
                for bound in block.bounds.iter().flatten() {
                    moved[bound.idx] = moved[bound.idx].max(bound.lower).min(bound.upper);
                }
                for i in block.fixed.iter() {
                    moved[i] = x[i];
                }
                moved
            })
            .collect()
    }

    /// `‖x‖` over the blocks the solve can move, summed in name order.
    fn norm(&self, x: &Self::State) -> f64 {
        self.by_name
            .iter()
            .map(|&p| x[p].norm_squared())
            .sum::<f64>()
            .sqrt()
    }

    /// The free coordinates of `x` on a bound, by Jacobian column, each with
    /// `true` for its upper bound. Bounds count on a Euclidean block, whose
    /// tangent coordinates are its components.
    fn on_bounds(&self, x: &Self::State) -> Vec<(usize, bool)> {
        let mut out = Vec::new();
        for &p in &self.by_name {
            let block = &self.ir.params[p];
            if block.manifold != ManifoldKind::Euclidean {
                continue;
            }
            for (i, column) in self.columns[p].iter().enumerate() {
                // The last bound given for a component is the one that holds.
                let bound = block.bounds.iter().flatten().rfind(|b| b.idx == i);
                if let (Some(column), Some(bound)) = (*column, bound) {
                    if x[p][i] <= bound.lower {
                        out.push((column, false));
                    } else if x[p][i] >= bound.upper {
                        out.push((column, true));
                    }
                }
            }
        }
        out
    }

    /// The robust objective `Σᵢ ρᵢ(‖rᵢ‖²)` at `x`, summed in block order.
    fn cost(&self, x: &Self::State) -> f64 {
        let per_run: Vec<Vec<f64>> = self
            .runs
            .par_iter()
            .map(|run| {
                let params = self.inputs(run, x);
                let mut costs = Vec::with_capacity(run.blocks.len());
                self.each_residual(run, &params, |residual, loss| {
                    costs.push(loss.rho(squared_norm(residual)));
                });
                costs
            })
            .collect();
        per_run.iter().flatten().sum()
    }
}

impl SolveEngine for Linearizer<'_> {
    const NAME: &'static str = "tiny-solver";

    fn read_back(&self, ir: &ProblemIR, x: &Self::State) -> HashMap<String, DVector<f64>> {
        ir.params
            .iter()
            .zip(x)
            .map(|(block, value)| (block.name.clone(), value.clone()))
            .collect()
    }

    fn raw_at(&self, _ir: &ProblemIR, x: &Self::State) -> Option<RawLinearization> {
        self.raw(x)
    }

    fn raw_linearization(
        ir: &ProblemIR,
        params: &HashMap<String, DVector<f64>>,
    ) -> Result<Option<RawLinearization>, Error> {
        raw_linearization(ir, params)
    }
}

/// Whether two factors over the same parameter blocks have the same
/// [`Frame`].
fn share_frame(a: &FactorKind, b: &FactorKind) -> bool {
    match (a, b) {
        (
            FactorKind::ReprojPoint {
                model: model_a,
                chain: chain_a,
                cover: cover_a,
                blur: blur_a,
                ..
            },
            FactorKind::ReprojPoint {
                model: model_b,
                chain: chain_b,
                cover: cover_b,
                blur: blur_b,
                ..
            },
        ) => {
            model_a == model_b
                && chain_a == chain_b
                && cover_a == cover_b
                && blur_a.is_some() == blur_b.is_some()
        }
        (
            FactorKind::LaserPointToPlane {
                model: model_a,
                chain: chain_a,
                surface: surface_a,
                bend: bend_a,
                ..
            },
            FactorKind::LaserPointToPlane {
                model: model_b,
                chain: chain_b,
                surface: surface_b,
                bend: bend_b,
                ..
            },
        )
        | (
            FactorKind::LaserLineDistance {
                model: model_a,
                chain: chain_a,
                surface: surface_a,
                bend: bend_a,
                ..
            },
            FactorKind::LaserLineDistance {
                model: model_b,
                chain: chain_b,
                surface: surface_b,
                bend: bend_b,
                ..
            },
        ) => model_a == model_b && chain_a == chain_b && surface_a == surface_b && bend_a == bend_b,
        _ => false,
    }
}

/// `lanes`, `N` at a time; one empty pass for none.
fn passes<const N: usize>(lanes: &[Lane]) -> impl Iterator<Item = &[Lane]> {
    let empty: Option<&[Lane]> = lanes.is_empty().then_some(&[]);
    lanes.chunks(N).chain(empty)
}

fn squared_norm(r: &[f64]) -> f64 {
    DVectorView::from_slice(r, r.len()).norm_squared()
}

/// Write one block's residual to `residual[row..]` and its first `lanes`
/// derivatives to the same rows of `columns`, `height` apart; NaN where a
/// derivative is not finite.
#[inline]
fn store<const N: usize>(
    r: &[DualSVec64<N>],
    lanes: usize,
    height: usize,
    row: usize,
    residual: &mut [f64],
    columns: &mut [f64],
) {
    for (i, value) in r.iter().enumerate() {
        let eps = value.eps.unwrap_generic(Const::<N>, Const::<1>);
        let finite = eps.iter().take(lanes).all(|d| d.is_finite());
        if finite {
            // A NaN of an earlier pass stays.
            if !residual[row + i].is_nan() {
                residual[row + i] = value.re;
            }
        } else {
            residual[row + i] = f64::NAN;
        }
        for (lane, &d) in eps.iter().take(lanes).enumerate() {
            columns[lane * height + row + i] = d;
        }
    }
}

/// `block`'s value at `x` and its retraction's Jacobian: [`retract`] at dual
/// numbers, `N` tangent directions per pass.
fn lift(block: &ParamBlock, x: &DVector<f64>) -> Lifted {
    if !on_manifold(block) {
        return Lifted {
            value: x.clone(),
            jacobian: None,
        };
    }
    // Two passes of 4 for a pose take 0.6 of the time of one of 6 or 8.
    const N: usize = 4;
    let tangent = tangent_dim(block.manifold, block.dim);
    let base = x.map(DualSVec64::<N>::from_re);
    let mut value = x.clone();
    let mut jacobian = DMatrix::zeros(x.len(), tangent);
    for first in (0..tangent).step_by(N) {
        let mut step = DVector::from_element(tangent, DualSVec64::from_re(0.0));
        for (lane, coordinate) in step.iter_mut().skip(first).take(N).enumerate() {
            coordinate.eps = Derivative::derivative_generic(Const::<N>, Const::<1>, lane);
        }
        let moved = retract(block.manifold, &base, &step);
        for (i, dual) in moved.iter().enumerate() {
            value[i] = dual.re;
            let eps = dual.eps.unwrap_generic(Const::<N>, Const::<1>);
            for (lane, &d) in eps.iter().take(tangent - first).enumerate() {
                jacobian[(i, first + lane)] = d;
            }
        }
    }
    Lifted {
        value,
        jacobian: Some(jacobian),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZero;
    use std::sync::Arc;

    use tiny_solver::factors::{Factor, FactorImpl};
    use tiny_solver::loss_functions::{ArctanLoss, CauchyLoss, HuberLoss, Loss};
    use tiny_solver::manifold::se3::SE3Manifold;
    use tiny_solver::manifold::so3::QuaternionManifold;
    use tiny_solver::manifold::{AutoDiffManifold, Manifold};
    use tiny_solver::problem::Problem;
    use tiny_solver::{GaussNewtonOptimizer, Optimizer};

    use super::*;
    use crate::backend::kernels::Kernel;
    use crate::backend::parity_tests::{
        all_factors, bent_laser_factors, covered_laser_factors, fixture,
    };
    use crate::backend::{lm, s2};
    use crate::ir::{
        BlurCoupling, Bound, CoverRefraction, CustomFactor, CustomNoise, CustomResidual, FixedMask,
        HandeyeMode, LaserChain, LaserSurface, ParamId, ReprojChain, ResidualBlock, SheetBend,
    };
    use nalgebra::RealField;
    use vision_calibration_core::ResidualKind;

    /// The kernel in a frame of its own, as the linearizer evaluates it.
    impl<T: RealField> Factor<T> for Kernel {
        fn residual_func(&self, params: &[DVector<T>]) -> DVector<T> {
            let pose = cam_se3_target(self.factor(), params);
            let mut residual = Vec::new();
            Frame::new(self.factor(), params, pose).eval(self.factor(), &mut residual);
            DVector::from_vec(residual)
        }
    }

    impl<T: RealField> Factor<T> for Mixed {
        fn residual_func(&self, params: &[DVector<T>]) -> DVector<T> {
            self.eval(params)
        }
    }

    /// tiny-solver has no manifold of unit vectors: this is ours, so only
    /// its use is compared.
    struct UnitVectors;
    impl<T: RealField> AutoDiffManifold<T> for UnitVectors {
        fn plus(&self, x: DVectorView<T>, delta: DVectorView<T>) -> DVector<T> {
            let moved = s2::plus(
                &x.fixed_rows::<3>(0).into_owned(),
                &delta.fixed_rows::<2>(0).into_owned(),
            );
            DVector::from_column_slice(moved.as_slice())
        }
        fn minus(&self, _: DVectorView<T>, _: DVectorView<T>) -> DVector<T> {
            unimplemented!("no solve takes a logarithm")
        }
    }
    impl Manifold for UnitVectors {
        fn tangent_size(&self) -> NonZero<usize> {
            NonZero::new(2).expect("two")
        }
    }

    /// `ir` as a tiny-solver problem, whose own evaluation is the reference;
    /// a custom residual in it is [`Mixed`].
    fn tiny_problem(ir: &ProblemIR) -> Problem {
        let mut problem = Problem::new();
        for param in &ir.params {
            let manifold: Option<Arc<dyn Manifold + Sync + Send>> = match param.manifold {
                ManifoldKind::Euclidean => None,
                ManifoldKind::SE3 => Some(Arc::new(SE3Manifold)),
                ManifoldKind::SO3 => Some(Arc::new(QuaternionManifold)),
                ManifoldKind::S2 => Some(Arc::new(UnitVectors)),
            };
            if let Some(manifold) = manifold.filter(|_| param.fixed.is_empty()) {
                problem.set_variable_manifold(&param.name, manifold);
            }
            for i in param.fixed.iter() {
                problem.fix_variable(&param.name, i);
            }
            for bound in param.bounds.iter().flatten() {
                problem.set_variable_bounds(&param.name, bound.idx, bound.lower, bound.upper);
            }
        }
        for residual in &ir.residuals {
            let names: Vec<&str> = residual
                .params
                .iter()
                .map(|id| ir.params[id.0].name.as_str())
                .collect();
            let factor: Box<dyn FactorImpl + Send> = match &residual.factor {
                FactorKind::Custom(custom) => {
                    let sizes = custom.factor.block_dims().try_into();
                    Box::new(Mixed(sizes.expect("two blocks")))
                }
                factor => Box::new(Kernel::new(factor).expect("a built-in factor")),
            };
            let loss: Option<Box<dyn Loss + Send>> = match residual.loss {
                RobustLoss::None => None,
                RobustLoss::Huber { scale } => Some(Box::new(HuberLoss::new(scale))),
                RobustLoss::Cauchy { scale } => Some(Box::new(CauchyLoss::new(scale))),
                RobustLoss::Arctan { scale } => Some(Box::new(ArctanLoss::new(scale))),
            };
            problem.add_residual_block(residual.residual_dim, &names, factor, loss);
        }
        problem
    }

    /// The bits of `values`, but for the sign of a zero: a pass with other
    /// neighbours in it may write `-0` where tiny-solver's writes `0`.
    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| (v + 0.0).to_bits()).collect()
    }

    /// The cost, residual, Jacobian and step of `ir` are tiny-solver's own,
    /// to the last bit (but for the sign of a zero); the Jacobian only to
    /// rounding when a run takes its chain's columns by the chain rule, which
    /// the result tells.
    fn assert_as_tiny_solver(
        ir: &ProblemIR,
        initial: &HashMap<String, DVector<f64>>,
        what: &str,
    ) -> bool {
        let ours = Linearizer::new(ir, initial).expect("compile the IR");
        let x = ours.values(initial);
        let problem = tiny_problem(ir);
        let blocks = problem.initialize_parameter_blocks(initial);
        let columns = problem.get_variable_name_to_col_idx_dict(&blocks);
        assert_eq!(ours.cost(&x), problem.compute_cost(&blocks), "cost: {what}");
        let symbolic = problem.build_symbolic_structure(&blocks, ours.free_dim(), &columns);
        let (r, j) = ours.linearize(&x);
        let (r_ref, j_ref) = problem.compute_residual_and_jacobian(&blocks, &columns, &symbolic);
        assert_eq!(
            bits(r.col_as_slice(0)),
            bits(r_ref.col_as_slice(0)),
            "residual: {what}"
        );
        assert_eq!(j.symbolic().col_ptr(), j_ref.symbolic().col_ptr(), "{what}");
        assert_eq!(j.symbolic().row_idx(), j_ref.symbolic().row_idx(), "{what}");
        let by_pose = ours.runs.iter().any(|run| run.direct < run.lanes.len());
        if !by_pose {
            assert_eq!(bits(j.val()), bits(j_ref.val()), "Jacobian: {what}");
        } else {
            let largest = j_ref.val().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (ours, theirs) in j.val().iter().zip(j_ref.val()) {
                let error = (ours - theirs).abs();
                assert!(
                    error <= 1e-13 * largest,
                    "Jacobian: {error:e} of {largest:e}, {what}"
                );
            }
        }

        let dx = DVector::from_fn(ours.free_dim(), |i, _| 0.03 * ((i * 7 % 11) as f64 - 5.0));
        let mut moved = blocks;
        GaussNewtonOptimizer::new().apply_dx2(&dx, &mut moved, &columns);
        for (block, value) in ir.params.iter().zip(ours.retract(&x, &dx)) {
            assert_eq!(value, moved[&block.name].params, "{} {what}", block.name);
        }
        by_pose
    }

    /// `factor` with its own point or pixel moved by `k`.
    fn nudged(factor: &FactorKind, k: usize) -> FactorKind {
        let mut factor = factor.clone();
        let d = k as f64;
        match &mut factor {
            FactorKind::ReprojPoint { pw, uv, blur, .. } => {
                pw[0] += 0.003 * d;
                uv[1] -= 1.7 * d;
                if let Some(blur) = blur {
                    blur.sigma_px += 0.1 * d;
                }
            }
            FactorKind::LaserPointToPlane { laser_pixel, .. }
            | FactorKind::LaserLineDistance { laser_pixel, .. } => laser_pixel[0] += 2.3 * d,
            _ => {}
        }
        factor
    }

    /// The blocks of `factor` in `ir`, their values moved a little by `view`;
    /// blocks after the first `shared` ones are the view's own.
    fn view_blocks(
        ir: &mut ProblemIR,
        initial: &mut HashMap<String, DVector<f64>>,
        factor: &FactorKind,
        view: usize,
        shared: usize,
    ) -> Vec<ParamId> {
        factor
            .param_layout()
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                let own = if i < shared { 0 } else { view };
                let name = format!("{}_{i}/{own}", slot.role);
                if let Some(known) = ir.param_by_name(&name) {
                    return known;
                }
                let mut value = match slot.role {
                    "blur_shift" => DVector::from_row_slice(&[0.2, -0.1]),
                    role => fixture(role, slot.dim),
                };
                if slot.manifold == ManifoldKind::Euclidean {
                    value *= 1.0 + 0.01 * own as f64;
                }
                // Hold some components, one manifold block and the thickness.
                let fixed = match slot.role {
                    "distortion" if slot.dim > 2 => FixedMask::fix_indices(&[1, slot.dim - 1]),
                    "extrinsics" | "cover_thickness" => FixedMask::all_fixed(slot.dim),
                    _ => FixedMask::all_free(),
                };
                let bounds = (slot.role == "intrinsics").then(|| {
                    vec![Bound {
                        idx: 2,
                        lower: value[2] - 0.01,
                        upper: value[2] + 0.01,
                    }]
                });
                initial.insert(name.clone(), value);
                ir.add_param_block(name, slot.dim, slot.manifold, fixed, bounds)
            })
            .collect()
    }

    /// Covered and blur-shifted variants of the plain reprojections.
    fn covered_and_blurred(factors: &[FactorKind]) -> Vec<FactorKind> {
        let mut out = Vec::new();
        for factor in factors {
            for (thick, blurred) in [(true, false), (false, true), (true, true)] {
                let mut factor = factor.clone();
                if let FactorKind::ReprojPoint { cover, blur, .. } = &mut factor {
                    *cover = thick.then_some(CoverRefraction {
                        refractive_index: 1.5,
                    });
                    *blur = blurred.then_some(BlurCoupling { sigma_px: 0.8 });
                    out.push(factor);
                }
            }
        }
        out
    }

    #[test]
    fn every_factor_evaluates_as_in_tiny_solver() {
        let mut factors = all_factors();
        factors.extend(covered_and_blurred(&factors));
        factors.extend(covered_laser_factors());
        factors.extend(bent_laser_factors());
        let losses = [
            RobustLoss::None,
            RobustLoss::Huber { scale: 0.5 },
            RobustLoss::Cauchy { scale: 0.7 },
            RobustLoss::Arctan { scale: 0.9 },
        ];
        let mut by_pose = 0;
        let count = factors.len();
        for factor in factors {
            let mut ir = ProblemIR::new();
            let mut initial = HashMap::new();
            // Two views, visited twice, so runs end and start again; the
            // loss changes inside a run.
            for (visit, view) in [0, 1, 0, 1].into_iter().enumerate() {
                let params = view_blocks(&mut ir, &mut initial, &factor, view, 2);
                for k in 0..5 {
                    ir.add_residual_block(ResidualBlock {
                        params: params.clone(),
                        loss: losses[(visit + k) % losses.len()],
                        residual_dim: factor.residual_dim(),
                        factor: nudged(&factor, 5 * visit + k),
                    });
                }
            }
            by_pose += usize::from(assert_as_tiny_solver(&ir, &initial, &format!("{factor:?}")));
        }
        assert!(0 < by_pose && by_pose < count, "{by_pose} of {count}");
    }

    /// `factor` with one thing its frame depends on changed, for each such
    /// thing: the robot pose, the hand-eye mode, the cover's index, the
    /// laser's surface, index and apex.
    fn other_frames(factor: &FactorKind) -> Vec<FactorKind> {
        let mut out = Vec::new();
        let mut vary = |change: &dyn Fn(&mut FactorKind)| {
            let mut other = factor.clone();
            change(&mut other);
            if format!("{other:?}") != format!("{factor:?}") {
                out.push(other);
            }
        };
        let flip = |mode: &mut HandeyeMode| {
            *mode = match mode {
                HandeyeMode::EyeInHand => HandeyeMode::EyeToHand,
                _ => HandeyeMode::EyeInHand,
            }
        };
        vary(&|f| {
            if let Some((pose, _)) = robot(f) {
                pose[4] += 0.01;
            }
        });
        vary(&|f| {
            if let Some((_, mode)) = robot(f) {
                flip(mode);
            }
        });
        vary(&|f| {
            if let FactorKind::ReprojPoint {
                cover: Some(cover), ..
            } = f
            {
                cover.refractive_index = 1.4;
            }
        });
        vary(&|f| {
            if let Some(surface @ (LaserSurface::CoverTop | LaserSurface::CoverPattern { .. })) =
                surface(f)
            {
                *surface = match surface {
                    LaserSurface::CoverTop => LaserSurface::CoverPattern {
                        refractive_index: 1.5,
                        apex: [0.04, -0.02, 0.01],
                    },
                    _ => LaserSurface::CoverTop,
                };
            }
        });
        vary(&|f| {
            if let Some(LaserSurface::CoverPattern {
                refractive_index, ..
            }) = surface(f)
            {
                *refractive_index = 1.4;
            }
        });
        vary(&|f| {
            if let Some(LaserSurface::CoverPattern { apex, .. }) = surface(f) {
                apex[0] += 0.02;
            }
        });
        for change in [
            |bend: &mut SheetBend| bend.apex[0] += 0.02,
            |bend: &mut SheetBend| bend.gradient[1] += 0.1,
            |bend: &mut SheetBend| {
                if let Some(fan) = &mut bend.shape {
                    fan.middle[1] += 0.1;
                }
            },
            |bend: &mut SheetBend| {
                if let Some(fan) = &mut bend.shape {
                    fan.half_angle_rad *= 0.9;
                }
            },
        ] {
            vary(&|f| {
                if let FactorKind::LaserPointToPlane {
                    bend: Some(bend), ..
                }
                | FactorKind::LaserLineDistance {
                    bend: Some(bend), ..
                } = f
                {
                    change(bend);
                }
            });
        }
        out
    }

    fn robot(factor: &mut FactorKind) -> Option<(&mut [f64; 7], &mut HandeyeMode)> {
        match factor {
            FactorKind::ReprojPoint {
                chain:
                    ReprojChain::Handeye {
                        base_se3_gripper,
                        mode,
                    }
                    | ReprojChain::HandeyeRobotDelta {
                        base_se3_gripper,
                        mode,
                    },
                ..
            }
            | FactorKind::LaserPointToPlane {
                chain:
                    LaserChain::RigHandeye {
                        base_se3_gripper,
                        mode,
                    }
                    | LaserChain::RigHandeyeRobotDelta {
                        base_se3_gripper,
                        mode,
                    },
                ..
            }
            | FactorKind::LaserLineDistance {
                chain:
                    LaserChain::RigHandeye {
                        base_se3_gripper,
                        mode,
                    }
                    | LaserChain::RigHandeyeRobotDelta {
                        base_se3_gripper,
                        mode,
                    },
                ..
            } => Some((base_se3_gripper, mode)),
            _ => None,
        }
    }

    fn surface(factor: &mut FactorKind) -> Option<&mut LaserSurface> {
        match factor {
            FactorKind::LaserPointToPlane { surface, .. }
            | FactorKind::LaserLineDistance { surface, .. } => Some(surface),
            _ => None,
        }
    }

    /// Neighbours over the same parameter blocks that differ in the robot
    /// pose, the cover or the surface are evaluated each in its own frame.
    #[test]
    fn factors_that_differ_in_their_frame_do_not_share_one() {
        let mut factors = all_factors();
        factors.extend(covered_and_blurred(&factors));
        factors.extend(covered_laser_factors());
        factors.extend(bent_laser_factors());
        let mut tested = 0;
        for factor in factors {
            for other in other_frames(&factor) {
                let mut ir = ProblemIR::new();
                let mut initial = HashMap::new();
                let params = view_blocks(&mut ir, &mut initial, &factor, 0, 0);
                for (k, f) in [&factor, &factor, &other, &other, &factor]
                    .into_iter()
                    .enumerate()
                {
                    ir.add_residual_block(ResidualBlock {
                        params: params.clone(),
                        loss: RobustLoss::None,
                        residual_dim: f.residual_dim(),
                        factor: nudged(f, k),
                    });
                }
                let what = format!("{factor:?} beside {other:?}");
                let runs = Linearizer::new(&ir, &initial)
                    .expect("compile the IR")
                    .runs
                    .len();
                assert_eq!(runs, 3, "{what}");
                assert_as_tiny_solver(&ir, &initial, &what);
                tested += 1;
            }
        }
        assert!(tested > 100, "{tested} pairs");
    }

    /// `rᵢ = aᵢ b₀ − b₁ a₀`, over any two blocks.
    #[derive(Clone)]
    struct Mixed([usize; 2]);
    impl Mixed {
        fn eval<T: RealField>(&self, b: &[DVector<T>]) -> DVector<T> {
            let last = b[1][self.0[1] - 1].clone();
            b[0].map(|v| v * b[1][0].clone() - last.clone() * b[0][0].clone())
        }
    }
    impl CustomFactor for Mixed {
        fn dim(&self) -> usize {
            self.0[0]
        }
        fn block_dims(&self) -> &[usize] {
            &self.0
        }
        fn eval_f64(&self, blocks: &[DVector<f64>]) -> DVector<f64> {
            self.eval(blocks)
        }
        fn eval_dual(&self, blocks: &[DVector<CustomDual>]) -> DVector<CustomDual> {
            self.eval(blocks)
        }
    }

    #[test]
    fn a_custom_residual_and_a_long_run_evaluate_as_in_tiny_solver() {
        let factor = all_factors()
            .into_iter()
            .find(|f| matches!(f, FactorKind::ReprojPoint { .. }))
            .expect("a reprojection factor");
        let mut ir = ProblemIR::new();
        let mut initial = HashMap::new();
        let params = view_blocks(&mut ir, &mut initial, &factor, 0, 0);
        for k in 0..2 * MAX_RUN + 3 {
            ir.add_residual_block(ResidualBlock {
                params: params.clone(),
                loss: RobustLoss::Huber { scale: 100.0 },
                residual_dim: 2,
                factor: nudged(&factor, k),
            });
        }
        let pose = *params.last().expect("the pose block");
        ir.add_residual_block(ResidualBlock {
            params: vec![pose, params[0]],
            loss: RobustLoss::Cauchy { scale: 2.0 },
            residual_dim: 7,
            factor: FactorKind::Custom(CustomResidual {
                factor: Arc::new(Mixed([7, 4])),
                noise: CustomNoise::Family(ResidualKind::Reprojection),
            }),
        });
        let runs = Linearizer::new(&ir, &initial)
            .expect("compile the IR")
            .runs
            .len();
        assert_eq!(runs, 4, "three runs of corners and the custom residual");
        assert_as_tiny_solver(&ir, &initial, "a long run and a custom residual");
    }

    #[test]
    fn a_partly_fixed_manifold_block_is_refused() {
        let mut ir = ProblemIR::new();
        ir.add_param_block(
            "pose",
            7,
            ManifoldKind::SE3,
            FixedMask::fix_indices(&[4]),
            None,
        );
        let initial = HashMap::from([("pose".to_owned(), fixture("pose", 7))]);
        let error = Linearizer::new(&ir, &initial).err().expect("an error");
        assert!(error.to_string().contains("partially fix"), "{error}");
    }

    /// Run the shared LM on `ir`: the solved `x` and the iteration count.
    fn solve_scalar(ir: &ProblemIR, x: f64, opts: &BackendSolveOptions) -> Option<(f64, usize)> {
        let initial = at(x);
        let engine = Linearizer::new(ir, &initial).expect("compile the IR");
        lm::levenberg_marquardt(&engine, engine.values(&initial), opts)
            .ok()
            .map(|s| (s.state[0][0], s.num_iters))
    }

    /// The cost of a one-scalar problem at `x`.
    fn cost_at(ir: &ProblemIR, x: f64) -> f64 {
        let initial = at(x);
        let engine = Linearizer::new(ir, &initial).expect("compile the IR");
        engine.cost(&engine.values(&initial))
    }

    fn at(x: f64) -> HashMap<String, DVector<f64>> {
        HashMap::from([("x".to_owned(), DVector::from_element(1, x))])
    }

    /// A problem in one scalar `x`: `factors`, each under `loss`.
    fn scalar_problem(
        factors: impl IntoIterator<Item = Arc<dyn CustomFactor>>,
        loss: RobustLoss,
    ) -> ProblemIR {
        let mut ir = ProblemIR::new();
        let x = ir.add_param_block("x", 1, ManifoldKind::Euclidean, FixedMask::all_free(), None);
        for factor in factors {
            ir.add_residual_block(ResidualBlock {
                params: vec![x],
                loss,
                residual_dim: 1,
                factor: FactorKind::Custom(CustomResidual {
                    factor,
                    noise: CustomNoise::Family(ResidualKind::Reprojection),
                }),
            });
        }
        ir
    }

    /// `r = a x² + b x + c`.
    struct Quadratic([f64; 3]);

    impl Quadratic {
        fn eval<T: RealField>(&self, blocks: &[DVector<T>]) -> DVector<T> {
            let [a, b, c] = self.0.map(|v| T::from_f64(v).unwrap());
            let x = blocks[0][0].clone();
            DVector::from_element(1, a * x.clone() * x.clone() + b * x + c)
        }
    }

    impl CustomFactor for Quadratic {
        fn dim(&self) -> usize {
            1
        }
        fn block_dims(&self) -> &[usize] {
            &[1]
        }
        fn eval_f64(&self, blocks: &[DVector<f64>]) -> DVector<f64> {
            self.eval(blocks)
        }
        fn eval_dual(&self, blocks: &[DVector<CustomDual>]) -> DVector<CustomDual> {
            self.eval(blocks)
        }
    }

    #[test]
    fn lm_retries_rejected_step_instead_of_stopping_at_initial_point() {
        // r = x² − 1.
        let factor: Arc<dyn CustomFactor> = Arc::new(Quadratic([1.0, 0.0, -1.0]));
        let ir = scalar_problem([factor], RobustLoss::None);
        let initial_error = cost_at(&ir, 0.1);

        let opts = BackendSolveOptions {
            max_iters: 25,
            verbosity: 0,
            min_abs_decrease: Some(0.0),
            sigma_tolerance: 0.0,
            min_rel_decrease: Some(0.0),
            min_error: Some(1e-24),
            ..BackendSolveOptions::default()
        };
        let (x, num_iters) =
            solve_scalar(&ir, 0.1, &opts).expect("LM should recover after increasing damping");
        let solved_error = cost_at(&ir, x);
        assert!(
            num_iters > 0 && num_iters <= opts.max_iters,
            "iteration count should be within bounds, got {num_iters}"
        );

        assert!(
            solved_error < initial_error * 1e-8,
            "expected retrying LM to reduce error, initial={initial_error}, solved={solved_error}"
        );
        assert!(
            (x - 1.0).abs() < 1e-6,
            "positive initial point should converge to the positive root, got {x}"
        );
    }

    /// LM must reach the minimum of the robust objective Σρ(‖r‖²), not stop
    /// where the squared norm of the loss-corrected residuals stalls.
    #[test]
    fn lm_minimizes_the_robust_cost() {
        let samples = [0.0, 0.1, -0.1, 0.05, 0.2, 4.0, 6.0];
        for loss in [
            RobustLoss::Huber { scale: 0.5 },
            RobustLoss::Cauchy { scale: 0.5 },
            RobustLoss::Arctan { scale: 0.5 },
        ] {
            let factors =
                samples.map(|y| Arc::new(Quadratic([0.0, 1.0, -y])) as Arc<dyn CustomFactor>);
            let ir = scalar_problem(factors, loss);
            let cost_at = |x: f64| cost_at(&ir, x);
            // Brute-force reference: a fine grid, then golden-section.
            let mut best = (f64::INFINITY, 0.0);
            for i in 0..=8000 {
                let x = -2.0 + 8.0 * i as f64 / 8000.0;
                let c = cost_at(x);
                if c < best.0 {
                    best = (c, x);
                }
            }
            let (mut lo, mut hi) = (best.1 - 1e-3, best.1 + 1e-3);
            let g = (5.0_f64.sqrt() - 1.0) / 2.0;
            for _ in 0..100 {
                let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
                if cost_at(a) < cost_at(b) {
                    hi = b
                } else {
                    lo = a
                }
            }
            let x_ref = 0.5 * (lo + hi);

            let opts = BackendSolveOptions {
                max_iters: 200,
                sigma_tolerance: 0.0,
                min_abs_decrease: Some(0.0),
                min_rel_decrease: Some(0.0),
                min_error: Some(0.0),
                ..BackendSolveOptions::default()
            };
            let (x, _) = solve_scalar(&ir, 1.5, &opts).expect("robust LM converges");
            assert!(
                (x - x_ref).abs() < 1e-6,
                "{loss:?}: LM stopped at {x}, robust minimum is at {x_ref}"
            );
        }
    }
}
