//! The residuals of a problem at its solution moved by tangent steps, which
//! the covariance's second-order prediction is evaluated with.

use std::collections::HashMap;

use nalgebra::DVector;
use rayon::prelude::*;

use crate::Error;
use crate::backend::covariance;
use crate::backend::kernels::Kernel;
use crate::backend::retraction::retract;
use crate::ir::{CustomFactor, FactorKind, ProblemIR};

/// Residual blocks per chunk of [`ResidualProbe::project`]: the unit of
/// work a thread takes, fixed so that the sums do not depend on the number
/// of threads.
const PROBE_CHUNK: usize = 256;

/// The loss-free residuals of an IR at its solution moved by tangent steps,
/// each reduced by a linear map: what [`covariance`] evaluates the
/// second-order error with.
///
/// It evaluates the IR's factors directly, in fixed chunks of residual
/// blocks spread over the current rayon pool's threads, and sums each
/// chunk's share in chunk order, so a result does not depend on the thread
/// count. Losses and bounds do not apply: the residuals are raw, and a step
/// is not clamped.
///
/// It needs no solver backend, only the kernels and the [`retract`] both
/// backends' tangent coordinates are defined by, so the prediction is the
/// same function whichever backend solved. tiny-solver's
/// `Problem::compute_residuals` gives the same residuals, but
/// per call it looks each block up by name and clones its values for every
/// residual block: one call per step made the prediction 5–6× slower on the
/// regression suite's rigs (2–2.5× with the steps spread over threads), so
/// the factors are evaluated here, over buffers reused across the steps.
pub(crate) struct ResidualProbe<'ir> {
    ir: &'ir ProblemIR,
    /// Per IR block, its values at the solution.
    values: Vec<&'ir DVector<f64>>,
    /// Per IR residual block, its first row.
    rows: Vec<usize>,
    num_rows: usize,
}

impl<'ir> ResidualProbe<'ir> {
    /// The probe of `ir` at `params`.
    pub(crate) fn new(
        ir: &'ir ProblemIR,
        params: &'ir HashMap<String, DVector<f64>>,
    ) -> Result<Self, Error> {
        ir.validate()?;
        ir.check_initial(params)?;
        // `check_initial` found every block.
        let values = ir.params.iter().map(|b| &params[&b.name]).collect();
        let mut rows = Vec::with_capacity(ir.residuals.len());
        let mut num_rows = 0;
        for residual in &ir.residuals {
            rows.push(num_rows);
            num_rows += residual.residual_dim;
        }
        Ok(Self {
            ir,
            values,
            rows,
            num_rows,
        })
    }

    /// For each step (column `k` of `steps`, one tangent step per coordinate
    /// of `coordinates`), `projection · r(θ̂ ⊕ step)`: the residuals at the
    /// solution moved by the step, in IR residual order, reduced by the
    /// `q × m` map `projection`. Column `k` of the result is step `k`'s.
    ///
    /// `None` when a residual is not finite at a step.
    pub(crate) fn project(
        &self,
        coordinates: &[covariance::Coordinate],
        steps: &nalgebra::DMatrix<f64>,
        projection: &nalgebra::DMatrix<f64>,
    ) -> Option<nalgebra::DMatrix<f64>> {
        debug_assert_eq!(steps.nrows(), coordinates.len());
        debug_assert_eq!(projection.ncols(), self.num_rows);
        // Every block's value at every step.
        let moved: Vec<Vec<DVector<f64>>> = (0..steps.ncols())
            .map(|k| {
                let mut tangents: Vec<Option<DVector<f64>>> = vec![None; self.values.len()];
                for (c, &value) in coordinates.iter().zip(steps.column(k).iter()) {
                    let block = &self.ir.params[c.block];
                    tangents[c.block].get_or_insert_with(|| {
                        DVector::zeros(covariance::tangent_dim(block.manifold, block.dim))
                    })[c.index] = value;
                }
                self.ir
                    .params
                    .iter()
                    .zip(&self.values)
                    .zip(tangents)
                    .map(|((block, &x), dx)| match dx {
                        Some(dx) => retract(block.manifold, x, &dx),
                        None => x.clone(),
                    })
                    .collect()
            })
            .collect();
        let chunks: Vec<std::ops::Range<usize>> = (0..self.ir.residuals.len())
            .step_by(PROBE_CHUNK)
            .map(|start| start..(start + PROBE_CHUNK).min(self.ir.residuals.len()))
            .collect();
        let q = projection.nrows();
        // On the rayon pool the solver linearizes on, so a caller's pool
        // bounds both (one thread where the target has no threads);
        // `collect` keeps chunk order.
        let partial: Vec<Option<nalgebra::DMatrix<f64>>> = chunks
            .par_iter()
            .map(|range| self.chunk(range.clone(), &moved, projection, q))
            .collect();
        let mut total = nalgebra::DMatrix::zeros(q, steps.ncols());
        for sum in partial {
            total += sum?;
        }
        Some(total)
    }

    /// One chunk's share of [`Self::project`]; `None` when a residual is not
    /// finite.
    fn chunk(
        &self,
        range: std::ops::Range<usize>,
        moved: &[Vec<DVector<f64>>],
        projection: &nalgebra::DMatrix<f64>,
        q: usize,
    ) -> Option<nalgebra::DMatrix<f64>> {
        let factors: Vec<Evaluator<'_>> = self.ir.residuals[range.clone()]
            .iter()
            .map(|residual| Evaluator::new(&residual.factor))
            .collect();
        let mut sum = nalgebra::DMatrix::zeros(q, moved.len());
        let mut scratch: Vec<DVector<f64>> = Vec::new();
        for (k, values) in moved.iter().enumerate() {
            for (factor, b) in factors.iter().zip(range.clone()) {
                let residual = &self.ir.residuals[b];
                // Reuse the buffers: neighbouring blocks read blocks of the
                // same sizes.
                scratch.truncate(residual.params.len());
                for (slot, id) in residual.params.iter().enumerate() {
                    let value = &values[id.0];
                    match scratch.get_mut(slot) {
                        Some(buffer) if buffer.len() == value.len() => buffer.copy_from(value),
                        Some(buffer) => *buffer = value.clone(),
                        None => scratch.push(value.clone()),
                    }
                }
                let r = factor.eval(&scratch);
                let row = self.rows[b];
                // Column-major: the projection's column `row + i` and the
                // sum's column `k` are contiguous.
                let out = &mut sum.as_mut_slice()[k * q..(k + 1) * q];
                for (i, &v) in r.iter().enumerate() {
                    if !v.is_finite() {
                        return None;
                    }
                    let column = &projection.as_slice()[(row + i) * q..(row + i + 1) * q];
                    for (o, &p) in out.iter_mut().zip(column) {
                        *o += p * v;
                    }
                }
            }
        }
        Some(sum)
    }
}

/// A factor's residual at `f64`.
enum Evaluator<'ir> {
    BuiltIn(Kernel),
    Custom(&'ir dyn CustomFactor),
}

impl<'ir> Evaluator<'ir> {
    fn new(factor: &'ir FactorKind) -> Self {
        match (Kernel::new(factor), factor) {
            (Some(kernel), _) => Self::BuiltIn(kernel),
            (None, FactorKind::Custom(custom)) => Self::Custom(custom.factor.as_ref()),
            (None, _) => unreachable!("only a custom residual has no kernel"),
        }
    }

    fn eval(&self, blocks: &[DVector<f64>]) -> DVector<f64> {
        match self {
            Self::BuiltIn(kernel) => kernel.eval(blocks),
            Self::Custom(factor) => factor.eval_f64(blocks),
        }
    }
}
