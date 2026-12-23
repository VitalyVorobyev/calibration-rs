//! The residuals of a problem at its solution moved by tangent steps, which
//! the covariance's second-order prediction is evaluated with.

use std::collections::HashMap;

use nalgebra::{DVector, Vector2, Vector3, Vector4};
use rayon::prelude::*;

use crate::Error;
use crate::backend::covariance;
use crate::backend::kernels::Kernel;
use crate::backend::s2;
use crate::ir::{CustomFactor, FactorKind, ManifoldKind, ProblemIR};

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
        // On the rayon pool tiny-solver linearizes on, so a caller's pool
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

/// A block's value `x` moved by the tangent step `dx`: the retraction the
/// second-order prediction is stated in.
///
/// An SE(3) step `[δω, δt]` applies the two parts separately, `(R Exp(δω),
/// t + R δt)`, tiny-solver's map: factrs' exponential map agrees with it to
/// first order (the covariance), not to the second (the curvature measured
/// here), so the prediction must not follow the backend. The operations are
/// tiny-solver's, in its order, so the two agree to the last bit.
fn retract(manifold: ManifoldKind, x: &DVector<f64>, dx: &DVector<f64>) -> DVector<f64> {
    match manifold {
        ManifoldKind::Euclidean => x + dx,
        ManifoldKind::S2 => {
            let moved = s2::plus(&Vector3::new(x[0], x[1], x[2]), &Vector2::new(dx[0], dx[1]));
            DVector::from_column_slice(moved.as_slice())
        }
        ManifoldKind::SO3 => {
            let q = Vector4::new(x[0], x[1], x[2], x[3]);
            let moved = quat_mul(&q, &quat_exp(&Vector3::new(dx[0], dx[1], dx[2])));
            DVector::from_column_slice(moved.as_slice())
        }
        ManifoldKind::SE3 => {
            let q = Vector4::new(x[0], x[1], x[2], x[3]);
            let moved = quat_mul(&q, &quat_exp(&Vector3::new(dx[0], dx[1], dx[2])));
            let q_inverse = Vector4::new(-q.x, -q.y, -q.z, q.w);
            let t = quat_mul(
                &quat_mul(&q, &Vector4::new(dx[3], dx[4], dx[5], 0.0)),
                &q_inverse,
            );
            DVector::from_column_slice(&[
                moved.x,
                moved.y,
                moved.z,
                moved.w,
                t.x + x[4],
                t.y + x[5],
                t.z + x[6],
            ])
        }
    }
}

/// The product of two quaternions stored `[x, y, z, w]`.
fn quat_mul(a: &Vector4<f64>, b: &Vector4<f64>) -> Vector4<f64> {
    Vector4::new(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

/// The quaternion `[x, y, z, w]` of the rotation vector `omega`.
fn quat_exp(omega: &Vector3<f64>) -> Vector4<f64> {
    let theta2 = omega.norm_squared();
    if theta2 < 1e-6 {
        // The next terms of the two series are below `f64` precision.
        let theta4 = theta2 * theta2;
        let s = 0.5 - theta2 / 48.0 + theta4 / 3840.0;
        let w = 1.0 - theta2 / 8.0 + theta4 / 384.0;
        Vector4::new(omega.x * s, omega.y * s, omega.z * s, w)
    } else {
        let theta = theta2.sqrt();
        let half = theta * 0.5;
        let (s, w) = (half.sin(), half.cos());
        let axis = omega / theta;
        Vector4::new(axis.x * s, axis.y * s, axis.z * s, w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::tiny_solver_manifolds::UnitVector3Manifold;
    use tiny_solver::manifold::Manifold;
    use tiny_solver::manifold::se3::SE3Manifold;
    use tiny_solver::manifold::so3::QuaternionManifold;

    /// The probe moves a block exactly as the tiny-solver backend's solve
    /// does: the second-order prediction is in the default backend's
    /// coordinates, to the last bit.
    #[test]
    fn retraction_is_the_default_backends() {
        let q = Vector4::new(0.31, -0.52, 0.17, 0.6).normalize();
        let n = Vector3::new(0.09, 0.17, 1.0).normalize();
        let pose = DVector::from_row_slice(&[q.x, q.y, q.z, q.w, 0.41, -1.7, 12.3]);
        let rotation = DVector::from_row_slice(&[q.x, q.y, q.z, q.w]);
        let normal = DVector::from_row_slice(&[n.x, n.y, n.z]);
        let direction = [0.37, -0.81, 0.29, 0.6, -0.13, 0.44];
        for scale in [0.0, 1e-9, 1e-5, 9e-4, 1.1e-3, 0.05, 0.9, 4.0] {
            let step = |n: usize| DVector::from_fn(n, |i, _| scale * direction[i]);
            for (kind, manifold, x, dim) in [
                (ManifoldKind::SE3, &SE3Manifold as &dyn Manifold, &pose, 6),
                (ManifoldKind::SO3, &QuaternionManifold, &rotation, 3),
                (ManifoldKind::S2, &UnitVector3Manifold, &normal, 2),
            ] {
                let dx = step(dim);
                assert_eq!(
                    retract(kind, x, &dx),
                    manifold.plus_f64(x.as_view(), dx.as_view()),
                    "{kind:?} at scale {scale}"
                );
            }
        }
    }
}
