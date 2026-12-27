//! A parameter block's step on its manifold: the map tiny-solver's manifolds
//! define, on plain numbers.

use nalgebra::{DVector, Vector2, Vector3, Vector4};

use crate::backend::s2;
use crate::ir::ManifoldKind;

/// A block's value `x` moved by the tangent step `dx`: the retraction the
/// second-order prediction is stated in.
///
/// An SE(3) step `[δω, δt]` applies the two parts separately, `(R Exp(δω),
/// t + R δt)`, tiny-solver's map: factrs' exponential map agrees with it to
/// first order (the covariance), not to the second (the curvature measured
/// here), so the prediction must not follow the backend. The operations are
/// tiny-solver's, in its order, so the two agree to the last bit.
pub(super) fn retract(manifold: ManifoldKind, x: &DVector<f64>, dx: &DVector<f64>) -> DVector<f64> {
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
