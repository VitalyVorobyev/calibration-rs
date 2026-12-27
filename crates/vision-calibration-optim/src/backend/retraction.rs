//! A parameter block's step on its manifold, at any scalar type: at plain
//! numbers it moves a block, at dual numbers it differentiates the move.

// The SE(3) and SO(3) updates are ported from tiny-solver
// (<https://github.com/powei-lin/tiny-solver-rs>), operation for operation,
// so that a result does not change in its last bit. tiny-solver is
// "MIT OR Apache-2.0"; this port is under its MIT license:
//
// Copyright (c) 2024 Powei Lin
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the
// "Software"), to deal in the Software without restriction, including
// without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the
// following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

use nalgebra::{DVector, RealField, Vector2, Vector3, Vector4};

use crate::backend::s2;
use crate::ir::ManifoldKind;

/// A block's value `x` moved by the tangent step `dx`.
///
/// An SE(3) step `[δω, δt]` applies the two parts separately,
/// `(R Exp(δω), t + R δt)`. factrs' exponential map agrees with it to first
/// order (the covariance), not to the second (the curvature the covariance's
/// second-order prediction measures), so that prediction uses this map
/// whichever backend solved.
pub(super) fn retract<T: RealField + Copy>(
    manifold: ManifoldKind,
    x: &DVector<T>,
    dx: &DVector<T>,
) -> DVector<T> {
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
                &quat_mul(&q, &Vector4::new(dx[3], dx[4], dx[5], T::zero())),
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
fn quat_mul<T: RealField + Copy>(a: &Vector4<T>, b: &Vector4<T>) -> Vector4<T> {
    Vector4::new(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

/// The quaternion `[x, y, z, w]` of the rotation vector `omega`.
fn quat_exp<T: RealField + Copy>(omega: &Vector3<T>) -> Vector4<T> {
    let c = |v: f64| T::from_f64(v).unwrap();
    let theta2 = omega.norm_squared();
    if theta2 < c(1e-6) {
        // The next terms of the two series are below `f64` precision. The
        // square root of the other branch has no derivative at zero.
        let theta4 = theta2 * theta2;
        let s = c(0.5) - theta2 / c(48.0) + theta4 / c(3840.0);
        let w = T::one() - theta2 / c(8.0) + theta4 / c(384.0);
        Vector4::new(omega.x * s, omega.y * s, omega.z * s, w)
    } else {
        let theta = theta2.sqrt();
        let half = theta * c(0.5);
        let (s, w) = (half.sin(), half.cos());
        let axis = omega / theta;
        Vector4::new(axis.x * s, axis.y * s, axis.z * s, w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiny_solver::manifold::Manifold;
    use tiny_solver::manifold::se3::SE3Manifold;
    use tiny_solver::manifold::so3::QuaternionManifold;

    /// The updates are tiny-solver's to the last bit, at every length of
    /// step (the linearizer's tests compare the derivatives).
    #[test]
    fn rotations_and_poses_move_as_in_tiny_solver() {
        let q = Vector4::new(0.31, -0.52, 0.17, 0.6).normalize();
        let pose = DVector::from_row_slice(&[q.x, q.y, q.z, q.w, 0.41, -1.7, 12.3]);
        let rotation = DVector::from_row_slice(&[q.x, q.y, q.z, q.w]);
        let direction = [0.37, -0.81, 0.29, 0.6, -0.13, 0.44];
        for scale in [0.0, 1e-9, 1e-5, 9e-4, 1.1e-3, 0.05, 0.9, 4.0] {
            for (kind, manifold, x, dim) in [
                (ManifoldKind::SE3, &SE3Manifold as &dyn Manifold, &pose, 6),
                (ManifoldKind::SO3, &QuaternionManifold, &rotation, 3),
            ] {
                let dx = DVector::from_fn(dim, |i, _| scale * direction[i]);
                assert_eq!(
                    retract(kind, x, &dx),
                    manifold.plus_f64(x.as_view(), dx.as_view()),
                    "{kind:?} at scale {scale}"
                );
            }
        }
    }
}
