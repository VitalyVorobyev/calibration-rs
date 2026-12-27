//! Low-level linear-algebra primitives shared across the workspace.
//!
//! These are foundational numeric building blocks — Hartley normalization,
//! polynomial root-finding, homogeneous null-space extraction, and SVD/vector
//! reshaping — used by both the calibration solvers (`vision-calibration-linear`)
//! and the multiple-view-geometry solvers (`vision-geometry`). They live here, in
//! the shared foundation crate, so neither downstream crate has to depend on the
//! other to reach them.
//!
//! # Hartley normalization
//!
//! Normalizing points before DLT-style algorithms improves numerical stability
//! by centering the data and scaling to unit mean distance. This is critical for
//! accurate homography, fundamental-matrix, and camera-matrix estimation.
//!
//! # References
//!
//! Hartley & Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed.

use crate::{Iso3, Mat3, Mat4, Pt2, Pt3, Real, Vec3};
use nalgebra::{
    DMatrix, DVector, Matrix3, Matrix3x4, Matrix4, RealField, Rotation3, Schur, Translation3,
    UnitQuaternion, Vector3,
};

/// Errors returned by the fallible primitives in this module.
///
/// Typed (rather than stringly `anyhow`) so downstream crates that re-export
/// these primitives can map the failure into their own error enums without
/// losing the variant.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MathError {
    /// A matrix inversion or decomposition produced a degenerate result
    /// (a non-finite / NaN design, or no usable decomposition).
    #[error("singular matrix or degenerate configuration")]
    Singular,
}

/// Hartley normalization for 2D points.
///
/// Centers points at the origin and scales so that the mean distance from
/// the origin is `√2`. This conditioning improves numerical stability in
/// DLT-style algorithms.
///
/// Returns `Some((normalized_points, transform_matrix))` where `T` is a 3×3
/// matrix such that `p_norm = T * p_homogeneous`, or `None` if input is empty
/// or all points coincide.
pub fn normalize_points_2d(points: &[Pt2]) -> Option<(Vec<Pt2>, Mat3)> {
    if points.is_empty() || points.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        return None;
    }

    let n = points.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in points {
        cx += p.x;
        cy += p.y;
    }
    cx /= n;
    cy /= n;
    if !cx.is_finite() || !cy.is_finite() {
        return None;
    }

    let mut mean_dist = 0.0;
    for p in points {
        let dx = p.x - cx;
        let dy = p.y - cy;
        let peak = dx.abs().max(dy.abs());
        mean_dist += if peak > 1e150 || (peak > 0.0 && peak < 1e-150) {
            dx.hypot(dy)
        } else {
            (dx * dx + dy * dy).sqrt()
        };
    }
    mean_dist /= n;

    if !mean_dist.is_finite() || mean_dist <= f64::EPSILON {
        return None;
    }

    let scale = (2.0_f64).sqrt() / mean_dist;
    if !scale.is_finite() {
        return None;
    }
    let t = Mat3::new(
        scale,
        0.0,
        -scale * cx,
        0.0,
        scale,
        -scale * cy,
        0.0,
        0.0,
        1.0,
    );

    let norm = points
        .iter()
        .map(|p| Pt2::new((p.x - cx) * scale, (p.y - cy) * scale))
        .collect();

    Some((norm, t))
}

/// Hartley normalization for 3D points.
///
/// Centers points at the origin and scales so that the mean distance from
/// the origin is `√3`. This is the 3D analog of [`normalize_points_2d`].
///
/// Returns `Some((normalized_points, transform_matrix))` where `T` is a 4×4
/// matrix, or `None` if input is empty or all points coincide.
pub fn normalize_points_3d(points: &[Pt3]) -> Option<(Vec<Pt3>, Mat4)> {
    if points.is_empty()
        || points
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return None;
    }

    let n = points.len() as Real;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    for p in points {
        cx += p.x;
        cy += p.y;
        cz += p.z;
    }
    cx /= n;
    cy /= n;
    cz /= n;
    if !cx.is_finite() || !cy.is_finite() || !cz.is_finite() {
        return None;
    }

    let mut mean_dist = 0.0;
    for p in points {
        let dx = p.x - cx;
        let dy = p.y - cy;
        let dz = p.z - cz;
        let peak = dx.abs().max(dy.abs()).max(dz.abs());
        mean_dist += if peak > 1e150 || (peak > 0.0 && peak < 1e-150) {
            dx.hypot(dy).hypot(dz)
        } else {
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
    }
    mean_dist /= n;

    if !mean_dist.is_finite() || mean_dist <= Real::EPSILON {
        return None;
    }

    let scale = (3.0_f64).sqrt() / mean_dist;
    if !scale.is_finite() {
        return None;
    }
    let t = Mat4::new(
        scale,
        0.0,
        0.0,
        -scale * cx,
        0.0,
        scale,
        0.0,
        -scale * cy,
        0.0,
        0.0,
        scale,
        -scale * cz,
        0.0,
        0.0,
        0.0,
        1.0,
    );

    let norm = points
        .iter()
        .map(|p| Pt3::new((p.x - cx) * scale, (p.y - cy) * scale, (p.z - cz) * scale))
        .collect();

    Some((norm, t))
}

/// Solve quadratic equation `ax² + bx + c = 0` for real roots.
///
/// Returns sorted, deduplicated real roots; none for a non-finite
/// coefficient.
pub fn solve_quadratic_real(a: Real, b: Real, c: Real) -> Vec<Real> {
    if ![a, b, c].iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    let scale = a.abs().max(b.abs()).max(c.abs());
    if scale == 0.0 {
        return Vec::new();
    }
    let (a, b, c) = (a / scale, b / scale, c / scale);
    if a.abs() <= 1e-12 {
        if b.abs() <= 1e-12 {
            return Vec::new();
        }
        let r = -c / b;
        return if r.is_finite() { vec![r] } else { Vec::new() };
    }

    let disc = b * b - 4.0 * a * c;
    let disc_scale = (b * b).max((4.0 * a * c).abs()).max(1e-300);
    if disc.abs() <= 1e-14 * disc_scale {
        let r = -b / (2.0 * a);
        return if r.is_finite() { vec![r] } else { Vec::new() };
    }
    if disc < 0.0 {
        return Vec::new();
    }
    let sqrt_disc = disc.sqrt();
    // Citardauq's formula avoids catastrophic cancellation when b^2 >> 4ac.
    let q = -0.5 * (b + if b >= 0.0 { sqrt_disc } else { -sqrt_disc });
    let (r1, r2) = if q.abs() > 0.0 {
        (q / a, c / q)
    } else {
        ((-b + sqrt_disc) / (2.0 * a), (-b - sqrt_disc) / (2.0 * a))
    };
    let mut roots: Vec<Real> = [r1, r2].into_iter().filter(|r| r.is_finite()).collect();
    roots.sort_by(f64::total_cmp);
    roots.dedup_by(|x, y| (*x - *y).abs() <= 1e-8 * (1.0 + x.abs().max(y.abs())));
    roots
}

/// Solve cubic equation `ax³ + bx² + cx + d = 0` for real roots.
///
/// Uses Cardano's formula with depressed cubic transformation.
/// Returns sorted, deduplicated real roots; none for a non-finite
/// coefficient.
pub fn solve_cubic_real(a: Real, b: Real, c: Real, d: Real) -> Vec<Real> {
    if ![a, b, c, d].iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if scale == 0.0 {
        return Vec::new();
    }
    if a.abs() <= 1e-12 * scale {
        return solve_quadratic_real(b, c, d);
    }

    let a_inv = 1.0 / a;
    let b = b * a_inv;
    let c = c * a_inv;
    let d = d * a_inv;
    if ![b, c, d].iter().all(|v| v.is_finite()) {
        return Vec::new();
    }

    let p = c - b * b / 3.0;
    let q = 2.0 * b * b * b / 27.0 - b * c / 3.0 + d;

    let half_q = q * 0.5;
    let p_third = p / 3.0;
    let term1 = half_q * half_q;
    let term2 = p_third * p_third * p_third;
    let disc = term1 + term2;
    let disc_scale = term1.abs().max(term2.abs()).max(1e-300);
    let shift = b / 3.0;

    let mut roots = Vec::new();
    if disc > 1e-14 * disc_scale {
        let sqrt_disc = disc.sqrt();
        let u = (-half_q + sqrt_disc).cbrt();
        let v = (-half_q - sqrt_disc).cbrt();
        roots.push(u + v - shift);
    } else if disc <= 0.0 && p < 0.0 {
        let r = (-p_third).sqrt();
        let denom = r * r * r;
        let phi = if denom > 0.0 {
            (-half_q / denom).clamp(-1.0, 1.0).acos()
        } else {
            0.0
        };
        let two_r = 2.0 * r;
        roots.push(two_r * (phi / 3.0).cos() - shift);
        roots.push(two_r * ((phi + 2.0 * std::f64::consts::PI) / 3.0).cos() - shift);
        roots.push(two_r * ((phi + 4.0 * std::f64::consts::PI) / 3.0).cos() - shift);
    } else {
        let u = (-half_q).cbrt();
        roots.push(2.0 * u - shift);
        roots.push(-u - shift);
    }

    roots.retain(|r| r.is_finite());
    roots.sort_by(f64::total_cmp);
    roots.dedup_by(|x, y| (*x - *y).abs() <= 1e-8 * (1.0 + x.abs().max(y.abs())));
    roots
}

/// Solve quartic equation `ax⁴ + bx³ + cx² + dx + e = 0` for real roots.
///
/// Uses companion matrix eigenvalue method via Schur decomposition.
/// Returns sorted, deduplicated real roots; none for a non-finite
/// coefficient.
pub fn solve_quartic_real(a: Real, b: Real, c: Real, d: Real, e: Real) -> Vec<Real> {
    // A non-finite coefficient has no roots to find, and would never let the
    // Schur iteration below converge.
    if ![a, b, c, d, e].iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs()).max(e.abs());
    if scale == 0.0 {
        return Vec::new();
    }
    if a.abs() <= 1e-12 * scale {
        return solve_cubic_real(b, c, d, e);
    }

    let (c0, c1, c2, c3) = (-b / a, -c / a, -d / a, -e / a);
    if ![c0, c1, c2, c3].iter().all(|v| v.is_finite()) {
        return Vec::new();
    }

    let comp = Matrix4::<Real>::new(
        c0, c1, c2, c3, //
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
    );

    let schur = Schur::new(comp);
    let eigvals = schur.complex_eigenvalues();

    let mut roots = Vec::new();
    for val in eigvals.iter() {
        if val.im.abs() < 1e-8 && val.re.is_finite() {
            roots.push(val.re);
        }
    }

    roots.sort_by(f64::total_cmp);
    roots.dedup_by(|x, y| (*x - *y).abs() <= 1e-8 * (1.0 + x.abs().max(y.abs())));
    roots
}

/// Project a 3×3 matrix onto the rotation group SO(3) by polar decomposition.
///
/// Returns the nearest (Frobenius) rotation `R = U Vᵀ` from the SVD
/// `M = U Σ Vᵀ`, with the sign of `U`'s last column flipped if needed to force
/// `det(R) = +1`, so a reflection comes back as the nearest proper rotation.
/// The SVD is a fixed 3×3, which cannot trigger the dense-matrix hang that
/// [`null_space`] avoids.
///
/// # Errors
///
/// [`MathError::Singular`] for a matrix with a non-finite entry, which has
/// no nearest rotation (nalgebra's 3×3 SVD would return one anyway, of NaN).
pub fn project_to_so3(m: &Mat3) -> Result<Mat3, MathError> {
    if m.iter().any(|v| !v.is_finite()) {
        return Err(MathError::Singular);
    }
    let svd = m.svd(true, true);
    let u = svd.u.ok_or(MathError::Singular)?;
    let v_t = svd.v_t.ok_or(MathError::Singular)?;
    let mut r = u * v_t;
    if r.determinant() < 0.0 {
        let mut u_fixed = u;
        let last = u_fixed.ncols() - 1;
        for row in 0..u_fixed.nrows() {
            u_fixed[(row, last)] = -u_fixed[(row, last)];
        }
        r = u_fixed * v_t;
    }
    Ok(r)
}

/// The rigid transform with rotation matrix `r` and translation `t`.
///
/// `r` must already be a rotation (orthonormal, `det = +1`), as
/// [`project_to_so3`] returns: it is converted to a quaternion in closed
/// form, not re-projected onto SO(3) (nalgebra's iterative
/// `Rotation3::from_matrix` mis-converges on exact 180° rotations).
pub fn iso_from_rotation(r: &Mat3, t: &Vec3) -> Iso3 {
    Iso3::from_parts(
        Translation3::from(*t),
        UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r)),
    )
}

/// The real part of `x`: `x` itself for a float, the value without its
/// derivatives for a dual number, whose conversion to `f64` is that by
/// definition (it takes a dual number for a real one).
///
/// An iterative solve converges on it at the cost of plain numbers; one step
/// at the full type from the solution then has the derivatives of the exact
/// solution.
#[inline]
pub(crate) fn real_part<T: RealField>(x: &T) -> f64 {
    x.to_subset_unchecked()
}

/// `m · v`, nalgebra's product to the last bit, for the scalars of automatic
/// differentiation: nalgebra's own is compiled out of line, where the
/// operators of a dual number are calls, and takes several times as long.
#[doc(hidden)]
#[inline]
pub fn mat3_mul_vec3<T: RealField>(m: &Matrix3<T>, v: &Vector3<T>) -> Vector3<T> {
    let row = |i: usize| {
        let entry = |j: usize| m[(i, j)].clone() * v[j].clone();
        entry(0) + entry(1) + entry(2)
    };
    Vector3::new(row(0), row(1), row(2))
}

/// `a · b`, by [`mat3_mul_vec3`].
#[doc(hidden)]
#[inline]
pub fn mat3_mul<T: RealField>(a: &Matrix3<T>, b: &Matrix3<T>) -> Matrix3<T> {
    let column = |j: usize| mat3_mul_vec3(a, &b.column(j).into_owned());
    Matrix3::from_columns(&[column(0), column(1), column(2)])
}

/// Solution of a homogeneous least-squares ([`null_space`]) solve.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NullSpaceSolution {
    /// Unit right-singular vector of `A` with the smallest singular value — the
    /// minimizer of `‖A x‖` subject to `‖x‖ = 1`.
    pub vector: DVector<Real>,
    /// Singular values of `A` in descending order (`σ_i = √λ_i` of `AᵀA`).
    /// Useful for rank / conditioning guards.
    pub singular_values: Vec<Real>,
}

/// Solve the homogeneous least-squares problem `A x = 0` for the unit vector
/// `x` that minimizes `‖A x‖` — the right-singular vector of `A` with the
/// smallest singular value.
///
/// Computed as the smallest-eigenvalue eigenvector of the normal matrix `AᵀA`
/// via a **symmetric eigendecomposition**, deliberately *not* `A.svd(...)`.
/// nalgebra's Golub-Kahan SVD runs an unbounded QR iteration that can fail to
/// converge — hanging for minutes — on real dense design matrices, and the
/// non-convergence is in the QR sweep itself, so it persists even with
/// `compute_u = false`. `AᵀA` is always `k×k` where `k = A.ncols()` (≤ 12 for
/// every DLT system in this workspace) regardless of the row count, and a
/// symmetric eigendecomposition of such a small matrix converges in a handful
/// of sweeps. With Hartley-normalized inputs the squared conditioning is
/// harmless.
///
/// The returned [`NullSpaceSolution`] also carries the descending singular
/// values (derived from the `AᵀA` eigenvalues) for callers that need a rank
/// guard.
///
/// # Errors
///
/// Returns [`MathError::Singular`] if `A` or `AᵀA` is non-finite (a
/// degenerate / NaN design) or the decomposition yields no eigenvalues.
pub fn null_space(a: &DMatrix<Real>) -> Result<NullSpaceSolution, MathError> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err(MathError::Singular);
    }
    let ata = a.transpose() * a;
    if ata.iter().any(|v| !v.is_finite()) {
        return Err(MathError::Singular);
    }
    let eigen = ata.symmetric_eigen();
    if eigen.eigenvalues.iter().any(|v| !v.is_finite()) {
        return Err(MathError::Singular);
    }
    let min_idx = eigen
        .eigenvalues
        .iter()
        .enumerate()
        .min_by(|(_, x), (_, y)| x.partial_cmp(y).expect("eigenvalues checked finite"))
        .map(|(idx, _)| idx)
        .ok_or(MathError::Singular)?;
    let vector = eigen.eigenvectors.column(min_idx).into_owned();
    let mut singular_values: Vec<Real> = eigen
        .eigenvalues
        .iter()
        .map(|&l| l.max(0.0).sqrt())
        .collect();
    singular_values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    Ok(NullSpaceSolution {
        vector,
        singular_values,
    })
}

/// Reshape a 9-element vector into a 3×3 matrix (row-major).
///
/// The vector-valued analog of [`mat3_from_svd_row`], for use with the
/// null vector returned by [`null_space`].
pub fn mat3_from_vec(v: &DVector<Real>) -> Mat3 {
    let mut m = Mat3::zeros();
    for r in 0..3 {
        for c in 0..3 {
            m[(r, c)] = v[3 * r + c];
        }
    }
    m
}

/// Reshape a 12-element vector into a 3×4 matrix (row-major).
///
/// The vector-valued analog of [`mat34_from_svd_row`], for use with the
/// null vector returned by [`null_space`].
pub fn mat34_from_vec(v: &DVector<Real>) -> Matrix3x4<Real> {
    let mut m = Matrix3x4::<Real>::zeros();
    for r in 0..3 {
        for c in 0..4 {
            m[(r, c)] = v[4 * r + c];
        }
    }
    m
}

/// Extract 3×3 matrix from an SVD result row.
///
/// Reshapes a 9-element row from SVD's `Vᵀ` matrix into a 3×3 matrix
/// (row-major order). Commonly used to extract a homography or fundamental
/// matrix from the null space of a design matrix.
///
/// # Panics
///
/// When `v_t` does not have 9 columns or `row_idx` is not one of its rows.
pub fn mat3_from_svd_row(v_t: &DMatrix<Real>, row_idx: usize) -> Mat3 {
    assert_eq!(
        v_t.ncols(),
        9,
        "Expected 9 columns for 3x3 matrix extraction"
    );
    let mut m = Mat3::zeros();
    for r in 0..3 {
        for c in 0..3 {
            m[(r, c)] = v_t[(row_idx, 3 * r + c)];
        }
    }
    m
}

/// Extract 3×4 matrix from an SVD result row.
///
/// Reshapes a 12-element row from SVD's `Vᵀ` matrix into a 3×4 matrix
/// (row-major order). Commonly used to extract a camera projection matrix
/// from a DLT null space.
///
/// # Panics
///
/// When `v_t` does not have 12 columns or `row_idx` is not one of its rows.
pub fn mat34_from_svd_row(v_t: &DMatrix<Real>, row_idx: usize) -> Matrix3x4<Real> {
    assert_eq!(
        v_t.ncols(),
        12,
        "Expected 12 columns for 3x4 matrix extraction"
    );
    let mut m = Matrix3x4::<Real>::zeros();
    for r in 0..3 {
        for c in 0..4 {
            m[(r, c)] = v_t[(row_idx, 4 * r + c)];
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The products are nalgebra's to the last bit, at plain and at dual
    /// numbers.
    #[test]
    fn small_products_are_nalgebras() {
        use num_dual::DualSVec64;
        let value = |i: usize| (1.7 * i as f64 + 0.3).sin();
        let a = Matrix3::from_fn(|r, c| value(3 * r + c));
        let b = Matrix3::from_fn(|r, c| value(20 + 3 * r + c));
        let v = Vector3::from_fn(|r, _| value(40 + r));
        assert_eq!(mat3_mul_vec3(&a, &v), a * v);
        assert_eq!(mat3_mul(&a, &b), a * b);

        // Entries without a derivative among them, as constants have.
        let dual = |x: f64, i: usize| match i {
            0..4 => DualSVec64::<4>::from_re(x).derivative(i),
            _ => DualSVec64::from_re(x) * DualSVec64::from_re(value(i)).derivative(i % 4),
        };
        let a = Matrix3::from_fn(|r, c| match (r, c) {
            (0, _) => DualSVec64::from_re(a[(r, c)]),
            _ => dual(a[(r, c)], 3 * r + c - 3),
        });
        let v = Vector3::from_fn(|r, _| dual(v[r], 10 + r));
        for (ours, theirs) in mat3_mul_vec3(&a, &v).iter().zip((a * v).iter()) {
            assert_eq!(ours.re, theirs.re);
            assert_eq!(ours.eps, theirs.eps);
        }
    }

    #[test]
    fn normalize_2d_centering() {
        let points = vec![
            Pt2::new(100.0, 200.0),
            Pt2::new(200.0, 300.0),
            Pt2::new(150.0, 250.0),
        ];

        let (norm, _t) = normalize_points_2d(&points).unwrap();

        let cx: f64 = norm.iter().map(|p| p.x).sum::<f64>() / norm.len() as f64;
        let cy: f64 = norm.iter().map(|p| p.y).sum::<f64>() / norm.len() as f64;
        assert!(cx.abs() < 1e-10, "Centroid x not at origin: {}", cx);
        assert!(cy.abs() < 1e-10, "Centroid y not at origin: {}", cy);

        let mean_dist: f64 = norm
            .iter()
            .map(|p| (p.x * p.x + p.y * p.y).sqrt())
            .sum::<f64>()
            / norm.len() as f64;
        assert!(
            (mean_dist - 2.0_f64.sqrt()).abs() < 1e-10,
            "Mean distance not sqrt(2): {}",
            mean_dist
        );
    }

    #[test]
    fn normalize_3d_centering() {
        let points = vec![
            Pt3::new(1.0, 2.0, 3.0),
            Pt3::new(4.0, 5.0, 6.0),
            Pt3::new(7.0, 8.0, 9.0),
        ];

        let (norm, _t) = normalize_points_3d(&points).unwrap();

        let cx: f64 = norm.iter().map(|p| p.x).sum::<f64>() / norm.len() as f64;
        let cy: f64 = norm.iter().map(|p| p.y).sum::<f64>() / norm.len() as f64;
        let cz: f64 = norm.iter().map(|p| p.z).sum::<f64>() / norm.len() as f64;

        assert!(cx.abs() < 1e-10);
        assert!(cy.abs() < 1e-10);
        assert!(cz.abs() < 1e-10);

        let mean_dist: f64 = norm
            .iter()
            .map(|p| (p.x * p.x + p.y * p.y + p.z * p.z).sqrt())
            .sum::<f64>()
            / norm.len() as f64;
        assert!((mean_dist - 3.0_f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn quadratic_two_roots() {
        let roots = solve_quadratic_real(1.0, -3.0, 2.0);
        assert_eq!(roots.len(), 2);
        assert!((roots[0] - 1.0).abs() < 1e-10);
        assert!((roots[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn quadratic_one_root() {
        let roots = solve_quadratic_real(1.0, -2.0, 1.0);
        assert_eq!(roots.len(), 1);
        assert!((roots[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn quadratic_no_roots() {
        let roots = solve_quadratic_real(1.0, 0.0, 1.0);
        assert_eq!(roots.len(), 0);
    }

    #[test]
    fn cubic_three_roots() {
        let roots = solve_cubic_real(1.0, -6.0, 11.0, -6.0);
        assert_eq!(roots.len(), 3);
        assert!((roots[0] - 1.0).abs() < 1e-6);
        assert!((roots[1] - 2.0).abs() < 1e-6);
        assert!((roots[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn quartic_two_roots() {
        let roots = solve_quartic_real(1.0, 0.0, -5.0, 0.0, 4.0);
        assert_eq!(roots.len(), 4);
        assert!((roots[0] - -2.0).abs() < 1e-6);
        assert!((roots[1] - -1.0).abs() < 1e-6);
        assert!((roots[2] - 1.0).abs() < 1e-6);
        assert!((roots[3] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn svd_extraction_3x3() {
        let mut v_t = DMatrix::zeros(9, 9);
        for i in 0..9 {
            v_t[(8, i)] = (i + 1) as f64;
        }

        let m = mat3_from_svd_row(&v_t, 8);

        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(0, 1)], 2.0);
        assert_eq!(m[(0, 2)], 3.0);
        assert_eq!(m[(1, 0)], 4.0);
        assert_eq!(m[(2, 2)], 9.0);
    }

    #[test]
    fn svd_extraction_3x4() {
        let mut v_t = DMatrix::zeros(12, 12);
        for i in 0..12 {
            v_t[(11, i)] = (i + 1) as f64;
        }

        let m = mat34_from_svd_row(&v_t, 11);

        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(0, 3)], 4.0);
        assert_eq!(m[(1, 0)], 5.0);
        assert_eq!(m[(2, 3)], 12.0);
    }

    /// Rows spanning the orthogonal complement of a known unit vector recover
    /// that vector (up to sign) as the null space, with descending singular
    /// values.
    #[test]
    fn null_space_recovers_known_vector() {
        let target = DVector::from_vec(vec![1.0, -2.0, 0.5]);
        let target_unit = &target / target.norm();
        let mut a = DMatrix::<Real>::zeros(40, 3);
        for i in 0..40 {
            let t = i as Real * 0.31;
            // Both orthogonal to target=[1,-2,0.5]: e1 and target×e1.
            let e1 = DVector::from_vec(vec![2.0, 1.0, 0.0]);
            let e2 = DVector::from_vec(vec![-0.5, 1.0, 5.0]);
            let row = e1 * t.cos() + e2 * t.sin();
            for c in 0..3 {
                a[(i, c)] = row[c];
            }
        }
        let ns = null_space(&a).unwrap();
        let v = &ns.vector / ns.vector.norm();
        let diff: DVector<Real> = &v - &target_unit;
        let sum: DVector<Real> = &v + &target_unit;
        assert!(diff.norm().min(sum.norm()) < 1e-6);
        assert!(ns.singular_values.windows(2).all(|w| w[0] >= w[1]));
    }

    /// A non-finite design yields an error, never a hang or panic.
    #[test]
    fn null_space_rejects_non_finite() {
        let mut a = DMatrix::<Real>::zeros(8, 3);
        a[(0, 0)] = Real::NAN;
        assert!(null_space(&a).is_err());
    }

    /// A slightly perturbed rotation projects back to a proper rotation
    /// (orthonormal, det = +1) close to the original.
    #[test]
    fn project_to_so3_recovers_rotation() {
        use nalgebra::Rotation3;
        let r = *Rotation3::from_euler_angles(0.2, -0.35, 0.1).matrix();
        let mut noisy = r;
        noisy[(0, 1)] += 0.02;
        noisy[(2, 0)] -= 0.015;
        let proj = project_to_so3(&noisy).unwrap();
        assert!((proj.determinant() - 1.0).abs() < 1e-9, "det != 1");
        assert!(
            (proj * proj.transpose() - Mat3::identity()).norm() < 1e-9,
            "not orthonormal"
        );
        assert!((proj - r).norm() < 0.05, "projection drifted from input");
    }

    /// A reflection (det < 0) is corrected to a proper rotation (det = +1).
    #[test]
    fn project_to_so3_fixes_reflection() {
        // diag(1, 1, -1) is an orthogonal reflection with det = -1.
        let refl = Mat3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0);
        let proj = project_to_so3(&refl).unwrap();
        assert!((proj.determinant() - 1.0).abs() < 1e-9, "det != 1");
    }

    #[test]
    fn project_to_so3_rejects_non_finite() {
        let mut m = Mat3::identity();
        m[(1, 2)] = f64::NAN;
        assert!(project_to_so3(&m).is_err());
    }

    #[test]
    fn cubic_small_separation_and_non_finite_roots() {
        // x^3 - 3e-4 x = 0 has disc = -1e-12 and 3 distinct real roots: ±sqrt(3e-4), 0.
        let roots = solve_cubic_real(1.0, 0.0, -3e-4, 0.0);
        let s = (3e-4_f64).sqrt();
        assert_eq!(roots.len(), 3, "got {roots:?}");
        assert!((roots[0] + s).abs() < 1e-12);
        assert!(roots[1].abs() < 1e-12);
        assert!((roots[2] - s).abs() < 1e-12);

        assert!(solve_quadratic_real(f64::NAN, 1.0, 1.0).is_empty());
        assert!(solve_cubic_real(1.0, f64::INFINITY, 1.0, 1.0).is_empty());
        assert!(solve_quartic_real(1e-200, 0.0, 0.0, 0.0, 1e200).is_empty());

        // Small-scale quadratic without absolute eps cutoff, and no cancellation.
        let q = solve_quadratic_real(1e-13, -3e-13, 2e-13);
        assert_eq!(q.len(), 2, "got {q:?}");
        assert!((q[0] - 1.0).abs() < 1e-9);
        assert!((q[1] - 2.0).abs() < 1e-9);

        let q_cancel = solve_quadratic_real(1.0, -1e9, 1.0);
        assert_eq!(q_cancel.len(), 2);
        assert!((q_cancel[0] - 1e-9).abs() < 1e-18);
    }

    #[test]
    fn normalize_rejects_nan_and_overflow() {
        assert!(normalize_points_2d(&[Pt2::new(0.0, 0.0), Pt2::new(f64::NAN, 1.0)]).is_none());
        assert!(
            normalize_points_3d(&[Pt3::new(0.0, 0.0, 0.0), Pt3::new(1.0, f64::INFINITY, 0.0)])
                .is_none()
        );
        assert!(normalize_points_2d(&[Pt2::new(-1e308, 0.0), Pt2::new(1e308, 0.0)]).is_none());
    }
}
