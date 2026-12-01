//! Essential matrix estimation using the 5-point algorithm and a linear solver.
//!
//! Implements Nistér's minimal solver for essential matrices from five
//! bearing correspondences, and a linear (≥8-point) overdetermined solver for
//! use in RANSAC refit on large inlier sets. Bearings are rays from each
//! camera's own unprojection, so the solvers serve every camera model.

use super::polynomial::build_polynomial_system;
use crate::math::{
    DECOMPOSITION_MAX_ITER, bounded_svd, dlt_rank_ok, ensure_finite, mat3_from_row,
};
use crate::{GeometryError, Result};
use nalgebra::{DMatrix, SMatrix, linalg::Schur};
use vision_calibration_core::linalg::{mat3_from_vec, null_space};
use vision_calibration_core::{Mat3, Real, Vec3};

/// Row of the epipolar design matrix for one bearing pair, `b2ᵀ E b1 = 0` with
/// `E` in row-major order. Each bearing is normalized to unit length first.
fn design_row(b1: &Vec3, b2: &Vec3) -> Result<[Real; 9]> {
    let norm = |b: &Vec3| -> Result<Vec3> {
        let n = b.norm();
        if n.is_finite() && n > 0.0 {
            Ok(b / n)
        } else {
            Err(GeometryError::degenerate(
                "essential-matrix bearing is zero or not finite",
            ))
        }
    };
    let q1 = norm(b1)?;
    let q2 = norm(b2)?;
    Ok([
        q2.x * q1.x,
        q2.x * q1.y,
        q2.x * q1.z,
        q2.y * q1.x,
        q2.y * q1.y,
        q2.y * q1.z,
        q2.z * q1.x,
        q2.z * q1.y,
        q2.z * q1.z,
    ])
}

/// 5-point algorithm for the essential matrix on bearings.
///
/// `b1[i]` and `b2[i]` are the bearings (rays in each camera's frame, any
/// nonzero length) of point `i` in the two views, so the returned `E` satisfies
/// `b2ᵀ E b1 = 0`. Bearings come from a camera's unprojection; for a pinhole,
/// `(x, y, 1)` of the normalized coordinates is one. Returns up to ten candidate essential matrices that satisfy the cubic
/// constraints; choose the physically valid one by cheirality or by
/// reprojection error against additional correspondences.
///
/// Unlike fundamental matrix solvers, this does **not** apply Hartley
/// normalization — calibrated coordinates are already well-conditioned.
pub fn essential_5point(b1: &[Vec3], b2: &[Vec3]) -> Result<Vec<Mat3>> {
    ensure_finite("first-view bearing", b1.iter().flat_map(|v| v.iter()))?;
    ensure_finite("second-view bearing", b2.iter().flat_map(|v| v.iter()))?;
    let (pts1, pts2) = (b1, b2);
    if pts1.len() != pts2.len() {
        return Err(GeometryError::CountMismatch {
            expected: pts1.len(),
            got: pts2.len(),
        });
    }
    if pts1.len() != 5 {
        return Err(GeometryError::InsufficientData {
            need: 5,
            got: pts1.len(),
        });
    }

    // The 5×9 design matrix, padded with zero rows to 9×9 for the SVD.
    let mut a_work = SMatrix::<Real, 9, 9>::zeros();
    for (i, (q1, q2)) in pts1.iter().zip(pts2.iter()).enumerate() {
        for (c, v) in design_row(q1, q2)?.into_iter().enumerate() {
            a_work[(i, c)] = v;
        }
    }

    let svd = bounded_svd(a_work)?;
    if !dlt_rank_ok(svd.singular_values.as_slice(), 9, 4, 1e-7) {
        return Err(GeometryError::degenerate(
            "rank-deficient 5-point system: degenerate or duplicate bearings",
        ));
    }
    let v_t = svd
        .v_t
        .ok_or_else(|| GeometryError::numerical("SVD failed"))?;

    let e1 = mat3_from_row(&v_t, 5);
    let e2 = mat3_from_row(&v_t, 6);
    let e3 = mat3_from_row(&v_t, 7);
    let e4 = mat3_from_row(&v_t, 8);

    let eqs = build_polynomial_system(&e1, &e2, &e3, &e4);

    let mut m = DMatrix::<Real>::zeros(10, 20);
    for (r, row) in eqs.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            m[(r, c)] = val;
        }
    }

    let m1 = m.view((0, 0), (10, 10)).into_owned();
    let m2 = m.view((0, 10), (10, 10)).into_owned();

    let m1_lu = m1.lu();
    let c = m1_lu
        .solve(&(-m2))
        .ok_or_else(|| GeometryError::numerical("Polynomial solve failed"))?;

    let mut action = SMatrix::<Real, 10, 10>::zeros();
    let deg3_rows = [2, 4, 5, 7, 8, 9];
    for (col, &row) in deg3_rows.iter().enumerate() {
        for r in 0..10 {
            action[(r, col)] = c[(row, r)];
        }
    }

    action[(2, 6)] = 1.0;
    action[(4, 7)] = 1.0;
    action[(5, 8)] = 1.0;
    action[(8, 9)] = 1.0;

    let action = action.transpose();
    if action.iter().any(|v| !v.is_finite()) {
        return Err(GeometryError::numerical("Polynomial solve failed"));
    }

    let schur = Schur::try_new(action, Real::EPSILON, DECOMPOSITION_MAX_ITER)
        .ok_or_else(|| GeometryError::numerical("Schur decomposition did not converge"))?;
    let eigvals = schur.complex_eigenvalues();

    let mut real_z: Vec<Real> = eigvals
        .iter()
        .filter(|val| val.im.abs() <= 1e-8 && val.re.is_finite())
        .map(|val| val.re)
        .collect();
    real_z.sort_by(f64::total_cmp);
    real_z.dedup_by(|a, b| (*a - *b).abs() <= 1e-7 * (1.0 + a.abs().max(b.abs())));

    let mut solutions = Vec::new();
    for z in real_z {
        let mut a_eval = action;
        for i in 0..10 {
            a_eval[(i, i)] -= z;
        }
        // A root whose eigenvector does not converge is skipped, as one
        // whose eigenvector fails the checks below is.
        let Ok(svd) = bounded_svd(a_eval) else {
            continue;
        };
        let v_t = svd
            .v_t
            .ok_or_else(|| GeometryError::numerical("SVD failed"))?;
        let vec = v_t.row(9);

        let v9 = vec[9];
        if v9.abs() < 1e-12 {
            continue;
        }

        let x = vec[6] / v9;
        let y = vec[7] / v9;
        let z_vec = vec[8] / v9;
        if !x.is_finite()
            || !y.is_finite()
            || !z_vec.is_finite()
            || (z_vec - z).abs() > 1e-2 * (1.0 + z.abs())
        {
            continue;
        }

        let e = e1 * x + e2 * y + e3 * z_vec + e4;
        if e.iter().all(|v| v.is_finite()) {
            solutions.push((z_vec, e));
        }
    }

    if solutions.is_empty() {
        return Err(GeometryError::numerical("Polynomial solve failed"));
    }

    solutions.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(solutions.into_iter().map(|(_, e)| e).collect())
}

/// Linear (≥8-point) essential matrix estimator for overdetermined systems.
///
/// Inputs are **bearings** (see [`essential_5point`]); `E` satisfies
/// `b2ᵀ E b1 = 0`. Requires `b1.len() == b2.len() >= 8`.
///
/// **Why ≥8?** The 9-column epipolar design matrix has 9 unknowns. Its null
/// space is 1-dimensional only when `rank(A) == 8`, which requires at least 8
/// linearly independent rows. With 6 or 7 correspondences the null space has
/// dimension ≥ 2 and the smallest-singular-value vector is an arbitrary element
/// of that null space — the result would be a garbage essential matrix. Use
/// [`essential_5point`] for the minimal (5-point) case.
///
/// The algorithm:
/// 1. Build the 9-column epipolar design matrix `A` (same as the 8-point
///    fundamental method, but operating on unit bearings that are already
///    well-conditioned, so Hartley normalization is omitted).
/// 2. Solve for the null-space vector (right singular vector of smallest
///    singular value) → reshape to 3×3 matrix `E_raw`.
///    When `n == 8` the 8×9 matrix is padded to 9×9 with a zero row so that
///    nalgebra's full SVD returns a 9×9 `Vᵀ`; the zero row leaves the null
///    space unchanged (still 1-dimensional).
/// 3. Project `E_raw` onto the essential manifold: SVD `E_raw = U Σ Vᵀ`;
///    replace singular values with `diag(1, 1, 0)` (up to an overall scale)
///    → `E = U diag(1,1,0) Vᵀ`.
///
/// Returns the projected essential matrix, or `Err` if the SVD fails.
pub fn essential_linear(b1: &[Vec3], b2: &[Vec3]) -> Result<Mat3> {
    ensure_finite("first-view bearing", b1.iter().flat_map(|v| v.iter()))?;
    ensure_finite("second-view bearing", b2.iter().flat_map(|v| v.iter()))?;
    let (pts1, pts2) = (b1, b2);
    if pts1.len() != pts2.len() {
        return Err(GeometryError::CountMismatch {
            expected: pts1.len(),
            got: pts2.len(),
        });
    }
    if pts1.len() < 8 {
        return Err(GeometryError::InsufficientData {
            need: 8,
            got: pts1.len(),
        });
    }

    let n = pts1.len();
    let mut a = DMatrix::<Real>::zeros(n, 9);
    for (i, (q1, q2)) in pts1.iter().zip(pts2.iter()).enumerate() {
        for (c, v) in design_row(q1, q2)?.into_iter().enumerate() {
            a[(i, c)] = v;
        }
    }

    // Solve `A e = 0` via `AᵀA` symmetric eigen (see [`null_space`]); `AᵀA` is
    // always 9×9 so the wide `n == 8` row-padding is unnecessary, and it cannot
    // trigger nalgebra's hang-prone dense SVD on large inlier sets (RANSAC refit).
    let ns = null_space(&a)?;

    // The 9-column epipolar design matrix must have rank exactly 8 (1-D null
    // space).  Degenerate calibrated ray pairs (coincident or collinear rays)
    // collapse sv[7] toward zero.
    if !dlt_rank_ok(&ns.singular_values, 9, 1, 1e-7) {
        return Err(GeometryError::degenerate(
            "rank-deficient essential system: correspondences are degenerate \
             (e.g. coincident or collinear rays)",
        ));
    }

    let e = mat3_from_vec(&ns.vector);

    // Project onto the essential manifold: singular values → (1, 1, 0).
    let svd_e = e.svd(true, true);
    let u = svd_e
        .u
        .ok_or_else(|| GeometryError::numerical("SVD failed on E"))?;
    let v_t_e = svd_e
        .v_t
        .ok_or_else(|| GeometryError::numerical("SVD failed on E"))?;
    // Average the two largest singular values to enforce the (σ, σ, 0) constraint.
    let sv = svd_e.singular_values;
    let sigma = (sv[0] + sv[1]) * 0.5;
    let s_ess = SMatrix::<Real, 3, 3>::from_diagonal(&nalgebra::Vector3::new(sigma, sigma, 0.0));
    let e_proj = u * s_ess * v_t_e;

    Ok(e_proj)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Rotation3;
    use vision_calibration_core::Pt3;

    #[test]
    fn essential_5point_fits_minimal_set() {
        let rot = Rotation3::from_euler_angles(0.1, -0.05, 0.2);
        let t = Vec3::new(0.1, 0.02, 0.03);

        let world = vec![
            Pt3::new(0.1, 0.2, 2.0),
            Pt3::new(-0.2, 0.1, 2.5),
            Pt3::new(0.3, -0.1, 3.0),
            Pt3::new(-0.15, -0.2, 2.2),
            Pt3::new(0.05, 0.3, 2.8),
        ];

        let mut pts1 = Vec::new();
        let mut pts2 = Vec::new();
        for pw in world {
            // Bearings are the camera-frame points themselves (any length).
            let pc1 = pw.coords;
            let pc2 = rot * pw + t;

            pts1.push(pc1);
            pts2.push(pc2.coords);
        }

        let sols = essential_5point(&pts1, &pts2).unwrap();
        assert!(!sols.is_empty());

        let mut best = f64::INFINITY;
        for e in &sols {
            let mut err = 0.0;
            for (p1, p2) in pts1.iter().zip(pts2.iter()) {
                let val = p2.normalize().transpose() * e * p1.normalize();
                err += val[0].abs();
            }
            best = best.min(err);
        }

        assert!(best < 1e-6, "5-point residual too large: {}", best);

        // Also verify decomposition recovers the ground truth pose.
        let mut found_good_decomp = false;
        for e in &sols {
            let decomps = crate::epipolar::decompose_essential(e).unwrap();
            for c in &decomps {
                let (r_est, t_est) = (&c.rotation, &c.translation);
                let r_diff: Mat3 = r_est.transpose() * rot.matrix();
                let cos_theta = ((r_diff.trace() - 1.0) * 0.5).clamp(-1.0, 1.0);
                let ang_deg = cos_theta.acos().to_degrees();
                let cos_t: Real = t_est.normalize().dot(&t.normalize()).abs();
                if ang_deg < 1.0 && cos_t > 0.99 {
                    found_good_decomp = true;
                }
            }
        }
        assert!(
            found_good_decomp,
            "5-point solver did not produce an E that decomposes to the correct pose"
        );
    }

    /// Helper: build synthetic calibrated correspondences from a known rotation + translation.
    fn make_calibrated_corrs(
        rot: &Rotation3<Real>,
        t: &Vec3,
        n_pts: usize,
    ) -> (Vec<Vec3>, Vec<Vec3>) {
        use vision_calibration_core::Pt3;

        // Use a reproducible set of world points.
        let world: Vec<Pt3> = (0..n_pts)
            .map(|i| {
                let fi = i as Real;
                Pt3::new(
                    0.15 * (fi * 0.7).sin(),
                    0.12 * (fi * 0.5).cos(),
                    2.0 + fi * 0.1,
                )
            })
            .collect();

        let pts1: Vec<Vec3> = world
            .iter()
            .map(|pw| Vec3::new(pw.x / pw.z, pw.y / pw.z, 1.0))
            .collect();
        let pts2: Vec<Vec3> = world
            .iter()
            .map(|pw| {
                let pc2 = rot * pw + t;
                Vec3::new(pc2.x / pc2.z, pc2.y / pc2.z, 1.0)
            })
            .collect();

        (pts1, pts2)
    }

    #[test]
    fn essential_linear_recovers_known_essential_from_8pts() {
        let rot = Rotation3::from_euler_angles(0.1, -0.05, 0.2);
        let t = Vec3::new(0.1, 0.02, 0.03);

        let (pts1, pts2) = make_calibrated_corrs(&rot, &t, 8);

        let e = essential_linear(&pts1, &pts2).unwrap();

        // Epipolar constraint: |x2^T E x1| must be near-zero for all points.
        let e_norm = e.norm();
        assert!(e_norm > 0.0, "essential_linear returned zero matrix");

        let mut max_residual: Real = 0.0;
        for (p1, p2) in pts1.iter().zip(pts2.iter()) {
            let val = (p2.normalize().transpose() * e * p1.normalize())[0].abs() / e_norm;
            if val > max_residual {
                max_residual = val;
            }
        }
        // The `AᵀA` symmetric-eigen null space (which replaced the hang-prone
        // dense SVD) squares the design's condition number, so the linear
        // estimate is a few ×1e-6 less precise than a full-SVD solve on this
        // minimal 8-point set — still an excellent seed for downstream
        // refinement. A 1e-4 bound keeps a >10× margin over the observed ~7e-6.
        assert!(
            max_residual < 1e-4,
            "Epipolar residual {:.3e} too large (expected < 1e-4)",
            max_residual
        );

        // Essential manifold: singular values must satisfy (σ, σ, 0).
        let svd = e.svd(false, false);
        let sv = svd.singular_values;
        // Normalized singular values: divide by the average of the two larger.
        let s_avg = (sv[0] + sv[1]) * 0.5;
        assert!(
            (sv[0] / s_avg - 1.0).abs() < 1e-6,
            "sv[0]/avg = {} (expected ~1.0)",
            sv[0] / s_avg
        );
        assert!(
            (sv[1] / s_avg - 1.0).abs() < 1e-6,
            "sv[1]/avg = {} (expected ~1.0)",
            sv[1] / s_avg
        );
        assert!(
            sv[2] / s_avg < 1e-6,
            "sv[2]/avg = {} (expected ~0.0)",
            sv[2] / s_avg
        );
    }

    /// Regression: 8 identical (coincident) calibrated ray pairs must return Err.
    ///
    /// Coincident points collapse all but the first singular value of the 9-column
    /// design matrix, making the null space ≥8-D.  The rank check must catch this
    /// before the arbitrary last singular vector is used.
    #[test]
    fn essential_linear_rejects_coincident_rays() {
        // All 8 ray pairs identical → the 9-column design matrix is rank 1.
        let p = Vec3::new(0.1, 0.2, 1.0);
        let pts = vec![p; 8];
        assert!(
            essential_linear(&pts, &pts).is_err(),
            "coincident ray pairs must return Err"
        );
    }

    /// Regression: 8 collinear calibrated ray pairs must return Err.
    ///
    /// All rays lying on a common plane leave the epipolar design matrix rank-
    /// deficient (null space ≥2-D), so the last singular vector is arbitrary.
    #[test]
    fn essential_linear_rejects_collinear_rays() {
        // All 8 calibrated points on the line y = 0 (horizontal image line).
        let pts1: Vec<Vec3> = (0..8)
            .map(|i| Vec3::new(i as Real * 0.05 - 0.175, 0.0, 1.0))
            .collect();
        let pts2: Vec<Vec3> = pts1
            .iter()
            .map(|p| Vec3::new(p.x + 0.01, 0.0, 1.0))
            .collect();
        assert!(
            essential_linear(&pts1, &pts2).is_err(),
            "collinear ray pairs must return Err"
        );
    }

    /// Degenerate and ill-conditioned minimal sets end, with an error or
    /// candidates, rather than hang in a decomposition: the SVDs and the
    /// Schur decomposition of the 5-point solver are bounded.
    #[test]
    fn essential_5point_ends_on_degenerate_and_ill_conditioned_sets() {
        // Five identical bearing pairs: a rank-1 design matrix.
        let p = Vec3::new(0.1, 0.2, 1.0);
        assert!(essential_5point(&[p; 5], &[p; 5]).is_err());
        // Five pairs a few ulps apart, with a huge dynamic range between
        // the components: near rank 1, ill-conditioned.
        let b1: Vec<Vec3> = (0..5)
            .map(|i| Vec3::new(1e-9 * i as Real, 1e9, 1.0 + 1e-15 * i as Real))
            .collect();
        let b2: Vec<Vec3> = (0..5)
            .map(|i| Vec3::new(1.0, 1e-12 * (i * i) as Real, 1e-9))
            .collect();
        if let Ok(sols) = essential_5point(&b1, &b2) {
            assert!(sols.iter().all(|e| e.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn essential_linear_rejects_too_few_points() {
        // The linear solver requires ≥8 correspondences (1-D null space).
        // 7 points leave a ≥2-D null space → must be rejected.
        let pts = vec![Vec3::new(0.0, 0.0, 1.0); 7];
        assert!(essential_linear(&pts, &pts).is_err());
    }

    #[test]
    fn essential_linear_rejects_mismatched_lengths() {
        let p1 = vec![Vec3::new(0.0, 0.0, 1.0); 6];
        let p2 = vec![Vec3::new(0.0, 0.0, 1.0); 5];
        assert!(essential_linear(&p1, &p2).is_err());
    }

    /// Bearings need not lie in front of the camera: a wide-angle scene with
    /// `z ≤ 0` components is solved to the same accuracy, and the bearing
    /// length is irrelevant.
    #[test]
    fn essential_5point_handles_bearings_beyond_90_degrees() {
        let rot = Rotation3::from_euler_angles(0.2, -0.1, 0.3);
        let t = Vec3::new(0.5, 0.1, -0.2);
        // Points all around the first camera, several with z < 0.
        let world = [
            Pt3::new(1.5, 0.2, -0.5),
            Pt3::new(-1.0, 0.8, 0.3),
            Pt3::new(0.4, -1.4, -0.9),
            Pt3::new(-1.2, -0.3, -1.1),
            Pt3::new(0.2, 1.1, 1.6),
        ];
        let pts1: Vec<Vec3> = world.iter().map(|p| p.coords * 3.0).collect();
        let pts2: Vec<Vec3> = world.iter().map(|p| (rot * p + t).coords * 0.2).collect();
        assert!(pts1.iter().filter(|b| b.z < 0.0).count() >= 2);

        let sols = essential_5point(&pts1, &pts2).unwrap();
        let best = sols
            .iter()
            .map(|e| {
                pts1.iter()
                    .zip(&pts2)
                    .map(|(a, b)| (b.normalize().transpose() * e * a.normalize())[0].abs())
                    .sum::<Real>()
                    / e.norm()
            })
            .fold(Real::INFINITY, Real::min);
        assert!(best < 1e-8, "5-point residual {best}");
    }
}
