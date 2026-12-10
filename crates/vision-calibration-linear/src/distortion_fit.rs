//! Closed-form distortion coefficient estimation from homography residuals.
//!
//! This module implements a linear least-squares approximation to estimate
//! Brown-Conrady distortion parameters (k1, k2, k3, p1, p2) from pixel residuals
//! observed when comparing homography-predicted positions with actual observations.
//!
//! # Algorithm Overview
//!
//! Given camera intrinsics K and multiple views with known homographies H_i:
//!
//! 1. For each 2D-2D correspondence (board point → pixel):
//!    - Compute ideal pixel: `p_ideal = K * H * board_point`
//!    - Convert both to normalized coords: `n_ideal = K^-1 * p_ideal`, `n_obs = K^-1 * p_obs`
//!    - The residual `n_obs - n_ideal` contains distortion effects
//!
//! 2. Model the distortion as a linear function of radial and tangential coefficients:
//!    - Radial: `n_dist = n_undist * (1 + k1*r² + k2*r⁴ + k3*r⁶)`
//!    - Tangential: additional terms with p1, p2
//!
//! 3. Linearize and solve the overdetermined system `A*x = b` via SVD
//!
//! # When to Use
//!
//! This estimator is intended for **initialization** before non-linear refinement.
//! It works well for small-to-moderate distortion but may be inaccurate for
//! wide-angle lenses with severe distortion.
//!
//! # Limitations
//!
//! - Assumes distortion is small enough that linearization is valid
//! - Requires sufficient radial diversity (points at various distances from principal point)
//! - Cannot handle degenerate cases where all points are near the image center
//!
//! # References
//!
//! - Z. Zhang, "A Flexible New Technique for Camera Calibration," PAMI 2000
//! - OpenCV calibration implementation

use crate::Error;
use crate::math::ridge_lstsq;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use vision_calibration_core::{BrownConrady5, Mat3, Pt2, Real, Vec2, Vec3, View};

/// Options controlling distortion parameter estimation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DistortionFitOptions {
    /// Fix tangential distortion coefficients (p1, p2) to zero.
    ///
    /// When `true`, only radial coefficients (k1, k2, k3) are estimated.
    /// Tangential distortion models decentering and thin prism effects,
    /// which are often negligible for well-manufactured lenses.
    pub fix_tangential: bool,

    /// Fix the third radial coefficient (k3) to zero.
    ///
    /// The k3 term (r⁶) can overfit with typical calibration data.
    /// Recommended to keep fixed unless using wide-angle lenses or
    /// high-quality calibration patterns with many diverse views.
    pub fix_k3: bool,

    /// Number of undistortion iterations for the returned `BrownConrady5` model.
    ///
    /// This does not affect the estimation process, only the iterative
    /// undistortion behavior of the returned distortion model.
    pub iters: u32,

    /// Hold the first radial coefficient `k1` at this value instead of
    /// estimating it.
    ///
    /// Dimensionless: the coefficient of `r²`, with `r` in normalized camera
    /// coordinates. Any finite value; a non-finite one is an
    /// [`Error::InvalidInput`]. The fixed term is removed from the residual
    /// before the solve, so the free coefficients are fitted around it. The
    /// default `None` estimates `k1`, as the fit always has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_k1: Option<Real>,

    /// Hold the second radial coefficient `k2` at this value instead of
    /// estimating it.
    ///
    /// Dimensionless: the coefficient of `r⁴`, with `r` in normalized camera
    /// coordinates. Any finite value; a non-finite one is an
    /// [`Error::InvalidInput`]. The default `None` estimates `k2`, as the fit
    /// always has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_k2: Option<Real>,
}

impl Default for DistortionFitOptions {
    fn default() -> Self {
        Self {
            fix_tangential: false,
            fix_k3: true, // Conservative default: k1, k2, p1, p2 (k3 fixed)
            iters: 8,
            fixed_k1: None,
            fixed_k2: None,
        }
    }
}

impl DistortionFitOptions {
    /// Construct default linear distortion-fit options (`fix_k3 = true`, `iters = 8`).
    pub fn new() -> Self {
        Self::default()
    }

    /// The value of each coefficient the fit holds, in the order
    /// `k1, k2, k3, p1, p2`; `None` for an estimated one.
    fn fixed_coefficients(&self) -> [Option<Real>; 5] {
        [
            self.fixed_k1,
            self.fixed_k2,
            self.fix_k3.then_some(0.0),
            self.fix_tangential.then_some(0.0),
            self.fix_tangential.then_some(0.0),
        ]
    }

    /// Reject a non-finite fixed radial coefficient.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if [self.fixed_k1, self.fixed_k2]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(Error::invalid_input("fixed_k1 and fixed_k2 must be finite"));
        }
        Ok(())
    }

    /// The starting distortion of an iterative fit: `distortion` with the
    /// coefficients these options hold set to their fixed values.
    pub(crate) fn apply_fixed(&self, mut distortion: BrownConrady5<Real>) -> BrownConrady5<Real> {
        let [k1, k2, k3, p1, p2] = self.fixed_coefficients();
        distortion.k1 = k1.unwrap_or(distortion.k1);
        distortion.k2 = k2.unwrap_or(distortion.k2);
        distortion.k3 = k3.unwrap_or(distortion.k3);
        distortion.p1 = p1.unwrap_or(distortion.p1);
        distortion.p2 = p2.unwrap_or(distortion.p2);
        distortion.iters = self.iters;
        distortion
    }
}

/// View metadata storing the homography used for distortion fitting.
pub struct MetaHomography {
    /// Homography mapping planar board coordinates to pixel coordinates.
    pub homography: Mat3,
}

/// A single view's observations for distortion fitting.
///
/// Each view contains:
/// - A homography mapping 2D board points to pixels (computed WITHOUT distortion correction)
/// - Corresponding 2D board points and observed pixel coordinates
///
/// The homography represents the "ideal" pinhole projection, and residuals
/// between homography predictions and observations reveal distortion effects.
pub type DistortionView = View<MetaHomography>;

/// Estimate Brown-Conrady distortion from multiple views with known intrinsics.
///
/// Each view must have a homography mapping board points to pixels. This function
/// assumes the homographies were computed WITHOUT distortion correction (i.e., using
/// distorted pixel observations).
///
/// # Arguments
///
/// * `intrinsics` - Camera intrinsics matrix K (3x3)
/// * `views` - Multiple views with homographies and point correspondences
/// * `opts` - Options controlling which parameters to estimate
///
/// # Returns
///
/// Estimated distortion coefficients as a `BrownConrady5<Real>` struct.
///
/// # Errors
///
/// - [`Error::InsufficientData`]: Insufficient points for the requested parameter count
/// - [`Error::Singular`]: `K` matrix is singular or the normal system is singular
/// - [`Error::InvalidInput`]: All points near image center (no radial
///   diversity), or a non-finite `fixed_k1` / `fixed_k2`
/// - [`Error::Numerical`]: Non-finite distortion parameters computed
///
/// # Fixed coefficients
///
/// A coefficient the options hold (`fixed_k1`, `fixed_k2`, and `k3`, `p1`,
/// `p2` at zero under `fix_k3` / `fix_tangential`) is not a column of the
/// solve: its contribution is subtracted from each residual and the
/// returned model carries the fixed value. With every coefficient held, no
/// solve is needed and the fixed values are returned as they are.
///
/// # Coordinate Conventions
///
/// - Input pixels are **distorted** (raw observations from detections)
/// - Homographies computed from **distorted** pixels
/// - K represents the **undistorted** camera model
///
/// # Example
///
/// ```
/// use vision_calibration_core::{CorrespondenceView, Mat3, Pt2, Pt3, View};
/// use vision_calibration_linear::distortion_fit::{
///     estimate_distortion_from_homographies, DistortionFitOptions, DistortionView, MetaHomography,
/// };
///
/// let k = Mat3::identity(); // Your intrinsics
/// let obs = CorrespondenceView::new(
///     vec![
///         Pt3::new(0.0, 0.0, 0.0),
///         Pt3::new(1.0, 0.0, 0.0),
///         Pt3::new(1.0, 1.0, 0.0),
///         Pt3::new(0.0, 1.0, 0.0),
///     ],
///     vec![
///         Pt2::new(320.0, 240.0),
///         Pt2::new(420.0, 240.0),
///         Pt2::new(420.0, 340.0),
///         Pt2::new(320.0, 340.0),
///     ],
/// )
/// .unwrap();
/// let views = vec![DistortionView::new(
///     obs,
///     MetaHomography {
///         homography: Mat3::identity(),
///     },
/// )];
/// let opts = DistortionFitOptions::default();
/// let distortion = estimate_distortion_from_homographies(&k, &views, opts).unwrap();
/// ```
pub fn estimate_distortion_from_homographies(
    intrinsics: &Mat3,
    views: &[DistortionView],
    opts: DistortionFitOptions,
) -> Result<BrownConrady5<Real>, Error> {
    opts.validate()?;
    let fixed = opts.fixed_coefficients();
    let n_params = fixed.iter().filter(|p| p.is_none()).count();
    if n_params == 0 {
        return Ok(opts.apply_fixed(BrownConrady5::default()));
    }

    // Count total points
    let total_points: usize = views.iter().map(|v| v.obs.points_2d.len()).sum();

    #[allow(clippy::manual_div_ceil)] // Type ambiguity with div_ceil on usize
    let min_points = (n_params + 1) / 2 + 2; // Need overdetermined system
    if total_points < min_points {
        return Err(Error::InsufficientData {
            need: min_points,
            got: total_points,
        });
    }

    // Invert intrinsics once
    let k_inv = intrinsics.try_inverse().ok_or(Error::Singular)?;

    // Build design matrix A and observation vector b
    // Each point contributes 2 rows (x and y residuals)
    let mut a = DMatrix::<Real>::zeros(2 * total_points, n_params);
    let mut b = nalgebra::DVector::<Real>::zeros(2 * total_points);

    let mut row_idx = 0;
    let mut max_r2 = 0.0;
    for view in views {
        for (board_pt, pixel_obs) in view.obs.points_3d.iter().zip(&view.obs.points_2d) {
            // Compute ideal pixel via homography
            let board_h = Vec3::new(board_pt.x, board_pt.y, 1.0);
            let pixel_ideal_h = view.meta.homography * board_h;
            let pixel_ideal = Pt2::new(
                pixel_ideal_h.x / pixel_ideal_h.z,
                pixel_ideal_h.y / pixel_ideal_h.z,
            );

            // Convert both to normalized coordinates
            let n_ideal_h = k_inv * Vec3::new(pixel_ideal.x, pixel_ideal.y, 1.0);
            let n_ideal = Vec2::new(n_ideal_h.x / n_ideal_h.z, n_ideal_h.y / n_ideal_h.z);

            let n_obs_h = k_inv * Vec3::new(pixel_obs.x, pixel_obs.y, 1.0);
            let n_obs = Vec2::new(n_obs_h.x / n_obs_h.z, n_obs_h.y / n_obs_h.z);

            // Skip points whose projection is non-finite. A near-degenerate
            // view's homography can map a board point near infinity; a single
            // inf entry turns `AᵀA` into NaN, which hangs nalgebra's unbounded
            // SVD iteration. Such rows are left zero (harmless in `AᵀA`).
            if !(n_ideal.x.is_finite()
                && n_ideal.y.is_finite()
                && n_obs.x.is_finite()
                && n_obs.y.is_finite())
            {
                continue;
            }

            // Residual (contains distortion effects)
            let mut residual = n_obs - n_ideal;

            // Radial distance squared
            let x = n_ideal.x;
            let y = n_ideal.y;
            let r2 = x * x + y * y;
            if r2 > max_r2 {
                max_r2 = r2;
            }
            let r4 = r2 * r2;
            let r6 = r4 * r2;

            // Build row for this point
            // Distortion model: n_obs ≈ n_ideal + distortion(n_ideal)
            // For radial: distortion_x = x * (k1*r² + k2*r⁴ + k3*r⁶)
            // For tangential: distortion_x += 2*p1*xy + p2*(r² + 2*x²)

            let xy = x * y;
            let x2 = x * x;
            let y2 = y * y;
            // Columns in the order k1, k2, k3, p1, p2.
            let columns = [
                (x * r2, y * r2),
                (x * r4, y * r4),
                (x * r6, y * r6),
                (2.0 * xy, r2 + 2.0 * y2),
                (r2 + 2.0 * x2, 2.0 * xy),
            ];
            let mut col_idx = 0;
            for ((a_x, a_y), value) in columns.into_iter().zip(fixed) {
                if let Some(value) = value {
                    // A zero coefficient contributes nothing, even where an
                    // unused high-order term overflows at an extreme point.
                    if value != 0.0 {
                        residual -= Vec2::new(a_x, a_y) * value;
                    }
                } else {
                    a[(row_idx, col_idx)] = a_x;
                    a[(row_idx + 1, col_idx)] = a_y;
                    col_idx += 1;
                }
            }

            // Observation vector
            b[row_idx] = residual.x;
            b[row_idx + 1] = residual.y;

            row_idx += 2;
        }
    }

    if !max_r2.is_finite() || max_r2 < 1e-6 {
        return Err(Error::invalid_input(
            "degenerate configuration for distortion estimation",
        ));
    }

    // Solve the overdetermined system `A x = b` via ridge-regularized normal equations.
    let max_diag = (0..n_params)
        .map(|j| a.column(j).norm_squared())
        .fold(0.0_f64, f64::max);
    let lambda = 1e-9 * max_diag.max(1.0);
    let x = ridge_lstsq(&a, &b, lambda)?;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::numerical(
            "distortion normal-equations solve produced non-finite parameters",
        ));
    }

    let mut fitted = x.iter().copied();
    let [k1, k2, k3, p1, p2] = fixed.map(|value| {
        value.unwrap_or_else(|| {
            fitted
                .next()
                .expect("the solve has one column per free coefficient")
        })
    });

    Ok(BrownConrady5 {
        k1,
        k2,
        k3,
        p1,
        p2,
        iters: opts.iters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Matrix3, Rotation3, Translation3, Vector3};
    use vision_calibration_core::{CorrespondenceView, DistortionModel, Pt3};

    fn make_kmtx() -> Mat3 {
        Matrix3::new(800.0, 0.0, 640.0, 0.0, 800.0, 360.0, 0.0, 0.0, 1.0)
    }

    fn synthetic_homography_with_distortion(
        kmtx: &Mat3,
        dist: &BrownConrady5<Real>,
        rot: Rotation3<Real>,
        t: Vector3<Real>,
        board_points: &[Pt3],
    ) -> (Mat3, Vec<Pt2>) {
        // Construct pose
        let iso = Isometry3::from_parts(Translation3::from(t), rot.into());

        // Generate distorted pixels
        let mut pixels = Vec::new();
        for bp in board_points {
            let p3d = iso.transform_point(bp);
            if p3d.z <= 0.0 {
                continue;
            }
            let n_undist = Pt2::new(p3d.x / p3d.z, p3d.y / p3d.z);
            let n_dist = dist.distort(&n_undist);
            let pixel_h = kmtx * Vec3::new(n_dist.x, n_dist.y, 1.0);
            pixels.push(Pt2::new(pixel_h.x / pixel_h.z, pixel_h.y / pixel_h.z));
        }

        // Compute homography from undistorted normalized coordinates
        // H = K [r1 r2 t]
        let binding = iso.rotation.to_rotation_matrix();
        let r_mat = binding.matrix();
        let r1 = r_mat.column(0);
        let r2 = r_mat.column(1);

        let mut hmtx = Mat3::zeros();
        hmtx.set_column(0, &(kmtx * r1));
        hmtx.set_column(1, &(kmtx * r2));
        hmtx.set_column(2, &(kmtx * t));

        (hmtx, pixels)
    }

    #[test]
    fn synthetic_radial_only_recovers_k1_k2() {
        let kmtx = make_kmtx();
        let dist_gt = BrownConrady5 {
            k1: -0.2,
            k2: 0.05,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        };

        // Generate board points (7x7 grid, 30mm spacing)
        let mut board_points = Vec::new();
        for i in 0..7 {
            for j in 0..7 {
                board_points.push(Pt3::new(i as Real * 30.0, j as Real * 30.0, 0.0));
            }
        }

        // Three diverse views
        let poses = vec![
            (
                Rotation3::from_euler_angles(0.1, 0.0, 0.05),
                Vector3::new(100.0, -50.0, 1000.0),
            ),
            (
                Rotation3::from_euler_angles(-0.05, 0.15, -0.1),
                Vector3::new(-50.0, 100.0, 1200.0),
            ),
            (
                Rotation3::from_euler_angles(0.2, -0.1, 0.0),
                Vector3::new(0.0, 0.0, 900.0),
            ),
        ];

        let mut views = Vec::new();
        for (rot, t) in poses {
            let (h, pixels) =
                synthetic_homography_with_distortion(&kmtx, &dist_gt, rot, t, &board_points);
            views.push(DistortionView::new(
                CorrespondenceView::new(board_points.clone(), pixels.clone()).unwrap(),
                MetaHomography { homography: h },
            ));
        }

        let opts = DistortionFitOptions {
            fix_tangential: true,
            fix_k3: true,
            iters: 8,
            ..DistortionFitOptions::default()
        };

        let dist_est = estimate_distortion_from_homographies(&kmtx, &views, opts).unwrap();

        println!("Ground truth: k1={}, k2={}", dist_gt.k1, dist_gt.k2);
        println!("Estimated:    k1={}, k2={}", dist_est.k1, dist_est.k2);

        // Linear approximation, expect ~20-30% accuracy
        assert!((dist_est.k1 - dist_gt.k1).abs() < 0.1, "k1 error too large");
        assert!(
            (dist_est.k2 - dist_gt.k2).abs() < 0.03,
            "k2 error too large"
        );
        assert_eq!(dist_est.k3, 0.0);
        assert_eq!(dist_est.p1, 0.0);
        assert_eq!(dist_est.p2, 0.0);

        // Either radial coefficient held at its true value: the other one is
        // fitted around it, closer to the truth than the joint fit.
        let mut fixed_k1 = opts;
        fixed_k1.fixed_k1 = Some(dist_gt.k1);
        let d = estimate_distortion_from_homographies(&kmtx, &views, fixed_k1).unwrap();
        assert_eq!(d.k1, dist_gt.k1);
        assert!((d.k2 - dist_gt.k2).abs() < 0.002, "k2 = {}", d.k2);

        let mut fixed_k2 = opts;
        fixed_k2.fixed_k2 = Some(dist_gt.k2);
        let d = estimate_distortion_from_homographies(&kmtx, &views, fixed_k2).unwrap();
        assert_eq!(d.k2, dist_gt.k2);
        assert!((d.k1 - dist_gt.k1).abs() < 0.002, "k1 = {}", d.k1);

        // Every coefficient held: the fixed values come back as they are.
        let mut all_fixed = fixed_k1;
        all_fixed.fixed_k2 = Some(dist_gt.k2);
        let d = estimate_distortion_from_homographies(&kmtx, &views, all_fixed).unwrap();
        assert_eq!(
            [d.k1, d.k2, d.k3, d.p1, d.p2],
            [dist_gt.k1, dist_gt.k2, 0.0, 0.0, 0.0]
        );
        assert_eq!(d.iters, all_fixed.iters);
    }

    #[test]
    fn non_finite_fixed_coefficient_is_invalid_input() {
        let views: Vec<DistortionView> = Vec::new();
        for (k1, k2) in [
            (Some(Real::NAN), None),
            (None, Some(Real::INFINITY)),
            (Some(0.1), Some(Real::NEG_INFINITY)),
        ] {
            let opts = DistortionFitOptions {
                fixed_k1: k1,
                fixed_k2: k2,
                ..DistortionFitOptions::default()
            };
            let err = estimate_distortion_from_homographies(&make_kmtx(), &views, opts)
                .expect_err("non-finite fixed value");
            assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        }
    }

    #[test]
    fn options_json_round_trip() {
        // Without the fixed coefficients the JSON is what it always was, and
        // that JSON still reads.
        let default = DistortionFitOptions::default();
        let json = serde_json::to_value(default).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"fix_tangential": false, "fix_k3": true, "iters": 8})
        );
        let back: DistortionFitOptions = serde_json::from_value(json).unwrap();
        assert_eq!(back.fixed_k1, None);
        assert_eq!(back.fixed_k2, None);
        assert_eq!(
            (back.fix_tangential, back.fix_k3, back.iters),
            (false, true, 8)
        );

        let fixed = DistortionFitOptions {
            fixed_k1: Some(-0.25),
            fixed_k2: Some(0.0625),
            ..DistortionFitOptions::default()
        };
        let json = serde_json::to_string(&fixed).unwrap();
        assert!(json.contains("\"fixed_k1\":-0.25"), "{json}");
        let back: DistortionFitOptions = serde_json::from_str(&json).unwrap();
        assert_eq!(back.fixed_k1, Some(-0.25));
        assert_eq!(back.fixed_k2, Some(0.0625));
    }

    #[test]
    fn tangential_distortion_estimation_reasonable() {
        let kmtx = make_kmtx();
        let dist_gt = BrownConrady5 {
            k1: -0.15,
            k2: 0.02,
            k3: 0.0,
            p1: 0.001,
            p2: -0.002,
            iters: 8,
        };

        let mut board_points = Vec::new();
        for i in 0..7 {
            for j in 0..7 {
                board_points.push(Pt3::new(i as Real * 30.0, j as Real * 30.0, 0.0));
            }
        }

        let poses = vec![
            (
                Rotation3::from_euler_angles(0.1, 0.0, 0.05),
                Vector3::new(100.0, -50.0, 1000.0),
            ),
            (
                Rotation3::from_euler_angles(-0.05, 0.15, -0.1),
                Vector3::new(-50.0, 100.0, 1200.0),
            ),
            (
                Rotation3::from_euler_angles(0.2, -0.1, 0.0),
                Vector3::new(0.0, 0.0, 900.0),
            ),
            (
                Rotation3::from_euler_angles(0.0, 0.2, 0.1),
                Vector3::new(80.0, 80.0, 1100.0),
            ),
        ];

        let mut views = Vec::new();
        for (rot, t) in poses {
            let (h, pixels) =
                synthetic_homography_with_distortion(&kmtx, &dist_gt, rot, t, &board_points);
            views.push(DistortionView::new(
                CorrespondenceView::new(board_points.clone(), pixels.clone()).unwrap(),
                MetaHomography { homography: h },
            ));
        }

        let opts = DistortionFitOptions {
            fix_tangential: false,
            fix_k3: true,
            iters: 8,
            ..DistortionFitOptions::default()
        };

        let dist_est = estimate_distortion_from_homographies(&kmtx, &views, opts).unwrap();

        println!(
            "Ground truth: k1={}, k2={}, p1={}, p2={}",
            dist_gt.k1, dist_gt.k2, dist_gt.p1, dist_gt.p2
        );
        println!(
            "Estimated:    k1={}, k2={}, p1={}, p2={}",
            dist_est.k1, dist_est.k2, dist_est.p1, dist_est.p2
        );

        // Check sign and order of magnitude
        assert!(
            dist_est.k1.signum() == dist_gt.k1.signum(),
            "k1 sign mismatch"
        );
        assert!(dist_est.p1.abs() < 0.01, "p1 order of magnitude reasonable");
        assert!(dist_est.p2.abs() < 0.01, "p2 order of magnitude reasonable");
    }

    #[test]
    fn degenerate_zero_radius_board_is_rejected() {
        let kmtx = make_kmtx();
        let dist_gt = BrownConrady5 {
            k1: -0.2,
            k2: 0.05,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        };
        // Points tightly clustered around the optical axis (max r^2 << 1e-6)
        // while their pixel projections sit near (cx, cy) = (640, 360).
        let mut board_points = Vec::new();
        for i in 0..7 {
            for j in 0..7 {
                board_points.push(Pt3::new(i as Real * 1e-5, j as Real * 1e-5, 0.0));
            }
        }
        let poses = vec![
            (
                Rotation3::from_euler_angles(0.05, 0.0, 0.02),
                Vector3::new(0.0, 0.0, 1.0),
            ),
            (
                Rotation3::from_euler_angles(-0.02, 0.04, -0.03),
                Vector3::new(0.0, 0.0, 1.2),
            ),
        ];
        let mut views = Vec::new();
        for (rot, t) in poses {
            let (h, pixels) =
                synthetic_homography_with_distortion(&kmtx, &dist_gt, rot, t, &board_points);
            views.push(DistortionView::new(
                CorrespondenceView::new(board_points.clone(), pixels).unwrap(),
                MetaHomography { homography: h },
            ));
        }
        let opts = DistortionFitOptions {
            fix_tangential: true,
            fix_k3: true,
            iters: 8,
            ..DistortionFitOptions::default()
        };
        let err = estimate_distortion_from_homographies(&kmtx, &views, opts).unwrap_err();
        assert!(matches!(err, crate::Error::InvalidInput { .. }), "{err:?}");
    }
}
