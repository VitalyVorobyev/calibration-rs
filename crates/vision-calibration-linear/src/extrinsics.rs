//! Multi-camera rig extrinsics initialization.
//!
//! Estimates per-camera rig transforms and per-view rig-to-target poses from
//! per-camera target observations.

use crate::Error;
use nalgebra::{Quaternion, Translation3, UnitQuaternion};
use vision_calibration_core::{Iso3, Real, Vec3};

/// Result of multi-camera extrinsics initialization:
/// - `cam_se3_rig[cam] = T_C_R`: transform from rig frame to camera frame.
/// - `rig_se3_target[view] = T_R_T`: transform from target frame to rig frame.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ExtrinsicPoses {
    /// Per-camera transform `T_C_R` (rig frame -> camera frame), the
    /// camera's extrinsics.
    pub cam_se3_rig: Vec<Iso3>,
    /// Per-view transform `T_R_T` (target frame -> rig frame).
    pub rig_se3_target: Vec<Iso3>,
}

/// Simple SE(3) averaging:
/// - translations are averaged arithmetically
/// - rotations are averaged in quaternion space (with hemisphere correction)
///
/// Use this only for initialization; it does not preserve full rotation
/// statistics and should be refined downstream.
///
/// # Errors
///
/// [`Error::InsufficientData`] for no poses.
#[doc(hidden)]
pub fn average_isometries(poses: &[Iso3]) -> Result<Iso3, Error> {
    if poses.is_empty() {
        return Err(Error::InsufficientData { need: 1, got: 0 });
    }

    // 1) Average translation
    let mut t_sum = Vec3::zeros();
    for iso in poses {
        t_sum += iso.translation.vector;
    }
    let t_avg = t_sum / (poses.len() as Real);
    let t_avg = Translation3::from(t_avg);

    // 2) Average rotation via quaternions
    let q0 = poses[0].rotation; // reference for hemisphere
    let mut acc = nalgebra::Vector4::<Real>::zeros();

    for iso in poses {
        let q = iso.rotation;
        let coords = q.coords;
        // enforce same hemisphere to avoid cancellation
        let sign = if q0.coords.dot(&coords) < 0.0 {
            -1.0
        } else {
            1.0
        };
        acc += coords * sign;
    }

    if acc.norm_squared() == 0.0 {
        // fallback: identity rotation
        return Ok(Iso3::from_parts(t_avg, UnitQuaternion::identity()));
    }

    let acc = acc / (poses.len() as Real);
    // `UnitQuaternion` stores its quaternion coordinates as (i, j, k, w),
    // which matches the layout of `Quaternion::from_vector`.
    let q = Quaternion::from_vector(acc).normalize();
    let r_avg = UnitQuaternion::from_quaternion(q);

    Ok(Iso3::from_parts(t_avg, r_avg))
}

/// Controls for robust pose averaging. Translations use the input pose's
/// distance units, and rotations are measured in radians.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RobustMeanOptions {
    /// Maximum reweighting iterations. Zero returns the first sample without averaging.
    pub max_iters: usize,
    /// Stop once the dimensionless update norm is at most this value.
    /// Must be finite; a nonpositive value disables this early stop.
    pub tolerance: Real,
    /// Rotation scale in radians (default: one degree). Must be finite and
    /// positive.
    pub rotation_scale: Real,
    /// Translation scale in input distance units (default: one unit).
    /// Must be finite and positive; adapt this to your target's units.
    pub translation_scale: Real,
    /// Huber threshold in standardized residual units (default: 1.345).
    /// `None` disables Huber weighting; active thresholds must be finite
    /// and nonnegative. Zero keeps only exact matches to the current mean.
    pub huber_threshold: Option<Real>,
    /// Discard residuals above this dimensionless threshold (default: `None`).
    /// An active threshold must be finite and nonnegative.
    pub rejection_threshold: Option<Real>,
}

impl Default for RobustMeanOptions {
    fn default() -> Self {
        Self {
            max_iters: 30,
            tolerance: 1e-8,
            rotation_scale: 1.0_f64.to_radians(),
            translation_scale: 1.0,
            huber_threshold: Some(1.345),
            rejection_threshold: None,
        }
    }
}

impl RobustMeanOptions {
    /// Construct the default robust-mean options.
    pub fn new() -> Self {
        Self::default()
    }

    fn validate(&self) -> Result<(), Error> {
        if !self.tolerance.is_finite()
            || [self.rotation_scale, self.translation_scale]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
            || self
                .huber_threshold
                .is_some_and(|v| !v.is_finite() || v < 0.0)
            || self
                .rejection_threshold
                .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(Error::invalid_input("invalid robust pose mean options"));
        }
        Ok(())
    }

    fn residual_norm(&self, dt: Vec3, angle: Real) -> Real {
        let translation = dt.x.hypot(dt.y).hypot(dt.z);
        (translation / self.translation_scale).hypot(angle / self.rotation_scale)
    }
}

/// Average poses using Huber reweighting and optional outlier rejection.
///
/// The residual norm combines translation distance and the shortest rotation
/// angle, divided by their respective scales. Initialization picks the pose
/// minimizing the sum of these distances (ties favor input order). Iterations
/// average translation differences and rotation logarithms with the same
/// weight and apply the rotation update on SO(3). This is intended to
/// initialize a subsequent refinement, not to estimate uncertainty.
///
/// The deterministic medoid search takes quadratic time in the number of poses.
///
/// # Errors
///
/// [`Error::InsufficientData`] for no poses, [`Error::InvalidInput`] for
/// invalid options or non-finite poses, or [`Error::Numerical`] when residuals
/// overflow or a reweighting iteration finds no inliers.
pub fn average_isometries_robust(
    poses: &[Iso3],
    options: &RobustMeanOptions,
) -> Result<Iso3, Error> {
    options.validate()?;
    robust_mean(poses, options)
}

fn robust_mean(poses: &[Iso3], options: &RobustMeanOptions) -> Result<Iso3, Error> {
    if poses.is_empty() {
        return Err(Error::InsufficientData { need: 1, got: 0 });
    }
    if poses.iter().any(|p| {
        !p.translation.vector.iter().all(|v| v.is_finite())
            || !p.rotation.coords.iter().all(|v| v.is_finite())
    }) {
        return Err(Error::invalid_input("pose samples must be finite"));
    }
    let mut mean = poses[0];
    if options.max_iters == 0 {
        return Ok(mean);
    }
    let mut best = Real::INFINITY;
    let mut medoid_scores = vec![0.0; poses.len()];
    for (i, a) in poses.iter().enumerate() {
        for (j, b) in poses.iter().enumerate().take(i) {
            let distance = options.residual_norm(
                a.translation.vector - b.translation.vector,
                a.rotation.angle_to(&b.rotation),
            ) / poses.len() as Real;
            medoid_scores[i] += distance;
            medoid_scores[j] += distance;
        }
        if !medoid_scores[i].is_finite() {
            return Err(Error::numerical("non-finite robust pose distance"));
        }
    }
    for (&pose, score) in poses.iter().zip(medoid_scores) {
        if score < best {
            mean = pose;
            best = score;
        }
    }

    for _ in 0..options.max_iters {
        let mut translation = Vec3::zeros();
        let mut rotation = Vec3::zeros();
        let mut total_weight = 0.0;
        for pose in poses {
            let dt = pose.translation.vector - mean.translation.vector;
            let dr = (mean.rotation.inverse() * pose.rotation).scaled_axis();
            let norm = options.residual_norm(dt, dr.norm());
            if !norm.is_finite() {
                return Err(Error::numerical("non-finite robust pose residual"));
            }
            if options
                .rejection_threshold
                .is_some_and(|limit| norm > limit)
            {
                continue;
            }
            let weight = match options.huber_threshold {
                Some(limit) if norm > limit => limit / norm,
                _ => 1.0,
            };
            if weight > 0.0 {
                total_weight += weight;
                let fraction = weight / total_weight;
                translation += (dt - translation) * fraction;
                rotation += (dr - rotation) * fraction;
            }
        }
        if total_weight == 0.0 {
            return Err(Error::numerical("robust pose mean found no inliers"));
        }
        let step_norm = options.residual_norm(translation, rotation.norm());
        let updated_translation = mean.translation.vector + translation;
        if !step_norm.is_finite() || !updated_translation.iter().all(|v| v.is_finite()) {
            return Err(Error::numerical("non-finite robust pose update"));
        }
        mean.translation = Translation3::from(updated_translation);
        mean.rotation *= UnitQuaternion::from_scaled_axis(rotation);
        if options.tolerance > 0.0 && step_norm <= options.tolerance {
            break;
        }
    }
    Ok(mean)
}

/// Estimate rig extrinsics from per-view camera-to-target poses.
///
/// `cam_se3_target[view][cam] = Some(T_C_T)` where `T_C_T` maps points from the
/// target frame into the camera frame (i.e., target pose in the camera frame).
///
/// `ref_cam_idx` defines the rig frame by enforcing
/// `cam_se3_rig[ref_cam_idx] = Identity` (rig frame = reference camera frame).
///
/// A camera need not share a view with the reference camera: the cameras are
/// chained through their co-visibility graph (two cameras are linked when
/// they see the target in the same view). Each camera is reached from the
/// reference along a path with the fewest links, and among those through
/// the neighbour it shares the most views with (then the lowest index), so
/// a camera that shares views with the reference is always estimated from
/// them directly. Each link's relative pose is the average over the views
/// its two cameras share.
///
/// For pose samples that may include outliers, opt into
/// [`estimate_extrinsics_from_cam_target_poses_robust`] instead.
///
/// Returns `ExtrinsicPoses { cam_se3_rig, rig_se3_target }`.
///
/// # Errors
///
/// [`Error::InvalidInput`] when a camera shares no view with the reference
/// camera, directly or through other cameras (the message names the
/// cameras that cannot be reached), or a view has no valid camera poses;
/// [`Error::InsufficientData`] for no views or no cameras.
pub fn estimate_extrinsics_from_cam_target_poses(
    cam_se3_target: &[Vec<Option<Iso3>>],
    ref_cam_idx: usize,
) -> Result<ExtrinsicPoses, Error> {
    estimate_extrinsics(cam_se3_target, ref_cam_idx, average_isometries)
}

/// Estimate rig extrinsics using [`average_isometries_robust`] for both the
/// camera co-visibility links and the per-view target poses.
///
/// Inputs, reference-frame selection and co-visibility graph traversal match
/// [`estimate_extrinsics_from_cam_target_poses`]. Rejection is local to an
/// average; it does not reroute links or remove observations from the inputs.
///
/// # Errors
///
/// The errors of [`estimate_extrinsics_from_cam_target_poses`] and
/// [`average_isometries_robust`] apply.
pub fn estimate_extrinsics_from_cam_target_poses_robust(
    cam_se3_target: &[Vec<Option<Iso3>>],
    ref_cam_idx: usize,
    options: &RobustMeanOptions,
) -> Result<ExtrinsicPoses, Error> {
    options.validate()?;
    estimate_extrinsics(cam_se3_target, ref_cam_idx, |poses| {
        robust_mean(poses, options)
    })
}

fn estimate_extrinsics(
    cam_se3_target: &[Vec<Option<Iso3>>],
    ref_cam_idx: usize,
    average: impl Fn(&[Iso3]) -> Result<Iso3, Error>,
) -> Result<ExtrinsicPoses, Error> {
    let num_views = cam_se3_target.len();
    if num_views == 0 {
        return Err(Error::InsufficientData { need: 1, got: 0 });
    }

    let num_cameras = cam_se3_target[0].len();
    if num_cameras == 0 {
        return Err(Error::InsufficientData { need: 1, got: 0 });
    }
    if ref_cam_idx >= num_cameras {
        return Err(Error::invalid_input(format!(
            "invalid ref_cam_idx {} for {} cameras",
            ref_cam_idx, num_cameras
        )));
    }

    for (v_idx, view) in cam_se3_target.iter().enumerate() {
        if view.len() != num_cameras {
            return Err(Error::invalid_input(format!(
                "view {} has camera count {}, expected {}",
                v_idx,
                view.len(),
                num_cameras
            )));
        }
    }

    // 1) Estimate rig_se3_cam (camera -> rig), with rig = reference camera frame.
    //
    // Two cameras i, j seeing the target in one view give their relative
    // pose T_Ci_Cj = T_Ci_T * (T_Cj_T)^(-1). The cameras are reached from the
    // reference breadth-first through this co-visibility graph, so every
    // camera takes a path with the fewest links; among the cameras of the
    // previous layer, a camera's parent is the one it shares the most views
    // with (ties: the lowest index). Then T_R_Cj = T_R_Ci * T_Ci_Cj.
    let shared = |i: usize, j: usize| {
        cam_se3_target
            .iter()
            .filter(|view| view[i].is_some() && view[j].is_some())
            .count()
    };
    let mut rig_se3_cam: Vec<Option<Iso3>> = vec![None; num_cameras];
    rig_se3_cam[ref_cam_idx] = Some(Iso3::identity());
    let mut layer = vec![ref_cam_idx];
    while !layer.is_empty() {
        let mut next = Vec::new();
        for cam_idx in 0..num_cameras {
            if rig_se3_cam[cam_idx].is_some() {
                continue;
            }
            // The parent in this layer sharing the most views (lowest index on ties).
            let Some((parent, _)) = layer
                .iter()
                .map(|&p| (p, shared(p, cam_idx)))
                .filter(|&(_, n)| n > 0)
                .min_by_key(|&(p, n)| (std::cmp::Reverse(n), p))
            else {
                continue;
            };
            let candidates: Vec<Iso3> = cam_se3_target
                .iter()
                .filter_map(|view| match (&view[parent], &view[cam_idx]) {
                    // T_Cparent_Ccam = T_Cparent_T * (T_Ccam_T)^(-1)
                    (Some(ct_parent), Some(ct_cam)) => Some(ct_parent * ct_cam.inverse()),
                    _ => None,
                })
                .collect();
            let parent_se3_cam = average(&candidates)?;
            let rig_se3_parent =
                rig_se3_cam[parent].expect("a camera of the current layer is placed");
            rig_se3_cam[cam_idx] = Some(rig_se3_parent * parent_se3_cam);
            next.push(cam_idx);
        }
        layer = next;
    }
    let unreached: Vec<usize> = (0..num_cameras)
        .filter(|&c| rig_se3_cam[c].is_none())
        .collect();
    if !unreached.is_empty() {
        return Err(Error::invalid_input(format!(
            "camera(s) {unreached:?} share no view with reference camera {ref_cam_idx}, \
             directly or through other cameras: a camera's rig pose needs a view in \
             which it and an already placed camera both see the target"
        )));
    }
    let rig_se3_cam: Vec<Iso3> = rig_se3_cam.into_iter().flatten().collect();

    // 2) Estimate rig_se3_target (target -> rig) for each view by averaging over cameras.
    //
    // From T_Ci_T and T_R_Ci:
    //   T_R_T = T_R_Ci * T_Ci_T
    let mut rig_se3_target: Vec<Iso3> = Vec::with_capacity(num_views);

    for (v_idx, view) in cam_se3_target.iter().enumerate() {
        let mut candidates: Vec<Iso3> = Vec::new();

        for (cam_idx, opt_ct) in view.iter().enumerate() {
            if let Some(ct) = opt_ct {
                let tr = rig_se3_cam[cam_idx] * ct;
                candidates.push(tr);
            }
        }

        if candidates.is_empty() {
            return Err(Error::invalid_input(format!(
                "view {} has no valid camera poses",
                v_idx
            )));
        }

        let avg = average(&candidates)?;
        rig_se3_target.push(avg);
    }

    Ok(ExtrinsicPoses {
        cam_se3_rig: rig_se3_cam.iter().map(Iso3::inverse).collect(),
        rig_se3_target,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::synthetic::poses::make_iso;

    #[test]
    fn robust_rig_initialization_rejects_a_bad_shared_pose() {
        let (truth, _, mut views) = ring(5);
        views[0][1] = Some(make_iso((0.5, -0.5, 1.1), (0.8, -0.4, 1.3)));
        let ordinary = estimate_extrinsics_from_cam_target_poses(&views, 0).unwrap();
        assert!((truth[1] * ordinary.cam_se3_rig[1]).rotation.angle() > 0.05);

        let opts = RobustMeanOptions {
            translation_scale: 0.03,
            rejection_threshold: Some(3.0),
            ..RobustMeanOptions::default()
        };
        let robust = estimate_extrinsics_from_cam_target_poses_robust(&views, 0, &opts).unwrap();
        for (actual, truth) in robust.cam_se3_rig.iter().zip(truth) {
            let diff = truth * actual;
            assert!(diff.translation.vector.norm() < 1e-10);
            assert!(diff.rotation.angle() < 1e-10);
        }
    }

    #[test]
    fn huber_mean_aligns_rotations_across_a_half_turn() {
        let inliers = [
            179.0_f64.to_radians(),
            -179.0_f64.to_radians(),
            std::f64::consts::PI,
        ];
        let poses: Vec<_> = inliers
            .into_iter()
            .map(|angle| make_iso((0.0, 0.0, angle), (1.0, 0.0, 0.0)))
            .chain([Iso3::identity()])
            .collect();
        let options = RobustMeanOptions {
            translation_scale: 0.01,
            ..RobustMeanOptions::default()
        };
        let mean = average_isometries_robust(&poses, &options).unwrap();
        let truth = make_iso((0.0, 0.0, std::f64::consts::PI), (1.0, 0.0, 0.0));
        assert!((truth.inverse() * mean).rotation.angle() < 1.0_f64.to_radians());
        assert!((mean.translation.vector.x - 1.0).abs() < 0.01);

        let invalid = RobustMeanOptions {
            rotation_scale: 0.0,
            ..options
        };
        assert!(matches!(
            average_isometries_robust(&poses, &invalid),
            Err(Error::InvalidInput { .. })
        ));
    }

    #[test]
    fn extrinsics_from_cam_target_poses_two_cameras() {
        let num_cams = 2;
        let num_views = 4;

        // --- Ground-truth extrinsics ---

        // camera -> rig (T_R_C)
        let cam0_to_rig_gt = Iso3::identity();
        let cam1_to_rig_gt = make_iso((0.1, -0.05, 0.2), (0.2, -0.1, 0.0));

        // target -> rig per view (T_R_T)
        let rig_se3_target_gt = [
            make_iso((0.2, 0.1, 0.0), (0.0, 0.0, 1.0)),
            make_iso((-0.1, 0.0, 0.15), (0.1, -0.05, 1.2)),
            make_iso((0.05, -0.2, 0.1), (-0.2, 0.05, 1.1)),
            make_iso((0.0, 0.1, -0.1), (0.05, 0.1, 0.9)),
        ];

        // --- Build cam<-target poses: T_C_T = (T_R_C)^(-1) * T_R_T ---

        let mut cam_se3_target: Vec<Vec<Option<Iso3>>> = vec![vec![None; num_cams]; num_views];

        let rig_se3_cam_gt = [cam0_to_rig_gt, cam1_to_rig_gt];
        for (v_idx, rig_se3_target) in rig_se3_target_gt.iter().enumerate() {
            for cam_idx in 0..num_cams {
                let cam_se3_target_pose = rig_se3_cam_gt[cam_idx].inverse() * rig_se3_target;
                cam_se3_target[v_idx][cam_idx] = Some(cam_se3_target_pose);
            }
        }

        // --- Run extrinsics estimation ---

        let est = estimate_extrinsics_from_cam_target_poses(&cam_se3_target, 0).unwrap();

        assert_eq!(est.cam_se3_rig.len(), num_cams);
        assert_eq!(est.rig_se3_target.len(), num_views);

        // Helper: compare two Iso3 with angle + translation norms
        fn pose_error(a: &Iso3, b: &Iso3) -> (Real, Real) {
            let dt = (a.translation.vector - b.translation.vector).norm();

            let r_a = a.rotation.to_rotation_matrix();
            let r_b = b.rotation.to_rotation_matrix();
            let r_diff = r_a.transpose() * r_b;
            let trace = r_diff.matrix().trace();
            let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
            let angle = cos_theta.acos();

            (dt, angle)
        }

        // camera 0 should be identity (rig frame)
        let (dt0, ang0) = pose_error(&est.cam_se3_rig[0].inverse(), &cam0_to_rig_gt);
        assert!(dt0 < 1e-10, "cam0 translation error {}", dt0);
        assert!(ang0 < 1e-10, "cam0 rotation error {}", ang0);

        // camera 1 extrinsics
        let (dt1, ang1) = pose_error(&est.cam_se3_rig[1].inverse(), &cam1_to_rig_gt);
        assert!(dt1 < 1e-10, "cam1 translation error {}", dt1);
        assert!(ang1 < 1e-10, "cam1 rotation error {}", ang1);

        // target->rig per view
        for (v, rig_se3_target) in rig_se3_target_gt.iter().enumerate().take(num_views) {
            let (dt, ang) = pose_error(&est.rig_se3_target[v], rig_se3_target);
            assert!(dt < 1e-10, "view {} translation error {}", v, dt);
            assert!(ang < 1e-10, "view {} rotation error {}", v, ang);
        }
    }

    /// Four cameras on a ring where each sees the target only in the views it
    /// shares with its two neighbours: camera 2 never shares a view with the
    /// reference and is reached through camera 1 or 3.
    fn ring(views_per_pair: usize) -> (Vec<Iso3>, Vec<Iso3>, Vec<Vec<Option<Iso3>>>) {
        let rig_se3_cam_gt: Vec<Iso3> = (0..4)
            .map(|c| {
                let a = c as Real * std::f64::consts::FRAC_PI_2;
                make_iso(
                    (0.0, a, 0.02 * c as Real),
                    (0.3 * a.sin(), 0.01 * c as Real, 0.3 * (1.0 - a.cos())),
                )
            })
            .collect();
        let mut rig_se3_target_gt = Vec::new();
        let mut cam_se3_target = Vec::new();
        for pair in 0..4 {
            let (a, b) = (pair, (pair + 1) % 4);
            for k in 0..views_per_pair {
                let t = make_iso(
                    (0.05 * k as Real, 0.1 * pair as Real, -0.03 * k as Real),
                    (
                        0.02 * k as Real,
                        -0.01 * pair as Real,
                        1.0 + 0.05 * k as Real,
                    ),
                );
                let mut view = vec![None; 4];
                for c in [a, b] {
                    view[c] = Some(rig_se3_cam_gt[c].inverse() * t);
                }
                rig_se3_target_gt.push(t);
                cam_se3_target.push(view);
            }
        }
        (rig_se3_cam_gt, rig_se3_target_gt, cam_se3_target)
    }

    #[test]
    fn a_ring_where_only_neighbours_overlap_is_chained_through_the_graph() {
        let (rig_se3_cam_gt, rig_se3_target_gt, cam_se3_target) = ring(3);
        // Camera 2 shares no view with camera 0.
        assert!(
            cam_se3_target
                .iter()
                .all(|v| !(v[0].is_some() && v[2].is_some()))
        );
        let est = estimate_extrinsics_from_cam_target_poses(&cam_se3_target, 0).unwrap();
        for (c, gt) in rig_se3_cam_gt.iter().enumerate() {
            let rel = gt.inverse() * est.cam_se3_rig[c].inverse();
            assert!(rel.translation.vector.norm() < 1e-10, "camera {c}: {rel:?}");
            assert!(rel.rotation.angle() < 1e-10, "camera {c}: {rel:?}");
        }
        for (v, gt) in rig_se3_target_gt.iter().enumerate() {
            let rel = gt.inverse() * est.rig_se3_target[v];
            assert!(rel.translation.vector.norm() < 1e-10, "view {v}");
            assert!(rel.rotation.angle() < 1e-10, "view {v}");
        }
        // Any camera can be the reference.
        let from_2 = estimate_extrinsics_from_cam_target_poses(&cam_se3_target, 2).unwrap();
        let rel = rig_se3_cam_gt[2].inverse() * rig_se3_cam_gt[0];
        let got = from_2.cam_se3_rig[0].inverse();
        assert!((got.translation.vector - rel.translation.vector).norm() < 1e-10);
    }

    #[test]
    fn a_camera_no_path_reaches_is_named() {
        let (_, _, mut cam_se3_target) = ring(2);
        // Cut camera 3 off: drop its observations from every view, then cut
        // camera 2's link to camera 1 so cameras 2 and 3 form their own island.
        for view in &mut cam_se3_target {
            if view[1].is_some() && view[2].is_some() {
                view[2] = None;
            }
            if view[3].is_some() && view[0].is_some() {
                view[3] = None;
            }
        }
        let err = estimate_extrinsics_from_cam_target_poses(&cam_se3_target, 0).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("[2, 3]") && msg.contains("reference camera 0"),
            "{msg}"
        );
    }

    #[test]
    fn extrinsics_allow_missing_ref_camera_in_view() {
        let num_cams = 2;
        let num_views = 3;

        let cam0_to_rig_gt = Iso3::identity();
        let cam1_to_rig_gt = make_iso((0.0, 0.0, 0.2), (0.2, 0.0, 0.0));
        let rig_se3_target_gt = [
            make_iso((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            make_iso((0.1, 0.0, 0.0), (0.1, 0.0, 1.1)),
            make_iso((0.0, 0.1, 0.0), (0.0, 0.1, 0.9)),
        ];

        let rig_se3_cam_gt = [cam0_to_rig_gt, cam1_to_rig_gt];
        let mut cam_se3_target: Vec<Vec<Option<Iso3>>> = vec![vec![None; num_cams]; num_views];
        for (v_idx, rig_se3_target) in rig_se3_target_gt.iter().enumerate() {
            for cam_idx in 0..num_cams {
                cam_se3_target[v_idx][cam_idx] =
                    Some(rig_se3_cam_gt[cam_idx].inverse() * rig_se3_target);
            }
        }

        // Hide reference camera (0) in the middle view. Rig pose should still be estimable.
        cam_se3_target[1][0] = None;

        let est = estimate_extrinsics_from_cam_target_poses(&cam_se3_target, 0).unwrap();
        assert_eq!(est.cam_se3_rig.len(), num_cams);
        assert_eq!(est.rig_se3_target.len(), num_views);

        // View 1 rig pose still should be close.
        let dt = (est.rig_se3_target[1].translation.vector
            - rig_se3_target_gt[1].translation.vector)
            .norm();
        assert!(dt < 1e-10, "translation error {}", dt);

        let r_est = est.rig_se3_target[1].rotation.to_rotation_matrix();
        let r_gt = rig_se3_target_gt[1].rotation.to_rotation_matrix();
        let r_diff = r_est.transpose() * r_gt;
        let trace = r_diff.matrix().trace();
        let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
        let angle = cos_theta.acos();
        assert!(angle < 1e-10, "rotation error {}", angle);
    }
}
