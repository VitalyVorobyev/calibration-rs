//! Joint rig + hand-eye + laser-plane bundle adjustment.
//!
//! A single-cost optimization that jointly refines per-camera camera
//! parameters (each camera in its own model), per-camera rig extrinsics, the
//! hand-eye transform, the static target's pose, and per-camera laser
//! planes (in camera frame), using **both** target
//! corner reprojection residuals and laser-line residuals simultaneously.
//!
//! Conceptually this is the rig-scale version of
//! [`super::laserline_bundle::optimize_laserline`]: the laser-line residuals
//! close the camera→rig→hand-eye→target chain through a per-view robot pose,
//! so every upstream parameter is constrained by the laser observations
//! (rather than being held fixed, as in [`super::laserline_rig_bundle`]).
//!
//! The caller typically seeds this problem from a sequence of warm starts:
//! Scheimpflug per-camera BA → rig extrinsics BA → hand-eye BA → per-camera
//! laser-plane linear fit (or a one-shot `optimize_rig_laserline`). Joint BA
//! then corrects residual inconsistencies across the stages.

use crate::Error;
use crate::backend::{BackendSolveOptions, SolveReport};
use crate::ir::{
    FactorKind, FixedMask, HandeyeMode, LaserChain, LaserSurface, ManifoldKind, ProblemIR,
    ResidualBlock, RobustLoss,
};
use crate::params::camera::camera_block_values;
use crate::params::cover::{add_cover_block, solved_cover};
use crate::params::laser_plane::{distance_to_dvec, normal_to_dvec, plane_from_split_dvec};
use crate::params::pose_se3::iso3_to_se3_dvec;
use crate::problems::handeye::{HandeyeSolution, RobotPoseMeta, apply_robot_delta};
use crate::problems::handeye_chain::{
    self, ChainInit, RobotSolve, SolvedChain, ViewChain, inverse_poses, se3_array,
};
use crate::problems::laserline_bundle::{LaserlineResidualType, ir_laser_surface};
use crate::problems::laserline_rig_bundle::{RigLaserlineDataset, RigLaserlineView, check_apexes};
use crate::problems::rig_extrinsics::{
    camera_models, check_cover_estimable, resolve_camera_fix, solved_pose,
};
use crate::problems::robot_poses::{RobotPoseSigma, RobotRefinement, Weighting};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use vision_calibration_core::LaserPlane;
#[cfg(test)]
use vision_calibration_core::UncertaintyUnavailable;
use vision_calibration_core::{
    CameraFix, CameraModelSpec, CameraParams, FixedParams, Iso3, Real, TargetCover, Uncertainty,
};

/// Combined rig + hand-eye + laser dataset.
///
/// Per-view content:
/// - `cameras[c]`: target correspondences for camera `c` (may be `None` if the
///   camera did not detect the target in this view).
/// - `laser_pixels[c]`: laser line pixels in camera `c` (may be `None` if no
///   laser image exists for this pose, e.g. `target_snap`-only views).
/// - `meta.base_se3_gripper`: the robot pose for this view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigHandeyeLaserlineDataset {
    /// Per-view per-camera observations + laser pixels + robot pose.
    pub views: Vec<RigHandeyeLaserlineView>,
    /// Number of cameras in the rig.
    pub num_cameras: usize,
    /// Hand-eye configuration (must match the warm-start).
    pub mode: HandeyeMode,
}

/// Per-view observations for [`RigHandeyeLaserlineDataset`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigHandeyeLaserlineView {
    /// Target corners + laser pixels per camera (same shape as
    /// [`RigLaserlineView`]).
    pub obs: RigLaserlineView,
    /// Robot pose for this view (`base_se3_gripper`).
    pub meta: RobotPoseMeta,
}

impl RigHandeyeLaserlineView {
    /// One view from its observations `obs` and robot pose `meta`.
    pub fn new(obs: RigLaserlineView, meta: RobotPoseMeta) -> Self {
        Self { obs, meta }
    }
}

impl RigHandeyeLaserlineDataset {
    /// Construct with consistency checks.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if `views` is empty.
    /// Returns [`Error::InvalidInput`] if any view has inconsistent per-camera
    /// slice lengths.
    pub fn new(
        views: Vec<RigHandeyeLaserlineView>,
        num_cameras: usize,
        mode: HandeyeMode,
    ) -> Result<Self, Error> {
        if views.is_empty() {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        for (i, v) in views.iter().enumerate() {
            if v.obs.cameras.len() != num_cameras || v.obs.laser_pixels.len() != num_cameras {
                return Err(Error::invalid_input(format!(
                    "view {i} has {}/{} camera slots, expected {num_cameras}",
                    v.obs.cameras.len(),
                    v.obs.laser_pixels.len()
                )));
            }
        }
        Ok(Self {
            views,
            num_cameras,
            mode,
        })
    }

    /// Number of views.
    pub fn num_views(&self) -> usize {
        self.views.len()
    }

    /// Build from a plain `RigLaserlineDataset` plus a parallel list of robot
    /// poses (one per view). Provided as a convenience for callers that
    /// already have both independently.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `robot_poses.len()` does not match
    /// `dataset.num_views()`.
    pub fn from_rig_dataset(
        dataset: RigLaserlineDataset,
        robot_poses: Vec<Iso3>,
        mode: HandeyeMode,
    ) -> Result<Self, Error> {
        if robot_poses.len() != dataset.num_views() {
            return Err(Error::invalid_input(format!(
                "robot_poses has {} entries, expected {} (one per view)",
                robot_poses.len(),
                dataset.num_views()
            )));
        }
        let num_cameras = dataset.num_cameras;
        let views = dataset
            .views
            .into_iter()
            .zip(robot_poses)
            .map(|(obs, pose)| RigHandeyeLaserlineView {
                obs,
                meta: RobotPoseMeta {
                    base_se3_gripper: pose,
                },
            })
            .collect();
        Self::new(views, num_cameras, mode)
    }
}

/// Initial / refined parameters for joint rig + hand-eye + laser BA.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigHandeyeLaserlineParams {
    /// Per-camera camera parameters, each in its own model.
    pub cameras: Vec<CameraParams>,
    /// Each camera's extrinsics, `cam_se3_rig` (rig frame → camera frame).
    pub cam_se3_rig: Vec<Iso3>,
    /// The hand-eye and the static target's pose, named by the mode.
    pub handeye: HandeyeSolution,
    /// Per-camera laser plane expressed in camera frame.
    pub laser_planes_cam: Vec<LaserPlane>,
    /// The transparent cover over the target, if any: the corners are seen
    /// through it, and the laser lines lie on its top surface or, with
    /// [`laser_apexes_cam`](Self::laser_apexes_cam), on the pattern under
    /// it. Absent for an uncovered target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Each camera's laser fan apex in that camera's frame, metres, for
    /// lines that scatter on the pattern under the cover and are seen
    /// through it (a clear cover): the sheets refract entering the cover,
    /// so the fit needs where their rays come from. Only an apex's position
    /// within its laser plane matters (its foot on the current plane is
    /// used), and that weakly: a few millimetres are enough. Absent: the
    /// lines scatter on the cover's top surface. Requires a cover and one
    /// apex per camera.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_apexes_cam: Option<Vec<[f64; 3]>>,
}
impl RigHandeyeLaserlineParams {
    /// A [`RigHandeyeLaserlineParams`] with the given fields.
    pub fn new(
        cameras: Vec<CameraParams>,
        cam_se3_rig: Vec<Iso3>,
        handeye: HandeyeSolution,
        laser_planes_cam: Vec<LaserPlane>,
    ) -> Self {
        Self {
            cameras,
            cam_se3_rig,
            handeye,
            laser_planes_cam,
            target_cover: None,
            laser_apexes_cam: None,
        }
    }

    /// These parameters with the laser lines scattering on the pattern
    /// under the cover, each camera's fan starting at its entry of
    /// `apexes` (camera frame, metres); `None`: on the cover's top surface
    /// (see [`laser_apexes_cam`](Self::laser_apexes_cam)).
    pub fn with_laser_apexes(mut self, apexes: Option<Vec<[f64; 3]>>) -> Self {
        self.laser_apexes_cam = apexes;
        self
    }

    /// The IR surface of camera `cam_idx`'s laser factors.
    fn laser_surface(&self, cam_idx: usize) -> Result<LaserSurface, Error> {
        ir_laser_surface(
            self.target_cover.as_ref(),
            self.laser_apexes_cam
                .as_ref()
                .map(|apexes| &apexes[cam_idx]),
        )
    }

    /// These parameters with the target seen through `cover` (`None`: an
    /// uncovered target).
    pub fn with_target_cover(mut self, cover: Option<TargetCover>) -> Self {
        self.target_cover = cover;
        self
    }
}

/// Solve options for joint rig + hand-eye + laser BA.
#[derive(Debug, Clone)]
pub struct RigHandeyeLaserlineSolveOptions {
    /// Which laser residual to use.
    pub laser_residual_type: LaserlineResidualType,
    /// Robust loss applied to the target-corner residuals.
    pub reprojection_loss: RobustLoss,
    /// Robust loss applied to the laser residuals.
    pub laser_loss: RobustLoss,
    /// Uniform weight for target corner residuals.
    pub reprojection_weight: f64,
    /// Uniform weight for laser pixel residuals.
    pub laser_weight: f64,
    /// Camera parameters held fixed, one entry per camera, each resolved
    /// against that camera's model. Empty holds every camera's model
    /// defaults (`k3` for Brown-Conrady; everything but the low-order radial
    /// terms under a Scheimpflug sensor).
    pub fix: Vec<CameraFix>,
    /// Per-camera extrinsics fix flag. Length must match `num_cameras`. The
    /// reference camera should typically be fixed for gauge freedom.
    pub fix_extrinsics: Vec<bool>,
    /// Fix the hand-eye transform.
    pub fix_handeye: bool,
    /// Fix the static target's pose.
    pub fix_target_pose: bool,
    /// Per-camera laser-plane fix flag. Length must match `num_cameras`.
    pub fix_planes: Vec<bool>,
    /// Refine per-view robot pose corrections in se(3).
    ///
    /// When enabled, each view gets a 6D tangent correction applied in the
    /// gripper frame as `T_B_G_i * exp(delta_i)` under a zero-mean prior of
    /// [`Self::robot_rot_sigma`] and [`Self::robot_trans_sigma`], weighed
    /// against the reprojection residuals at their estimated pixel noise
    /// (one solve at 1 px, then one from that solution at the noise its
    /// residuals show).
    pub refine_robot_poses: bool,
    /// Standard deviation of the robot's rotation error about each axis
    /// (radians).
    pub robot_rot_sigma: f64,
    /// Standard deviation of the robot's translation error along each axis
    /// (metres).
    pub robot_trans_sigma: f64,
    /// Estimate the robot's error from the corrections, starting from
    /// [`Self::robot_rot_sigma`] and [`Self::robot_trans_sigma`]; see
    /// [`crate::HandeyeSolveOptions::estimate_robot_sigma`].
    pub estimate_robot_sigma: bool,
    /// See [`crate::HandeyeSolveOptions::discount_view_scatter`].
    pub discount_view_scatter: bool,
    /// Optional initial per-view robot pose deltas
    /// `[rx, ry, rz, tx, ty, tz]`. Used only when
    /// [`Self::refine_robot_poses`] is enabled.
    pub initial_robot_deltas: Option<Vec<[f64; 6]>>,
    /// Estimate the thickness of the initial parameters' target cover
    /// (otherwise it is held): the reprojections and the laser lines both
    /// inform it. Requires a cover and a view that two cameras see.
    pub estimate_cover_thickness: bool,
}

impl Default for RigHandeyeLaserlineSolveOptions {
    fn default() -> Self {
        Self {
            laser_residual_type: LaserlineResidualType::LineDistNormalized,
            reprojection_loss: RobustLoss::None,
            laser_loss: RobustLoss::None,
            reprojection_weight: 1.0,
            laser_weight: 1.0,
            fix: Vec::new(),
            fix_extrinsics: Vec::new(),
            fix_handeye: false,
            fix_target_pose: false,
            fix_planes: Vec::new(),
            refine_robot_poses: false,
            robot_rot_sigma: std::f64::consts::PI / 360.0,
            robot_trans_sigma: 1.0e-3,
            estimate_robot_sigma: false,
            discount_view_scatter: false,
            initial_robot_deltas: None,
            estimate_cover_thickness: false,
        }
    }
}

/// Per-camera statistics for [`RigHandeyeLaserlineEstimate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigHandeyeLaserlinePerCamStats {
    /// Mean target-corner reprojection error (pixels).
    pub mean_reproj_error: f64,
    /// Number of target corner residuals evaluated for this camera.
    pub reproj_count: usize,
    /// Maximum target-corner reprojection error (pixels).
    pub max_reproj_error: f64,
    /// Reprojection error histogram with buckets `[<=1, <=2, <=5, <=10, >10]` pixels.
    pub reproj_histogram: [usize; 5],
    /// Mean laser point-to-plane distance (meters).
    pub mean_laser_error_m: f64,
    /// Maximum absolute laser point-to-plane distance (meters).
    pub max_laser_error_m: f64,
    /// Laser point-to-plane histogram with buckets
    /// `[<=0.1mm, <=1mm, <=10mm, <=100mm, >100mm]`.
    pub laser_histogram_m: [usize; 5],
    /// Mean laser line-distance in undistorted pixel space (pixels).
    pub mean_laser_error_px: f64,
    /// Maximum absolute laser line-distance in undistorted pixel space (pixels).
    pub max_laser_error_px: f64,
    /// Number of laser pixel residuals evaluated for this camera.
    pub laser_count: usize,
}

/// Result of joint rig + hand-eye + laser BA.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigHandeyeLaserlineEstimate {
    /// Refined parameters; their [`HandeyeSolution`] carries the mode the
    /// problem was solved in.
    pub params: RigHandeyeLaserlineParams,
    /// Per-camera laser plane expressed in rig frame (convenience: derived
    /// from `params.laser_planes_cam` + `params.cam_se3_rig`).
    pub laser_planes_rig: Vec<LaserPlane>,
    /// Backend solve report.
    pub report: SolveReport,
    /// Mean target-corner reprojection error across all cameras (pixels).
    pub mean_reproj_error: f64,
    /// Per-camera stats (reprojection + laser, both pixel and metric).
    pub per_cam_stats: Vec<RigHandeyeLaserlinePerCamStats>,
    /// The per-view robot-pose corrections and the pose error they were
    /// weighed with (the configured one, or the estimate with
    /// [`RigHandeyeLaserlineSolveOptions::estimate_robot_sigma`]). `None`
    /// without robot-pose refinement.
    #[serde(default)]
    pub robot_refinement: Option<RobotRefinement>,
    /// Covariance of the refined parameters, labelled as the rig hand-eye
    /// result's, plus each camera's laser plane in its camera frame
    /// (`cam<i>.plane.nx … cam<i>.plane.d`).
    #[serde(default)]
    pub uncertainty: Uncertainty,
}

/// Jointly optimize rig intrinsics + extrinsics + hand-eye + per-camera laser
/// planes against both target corner observations and laser pixel
/// observations.
///
/// # Errors
///
/// Returns [`Error`] if IR construction fails (the initial hand-eye not in
/// the dataset's mode among the reasons) or the solver backend returns an
/// error.
pub fn optimize_rig_handeye_laserline(
    dataset: RigHandeyeLaserlineDataset,
    initial: RigHandeyeLaserlineParams,
    opts: RigHandeyeLaserlineSolveOptions,
    backend_opts: BackendSolveOptions,
) -> Result<RigHandeyeLaserlineEstimate, Error> {
    let (specs, fixed) = resolve_camera_fix(&initial.cameras, &opts.fix)?;
    let build = |weighting| build_ir(&dataset, &initial, &specs, &fixed, &opts, weighting);
    let robot = RobotSolve {
        refine: opts.refine_robot_poses,
        priors: RobotPoseSigma {
            rot_sigma: opts.robot_rot_sigma,
            trans_sigma: opts.robot_trans_sigma,
        },
        estimate: opts.estimate_robot_sigma,
        discount_view_scatter: opts.discount_view_scatter,
    };
    let solution = handeye_chain::solve(
        build,
        robot,
        &specs,
        dataset.mode,
        dataset.num_views(),
        &backend_opts,
    )?;
    let (params, rig_se3_cam) = unpack_params(
        &solution.params,
        &specs,
        dataset.mode,
        initial.target_cover.as_ref(),
        initial.laser_apexes_cam.as_ref(),
    )?;
    let robot_poses: Vec<Iso3> = dataset
        .views
        .iter()
        .map(|v| v.meta.base_se3_gripper)
        .collect();
    let robot_refinement = solution.robot_refinement(&robot_poses)?;

    let laser_planes_rig: Vec<LaserPlane> = params
        .laser_planes_cam
        .iter()
        .zip(rig_se3_cam.iter())
        .map(|(plane, rig_se3_cam)| plane.transform_by(rig_se3_cam))
        .collect();

    let (mean_reproj_error, per_cam_stats) = compute_stats(
        &dataset,
        &params,
        &rig_se3_cam,
        robot_refinement.as_ref().map(|r| r.deltas.as_slice()),
    )?;

    Ok(RigHandeyeLaserlineEstimate {
        params,
        laser_planes_rig,
        report: solution.report,
        mean_reproj_error,
        per_cam_stats,
        robot_refinement,
        uncertainty: solution.uncertainty,
    })
}

/// The refined parameters read back from the solved blocks, one camera per
/// entry of `specs`, with each camera's extrinsics as the IR holds them
/// (`rig_se3_cam`).
fn unpack_params(
    solution: &HashMap<String, DVector<f64>>,
    specs: &[CameraModelSpec],
    mode: HandeyeMode,
    initial_cover: Option<&TargetCover>,
    laser_apexes_cam: Option<&Vec<[f64; 3]>>,
) -> Result<(RigHandeyeLaserlineParams, Vec<Iso3>), Error> {
    let SolvedChain {
        cameras,
        rig_se3_cam,
        handeye,
    } = handeye_chain::unpack(solution, specs)?;
    let target_ref = solved_pose(solution, "target_ref")?;
    let laser_planes_cam = (0..specs.len())
        .map(|cam_idx| {
            let block = |name: String| {
                solution
                    .get(&name)
                    .ok_or_else(|| Error::numerical(format!("missing {name} solution block")))
            };
            let normal = block(format!("plane_n/{cam_idx}"))?;
            let distance = block(format!("plane_d/{cam_idx}"))?;
            plane_from_split_dvec(normal.as_view(), distance.as_view())
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let params = RigHandeyeLaserlineParams {
        cameras,
        cam_se3_rig: inverse_poses(&rig_se3_cam),
        handeye: HandeyeSolution::new(mode, handeye, target_ref),
        laser_planes_cam,
        target_cover: initial_cover
            .map(|cover| solved_cover(solution, cover))
            .transpose()?,
        laser_apexes_cam: laser_apexes_cam.cloned(),
    };
    Ok((params, rig_se3_cam))
}

/// Evaluate joint rig + hand-eye + laser parameters on a dataset without
/// running optimization.
///
/// `robot_deltas`, when provided, must contain one tangent correction per
/// view and uses the same right-multiply convention as the optimizer:
/// `T_B_G_corr = T_B_G_i * exp(delta_i)`.
///
/// # Errors
///
/// [`Error::InvalidInput`] when a camera has a general homography sensor,
/// which no camera model describes, or the hand-eye is not in the dataset's
/// mode.
pub fn evaluate_rig_handeye_laserline(
    dataset: &RigHandeyeLaserlineDataset,
    params: &RigHandeyeLaserlineParams,
    robot_deltas: Option<&[[Real; 6]]>,
) -> Result<(f64, Vec<RigHandeyeLaserlinePerCamStats>), Error> {
    params.handeye.check_mode(dataset.mode)?;
    refuse_bends(&params.laser_planes_cam)?;
    compute_stats(
        dataset,
        params,
        &inverse_poses(&params.cam_se3_rig),
        robot_deltas,
    )
}

/// The statistics of `params`, whose extrinsics `rig_se3_cam` holds as the
/// IR does (the inverse of `params.cam_se3_rig`).
fn compute_stats(
    dataset: &RigHandeyeLaserlineDataset,
    params: &RigHandeyeLaserlineParams,
    rig_se3_cam: &[Iso3],
    robot_deltas: Option<&[[Real; 6]]>,
) -> Result<(f64, Vec<RigHandeyeLaserlinePerCamStats>), Error> {
    use crate::factors::laserline::{laser_line_distance_residual, laser_point_to_plane_residual};

    if let Some(deltas) = robot_deltas
        && deltas.len() != dataset.num_views()
    {
        return Err(Error::invalid_input(format!(
            "robot_deltas has {} entries, expected {} (one per view)",
            deltas.len(),
            dataset.num_views()
        )));
    }

    let cam_models = camera_models(&params.cameras)?;
    let specs = params
        .cameras
        .iter()
        .map(crate::params::camera::camera_spec)
        .collect::<Result<Vec<_>, Error>>()?;

    let cam_se3_rig = &params.cam_se3_rig;
    let handeye = params.handeye.handeye_pose();
    let target_pose = params.handeye.target_pose();

    // Pack params into DVectors (re-used across residual evals).
    let camera_dvecs: Vec<Vec<DVector<f64>>> =
        params.cameras.iter().map(camera_block_values).collect();
    let extr_dvecs: Vec<DVector<f64>> = rig_se3_cam.iter().map(iso3_to_se3_dvec).collect();
    let handeye_dv = iso3_to_se3_dvec(handeye);
    let target_ref_dv = iso3_to_se3_dvec(target_pose);
    let plane_n_dvecs: Vec<DVector<f64>> =
        params.laser_planes_cam.iter().map(normal_to_dvec).collect();
    let plane_d_dvecs: Vec<DVector<f64>> = params
        .laser_planes_cam
        .iter()
        .map(distance_to_dvec)
        .collect();

    let mut per_cam_reproj_sum = vec![0.0f64; dataset.num_cameras];
    let mut per_cam_reproj_count = vec![0usize; dataset.num_cameras];
    let mut per_cam_reproj_max = vec![0.0f64; dataset.num_cameras];
    let mut per_cam_reproj_hist = vec![[0usize; 5]; dataset.num_cameras];
    let mut per_cam_laser_pt_sum = vec![0.0f64; dataset.num_cameras];
    let mut per_cam_laser_pt_max = vec![0.0f64; dataset.num_cameras];
    let mut per_cam_laser_m_hist = vec![[0usize; 5]; dataset.num_cameras];
    let mut per_cam_laser_px_sum = vec![0.0f64; dataset.num_cameras];
    let mut per_cam_laser_px_max = vec![0.0f64; dataset.num_cameras];
    let mut per_cam_laser_px_count = vec![0usize; dataset.num_cameras];
    let mut per_cam_laser_count = vec![0usize; dataset.num_cameras];

    let handeye_fwd = *handeye;
    let handeye_inv = handeye.inverse();
    let target_pose = *target_pose;
    // The laser lines lie on the cover (its top surface, or the pattern
    // under it); its thickness is the laser residuals' last block.
    let cover_dv = params
        .target_cover
        .map(|cover| DVector::from_element(1, cover.thickness_m()));
    check_apexes(
        params.laser_apexes_cam.as_deref(),
        params.target_cover.as_ref(),
        dataset.num_cameras,
    )?;

    for (view_idx, view) in dataset.views.iter().enumerate() {
        let robot_pose = if let Some(deltas) = robot_deltas {
            apply_robot_delta(&view.meta.base_se3_gripper, &deltas[view_idx])
        } else {
            view.meta.base_se3_gripper
        };
        let robot_arr = se3_array(&robot_pose);

        // Target-corner reprojection: compute cam_se3_target per view from
        // the chain and forward-project each 3D corner. Matches the
        // ReprojPointPinhole4Dist5Scheimpflug2Handeye factor semantics.
        for (cam_idx, cam_obs) in view.obs.cameras.iter().enumerate() {
            let Some(obs) = cam_obs else { continue };
            let camera = &cam_models[cam_idx];
            for (pt3, pt2) in obs.points_3d.iter().zip(obs.points_2d.iter()) {
                // A covered point is seen where its ray leaves the cover.
                let seen = match &params.target_cover {
                    None => *pt3,
                    Some(cover) => {
                        let cam_se3_target = match dataset.mode {
                            HandeyeMode::EyeInHand => {
                                cam_se3_rig[cam_idx]
                                    * handeye_inv
                                    * robot_pose.inverse()
                                    * target_pose
                            }
                            HandeyeMode::EyeToHand => {
                                cam_se3_rig[cam_idx] * handeye_fwd * robot_pose * target_pose
                            }
                        };
                        cover.exit_point_in_view(&cam_se3_target, pt3)
                    }
                };
                let pt3 = &seen;
                let p_camera = match dataset.mode {
                    HandeyeMode::EyeInHand => {
                        let p_base = target_pose.transform_point(pt3);
                        let p_gripper = robot_pose.inverse_transform_point(&p_base);
                        let p_rig = handeye_inv.transform_point(&p_gripper);
                        cam_se3_rig[cam_idx].transform_point(&p_rig)
                    }
                    HandeyeMode::EyeToHand => {
                        let p_gripper = target_pose.transform_point(pt3);
                        let p_base = robot_pose.transform_point(&p_gripper);
                        let p_rig = handeye_fwd.transform_point(&p_base);
                        cam_se3_rig[cam_idx].transform_point(&p_rig)
                    }
                };
                if let Some(proj) = camera.project_point(&p_camera) {
                    let err = (proj - *pt2).norm();
                    if err.is_finite() {
                        per_cam_reproj_sum[cam_idx] += err;
                        per_cam_reproj_count[cam_idx] += 1;
                        per_cam_reproj_max[cam_idx] = per_cam_reproj_max[cam_idx].max(err);
                        per_cam_reproj_hist[cam_idx][bucket_reproj_px(err)] += 1;
                    }
                }
            }
        }

        // Laser residuals — evaluate both PointToPlane and LineDistNormalized
        // for reporting (PointToPlane gives meters, LineDist gives pixels);
        // this is independent of which one was used as the cost.
        for (cam_idx, laser_slot) in view.obs.laser_pixels.iter().enumerate() {
            let Some(pixels) = laser_slot else { continue };
            let chain = LaserChain::RigHandeye {
                base_se3_gripper: robot_arr,
                mode: dataset.mode,
            };
            let mut chain_params = camera_dvecs[cam_idx].clone();
            chain_params.extend([
                extr_dvecs[cam_idx].clone(),
                handeye_dv.clone(),
                target_ref_dv.clone(),
                plane_n_dvecs[cam_idx].clone(),
                plane_d_dvecs[cam_idx].clone(),
            ]);
            chain_params.extend(cover_dv.clone());
            let surface = params.laser_surface(cam_idx)?;
            let preserves_lines = specs[cam_idx].projection.preserves_lines();
            for px in pixels {
                let laser_px = [px.x, px.y];
                let r_m = laser_point_to_plane_residual(
                    specs[cam_idx],
                    &chain,
                    &chain_params,
                    laser_px,
                    1.0,
                    &surface,
                );
                let m = r_m[0];
                if m.is_finite() && m.abs() < 1e5 {
                    let m_abs = m.abs();
                    per_cam_laser_pt_sum[cam_idx] += m_abs;
                    per_cam_laser_pt_max[cam_idx] = per_cam_laser_pt_max[cam_idx].max(m_abs);
                    per_cam_laser_m_hist[cam_idx][bucket_laser_m(m_abs)] += 1;
                    per_cam_laser_count[cam_idx] += 1;
                }
                if preserves_lines {
                    let r_px = laser_line_distance_residual(
                        specs[cam_idx],
                        &chain,
                        &chain_params,
                        laser_px,
                        1.0,
                        &surface,
                    );
                    let p = r_px[0];
                    if p.is_finite() && p.abs() < 1e5 {
                        let p_abs = p.abs();
                        per_cam_laser_px_sum[cam_idx] += p_abs;
                        per_cam_laser_px_max[cam_idx] = per_cam_laser_px_max[cam_idx].max(p_abs);
                        per_cam_laser_px_count[cam_idx] += 1;
                    }
                }
            }
        }
    }

    let per_cam_stats: Vec<RigHandeyeLaserlinePerCamStats> = (0..dataset.num_cameras)
        .map(|cam_idx| {
            let reproj_count = per_cam_reproj_count[cam_idx];
            let mean_reproj_error = if reproj_count > 0 {
                per_cam_reproj_sum[cam_idx] / reproj_count as f64
            } else {
                0.0
            };
            let laser_count = per_cam_laser_count[cam_idx];
            let mean_laser_error_m = if laser_count > 0 {
                per_cam_laser_pt_sum[cam_idx] / laser_count as f64
            } else {
                0.0
            };
            let px_count = per_cam_laser_px_count[cam_idx];
            let mean_laser_error_px = if px_count > 0 {
                per_cam_laser_px_sum[cam_idx] / px_count as f64
            } else {
                0.0
            };
            RigHandeyeLaserlinePerCamStats {
                mean_reproj_error,
                reproj_count,
                max_reproj_error: per_cam_reproj_max[cam_idx],
                reproj_histogram: per_cam_reproj_hist[cam_idx],
                mean_laser_error_m,
                max_laser_error_m: per_cam_laser_pt_max[cam_idx],
                laser_histogram_m: per_cam_laser_m_hist[cam_idx],
                mean_laser_error_px,
                max_laser_error_px: per_cam_laser_px_max[cam_idx],
                laser_count,
            }
        })
        .collect();

    let total_reproj_sum: f64 = per_cam_reproj_sum.iter().sum();
    let total_reproj_count: usize = per_cam_reproj_count.iter().sum();
    let mean_reproj_error = if total_reproj_count > 0 {
        total_reproj_sum / total_reproj_count as f64
    } else {
        0.0
    };
    Ok((mean_reproj_error, per_cam_stats))
}

fn bucket_reproj_px(err: f64) -> usize {
    if err <= 1.0 {
        0
    } else if err <= 2.0 {
        1
    } else if err <= 5.0 {
        2
    } else if err <= 10.0 {
        3
    } else {
        4
    }
}

fn bucket_laser_m(err: f64) -> usize {
    if err <= 1e-4 {
        0
    } else if err <= 1e-3 {
        1
    } else if err <= 1e-2 {
        2
    } else if err <= 1e-1 {
        3
    } else {
        4
    }
}

/// Check that no laser plane has a bend: the joint problem models every
/// sheet as a plane, and leaving a bend out silently would move its points.
fn refuse_bends(planes: &[LaserPlane]) -> Result<(), Error> {
    match planes.iter().position(|p| p.bend().is_some()) {
        Some(camera) => Err(Error::invalid_input(format!(
            "camera {camera}'s laser plane has a bend, which the joint rig hand-eye laserline \
             problem does not model"
        ))),
        None => Ok(()),
    }
}

fn build_ir(
    dataset: &RigHandeyeLaserlineDataset,
    initial: &RigHandeyeLaserlineParams,
    specs: &[CameraModelSpec],
    fixed: &[FixedParams],
    opts: &RigHandeyeLaserlineSolveOptions,
    weighting: Weighting,
) -> Result<(ProblemIR, HashMap<String, DVector<f64>>), Error> {
    let n = dataset.num_cameras;
    if initial.cameras.len() != n {
        return Err(Error::invalid_input("cameras count mismatch"));
    }
    if initial.cam_se3_rig.len() != n {
        return Err(Error::invalid_input("cam_se3_rig count mismatch"));
    }
    initial.handeye.check_mode(dataset.mode)?;
    if initial.laser_planes_cam.len() != n {
        return Err(Error::invalid_input("planes_cam count mismatch"));
    }
    refuse_bends(&initial.laser_planes_cam)?;
    if !opts.fix_extrinsics.is_empty() && opts.fix_extrinsics.len() != n {
        return Err(Error::invalid_input(format!(
            "fix_extrinsics length {} must be 0 or match num_cameras {}",
            opts.fix_extrinsics.len(),
            n
        )));
    }
    if !opts.fix_planes.is_empty() && opts.fix_planes.len() != n {
        return Err(Error::invalid_input(format!(
            "fix_planes length {} must be 0 or match num_cameras {}",
            opts.fix_planes.len(),
            n
        )));
    }
    weighting.priors.validate()?;
    if let Some(deltas) = &opts.initial_robot_deltas
        && deltas.len() != dataset.num_views()
    {
        return Err(Error::invalid_input(format!(
            "initial_robot_deltas length {} must match num_views {}",
            deltas.len(),
            dataset.num_views()
        )));
    }
    if opts.estimate_cover_thickness {
        check_cover_estimable(
            initial.target_cover.as_ref(),
            dataset
                .views
                .iter()
                .map(|v| v.obs.cameras.iter().flatten().count()),
        )?;
    }

    let mut ir = ProblemIR::new();
    let mut initial_map: HashMap<String, DVector<f64>> = HashMap::new();

    let plane_fixed =
        |cam_idx: usize| -> bool { opts.fix_planes.get(cam_idx).copied().unwrap_or(false) };

    // 1. Per-camera blocks, extrinsics and hand-eye.
    let blocks = ChainInit {
        cameras: &initial.cameras,
        fixed,
        cam_se3_rig: &initial.cam_se3_rig,
        fix_extrinsics: &opts.fix_extrinsics,
        handeye: initial.handeye.handeye_pose(),
        fix_handeye: opts.fix_handeye,
    }
    .add_blocks(&mut ir, &mut initial_map)?;
    // 2. The target pose (the IR's `target_ref` block).
    let target_ref_fixed = if opts.fix_target_pose {
        FixedMask::all_fixed(7)
    } else {
        FixedMask::all_free()
    };
    let target_ref_id =
        ir.add_param_block("target_ref", 7, ManifoldKind::SE3, target_ref_fixed, None);
    initial_map.insert(
        "target_ref".to_string(),
        iso3_to_se3_dvec(initial.handeye.target_pose()),
    );
    // 3. Per-camera laser planes.
    let mut plane_n_ids = Vec::with_capacity(n);
    let mut plane_d_ids = Vec::with_capacity(n);
    for (cam_idx, plane) in initial.laser_planes_cam.iter().enumerate() {
        let fixed_n = if plane_fixed(cam_idx) {
            FixedMask::all_fixed(3)
        } else {
            FixedMask::all_free()
        };
        let fixed_d = if plane_fixed(cam_idx) {
            FixedMask::all_fixed(1)
        } else {
            FixedMask::all_free()
        };
        let key_n = format!("plane_n/{cam_idx}");
        let id_n = ir.add_param_block(&key_n, 3, ManifoldKind::S2, fixed_n, None);
        plane_n_ids.push(id_n);
        initial_map.insert(key_n, normal_to_dvec(plane));
        let key_d = format!("plane_d/{cam_idx}");
        let id_d = ir.add_param_block(&key_d, 1, ManifoldKind::Euclidean, fixed_d, None);
        plane_d_ids.push(id_d);
        initial_map.insert(key_d, distance_to_dvec(plane));
    }

    // 4. The target cover's thickness, shared by the reprojections (seen
    // through the cover) and the laser residuals (lines on its top surface
    // or on the pattern under it).
    let cover = initial.target_cover.as_ref().map(|cover| {
        add_cover_block(
            &mut ir,
            &mut initial_map,
            cover,
            opts.estimate_cover_thickness,
        )
    });

    check_apexes(
        initial.laser_apexes_cam.as_deref(),
        initial.target_cover.as_ref(),
        dataset.num_cameras,
    )?;

    // 5. Residuals per view.
    for (view_idx, view) in dataset.views.iter().enumerate() {
        let robot_arr = se3_array(&view.meta.base_se3_gripper);
        let robot_delta_id = opts.refine_robot_poses.then(|| {
            weighting.add_view(
                &mut ir,
                &mut initial_map,
                view_idx,
                opts.initial_robot_deltas.as_ref().map(|d| &d[view_idx]),
            )
        });
        let view_chain = ViewChain {
            target: target_ref_id,
            robot_delta: robot_delta_id,
            base_se3_gripper: robot_arr,
            mode: dataset.mode,
        };

        view_chain.add_reprojections(
            &mut ir,
            &blocks,
            &view.obs.cameras,
            specs,
            opts.reprojection_loss,
            opts.reprojection_weight,
            cover,
        );
        let chain = if robot_delta_id.is_some() {
            LaserChain::RigHandeyeRobotDelta {
                base_se3_gripper: robot_arr,
                mode: dataset.mode,
            }
        } else {
            LaserChain::RigHandeye {
                base_se3_gripper: robot_arr,
                mode: dataset.mode,
            }
        };
        for (cam_idx, pixels_slot) in view.obs.laser_pixels.iter().enumerate() {
            let Some(pixels) = pixels_slot else { continue };
            let mut params = view_chain.params(
                &blocks,
                cam_idx,
                &[plane_n_ids[cam_idx], plane_d_ids[cam_idx]],
            );
            params.extend(cover.map(|(id, _)| id));
            let surface = initial.laser_surface(cam_idx)?;
            for px in pixels {
                let laser_px = [px.x, px.y];
                let factor = match opts.laser_residual_type {
                    LaserlineResidualType::PointToPlane => FactorKind::LaserPointToPlane {
                        model: specs[cam_idx],
                        chain,
                        laser_pixel: laser_px,
                        w: opts.laser_weight,
                        surface,
                        bend: None,
                    },
                    LaserlineResidualType::LineDistNormalized => FactorKind::LaserLineDistance {
                        model: specs[cam_idx],
                        chain,
                        laser_pixel: laser_px,
                        w: opts.laser_weight,
                        surface,
                        bend: None,
                    },
                };
                ir.add_residual_block(ResidualBlock {
                    params: params.clone(),
                    loss: opts.laser_loss,
                    factor,
                    residual_dim: 1,
                });
            }
        }
    }

    ir.validate()?;
    Ok((ir, initial_map))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Translation3, Unit, UnitQuaternion, Vector3};
    use vision_calibration_core::{
        BrownConrady5, CorrespondenceView, DistortionParams, FxFyCxCy, ProjectionParams, Pt2, Pt3,
        ScheimpflugParams, SensorParams,
    };

    fn target_points() -> Vec<Pt3> {
        let mut pts = Vec::new();
        for y in -2..=2 {
            for x in -3..=3 {
                pts.push(Pt3::new(x as f64 * 0.02, y as f64 * 0.02, 0.0));
            }
        }
        pts
    }

    /// Eight gripper poses, all rotated about the base z axis.
    fn planar_robot_motion() -> Vec<Iso3> {
        (0..8)
            .map(|i| {
                let angle = 0.15 * i as f64;
                Isometry3::from_parts(
                    Translation3::new(0.10 * angle.cos(), 0.05 * (2.0 * angle).sin(), 0.20),
                    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle),
                )
            })
            .collect()
    }

    fn setup_synthetic_rig() -> (RigHandeyeLaserlineDataset, RigHandeyeLaserlineParams) {
        setup_synthetic_rig_with(planar_robot_motion())
    }

    fn setup_synthetic_rig_with(
        views_gt: Vec<Iso3>,
    ) -> (RigHandeyeLaserlineDataset, RigHandeyeLaserlineParams) {
        // Two cameras, side-by-side, Scheimpflug-tilted, fixed in base.
        // Target rides the gripper (EyeToHand), laser plane per camera.
        let intr_gt = FxFyCxCy {
            fx: 900.0,
            fy: 900.0,
            cx: 640.0,
            cy: 360.0,
        };
        let dist_gt = BrownConrady5::default(); // zero distortion
        let sensor_gt = ScheimpflugParams {
            tilt_x: 0.05,
            tilt_y: 0.0,
        };
        let cam_gt = CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 { params: dist_gt },
            SensorParams::Scheimpflug { params: sensor_gt },
            intr_gt,
        );

        // rig_se3_cam = T_R_C (forward takes cam→rig coordinates).
        let rig_se3_cam_gt = [
            Isometry3::from_parts(
                Translation3::new(-0.10, 0.0, 0.0),
                UnitQuaternion::identity(),
            ),
            Isometry3::from_parts(
                Translation3::new(0.10, 0.0, 0.0),
                UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.05),
            ),
        ];
        // EyeToHand: handeye = rig_se3_base, target_ref = gripper_se3_target.
        let handeye_gt: Iso3 = Isometry3::from_parts(
            Translation3::new(0.15, -0.02, 0.30),
            UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.1),
        );
        let target_ref_gt: Iso3 = Isometry3::from_parts(
            Translation3::new(0.02, 0.0, -0.03),
            UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -0.05),
        );
        // Per-camera laser planes in cam frame — tilted w.r.t. z axis.
        let planes_cam_gt = vec![
            LaserPlane::new(
                (Unit::new_normalize(Vector3::new(0.1, 0.0, 1.0)).into_inner()).normalize(),
                -0.30,
            )
            .unwrap(),
            LaserPlane::new(
                (Unit::new_normalize(Vector3::new(-0.05, 0.05, 1.0)).into_inner()).normalize(),
                -0.35,
            )
            .unwrap(),
        ];

        // Synthesize observations using the ground-truth chain.
        let pts = target_points();
        let cam_se3_rig_gt: Vec<Iso3> = rig_se3_cam_gt.iter().map(|t| t.inverse()).collect();
        let params_gt = RigHandeyeLaserlineParams::new(
            vec![cam_gt; 2],
            cam_se3_rig_gt.clone(),
            HandeyeSolution::new(HandeyeMode::EyeToHand, handeye_gt, target_ref_gt),
            planes_cam_gt.clone(),
        );
        let cam_models = camera_models(&params_gt.cameras).unwrap();

        let mut dataset_views = Vec::new();
        for (view_idx, robot_pose) in views_gt.iter().enumerate() {
            let mut cam_corrs: Vec<Option<CorrespondenceView>> = Vec::with_capacity(2);
            let mut cam_laser: Vec<Option<Vec<Pt2>>> = Vec::with_capacity(2);

            for cam_idx in 0..2 {
                // Target points in camera frame via EyeToHand chain.
                let mut pts_2d = Vec::new();
                for pt3 in &pts {
                    let p_grip = target_ref_gt.transform_point(pt3);
                    let p_base = robot_pose.transform_point(&p_grip);
                    let p_rig = handeye_gt.transform_point(&p_base);
                    let p_cam = cam_se3_rig_gt[cam_idx].transform_point(&p_rig);
                    if let Some(proj) = cam_models[cam_idx].project_point(&p_cam) {
                        pts_2d.push(proj);
                    } else {
                        pts_2d.push(Pt2::new(0.0, 0.0));
                    }
                }
                cam_corrs.push(Some(CorrespondenceView::new(pts.clone(), pts_2d).unwrap()));

                // Laser points: project laser line on target plane in cam
                // frame onto the image. First compute target plane in cam
                // frame; intersect with laser plane; project line.
                // Short-cut: synthesize 5 laser pixels by sampling the line
                // direction.
                let rot = cam_se3_rig_gt[cam_idx].rotation
                    * handeye_gt.rotation
                    * robot_pose.rotation
                    * target_ref_gt.rotation;
                let n_target_cam = rot.transform_vector(&Vector3::z_axis());
                // target plane passes through origin in target → cam-frame:
                // p_center_cam =  cam_se3_rig_gt * handeye * robot * target_ref * origin
                let p_origin_target = Pt3::new(0.0, 0.0, 0.0);
                let p_grip_org = target_ref_gt.transform_point(&p_origin_target);
                let p_base_org = robot_pose.transform_point(&p_grip_org);
                let p_rig_org = handeye_gt.transform_point(&p_base_org);
                let p_cam_org = cam_se3_rig_gt[cam_idx].transform_point(&p_rig_org);

                let d_target_cam = -n_target_cam.dot(&p_cam_org.coords);
                let plane_c = &planes_cam_gt[cam_idx];
                let n_laser = plane_c.normal().into_inner();
                let d_laser = plane_c.distance();

                let v = n_laser.cross(&n_target_cam);
                let v_norm = v.norm();
                let mut laser_pixels_this: Vec<Pt2> = Vec::new();
                if v_norm > 1e-9 {
                    let v_unit = v / v_norm;
                    // Pick a point on the line: use cross method to solve a
                    // 2x2 system for a fixed coordinate.
                    let p0 = if v_unit.z.abs() >= v_unit.x.abs() && v_unit.z.abs() >= v_unit.y.abs()
                    {
                        // Solve at z=0
                        let det = n_laser.x * n_target_cam.y - n_laser.y * n_target_cam.x;
                        if det.abs() < 1e-12 {
                            Vector3::zeros()
                        } else {
                            let x = (-d_laser * n_target_cam.y - (-d_target_cam) * n_laser.y) / det;
                            let y =
                                (n_laser.x * (-d_target_cam) - n_target_cam.x * (-d_laser)) / det;
                            Vector3::new(x, y, 0.0)
                        }
                    } else if v_unit.y.abs() >= v_unit.x.abs() {
                        let det = n_laser.x * n_target_cam.z - n_laser.z * n_target_cam.x;
                        let x = (-d_laser * n_target_cam.z - (-d_target_cam) * n_laser.z) / det;
                        let z = (n_laser.x * (-d_target_cam) - n_target_cam.x * (-d_laser)) / det;
                        Vector3::new(x, 0.0, z)
                    } else {
                        let det = n_laser.y * n_target_cam.z - n_laser.z * n_target_cam.y;
                        let y = (-d_laser * n_target_cam.z - (-d_target_cam) * n_laser.z) / det;
                        let z = (n_laser.y * (-d_target_cam) - n_target_cam.y * (-d_laser)) / det;
                        Vector3::new(0.0, y, z)
                    };
                    for s_i in -2..=2 {
                        let s = s_i as f64 * 0.01;
                        let p = p0 + v_unit * s;
                        if let Some(proj) = cam_models[cam_idx].project_point(&Pt3::from(p)) {
                            laser_pixels_this.push(proj);
                        }
                    }
                }
                cam_laser.push(if laser_pixels_this.is_empty() {
                    None
                } else {
                    Some(laser_pixels_this)
                });
                let _ = view_idx;
            }

            dataset_views.push(RigHandeyeLaserlineView {
                obs: RigLaserlineView {
                    cameras: cam_corrs,
                    laser_pixels: cam_laser,
                },
                meta: RobotPoseMeta {
                    base_se3_gripper: *robot_pose,
                },
            });
        }

        let dataset =
            RigHandeyeLaserlineDataset::new(dataset_views, 2, HandeyeMode::EyeToHand).unwrap();
        (dataset, params_gt)
    }

    /// A solution without one of the problem's blocks is an error, not a
    /// panic; with every block it reads back the values it was given.
    #[test]
    fn unpack_reports_a_missing_solution_block() {
        let (dataset, params) = setup_synthetic_rig();
        let opts = RigHandeyeLaserlineSolveOptions::default();
        let (specs, fixed) = resolve_camera_fix(&params.cameras, &opts.fix).unwrap();
        let priors = RobotPoseSigma {
            rot_sigma: opts.robot_rot_sigma,
            trans_sigma: opts.robot_trans_sigma,
        };
        let (_, blocks) = build_ir(
            &dataset,
            &params,
            &specs,
            &fixed,
            &opts,
            Weighting::initial(priors),
        )
        .unwrap();

        let (unpacked, _) = unpack_params(&blocks, &specs, dataset.mode, None, None).unwrap();
        assert_eq!(unpacked.handeye.mode(), params.handeye.mode());
        assert!(
            (unpacked.handeye.handeye().pose().inverse() * params.handeye.handeye().pose())
                .translation
                .vector
                .norm()
                < 1e-12
        );
        assert!(
            (unpacked.handeye.target_pose().inverse() * params.handeye.target_pose())
                .rotation
                .angle()
                < 1e-12
        );

        for name in ["handeye", "target_ref", "extr/1", "plane_n/0", "plane_d/1"] {
            let mut partial = blocks.clone();
            partial.remove(name);
            let err = unpack_params(&partial, &specs, dataset.mode, None, None).expect_err(name);
            assert!(err.to_string().contains(name), "{name}: {err}");
        }
    }

    #[test]
    fn rig_handeye_laserline_joint_recovers_truth() {
        let (dataset, params_gt) = setup_synthetic_rig();

        // Perturb the initial values slightly.
        let mut initial = params_gt.clone();
        // Perturb intrinsics +1%, cx,cy ±1px, tilt ±2°, extr translation +1mm,
        // handeye rotation +0.01 rad.
        for c in initial.cameras.iter_mut() {
            c.intrinsics.fx *= 1.01;
            c.intrinsics.fy *= 0.99;
            c.intrinsics.cx += 1.0;
            c.intrinsics.cy -= 1.0;
        }
        let tilt = |c: &mut CameraParams| match &mut c.sensor {
            SensorParams::Scheimpflug { params } => *params,
            _ => unreachable!("the test rig is tilted"),
        };
        let mut s0 = tilt(&mut initial.cameras[0]);
        s0.tilt_x += 0.02;
        initial.cameras[0].sensor = SensorParams::Scheimpflug { params: s0 };
        let mut s1 = tilt(&mut initial.cameras[1]);
        s1.tilt_y += 0.01;
        initial.cameras[1].sensor = SensorParams::Scheimpflug { params: s1 };
        initial.cam_se3_rig[1] = Isometry3::from_parts(
            initial.cam_se3_rig[1].translation * Translation3::new(0.001, 0.001, 0.0),
            initial.cam_se3_rig[1].rotation,
        );
        let handeye = *initial.handeye.handeye().pose();
        initial.handeye = HandeyeSolution::new(
            HandeyeMode::EyeToHand,
            Isometry3::from_parts(
                handeye.translation,
                handeye.rotation * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.01),
            ),
            *initial.handeye.target_pose(),
        );

        let opts = RigHandeyeLaserlineSolveOptions {
            laser_residual_type: LaserlineResidualType::LineDistNormalized,
            // Fix reference camera extrinsics for gauge.
            fix_extrinsics: vec![true, false],
            ..Default::default()
        };

        let backend_opts = BackendSolveOptions {
            max_iters: 80,
            verbosity: 0,
            ..Default::default()
        };

        // An initial hand-eye of the other mode is refused, not misread.
        let mut wrong_mode = initial.clone();
        wrong_mode.handeye = HandeyeSolution::new(
            HandeyeMode::EyeInHand,
            *initial.handeye.handeye().pose(),
            *initial.handeye.target_pose(),
        );
        let err = optimize_rig_handeye_laserline(
            dataset.clone(),
            wrong_mode.clone(),
            opts.clone(),
            backend_opts.clone(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("mode"), "{err}");
        assert!(evaluate_rig_handeye_laserline(&dataset, &wrong_mode, None).is_err());

        let est = optimize_rig_handeye_laserline(dataset, initial, opts, backend_opts).unwrap();
        assert_eq!(est.params.handeye.mode(), HandeyeMode::EyeToHand);

        // Rotations about one axis leave the hand-eye and target
        // translations along it undetermined.
        let Uncertainty::Unavailable {
            reason: UncertaintyUnavailable::RankDeficient { unobservable },
        } = &est.uncertainty
        else {
            panic!("expected a rank deficiency: {:?}", est.uncertainty);
        };
        for label in ["rig_se3_base.tz", "gripper_se3_target.tz"] {
            assert!(unobservable.iter().any(|l| l == label), "{unobservable:?}");
        }

        // Target reprojection should nail sub-pixel.
        assert!(
            est.mean_reproj_error < 0.1,
            "reproj {} not < 0.1 px",
            est.mean_reproj_error
        );
        // Laser residuals should be near-zero in both units. Point-to-plane
        // (meters) is what we optimize via LineDistNormalized indirectly;
        // the pixel metric is an auxiliary report and is allowed looser
        // tolerance since the synthesized line sampling is sparse.
        for (i, s) in est.per_cam_stats.iter().enumerate() {
            assert!(
                s.mean_laser_error_m < 1e-4,
                "cam {i}: laser pt-to-plane {} not < 1e-4 m",
                s.mean_laser_error_m
            );
            assert!(
                s.mean_laser_error_px < 1.0,
                "cam {i}: laser line-dist {} not < 1.0 px",
                s.mean_laser_error_px
            );
        }

        // Recovered intrinsics should be within 5% of GT. Under low-view
        // geometry, a joint BA allows a scale ambiguity between fx and the
        // hand-eye translation; the residuals still nail sub-pixel because
        // the solution is self-consistent. Tightening this threshold would
        // require more views / wider baseline motion.
        for (est_cam, gt_cam) in est.params.cameras.iter().zip(params_gt.cameras.iter()) {
            let (est_fx, gt_fx) = (est_cam.intrinsics.fx, gt_cam.intrinsics.fx);
            let rel_err = (est_fx - gt_fx).abs() / gt_fx;
            assert!(
                rel_err < 0.05,
                "fx rel error {rel_err:.3} > 5%: est {est_fx} gt {gt_fx}"
            );
        }
    }
}
