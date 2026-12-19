//! Hand-eye calibration for robot-mounted cameras.
//!
//! Default optimization state (fixed target):
//! - per-camera camera parameters, each camera in its own model (any
//!   distortion kind, an identity or Scheimpflug sensor)
//! - per-camera extrinsics (`cam_se3_rig`)
//! - the hand-eye transform and the fixed target pose, each named by the
//!   mode (see [`HandeyeSolution`])
//! - optional per-view robot pose corrections delta_i in se(3), with zero-mean priors
//!
//! Transform chain (eye-in-hand):
//! `T_C_T_i = (T_B_E_i * X)^-1 * Y` where `X` is hand-eye and `Y` is target in base.
//! With robot refinement: `T_B_E_i_corr = T_B_E_i * exp(delta_i)` (right-multiply in gripper frame).
//!
//! Residuals:
//! - reprojection errors for observed target points using the robot pose chain
//! - optional priors on delta_i (anisotropic rotation/translation sigmas),
//!   weighed against the reprojection residuals' estimated pixel noise

use crate::Error;
use crate::backend::{BackendSolveOptions, SolveReport};
use crate::factors::reprojection_model::se3_exp;
use crate::ir::{FixedMask, HandeyeMode, ManifoldKind, ProblemIR, RobustLoss};
use crate::params::blur_shift::solved_rig_blur_shifts;
use crate::params::cover::{add_cover_block, solved_cover};
use crate::params::pose_se3::iso3_to_se3_dvec;
use crate::problems::handeye_chain::{
    self, ChainInit, RobotSolve, SolvedChain, ViewChain, se3_array,
};
use crate::problems::rig_extrinsics::{
    ReprojectionSums, camera_models, check_cover_estimable, resolve_camera_fix,
    rig_blur_shift_blocks, solved_pose,
};
use crate::problems::robot_poses::{RobotPoseSigma, RobotRefinement, Weighting};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use vision_calibration_core::{
    BlurShift, CameraFix, CameraModelSpec, CameraParams, FixedParams, Handeye, Iso3, Pt2, Real,
    RigDataset, RigView, TargetCover, Uncertainty,
};

/// Per-view robot metadata required by hand-eye calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RobotPoseMeta {
    /// Gripper pose expressed in the robot base frame (T_B_G).
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "vision_calibration_core::Iso3Schema")
    )]
    pub base_se3_gripper: Iso3,
}

impl RobotPoseMeta {
    /// The robot's gripper pose `base_se3_gripper` (T_B_G) at a view.
    pub fn new(base_se3_gripper: Iso3) -> Self {
        Self { base_se3_gripper }
    }
}

/// Dataset wrapper for hand-eye optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandeyeDataset {
    /// Multi-camera observations with robot metadata.
    pub data: RigDataset<RobotPoseMeta>,
    /// Hand-eye mode controlling transform chain.
    pub mode: HandeyeMode,
}

impl HandeyeDataset {
    /// Create dataset from views.
    pub fn new(
        views: Vec<RigView<RobotPoseMeta>>,
        num_cameras: usize,
        mode: HandeyeMode,
    ) -> Result<Self, Error> {
        Ok(Self {
            data: RigDataset::new(views, num_cameras)?,
            mode,
        })
    }

    /// Number of views.
    pub fn num_views(&self) -> usize {
        self.data.views.len()
    }
}

/// A hand-eye calibration's solution: the hand-eye of its mode and the pose
/// of the static target in the frame that mode fixes it in.
///
/// Each mode holds exactly the two poses it estimates, so a value with the
/// wrong pose for its mode cannot be written or read. The hand-eye
/// estimates' parameters and the rig hand-eye exports carry it. In JSON it
/// is internally tagged by `mode`:
///
/// ```json
/// {"mode": "eye_in_hand", "gripper_se3_rig": {…}, "base_se3_target": {…}}
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum HandeyeSolution {
    /// The rig rides on the gripper; the target stands in the base frame.
    EyeInHand {
        /// The rig's pose on the gripper (`gripper_se3_rig`, rig frame →
        /// gripper frame).
        #[cfg_attr(
            feature = "schemars",
            schemars(with = "vision_calibration_core::Iso3Schema")
        )]
        gripper_se3_rig: Iso3,
        /// The target's pose in the robot's base frame (`base_se3_target`).
        #[cfg_attr(
            feature = "schemars",
            schemars(with = "vision_calibration_core::Iso3Schema")
        )]
        base_se3_target: Iso3,
    },
    /// The rig stands in the base frame; the target rides on the gripper.
    EyeToHand {
        /// The base's pose in the rig (`rig_se3_base`, base frame → rig
        /// frame).
        #[cfg_attr(
            feature = "schemars",
            schemars(with = "vision_calibration_core::Iso3Schema")
        )]
        rig_se3_base: Iso3,
        /// The target's pose on the gripper (`gripper_se3_target`).
        #[cfg_attr(
            feature = "schemars",
            schemars(with = "vision_calibration_core::Iso3Schema")
        )]
        gripper_se3_target: Iso3,
    },
}

impl HandeyeSolution {
    /// The solution of `mode` from its hand-eye pose (`gripper_se3_rig`
    /// eye-in-hand, `rig_se3_base` eye-to-hand) and its target pose
    /// (`base_se3_target`, `gripper_se3_target`).
    pub fn new(mode: HandeyeMode, handeye: Iso3, target: Iso3) -> Self {
        match mode {
            HandeyeMode::EyeInHand => Self::EyeInHand {
                gripper_se3_rig: handeye,
                base_se3_target: target,
            },
            HandeyeMode::EyeToHand => Self::EyeToHand {
                rig_se3_base: handeye,
                gripper_se3_target: target,
            },
        }
    }

    /// The mode the solution is in.
    pub fn mode(&self) -> HandeyeMode {
        match self {
            Self::EyeInHand { .. } => HandeyeMode::EyeInHand,
            Self::EyeToHand { .. } => HandeyeMode::EyeToHand,
        }
    }

    /// The rig's hand-eye.
    pub fn handeye(&self) -> Handeye {
        match *self {
            Self::EyeInHand {
                gripper_se3_rig, ..
            } => Handeye::EyeInHand { gripper_se3_rig },
            Self::EyeToHand { rig_se3_base, .. } => Handeye::EyeToHand { rig_se3_base },
        }
    }

    /// The target's pose of the mode: `base_se3_target` eye-in-hand,
    /// `gripper_se3_target` eye-to-hand.
    pub fn target_pose(&self) -> &Iso3 {
        match self {
            Self::EyeInHand {
                base_se3_target, ..
            } => base_se3_target,
            Self::EyeToHand {
                gripper_se3_target, ..
            } => gripper_se3_target,
        }
    }

    /// The hand-eye pose of the mode, borrowed: `gripper_se3_rig`
    /// eye-in-hand, `rig_se3_base` eye-to-hand.
    pub fn handeye_pose(&self) -> &Iso3 {
        match self {
            Self::EyeInHand {
                gripper_se3_rig, ..
            } => gripper_se3_rig,
            Self::EyeToHand { rig_se3_base, .. } => rig_se3_base,
        }
    }

    /// `Ok` when the solution is in the dataset's `mode`.
    pub(crate) fn check_mode(&self, mode: HandeyeMode) -> Result<(), Error> {
        if self.mode() == mode {
            Ok(())
        } else {
            Err(Error::invalid_input(format!(
                "the initial hand-eye is {:?}, the dataset's mode is {mode:?}",
                self.mode()
            )))
        }
    }
}

/// Initial / refined values for hand-eye calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HandeyeParams {
    /// Per-camera camera parameters, each in its own model.
    pub cameras: Vec<CameraParams>,
    /// Each camera's extrinsics, `cam_se3_rig` (rig frame → camera frame).
    /// A single-camera calibration is a rig of one camera whose frame is the
    /// rig frame: `[identity]`.
    pub cam_se3_rig: Vec<Iso3>,
    /// The hand-eye and the static target's pose, named by the mode. For a
    /// single camera the rig is the camera: `gripper_se3_rig` is
    /// `gripper_se3_cam`, `rig_se3_base` is `cam_se3_base`.
    pub handeye: HandeyeSolution,
    /// The transparent cover the target is seen through, if any; its
    /// thickness is estimated when the solve options say so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Each camera's blur shift, one per camera, if feature centres are
    /// modelled as moving with their blur: estimated when the solve options
    /// say so, held otherwise. Every feature then needs a blur.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shifts: Option<Vec<BlurShift>>,
}
impl HandeyeParams {
    /// A [`HandeyeParams`] with the given fields.
    pub fn new(
        cameras: Vec<CameraParams>,
        cam_se3_rig: Vec<Iso3>,
        handeye: HandeyeSolution,
    ) -> Self {
        Self {
            cameras,
            cam_se3_rig,
            handeye,
            target_cover: None,
            blur_shifts: None,
        }
    }

    /// These parameters with each camera's feature centres shifted by its
    /// shift per pixel of blur, `shifts` one per camera (`None`: no shift).
    pub fn with_blur_shifts(mut self, shifts: Option<Vec<BlurShift>>) -> Self {
        self.blur_shifts = shifts;
        self
    }

    /// These parameters with the target seen through `cover` (`None`: an
    /// uncovered target).
    pub fn with_target_cover(mut self, cover: Option<TargetCover>) -> Self {
        self.target_cover = cover;
        self
    }
}

/// Solve options for hand-eye calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandeyeSolveOptions {
    /// Robust loss applied to reprojection residuals.
    pub robust_loss: RobustLoss,

    /// Camera parameters held fixed, one entry per camera, each resolved
    /// against that camera's model. Empty holds every camera's model
    /// defaults (`k3` for Brown-Conrady; everything but the low-order radial
    /// terms under a Scheimpflug sensor).
    pub fix: Vec<CameraFix>,
    /// Per-camera extrinsics masking (length must match num_cameras).
    pub fix_extrinsics: Vec<bool>,
    /// Fix hand-eye transform (for testing with known hand-eye).
    pub fix_handeye: bool,
    /// Refine robot poses with per-view se(3) corrections under zero-mean
    /// priors of [`Self::robot_rot_sigma`] and [`Self::robot_trans_sigma`].
    ///
    /// The priors are weighed against the reprojection residuals at their
    /// estimated pixel noise: the problem is solved once at 1 px, then again
    /// from that solution at the noise its residuals show.
    pub refine_robot_poses: bool,
    /// Standard deviation of the tool's orientation error about each
    /// gripper axis (radians).
    pub robot_rot_sigma: Real,
    /// Standard deviation of the tool's position error along each gripper
    /// axis (metres).
    pub robot_trans_sigma: Real,
    /// Estimate the robot's error from the corrections, starting from
    /// [`Self::robot_rot_sigma`] and [`Self::robot_trans_sigma`]
    /// (variance-component estimation; the solve repeats until the
    /// estimate settles). Without it they are taken as the robot's true
    /// accuracy.
    pub estimate_robot_sigma: bool,
    /// With [`Self::estimate_robot_sigma`], leave corner noise correlated
    /// within views (a significant view scatter) out of the estimate, as far
    /// as the corrections resolve it; see [`crate::RobotRefinement::unresolved`].
    #[serde(default)]
    pub discount_view_scatter: bool,
    /// Estimate the thickness of the initial parameters' target cover
    /// (otherwise it is held). Requires a cover and a view that two cameras
    /// see.
    #[serde(default)]
    pub estimate_cover_thickness: bool,
    /// Estimate each camera's blur shift of the initial parameters
    /// (otherwise they are held). Requires blur shifts, a blur on every
    /// feature and, per camera, blur widths that vary by at least
    /// [`vision_calibration_core::MIN_BLUR_SPREAD`] of their mean.
    #[serde(default)]
    pub estimate_blur_shift: bool,
}

impl Default for HandeyeSolveOptions {
    fn default() -> Self {
        Self {
            robust_loss: RobustLoss::None,
            fix: Vec::new(),
            fix_extrinsics: Vec::new(),
            fix_handeye: false,
            refine_robot_poses: false,
            robot_rot_sigma: std::f64::consts::PI / 360.0, // 0.5 deg
            robot_trans_sigma: 1.0e-3,                     // 1 mm
            estimate_robot_sigma: false,
            discount_view_scatter: false,
            estimate_cover_thickness: false,
            estimate_blur_shift: false,
        }
    }
}

/// Result of hand-eye calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HandeyeEstimate {
    /// Refined hand-eye parameters; their [`HandeyeSolution`] carries the
    /// mode the hand-eye was solved in.
    pub params: HandeyeParams,
    /// Covariance of the estimated parameters at the solution.
    #[serde(default)]
    pub uncertainty: Uncertainty,
    /// Backend solve report.
    pub report: SolveReport,
    /// The per-view robot-pose corrections and the pose error they were
    /// weighed with (the configured one, or the estimate with
    /// [`HandeyeSolveOptions::estimate_robot_sigma`]). `None` without
    /// robot-pose refinement.
    #[serde(default)]
    pub robot_refinement: Option<RobotRefinement>,
    /// Mean reprojection error in pixels (computed post-optimization).
    pub mean_reproj_error: f64,
    /// Per-camera reprojection errors in pixels.
    pub per_cam_reproj_errors: Vec<f64>,
}
impl HandeyeEstimate {
    /// A [`HandeyeEstimate`] with the given fields.
    pub fn new(
        params: HandeyeParams,
        uncertainty: Uncertainty,
        report: SolveReport,
        robot_refinement: Option<RobotRefinement>,
        mean_reproj_error: f64,
        per_cam_reproj_errors: Vec<f64>,
    ) -> Self {
        Self {
            params,
            uncertainty,
            report,
            robot_refinement,
            mean_reproj_error,
            per_cam_reproj_errors,
        }
    }
}

/// Apply a per-view se(3) robot pose correction `[rx, ry, rz, tx, ty, tz]` to
/// a base-to-gripper pose, exactly as the hand-eye optimizer does:
///
/// `T_B_G_corr = T_B_G * exp(delta)` (right-multiply, `exp` the SE(3)
/// exponential): the correction is in the gripper frame, a rotation about
/// the gripper origin and a translation of it, so its rotation and
/// translation are the tool's orientation and position errors.
///
/// A delta of all zeros returns `base_se3_gripper` unchanged.
pub fn apply_robot_delta(base_se3_gripper: &Iso3, delta: &[Real; 6]) -> Iso3 {
    let (rotation, translation) = se3_exp(DVector::from_row_slice(delta).as_view());
    base_se3_gripper * Iso3::from_parts(translation.into(), rotation)
}

/// Derive per-view "observer-to-target" poses from a hand-eye chain.
///
/// The returned slice parallels `base_se3_gripper`: index `i` gives the
/// target pose in the observer frame (camera for single-cam, rig for
/// rig-based problems) for view `i`.
///
/// Mode-dependent semantics:
/// - `EyeInHand`: `handeye = T_G_R` (or `T_G_C` for single-camera) and
///   `mode_target_pose = T_B_T`. Result: `T_R_T_i = handeye^-1 * T_G_B_i * T_B_T`.
/// - `EyeToHand`: `handeye = T_R_B` (or `T_C_B` for single-camera) and
///   `mode_target_pose = T_G_T`. Result: `T_R_T_i = handeye * T_B_G_i * T_G_T`.
///
/// When `robot_deltas` is `Some`, each `T_B_G_i` is first corrected via
/// [`apply_robot_delta`] before being plugged into the chain. This matches
/// the pose corrections the hand-eye optimizer applies internally when
/// `refine_robot_poses = true`. Pass `None` to use the raw input poses
/// unchanged.
///
/// For single-camera workflows the observer frame *is* the camera, so the
/// returned poses are `T_C_T` directly. For multi-camera rigs the caller
/// must compose with `cam_se3_rig` to project per camera.
pub fn handeye_observer_se3_target(
    mode: HandeyeMode,
    handeye: &Iso3,
    mode_target_pose: &Iso3,
    base_se3_gripper: &[Iso3],
    robot_deltas: Option<&[[Real; 6]]>,
) -> Vec<Iso3> {
    base_se3_gripper
        .iter()
        .enumerate()
        .map(|(i, tbg)| {
            let tbg_corr = match robot_deltas {
                Some(deltas) if i < deltas.len() => apply_robot_delta(tbg, &deltas[i]),
                _ => *tbg,
            };
            match mode {
                HandeyeMode::EyeInHand => handeye.inverse() * tbg_corr.inverse() * mode_target_pose,
                HandeyeMode::EyeToHand => handeye * tbg_corr * mode_target_pose,
            }
        })
        .collect()
}

/// Optimize hand-eye calibration using specified backend.
///
/// Each camera keeps its own model, and `opts.fix` is resolved against it.
///
/// # Errors
///
/// - [`Error::InvalidInput`] when a camera has a general homography sensor,
///   `opts.fix` names a parameter a camera's model does not have or has the
///   wrong length, the parameter counts do not match the dataset, or the
///   initial hand-eye is not in the dataset's mode.
/// - Any IR construction or solver backend failure.
pub fn optimize_handeye(
    dataset: HandeyeDataset,
    initial: HandeyeParams,
    opts: HandeyeSolveOptions,
    backend_opts: BackendSolveOptions,
) -> Result<HandeyeEstimate, Error> {
    let (specs, fixed) = resolve_camera_fix(&initial.cameras, &opts.fix)?;
    let build = |weighting| build_handeye_ir(&dataset, &initial, &specs, &fixed, &opts, weighting);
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

    let SolvedChain {
        cameras,
        rig_se3_cam,
        handeye,
    } = handeye_chain::unpack(&solution.params, &specs)?;
    let target = solved_pose(&solution.params, "target")?;
    let robot_poses: Vec<Iso3> = dataset
        .data
        .views
        .iter()
        .map(|v| v.meta.base_se3_gripper)
        .collect();
    let robot_refinement = solution.robot_refinement(&robot_poses)?;
    let target_cover = initial
        .target_cover
        .as_ref()
        .map(|cover| solved_cover(&solution.params, cover))
        .transpose()?;
    let blur_shifts = match initial.blur_shifts {
        Some(_) => Some(solved_rig_blur_shifts(
            &solution.params,
            dataset.data.num_cameras,
        )?),
        None => None,
    };

    let params = HandeyeParams {
        cameras,
        cam_se3_rig: handeye_chain::inverse_poses(&rig_se3_cam),
        handeye: HandeyeSolution::new(dataset.mode, handeye, target),
        target_cover,
        blur_shifts,
    };
    let (mean_reproj_error, per_cam_reproj_errors) = compute_handeye_reproj_error(
        &dataset,
        &params,
        robot_refinement.as_ref().map(|r| r.deltas.as_slice()),
    )?;

    Ok(HandeyeEstimate {
        params,
        uncertainty: solution.uncertainty,
        report: solution.report,
        robot_refinement,
        mean_reproj_error,
        per_cam_reproj_errors,
    })
}

/// Mean reprojection error of a hand-eye result over the rig and per camera.
///
/// Points that do not project to a finite pixel are skipped; a camera without
/// a valid point reports zero.
fn compute_handeye_reproj_error(
    dataset: &HandeyeDataset,
    params: &HandeyeParams,
    robot_deltas: Option<&[[Real; 6]]>,
) -> Result<(f64, Vec<f64>), Error> {
    let models = camera_models(&params.cameras)?;
    let cam_se3_rig = &params.cam_se3_rig;
    let handeye = params.handeye.handeye_pose();
    let handeye_inv = handeye.inverse();
    let view_target = *params.handeye.target_pose();

    let mut sums = ReprojectionSums::new(dataset.data.num_cameras);
    for (view_idx, view) in dataset.data.views.iter().enumerate() {
        let robot_pose = match robot_deltas {
            Some(deltas) => apply_robot_delta(&view.meta.base_se3_gripper, &deltas[view_idx]),
            None => view.meta.base_se3_gripper,
        };

        for (cam_idx, cam_obs) in view.obs.cameras.iter().enumerate() {
            let Some(obs) = cam_obs else { continue };
            let cam_se3_target = match dataset.mode {
                HandeyeMode::EyeInHand => {
                    cam_se3_rig[cam_idx] * handeye_inv * robot_pose.inverse() * view_target
                }
                HandeyeMode::EyeToHand => cam_se3_rig[cam_idx] * handeye * robot_pose * view_target,
            };
            let shift = params.blur_shifts.as_ref().map(|s| s[cam_idx]);
            for (pt_idx, (pt3, pt2)) in obs.points_3d.iter().zip(obs.points_2d.iter()).enumerate() {
                // The prediction is the projection plus the blur shift.
                let shift_px = match (shift, obs.blur(pt_idx)) {
                    (Some(shift), Some(blur)) => shift.shift_px(blur.sigma_px()),
                    _ => [0.0, 0.0],
                };
                // A covered point is seen where its ray leaves the cover.
                let seen = match params.target_cover.as_ref() {
                    Some(cover) => cover.exit_point_in_view(&cam_se3_target, pt3),
                    None => *pt3,
                };
                let p_camera = match dataset.mode {
                    HandeyeMode::EyeInHand => {
                        // target -> base -> gripper -> rig -> camera
                        let p_base = view_target.transform_point(&seen);
                        let p_gripper = robot_pose.inverse_transform_point(&p_base);
                        let p_rig = handeye_inv.transform_point(&p_gripper);
                        cam_se3_rig[cam_idx].transform_point(&p_rig)
                    }
                    HandeyeMode::EyeToHand => {
                        // target -> gripper -> base -> rig -> camera
                        let p_gripper = view_target.transform_point(&seen);
                        let p_base = robot_pose.transform_point(&p_gripper);
                        let p_rig = handeye.transform_point(&p_base);
                        cam_se3_rig[cam_idx].transform_point(&p_rig)
                    }
                };
                let error = models[cam_idx].project_point(&p_camera).map(|proj| {
                    let predicted = Pt2::new(proj.x + shift_px[0], proj.y + shift_px[1]);
                    (predicted - *pt2).norm()
                });
                sums.add(cam_idx, error);
            }
        }
    }
    Ok(sums.means())
}

/// Build IR for hand-eye calibration.
///
/// State vector:
/// - the camera blocks, extrinsics, hand-eye transform
/// - the target pose
/// - optional per-view robot pose deltas (se(3) tangent)
///
/// Residuals:
/// - per-point reprojection error using robot pose measurements
/// - optional zero-mean priors on robot pose deltas, weighed against pixel
///   noise and robot error `weighting`
fn build_handeye_ir(
    dataset: &HandeyeDataset,
    initial: &HandeyeParams,
    specs: &[CameraModelSpec],
    fixed: &[FixedParams],
    opts: &HandeyeSolveOptions,
    weighting: Weighting,
) -> Result<(ProblemIR, HashMap<String, DVector<f64>>), Error> {
    if initial.cameras.len() != dataset.data.num_cameras {
        return Err(Error::invalid_input(format!(
            "camera count {} != num_cameras {}",
            initial.cameras.len(),
            dataset.data.num_cameras
        )));
    }
    if initial.cam_se3_rig.len() != dataset.data.num_cameras {
        return Err(Error::invalid_input(format!(
            "cam_se3_rig count {} != num_cameras {}",
            initial.cam_se3_rig.len(),
            dataset.data.num_cameras
        )));
    }
    initial.handeye.check_mode(dataset.mode)?;
    if opts.estimate_cover_thickness {
        check_cover_estimable(
            initial.target_cover.as_ref(),
            dataset
                .data
                .views
                .iter()
                .map(|v| v.obs.cameras.iter().flatten().count()),
        )?;
    }
    if !opts.fix_extrinsics.is_empty() && opts.fix_extrinsics.len() != dataset.data.num_cameras {
        return Err(Error::invalid_input(format!(
            "fix_extrinsics len {} must be 0 or num_cameras {}",
            opts.fix_extrinsics.len(),
            dataset.data.num_cameras
        )));
    }

    let mut ir = ProblemIR::new();
    let mut initial_map = HashMap::new();

    // 1. Per-camera blocks, extrinsics and hand-eye transform.
    let blocks = ChainInit {
        cameras: &initial.cameras,
        fixed,
        cam_se3_rig: &initial.cam_se3_rig,
        fix_extrinsics: &opts.fix_extrinsics,
        handeye: initial.handeye.handeye_pose(),
        fix_handeye: opts.fix_handeye,
    }
    .add_blocks(&mut ir, &mut initial_map)?;
    let mut blocks = blocks;
    blocks.blur_shift = rig_blur_shift_blocks(
        &mut ir,
        &mut initial_map,
        &dataset.data,
        initial.blur_shifts.as_deref(),
        opts.estimate_blur_shift,
    )?;

    // 2. The target pose, then the residuals.
    let target_id = ir.add_param_block("target", 7, ManifoldKind::SE3, FixedMask::all_free(), None);
    initial_map.insert(
        "target".to_string(),
        iso3_to_se3_dvec(initial.handeye.target_pose()),
    );
    let cover = initial.target_cover.as_ref().map(|cover| {
        add_cover_block(
            &mut ir,
            &mut initial_map,
            cover,
            opts.estimate_cover_thickness,
        )
    });

    for (view_idx, view) in dataset.data.views.iter().enumerate() {
        let robot_delta_id = opts
            .refine_robot_poses
            .then(|| weighting.add_view(&mut ir, &mut initial_map, view_idx, None));

        // Weight 1: each point keeps the information its view states.
        ViewChain {
            target: target_id,
            robot_delta: robot_delta_id,
            base_se3_gripper: se3_array(&view.meta.base_se3_gripper),
            mode: dataset.mode,
        }
        .add_reprojections(
            &mut ir,
            &blocks,
            &view.obs.cameras,
            specs,
            opts.robust_loss,
            1.0,
            cover,
        );
    }

    ir.validate()?;
    Ok((ir, initial_map))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend;
    use nalgebra::{Translation3, UnitQuaternion};
    use vision_calibration_core::{
        BrownConrady5, CorrespondenceView, FxFyCxCy, PinholeCamera, PointCovariance, Pt2, Pt3,
        RigView, RigViewObs, make_pinhole_camera, pinhole_camera_params,
    };

    /// A correction acts in the gripper frame: its translation moves the
    /// gripper along the gripper's own axes, and its rotation turns the
    /// gripper about its own origin, which stays put.
    #[test]
    fn robot_delta_is_a_gripper_frame_correction() {
        let base_se3_gripper = Iso3::from_parts(
            Translation3::new(1.2, -0.4, 0.8),
            UnitQuaternion::from_euler_angles(0.3, -0.7, 1.1),
        );
        let shifted = apply_robot_delta(&base_se3_gripper, &[0.0, 0.0, 0.0, 0.01, 0.0, 0.0]);
        let along_gripper_x = base_se3_gripper.rotation * nalgebra::Vector3::new(0.01, 0.0, 0.0);
        assert!(
            (shifted.translation.vector - base_se3_gripper.translation.vector - along_gripper_x)
                .norm()
                < 1e-12
        );
        let turned = apply_robot_delta(&base_se3_gripper, &[0.0, 0.0, 0.002, 0.0, 0.0, 0.0]);
        assert!((turned.translation.vector - base_se3_gripper.translation.vector).norm() < 1e-12);
        let expected =
            base_se3_gripper.rotation * UnitQuaternion::from_euler_angles(0.0, 0.0, 0.002);
        assert!(turned.rotation.angle_to(&expected) < 1e-12);
    }

    fn make_test_camera() -> PinholeCamera {
        make_pinhole_camera(
            FxFyCxCy {
                fx: 600.0,
                fy: 590.0,
                cx: 320.0,
                cy: 240.0,
            },
            BrownConrady5::default(),
        )
    }

    fn project_view(
        camera: &PinholeCamera,
        cam_se3_target: &Iso3,
        board_pts: &[Pt3],
    ) -> CorrespondenceView {
        let pixels: Vec<Pt2> = board_pts
            .iter()
            .map(|p| {
                let p_cam = cam_se3_target.transform_point(p);
                camera
                    .project_point_c(&p_cam.coords)
                    .expect("point should be in front of camera")
            })
            .collect();

        CorrespondenceView::new(board_pts.to_vec(), pixels).unwrap()
    }

    #[test]
    fn compute_reproj_error_matches_ground_truth_chain() {
        let camera = make_test_camera();
        let handeye = Iso3::identity(); // gripper and camera frames coincide
        let target_in_base =
            Iso3::from_parts(Translation3::new(0.0, 0.0, 1.0), UnitQuaternion::identity());

        // Simple square target
        let board_pts = vec![
            Pt3::new(0.0, 0.0, 0.0),
            Pt3::new(0.1, 0.0, 0.0),
            Pt3::new(0.1, 0.1, 0.0),
            Pt3::new(0.0, 0.1, 0.0),
        ];

        let robot_poses = [
            Iso3::identity(),
            Iso3::from_parts(
                Translation3::new(0.05, 0.0, 0.0),
                UnitQuaternion::identity(),
            ),
        ];

        let views: Vec<RigView<RobotPoseMeta>> = robot_poses
            .iter()
            .map(|robot_pose| {
                // Camera pose: T_C_T = (T_B_G * T_G_C)^-1 * T_B_T
                let cam_se3_target = (robot_pose * handeye).inverse() * target_in_base;
                let obs = project_view(&camera, &cam_se3_target, &board_pts);

                RigView::new(
                    RigViewObs::new(vec![Some(obs)]),
                    RobotPoseMeta {
                        base_se3_gripper: *robot_pose,
                    },
                )
            })
            .collect();

        let dataset = HandeyeDataset::new(views, 1, HandeyeMode::EyeInHand).unwrap();
        let params = HandeyeParams::new(
            vec![pinhole_camera_params(&camera)],
            vec![Iso3::identity()],
            HandeyeSolution::new(HandeyeMode::EyeInHand, handeye, target_in_base),
        );

        let (mean, per_cam) = compute_handeye_reproj_error(&dataset, &params, None).unwrap();
        assert!(mean < 1e-9, "mean reproj err too large: {}", mean);
        assert!(
            per_cam[0] < 1e-9,
            "per-cam reproj err too large: {}",
            per_cam[0]
        );

        // The solve returns the extrinsics as `cam_se3_rig` and the
        // hand-eye in the dataset's mode, from a seed already at the truth.
        let solved = optimize_handeye(
            dataset.clone(),
            params.clone(),
            HandeyeSolveOptions {
                fix_extrinsics: vec![true],
                ..HandeyeSolveOptions::default()
            },
            BackendSolveOptions::default(),
        )
        .unwrap();
        assert_eq!(solved.params.handeye.mode(), HandeyeMode::EyeInHand);
        assert_eq!(solved.params.cam_se3_rig, vec![Iso3::identity()]);
        let he_err = (solved.params.handeye.handeye_pose().inverse() * handeye)
            .translation
            .vector
            .norm();
        assert!(he_err < 1e-9, "hand-eye moved by {he_err:e} m");

        // A seed of the other mode is refused, not read as this mode's poses.
        let wrong_mode = HandeyeParams::new(
            params.cameras.clone(),
            params.cam_se3_rig.clone(),
            HandeyeSolution::new(HandeyeMode::EyeToHand, handeye, target_in_base),
        );
        let err = optimize_handeye(
            dataset,
            wrong_mode,
            HandeyeSolveOptions::default(),
            BackendSolveOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("mode"), "{err}");
    }

    #[test]
    fn handeye_solution_names_the_poses_of_its_mode() {
        let handeye = Iso3::translation(0.1, 0.0, 0.0);
        let target = Iso3::translation(0.0, 0.2, 1.0);
        for mode in [HandeyeMode::EyeInHand, HandeyeMode::EyeToHand] {
            let solution = HandeyeSolution::new(mode, handeye, target);
            assert_eq!(solution.mode(), mode);
            assert_eq!(solution.handeye_pose(), &handeye);
            assert_eq!(solution.handeye().pose(), &handeye);
            assert_eq!(solution.target_pose(), &target);
            let json = serde_json::to_value(solution).unwrap();
            let keys = match mode {
                HandeyeMode::EyeInHand => ["gripper_se3_rig", "base_se3_target"],
                HandeyeMode::EyeToHand => ["rig_se3_base", "gripper_se3_target"],
            };
            for key in keys {
                assert!(json.get(key).is_some(), "{mode:?}: {json}");
            }
            let back: HandeyeSolution = serde_json::from_value(json).unwrap();
            assert_eq!(back, solution);
        }
    }

    /// Weighing the robot-pose priors by the pixel noise `σ` (their residual
    /// counted at standard deviation `σ`) is the maximum-likelihood objective
    /// scaled by `σ²`: the same estimate and the same covariance as weighing
    /// every pixel residual by `1/σ` with unit priors.
    #[test]
    fn priors_weighed_by_pixel_noise_match_pixels_weighed_by_its_inverse() {
        use crate::backend::covariance::ParamUncertainty;
        use vision_calibration_core::synthetic::noise::UniformPixelNoise;

        let camera = make_test_camera();
        let gripper_se3_cam = Iso3::from_parts(
            Translation3::new(0.03, -0.02, 0.08),
            UnitQuaternion::from_euler_angles(0.1, -0.05, 0.3),
        );
        let base_se3_target = Iso3::from_parts(
            Translation3::new(0.6, -0.1, 0.02),
            UnitQuaternion::from_euler_angles(0.0, 0.05, 1.2),
        );
        let board: Vec<Pt3> = (0..42)
            .map(|i| {
                Pt3::new(
                    (i % 7) as f64 * 0.02 - 0.06,
                    (i / 7) as f64 * 0.02 - 0.05,
                    0.0,
                )
            })
            .collect();
        let pixel_noise = UniformPixelNoise {
            seed: 11,
            max_abs_px: 0.2,
        };
        let robot_noise = UniformPixelNoise {
            seed: 12,
            max_abs_px: 1.0,
        };
        let sigma = 0.1;
        // `variance`: each point's stated isotropic covariance, px², if any.
        let dataset = |variance: Option<f64>| {
            let views = [
                (0.0, 0.0, 0.0, -0.01, -0.01, 0.45),
                (0.25, 0.0, 0.1, -0.02, 0.0, 0.50),
                (-0.2, 0.1, 0.0, 0.01, -0.02, 0.48),
                (0.0, 0.25, -0.1, -0.01, 0.01, 0.52),
                (0.1, -0.25, 0.0, 0.02, -0.01, 0.47),
                (-0.15, -0.15, 0.2, 0.0, 0.02, 0.55),
            ]
            .iter()
            .enumerate()
            .map(|(v, &(rx, ry, rz, tx, ty, tz))| {
                let cam_se3_target = Iso3::from_parts(
                    Translation3::new(tx, ty, tz),
                    UnitQuaternion::from_euler_angles(rx, ry, rz),
                );
                let base_se3_gripper =
                    base_se3_target * cam_se3_target.inverse() * gripper_se3_cam.inverse();
                let (u, w) = (robot_noise.sample(v, 0), robot_noise.sample(v, 1));
                let t = robot_noise.sample(v, 2);
                let eps = [
                    u.x * 1e-3,
                    u.y * 1e-3,
                    w.x * 1e-3,
                    w.y * 1e-3,
                    t.x * 1e-3,
                    t.y * 1e-3,
                ];
                let mut obs = project_view(&camera, &cam_se3_target, &board);
                for (i, p) in obs.points_2d.iter_mut().enumerate() {
                    *p += pixel_noise.sample(v, i);
                }
                let obs = match variance {
                    None => obs,
                    Some(v) => CorrespondenceView::new_with_covariances(
                        obs.points_3d.clone(),
                        obs.points_2d.clone(),
                        vec![PointCovariance::new(v, 0.0, v).unwrap(); board.len()],
                    )
                    .unwrap(),
                };
                RigView::new(
                    RigViewObs::new(vec![Some(obs)]),
                    RobotPoseMeta {
                        base_se3_gripper: apply_robot_delta(&base_se3_gripper, &eps),
                    },
                )
            })
            .collect();
            HandeyeDataset::new(views, 1, HandeyeMode::EyeInHand).unwrap()
        };
        let initial = HandeyeParams::new(
            vec![pinhole_camera_params(&camera)],
            vec![Iso3::identity()],
            HandeyeSolution::new(HandeyeMode::EyeInHand, gripper_se3_cam, base_se3_target),
        );
        let opts = HandeyeSolveOptions {
            fix_extrinsics: vec![true],
            refine_robot_poses: true,
            robot_rot_sigma: 1e-3,
            robot_trans_sigma: 1e-3,
            ..Default::default()
        };
        let backend_opts = BackendSolveOptions {
            max_iters: 200,
            min_abs_decrease: Some(0.0),
            sigma_tolerance: 0.0,
            min_rel_decrease: Some(1e-15),
            ..Default::default()
        };
        let (specs, fixed) = resolve_camera_fix(&initial.cameras, &opts.fix).unwrap();
        let solve = |data: &HandeyeDataset, pixel_sigma: f64| {
            let weighting = Weighting {
                pixel_sigma,
                priors: RobotPoseSigma {
                    rot_sigma: opts.robot_rot_sigma,
                    trans_sigma: opts.robot_trans_sigma,
                },
            };
            let (ir, init) =
                build_handeye_ir(data, &initial, &specs, &fixed, &opts, weighting).unwrap();
            backend::solve(&ir, &init, &backend_opts).unwrap()
        };
        let priors_weighed = solve(&dataset(None), sigma);
        let pixels_weighed = solve(&dataset(Some(sigma * sigma)), 1.0);

        for (key, a) in &priors_weighed.params {
            let b = &pixels_weighed.params[key];
            let diff = (a - b).norm() / a.norm().max(1e-3);
            assert!(diff < 1e-7, "{key}: {a} vs {b}");
        }
        let (ParamUncertainty::Available(a), ParamUncertainty::Available(b)) =
            (&priors_weighed.uncertainty, &pixels_weighed.uncertainty)
        else {
            panic!("covariance unavailable");
        };
        let diff = (&a.matrix - &b.matrix).norm() / a.matrix.norm();
        assert!(diff < 1e-6, "covariance differs by {diff:.2e}");
    }
}
