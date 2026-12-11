//! [`ProblemType`] implementation for multi-camera rig hand-eye calibration.
//!
//! This module provides the `RigHandeyeProblem` type that implements
//! the v2 session API's `ProblemType` trait.

use crate::Error;
use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    BlurShift, CameraParams, Iso3, RigDataset, TargetCover, Uncertainty,
};
use vision_calibration_dataset::LaserScatter;
use vision_calibration_optim::{
    HandeyeDataset, HandeyeEstimate, HandeyeMode, HandeyeSolveOptions, RobotPoseMeta,
    RobotRefinement, RobustLoss, handeye_observer_se3_target,
};
#[cfg(test)]
use vision_calibration_optim::{HandeyeParams, SolveReport};

use crate::common::config::{
    CameraConfig, CameraOverride, HandeyeInitConfig, IntrinsicsInitConfig,
    IntrinsicsOptimizeConfig, RigConfig, RobotPoseConfig, SolverConfig, TargetConfig,
    rig_camera_for, validate_rig_cameras,
};
use crate::common::{
    ExportDiagnostics, HandeyeSolution, ProblemKind, VersionedExport, read_schema_version,
};
use crate::rig_family::{
    HandeyePoses, HandeyeStages, RigStages, RigStagesState, check_camera_models,
    handeye_solve_opts, rig_ba_fix, rig_target_residuals, validate_rig_input,
    validate_rig_input_config, validate_target_input,
};
use crate::session::{ProblemState, ProblemType};

use super::state::RigHandeyeState;

// ─────────────────────────────────────────────────────────────────────────────
// Input Type
// ─────────────────────────────────────────────────────────────────────────────

/// Input for rig hand-eye calibration.
///
/// Reuses `RigDataset<RobotPoseMeta>` from vision_calibration_optim.
/// Each view contains robot pose metadata and per-camera observations.
pub type RigHandeyeInput = RigDataset<RobotPoseMeta>;

// ─────────────────────────────────────────────────────────────────────────────
// Config
// ─────────────────────────────────────────────────────────────────────────────

/// Configuration for multi-camera rig hand-eye calibration.
///
/// Grouped by stage. Every camera has the model of `camera` unless
/// `camera_overrides` names it, so one rig can mix lenses and sensors.
///
/// Three stages solve the target corners, each with its own
/// `reprojection_loss`: `intrinsics_optimize` (each camera alone), `rig`
/// (the rig bundle adjustment) and `handeye_optimize`. A robust calibration
/// sets all three; the final stage's loss is the estimator.
///
/// The reference-camera gauge fix (`rig.reference_camera_idx`) alone removes
/// the full 6-DOF rig gauge; an extra per-view pose constraint would be
/// redundant and mildly pessimizing (as for `RigExtrinsicsConfig`).
/// View-0's rig-from-target pose is always free in the rig BA.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct RigHandeyeConfig {
    /// The camera model of every rig camera and the parameters its solves
    /// hold fixed. A tilted (Scheimpflug) sensor's per-camera solve runs a
    /// multi-start tilt sweep; a run seeds its tilt through
    /// `step_intrinsics_init_all_with_seed` or the seed of a dataset run.
    #[serde(default)]
    pub camera: CameraConfig,
    /// Cameras whose model differs from `camera`, at most one entry per
    /// camera index.
    #[serde(default)]
    pub camera_overrides: Vec<CameraOverride>,
    /// The target beyond its points: a transparent cover over the pattern,
    /// its thickness stated or estimated. The per-camera stages hold the
    /// thickness at its stated or initial value; the rig bundle adjustment
    /// estimates it when asked, and the hand-eye bundle adjustment refines
    /// the rig stage's estimate. Default: none.
    #[serde(default, skip_serializing_if = "TargetConfig::is_default")]
    pub target: TargetConfig,
    /// Per-camera linear-initialization stage settings
    /// (`step_intrinsics_init_all`). The linear stage fits only the
    /// distortion terms each camera's solves estimate.
    pub intrinsics_init: IntrinsicsInitConfig,
    /// Per-camera refinement stage settings (`step_intrinsics_optimize_all`).
    pub intrinsics_optimize: IntrinsicsOptimizeConfig,
    /// Rig stage settings (`step_rig_init`, `step_rig_optimize`): the
    /// reference camera, and the scope and loss of the rig bundle
    /// adjustment.
    pub rig: RigConfig,
    /// Hand-eye linear-initialization stage settings (`step_handeye_init`).
    pub handeye_init: HandeyeInitConfig,
    /// Final hand-eye bundle-adjustment stage settings
    /// (`step_handeye_optimize`).
    pub handeye_optimize: HandeyeOptimizeConfig,
    /// Solver engine settings, for every non-linear stage.
    pub solver: SolverConfig,
}

impl RigHandeyeConfig {
    /// The configuration of camera `index`: its override, or `camera`.
    pub fn camera_for(&self, index: usize) -> CameraConfig {
        rig_camera_for(&self.camera, &self.camera_overrides, index)
    }
}

/// The final hand-eye bundle adjustment of a rig hand-eye calibration
/// (`step_handeye_optimize`): its loss, robot-pose refinement and scope.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct HandeyeOptimizeConfig {
    /// Robust loss on the target-corner reprojection residuals; its scale is
    /// in pixels. Default `none`.
    pub reprojection_loss: RobustLoss,
    /// Robot-pose refinement settings for the final hand-eye BA.
    pub robot_poses: RobotPoseConfig,
    /// Refine each camera's intrinsics and distortion in the hand-eye BA,
    /// holding the camera's `fix` lists. Default: `true`, for the reason
    /// given on `rig.refine_intrinsics`: the final solve's covariance then
    /// includes the intrinsics.
    pub refine_intrinsics: bool,
    /// Refine each camera's extrinsics (`cam_se3_rig`) in the hand-eye BA,
    /// holding the reference camera's (`rig.reference_camera_idx`), which
    /// defines the rig frame. Default: `true`. The rig stage estimates the
    /// extrinsics from the target views alone; the final solve is the
    /// estimate that uses every view through the robot chain, and its
    /// covariance carries the extrinsics and their correlation with the
    /// intrinsics and the hand-eye. Held fixed, the extrinsics keep the rig
    /// stage's noisy values, the covariance leaves them out, and the
    /// hand-eye and intrinsics standard deviations are conditional on them
    /// and understate the uncertainty (by a factor of about 1.3 to 1.5 on a
    /// synthetic two-camera rig). The robot-pose corrections
    /// (`robot_poses`) keep robot error out of the extrinsics: freeing them
    /// costs no accuracy over a sweep of robot errors up to 0.2° and
    /// 1 mm per axis.
    pub refine_cam_se3_rig: bool,
    /// Refine the sensor tilt of each Scheimpflug camera in the hand-eye
    /// BA, holding its `fix.sensor` list. Default: `true`, for the reason
    /// given on `rig.refine_sensor`: the final solve's covariance then
    /// includes the tilts. Cameras with an untilted sensor have no tilt.
    #[serde(default = "crate::common::config::default_true")]
    pub refine_sensor: bool,
}

impl Default for HandeyeOptimizeConfig {
    fn default() -> Self {
        Self {
            reprojection_loss: RobustLoss::None,
            robot_poses: RobotPoseConfig::default(),
            refine_intrinsics: true,
            refine_cam_se3_rig: true,
            refine_sensor: true,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Export
// ─────────────────────────────────────────────────────────────────────────────

/// Export format for rig hand-eye calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigHandeyeExport {
    /// Export-type discriminator — always [`ProblemKind::RigHandeye`].
    pub kind: ProblemKind,

    /// Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
    /// Reading an export of another version is an error.
    #[serde(deserialize_with = "read_schema_version::<_, RigHandeyeExport>")]
    pub schema_version: u32,

    /// Per-camera calibrated parameters, each in its camera's model.
    pub cameras: Vec<CameraParams>,

    /// Per-camera extrinsics: `cam_se3_rig` (T_C_R).
    /// Transform from rig frame to camera frame.
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub cam_se3_rig: Vec<Iso3>,

    /// Per-view rig poses: `rig_se3_target` (T_R_T), derived from the
    /// hand-eye chain (`handeye_observer_se3_target`) so downstream
    /// viewers (3D scene, epipolar overlay) can read board poses
    /// without re-implementing the chain. One entry per input view.
    /// `#[serde(default)]` lets exports without this field load;
    /// they decode with an empty Vec.
    #[serde(default)]
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub rig_se3_target: Vec<Iso3>,

    /// The hand-eye and the target reference pose of the calibration's mode.
    pub handeye: HandeyeSolution,

    /// The per-view robot-pose corrections and the pose error they were
    /// weighed with: the configured `robot_poses` prior, or its estimate with
    /// `estimate_sigma`. Only present if robot refinement was enabled.
    #[serde(default)]
    pub robot_refinement: Option<RobotRefinement>,

    /// The transparent cover over the target the calibration modelled, its
    /// thickness stated or estimated (the standard deviation of an estimated
    /// thickness is `target.cover_thickness` in `uncertainty`); absent
    /// without a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,

    /// Where a laser line on the cover scatters, as the config's cover
    /// declares it (`target.cover.laser_scatter`). This calibration does not
    /// use it; a laser fit against it as an upstream does
    /// ([`to_upstream_calibration`](Self::to_upstream_calibration)). Absent
    /// when not declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_scatter: Option<LaserScatter>,

    /// Each camera's blur shift, one per camera, when the config models
    /// one: a feature of blur width `σ` is predicted at its projection plus
    /// `σ·(u, v)` px. Their standard deviations are `cam<i>.blur_shift.u`
    /// and `cam<i>.blur_shift.v` in `uncertainty` (listed as fixed when the
    /// bundle adjustment held them); the residuals and errors are against
    /// the shifted prediction. Absent without a blur shift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shifts: Option<Vec<BlurShift>>,

    /// Mean reprojection error (pixels).
    pub mean_reproj_error: f64,

    /// Per-camera reprojection errors (pixels).
    pub per_cam_reproj_errors: Vec<f64>,
    /// Residuals and the image manifest: evidence for viewers and
    /// debugging, not part of the result.
    #[serde(default)]
    pub diagnostics: ExportDiagnostics,
    /// Covariance of the calibrated parameters: `fx ± σ`, correlations, and
    /// the noise level the residuals imply.
    #[serde(default)]
    pub uncertainty: Uncertainty,
}

impl VersionedExport for RigHandeyeExport {
    const SCHEMA_VERSION: u32 = 1;
}

// ─────────────────────────────────────────────────────────────────────────────
// ProblemType Implementation
// ─────────────────────────────────────────────────────────────────────────────

/// Multi-camera rig hand-eye calibration problem.
///
/// Calibrates a multi-camera rig mounted on a robot arm, including:
/// - Per-camera intrinsics and distortion
/// - Per-camera extrinsics (camera-to-rig transforms)
/// - Rig hand-eye transform (gripper-to-rig)
/// - Static target pose in robot base frame
///
/// # Conventions
///
/// - `cam_se3_rig` = T_C_R (transform from rig to camera frame)
/// - EyeInHand export (`export.handeye`): `gripper_se3_rig` (T_G_R), `base_se3_target` (T_B_T)
/// - EyeToHand export (`export.handeye`): `rig_se3_base` (T_R_B), `gripper_se3_target` (T_G_T)
/// - Reference camera has identity extrinsics (defines rig frame)
///
/// # Example
///
/// A two-camera rig on the gripper views a static board from eight robot
/// stations; every rig frame carries the robot's `base_se3_gripper`:
///
/// ```
/// use vision_calibration_core::{RigView, RigViewObs};
/// use vision_calibration_pipeline::common::{HandeyeSolution, RobotPoseMeta};
/// use vision_calibration_pipeline::session::CalibrationSession;
/// use vision_calibration_pipeline::rig_handeye::{
///     RigHandeyeInput, RigHandeyeProblem, step_handeye_init, step_handeye_optimize,
///     step_intrinsics_init_all, step_intrinsics_optimize_all, step_rig_init,
///     step_rig_optimize,
/// };
/// # use vision_calibration_core::synthetic::{planar, poses};
/// # use vision_calibration_core::{BrownConrady5, FxFyCxCy, Iso3, make_pinhole_camera};
/// # fn main() -> anyhow::Result<()> {
/// # let camera = make_pinhole_camera(
/// #     FxFyCxCy { fx: 800.0, fy: 780.0, cx: 640.0, cy: 360.0 },
/// #     BrownConrady5::default(),
/// # );
/// # let cam_se3_rig = poses::rig_layout(2, 0.1, 0.05);
/// # let gripper_se3_rig = poses::make_iso((0.1, -0.05, 0.02), (0.05, -0.03, 0.1));
/// # let base_se3_target = poses::make_iso((0.0, 0.0, 0.0), (-0.1, -0.1, 1.0));
/// # let board = planar::grid_points(8, 6, 0.04);
/// # let stations = poses::robot_stations(8, 7);
/// # let observe = |cam: usize, base_se3_gripper: &Iso3| {
/// #     let rig_se3_target = (base_se3_gripper * gripper_se3_rig).inverse() * base_se3_target;
/// #     planar::project_view_all(&camera, &(cam_se3_rig[cam] * rig_se3_target), &board).map(Some)
/// # };
///
/// let mut views = Vec::new();
/// for base_se3_gripper in stations {
///     let cameras = vec![observe(0, &base_se3_gripper)?, observe(1, &base_se3_gripper)?];
///     let meta = RobotPoseMeta::new(base_se3_gripper);
///     views.push(RigView::new(RigViewObs::new(cameras), meta));
/// }
/// let mut session = CalibrationSession::<RigHandeyeProblem>::new();
/// session.set_input(RigHandeyeInput::new(views, 2)?)?;
///
/// step_intrinsics_init_all(&mut session, None)?;
/// step_intrinsics_optimize_all(&mut session, None)?;
/// step_rig_init(&mut session, None)?;
/// step_rig_optimize(&mut session, None)?;
/// step_handeye_init(&mut session, None)?;
/// step_handeye_optimize(&mut session, None)?;
///
/// let export = session.export()?;
/// let HandeyeSolution::EyeInHand { gripper_se3_rig: estimate, .. } = export.handeye else {
///     panic!("an eye-in-hand export");
/// };
/// assert!((estimate.translation.vector - gripper_se3_rig.translation.vector).norm() < 1e-4);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct RigHandeyeProblem;

impl ProblemState for RigHandeyeProblem {
    type State = RigHandeyeState;
}

impl RigStages for RigHandeyeProblem {
    type Meta = RobotPoseMeta;

    fn dataset(input: &RigHandeyeInput) -> &RigDataset<RobotPoseMeta> {
        input
    }
    fn camera_for(config: &RigHandeyeConfig, index: usize) -> CameraConfig {
        config.camera_for(index)
    }
    fn intrinsics_init_config(config: &RigHandeyeConfig) -> &IntrinsicsInitConfig {
        &config.intrinsics_init
    }
    fn intrinsics_optimize_config(config: &RigHandeyeConfig) -> &IntrinsicsOptimizeConfig {
        &config.intrinsics_optimize
    }
    fn rig_config(config: &RigHandeyeConfig) -> &RigConfig {
        &config.rig
    }
    fn solver_config(config: &RigHandeyeConfig) -> &SolverConfig {
        &config.solver
    }
    fn target_config(config: &RigHandeyeConfig) -> &TargetConfig {
        &config.target
    }
    fn stages(state: &RigHandeyeState) -> &RigStagesState {
        &state.rig
    }
    fn stages_mut(state: &mut RigHandeyeState) -> &mut RigStagesState {
        &mut state.rig
    }
}

impl HandeyePoses for HandeyeSolution {
    fn from_poses(mode: HandeyeMode, handeye: Iso3, target: Iso3) -> Self {
        Self::new(mode, handeye, target)
    }
    fn mode(&self) -> HandeyeMode {
        HandeyeSolution::mode(self)
    }
    fn poses(&self) -> (Iso3, Iso3) {
        (*self.handeye().pose(), *self.target_pose())
    }
    fn pose_names(mode: HandeyeMode) -> (&'static str, &'static str) {
        match mode {
            HandeyeMode::EyeInHand => ("gripper_se3_rig", "base_se3_target"),
            HandeyeMode::EyeToHand => ("rig_se3_base", "gripper_se3_target"),
        }
    }
}

impl HandeyeStages for RigHandeyeProblem {
    type Solution = HandeyeSolution;

    fn handeye_init_config(config: &RigHandeyeConfig) -> &HandeyeInitConfig {
        &config.handeye_init
    }
    fn solver_config(config: &RigHandeyeConfig) -> &SolverConfig {
        &config.solver
    }
    fn base_se3_gripper(input: &RigHandeyeInput) -> Vec<Iso3> {
        input
            .views
            .iter()
            .map(|v| v.meta.base_se3_gripper)
            .collect()
    }
    fn observer_se3_target(state: &RigHandeyeState) -> Result<&[Iso3], Error> {
        if !state.has_rig_optimized() {
            return Err(Error::not_available(
                "rig optimization results (call step_rig_optimize first)",
            ));
        }
        state
            .rig_ba_rig_se3_target
            .as_deref()
            .ok_or_else(|| Error::not_available("rig_se3_target from rig BA"))
    }
    fn initial_handeye(state: &RigHandeyeState) -> Option<HandeyeSolution> {
        state.initial_handeye
    }
    fn initial_handeye_mut(state: &mut RigHandeyeState) -> &mut Option<HandeyeSolution> {
        &mut state.initial_handeye
    }
    fn handeye_cameras(
        config: &RigHandeyeConfig,
        state: &RigHandeyeState,
    ) -> Result<Vec<CameraParams>, Error> {
        let cameras = state
            .rig
            .cameras
            .clone()
            .ok_or_else(|| Error::not_available("per-camera intrinsics"))?;
        check_camera_models(&cameras, |i| config.camera_for(i).model)?;
        Ok(cameras)
    }
    fn cam_se3_rig(state: &RigHandeyeState) -> Result<Vec<Iso3>, Error> {
        state
            .rig_ba_cam_se3_rig
            .clone()
            .ok_or_else(|| Error::not_available("cam_se3_rig from rig BA"))
    }
    /// The configured cover: a stated one as stated, an estimated one from
    /// the rig stage's estimate (its initial value when the rig stage ran
    /// without it). The config decides, so a cover added, removed or
    /// changed after the rig stage is not replaced by the stage's.
    fn target_cover(config: &RigHandeyeConfig, state: &RigHandeyeState) -> Option<TargetCover> {
        let initial = config.target.initial_cover()?;
        if config.target.estimates_cover_thickness() {
            let from_rig = state
                .rig
                .rig_ba_target_cover
                .filter(|c| c.refractive_index() == initial.refractive_index());
            Some(from_rig.unwrap_or(initial))
        } else {
            Some(initial)
        }
    }
    /// The rig stage's blur shifts, when the config models one.
    fn blur_shifts(
        config: &RigHandeyeConfig,
        state: &RigHandeyeState,
    ) -> Result<Option<Vec<BlurShift>>, Error> {
        match config.target.blur_shift {
            Some(_) => state
                .rig
                .rig_ba_blur_shifts
                .clone()
                .map(Some)
                .ok_or_else(|| {
                    Error::not_available(
                        "blur shifts from the rig BA (call step_rig_optimize with the blur shift \
                     configured)",
                    )
                }),
            None => Ok(None),
        }
    }
    fn handeye_dataset(
        input: &RigHandeyeInput,
        mode: HandeyeMode,
    ) -> Result<HandeyeDataset, Error> {
        Ok(HandeyeDataset::new(
            input.views.clone(),
            input.num_cameras,
            mode,
        )?)
    }
    fn handeye_solve_options(config: &RigHandeyeConfig, num_cameras: usize) -> HandeyeSolveOptions {
        let refine = &config.handeye_optimize;
        let fix = (0..num_cameras)
            .map(|i| {
                rig_ba_fix(
                    &config.camera_for(i),
                    refine.refine_intrinsics,
                    refine.refine_sensor,
                )
            })
            .collect();
        // The reference camera holds the rig frame when the extrinsics are
        // refined; otherwise every camera keeps its rig-BA extrinsics.
        let fix_extrinsics = if refine.refine_cam_se3_rig {
            (0..num_cameras)
                .map(|i| i == config.rig.reference_camera_idx)
                .collect()
        } else {
            vec![true; num_cameras]
        };
        let mut opts = handeye_solve_opts(
            refine.reprojection_loss,
            fix,
            fix_extrinsics,
            &refine.robot_poses,
        );
        opts.estimate_cover_thickness = config.target.estimates_cover_thickness();
        // The shifts move with the cameras, as in the rig BA.
        opts.estimate_blur_shift = config.target.blur_shift.is_some() && refine.refine_intrinsics;
        opts
    }
    fn record_handeye_optimize(
        state: &mut RigHandeyeState,
        final_cost: f64,
        mean_reproj_error: f64,
    ) {
        state.final_cost = Some(final_cost);
        state.final_reproj_error = Some(mean_reproj_error);
    }
}

impl ProblemType for RigHandeyeProblem {
    type Config = RigHandeyeConfig;
    type Input = RigHandeyeInput;
    type Output = HandeyeEstimate;
    type Export = RigHandeyeExport;

    fn name() -> &'static str {
        "rig_handeye_v2"
    }

    fn schema_version() -> u32 {
        5
    }

    fn validate_input(input: &Self::Input) -> Result<(), Error> {
        // One camera is a rig too: the joint laser workflow's warm start
        // calibrates a single laser head as one (`rig_handeye_laserline`).
        validate_rig_input(input, 1)
    }

    fn validate_config(config: &Self::Config) -> Result<(), Error> {
        config.solver.validate()?;
        config.intrinsics_init.validate()?;
        config.handeye_init.validate()?;
        config.handeye_optimize.robot_poses.validate()?;
        crate::common::config::validate_robust_loss(
            config.intrinsics_optimize.reprojection_loss,
            "intrinsics_optimize.reprojection_loss",
        )?;
        crate::common::config::validate_robust_loss(
            config.rig.reprojection_loss,
            "rig.reprojection_loss",
        )?;
        crate::common::config::validate_robust_loss(
            config.handeye_optimize.reprojection_loss,
            "handeye_optimize.reprojection_loss",
        )?;
        config.rig.validate()?;
        config.target.validate()?;
        validate_rig_cameras(&config.camera, &config.camera_overrides)
    }

    fn validate_input_config(input: &Self::Input, config: &Self::Config) -> Result<(), Error> {
        validate_rig_input_config(&config.rig, &config.camera_overrides, input.num_cameras)?;
        validate_target_input(&config.target, input)
    }

    fn export(
        input: &Self::Input,
        output: &Self::Output,
        config: &Self::Config,
    ) -> Result<Self::Export, Error> {
        let params = &output.params;
        let cam_se3_rig = params.cam_se3_rig.clone();
        let solution = params.handeye;

        // Per-feature residuals: derive rig_se3_target per view from the
        // handeye chain, then project through each camera's model.
        let robot_poses: Vec<Iso3> = input
            .views
            .iter()
            .map(|v| v.meta.base_se3_gripper)
            .collect();
        let rig_se3_target = handeye_observer_se3_target(
            solution.mode(),
            solution.handeye_pose(),
            solution.target_pose(),
            &robot_poses,
            output
                .robot_refinement
                .as_ref()
                .map(|r| r.deltas.as_slice()),
        );
        let per_feature_residuals = rig_target_residuals(
            &params.cameras,
            input,
            &cam_se3_rig,
            &rig_se3_target,
            params.target_cover.as_ref(),
            params.blur_shifts.as_deref(),
        )?;
        Ok(RigHandeyeExport {
            kind: ProblemKind::RigHandeye,
            schema_version: RigHandeyeExport::SCHEMA_VERSION,
            cameras: params.cameras.clone(),
            cam_se3_rig,
            rig_se3_target: rig_se3_target.clone(),
            handeye: solution,
            robot_refinement: output.robot_refinement.clone(),
            target_cover: params.target_cover,
            laser_scatter: config.target.laser_scatter(),
            blur_shifts: params.blur_shifts.clone(),
            mean_reproj_error: output.mean_reproj_error,
            per_cam_reproj_errors: output.per_cam_reproj_errors.clone(),
            // Callers that have the images fill `image_manifest`; the
            // pipeline never has image paths.
            diagnostics: ExportDiagnostics::new(per_feature_residuals),
            uncertainty: output.uncertainty.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::{CorrespondenceView, Pt2, Pt3, RigDataset, RigView, RigViewObs};
    use vision_calibration_optim::HandeyeMode;

    fn make_minimal_obs() -> CorrespondenceView {
        CorrespondenceView::new(
            vec![
                Pt3::new(0.0, 0.0, 0.0),
                Pt3::new(0.05, 0.0, 0.0),
                Pt3::new(0.05, 0.05, 0.0),
                Pt3::new(0.0, 0.05, 0.0),
            ],
            vec![
                Pt2::new(100.0, 100.0),
                Pt2::new(200.0, 100.0),
                Pt2::new(200.0, 200.0),
                Pt2::new(100.0, 200.0),
            ],
        )
        .unwrap()
    }

    fn make_minimal_input() -> RigHandeyeInput {
        let views = (0..3)
            .map(|_| {
                RigView::new(
                    RigViewObs::new(vec![Some(make_minimal_obs()), Some(make_minimal_obs())]),
                    RobotPoseMeta::new(Iso3::identity()),
                )
            })
            .collect();

        RigDataset::new(views, 2).unwrap()
    }

    #[test]
    fn validate_input_requires_3_views() {
        let input = make_minimal_input();
        let result = RigHandeyeProblem::validate_input(&input);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_input_accepts_one_camera() {
        let views = (0..3)
            .map(|_| {
                RigView::new(
                    RigViewObs::new(vec![Some(make_minimal_obs())]),
                    RobotPoseMeta::new(Iso3::identity()),
                )
            })
            .collect();

        let input = RigDataset::new(views, 1).unwrap();
        assert!(RigHandeyeProblem::validate_input(&input).is_ok());
    }

    #[test]
    fn validate_config_accepts_valid() {
        let config = RigHandeyeConfig::default();
        let result = RigHandeyeProblem::validate_config(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_input_config_checks_reference_camera() {
        let input = make_minimal_input();
        let config = RigHandeyeConfig {
            rig: RigConfig {
                reference_camera_idx: 5, // Out of range
                ..RigConfig::default()
            },
            ..RigHandeyeConfig::default()
        };

        let result = RigHandeyeProblem::validate_input_config(&input, &config);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("reference_camera_idx")
        );
    }

    #[test]
    fn config_json_roundtrip() {
        let config = RigHandeyeConfig {
            solver: SolverConfig {
                max_iters: 100,
                ..SolverConfig::default()
            },
            rig: RigConfig {
                reference_camera_idx: 1,
                refine_intrinsics: true,
                refine_sensor: false,
                reprojection_loss: RobustLoss::Huber { scale: 2.5 },
                pose_averaging: crate::common::config::PoseAveraging::Robust(
                    vision_calibration_linear::extrinsics::RobustMeanOptions::new(0.03, 0.005),
                ),
            },
            handeye_init: HandeyeInitConfig {
                handeye_mode: HandeyeMode::EyeToHand,
                ..HandeyeInitConfig::default()
            },
            handeye_optimize: HandeyeOptimizeConfig {
                reprojection_loss: RobustLoss::Cauchy { scale: 1.5 },
                robot_poses: RobotPoseConfig::Exact,
                ..HandeyeOptimizeConfig::default()
            },
            ..Default::default()
        };

        let json = serde_json::to_string_pretty(&config).unwrap();
        let restored: RigHandeyeConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(restored.solver.max_iters, 100);
        assert_eq!(restored.rig.reference_camera_idx, 1);
        assert_eq!(
            restored.rig.reprojection_loss,
            RobustLoss::Huber { scale: 2.5 }
        );
        assert_eq!(
            restored.handeye_optimize.reprojection_loss,
            RobustLoss::Cauchy { scale: 1.5 }
        );
        assert_eq!(
            restored.intrinsics_optimize.reprojection_loss,
            RobustLoss::None
        );
        assert!(restored.rig.refine_intrinsics);
        assert_eq!(restored.rig.pose_averaging, config.rig.pose_averaging);
        assert!(matches!(
            restored.handeye_optimize.robot_poses,
            RobotPoseConfig::Exact
        ));
    }

    /// The final stage's covariance is conditional on what it holds, so by
    /// default it holds nothing an earlier stage estimated: for every camera
    /// model, with the model's default fix lists and with lists a
    /// configuration set, each camera parameter it holds is held by the
    /// per-camera and the rig stages too, and of the extrinsics it holds only
    /// the reference camera's, the rig frame's gauge.
    #[test]
    fn final_stage_default_holds_only_what_the_earlier_stages_held() {
        use crate::rig_family::HandeyeStages;
        use vision_calibration_core::{
            CameraFix, CameraModelSpec, DistortionKind, FixedParams, ProjectionKind, SensorKind,
        };

        let models = [
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug),
            CameraModelSpec::pinhole(DistortionKind::Rational8, SensorKind::Identity),
            CameraModelSpec::pinhole(DistortionKind::ThinPrism9, SensorKind::Scheimpflug),
            CameraModelSpec::pinhole(DistortionKind::Division1, SensorKind::Identity),
            CameraModelSpec::new(
                ProjectionKind::Equidistant,
                DistortionKind::KannalaBrandt4,
                SensorKind::Identity,
            ),
        ];
        let mut freed = CameraFix::default();
        freed.distortion = Some(Vec::new());
        let mut held = CameraFix::default();
        held.intrinsics = Some(vec!["cx".into(), "cy".into()]);
        let subset = |last: &FixedParams, stage: &FixedParams, what: &str| {
            for (l, s, slot) in [
                (&last.intrinsics, &stage.intrinsics, "intrinsics"),
                (&last.projection, &stage.projection, "projection"),
                (&last.distortion, &stage.distortion, "distortion"),
                (&last.sensor, &stage.sensor, "sensor"),
            ] {
                assert!(
                    l.iter().all(|i| s.contains(i)),
                    "{what}: the final stage holds {slot} {l:?}, an earlier stage only {s:?}"
                );
            }
        };
        for model in models {
            for fix in [CameraFix::default(), freed.clone(), held.clone()] {
                for (n, reference) in [(1, 0), (2, 0), (3, 1)] {
                    let mut config = RigHandeyeConfig::default();
                    config.camera.model = model;
                    config.camera.fix = fix.clone();
                    config.rig.reference_camera_idx = reference;
                    let what = format!("{model:?} with {fix:?}, {n} cameras");
                    let opts = RigHandeyeProblem::handeye_solve_options(&config, n);
                    let gauge: Vec<bool> = (0..n).map(|i| i == reference).collect();
                    assert_eq!(opts.fix_extrinsics, gauge, "{what}");
                    for (i, last) in opts.fix.iter().enumerate() {
                        let last = last.resolve(model).unwrap();
                        let camera = config.camera_for(i);
                        subset(&last, &camera.fix.resolve(model).unwrap(), &what);
                        let rig = rig_ba_fix(
                            &camera,
                            config.rig.refine_intrinsics,
                            config.rig.refine_sensor,
                        );
                        subset(&last, &rig.resolve(model).unwrap(), &what);
                    }
                }
            }
        }
    }

    #[test]
    fn problem_name_and_version() {
        assert_eq!(RigHandeyeProblem::name(), "rig_handeye_v2");
        assert_eq!(RigHandeyeProblem::schema_version(), 5);
    }

    fn make_dummy_output() -> HandeyeEstimate {
        let camera = vision_calibration_core::make_pinhole_camera(
            vision_calibration_core::FxFyCxCy {
                fx: 800.0,
                fy: 800.0,
                cx: 640.0,
                cy: 360.0,
            },
            vision_calibration_core::BrownConrady5::default(),
        );

        HandeyeEstimate::new(
            HandeyeParams::new(
                vec![vision_calibration_core::pinhole_camera_params(&camera)],
                vec![Iso3::identity()],
                HandeyeSolution::new(HandeyeMode::EyeInHand, Iso3::identity(), Iso3::identity()),
            ),
            Default::default(),
            SolveReport::new(0.0, 0),
            None,
            0.0,
            vec![0.0],
        )
    }

    #[test]
    fn export_eye_in_hand_is_explicit() {
        let output = make_dummy_output();
        let config = RigHandeyeConfig {
            handeye_init: HandeyeInitConfig {
                handeye_mode: HandeyeMode::EyeInHand,
                ..HandeyeInitConfig::default()
            },
            ..Default::default()
        };
        let dummy_view = RigView::new(
            RigViewObs::new(vec![Some(
                CorrespondenceView::new(
                    vec![Pt3::new(0.0, 0.0, 0.0); 4],
                    vec![Pt2::new(0.0, 0.0); 4],
                )
                .unwrap(),
            )]),
            RobotPoseMeta::new(Iso3::identity()),
        );
        let dummy_input = RigDataset::new(vec![dummy_view], 1).unwrap();
        let export = RigHandeyeProblem::export(&dummy_input, &output, &config).unwrap();

        assert!(matches!(export.handeye, HandeyeSolution::EyeInHand { .. }));
        assert_solution_round_trips(&export);
        assert_eq!(
            export.rig_se3_target.len(),
            1,
            "rig_se3_target must have one entry per input view"
        );
    }

    #[test]
    fn export_eye_to_hand_is_explicit() {
        let mut output = make_dummy_output();
        output.params.handeye =
            HandeyeSolution::new(HandeyeMode::EyeToHand, Iso3::identity(), Iso3::identity());
        let config = RigHandeyeConfig {
            handeye_init: HandeyeInitConfig {
                handeye_mode: HandeyeMode::EyeToHand,
                ..HandeyeInitConfig::default()
            },
            ..Default::default()
        };
        let dummy_view = RigView::new(
            RigViewObs::new(vec![Some(
                CorrespondenceView::new(
                    vec![Pt3::new(0.0, 0.0, 0.0); 4],
                    vec![Pt2::new(0.0, 0.0); 4],
                )
                .unwrap(),
            )]),
            RobotPoseMeta::new(Iso3::identity()),
        );
        let dummy_input = RigDataset::new(vec![dummy_view], 1).unwrap();
        let export = RigHandeyeProblem::export(&dummy_input, &output, &config).unwrap();

        assert!(matches!(export.handeye, HandeyeSolution::EyeToHand { .. }));
        assert_solution_round_trips(&export);
    }

    /// The export's JSON holds the mode's two poses under `handeye`, tagged
    /// by `mode`, and reads back equal; the shape from before the tag (a
    /// `handeye_mode` and four optional poses) is refused.
    fn assert_solution_round_trips(export: &RigHandeyeExport) {
        let json = serde_json::to_value(export).unwrap();
        let wire = &json["handeye"];
        assert_eq!(
            wire["mode"],
            match export.handeye.mode() {
                HandeyeMode::EyeInHand => "eye_in_hand",
                HandeyeMode::EyeToHand => "eye_to_hand",
            }
        );
        assert_eq!(wire.as_object().unwrap().len(), 3, "{wire}");
        assert!(json.get("handeye_mode").is_none());
        let back: RigHandeyeExport = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back.handeye, export.handeye);

        let mut old = json;
        let object = old.as_object_mut().unwrap();
        object.remove("handeye");
        object.insert("handeye_mode".into(), "eye_in_hand".into());
        object.insert(
            "gripper_se3_rig".into(),
            serde_json::to_value(Iso3::identity()).unwrap(),
        );
        let err = serde_json::from_value::<RigHandeyeExport>(old).unwrap_err();
        assert!(err.to_string().contains("missing field `handeye`"), "{err}");
    }

    #[test]
    fn export_image_manifest_defaults_absent_from_wire() {
        // ADR 0014: when the pipeline emits an export the manifest is
        // None and `skip_serializing_if` keeps existing serialized JSON byte-stable.
        let output = make_dummy_output();
        let config = RigHandeyeConfig::default();
        let dummy_view = RigView::new(
            RigViewObs::new(vec![Some(
                CorrespondenceView::new(
                    vec![Pt3::new(0.0, 0.0, 0.0); 4],
                    vec![Pt2::new(0.0, 0.0); 4],
                )
                .unwrap(),
            )]),
            RobotPoseMeta::new(Iso3::identity()),
        );
        let dummy_input = RigDataset::new(vec![dummy_view], 1).unwrap();
        let export = RigHandeyeProblem::export(&dummy_input, &output, &config).unwrap();
        assert!(export.diagnostics.image_manifest.is_none());

        let json = serde_json::to_string(&export).unwrap();
        assert!(
            !json.contains("image_manifest"),
            "absent manifest must not appear on the wire"
        );
        let restored: RigHandeyeExport = serde_json::from_str(&json).unwrap();
        assert!(restored.diagnostics.image_manifest.is_none());
    }

    #[test]
    fn export_image_manifest_roundtrip_with_tiled_roi() {
        // A tiled six-camera rig writes a single 4320×540 PNG per pose
        // and references each of its six 720×540 camera tiles via ROI;
        // mirror that shape in the test to lock the wire format.
        //
        // Note: per the `image_manifest` coordinate convention, residual
        // pixel coords are *ROI-local* — the ROI is a render-time crop
        // hint only. This test pins the wire format; the convention
        // itself is exercised by the viewer (see apps/studio/src/components).
        use vision_calibration_core::{FrameRef, PixelRect};

        let output = make_dummy_output();
        let config = RigHandeyeConfig::default();
        let dummy_view = RigView::new(
            RigViewObs::new(vec![Some(
                CorrespondenceView::new(
                    vec![Pt3::new(0.0, 0.0, 0.0); 4],
                    vec![Pt2::new(0.0, 0.0); 4],
                )
                .unwrap(),
            )]),
            RobotPoseMeta::new(Iso3::identity()),
        );
        let dummy_input = RigDataset::new(vec![dummy_view], 1).unwrap();
        let mut export = RigHandeyeProblem::export(&dummy_input, &output, &config).unwrap();
        let frames: Vec<FrameRef> = (0..6)
            .map(|cam| {
                let mut roi = PixelRect::default();
                roi.x = (cam as u32) * 720;
                roi.w = 720;
                roi.h = 540;
                let mut frame = FrameRef::default();
                frame.view = 0;
                frame.camera = cam;
                frame.path = std::path::PathBuf::from("target_0.png");
                frame.roi = Some(roi);
                frame
            })
            .collect();
        let mut manifest = vision_calibration_core::ImageManifest::default();
        manifest.root = std::path::PathBuf::from(".");
        manifest.frames = frames;
        export.diagnostics.image_manifest = Some(manifest);

        let json = serde_json::to_string(&export).unwrap();
        let restored: RigHandeyeExport = serde_json::from_str(&json).unwrap();
        let manifest = restored
            .diagnostics
            .image_manifest
            .expect("manifest survives roundtrip");
        assert_eq!(manifest.frames.len(), 6);
        assert_eq!(manifest.frames[0].camera, 0);
        assert_eq!(manifest.frames[5].roi.unwrap().x, 5 * 720);
    }
}
