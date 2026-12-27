//! The rig stages every rig problem type opens with: each camera's
//! intrinsics on its own views (initialize, then refine), then the rig
//! extrinsics (initialize, then the rig bundle adjustment).
//!
//! A problem type opts in by implementing [`RigStages`]; its `step_*`
//! functions delegate here and keep their own documentation, state beyond
//! [`RigStagesState`] and the later stages.

use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    BlurShift, CameraParams, DistortionParams, FxFyCxCy, Iso3, NoMeta, Real, RigDataset,
    ScheimpflugParams, SensorKind, TargetCover, View,
};
use vision_calibration_linear::extrinsics::{
    estimate_extrinsics_from_cam_target_poses, estimate_extrinsics_from_cam_target_poses_robust,
};
use vision_calibration_optim::{
    BackendSolveOptions, PlanarIntrinsicsEstimate, PlanarIntrinsicsParams,
    PlanarIntrinsicsSolveOptions, RigExtrinsicsEstimate, RigExtrinsicsParams,
    RigExtrinsicsSolveOptions, RobustLoss, SolveTermination, optimize_planar_intrinsics_deferred,
    optimize_rig_extrinsics,
};

use super::per_camera::solve_cameras;
use super::tilted::{recover_tilted_cameras, solve_tilted_camera};
use super::{
    bootstrap_rig_intrinsics, camera_views, check_camera_models, guard_percam_reproj_errors,
    rig_ba_fix, views_to_planar_dataset, without_meta,
};
use crate::Error;
use crate::common::config::{
    CameraConfig, IntrinsicsInitConfig, IntrinsicsOptimizeConfig, PoseAveraging, RigConfig,
    SolverConfig, TargetConfig,
};
use crate::common::{
    IntrinsicsInitOptions, IntrinsicsOptimizeOptions, RigInitOptions, RigOptimizeOptions,
};
use crate::planar_family::{Provenance, camera_solve_opts, optimize_camera};
use crate::session::{CalibrationSession, ProblemType};

// ─────────────────────────────────────────────────────────────────────────────
// Manual seeds and step results
// ─────────────────────────────────────────────────────────────────────────────

/// Manual seeds for the **per-camera intrinsics stage** of a rig
/// calibration.
///
/// All fields are `Option<T>`. When `per_cam_intrinsics` is `Some`, Zhang's
/// auto-fit is skipped for *every* camera; per-camera target poses are then
/// recovered from per-camera homographies using the seeded intrinsics. When
/// `None`, each camera is auto-initialized.
///
/// When intrinsics are seeded but distortion is not, distortion starts at
/// zero; when intrinsics are auto-initialized, the fitted distortion is used
/// unless distortion is seeded. Each distortion seed is a value in its
/// camera's own distortion model: its kind must equal that camera's
/// configured distortion kind (a typed error otherwise) and it is used as
/// given.
///
/// `per_cam_sensors` seeds the tilt of each camera with a Scheimpflug
/// sensor (a seeded tilt skips the tilt sweep of the linear stage); a camera
/// with an untilted sensor takes only a zero tilt.
///
/// Per-camera vectors must have one entry per camera.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigIntrinsicsManualInit {
    /// Per-camera intrinsics seeds. `None` runs Zhang's method per camera.
    pub per_cam_intrinsics: Option<Vec<FxFyCxCy<Real>>>,
    /// Per-camera distortion seeds, each of the kind its camera's model names.
    pub per_cam_distortion: Option<Vec<DistortionParams>>,
    /// Per-camera sensor tilt seeds (Scheimpflug cameras; zero for the
    /// others).
    #[serde(default)]
    pub per_cam_sensors: Option<Vec<ScheimpflugParams>>,
}

impl RigIntrinsicsManualInit {
    /// Construct an unseeded [`RigIntrinsicsManualInit`] (auto-initializes every camera).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Manual seeds for the **rig extrinsics stage**.
///
/// The camera-from-rig and rig-from-target poses are geometrically coupled,
/// so they are seeded together as [`RigPoses`] or not at all.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigManualInit {
    /// The seeded poses. `None` runs the linear extrinsics fit.
    pub poses: Option<RigPoses>,
}

impl RigManualInit {
    /// Construct an unseeded [`RigManualInit`] (runs linear extrinsics initialization).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Seeded rig poses: one `T_C_R` per camera and one `T_R_T` per view.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigPoses {
    /// Per-camera `T_C_R` (camera-from-rig); one per camera.
    pub cam_se3_rig: Vec<Iso3>,
    /// Per-view `T_R_T` (rig-from-target); one per view.
    pub rig_se3_target: Vec<Iso3>,
}

impl RigPoses {
    /// Seed the rig with `cam_se3_rig` (one pose per camera) and
    /// `rig_se3_target` (one pose per view).
    pub fn new(cam_se3_rig: Vec<Iso3>, rig_se3_target: Vec<Iso3>) -> Self {
        Self {
            cam_se3_rig,
            rig_se3_target,
        }
    }
}

/// The seeds of a seeded run of the rig stages: every camera's, and the
/// mounts when the device seed has them, in the input's camera order and in
/// the frame of the configured reference camera.
#[derive(Debug, Clone)]
pub(crate) struct RigSeed {
    /// The per-camera intrinsics stage's seed.
    pub intrinsics: RigIntrinsicsManualInit,
    /// `cam_se3_rig` per camera, the reference camera's the identity;
    /// `None` runs the linear extrinsics fit.
    pub cam_se3_rig: Option<Vec<Iso3>>,
}

/// The rig stage's seed of a seeded run: `seed`'s mounts with each view
/// anchored on its first camera with a target pose of the refined intrinsics
/// stage (the session's state). Unseeded without a seed or without mounts.
///
/// # Errors
///
/// [`Error::NotAvailable`] when the intrinsics stage has not run;
/// [`Error::InvalidInput`] when a view has no target pose in any camera.
pub(crate) fn seeded_rig_init<P: RigStages>(
    session: &CalibrationSession<P>,
    seed: Option<&RigSeed>,
) -> Result<RigManualInit, Error> {
    let Some(mounts) = seed.and_then(|seed| seed.cam_se3_rig.as_ref()) else {
        return Ok(RigManualInit::default());
    };
    let cam_se3_target = P::stages(&session.state)
        .cam_se3_target
        .as_ref()
        .ok_or_else(|| Error::not_available("per-camera target poses"))?;
    crate::device_seed::anchor_views(mounts.clone(), cam_se3_target)
        .map_err(|err| Error::invalid_input(format!("rig seed: {err}")))
}

/// Typed return value of the per-camera intrinsics initialization of a rig
/// (`step_intrinsics_init_all`, `step_intrinsics_init_all_with_seed`).
///
/// The inner `Option<Iso3>` in `cam_se3_target` reflects real
/// per-(view, camera) detection coverage — a camera may not have observed the
/// target in a given view.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigIntrinsicsInitResult {
    /// Per-camera initial parameters, each in its camera's model.
    pub cameras: Vec<CameraParams>,
    /// Per-camera target poses: `[view][cam] -> Option<Iso3>` (`cam_se3_target`).
    /// Inner `None` marks views where that camera did not observe the target.
    pub cam_se3_target: Vec<Vec<Option<Iso3>>>,
}

/// Typed return value of the per-camera intrinsics refinement of a rig
/// (`step_intrinsics_optimize_all`): each camera solved on its own views.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigIntrinsicsOptimizeResult {
    /// Per-camera refined parameters, each in its camera's model.
    pub cameras: Vec<CameraParams>,
    /// Per-camera target poses refined alongside the intrinsics:
    /// `[view][cam] -> Option<Iso3>` (`cam_se3_target`), `None` where the
    /// camera did not observe the target. This is what the unseeded rig
    /// init consumes; a seeded rig init (e.g. from
    /// [`crate::device_seed::rig_layout_seed`]) should anchor on these, not
    /// on the coarser init-time poses.
    pub cam_se3_target: Vec<Vec<Option<Iso3>>>,
    /// Per-camera mean reprojection error in pixels.
    pub per_cam_reproj_errors: Vec<f64>,
    /// Per camera, why its solver stopped; `None` when that is unknown.
    #[serde(default)]
    pub per_cam_terminations: Vec<Option<SolveTermination>>,
    /// Each camera's blur shift from its own views, when the config models
    /// one; `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shifts: Option<Vec<BlurShift>>,
}

/// Typed return value of the rig extrinsics initialization (`step_rig_init`,
/// `step_rig_init_with_seed`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigInitResult {
    /// Initial per-camera `T_C_R` — camera-from-rig (reference camera is identity).
    pub initial_cam_se3_rig: Vec<Iso3>,
    /// Initial per-view `T_R_T` — rig-from-target.
    pub initial_rig_se3_target: Vec<Iso3>,
}

/// Typed return value of the rig bundle adjustment (`step_rig_optimize`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigOptimizeResult {
    /// Per-camera parameters after the rig bundle adjustment, each in its
    /// camera's model.
    pub cameras: Vec<CameraParams>,
    /// Optimized per-camera `T_C_R` — camera-from-rig.
    pub cam_se3_rig: Vec<Iso3>,
    /// Optimized per-view `T_R_T` — rig-from-target.
    pub rig_se3_target: Vec<Iso3>,
    /// Mean reprojection error in pixels across the whole rig.
    pub mean_reproj_error: f64,
    /// Per-camera mean reprojection error in pixels.
    pub per_cam_reproj_errors: Vec<f64>,
    /// Final cost reported by the non-linear solver.
    pub final_cost: f64,
    /// Number of solver iterations executed.
    pub iterations: usize,
    /// Why the solver stopped; `None` when that is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination: Option<SolveTermination>,
    /// The target's cover after the bundle adjustment (its thickness
    /// estimated when the config says so); `None` without a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Each camera's blur shift after the bundle adjustment, when the config
    /// models one; `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shifts: Option<Vec<BlurShift>>,
}

impl RigOptimizeResult {
    /// The step result of a rig bundle adjustment.
    pub(crate) fn from_estimate(estimate: &RigExtrinsicsEstimate) -> Self {
        Self {
            cameras: estimate.params.cameras.clone(),
            cam_se3_rig: estimate.params.cam_se3_rig.clone(),
            rig_se3_target: estimate.params.rig_se3_target.clone(),
            mean_reproj_error: estimate.mean_reproj_error,
            per_cam_reproj_errors: estimate.per_cam_reproj_errors.clone(),
            final_cost: estimate.report.final_cost,
            iterations: estimate.report.num_iters,
            termination: estimate.report.termination,
            target_cover: estimate.params.target_cover,
            blur_shifts: estimate.params.blur_shifts.clone(),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Problem types with rig stages
// ─────────────────────────────────────────────────────────────────────────────

/// The session state of the rig stages, embedded (flattened) in the state of
/// each rig problem type.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct RigStagesState {
    /// Per-camera parameters, each in its camera's model.
    pub cameras: Option<Vec<CameraParams>>,
    /// Per-camera target poses: `[view][cam] -> Option<Iso3>`.
    /// `cam_se3_target` (T_C_T) for each camera in each view.
    pub cam_se3_target: Option<Vec<Vec<Option<Iso3>>>>,
    /// Per-camera mean reprojection error from intrinsics calibration.
    pub per_cam_reproj_errors: Option<Vec<f64>>,
    /// True when the current per-camera intrinsics came from full auto-init.
    #[serde(default)]
    pub per_cam_intrinsics_auto: bool,
    /// Initial camera-from-rig transforms: `cam_se3_rig` (T_C_R) per camera.
    /// Reference camera has identity.
    pub initial_cam_se3_rig: Option<Vec<Iso3>>,
    /// Initial rig-from-target poses: `rig_se3_target` (T_R_T) per view.
    pub initial_rig_se3_target: Option<Vec<Iso3>>,
    /// Mean reprojection error after rig BA.
    pub rig_ba_reproj_error: Option<f64>,
    /// Mean reprojection error after rig BA, per camera.
    pub rig_ba_per_cam_reproj_errors: Option<Vec<f64>>,
    /// The target's cover after the rig BA; `None` without a cover or
    /// before the rig BA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig_ba_target_cover: Option<TargetCover>,
    /// Each camera's blur shift from its own views; `None` without a blur
    /// shift or before the per-camera stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shifts: Option<Vec<BlurShift>>,
    /// Each camera's blur shift after the rig BA; `None` without a blur
    /// shift or before the rig BA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig_ba_blur_shifts: Option<Vec<BlurShift>>,
}

impl RigStagesState {
    /// Check if per-camera intrinsics have been computed.
    pub fn has_per_cam_intrinsics(&self) -> bool {
        self.cameras.is_some()
    }

    /// Check if rig initialization has been run.
    pub fn has_rig_init(&self) -> bool {
        self.initial_cam_se3_rig.is_some() && self.initial_rig_se3_target.is_some()
    }
}

/// A problem type whose pipeline opens with the rig stages: its input is a
/// rig dataset, its config names each camera's model and the stage
/// settings, and its state embeds a [`RigStagesState`].
pub(crate) trait RigStages: ProblemType {
    /// The per-view metadata of the input rig dataset.
    type Meta;

    /// The input as a rig dataset.
    fn dataset(input: &Self::Input) -> &RigDataset<Self::Meta>;
    /// The configuration of camera `index`.
    fn camera_for(config: &Self::Config, index: usize) -> CameraConfig;
    /// The per-camera linear-initialization settings.
    fn intrinsics_init_config(config: &Self::Config) -> &IntrinsicsInitConfig;
    /// The per-camera refinement settings.
    fn intrinsics_optimize_config(config: &Self::Config) -> &IntrinsicsOptimizeConfig;
    /// The rig stage settings.
    fn rig_config(config: &Self::Config) -> &RigConfig;
    /// The solver engine settings.
    fn solver_config(config: &Self::Config) -> &SolverConfig;
    /// The target beyond its points (a cover); the plain target unless the
    /// problem's config has a `target` group.
    fn target_config(_config: &Self::Config) -> &TargetConfig {
        &PLAIN_TARGET
    }
    /// The rig stages' state.
    fn stages(state: &Self::State) -> &RigStagesState;
    /// The rig stages' state, mutably.
    fn stages_mut(state: &mut Self::State) -> &mut RigStagesState;
}

/// The target of a problem whose config has no `target` group.
static PLAIN_TARGET: TargetConfig = TargetConfig {
    cover: None,
    blur_shift: None,
};

// ─────────────────────────────────────────────────────────────────────────────
// Stages
// ─────────────────────────────────────────────────────────────────────────────

/// Initialize every camera from its seeds or its own views
/// ([`bootstrap_rig_intrinsics`]), each in its model.
///
/// # Errors
///
/// Those of [`bootstrap_rig_intrinsics`], after the session's validation.
pub(crate) fn init_intrinsics<P: RigStages>(
    session: &mut CalibrationSession<P>,
    manual: RigIntrinsicsManualInit,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<RigIntrinsicsInitResult, Error> {
    session.validate()?;
    let input = P::dataset(session.require_input()?);
    let opts = opts.unwrap_or_default();
    let config = &session.config;
    let num_cameras = input.num_cameras;
    let camera_configs: Vec<CameraConfig> =
        (0..num_cameras).map(|i| P::camera_for(config, i)).collect();

    let bootstrap = match bootstrap_rig_intrinsics(
        &camera_configs,
        input.num_views(),
        |cam_idx| camera_views(input, cam_idx),
        manual,
        P::intrinsics_init_config(config),
        opts.iterations,
    ) {
        Ok(b) => b,
        Err(e) => {
            session.log_failure("intrinsics_init_all", e.to_string());
            return Err(e);
        }
    };

    let stages = P::stages_mut(&mut session.state);
    stages.cameras = Some(bootstrap.cameras.clone());
    stages.cam_se3_target = Some(bootstrap.cam_se3_target.clone());
    stages.per_cam_intrinsics_auto = bootstrap.provenance.all_auto();

    session.log_success_with_notes(
        "intrinsics_init_all",
        format!(
            "initialized {num_cameras} cameras {}",
            bootstrap.provenance.source()
        ),
    );

    Ok(RigIntrinsicsInitResult {
        cameras: bootstrap.cameras,
        cam_se3_target: bootstrap.cam_se3_target,
    })
}

/// Refine each camera on its own views, in its model, holding its `fix`
/// lists, with every pose free: [`optimize_camera`], or after a full
/// auto-init [`solve_tilted_camera`] and [`recover_tilted_cameras`] for the
/// tilted cameras. The cameras are solved in parallel, with the outcome of a
/// loop over them ([`solve_cameras`]).
///
/// # Errors
///
/// - The intrinsics stage was not initialized, or the camera models changed
///   since.
/// - A camera's solve fails or diverges ([`guard_percam_reproj_errors`]).
pub(crate) fn optimize_intrinsics<P: RigStages>(
    session: &mut CalibrationSession<P>,
    opts: Option<IntrinsicsOptimizeOptions>,
) -> Result<RigIntrinsicsOptimizeResult, Error> {
    session.validate()?;
    let input = P::dataset(session.require_input()?);
    let stages = P::stages(&session.state);
    if !stages.has_per_cam_intrinsics() {
        return Err(Error::not_available(
            "per-camera intrinsics (call step_intrinsics_init_all first)",
        ));
    }

    let opts = opts.unwrap_or_default();
    let config = &session.config;
    let solver = P::solver_config(config);
    let reprojection_loss = P::intrinsics_optimize_config(config).reprojection_loss;
    let target_cover = P::target_config(config).initial_cover();

    let cameras = stages
        .cameras
        .clone()
        .ok_or_else(|| Error::not_available("per-camera intrinsics"))?;
    check_camera_models(&cameras, |i| P::camera_for(config, i).model)?;
    let mut cam_se3_target = stages
        .cam_se3_target
        .clone()
        .ok_or_else(|| Error::not_available("per-camera target poses"))?;
    // A tilted camera's own staged solve can settle in a wrong tilt /
    // principal-point basin when nothing was seeded; seeds anchor it.
    let recover_tilted = stages.per_cam_intrinsics_auto;

    let backend_opts =
        solver.step_backend_options(session.control(), opts.max_iters, opts.verbosity);

    let intrinsics_init = P::intrinsics_init_config(config);
    let camera_configs: Vec<CameraConfig> = (0..input.num_cameras)
        .map(|i| P::camera_for(config, i))
        .collect();
    let views: Vec<_> = (0..input.num_cameras)
        .map(|cam_idx| camera_views(input, cam_idx))
        .collect();

    let solved = solve_cameras(input.num_cameras, &backend_opts, |cam_idx, backend_opts| {
        let camera_config = &camera_configs[cam_idx];
        let (planar_dataset, valid_indices) =
            views_to_planar_dataset(&views[cam_idx]).map_err(|e| {
                Error::numerical(format!("camera {cam_idx} has insufficient views: {e}"))
            })?;

        let initial_poses: Vec<Iso3> = valid_indices
            .iter()
            .map(|&global_idx| {
                cam_se3_target[global_idx][cam_idx]
                    .ok_or_else(|| Error::not_available("initial pose for camera view"))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        // A cover is held at its stated or initial thickness: one camera's
        // views do not determine it.
        let initial_params = PlanarIntrinsicsParams::new(cameras[cam_idx].clone(), initial_poses)
            .map_err(|e| {
                Error::numerical(format!("failed to build params for camera {cam_idx}: {e}"))
            })?
            .with_target_cover(target_cover);

        let (result, tilted) =
            if recover_tilted && camera_config.model.sensor == SensorKind::Scheimpflug {
                solve_tilted_camera(
                    cam_idx,
                    &planar_dataset,
                    &valid_indices,
                    &initial_params,
                    camera_config,
                    reprojection_loss,
                    intrinsics_init,
                    backend_opts,
                )?
            } else {
                let result = optimize_camera(
                    cam_idx,
                    &planar_dataset,
                    &initial_params,
                    camera_config,
                    reprojection_loss,
                    backend_opts,
                )?;
                (result, None)
            };
        Ok((result, valid_indices, tilted))
    })?;

    let mut optimized_cameras = Vec::with_capacity(input.num_cameras);
    let mut per_cam_reproj_errors = Vec::with_capacity(input.num_cameras);
    let mut per_cam_terminations = Vec::with_capacity(input.num_cameras);
    let mut tilted_cameras = Vec::new();
    for (cam_idx, (result, valid_indices, tilted)) in solved.into_iter().enumerate() {
        for (local_idx, &global_idx) in valid_indices.iter().enumerate() {
            cam_se3_target[global_idx][cam_idx] = Some(result.params.cam_se3_target[local_idx]);
        }
        optimized_cameras.push(result.params.camera);
        per_cam_reproj_errors.push(result.mean_reproj_error);
        per_cam_terminations.push(result.report.termination);
        tilted_cameras.extend(tilted);
    }

    recover_tilted_cameras(
        &tilted_cameras,
        &mut optimized_cameras,
        &mut per_cam_reproj_errors,
        &mut per_cam_terminations,
        &mut cam_se3_target,
        backend_opts.clone(),
        P::rig_config(config).reference_camera_idx,
    )?;

    // Fail fast on any diverged camera before its garbage intrinsics poison
    // the linear rig init and the joint bundle adjustments.
    guard_percam_reproj_errors(&per_cam_reproj_errors)?;

    // With a blur shift, each camera's last solve adds its shift, from the
    // converged camera and poses of the solves above.
    let blur_shifts = match P::target_config(config).blur_shift {
        Some(_) => {
            let solved =
                solve_cameras(input.num_cameras, &backend_opts, |cam_idx, backend_opts| {
                    refine_camera_blur_shift(
                        cam_idx,
                        &views[cam_idx],
                        &optimized_cameras[cam_idx],
                        &cam_se3_target,
                        &camera_configs[cam_idx],
                        reprojection_loss,
                        target_cover,
                        backend_opts,
                    )
                })?;
            let mut shifts = Vec::with_capacity(input.num_cameras);
            for (cam_idx, (result, valid_indices, shift)) in solved.into_iter().enumerate() {
                for (local_idx, &global_idx) in valid_indices.iter().enumerate() {
                    cam_se3_target[global_idx][cam_idx] =
                        Some(result.params.cam_se3_target[local_idx]);
                }
                optimized_cameras[cam_idx] = result.params.camera;
                per_cam_reproj_errors[cam_idx] = result.mean_reproj_error;
                shifts.push(shift);
            }
            Some(shifts)
        }
        None => None,
    };

    let stages = P::stages_mut(&mut session.state);
    stages.cameras = Some(optimized_cameras.clone());
    stages.cam_se3_target = Some(cam_se3_target.clone());
    stages.per_cam_reproj_errors = Some(per_cam_reproj_errors.clone());
    stages.blur_shifts = blur_shifts.clone();

    let avg_error: f64 =
        per_cam_reproj_errors.iter().sum::<f64>() / per_cam_reproj_errors.len() as f64;
    session.log_success_with_notes(
        "intrinsics_optimize_all",
        format!("avg_reproj_err={avg_error:.3}px"),
    );

    Ok(RigIntrinsicsOptimizeResult {
        cameras: optimized_cameras,
        per_cam_reproj_errors,
        per_cam_terminations,
        cam_se3_target,
        blur_shifts,
    })
}

/// Camera `cam_idx`'s blur shift: a joint solve of the camera, its poses
/// and the shift on its own `views`, from the camera and poses of its solve
/// without the shift and a zero shift. Returns the estimate (without a
/// covariance), the rig's index of each of its views, and the shift.
///
/// # Errors
///
/// [`Error::Numerical`] naming the camera when the solve fails.
#[allow(clippy::too_many_arguments)] // one camera's state and its solve settings
fn refine_camera_blur_shift(
    cam_idx: usize,
    views: &[Option<View<NoMeta>>],
    camera: &CameraParams,
    cam_se3_target: &[Vec<Option<Iso3>>],
    camera_config: &CameraConfig,
    reprojection_loss: RobustLoss,
    target_cover: Option<TargetCover>,
    backend_opts: BackendSolveOptions,
) -> Result<(PlanarIntrinsicsEstimate, Vec<usize>, BlurShift), Error> {
    let (dataset, valid_indices) = views_to_planar_dataset(views)
        .map_err(|e| Error::numerical(format!("camera {cam_idx} has insufficient views: {e}")))?;
    let poses = valid_indices
        .iter()
        .map(|&global_idx| {
            cam_se3_target[global_idx][cam_idx]
                .ok_or_else(|| Error::not_available("pose for camera view"))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let initial = PlanarIntrinsicsParams::new(camera.clone(), poses)
        .map_err(|e| Error::numerical(format!("camera {cam_idx}: {e}")))?
        .with_target_cover(target_cover)
        .with_blur_shift(Some(BlurShift::ZERO));
    let opts = PlanarIntrinsicsSolveOptions {
        estimate_blur_shift: true,
        ..camera_solve_opts(camera_config, reprojection_loss)
    };
    let result = optimize_planar_intrinsics_deferred(&dataset, &initial, opts, backend_opts)
        .map_err(|e| Error::optim(format_args!("camera {cam_idx} blur shift"), e))?
        .without_uncertainty();
    let shift = result
        .params
        .blur_shift
        .ok_or_else(|| Error::numerical(format!("camera {cam_idx}: the solve lost its shift")))?;
    Ok((result, valid_indices, shift))
}

/// Initialize the rig extrinsics from the seeds, or by the linear fit of
/// the per-camera target poses with the reference camera as the rig frame,
/// averaged as `opts.pose_averaging`, else `rig.pose_averaging`, says.
///
/// # Errors
///
/// - The `pose_averaging` override is invalid.
/// - The intrinsics stage was not run.
/// - The seeds break the coupling rule (one of `cam_se3_rig`,
///   `rig_se3_target` without the other) or their lengths differ from the
///   camera or view count.
/// - The linear fit fails.
pub(crate) fn init_rig<P: RigStages>(
    session: &mut CalibrationSession<P>,
    manual: RigManualInit,
    opts: Option<RigInitOptions>,
) -> Result<RigInitResult, Error> {
    let RigInitOptions { pose_averaging } = opts.unwrap_or_default();
    if let Some(averaging) = &pose_averaging {
        averaging.validate("RigInitOptions.pose_averaging")?;
    }
    session.validate()?;
    let input = P::dataset(session.require_input()?);
    if !P::stages(&session.state).has_per_cam_intrinsics() {
        return Err(Error::not_available(
            "per-camera intrinsics (call step_intrinsics_optimize_all first)",
        ));
    }

    let num_views = input.num_views();
    let num_cameras = input.num_cameras;
    let rig = P::rig_config(&session.config);
    let reference_camera_idx = rig.reference_camera_idx;
    let pose_averaging = pose_averaging.unwrap_or(rig.pose_averaging);

    let mut provenance = Provenance::default();
    let seeded = match manual.poses {
        Some(RigPoses {
            cam_se3_rig,
            rig_se3_target,
        }) => {
            if cam_se3_rig.len() != num_cameras {
                Err(format!(
                    "manual cam_se3_rig length ({}) does not match num_cameras ({num_cameras})",
                    cam_se3_rig.len()
                ))
            } else if rig_se3_target.len() != num_views {
                Err(format!(
                    "manual rig_se3_target length ({}) does not match num_views ({num_views})",
                    rig_se3_target.len()
                ))
            } else {
                Ok(Some((cam_se3_rig, rig_se3_target)))
            }
        }
        None => Ok(None),
    };
    let seeded = match seeded {
        Ok(seeded) => seeded,
        Err(msg) => {
            session.log_failure("rig_init", msg.clone());
            return Err(Error::invalid_input(msg));
        }
    };
    provenance.note("cam_se3_rig", seeded.is_some());
    provenance.note("rig_se3_target", seeded.is_some());
    let fitted = seeded.is_none();

    let (cam_se3_rig, rig_se3_target) = match seeded {
        Some(seeded) => seeded,
        None => {
            let cam_se3_target = P::stages(&session.state)
                .cam_se3_target
                .as_ref()
                .ok_or_else(|| Error::not_available("per-camera target poses"))?;
            let extrinsic_result = match pose_averaging {
                PoseAveraging::Mean => {
                    estimate_extrinsics_from_cam_target_poses(cam_se3_target, reference_camera_idx)
                }
                PoseAveraging::Robust(options) => estimate_extrinsics_from_cam_target_poses_robust(
                    cam_se3_target,
                    reference_camera_idx,
                    &options,
                ),
            }
            .map_err(|e| Error::numerical(format!("rig extrinsics initialization failed: {e}")))?;
            (
                extrinsic_result.cam_se3_rig,
                extrinsic_result.rig_se3_target,
            )
        }
    };

    // The plain mean keeps the note it always had; a robust fit says so.
    let robust = if fitted && !pose_averaging.is_mean() {
        ", robust pose averaging"
    } else {
        ""
    };
    let stages = P::stages_mut(&mut session.state);
    stages.initial_cam_se3_rig = Some(cam_se3_rig.clone());
    stages.initial_rig_se3_target = Some(rig_se3_target.clone());

    session.log_success_with_notes(
        "rig_init",
        format!(
            "ref_cam={reference_camera_idx}, {num_views} views {}{robust}",
            provenance.source()
        ),
    );

    Ok(RigInitResult {
        initial_cam_se3_rig: cam_se3_rig,
        initial_rig_se3_target: rig_se3_target,
    })
}

/// The rig bundle adjustment from the initial rig: per-camera extrinsics
/// and per-view rig poses, and the cameras as `rig.refine_intrinsics` /
/// `rig.refine_sensor` say. The reference camera alone removes the rig's
/// 6-DOF gauge; no rig-from-target pose is fixed.
///
/// Records the mean and per-camera reprojection errors in the stage state;
/// the caller stores the estimate and logs [`rig_ba_notes`].
///
/// # Errors
///
/// - The rig was not initialized, or the camera models changed since.
/// - The solve fails.
pub(crate) fn optimize_rig<P: RigStages>(
    session: &mut CalibrationSession<P>,
    opts: Option<RigOptimizeOptions>,
) -> Result<RigExtrinsicsEstimate, Error> {
    session.validate()?;
    let input = P::dataset(session.require_input()?);
    let stages = P::stages(&session.state);
    if !stages.has_rig_init() {
        return Err(Error::not_available(
            "rig initialization (call step_rig_init first)",
        ));
    }

    let opts = opts.unwrap_or_default();
    let config = &session.config;
    let rig = P::rig_config(config);
    let solver = P::solver_config(config);

    let cameras = stages
        .cameras
        .clone()
        .ok_or_else(|| Error::not_available("per-camera intrinsics"))?;
    check_camera_models(&cameras, |i| P::camera_for(config, i).model)?;
    let cam_se3_rig = stages
        .initial_cam_se3_rig
        .as_ref()
        .ok_or_else(|| Error::not_available("initial cam_se3_rig"))?;
    let rig_se3_target = stages
        .initial_rig_se3_target
        .clone()
        .ok_or_else(|| Error::not_available("initial rig_se3_target"))?;

    let num_cameras = input.num_cameras;
    let fix = (0..num_cameras)
        .map(|i| {
            rig_ba_fix(
                &P::camera_for(config, i),
                rig.refine_intrinsics,
                rig.refine_sensor,
            )
        })
        .collect();
    let fix_extrinsics: Vec<bool> = (0..num_cameras)
        .map(|i| i == rig.reference_camera_idx)
        .collect();

    let target = P::target_config(config);
    let blur_shifts = match target.blur_shift {
        Some(_) => Some(stages.blur_shifts.clone().ok_or_else(|| {
            Error::not_available(
                "per-camera blur shifts (call step_intrinsics_optimize_all with the blur shift \
                 configured)",
            )
        })?),
        None => None,
    };
    let initial = RigExtrinsicsParams::new(cameras, cam_se3_rig.clone(), rig_se3_target)
        .with_target_cover(target.initial_cover())
        .with_blur_shifts(blur_shifts);
    let solve_opts = RigExtrinsicsSolveOptions {
        robust_loss: rig.reprojection_loss,
        fix,
        fix_extrinsics,
        // The reference-camera fix removes the full 6-DOF rig gauge on its
        // own; pinning a rig-from-target pose as well is redundant and
        // slightly worsens the fit (`docs/notes/rig-extrinsics.md` §Gauge).
        fix_rig_poses: Vec::new(),
        estimate_cover_thickness: target.estimates_cover_thickness(),
        // The shifts move with the cameras: refined when the bundle
        // adjustment refines the intrinsics (the shift at the mean blur is a
        // principal-point shift), held at the per-camera estimates otherwise.
        estimate_blur_shift: target.blur_shift.is_some() && rig.refine_intrinsics,
    };
    let backend_opts =
        solver.step_backend_options(session.control(), opts.max_iters, opts.verbosity);
    let dataset = without_meta(input)?;
    let output = match optimize_rig_extrinsics(dataset, initial, solve_opts, backend_opts) {
        Ok(r) => r,
        Err(e) => {
            session.log_failure("rig_optimize", e.to_string());
            return Err(Error::from(e));
        }
    };

    let stages = P::stages_mut(&mut session.state);
    stages.rig_ba_reproj_error = Some(output.mean_reproj_error);
    stages.rig_ba_per_cam_reproj_errors = Some(output.per_cam_reproj_errors.clone());
    stages.rig_ba_target_cover = output.params.target_cover;
    stages.rig_ba_blur_shifts = output.params.blur_shifts.clone();
    Ok(output)
}

/// The log note of the rig bundle adjustment.
pub(crate) fn rig_ba_notes(output: &RigExtrinsicsEstimate) -> String {
    let cover = output
        .params
        .target_cover
        .map(|c| format!(", cover_thickness={:.4}mm", c.thickness_m() * 1e3))
        .unwrap_or_default();
    format!(
        "final_cost={:.2e}, mean_reproj_err={:.3}px{cover}",
        output.report.final_cost, output.mean_reproj_error
    )
}
