//! Step functions for single laserline device calibration.

use crate::Error;
use serde::{Deserialize, Serialize};
use vision_calibration_core::LaserPlane;
use vision_calibration_core::{
    CameraModel, CameraParams, DistortionParams, FxFyCxCy, Iso3, Real, ScheimpflugParams,
    SensorKind, SensorParams, TargetCover,
};
use vision_calibration_linear::laserline::PlaneFitView;
use vision_calibration_optim::{
    LaserlineParams, LaserlineStats, PlanarIntrinsicsParams, RobustLoss, SolveTermination,
    compute_laserline_stats, optimize_laserline,
};

use crate::planar_family::{
    CameraSeed, Provenance, bootstrap_camera, check_camera_model, check_camera_seed,
    fit_laser_plane, optimize_camera, planar_dataset_of,
};
use crate::session::CalibrationSession;

use super::problem::{LaserlineDeviceEstimate, LaserlineDeviceProblem};

// ─────────────────────────────────────────────────────────────────────────────
// Step Options
// ─────────────────────────────────────────────────────────────────────────────

/// Options for the initialization step.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct DeviceInitOptions {
    /// Override the number of iterations for iterative intrinsics estimation.
    pub iterations: Option<usize>,
}

impl DeviceInitOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Manual initialization seeds for laserline device calibration.
///
/// All fields are `Option<T>`:
/// - `None` means *auto-initialize this group* (same path as plain `step_init`).
/// - `Some(value)` means *use this value*; do not auto-initialize.
///
/// The camera model is `session.config.camera.model`; the seeds are values in
/// it. Partial-seed semantics:
/// - `intrinsics: Some` skips Zhang's method (and, for a Scheimpflug sensor,
///   the linear tilt sweep). Distortion starts at zero unless also seeded;
///   poses recover from per-view homographies using the manual intrinsics.
/// - `distortion` seeds the camera's distortion; its kind must equal the
///   configured distortion kind (a typed error otherwise) and it is used as
///   given.
/// - `sensor` seeds the tilt of a Scheimpflug camera; a seeded tilt replaces
///   the linear tilt sweep. An untilted camera takes only a zero tilt (a
///   non-zero one is a typed error).
/// - `laser_plane: Some` skips the linear plane fit. Note that `initial_plane_rmse` is
///   recorded as `None` in this case (no fit RMSE is meaningful for a manual seed).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DeviceManualInit {
    /// Manual intrinsics seed.
    pub intrinsics: Option<FxFyCxCy<Real>>,
    /// Manual distortion seed, of the kind `camera.model.distortion` names.
    pub distortion: Option<DistortionParams>,
    /// Manual sensor tilt seed (Scheimpflug camera; zero otherwise).
    pub sensor: Option<ScheimpflugParams>,
    /// Manual per-view poses (`cam_se3_target`).
    pub cam_se3_target: Option<Vec<Iso3>>,
    /// Manual laser plane seed (camera-frame `(n̂, d)`).
    pub laser_plane: Option<LaserPlane>,
}

impl DeviceManualInit {
    /// Construct an unseeded [`DeviceManualInit`] (every group auto-initialized).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Options for the optimization step.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct DeviceOptimizeOptions {
    /// Override the maximum number of iterations.
    pub max_iters: Option<usize>,
    /// Override verbosity level.
    pub verbosity: Option<usize>,
}

impl DeviceOptimizeOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Step Results
// ─────────────────────────────────────────────────────────────────────────────

/// Typed return value of [`step_init`] / [`step_init_with_seed`].
///
/// Carries the seeded-or-fitted initial estimates. The same values are also
/// written into `session.state`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DeviceInitResult {
    /// Initial camera, in the configured model.
    pub camera: CameraParams,
    /// Initial per-view target poses (`cam_se3_target`).
    pub cam_se3_target: Vec<Iso3>,
    /// Initial laser plane (camera-frame `(n̂, d)`).
    pub laser_plane: LaserPlane,
    /// RMSE of the linear laser plane fit (meters); `None` when the plane was
    /// supplied as a manual seed.
    pub plane_rmse: Option<f64>,
}

/// Typed return value of [`step_optimize`].
///
/// Aggregates the optimization metrics of the laserline-device solve; the same
/// values are also written into `session.state`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DeviceOptimizeResult {
    /// Final cost reported by the non-linear solver.
    pub final_cost: f64,
    /// Mean reprojection error in pixels.
    pub mean_reproj_error: f64,
    /// Mean laser residual (units depend on the selected residual type).
    pub mean_laser_error: f64,
    /// Per-view mean reprojection errors in pixels.
    pub per_view_reproj_errors: Vec<f64>,
    /// Per-view mean laser residuals.
    pub per_view_laser_errors: Vec<f64>,
    /// Why the solver stopped; `None` when that is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination: Option<SolveTermination>,
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper Functions
// ─────────────────────────────────────────────────────────────────────────────

/// The closed-form plane through the laser pixels' points on the target at
/// `poses`, or on the top surface of `cover`. A line that scatters on the
/// pattern under the cover starts there too: the refraction of the sheet
/// and of the view move the plane by a fraction of the thickness, which the
/// refinement resolves.
fn linear_plane_init(
    input: &[vision_calibration_optim::LaserlineView],
    camera: &CameraModel,
    poses: &[Iso3],
    cover: Option<&TargetCover>,
) -> Result<(LaserPlane, f64), Error> {
    let views: Vec<PlaneFitView> = input
        .iter()
        .zip(poses.iter())
        .map(|(view, pose)| PlaneFitView {
            laser_pixels: view.meta.laser_pixels.clone(),
            cam_se3_target: cover.map_or(*pose, |c| c.top_surface_in_view(pose)),
        })
        .collect();
    fit_laser_plane(camera, &views, "laser plane init failed")
}

fn update_state_with_stats(
    session: &mut CalibrationSession<LaserlineDeviceProblem>,
    stats: &LaserlineStats,
    final_cost: f64,
) {
    session.state.final_cost = Some(final_cost);
    session.state.mean_reproj_error = Some(stats.mean_reproj_error);
    session.state.mean_laser_error = Some(stats.mean_laser_error);
    session.state.per_view_reproj_errors = Some(stats.per_view_reproj_errors.clone());
    session.state.per_view_laser_errors = Some(stats.per_view_laser_errors.clone());
}

// ─────────────────────────────────────────────────────────────────────────────
// Step Functions
// ─────────────────────────────────────────────────────────────────────────────

/// Initialize the camera, per-view poses, and laser plane from any
/// combination of manual seeds and auto-estimation.
///
/// This is the load-bearing init function. [`step_init`] is a thin delegate that
/// passes `DeviceManualInit::default()` (all-`None`, full auto path).
///
/// The camera's model is `session.config.camera.model`. A held Scheimpflug
/// tilt (the default, see `LaserlineDeviceConfig::holds_tilt`) is the
/// `sensor` seed, or zero, and the camera initializes as untilted. An
/// estimated tilt without a seed comes from the linear tilt sweep, then a
/// camera-only solve on the target views through the staged tilt multi-start
/// (a cold `tilt = 0` start falls into the tilt / principal-point /
/// distortion degeneracy). See [`DeviceManualInit`] for
/// partial-seed semantics.
///
/// # Errors
///
/// - Input not set, or fewer than 3 views.
/// - A non-zero `manual.sensor` for an untilted camera.
/// - Auto-init computation fails (homography / Zhang's / linear plane).
/// - `manual.cam_se3_target` is `Some` but its length does not match the view count.
pub fn step_init_with_seed(
    session: &mut CalibrationSession<LaserlineDeviceProblem>,
    manual: DeviceManualInit,
    opts: Option<DeviceInitOptions>,
) -> Result<DeviceInitResult, Error> {
    session.validate()?;
    let input = session.require_input()?;
    let view_count = input.num_views();
    let model = session.config.camera.model;

    let opts = opts.unwrap_or_default();
    let mut init_opts = session.config.init_opts();
    if let Some(iters) = opts.iterations {
        init_opts.pinhole.iterations = iters;
    }

    let seed = CameraSeed {
        intrinsics: manual.intrinsics,
        distortion: manual.distortion,
        sensor: manual.sensor,
    };
    if let Err(e) = check_camera_seed(
        model,
        &seed,
        manual.cam_se3_target.as_deref(),
        "cam_se3_target",
        view_count,
    ) {
        session.log_failure("init", e.to_string());
        return Err(e);
    }
    let mut provenance = Provenance::of_camera_seed(model, &seed, &init_opts);
    provenance.note("cam_se3_target", manual.cam_se3_target.is_some());
    provenance.note("laser_plane", manual.laser_plane.is_some());

    let planar_dataset = planar_dataset_of(&input.views)?;
    let holds_tilt = session.config.holds_tilt();
    let bootstrap = if holds_tilt {
        // A held tilt is known: initialize as an untilted camera, then
        // attach the tilt (the seed, or zero).
        let mut untilted = model;
        untilted.sensor = SensorKind::Identity;
        let seed = CameraSeed {
            sensor: None,
            ..seed
        };
        let mut boot = bootstrap_camera(0, untilted, &planar_dataset, &seed, init_opts)?;
        boot.camera.sensor = SensorParams::Scheimpflug {
            params: manual.sensor.unwrap_or_default(),
        };
        boot
    } else {
        bootstrap_camera(0, model, &planar_dataset, &seed, init_opts)?
    };
    let (camera, bootstrap_poses) =
        if model.sensor == SensorKind::Scheimpflug && !holds_tilt && manual.sensor.is_none() {
            // Cold-start tilt: the camera alone, through the staged tilt
            // multi-start, before the plane fit needs its rays.
            let initial = PlanarIntrinsicsParams::new(bootstrap.camera, bootstrap.cam_se3_target)?;
            let refined = optimize_camera(
                0,
                &planar_dataset,
                &initial,
                &session.config.camera,
                RobustLoss::None,
                session.config.solver.backend_options(session.control()),
            )?;
            (refined.params.camera, refined.params.cam_se3_target)
        } else {
            (bootstrap.camera, bootstrap.cam_se3_target)
        };
    let poses = manual.cam_se3_target.unwrap_or(bootstrap_poses);

    let cover = session.config.target.initial_cover();
    let (plane, plane_rmse) = match manual.laser_plane {
        Some(p) => (p, None),
        None => {
            let model = camera
                .build()
                .map_err(|e| Error::invalid_input(format!("camera model: {e}")))?;
            let (p, rmse) = linear_plane_init(&input.views, &model, &poses, cover.as_ref())?;
            (p, Some(rmse))
        }
    };

    let initial_params = LaserlineParams::new(camera.clone(), poses.clone(), plane.clone())?
        .with_target_cover(cover)
        .with_laser_apex(session.config.pattern_laser_apex());

    session.state.initial_params = Some(initial_params);
    session.state.initial_plane_rmse = plane_rmse;
    session.state.clear_optimization();

    let plane_note = match plane_rmse {
        Some(rmse) => format!("plane_rmse={:.4}", rmse),
        None => "plane=manual".to_string(),
    };
    // A held tilt the seed set is the seed's value for the whole solve.
    let tilt_note = if holds_tilt && manual.sensor.is_some() {
        ", tilt held at the seed"
    } else {
        ""
    };
    session.log_success_with_notes(
        "init",
        format!(
            "fx={:.1}, fy={:.1}, {} {}{tilt_note}",
            camera.intrinsics.fx,
            camera.intrinsics.fy,
            plane_note,
            provenance.source()
        ),
    );

    Ok(DeviceInitResult {
        camera,
        cam_se3_target: poses,
        laser_plane: plane,
        plane_rmse,
    })
}

/// Initialize intrinsics, poses, and laser plane from observations using full
/// auto-init.
///
/// Convenience wrapper around [`step_init_with_seed`] with
/// `DeviceManualInit::default()`.
pub fn step_init(
    session: &mut CalibrationSession<LaserlineDeviceProblem>,
    opts: Option<DeviceInitOptions>,
) -> Result<DeviceInitResult, Error> {
    step_init_with_seed(session, DeviceManualInit::default(), opts)
}

/// Optimize laserline calibration using non-linear bundle adjustment.
pub fn step_optimize(
    session: &mut CalibrationSession<LaserlineDeviceProblem>,
    opts: Option<DeviceOptimizeOptions>,
) -> Result<DeviceOptimizeResult, Error> {
    session.validate()?;
    let input = session.require_input()?;

    let mut initial = session
        .state
        .initial_params
        .clone()
        .ok_or_else(|| Error::not_available("initial params (call step_init first)"))?;
    // The config decides the cover, so one set after `step_init` applies.
    initial.target_cover = session.config.target.initial_cover();
    initial.laser_apex = session.config.pattern_laser_apex();
    check_camera_model(&initial.camera, session.config.camera.model, "step_init")?;

    let opts = opts.unwrap_or_default();
    let solve_opts = session.config.solve_opts();
    let backend_opts = session.config.solver.step_backend_options(
        session.control(),
        opts.max_iters,
        opts.verbosity,
    );

    let result = optimize_laserline(input, &initial, &solve_opts, &backend_opts)?;

    let stats = compute_laserline_stats(input, &result.params, solve_opts.laser_residual_type)?;

    let final_cost = result.report.final_cost;
    let termination = result.report.termination;
    update_state_with_stats(session, &stats, final_cost);

    let output = LaserlineDeviceEstimate {
        estimate: result.clone(),
        stats: stats.clone(),
    };
    session.set_output(output);

    session.log_success_with_notes(
        "optimize",
        format!(
            "mean reproj={:.3}px, mean laser={:.3}",
            stats.mean_reproj_error, stats.mean_laser_error
        ),
    );

    Ok(DeviceOptimizeResult {
        final_cost,
        mean_reproj_error: stats.mean_reproj_error,
        mean_laser_error: stats.mean_laser_error,
        per_view_reproj_errors: stats.per_view_reproj_errors,
        per_view_laser_errors: stats.per_view_laser_errors,
        termination,
    })
}

/// Run the full calibration pipeline: init → optimize, with the session's
/// config (set it with `session.set_config` first).
///
/// # Errors
///
/// Any error from [`step_init`] or [`step_optimize`].
pub fn run_calibration(
    session: &mut CalibrationSession<LaserlineDeviceProblem>,
) -> Result<(), Error> {
    run_seeded(session, None)
}

/// The steps of [`run_calibration`], the initialization from `seed` when
/// one is given: the one step list of the workflow, seeded or not.
pub(crate) fn run_seeded(
    session: &mut CalibrationSession<LaserlineDeviceProblem>,
    seed: Option<DeviceManualInit>,
) -> Result<(), Error> {
    session.begin_step("init")?;
    let _ = step_init_with_seed(session, seed.unwrap_or_default(), None)?;
    session.begin_step("optimize")?;
    let _ = step_optimize(session, None)?;
    Ok(())
}
