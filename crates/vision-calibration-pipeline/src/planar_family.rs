//! Shared helpers for calibrating one camera from planar target views.
//!
//! This module is internal to the pipeline crate. It holds the per-camera
//! linear bootstrap (Zhang's method or the model's own initializer, then
//! per-view poses) and refinement every workflow runs for each of its
//! cameras — planar intrinsics, the rig family, single-camera hand-eye and
//! the laserline device — each camera in its own model
//! ([`CameraModelSpec`]).

use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    BrownConrady5, CameraFix, CameraModel, CameraModelSpec, CameraParams, CorrespondenceView,
    DistortionKind, DistortionParams, FxFyCxCy, Iso3, KannalaBrandt4, LaserPlane, Mat3, NoMeta,
    PinholeCamera, PlanarDataset, ProjectionKind, ProjectionParams, Pt2, Real, ScheimpflugParams,
    SensorKind, SensorParams, View, make_pinhole_camera, stated_covariance,
};
use vision_calibration_linear::laserline::{LaserlinePlaneSolver, PlaneFitView};

use crate::Error;
use crate::common::config::{CameraConfig, CameraInitOptions};
use crate::planar_intrinsics::MIN_VIEW_POINTS;
use vision_calibration_linear::equidistant_init::estimate_equidistant_intrinsics_with_held;
use vision_calibration_linear::prelude::{
    EquidistantInitOptions, IterativeIntrinsicsOptions, dlt_homography,
    estimate_intrinsics_iterative, estimate_planar_pose_from_bearings, estimate_planar_pose_from_h,
};
use vision_calibration_linear::scheimpflug_init::{
    ScheimpflugIntrinsicsInitOptions as LinearScheimpflugIntrinsicsInitOptions,
    estimate_scheimpflug_intrinsics_iterative,
};
use vision_calibration_optim::{
    BackendSolveOptions, CameraBounds, PlanarIntrinsicsEstimate, PlanarIntrinsicsParams,
    PlanarIntrinsicsSolveOptions, RobustLoss, ScheimpflugStagedInitOptions, SolveTermination,
    optimize_planar_intrinsics, optimize_planar_intrinsics_deferred,
    optimize_planar_intrinsics_warm_start, optimize_scheimpflug_intrinsics_staged_deferred,
    with_leading_radial,
};

/// Check the views of a one-camera planar input before any work: one
/// point-covariance convention across them, and at least the three views
/// that determine the intrinsics.
pub(crate) fn validate_planar_views<'a>(
    views: impl ExactSizeIterator<Item = &'a CorrespondenceView> + Clone,
) -> Result<(), Error> {
    stated_covariance(views.clone())?;
    if views.len() < 3 {
        return Err(Error::InsufficientData {
            need: 3,
            got: views.len(),
        });
    }
    Ok(())
}

/// The target observations of `views` as a [`PlanarDataset`], without their
/// metadata (robot poses, laser pixels): what the one-camera intrinsics
/// stage solves on.
pub(crate) fn planar_dataset_of<M>(views: &[View<M>]) -> Result<PlanarDataset, Error> {
    let views: Vec<View<NoMeta>> = views
        .iter()
        .map(|view| View::without_meta(view.obs.clone()))
        .collect();
    PlanarDataset::new(views).map_err(Error::Core)
}

/// Check a config's `optimize.fix_poses` against the input: every index
/// names one of its `num_views` views.
pub(crate) fn check_fix_poses(fix_poses: &[usize], num_views: usize) -> Result<(), Error> {
    if let Some(&bad) = fix_poses.iter().find(|&&i| i >= num_views) {
        return Err(Error::invalid_input(format!(
            "optimize.fix_poses index {bad} out of bounds for {num_views} views"
        )));
    }
    Ok(())
}

/// The closed-form laser plane, in the camera frame, through the laser
/// pixels of `views` back-projected through `camera` onto each view's target
/// plane, with the RMSE of the fit (meters): the linear plane init of every
/// laser workflow.
///
/// # Errors
///
/// [`Error::Numerical`], its message prefixed by `context`, when the pixels
/// do not determine a plane (too few views or points, a ray that misses the
/// target, collinear points) or the fitted plane is not a valid plane.
pub(crate) fn fit_laser_plane(
    camera: &CameraModel,
    views: &[PlaneFitView],
    context: &str,
) -> Result<(LaserPlane, f64), Error> {
    let estimate = LaserlinePlaneSolver::from_views(views, camera)
        .map_err(|e| Error::numerical(format!("{context}: {e}")))?;
    let plane = LaserPlane::new(estimate.normal.into_inner(), estimate.distance)
        .map_err(|e| Error::numerical(format!("{context}: {e}")))?;
    Ok((plane, estimate.rmse))
}

/// Check that every view holds the [`MIN_VIEW_POINTS`] its homography needs.
pub(crate) fn validate_view_points<'a>(
    views: impl IntoIterator<Item = &'a CorrespondenceView>,
) -> Result<(), Error> {
    for (i, obs) in views.into_iter().enumerate() {
        if obs.len() < MIN_VIEW_POINTS {
            return Err(Error::invalid_input(format!(
                "view {} has too few points (need >= {MIN_VIEW_POINTS} for homography, got {})",
                i,
                obs.len()
            )));
        }
    }
    Ok(())
}

fn board_and_pixel_points(view: &CorrespondenceView) -> (Vec<Pt2>, Vec<Pt2>) {
    let board_2d: Vec<Pt2> = view.points_3d.iter().map(|p| Pt2::new(p.x, p.y)).collect();
    let pixel_2d: Vec<Pt2> = view.points_2d.iter().map(|v| Pt2::new(v.x, v.y)).collect();
    (board_2d, pixel_2d)
}

pub(crate) fn intrinsics_k_matrix(k: &FxFyCxCy<Real>) -> Mat3 {
    Mat3::new(k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0)
}

/// Estimate the target pose from camera intrinsics and view observations
/// using DLT homography + planar pose recovery.
pub(crate) fn estimate_target_pose(
    k_matrix: &Mat3,
    obs: &CorrespondenceView,
) -> Result<Iso3, Error> {
    let (board_2d, pixel_2d) = board_and_pixel_points(obs);
    let h = dlt_homography(&board_2d, &pixel_2d)
        .map_err(|e| Error::numerical(format!("failed to compute homography: {e}")))?;
    estimate_planar_pose_from_h(k_matrix, &h)
        .map_err(|e| Error::numerical(format!("failed to recover pose from homography: {e}")))
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-camera bootstrap and refinement
// ─────────────────────────────────────────────────────────────────────────────

/// Manual seeds of one camera's linear bootstrap; a `None` field is
/// auto-fitted.
#[derive(Debug, Clone, Default)]
pub(crate) struct CameraSeed {
    /// Intrinsics; seeding them skips Zhang's method.
    pub intrinsics: Option<FxFyCxCy<Real>>,
    /// Distortion in the camera's own model ([`check_distortion_seed`]),
    /// used as given; zero when the intrinsics are seeded and this is not.
    pub distortion: Option<DistortionParams>,
    /// Sensor tilt; a non-zero tilt needs a Scheimpflug camera
    /// ([`check_sensor_seed`]).
    pub sensor: Option<ScheimpflugParams>,
}

/// Manual initialization seeds of a one-camera intrinsics stage: planar
/// intrinsics ([`step_init_with_seed`]) and the intrinsics stage of
/// single-camera hand-eye ([`step_intrinsics_init_with_seed`]).
///
/// All fields are `Option<T>`:
/// - `None` means *auto-initialize this group* (same path as the unseeded
///   init step).
/// - `Some(value)` means *use this value*; do not auto-initialize.
///
/// Partial-seed semantics:
/// - When `intrinsics` is `Some` but `cam_se3_target` is `None`, poses are
///   recovered from homographies using the **manual** intrinsics (not
///   auto-estimated ones). This keeps the geometric chain consistent with the
///   seed.
/// - When `intrinsics` is `Some` and `distortion` is `None`, distortion
///   starts at zero — the auto distortion fit is coupled with the iterative
///   intrinsics estimator and does not run when intrinsics are seeded.
/// - When `intrinsics` is `None`, the bootstrap auto-fit runs and any `Some`
///   field overrides the corresponding bootstrap output.
///
/// The distortion seed is a value in the camera's own distortion model: its
/// kind must equal `camera.model.distortion` (a typed error otherwise). It is
/// used as given — no coefficient is converted, and the tilted sensor's
/// tangential zeroing applies only to the auto-fit.
///
/// The tilt seed fits any camera when it is zero (the identity a device spec
/// gives a frontal camera); a non-zero tilt needs a Scheimpflug sensor.
///
/// [`step_init_with_seed`]: crate::planar_intrinsics::step_init_with_seed
/// [`step_intrinsics_init_with_seed`]: crate::single_cam_handeye::step_intrinsics_init_with_seed
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IntrinsicsManualInit {
    /// Manual intrinsics seed. `None` means auto-init via Zhang's method.
    pub intrinsics: Option<FxFyCxCy<Real>>,
    /// Manual distortion seed, of the kind `camera.model.distortion` names.
    /// `None` means auto-init (or zeros when intrinsics are also seeded — see
    /// struct docs).
    pub distortion: Option<DistortionParams>,
    /// Manual sensor tilt of a Scheimpflug camera; an untilted camera takes
    /// only a zero tilt (a typed error otherwise). `None` starts from the
    /// auto-fit tilt (zero when intrinsics are seeded). A seeded tilt is used
    /// as given: with auto-fitted intrinsics the linear stage fits them at
    /// that tilt instead of sweeping the tilt, and the optimize step refines
    /// it directly instead of running the multi-start tilt sweep.
    pub sensor: Option<ScheimpflugParams>,
    /// Manual per-view poses (camera-from-target). `None` means recover from
    /// homographies using whichever intrinsics are in effect.
    pub cam_se3_target: Option<Vec<Iso3>>,
}

impl IntrinsicsManualInit {
    /// Construct an unseeded [`IntrinsicsManualInit`] (every group auto-initialized).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Typed return value of a one-camera intrinsics initialization: planar
/// intrinsics' `step_init` / `step_init_with_seed` and single-camera
/// hand-eye's `step_intrinsics_init` / `step_intrinsics_init_with_seed`.
///
/// The same values are also written into the session state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IntrinsicsInitResult {
    /// Initial camera, in the configured model.
    pub camera: CameraParams,
    /// Initial per-view target poses (`cam_se3_target`).
    pub cam_se3_target: Vec<Iso3>,
}

/// Typed return value of a one-camera intrinsics refinement: planar
/// intrinsics' `step_optimize` and single-camera hand-eye's
/// `step_intrinsics_optimize`.
///
/// The same values are also written into the session state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IntrinsicsOptimizeResult {
    /// Refined camera, in the configured model.
    pub camera: CameraParams,
    /// Refined per-view target poses (`cam_se3_target`).
    pub cam_se3_target: Vec<Iso3>,
    /// Mean reprojection error in pixels.
    pub mean_reproj_error: f64,
    /// Final cost reported by the non-linear solver.
    pub final_cost: f64,
    /// Number of solver iterations executed.
    pub iterations: usize,
    /// Why the solver stopped; `None` when that is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination: Option<SolveTermination>,
}

impl IntrinsicsOptimizeResult {
    /// The step result of a one-camera planar solve.
    pub(crate) fn from_estimate(estimate: &PlanarIntrinsicsEstimate) -> Self {
        Self {
            camera: estimate.params.camera.clone(),
            cam_se3_target: estimate.params.cam_se3_target.to_vec(),
            mean_reproj_error: estimate.mean_reproj_error,
            final_cost: estimate.report.final_cost,
            iterations: estimate.report.num_iters,
            termination: estimate.report.termination,
        }
    }
}

/// One camera's initial estimate from [`init_camera_with_seed`].
#[derive(Debug, Clone)]
pub(crate) struct CameraInit {
    /// The camera's initial parameters, in its model.
    pub camera: CameraParams,
    /// Per-view target poses (`cam_se3_target`): the seeded ones, or the
    /// bootstrap's.
    pub cam_se3_target: Vec<Iso3>,
    /// Which inputs were seeded, for the step's log note.
    pub provenance: Provenance,
}

impl CameraInit {
    /// The step's log note: the initial intrinsics and the seed provenance.
    pub(crate) fn log_note(&self) -> String {
        let k = self.camera.intrinsics;
        format!(
            "fx={:.1}, fy={:.1}, cx={:.1}, cy={:.1} {}",
            k.fx,
            k.fy,
            k.cx,
            k.cy,
            self.provenance.source()
        )
    }
}

/// Initialize one camera of `model` and its per-view target poses from the
/// manual seeds of a one-camera intrinsics stage: check the seeds against
/// the model and the view count ([`check_camera_seed`]), run the linear
/// bootstrap ([`bootstrap_camera`]) and keep any seeded poses.
///
/// # Errors
///
/// Those of [`check_camera_seed`] (before any work) and of
/// [`bootstrap_camera`].
pub(crate) fn init_camera_with_seed(
    model: CameraModelSpec,
    dataset: &PlanarDataset,
    manual: IntrinsicsManualInit,
    init_opts: CameraInitOptions,
) -> Result<CameraInit, Error> {
    let seed = CameraSeed {
        intrinsics: manual.intrinsics,
        distortion: manual.distortion,
        sensor: manual.sensor,
    };
    check_camera_seed(
        model,
        &seed,
        manual.cam_se3_target.as_deref(),
        "cam_se3_target",
        dataset.num_views(),
    )?;
    let bootstrap = bootstrap_camera(0, model, dataset, &seed, init_opts)?;
    let mut provenance = Provenance::of_camera_seed(model, &seed, &init_opts);
    provenance.note("cam_se3_target", manual.cam_se3_target.is_some());
    Ok(CameraInit {
        camera: bootstrap.camera,
        cam_se3_target: manual.cam_se3_target.unwrap_or(bootstrap.cam_se3_target),
        provenance,
    })
}

/// One camera's linear bootstrap.
#[derive(Debug, Clone)]
pub(crate) struct CameraBootstrap {
    /// The camera's initial parameters, in its model.
    pub camera: CameraParams,
    /// Per-view target poses (`cam_se3_target`), one per dataset view.
    pub cam_se3_target: Vec<Iso3>,
}

/// Check a distortion seed is a distortion of `model`'s kind: a seed is a
/// value in the camera's own model, never converted.
///
/// # Errors
///
/// [`Error::InvalidInput`] naming `field` when the seed's kind differs from
/// the camera's configured distortion.
pub(crate) fn check_distortion_seed(
    seed: &DistortionParams,
    model: CameraModelSpec,
    field: &str,
) -> Result<(), Error> {
    if seed.kind() != model.distortion {
        return Err(Error::invalid_input(format!(
            "{field}: the seed is a {:?} distortion; the camera's distortion model is {:?}",
            seed.kind(),
            model.distortion
        )));
    }
    Ok(())
}

/// Check a tilt seed fits `model`: a non-zero tilt needs a Scheimpflug
/// sensor. A zero tilt is accepted for any camera — it is the identity a
/// device spec gives a frontal camera.
///
/// # Errors
///
/// [`Error::InvalidInput`] naming `field` for a non-zero tilt of an
/// untilted camera.
pub(crate) fn check_sensor_seed(
    model: CameraModelSpec,
    seed: &ScheimpflugParams,
    field: &str,
) -> Result<(), Error> {
    if model.sensor != SensorKind::Scheimpflug && (seed.tilt_x != 0.0 || seed.tilt_y != 0.0) {
        return Err(Error::invalid_input(format!(
            "{field}: a non-zero tilt seed needs a Scheimpflug camera; the camera's sensor is \
             {:?}",
            model.sensor
        )));
    }
    Ok(())
}

/// Check one camera's seeds before any work: the tilt and the distortion
/// against `model` ([`check_sensor_seed`], [`check_distortion_seed`]), and
/// a seed of the per-view poses, named `poses_field`, against the view
/// count.
///
/// # Errors
///
/// [`Error::InvalidInput`] naming the first seed that does not fit.
pub(crate) fn check_camera_seed(
    model: CameraModelSpec,
    seed: &CameraSeed,
    poses: Option<&[Iso3]>,
    poses_field: &str,
    view_count: usize,
) -> Result<(), Error> {
    if let Some(sensor) = &seed.sensor {
        check_sensor_seed(model, sensor, "sensor")?;
    }
    if let Some(distortion) = &seed.distortion {
        check_distortion_seed(distortion, model, "distortion")?;
    }
    if let Some(p) = poses
        && p.len() != view_count
    {
        return Err(Error::invalid_input(format!(
            "manual {poses_field} count ({}) does not match view count ({view_count})",
            p.len()
        )));
    }
    Ok(())
}

/// Check the camera in a session's state still has the model the config
/// names, `init_step` being the step that initialized it.
///
/// # Errors
///
/// [`Error::InvalidInput`] when the configured model changed since.
pub(crate) fn check_camera_model(
    camera: &CameraParams,
    configured: CameraModelSpec,
    init_step: &str,
) -> Result<(), Error> {
    if camera.spec() != Some(configured) {
        return Err(Error::invalid_input(format!(
            "the camera model changed since {init_step} (now {configured:?}); run it again"
        )));
    }
    Ok(())
}

/// Which inputs of an initialization were seeded and which estimated, for
/// the step's log note.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Provenance {
    manual: Vec<&'static str>,
    auto: Vec<&'static str>,
    zero: Vec<&'static str>,
}

impl Provenance {
    /// The provenance of one camera's seeds: its intrinsics, its distortion
    /// (with the radial terms `init_opts` holds at zero for want of a seed)
    /// and, for a Scheimpflug camera, its tilt.
    pub(crate) fn of_camera_seed(
        model: CameraModelSpec,
        seed: &CameraSeed,
        init_opts: &CameraInitOptions,
    ) -> Self {
        let mut provenance = Self::default();
        provenance.note("intrinsics", seed.intrinsics.is_some());
        provenance.note("distortion", seed.distortion.is_some());
        if model.sensor == SensorKind::Scheimpflug {
            provenance.note("sensor", seed.sensor.is_some());
        }
        if seed.distortion.is_none() {
            provenance.held_at_zero(init_opts.held_radial(model));
        }
        provenance
    }

    /// Record distortion terms the camera holds and no seed sets: the
    /// calibration keeps them at zero.
    pub(crate) fn held_at_zero(&mut self, terms: Vec<&'static str>) {
        for term in terms {
            if !self.zero.contains(&term) {
                self.zero.push(term);
            }
        }
    }

    /// Record `field` as seeded or estimated.
    pub(crate) fn note(&mut self, field: &'static str, seeded: bool) {
        if seeded {
            self.manual.push(field);
        } else {
            self.auto.push(field);
        }
    }

    /// The seeded fields.
    #[cfg(test)]
    pub(crate) fn manual(&self) -> &[&'static str] {
        &self.manual
    }

    /// The estimated fields.
    #[cfg(test)]
    pub(crate) fn auto(&self) -> &[&'static str] {
        &self.auto
    }

    /// Whether nothing was seeded.
    pub(crate) fn all_auto(&self) -> bool {
        self.manual.is_empty()
    }

    /// The "(manual: …; auto: …; held at zero: …)" note of the step's log.
    pub(crate) fn source(&self) -> String {
        let parts: Vec<String> = [
            ("manual", &self.manual),
            ("auto", &self.auto),
            ("held at zero", &self.zero),
        ]
        .into_iter()
        .filter(|(_, fields)| !fields.is_empty())
        .map(|(label, fields)| format!("{label}: {}", fields.join(", ")))
        .collect();
        if parts.is_empty() {
            return "(empty)".to_string();
        }
        format!("({})", parts.join("; "))
    }
}

/// Linear bootstrap of camera `cam_idx` (named in errors) of `model` from its
/// planar views, by the initializer of the model's projection:
/// [`bootstrap_pinhole`] or [`bootstrap_fisheye`].
///
/// The caller checks the tilt and distortion seeds against the model
/// ([`check_sensor_seed`], [`check_distortion_seed`]).
///
/// # Errors
///
/// [`Error::InvalidInput`] for a model without an initializer;
/// otherwise those of the initializer.
pub(crate) fn bootstrap_camera(
    cam_idx: usize,
    model: CameraModelSpec,
    dataset: &PlanarDataset,
    seed: &CameraSeed,
    init_opts: CameraInitOptions,
) -> Result<CameraBootstrap, Error> {
    match model.projection {
        ProjectionKind::Pinhole => {
            bootstrap_pinhole(cam_idx, model, dataset, seed, init_opts.pinhole)
        }
        ProjectionKind::Equidistant => bootstrap_fisheye(
            cam_idx,
            model,
            dataset,
            seed,
            init_opts.fisheye,
            init_opts.fisheye_holds_seed,
        ),
        other => Err(unsupported_projection(other)),
    }
}

/// Linear bootstrap of a pinhole camera: seeded or auto-fitted intrinsics —
/// Zhang's method, or for a Scheimpflug sensor without seeded intrinsics the
/// tilted variant that also sweeps the tilt (a seeded tilt replaces the
/// sweep) — then per-view poses. The linear stage fits Brown-Conrady
/// coefficients, embedded into the model's distortion (extra coefficients
/// start at zero); a distortion seed replaces the result as given. The seed
/// feeds the linear stage only through the `k1`, `k2` it holds
/// ([`held_radial_at_seed`]).
///
/// # Errors
///
/// [`Error::Linear`] with [`DegenerateViews`] when the views do not
/// determine the intrinsics; [`Error::Numerical`] when Zhang's method, the
/// tilted linear init, a homography or a pose recovery fails otherwise.
///
/// [`DegenerateViews`]: vision_calibration_linear::Error::DegenerateViews
fn bootstrap_pinhole(
    cam_idx: usize,
    model: CameraModelSpec,
    dataset: &PlanarDataset,
    seed: &CameraSeed,
    init_opts: IterativeIntrinsicsOptions,
) -> Result<CameraBootstrap, Error> {
    let init_opts = held_radial_at_seed(init_opts, seed.distortion.as_ref());
    let (camera, sensor, poses) = match model.sensor {
        SensorKind::Identity => {
            let camera = seeded_or_fitted_camera(cam_idx, seed, dataset, init_opts)?;
            let poses = estimate_camera_poses(cam_idx, dataset, &camera.k)?;
            (camera, None, poses)
        }
        SensorKind::Scheimpflug if seed.intrinsics.is_some() => {
            let camera = seeded_or_fitted_camera(cam_idx, seed, dataset, init_opts)?;
            let poses = estimate_camera_poses(cam_idx, dataset, &camera.k)?;
            (camera, Some(seed.sensor.unwrap_or_default()), poses)
        }
        SensorKind::Scheimpflug => {
            let mut scheimpflug_opts = LinearScheimpflugIntrinsicsInitOptions::default();
            scheimpflug_opts.iterations = init_opts.iterations;
            scheimpflug_opts.distortion_opts = init_opts.distortion_opts;
            if let Some(manual) = seed.sensor {
                scheimpflug_opts.tilt_x_seeds = vec![manual.tilt_x];
                scheimpflug_opts.tilt_y_seeds = vec![manual.tilt_y];
                scheimpflug_opts.refine_rounds = 0;
            }
            let mut init = estimate_scheimpflug_intrinsics_iterative(dataset, scheimpflug_opts)
                .map_err(|e| {
                    Error::linear_init(
                        format!(
                            "Scheimpflug intrinsics initialization failed for camera {cam_idx}"
                        ),
                        e,
                    )
                })?;
            if let Some(sensor) = seed.sensor {
                init.sensor = sensor;
            }
            (init.camera, Some(init.sensor), init.poses)
        }
        other => return Err(unsupported_sensor(other)),
    };
    let mut camera = camera_params(&camera, sensor, model)?;
    if let Some(distortion) = &seed.distortion {
        camera.distortion = distortion.clone();
    }
    Ok(CameraBootstrap {
        camera,
        cam_se3_target: poses,
    })
}

/// `opts` with each `k1`, `k2` its distortion fit holds
/// ([`IntrinsicsInitConfig::hold_fixed_k1_k2`]) moved to the distortion
/// seed's coefficient of that name, where the seed has one; a coefficient
/// the fit estimates stays free.
///
/// [`IntrinsicsInitConfig::hold_fixed_k1_k2`]: crate::common::config::IntrinsicsInitConfig::hold_fixed_k1_k2
fn held_radial_at_seed(
    mut opts: IterativeIntrinsicsOptions,
    seed: Option<&DistortionParams>,
) -> IterativeIntrinsicsOptions {
    let Some(seed) = seed else {
        return opts;
    };
    let fit = &mut opts.distortion_opts;
    if fit.fixed_k1.is_some()
        && let Some(k1) = seed_coefficient(seed, "k1")
    {
        fit.fixed_k1 = Some(k1);
    }
    if fit.fixed_k2.is_some()
        && let Some(k2) = seed_coefficient(seed, "k2")
    {
        fit.fixed_k2 = Some(k2);
    }
    opts
}

/// The coefficient named `name` of a distortion seed, if its model has one.
fn seed_coefficient(seed: &DistortionParams, name: &str) -> Option<Real> {
    let names = seed.kind().param_names();
    names
        .iter()
        .position(|n| *n == name)
        .map(|i| seed.values()[i])
}

/// The values at which the fisheye initializer holds the coefficients it
/// does not fit: with `holds_seed`
/// ([`IntrinsicsInitConfig::hold_fixed_k1_k2`]), each `k1`, `k2` `opts`
/// does not fit at the distortion seed's value of that name; zero
/// otherwise, and for `k3`, `k4` (the seed's replace them after the linear
/// stage).
///
/// [`IntrinsicsInitConfig::hold_fixed_k1_k2`]: crate::common::config::IntrinsicsInitConfig::hold_fixed_k1_k2
fn fisheye_held_at_seed(
    opts: EquidistantInitOptions,
    holds_seed: bool,
    seed: Option<&DistortionParams>,
) -> KannalaBrandt4<Real> {
    let mut held = KannalaBrandt4::default();
    let Some(seed) = seed.filter(|_| holds_seed) else {
        return held;
    };
    if !opts.fit_k1
        && let Some(k1) = seed_coefficient(seed, "k1")
    {
        held.k1 = k1;
    }
    if !opts.fit_k2
        && let Some(k2) = seed_coefficient(seed, "k2")
    {
        held.k2 = k2;
    }
    held
}

/// Linear bootstrap of an untilted equidistant (fisheye) camera: seeded
/// intrinsics with the seeded distortion (zero without one), or the
/// bearing-based initializer ([`estimate_equidistant_intrinsics_with_held`]),
/// whose Kannala-Brandt `k1`, `k2` are embedded into the model's distortion
/// by name and replaced by a distortion seed; per-view poses from the
/// bearings of the pixels back-projected through the full camera. The
/// initializer holds what it does not fit at zero, or under `holds_seed` a
/// held `k1`, `k2` at the seed's value ([`fisheye_held_at_seed`]).
///
/// # Errors
///
/// - [`Error::InvalidInput`] for a tilted sensor.
/// - [`Error::Numerical`] when the initializer or a pose recovery fails.
fn bootstrap_fisheye(
    cam_idx: usize,
    model: CameraModelSpec,
    dataset: &PlanarDataset,
    seed: &CameraSeed,
    opts: EquidistantInitOptions,
    holds_seed: bool,
) -> Result<CameraBootstrap, Error> {
    if model.sensor != SensorKind::Identity {
        return Err(unsupported_sensor(model.sensor));
    }
    let fisheye_camera = |intrinsics, k1, k2| {
        CameraParams::new(
            ProjectionParams::Equidistant,
            embed_coefficients(&[("k1", k1), ("k2", k2)], model.distortion),
            SensorParams::Identity,
            intrinsics,
        )
    };
    if let Some(intrinsics) = seed.intrinsics {
        let mut camera = fisheye_camera(intrinsics, 0.0, 0.0);
        if let Some(distortion) = &seed.distortion {
            camera.distortion = distortion.clone();
        }
        let poses = bearing_poses(cam_idx, dataset, &camera)?;
        return Ok(CameraBootstrap {
            camera,
            cam_se3_target: poses,
        });
    }
    let held = fisheye_held_at_seed(opts, holds_seed, seed.distortion.as_ref());
    let init = estimate_equidistant_intrinsics_with_held(dataset, opts, &held).map_err(|e| {
        Error::numerical(format!(
            "fisheye intrinsics initialization failed for camera {cam_idx}: {e}"
        ))
    })?;
    let mut camera = fisheye_camera(init.intrinsics, init.distortion.k1, init.distortion.k2);
    if let Some(distortion) = &seed.distortion {
        camera.distortion = distortion.clone();
    }
    Ok(CameraBootstrap {
        camera,
        cam_se3_target: init.poses,
    })
}

/// Per-view target poses of a central camera from the bearings of its
/// back-projected pixels.
///
/// # Errors
///
/// [`Error::InvalidInput`] if the camera does not build;
/// [`Error::Numerical`] naming the view whose pose recovery fails.
pub(crate) fn bearing_poses(
    cam_idx: usize,
    dataset: &PlanarDataset,
    camera: &CameraParams,
) -> Result<Vec<Iso3>, Error> {
    let model = camera
        .build()
        .map_err(|e| Error::invalid_input(format!("camera {cam_idx}: {e}")))?;
    dataset
        .views
        .iter()
        .enumerate()
        .map(|(local_idx, view)| {
            let (board, pixels) = board_and_pixel_points(&view.obs);
            let bearings: Vec<_> = pixels
                .iter()
                .map(|p| model.backproject_pixel(p).direction)
                .collect();
            estimate_planar_pose_from_bearings(&board, &bearings).map_err(|e| {
                Error::numerical(format!(
                    "pose estimation failed for cam {cam_idx} view {local_idx}: {e}"
                ))
            })
        })
        .collect()
}

/// The parameters of a camera of `model` from its linear-init values:
/// Brown-Conrady coefficients embedded into the model's distortion, and the
/// tilt for a Scheimpflug sensor.
fn camera_params(
    camera: &PinholeCamera,
    tilt: Option<ScheimpflugParams>,
    model: CameraModelSpec,
) -> Result<CameraParams, Error> {
    Ok(CameraParams::new(
        ProjectionParams::Pinhole,
        embed_distortion(&camera.dist, model.distortion),
        planar_sensor(model.sensor, tilt)?,
        camera.k,
    ))
}

/// The seeded intrinsics (zero distortion), or Zhang's method; the caller
/// applies a distortion seed to the result.
fn seeded_or_fitted_camera(
    cam_idx: usize,
    seed: &CameraSeed,
    dataset: &PlanarDataset,
    init_opts: IterativeIntrinsicsOptions,
) -> Result<PinholeCamera, Error> {
    if let Some(k) = seed.intrinsics {
        return Ok(make_pinhole_camera(k, BrownConrady5::default()));
    }
    let bootstrap = estimate_intrinsics_iterative(dataset, init_opts).map_err(|e| {
        Error::linear_init(
            format!("intrinsics estimation failed for camera {cam_idx}"),
            e,
        )
    })?;
    Ok(make_pinhole_camera(bootstrap.k, bootstrap.dist))
}

fn estimate_camera_poses(
    cam_idx: usize,
    dataset: &PlanarDataset,
    intrinsics: &FxFyCxCy<Real>,
) -> Result<Vec<Iso3>, Error> {
    let k_matrix = intrinsics_k_matrix(intrinsics);
    let mut poses = Vec::with_capacity(dataset.num_views());
    for (local_idx, view) in dataset.views.iter().enumerate() {
        let pose = estimate_target_pose(&k_matrix, &view.obs).map_err(|e| {
            Error::numerical(format!(
                "pose estimation failed for cam {cam_idx} view {local_idx}: {e}"
            ))
        })?;
        poses.push(pose);
    }
    Ok(poses)
}

/// The planar solve options of a camera: its fix lists, and every pose
/// free. A camera calibrated from its own planar views has no pose gauge to
/// remove, and a held pose would keep the error of its linear-init value
/// (fitted to distorted points) in the solve.
pub(crate) fn camera_solve_opts(
    camera: &CameraConfig,
    reprojection_loss: RobustLoss,
) -> PlanarIntrinsicsSolveOptions {
    PlanarIntrinsicsSolveOptions {
        robust_loss: reprojection_loss,
        fix: camera.fix.clone(),
        fix_poses: Vec::new(),
        bounds: None,
        estimate_blur_shift: false,
    }
}

/// Refine camera `cam_idx` (named in errors) on its own views: a plain
/// planar solve for an untilted camera, the staged multi-start for a tilted
/// one (it breaks the tilt / principal-point / distortion degeneracy a cold
/// `tilt = 0` solve falls into). The estimate has no covariance: the stages
/// that run it start a joint solve, which has its own.
///
/// # Errors
///
/// [`Error::Numerical`] naming the camera when the solve fails.
pub(crate) fn optimize_camera(
    cam_idx: usize,
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    camera: &CameraConfig,
    reprojection_loss: RobustLoss,
    backend_opts: BackendSolveOptions,
) -> Result<PlanarIntrinsicsEstimate, Error> {
    let solve_opts = camera_solve_opts(camera, reprojection_loss);
    let solved = match camera.model.sensor {
        SensorKind::Identity => {
            optimize_planar_intrinsics_deferred(dataset, initial, solve_opts, backend_opts).map_err(
                |e| Error::optim(format_args!("optimization failed for camera {cam_idx}"), e),
            )
        }
        SensorKind::Scheimpflug => optimize_scheimpflug_intrinsics_staged_deferred(
            dataset,
            initial,
            solve_opts,
            &ScheimpflugStagedInitOptions::default(),
            backend_opts,
        )
        .map_err(|e| {
            Error::optim(
                format_args!("Scheimpflug intrinsics optimization failed for camera {cam_idx}"),
                e,
            )
        }),
        other => Err(unsupported_sensor(other)),
    }?;
    Ok(solved.without_uncertainty())
}

/// Refine a tilted (Scheimpflug) camera from a trusted tilt seed: the start
/// of the solve is the seeded tilt, not the staged tilt multi-start of
/// [`optimize_camera`].
///
/// A sweep of the leading radial coefficient over `{0, -0.20, -0.40}`, each
/// start first adapting the poses (A0) and then freeing the low-order radial
/// terms (A1) with intrinsics and tilt held; the best start feeds a joint
/// solve bounded around the seed (focals `[0.75, 1.5]×`, principal point
/// `±0.15·f`, tilt `±0.35` rad), every pose free. A parameter `camera.fix`
/// holds keeps its initial value: a held leading radial coefficient is not
/// swept, and a held radial term stays out of the A1 pre-fit.
///
/// # Errors
///
/// - [`Error::InvalidInput`] when `initial.camera` has no Scheimpflug
///   sensor or `backend_opts.max_iters` is zero, before any work.
/// - [`Error::Numerical`] when every start of the sweep fails; the solver's
///   error when the joint solve fails.
pub(crate) fn optimize_seeded_tilt(
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    camera: &CameraConfig,
    reprojection_loss: RobustLoss,
    backend_opts: BackendSolveOptions,
) -> Result<PlanarIntrinsicsEstimate, Error> {
    let SensorParams::Scheimpflug { params: s_seed } = initial.camera.sensor else {
        return Err(Error::invalid_input(
            "a tilt-seeded solve needs a Scheimpflug camera",
        ));
    };
    let max_iters = backend_opts.max_iters;
    if max_iters == 0 {
        return Err(Error::invalid_input("max_iters must be positive"));
    }
    let solve_opts = camera_solve_opts(camera, reprojection_loss);

    // Trusted warm start: k1 multi-start sweep (Phase A) followed by a bounded
    // joint refine (Phase B).
    //
    // Problem: starting from k1=0 (the default when only a mechanical-spec tilt
    // and nominal focal are provided), the Phase A sub-problem (fixed intrinsics
    // + fixed tilt, free k1 + poses, L2) can converge to a spurious k1≈0 local
    // minimum because poses adapt to absorb the radial distortion when k1 is
    // small. This is a genuine local minimum — more iterations do not escape it.
    //
    // Solution: sweep k1 starting points over a coarse negative grid
    // {0, -0.20, -0.40}. Tilt is held throughout Phase A, so the sweep is not
    // confounded with it; the Phase A cost (with fixed tilt+intrinsics)
    // cleanly distinguishes the correct k1 basin (low reproj) from the k1≈0
    // local minimum (high reproj). The winner feeds Phase B for the final
    // joint refine.
    //
    // A coefficient the config holds keeps its initial value through every
    // stage: a held leading term is not swept (one start, at its initial
    // value), and the held terms stay out of A1's free set.
    let model = camera.model;
    let distortion_names = model.distortion.param_names();
    let held: Vec<&str> = camera
        .fix
        .resolve(model)?
        .distortion
        .iter()
        .map(|&i| distortion_names[i])
        .collect();
    let sweeps_leading = model
        .distortion
        .leading_radial()
        .is_some_and(|name| !held.contains(&name));
    let k1_seeds: &[Option<f64>] = if sweeps_leading {
        &[Some(0.0), Some(-0.20), Some(-0.40)]
    } else {
        &[None]
    };
    // A0: everything but the poses held.
    let pose_only = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::None,
        fix: CameraFix::all(model),
        fix_poses: Vec::new(),
        bounds: None,
        estimate_blur_shift: false,
    };
    // A1: intrinsics and tilt held; the low-order radial terms the config
    // does not hold free.
    let mut low_order_radial_free = CameraFix::all(model);
    low_order_radial_free.distortion = Some(radial_prefit_held(model.distortion, &held));
    let free_low_order_radial = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::None,
        fix: low_order_radial_free,
        fix_poses: Vec::new(),
        bounds: None,
        estimate_blur_shift: false,
    };
    let pre_iters = (max_iters / 2).max(60);
    // Short pose-only pre-adapt budget: just enough to orient poses to each k1
    // seed without spending too much on an intermediate sub-problem.
    let pose_adapt_iters = pre_iters.min(20);
    let mut best_prefit: Option<PlanarIntrinsicsEstimate> = None;
    for &k1_seed in k1_seeds {
        backend_opts.control.check()?;
        // Sweep the leading barrel coefficient (k1 for BC5/Rational8/ThinPrism9,
        // lambda for Division1), unless the config holds it.
        let distortion = match k1_seed {
            Some(value) => with_leading_radial(&initial.camera.distortion, value),
            None => initial.camera.distortion.clone(),
        };
        let seed_initial = PlanarIntrinsicsParams::new(
            initial.camera.clone().with_distortion(distortion),
            initial.cam_se3_target.clone(),
        )?
        .with_target_cover(initial.target_cover);
        // Sub-step A0: adapt poses to the seeded k1, holding k1 and intrinsics
        // fixed. Without this, the Gauss-Newton gradient in A1 is computed with
        // poses biased for k1=0, which can push k1 back toward zero even when
        // the correct basin has strong barrel distortion.
        let a0 = match optimize_planar_intrinsics_warm_start(
            dataset,
            &seed_initial,
            pose_only.clone(),
            BackendSolveOptions {
                max_iters: pose_adapt_iters,
                ..backend_opts.clone()
            },
        ) {
            Ok(a0) => a0,
            Err(vision_calibration_optim::Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => continue,
        };
        // Sub-step A1: free k1 (and k2) from the pose-adapted starting point.
        match optimize_planar_intrinsics_warm_start(
            dataset,
            &a0.params,
            free_low_order_radial.clone(),
            BackendSolveOptions {
                max_iters: pre_iters,
                ..backend_opts.clone()
            },
        ) {
            Ok(candidate) if candidate.mean_reproj_error.is_finite() => {
                let better = best_prefit
                    .as_ref()
                    .is_none_or(|b| candidate.mean_reproj_error < b.mean_reproj_error);
                if better {
                    best_prefit = Some(candidate);
                }
            }
            Ok(_) => {}
            Err(vision_calibration_optim::Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => {}
        }
    }
    backend_opts.control.check()?;
    let prefit = best_prefit
        .ok_or_else(|| Error::numerical("all k1 Phase-A seeds failed to converge".to_string()))?;

    // Phase B: full bounded joint solve from the best Phase A starting point.
    // The bounds only keep the solve from wandering off on weakly
    // conditioned data: a mount's nominal tilt can be off by well over 0.10
    // rad (a spec that says untilted for a sensor tilted 16°), and a solve
    // that ends on its bound has a wrong tilt and no covariance, so the tilt
    // may move ±0.35 rad (20°) from the seed.
    let k_seed = initial.camera.intrinsics;
    let (pp_x, pp_y) = (0.15 * k_seed.fx, 0.15 * k_seed.fy);
    let tilt_margin = 0.35_f64;
    let joint_bounds = CameraBounds {
        fx: Some((0.75 * k_seed.fx, 1.5 * k_seed.fx)),
        fy: Some((0.75 * k_seed.fy, 1.5 * k_seed.fy)),
        cx: Some((k_seed.cx - pp_x, k_seed.cx + pp_x)),
        cy: Some((k_seed.cy - pp_y, k_seed.cy + pp_y)),
        tilt_x: Some((s_seed.tilt_x - tilt_margin, s_seed.tilt_x + tilt_margin)),
        tilt_y: Some((s_seed.tilt_y - tilt_margin, s_seed.tilt_y + tilt_margin)),
    };
    let solve_opts_b = PlanarIntrinsicsSolveOptions {
        bounds: Some(joint_bounds),
        ..solve_opts
    };
    Ok(optimize_planar_intrinsics(
        dataset,
        &prefit.params,
        solve_opts_b,
        backend_opts,
    )?)
}

/// The distortion coefficients the warm start's radial pre-fit (Phase A1)
/// holds: every term beyond the low-order radial ones (`k1`, `k2`; the
/// division model's `lambda`), and every term in `held`, the coefficients
/// the config holds.
fn radial_prefit_held(kind: DistortionKind, held: &[&str]) -> Vec<String> {
    kind.param_names()
        .iter()
        .filter(|n| held.contains(n) || !matches!(**n, "k1" | "k2" | "lambda"))
        .map(|n| n.to_string())
        .collect()
}

/// Embed Brown-Conrady linear-init coefficients into `kind`, zeroing any
/// extra degrees of freedom (the division model's `lambda` starts at zero).
pub(crate) fn embed_distortion(
    bc5: &BrownConrady5<Real>,
    kind: DistortionKind,
) -> DistortionParams {
    convert_distortion(&DistortionParams::BrownConrady5 { params: *bc5 }, kind)
}

/// `distortion` as a distortion of `kind`: itself when it is one, else each
/// coefficient of `kind` taken from the one of the same name (`k1`, `p1`,
/// …), and zero where `distortion` has none.
pub(crate) fn convert_distortion(
    distortion: &DistortionParams,
    kind: DistortionKind,
) -> DistortionParams {
    if distortion.kind() == kind {
        return distortion.clone();
    }
    let names = distortion.kind().param_names();
    let values = distortion.values();
    let named: Vec<(&str, Real)> = names.iter().copied().zip(values).collect();
    embed_coefficients(&named, kind)
}

/// The distortion of `kind` with each coefficient named in `values` set,
/// and every other one zero.
pub(crate) fn embed_coefficients(
    values: &[(&str, Real)],
    kind: DistortionKind,
) -> DistortionParams {
    let values: Vec<Real> = kind
        .param_names()
        .iter()
        .map(|name| {
            values
                .iter()
                .find(|(n, _)| n == name)
                .map_or(0.0, |(_, v)| *v)
        })
        .collect();
    DistortionParams::from_values(kind, &values)
        .expect("one value per parameter name, so the dimension matches")
}

/// The error for a projection kind the planar workflows have no
/// initializer for.
pub(crate) fn unsupported_projection(kind: ProjectionKind) -> Error {
    Error::invalid_input(format!(
        "planar calibration has no initializer for the {kind:?} projection"
    ))
}

/// The sensor of a planar camera of `kind`, tilted by `tilt` when it is a
/// Scheimpflug sensor (untilted without one).
///
/// # Errors
///
/// [`Error::InvalidInput`] for a sensor kind planar calibration does not
/// support.
pub(crate) fn planar_sensor(
    kind: SensorKind,
    tilt: Option<ScheimpflugParams>,
) -> Result<SensorParams, Error> {
    match kind {
        SensorKind::Identity => Ok(SensorParams::Identity),
        SensorKind::Scheimpflug => Ok(SensorParams::Scheimpflug {
            params: tilt.unwrap_or_default(),
        }),
        other => Err(unsupported_sensor(other)),
    }
}

/// The error for a sensor kind the planar workflows have no initializer or
/// solver route for.
pub(crate) fn unsupported_sensor(kind: SensorKind) -> Error {
    Error::invalid_input(format!(
        "planar calibration does not support the {kind:?} sensor"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_radial_term_moves_to_the_seed_of_its_name() {
        let held = |k1: Option<Real>, k2: Option<Real>| {
            let mut opts = IterativeIntrinsicsOptions::default();
            opts.distortion_opts.fixed_k1 = k1;
            opts.distortion_opts.fixed_k2 = k2;
            opts
        };
        let fixed = |opts: IterativeIntrinsicsOptions| {
            (opts.distortion_opts.fixed_k1, opts.distortion_opts.fixed_k2)
        };
        let bc5 = DistortionParams::BrownConrady5 {
            params: BrownConrady5 {
                k1: -0.2,
                k2: 0.05,
                ..BrownConrady5::default()
            },
        };
        // Without a seed the zero stays.
        let opts = held_radial_at_seed(held(Some(0.0), Some(0.0)), None);
        assert_eq!(fixed(opts), (Some(0.0), Some(0.0)));
        // A held term takes the seed's value; a free one stays free.
        let opts = held_radial_at_seed(held(Some(0.0), Some(0.0)), Some(&bc5));
        assert_eq!(fixed(opts), (Some(-0.2), Some(0.05)));
        let opts = held_radial_at_seed(held(None, Some(0.0)), Some(&bc5));
        assert_eq!(fixed(opts), (None, Some(0.05)));
        // The flag off holds nothing, seed or not.
        let opts = held_radial_at_seed(held(None, None), Some(&bc5));
        assert_eq!(fixed(opts), (None, None));
        // A seed without the names (the division model's `lambda`) leaves
        // the zero.
        let division = DistortionParams::Division { lambda: -0.3 };
        let opts = held_radial_at_seed(held(Some(0.0), Some(0.0)), Some(&division));
        assert_eq!(fixed(opts), (Some(0.0), Some(0.0)));
    }

    #[test]
    fn a_held_fisheye_term_moves_to_the_seed_only_under_the_flag() {
        let held = |opts, holds, seed| {
            let h = fisheye_held_at_seed(opts, holds, seed);
            (h.k1, h.k2, h.k3, h.k4)
        };
        let kb = DistortionParams::KannalaBrandt4 {
            params: KannalaBrandt4 {
                k1: -0.05,
                k2: 0.003,
                k3: 1e-4,
                k4: -1e-5,
                iters: 20,
            },
        };
        let none_fitted = EquidistantInitOptions::new(false, false);
        // Off, or without a seed, everything held is zero.
        assert_eq!(held(none_fitted, false, Some(&kb)), (0.0, 0.0, 0.0, 0.0));
        assert_eq!(held(none_fitted, true, None), (0.0, 0.0, 0.0, 0.0));
        // On, the held k1, k2 take the seed's values; k3, k4 stay zero.
        assert_eq!(held(none_fitted, true, Some(&kb)), (-0.05, 0.003, 0.0, 0.0));
        // A fitted coefficient keeps no held value.
        assert_eq!(
            held(EquidistantInitOptions::new(true, false), true, Some(&kb)),
            (0.0, 0.003, 0.0, 0.0)
        );
        // A seed without the names leaves the zeros.
        let none = DistortionParams::None;
        assert_eq!(held(none_fitted, true, Some(&none)), (0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn camera_solve_opts_frees_every_pose() {
        for sensor in [SensorKind::Identity, SensorKind::Scheimpflug] {
            let camera = CameraConfig::new(CameraModelSpec::pinhole(
                DistortionKind::BrownConrady5,
                sensor,
            ));
            let opts = camera_solve_opts(&camera, RobustLoss::None);
            assert!(opts.fix_poses.is_empty(), "{sensor:?}");
        }
    }

    #[test]
    fn provenance_source_cases() {
        let source = |manual: &[&'static str], auto: &[&'static str]| {
            let mut p = Provenance::default();
            manual.iter().for_each(|f| p.note(f, true));
            auto.iter().for_each(|f| p.note(f, false));
            p.source()
        };
        assert_eq!(source(&[], &[]), "(empty)");
        assert_eq!(source(&["a"], &[]), "(manual: a)");
        assert_eq!(source(&[], &["b", "c"]), "(auto: b, c)");
        assert_eq!(source(&["a"], &["b"]), "(manual: a; auto: b)");
        let mut p = Provenance::default();
        p.note("b", false);
        p.held_at_zero(vec!["k1"]);
        p.held_at_zero(vec!["k1", "k2"]);
        assert_eq!(p.source(), "(auto: b; held at zero: k1, k2)");
    }

    #[test]
    fn intrinsics_k_matrix_layout() {
        let k = intrinsics_k_matrix(&FxFyCxCy {
            fx: 100.0,
            fy: 200.0,
            cx: 50.0,
            cy: 60.0,
        });
        assert_eq!(k[(0, 0)], 100.0);
        assert_eq!(k[(0, 1)], 0.0);
        assert_eq!(k[(0, 2)], 50.0);
        assert_eq!(k[(1, 1)], 200.0);
        assert_eq!(k[(1, 2)], 60.0);
        assert_eq!(k[(2, 2)], 1.0);
        assert_eq!(k[(1, 0)], 0.0);
        assert_eq!(k[(2, 0)], 0.0);
        assert_eq!(k[(2, 1)], 0.0);
    }
}
