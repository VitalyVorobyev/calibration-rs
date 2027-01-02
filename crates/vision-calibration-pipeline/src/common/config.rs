//! Shared config sub-structs embedded by grouped top-level `*Config` types.
//!
//! The same handful of concepts — per-camera linear init and refinement,
//! solver engine settings, robot-pose refinement, hand-eye linear init, the
//! rig stage — recur across the problem configs. This module holds the
//! single canonical definition of each; top-level `*Config` types embed them
//! as named groups (`intrinsics_init: IntrinsicsInitConfig`, `solver:
//! SolverConfig`, ...) instead of re-declaring the same fields flat.
//!
//! Per-problem defaults still differ (e.g. `SolverConfig::max_iters` is 50
//! for most solves but 120 for planar intrinsics, sized for a tilted
//! sensor's tilt valley) — that variation lives in each problem's own
//! `Default` impl, which overrides the field after `..Default::default()`.
//! The struct's own [`Default`] documents the plain value used when a
//! problem has no reason to deviate.

use serde::{Deserialize, Deserializer, Serialize};
use vision_calibration_core::{
    BlurSpread, CameraFix, CameraModelSpec, CorrespondenceView, FixedParams, MIN_BLUR_SPREAD,
    ProjectionKind, RunControl, SensorKind, TargetCover,
};
use vision_calibration_dataset::{LaserScatter, TargetCoverSpec};
use vision_calibration_linear::extrinsics::RobustMeanOptions;
use vision_calibration_linear::handeye::HandeyeMethod;
use vision_calibration_linear::prelude::{
    DistortionFitOptions, EquidistantInitOptions, IterativeIntrinsicsOptions,
};
use vision_calibration_optim::{
    BackendSolveOptions, DistortionKind, HandeyeMode, LaserlineResidualType, RobustLoss,
};

use super::former_backend;

/// Fixed iteration count for the inner Brown-Conrady distortion fit loop.
///
/// Shared by every [`IntrinsicsInitConfig::iterative_opts`] /
/// [`IntrinsicsInitConfig::distortion_fit_opts`] call site — never
/// user-configurable, so it lives as a single named constant rather than a
/// copy-pasted literal `8`.
const DISTORTION_FIT_ITERS: u32 = 8;

/// The camera model a workflow calibrates, and which of its parameters stay
/// fixed.
///
/// The model names one kind per slot — projection, distortion and sensor —
/// so a tilted (Scheimpflug) sensor is a value of `model.sensor`, not a
/// separate workflow. Behaviour that depends on the sensor (default fix
/// lists, the linear stage's tangential terms, the tilt multi-start) follows
/// from the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct CameraConfig {
    /// The camera model, one kind per slot. Default: pinhole projection,
    /// Brown-Conrady (`k1, k2, k3, p1, p2`) distortion and an identity
    /// (untilted) sensor — the model every workflow accepts.
    pub model: CameraModelSpec,
    /// Parameters held fixed during the non-linear solve, named per slot
    /// (`{"intrinsics": ["cx", "cy"], "distortion": ["k3"], "sensor":
    /// ["tilt_y"]}`). A slot left out keeps the model's default: `k3` for
    /// Brown-Conrady, and everything but the low-order radial terms (`k1`,
    /// `k2`; the division model's `lambda`) under a Scheimpflug sensor,
    /// because tangential and higher-order terms trade off against the tilt.
    /// A distortion coefficient held here keeps its value from the
    /// distortion seed; without a seed it is zero. An unknown name is a
    /// configuration error.
    #[serde(default)]
    pub fix: CameraFix,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            model: CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
            fix: CameraFix::default(),
        }
    }
}

impl CameraConfig {
    /// A camera of `model` with the model's default fix lists.
    pub fn new(model: CameraModelSpec) -> Self {
        Self {
            model,
            fix: CameraFix::default(),
        }
    }

    /// Check the workflows can calibrate the model: the fix lists name
    /// parameters of it, and a free Scheimpflug tilt comes with a
    /// distortion to determine it.
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidInput`] naming the unsupported projection, the
    /// unknown parameter or the undetermined tilt.
    pub fn validate(&self) -> Result<(), crate::Error> {
        check_camera("camera", self.model, &self.fix)
    }

    /// [`Self::validate`], for a single camera calibrated from its own
    /// views.
    ///
    /// # Errors
    ///
    /// See [`Self::validate`].
    pub(crate) fn validate_single_camera(&self) -> Result<(), crate::Error> {
        self.validate()
    }
}

/// Check one camera's model and fix lists: the projection is one the
/// workflows calibrate, the fix lists name parameters of the model, and a
/// free Scheimpflug tilt has a distortion model to determine it. `field`
/// names the configuration field in the errors.
fn check_camera(field: &str, model: CameraModelSpec, fix: &CameraFix) -> Result<(), crate::Error> {
    check_projection(field, model)?;
    let fixed = fix
        .resolve(model)
        .map_err(|e| crate::Error::invalid_input(format!("{field}.fix: {e}")))?;
    check_tilt_distortion(field, model, &fixed)
}

/// A free Scheimpflug tilt needs a lens distortion to be determined: without
/// distortion a tilted camera is exactly a pinhole with a shifted principal
/// point and rotated poses, from any view geometry, in a rig or a hand-eye
/// as well (the rotation goes into the extrinsics or the hand-eye). A model
/// without distortion is refused here; distortion that is all held is
/// checked when the solve is set up, where its values are known (held at
/// known non-zero values it does determine the tilt).
fn check_tilt_distortion(
    field: &str,
    model: CameraModelSpec,
    fixed: &FixedParams,
) -> Result<(), crate::Error> {
    let tilt_free = (0..model.sensor.dim()).any(|i| !fixed.sensor.contains(&i));
    if model.sensor == SensorKind::Scheimpflug
        && model.distortion == DistortionKind::None
        && tilt_free
    {
        return Err(crate::Error::invalid_input(format!(
            "{field}: a Scheimpflug tilt cannot be estimated without lens distortion (with \
             none, a tilt is a rotation of the poses and a shift of the principal point); \
             give the camera a distortion model with a free radial term (`k1`), or hold \
             the tilt (fix the sensor's `tilt_x` and `tilt_y`)"
        )));
    }
    Ok(())
}

/// One camera of a rig whose model differs from the rig's `camera`, so a
/// rig can mix lenses (a tilted laser camera beside a frontal one, a fisheye
/// beside a narrow lens).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct CameraOverride {
    /// Index of the camera in the rig (`0..num_cameras`).
    pub camera: usize,
    /// The camera's model, one kind per slot.
    pub model: CameraModelSpec,
    /// Parameters held fixed during the non-linear solves, named per slot;
    /// a slot left out keeps the model's default (see [`CameraConfig::fix`]).
    #[serde(default)]
    pub fix: CameraFix,
}

impl CameraOverride {
    /// Camera `camera` with `model` and the model's default fix lists.
    pub fn new(camera: usize, model: CameraModelSpec) -> Self {
        Self {
            camera,
            model,
            fix: CameraFix::default(),
        }
    }
}

/// The configuration of rig camera `index`: its override if `overrides` has
/// one, otherwise the rig's `camera`.
pub(crate) fn rig_camera_for(
    camera: &CameraConfig,
    overrides: &[CameraOverride],
    index: usize,
) -> CameraConfig {
    overrides.iter().find(|o| o.camera == index).map_or_else(
        || camera.clone(),
        |o| CameraConfig {
            model: o.model,
            fix: o.fix.clone(),
        },
    )
}

/// Check a rig's camera configuration: every fix list names parameters of
/// its model, and no camera is overridden twice.
///
/// # Errors
///
/// [`crate::Error::InvalidInput`] naming the field.
pub(crate) fn validate_rig_cameras(
    camera: &CameraConfig,
    overrides: &[CameraOverride],
) -> Result<(), crate::Error> {
    camera.validate()?;
    for (i, o) in overrides.iter().enumerate() {
        if overrides[..i].iter().any(|prev| prev.camera == o.camera) {
            return Err(crate::Error::invalid_input(format!(
                "camera_overrides: camera {} is listed twice",
                o.camera
            )));
        }
        check_camera(&format!("camera_overrides[{i}]"), o.model, &o.fix)?;
    }
    Ok(())
}

/// Check that `loss` has a finite positive scale (or is `None`).
pub(crate) fn validate_robust_loss(loss: RobustLoss, field: &str) -> Result<(), crate::Error> {
    let (name, scale) = match loss {
        RobustLoss::None => return Ok(()),
        RobustLoss::Huber { scale } => ("huber", scale),
        RobustLoss::Cauchy { scale } => ("cauchy", scale),
        RobustLoss::Arctan { scale } => ("arctan", scale),
        _ => return Ok(()),
    };
    if !(scale.is_finite() && scale > 0.0) {
        return Err(crate::Error::invalid_input(format!(
            "{field} ({name}): scale must be finite and positive, got {scale}"
        )));
    }
    Ok(())
}

/// Check the workflows have an initializer for `model`: Zhang's method for
/// a pinhole camera (untilted or Scheimpflug), the bearing-based fisheye
/// initializer for an untilted equidistant one. Any other combination is
/// rejected before any work rather than initialized as something it is not.
fn check_projection(field: &str, model: CameraModelSpec) -> Result<(), crate::Error> {
    match (model.projection, model.sensor) {
        (ProjectionKind::Pinhole, _) | (ProjectionKind::Equidistant, SensorKind::Identity) => {
            Ok(())
        }
        (ProjectionKind::Equidistant, sensor) => Err(crate::Error::invalid_input(format!(
            "{field}.model: the workflows have no initializer for an equidistant camera with \
             a {sensor:?} sensor"
        ))),
        (other, _) => Err(crate::Error::invalid_input(format!(
            "{field}.model: the workflows have no initializer for the {other:?} projection"
        ))),
    }
}

/// Check the laser residual `residual` (the config field `field`) fits a
/// camera of `model`: the line-distance residual measures how far a laser
/// pixel lies from the laser line's image, which is a straight line only
/// under a projection that images lines as lines.
///
/// # Errors
///
/// [`crate::Error::InvalidInput`] naming the field for a line-distance
/// residual on any other projection.
pub(crate) fn check_laser_residual(
    residual: LaserlineResidualType,
    model: CameraModelSpec,
    field: &str,
) -> Result<(), crate::Error> {
    if residual == LaserlineResidualType::LineDistNormalized && !model.projection.preserves_lines()
    {
        return Err(crate::Error::invalid_input(format!(
            "{field}: the line-distance laser residual needs straight laser lines in the \
             image, which the {:?} projection bends; use point_to_plane",
            model.projection
        )));
    }
    Ok(())
}

/// Check every override names a camera of a rig of `num_cameras`.
///
/// # Errors
///
/// [`crate::Error::InvalidInput`] naming the out-of-range camera.
pub(crate) fn validate_rig_camera_indices(
    overrides: &[CameraOverride],
    num_cameras: usize,
) -> Result<(), crate::Error> {
    match overrides.iter().find(|o| o.camera >= num_cameras) {
        Some(o) => Err(crate::Error::invalid_input(format!(
            "camera_overrides: camera {} is out of range (num_cameras = {num_cameras})",
            o.camera
        ))),
        None => Ok(()),
    }
}

/// Per-camera linear-initialization stage (Zhang's method + iterative
/// Brown-Conrady distortion fit).
///
/// Shared by every intrinsics-bearing problem's `intrinsics_init` config
/// group.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct IntrinsicsInitConfig {
    /// Rounds of the linear intrinsics bootstrap: each fits the distortion
    /// with the current intrinsics matrix, undistorts the corners and
    /// re-estimates the matrix from them. Valid range: 1 or more (0 is a
    /// configuration error). Default 2: one distortion fit and one
    /// re-estimate of the matrix remove most of the bias distortion puts
    /// in Zhang's method; more rounds change the start little, and the
    /// non-linear solves refine it anyway.
    pub iterations: usize,
    /// Hold `k3` at zero in the linear stage even where the camera's
    /// non-linear solves estimate it (default `true`: a sixth-order term
    /// fitted linearly overfits typical data, and the solve that frees it
    /// starts it from zero).
    ///
    /// Which terms the linear stage fits otherwise follows the camera: a
    /// `k3`, `p1` or `p2` the camera holds fixed, or its model lacks, stays
    /// at zero, and so do the tangential terms of a camera whose tilt is
    /// estimated; `k1` and `k2` follow `hold_fixed_k1_k2`.
    pub fix_k3: bool,
    /// Hold in the linear stage each `k1`, `k2` that `camera.fix.distortion`
    /// holds: at the value of that name in the distortion seed when a seed
    /// gives one, else at zero. A camera without a distortion model has both
    /// at zero; one whose model has other terms instead (the division model)
    /// is not affected. Zhang's method, or for a fisheye camera the
    /// bearing-based initializer, then estimates the intrinsics under the
    /// distortion the non-linear solves start from and keep.
    ///
    /// Default `true`, also for a config without the key. With `false`, a
    /// pinhole camera's terms are fitted linearly like free ones, and one
    /// held without a seed stays at that fit, which can be far from the
    /// lens; a fisheye (Kannala-Brandt) camera's initializer holds them at
    /// zero, seed or not.
    ///
    /// The planar Scheimpflug warm start from a seeded tilt and focal
    /// length chooses its own leading radial start and is not affected.
    /// `k3` and `k4` of a fisheye seed do not reach the linear stage.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub hold_fixed_k1_k2: bool,
}

/// Serde predicate: skip a flag at its default, `true`.
fn is_true(value: &bool) -> bool {
    *value
}

impl Default for IntrinsicsInitConfig {
    fn default() -> Self {
        Self {
            iterations: 2,
            fix_k3: true,
            hold_fixed_k1_k2: true,
        }
    }
}

impl IntrinsicsInitConfig {
    /// Check the stage as the `intrinsics_init` group of a config.
    pub(crate) fn validate(&self) -> Result<(), crate::Error> {
        if self.iterations == 0 {
            return Err(crate::Error::invalid_input(
                "intrinsics_init.iterations must be positive",
            ));
        }
        Ok(())
    }

    /// Convert to `vision-calibration-linear`'s
    /// [`IterativeIntrinsicsOptions`], the shape every per-camera Zhang's
    /// method bootstrap consumes.
    ///
    /// `iterations_override` — when `Some`, overrides `self.iterations`
    /// (used by step functions that accept a per-call `IntrinsicsInitOptions`
    /// override, e.g. `RigExtrinsicsProblem::step_intrinsics_init_all`).
    /// `None` uses the config's own `iterations` verbatim (the shape
    /// problems without a step-level override need).
    ///
    /// `camera` is the camera being initialized, with the fix lists its
    /// non-linear solves apply; it sets which distortion terms the linear
    /// stage fits ([`Self::distortion_fit_opts`]).
    pub(crate) fn iterative_opts(
        &self,
        iterations_override: Option<usize>,
        camera: &CameraConfig,
    ) -> IterativeIntrinsicsOptions {
        let mut opts = IterativeIntrinsicsOptions::default();
        opts.iterations = iterations_override.unwrap_or(self.iterations);
        opts.distortion_opts = self.distortion_fit_opts(camera);
        opts
    }

    /// The linear stage's distortion-fit options for `camera`, shared by
    /// every intrinsics bootstrap, including the Scheimpflug linear-init
    /// path (which builds a different top-level options struct and so
    /// cannot use [`Self::iterative_opts`] directly).
    ///
    /// The linear stage fits a Brown-Conrady term only if the camera's
    /// model has it and its distortion fix list (the model's default when
    /// unset) does not hold it. A term the non-linear solves hold keeps its
    /// initial value, so a linearly fitted one would stay at that fit
    /// rather than at zero. On top of that:
    /// - `k3` is held under [`Self::fix_k3`];
    /// - the tangential pair is held while the solves estimate a sensor
    ///   tilt: the two trade off in the linear fit, so the pair starts at
    ///   zero and the non-linear solve, which separates them, moves it when
    ///   the camera frees it;
    /// - the pair is fitted only when both terms are free, since the linear
    ///   fit has no single-term option;
    /// - under [`Self::hold_fixed_k1_k2`], a `k1` or `k2` the camera holds is
    ///   held at zero (the bootstrap replaces the zero with a distortion
    ///   seed's value of that name). So are both for a camera without
    ///   distortion, but not for a model with other terms, such as the
    ///   division model: there the linear `k1`, `k2` absorb distortion that
    ///   the model's own term takes up in the solves.
    pub(crate) fn distortion_fit_opts(&self, camera: &CameraConfig) -> DistortionFitOptions {
        let free = |n: &str| camera.fits_distortion_term(n);
        let held_at_zero = |n: &str| self.holds_radial_term(camera, n).then_some(0.0);
        let mut opts = DistortionFitOptions::default();
        opts.fix_k3 = self.fix_k3 || !free("k3");
        opts.fix_tangential = camera.estimates_tilt() || !(free("p1") && free("p2"));
        opts.fixed_k1 = held_at_zero("k1");
        opts.fixed_k2 = held_at_zero("k2");
        opts.iters = DISTORTION_FIT_ITERS;
        opts
    }

    /// Whether [`Self::hold_fixed_k1_k2`] keeps the linear stage from fitting
    /// `name`, `k1` or `k2`, for `camera`.
    fn holds_radial_term(&self, camera: &CameraConfig, name: &str) -> bool {
        let model = camera.model.distortion;
        self.hold_fixed_k1_k2
            && !camera.fits_distortion_term(name)
            && (model == DistortionKind::None || model.param_names().contains(&name))
    }

    /// Whether [`Self::hold_fixed_k1_k2`] changes anything for `camera`.
    pub(crate) fn holds_radial_terms(&self, camera: &CameraConfig) -> bool {
        ["k1", "k2"]
            .iter()
            .any(|name| self.holds_radial_term(camera, name))
    }

    /// The per-camera linear-init options for `camera`: Zhang's method with
    /// its distortion fit ([`Self::iterative_opts`]) for a pinhole camera,
    /// and the Kannala-Brandt coefficients the fisheye initializer fits —
    /// `k1`, `k2` unless the camera holds them — with, under
    /// [`Self::hold_fixed_k1_k2`], the held ones at the distortion seed's
    /// values.
    pub(crate) fn camera_init_opts(
        &self,
        iterations_override: Option<usize>,
        camera: &CameraConfig,
    ) -> CameraInitOptions {
        CameraInitOptions {
            pinhole: self.iterative_opts(iterations_override, camera),
            fisheye: EquidistantInitOptions::new(
                camera.fits_distortion_term("k1"),
                camera.fits_distortion_term("k2"),
            ),
            fisheye_holds_seed: self.hold_fixed_k1_k2,
        }
    }
}

/// One camera's linear-init options, per initializer; the camera's
/// projection picks which applies.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CameraInitOptions {
    /// Zhang's method and the Brown-Conrady fit (pinhole projection).
    pub pinhole: IterativeIntrinsicsOptions,
    /// The bearing-based fisheye initializer (equidistant projection).
    pub fisheye: EquidistantInitOptions,
    /// Whether the fisheye initializer holds the `k1`, `k2` it does not fit
    /// at the distortion seed's values rather than at zero
    /// ([`IntrinsicsInitConfig::hold_fixed_k1_k2`]).
    pub fisheye_holds_seed: bool,
}

impl CameraInitOptions {
    /// The `k1`, `k2` of `model` that the linear stage holds, not fits. They
    /// stay at the distortion seed's values, or at zero without one.
    pub(crate) fn held_radial(&self, model: CameraModelSpec) -> Vec<&'static str> {
        let (k1, k2) = match model.projection {
            ProjectionKind::Equidistant => (!self.fisheye.fit_k1, !self.fisheye.fit_k2),
            _ => {
                let fit = &self.pinhole.distortion_opts;
                (fit.fixed_k1.is_some(), fit.fixed_k2.is_some())
            }
        };
        let terms = model.distortion.param_names();
        [("k1", k1), ("k2", k2)]
            .into_iter()
            .filter(|(name, held)| *held && terms.contains(name))
            .map(|(name, _)| name)
            .collect()
    }
}

impl CameraConfig {
    /// Whether a linear stage may fit distortion term `name`: the model has
    /// it and its fix list (the model's default when unset) does not hold it.
    /// A term the non-linear solves hold keeps its initial value, so a
    /// linearly fitted one would stay at that fit rather than at zero.
    pub(crate) fn fits_distortion_term(&self, name: &str) -> bool {
        self.model.distortion.param_names().contains(&name)
            && !held(
                &self.fix.distortion,
                self.model.default_fix().distortion,
                name,
            )
    }

    /// Whether the non-linear solves estimate a sensor tilt.
    fn estimates_tilt(&self) -> bool {
        let default = self.model.default_fix().sensor;
        self.model
            .sensor
            .param_names()
            .iter()
            .any(|n| !held(&self.fix.sensor, default.clone(), n))
    }
}

/// Whether a fix list (`default` when unset) holds `name`.
fn held(list: &Option<Vec<String>>, default: Option<Vec<String>>, name: &str) -> bool {
    list.clone()
        .or(default)
        .is_some_and(|l| l.iter().any(|h| h == name))
}

/// The solver engine: iteration budget and verbosity, shared by
/// every problem's non-linear stages.
///
/// It holds engine settings only. What a stage minimizes — its robust losses
/// and weights — belongs to the stage's own group (`optimize`,
/// `intrinsics_optimize`, `rig`, `handeye_optimize`, `joint_optimize`), named
/// by the residual family it applies to (`reprojection_loss`,
/// `laser_loss`).
///
/// `max_iters` has no single workspace-wide default — problems override it
/// per solve-stage cost. Documented per-problem defaults: 50 standard; 120
/// for planar intrinsics (sized for a tilted sensor's tilt valley; the
/// solver stops at convergence, so the cap only bounds runs that do not
/// converge); 30 for a warm-started joint
/// rig+hand-eye+laser polish; 200 for the rig-laserline frozen-geometry
/// stage (cheap 1-DOF-per-view problem). This struct's own [`Default`] is
/// 50 — the plain value used by problems with no reason to deviate.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    /// Iteration cap of the Levenberg–Marquardt solve. Valid range: 1 or
    /// more (0 is a configuration error). The solver stops at convergence,
    /// so the cap only bounds a solve that does not converge; each problem
    /// sizes its default to its stage's cost (50 for most solves, 120 for
    /// planar intrinsics, 30 for the warm-started joint laser stage, 200
    /// for the rig-laserline plane stage — see the type's documentation).
    pub max_iters: usize,
    /// Verbosity level (0 = silent, 1 = summary, 2+ = detailed).
    pub verbosity: usize,
}

/// Reads the `backend` of 1.x too, and ignores it.
impl<'de> Deserialize<'de> for SolverConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SolverConfig", deny_unknown_fields)]
        struct Read {
            max_iters: usize,
            verbosity: usize,
            #[serde(default, deserialize_with = "former_backend::read")]
            backend: (),
        }
        let Read {
            max_iters,
            verbosity,
            backend: (),
        } = Read::deserialize(deserializer)?;
        Ok(Self {
            max_iters,
            verbosity,
        })
    }
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            max_iters: 50,
            verbosity: 0,
        }
    }
}

impl SolverConfig {
    /// Check the stage as the `solver` group of a config.
    pub(crate) fn validate(&self) -> Result<(), crate::Error> {
        if self.max_iters == 0 {
            return Err(crate::Error::invalid_input(
                "solver.max_iters must be positive",
            ));
        }
        Ok(())
    }

    /// The solver options this stage runs with, reporting to and polled
    /// through `control` (the session's). A step that adjusts them (an
    /// iteration budget, say) overrides fields of this value, so the control
    /// always comes from the session.
    pub(crate) fn backend_options(&self, control: &RunControl) -> BackendSolveOptions {
        BackendSolveOptions {
            max_iters: self.max_iters,
            verbosity: self.verbosity,
            control: control.clone(),
            ..BackendSolveOptions::default()
        }
    }

    /// [`Self::backend_options`] with a step's per-call overrides of the
    /// iteration budget and the verbosity.
    pub(crate) fn step_backend_options(
        &self,
        control: &RunControl,
        max_iters: Option<usize>,
        verbosity: Option<usize>,
    ) -> BackendSolveOptions {
        BackendSolveOptions {
            max_iters: max_iters.unwrap_or(self.max_iters),
            verbosity: verbosity.unwrap_or(self.verbosity),
            ..self.backend_options(control)
        }
    }
}

/// The per-camera intrinsics refinement stage (`intrinsics_optimize`): each
/// camera solved on its own views, before the joint stages.
///
/// Shared by the single-camera hand-eye and the two rig problems. The
/// stage's iteration budget comes from `solver`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct IntrinsicsOptimizeConfig {
    /// Robust loss on the target-corner reprojection residuals of this
    /// stage; its scale is in pixels. Default `none`: plain least squares,
    /// the maximum-likelihood estimate under Gaussian corner noise. The
    /// later stages have their own: a redescending loss (`cauchy`,
    /// `arctan`) needs a good start, so a convex `huber` here and the
    /// redescending one in the final stage is a sound pairing.
    pub reprojection_loss: RobustLoss,
}

/// Robot-pose refinement options for hand-eye bundle adjustment.
///
/// Shared by `SingleCamHandeyeConfig`, `HandeyeOptimizeConfig`, and the joint
/// rig+hand-eye+laser BA config (`JointOptimizeConfig`).
///
/// [`Refine`](Self::Refine) gives every view's measured robot pose an se(3)
/// correction in the gripper frame, `base_se3_gripper · exp(δ)`, under a
/// zero-mean prior (see [`RobotPosePrior`]). [`Exact`](Self::Exact) takes the
/// robot poses as exact. Serialized as `{"kind": "exact"}` or
/// `{"kind": "refine", "rot_sigma": …, "trans_sigma": …, "estimate_sigma": …}`.
/// The default is `Refine` with the default prior: robot pose errors are
/// rarely below the corner noise, and taking them as exact pushes them into
/// the camera parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RobotPoseConfig {
    /// The robot poses are taken as exact.
    Exact,
    /// Per-view se(3) corrections under the prior.
    Refine(RobotPosePrior),
}

impl Default for RobotPoseConfig {
    fn default() -> Self {
        Self::Refine(RobotPosePrior::default())
    }
}

impl RobotPoseConfig {
    /// Validate the prior when the poses are refined.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidInput`] naming the invalid field.
    pub fn validate(&self) -> Result<(), crate::Error> {
        match self {
            Self::Exact => Ok(()),
            Self::Refine(prior) => prior.validate(),
        }
    }

    /// The prior when the poses are refined.
    pub fn prior(&self) -> Option<&RobotPosePrior> {
        match self {
            Self::Exact => None,
            Self::Refine(prior) => Some(prior),
        }
    }

    /// `(refine, rot_sigma, trans_sigma, estimate_sigma,
    /// discount_view_scatter)` for the solver options, whose sigmas are
    /// ignored when not refining.
    pub(crate) fn solver_terms(&self) -> (bool, f64, f64, bool, bool) {
        let prior = self.prior().cloned().unwrap_or_default();
        (
            self.prior().is_some(),
            prior.rot_sigma,
            prior.trans_sigma,
            prior.estimate_sigma,
            prior.discount_view_scatter,
        )
    }
}

/// The robot's accuracy as a zero-mean prior on the per-view pose
/// corrections of [`RobotPoseConfig::Refine`].
///
/// The standard deviations are the tool's orientation error about each
/// gripper axis and its position error along each, the figures a robot's
/// accuracy is stated in. The prior is weighed against the corner residuals
/// at their noise level, which the solve estimates (one solve at 1 px, then
/// one from that solution at the noise its residuals show), so the result and
/// its covariance are the maximum-likelihood ones for a robot whose error has
/// these standard deviations. The covariance takes them as the robot's true
/// accuracy: state them, rather than leave a loose default, to get honest
/// hand-eye and target standard deviations.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct RobotPosePrior {
    /// Standard deviation of the tool's orientation error about each gripper
    /// axis (radians, > 0). Default 0.5°, a loose bound for an industrial
    /// arm.
    pub rot_sigma: f64,
    /// Standard deviation of the tool's position error along each gripper
    /// axis (metres, > 0). Default 1 mm, a loose bound for an industrial
    /// arm.
    pub trans_sigma: f64,
    /// Estimate the robot's error from the corrections, starting from
    /// `rot_sigma` and `trans_sigma`: each prior's variance factor is
    /// estimated from the corrections and their redundancy, and the solve
    /// repeats until it settles. The export reports the estimate
    /// (`robot_refinement.sigma`). On by default: the stated accuracy of an
    /// arm is rarely its error in one calibration, and a prior that is too
    /// loose or too tight misstates the hand-eye and target standard
    /// deviations. Off, `rot_sigma` and `trans_sigma` are taken as the
    /// robot's true accuracy.
    pub estimate_sigma: bool,
    /// With `estimate_sigma`, leave corner noise correlated within views out
    /// of the estimated robot error. Each correction carries the pose-like
    /// part of its view's corner noise; when the residuals are correlated
    /// within views (a significant view scatter), that part is larger than
    /// the independent-noise model says, and the plain estimate counts the
    /// excess as the robot's. With this option the excess is taken out at
    /// the view scatter's scale, measured on the shared parameters.
    ///
    /// It helps where the correlation shifts a view's corners in patches,
    /// as a detector bias over a tile of the board does: there the plain
    /// estimate can be several times the robot's error and the hand-eye
    /// leans on the corners more than it should. Where the corrections do
    /// not resolve the remaining robot error (by two standard errors over
    /// the views), the estimate stays at the largest robot error they
    /// cannot tell from none; where the noise would explain more than the
    /// corrections hold, nothing is taken out and the estimate is the plain
    /// one. `robot_refinement.unresolved` names the parts of the estimate
    /// that are such upper bounds.
    ///
    /// Off by default: the scale comes from the shared parameters, and how
    /// far it holds for the poses has been measured only on synthetic
    /// single-camera scenes. Requires `estimate_sigma`.
    #[serde(default)]
    pub discount_view_scatter: bool,
}

impl Default for RobotPosePrior {
    fn default() -> Self {
        Self {
            rot_sigma: 0.5_f64.to_radians(),
            trans_sigma: 1.0e-3,
            estimate_sigma: true,
            discount_view_scatter: false,
        }
    }
}

impl RobotPosePrior {
    /// A prior with the given standard deviations (radians, metres) and the
    /// default `estimate_sigma` (on).
    pub fn new(rot_sigma: f64, trans_sigma: f64) -> Self {
        Self {
            rot_sigma,
            trans_sigma,
            ..Self::default()
        }
    }

    /// Validate that `rot_sigma` and `trans_sigma` are finite and strictly
    /// positive, and that `discount_view_scatter` comes with
    /// `estimate_sigma`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidInput`] naming the invalid field.
    pub fn validate(&self) -> Result<(), crate::Error> {
        if !(self.rot_sigma.is_finite() && self.rot_sigma > 0.0) {
            return Err(crate::Error::invalid_input(
                "rot_sigma must be positive and finite",
            ));
        }
        if !(self.trans_sigma.is_finite() && self.trans_sigma > 0.0) {
            return Err(crate::Error::invalid_input(
                "trans_sigma must be positive and finite",
            ));
        }
        if self.discount_view_scatter && !self.estimate_sigma {
            return Err(crate::Error::invalid_input(
                "discount_view_scatter requires estimate_sigma",
            ));
        }
        Ok(())
    }
}

/// Hand-eye linear-initialization stage options.
///
/// Shared by every hand-eye problem's `handeye_init` config group.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct HandeyeInitConfig {
    /// Hand-eye mode: `eye_in_hand` or `eye_to_hand`.
    pub handeye_mode: HandeyeMode,
    /// The closed-form solver of the initialization: `tsai_lenz` (default),
    /// `park_martin`, `daniilidis` or `shah`. They differ in the accuracy of
    /// the starting point, not in where the bundle adjustment ends: on
    /// synthetic captures with robot rotations down to ±2° it converged from
    /// each. `daniilidis` is the most accurate rotation when the robot
    /// rotates by only a few degrees; `shah` estimates the fixed target
    /// (eye-in-hand) or camera (eye-to-hand) pose over all views, where the
    /// others close it through the first view.
    #[serde(default)]
    pub method: HandeyeMethod,
    /// Minimum rotation (degrees) between two views, in the robot and in the
    /// camera, for the pair to enter the linear solve; the pairs that clear
    /// it must rotate the robot about two non-parallel axes. Positive.
    /// Default 5°: smaller rotations amplify noise into the translation.
    pub min_motion_angle_deg: f64,
}

impl HandeyeInitConfig {
    /// Check the stage as the `handeye_init` group of a config.
    pub(crate) fn validate(&self) -> Result<(), crate::Error> {
        if !(self.min_motion_angle_deg.is_finite() && self.min_motion_angle_deg > 0.0) {
            return Err(crate::Error::invalid_input(
                "handeye_init.min_motion_angle_deg must be finite and positive",
            ));
        }
        Ok(())
    }
}

impl Default for HandeyeInitConfig {
    fn default() -> Self {
        Self {
            handeye_mode: HandeyeMode::EyeInHand,
            method: HandeyeMethod::TsaiLenz,
            min_motion_angle_deg: 5.0,
        }
    }
}

/// The rig stage: the reference-camera gauge, and the scope and loss of the
/// rig bundle adjustment.
///
/// The `rig` group of `RigExtrinsicsConfig` and `RigHandeyeConfig`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct RigConfig {
    /// Reference camera index for the rig frame (identity extrinsics).
    pub reference_camera_idx: usize,
    /// Refine per-camera intrinsics and distortion jointly with the rig in
    /// its bundle adjustment, holding the camera's `fix` lists. Default:
    /// `true`. Each camera's solve fits them from its own views only; the
    /// joint solve is the estimate that uses every view, and its covariance
    /// carries the intrinsics and their correlation with the extrinsics.
    /// Held fixed, the extrinsics' standard deviations are conditional on
    /// the intrinsics and understate the uncertainty (several-fold on real
    /// stereo rigs).
    pub refine_intrinsics: bool,
    /// Refine the sensor tilt of each Scheimpflug camera in the rig bundle
    /// adjustment, holding its `fix.sensor` list. Default: `true`, for the
    /// reason given on `refine_intrinsics`: a camera's own views pin its
    /// tilt poorly (it trades with the principal point), the views of the
    /// whole rig pin it several times better, and a tilt held at the
    /// per-camera estimate leaves its error in the focal length and the
    /// principal point while the covariance, conditional on the held tilt,
    /// understates their standard deviations several-fold. `false` holds
    /// the tilt at the per-camera estimate; the covariance then lists it as
    /// fixed. Cameras with an untilted sensor have no tilt.
    #[serde(default = "default_true")]
    pub refine_sensor: bool,
    /// Robust loss on the target-corner reprojection residuals of the rig
    /// bundle adjustment; its scale is in pixels. Default `none`.
    pub reprojection_loss: RobustLoss,
    /// How `step_rig_init` averages the per-camera target poses into the
    /// initial rig. The linear rig fit averages each camera link (the
    /// camera's pose relative to its neighbour toward the reference camera)
    /// over the views the two cameras share, and each view's rig-from-target
    /// pose over the cameras that see it. Default `mean`: the plain average
    /// of every sample. `robust` down-weights samples that disagree with the
    /// rest (Huber weights, optionally a rejection cutoff), so a few bad
    /// target poses do not pull the start of the rig bundle adjustment;
    /// its translation scale is in the target's point units and its
    /// rotation scale in radians.
    ///
    /// A seeded rig (`step_rig_init_with_seed`) skips the fit and this
    /// setting. An average of one or two samples cannot reject an outlier;
    /// with two, the robust result depends on their order. The Scheimpflug
    /// tilt recovery inside the per-camera intrinsics stage keeps the plain
    /// mean. Omitted from JSON when `mean`.
    #[serde(default, skip_serializing_if = "PoseAveraging::is_mean")]
    pub pose_averaging: PoseAveraging,
}

impl Default for RigConfig {
    fn default() -> Self {
        Self {
            reference_camera_idx: 0,
            refine_intrinsics: true,
            refine_sensor: true,
            reprojection_loss: RobustLoss::None,
            pose_averaging: PoseAveraging::Mean,
        }
    }
}

impl RigConfig {
    /// Check the stage as the `rig` group of a config: a robust
    /// `pose_averaging` has valid options.
    pub(crate) fn validate(&self) -> Result<(), crate::Error> {
        self.pose_averaging.validate("rig.pose_averaging")
    }
}

/// How the linear rig fit averages a set of pose samples: each camera link
/// over the views two cameras share, and each view's rig-from-target pose
/// over the cameras that see it (see [`RigConfig::pose_averaging`]).
///
/// In JSON, tagged by `kind`: `{"kind": "mean"}`, or `{"kind": "robust",
/// "rotation_scale": …, "translation_scale": …}` with the remaining
/// [`RobustMeanOptions`] fields optional.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum PoseAveraging {
    /// The plain average: the mean translation and the normalized mean
    /// quaternion of every sample.
    #[default]
    Mean,
    /// The Huber-weighted average from the medoid of the samples, with an
    /// optional rejection cutoff.
    Robust(RobustMeanOptions),
}

impl PoseAveraging {
    /// Whether this is the plain mean, the default.
    pub fn is_mean(&self) -> bool {
        matches!(self, Self::Mean)
    }

    /// Check the robust options, naming `field` in the error.
    pub(crate) fn validate(&self, field: &str) -> Result<(), crate::Error> {
        match self {
            Self::Mean => Ok(()),
            Self::Robust(options) => options.validate().map_err(|e| {
                let reason = match e {
                    vision_calibration_linear::Error::InvalidInput { reason } => reason,
                    other => other.to_string(),
                };
                crate::Error::invalid_input(format!("{field} (robust): {reason}"))
            }),
        }
    }
}

/// Serde default of a flag that is on unless the config says otherwise.
pub(crate) fn default_true() -> bool {
    true
}

/// Check the laser apexes a workflow was given against where its laser
/// lines scatter, and return the ones the fit uses: `Some` for a line on
/// the pattern under a cover ([`LaserScatter::Pattern`]), which needs one
/// apex per camera; `None` on any other surface, where only a bend uses
/// them ([`bend_laser_apexes`]). `field` names the config field in errors; `num_cameras` is
/// checked when known.
///
/// # Errors
///
/// [`crate::Error::InvalidInput`] for an apex that is not finite, a count
/// other than `num_cameras`, and a pattern scatter without apexes.
pub(crate) fn pattern_laser_apexes(
    laser_scatter: Option<LaserScatter>,
    apexes: &[[f64; 3]],
    num_cameras: Option<usize>,
    field: &str,
) -> Result<Option<Vec<[f64; 3]>>, crate::Error> {
    if let Some((i, apex)) = apexes
        .iter()
        .enumerate()
        .find(|(_, apex)| !apex.iter().all(|v| v.is_finite()))
    {
        return Err(crate::Error::invalid_input(format!(
            "{field}: apex {i} must be finite, got {apex:?}"
        )));
    }
    if let Some(n) = num_cameras
        && !apexes.is_empty()
        && apexes.len() != n
    {
        return Err(crate::Error::invalid_input(format!(
            "{field}: {} apexes for {n} cameras; give one per camera, in its frame",
            apexes.len()
        )));
    }
    if laser_scatter != Some(LaserScatter::Pattern) {
        return Ok(None);
    }
    if apexes.is_empty() {
        return Err(crate::Error::invalid_input(format!(
            "{field}: a laser line that scatters on the pattern under a cover \
             (`laser_scatter: pattern`) needs the apex of each laser's fan, in its camera's \
             frame in metres: the sheet refracts entering the cover and a fan does not stay \
             a plane there. A few millimetres are enough; there is no default"
        )));
    }
    Ok(Some(apexes.to_vec()))
}

/// The laser apexes a fit of the bend of the lasers' sheets uses:
/// `apexes`, checked by [`pattern_laser_apexes`], when `estimate_bend` asks
/// for one, else `None`. `field` names the config field in errors.
///
/// # Errors
///
/// [`crate::Error::InvalidInput`] for a bend asked without apexes.
pub(crate) fn bend_laser_apexes(
    estimate_bend: bool,
    apexes: &[[f64; 3]],
    field: &str,
) -> Result<Option<Vec<[f64; 3]>>, crate::Error> {
    if !estimate_bend {
        return Ok(None);
    }
    if apexes.is_empty() {
        return Err(crate::Error::invalid_input(format!(
            "{field}: estimating the bend of a laser's sheet (`optimize.estimate_bend`) needs \
             the apex of each laser's fan, in its camera's frame in metres: the bend is an \
             angle seen from there. A few millimetres are enough; there is no default"
        )));
    }
    Ok(Some(apexes.to_vec()))
}

/// Check that the shape of a laser's sheet is asked for beside its bend.
///
/// # Errors
///
/// [`crate::Error::InvalidInput`] for `estimate_shape` without
/// `estimate_bend`.
pub(crate) fn check_estimate_shape(
    estimate_shape: bool,
    estimate_bend: bool,
) -> Result<(), crate::Error> {
    if estimate_shape && !estimate_bend {
        return Err(crate::Error::invalid_input(
            "optimize.estimate_shape without optimize.estimate_bend: the shape of a laser's \
             sheet is what the bend leaves; set both",
        ));
    }
    Ok(())
}

/// The calibration target beyond its nominal points: what the cameras see
/// of it. Default: the pattern seen directly, each feature observed where
/// its point projects.
///
/// The `target` group of the configs of the workflows that support it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct TargetConfig {
    /// A transparent plane-parallel layer over the pattern, such as the
    /// front glass of a display the pattern is shown on. Every camera then
    /// sees each feature displaced by refraction toward its own foot point
    /// on the target. Default: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover: Option<TargetCoverSpec>,
    /// Model each feature's observed centre as shifted by its blur: every
    /// camera gets a shift `c = (u, v)` per pixel of blur width, and a
    /// feature of blur width `σ` is predicted at its projection plus `σ·c`.
    /// The shift is a property of the camera with this target and detector,
    /// not of the camera model: it is estimated by each camera's solve and
    /// exported beside the cameras (`blur_shift`, or `blur_shifts` with one
    /// per camera in a rig), with its standard deviation in the covariance
    /// (`blur_shift.u`, `blur_shift.v`; `cam<i>.blur_shift.u` in a rig).
    ///
    /// Every feature needs a measured blur (ring-grid photometric centres
    /// and chessboard corners carry one), and a camera's blur widths must
    /// vary by at least 5 % of their mean: at one common blur the shift is
    /// a principal-point shift. Either failure is an error before any
    /// solve. Default: none, every feature observed where its point
    /// projects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shift: Option<BlurShiftConfig>,
}

impl TargetConfig {
    /// This target seen through `cover` (see [`Self::cover`]).
    pub fn with_cover(mut self, cover: TargetCoverSpec) -> Self {
        self.cover = Some(cover);
        self
    }

    /// This target with each feature's observed centre shifted by its blur
    /// (see [`Self::blur_shift`]).
    pub fn with_blur_shift(mut self, blur_shift: BlurShiftConfig) -> Self {
        self.blur_shift = Some(blur_shift);
        self
    }

    /// Whether this is the default: the pattern seen directly, each feature
    /// observed where its point projects.
    pub fn is_default(&self) -> bool {
        self.cover.is_none() && self.blur_shift.is_none()
    }

    /// Check that camera `camera`'s views can carry a blur shift, when the
    /// config models one: every feature has a blur, and the blur widths vary
    /// by at least [`MIN_BLUR_SPREAD`] of their mean.
    ///
    /// # Errors
    ///
    /// [`crate::Error::MissingBlur`] or [`crate::Error::BlurShiftUnobservable`].
    pub(crate) fn check_blur_shift_views<'a>(
        &self,
        camera: usize,
        views: impl IntoIterator<Item = &'a CorrespondenceView>,
    ) -> Result<(), crate::Error> {
        if self.blur_shift.is_none() {
            return Ok(());
        }
        let spread = BlurSpread::of(views);
        if spread.without_blur > 0 {
            return Err(crate::Error::MissingBlur {
                camera,
                without: spread.without_blur,
                total: spread.without_blur + spread.with_blur,
            });
        }
        if spread.relative < MIN_BLUR_SPREAD {
            return Err(crate::Error::BlurShiftUnobservable {
                camera,
                relative_spread: spread.relative,
                min: MIN_BLUR_SPREAD,
            });
        }
        Ok(())
    }

    /// Validate the cover, if any.
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidInput`] naming the invalid field.
    pub fn validate(&self) -> Result<(), crate::Error> {
        match &self.cover {
            Some(cover) => cover
                .check()
                .map_err(|reason| crate::Error::invalid_input(format!("target.cover.{reason}"))),
            None => Ok(()),
        }
    }

    /// The cover the solves start from: the stated thickness, or the initial
    /// value of an estimated one.
    pub(crate) fn initial_cover(&self) -> Option<TargetCover> {
        self.cover.as_ref().map(|c| {
            TargetCover::new(c.initial_thickness_m(), c.refractive_index)
                .expect("a validated cover spec is a valid cover")
        })
    }

    /// Where a laser line on the cover scatters, as the cover declares it.
    pub(crate) fn laser_scatter(&self) -> Option<LaserScatter> {
        self.cover.as_ref().and_then(|c| c.laser_scatter)
    }

    /// `Err` when the config has a cover that does not say where a laser
    /// line scatters on it: `workflow` fits laser lines and has no default.
    pub(crate) fn require_laser_scatter(&self, field: &str) -> Result<(), crate::Error> {
        if self.cover.is_some() && self.laser_scatter().is_none() {
            return Err(crate::Error::invalid_input(format!(
                "{field}.cover.laser_scatter: a laser line on a covered target needs where it \
                 scatters (`cover_top`, on the cover's top surface, or `pattern`, on the \
                 pattern under it); there is no default"
            )));
        }
        Ok(())
    }

    /// Whether the cover's thickness is estimated.
    pub(crate) fn estimates_cover_thickness(&self) -> bool {
        self.cover
            .as_ref()
            .is_some_and(TargetCoverSpec::is_estimated)
    }

    /// `Err` when the config models a blur shift: `workflow` does not
    /// support one.
    pub(crate) fn refuse_blur_shift(&self, workflow: &str) -> Result<(), crate::Error> {
        if self.blur_shift.is_some() {
            return Err(crate::Error::invalid_input(format!(
                "target.blur_shift: {workflow} does not support a blur shift"
            )));
        }
        Ok(())
    }

    /// `Err` when the thickness is to be estimated: a workflow whose views
    /// each come from one camera cannot observe it (each view's pose takes
    /// up almost all of the refraction).
    pub(crate) fn require_stated_thickness(&self, workflow: &str) -> Result<(), crate::Error> {
        if self.estimates_cover_thickness() {
            return Err(crate::Error::invalid_input(format!(
                "target.cover.thickness: {workflow} cannot estimate a cover's thickness (one \
                 camera's views do not determine it); state it (`kind: stated`)"
            )));
        }
        Ok(())
    }
}

/// The blur shift of a target's features: each feature's observed centre
/// moves by `σ·c` with its blur width `σ`, `c` estimated per camera; see
/// [`TargetConfig::blur_shift`].
///
/// In JSON / TOML: `{}`. It has no options yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct BlurShiftConfig {}

impl BlurShiftConfig {
    /// Estimate each camera's blur shift.
    pub fn new() -> Self {
        Self {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intrinsics_init_config_default() {
        let cfg = IntrinsicsInitConfig::default();
        assert_eq!(cfg.iterations, 2);
        assert!(cfg.fix_k3);
    }

    fn camera(distortion: DistortionKind, sensor: SensorKind) -> CameraConfig {
        CameraConfig::new(CameraModelSpec::pinhole(distortion, sensor))
    }

    #[test]
    fn a_free_tilt_without_a_distortion_model_is_refused_in_every_camera_config() {
        let tilted_plain = camera(DistortionKind::None, SensorKind::Scheimpflug);
        let err = tilted_plain.validate().unwrap_err().to_string();
        assert!(err.contains("without lens distortion"), "{err}");
        assert!(err.contains("`k1`") && err.contains("tilt_x"), "{err}");
        // A rig override is checked alike.
        let override_ = CameraOverride::new(1, tilted_plain.model);
        let err = validate_rig_cameras(&CameraConfig::default(), &[override_])
            .unwrap_err()
            .to_string();
        assert!(err.contains("camera_overrides[0]"), "{err}");
        // With the tilt held, a model without distortion is a pinhole.
        let mut held = tilted_plain;
        held.fix.sensor = Some(vec!["tilt_x".into(), "tilt_y".into()]);
        held.validate().unwrap();
        // One tilt component free is still a free tilt.
        held.fix.sensor = Some(vec!["tilt_x".into()]);
        assert!(held.validate().is_err());
    }

    #[test]
    fn the_linear_stage_fits_only_what_the_camera_estimates() {
        let cfg = IntrinsicsInitConfig::default();
        let opts = |c: &CameraConfig| {
            let o = cfg.distortion_fit_opts(c);
            (o.fix_k3, o.fix_tangential)
        };
        // Default fix lists: an untilted camera fits p1, p2; a tilted one,
        // whose default list holds them, does not.
        let frontal = camera(DistortionKind::BrownConrady5, SensorKind::Identity);
        assert_eq!(opts(&frontal), (true, false));
        let tilted = camera(DistortionKind::BrownConrady5, SensorKind::Scheimpflug);
        assert_eq!(opts(&tilted), (true, true));
        // A camera holding p1, p2 keeps them at zero in the linear stage.
        let mut held = frontal.clone();
        held.fix.distortion = Some(vec!["k3".into(), "p1".into(), "p2".into()]);
        assert_eq!(opts(&held), (true, true));
        // One held term is enough: the linear fit has no single-term option.
        held.fix.distortion = Some(vec!["p2".into()]);
        assert_eq!(opts(&held), (true, true));
        // A tilted camera that frees them still starts them at zero while
        // its tilt is estimated, and fits them once the tilt is held.
        let mut freed = tilted.clone();
        freed.fix.distortion = Some(Vec::new());
        assert_eq!(opts(&freed), (true, true));
        freed.fix.sensor = Some(vec!["tilt_x".into(), "tilt_y".into()]);
        assert_eq!(opts(&freed), (true, false));
        // A model without the terms never fits them.
        let division = camera(DistortionKind::Division1, SensorKind::Identity);
        assert_eq!(opts(&division), (true, true));
        // `fix_k3: false` fits k3 only where the camera estimates it.
        let free_k3 = IntrinsicsInitConfig {
            fix_k3: false,
            ..IntrinsicsInitConfig::default()
        };
        assert!(free_k3.distortion_fit_opts(&frontal).fix_k3);
        assert!(!free_k3.distortion_fit_opts(&freed).fix_k3);
        let rational = camera(DistortionKind::Rational8, SensorKind::Identity);
        assert!(!free_k3.distortion_fit_opts(&rational).fix_k3);
    }

    #[test]
    fn the_linear_stage_holds_k1_k2_unless_the_flag_is_off() {
        let fixed = |cfg: &IntrinsicsInitConfig, c: &CameraConfig| {
            let o = cfg.distortion_fit_opts(c);
            (o.fixed_k1, o.fixed_k2)
        };
        let on = IntrinsicsInitConfig::default();
        let off = IntrinsicsInitConfig {
            hold_fixed_k1_k2: false,
            ..IntrinsicsInitConfig::default()
        };
        let kinds = [
            DistortionKind::None,
            DistortionKind::BrownConrady5,
            DistortionKind::Rational8,
            DistortionKind::ThinPrism9,
            DistortionKind::Division1,
        ];
        for sensor in [SensorKind::Identity, SensorKind::Scheimpflug] {
            for kind in kinds {
                let free = camera(kind, sensor);
                let mut held_k1 = free.clone();
                held_k1.fix.distortion = Some(vec!["k1".into()]);
                let mut held_all = free.clone();
                held_all.fix.distortion =
                    Some(kind.param_names().iter().map(|n| n.to_string()).collect());
                let ctx = format!("{kind:?} {sensor:?}");
                // Off: nothing held, whatever the camera.
                for c in [&free, &held_k1, &held_all] {
                    assert_eq!(fixed(&off, c), (None, None), "{ctx}");
                }
                // On: zero where the camera holds the term or has no
                // distortion; the division model has neither term.
                let plain = (kind == DistortionKind::None).then_some(0.0);
                let has = |n: &str| kind.param_names().contains(&n).then_some(0.0).or(plain);
                assert_eq!(fixed(&on, &free), (plain, plain), "{ctx}");
                assert_eq!(fixed(&on, &held_k1), (has("k1"), plain), "{ctx}");
                assert_eq!(fixed(&on, &held_all), (has("k1"), has("k2")), "{ctx}");
            }
        }
        // The flag moves nothing else.
        let tilted = camera(DistortionKind::BrownConrady5, SensorKind::Scheimpflug);
        let (a, b) = (
            off.distortion_fit_opts(&tilted),
            on.distortion_fit_opts(&tilted),
        );
        assert_eq!(
            (a.fix_k3, a.fix_tangential, a.iters),
            (b.fix_k3, b.fix_tangential, b.iters)
        );
    }

    #[test]
    fn hold_fixed_k1_k2_is_on_unless_a_config_says_false() {
        let without = serde_json::json!({"iterations": 2, "fix_k3": true});
        let read: IntrinsicsInitConfig = serde_json::from_value(without.clone()).unwrap();
        assert!(read.hold_fixed_k1_k2);
        // The default does not write the key; off does, and reads back.
        let json = serde_json::to_value(IntrinsicsInitConfig::default()).unwrap();
        assert_eq!(json, without);
        let off = IntrinsicsInitConfig {
            hold_fixed_k1_k2: false,
            ..IntrinsicsInitConfig::default()
        };
        let json = serde_json::to_value(&off).unwrap();
        assert_eq!(json["hold_fixed_k1_k2"], serde_json::json!(false));
        let back: IntrinsicsInitConfig = serde_json::from_value(json).unwrap();
        assert!(!back.hold_fixed_k1_k2);
    }

    #[test]
    fn solver_config_default() {
        let cfg = SolverConfig::default();
        assert_eq!(cfg.max_iters, 50);
        assert_eq!(cfg.verbosity, 0);
    }

    #[test]
    fn robot_pose_config_default() {
        let cfg = RobotPoseConfig::default();
        let prior = cfg.prior().expect("the default refines the robot poses");
        assert!((prior.rot_sigma - 0.5_f64.to_radians()).abs() < 1e-15);
        assert!((prior.trans_sigma - 1.0e-3).abs() < 1e-15);
        assert!(prior.estimate_sigma);
        assert!(!prior.discount_view_scatter);
    }

    #[test]
    fn handeye_init_config_default() {
        let cfg = HandeyeInitConfig::default();
        assert_eq!(cfg.handeye_mode, HandeyeMode::EyeInHand);
        assert_eq!(cfg.method, HandeyeMethod::TsaiLenz);
        assert!((cfg.min_motion_angle_deg - 5.0).abs() < 1e-15);
        // A config written before `method` existed still reads.
        let old: HandeyeInitConfig =
            serde_json::from_str(r#"{"handeye_mode": "eye_to_hand", "min_motion_angle_deg": 3.0}"#)
                .unwrap();
        assert_eq!(old.method, HandeyeMethod::TsaiLenz);
        let shah: HandeyeInitConfig = serde_json::from_str(
            r#"{"handeye_mode": "eye_in_hand", "method": "shah", "min_motion_angle_deg": 5.0}"#,
        )
        .unwrap();
        assert_eq!(shah.method, HandeyeMethod::Shah);
    }

    #[test]
    fn rig_config_default() {
        let cfg = RigConfig::default();
        assert_eq!(cfg.reference_camera_idx, 0);
        assert!(cfg.refine_intrinsics);
        assert!(cfg.refine_sensor);
        assert_eq!(cfg.reprojection_loss, RobustLoss::None);
        // A config that leaves the flag out refines the tilt too.
        let lean: RigConfig = serde_json::from_str(
            r#"{"reference_camera_idx": 0, "refine_intrinsics": true,
                "reprojection_loss": {"kind": "none"}}"#,
        )
        .unwrap();
        assert!(lean.refine_sensor);
    }

    /// A projection without a linear initializer is rejected before any
    /// work, never solved as a pinhole.
    #[test]
    fn only_a_model_with_an_initializer_is_accepted() {
        let fisheye = CameraModelSpec::new(
            ProjectionKind::Equidistant,
            DistortionKind::KannalaBrandt4,
            SensorKind::Identity,
        );
        assert!(CameraConfig::new(fisheye).validate().is_ok());

        let mut tilted_fisheye = fisheye;
        tilted_fisheye.sensor = SensorKind::Scheimpflug;
        let err = CameraConfig::new(tilted_fisheye)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("equidistant") && err.contains("Scheimpflug"),
            "{err}"
        );
        let overrides = vec![CameraOverride::new(1, tilted_fisheye)];
        let err = validate_rig_cameras(&CameraConfig::default(), &overrides)
            .unwrap_err()
            .to_string();
        assert!(err.contains("camera_overrides[0]"), "{err}");
    }

    #[test]
    fn the_fisheye_init_fits_the_coefficients_the_camera_frees() {
        let mut camera = CameraConfig::new(CameraModelSpec::new(
            ProjectionKind::Equidistant,
            DistortionKind::KannalaBrandt4,
            SensorKind::Identity,
        ));
        let init = IntrinsicsInitConfig::default();
        let opts = init.camera_init_opts(None, &camera).fisheye;
        assert_eq!((opts.fit_k1, opts.fit_k2), (true, true));
        camera.fix.distortion = Some(vec!["k2".into()]);
        let opts = init.camera_init_opts(None, &camera).fisheye;
        assert_eq!((opts.fit_k1, opts.fit_k2), (true, false));
        camera.model.distortion = DistortionKind::None;
        let opts = init.camera_init_opts(None, &camera).fisheye;
        assert_eq!((opts.fit_k1, opts.fit_k2), (false, false));
        // The held terms take the seed's values unless the flag is off.
        assert!(init.camera_init_opts(None, &camera).fisheye_holds_seed);
        let off = IntrinsicsInitConfig {
            hold_fixed_k1_k2: false,
            ..IntrinsicsInitConfig::default()
        };
        assert!(!off.camera_init_opts(None, &camera).fisheye_holds_seed);
    }

    #[test]
    fn a_fisheye_laser_needs_the_point_to_plane_residual() {
        let fisheye = CameraModelSpec::new(
            ProjectionKind::Equidistant,
            DistortionKind::KannalaBrandt4,
            SensorKind::Identity,
        );
        let line = LaserlineResidualType::LineDistNormalized;
        let err = check_laser_residual(line, fisheye, "laser_residual_type")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("laser_residual_type") && err.contains("point_to_plane"),
            "{err}"
        );
        assert!(check_laser_residual(LaserlineResidualType::PointToPlane, fisheye, "f").is_ok());
        assert!(check_laser_residual(line, CameraConfig::default().model, "f").is_ok());
    }

    #[test]
    fn rig_camera_overrides_select_and_validate() {
        let camera = CameraConfig::default();
        let tilted =
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug);
        let overrides = vec![CameraOverride::new(1, tilted)];
        assert_eq!(rig_camera_for(&camera, &overrides, 0), camera);
        assert_eq!(rig_camera_for(&camera, &overrides, 1).model, tilted);
        assert!(validate_rig_cameras(&camera, &overrides).is_ok());
        assert!(validate_rig_camera_indices(&overrides, 2).is_ok());

        let err = validate_rig_camera_indices(&overrides, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("out of range"), "{err}");
        let twice = vec![overrides[0].clone(), overrides[0].clone()];
        let err = validate_rig_cameras(&camera, &twice)
            .unwrap_err()
            .to_string();
        assert!(err.contains("listed twice"), "{err}");
        let mut bad = overrides[0].clone();
        bad.model = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity);
        bad.fix.sensor = Some(vec!["tilt_x".into()]);
        let err = validate_rig_cameras(&camera, &[bad])
            .unwrap_err()
            .to_string();
        assert!(err.contains("tilt_x"), "{err}");

        let json = r#"{"camera": 1, "model": {"projection": "pinhole",
            "distortion": "division1", "sensor": "identity"}}"#;
        let parsed: CameraOverride = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.model.distortion, DistortionKind::Division1);
        assert!(serde_json::from_str::<CameraOverride>(r#"{"camera": 0, "lens": 1}"#).is_err());
    }

    #[test]
    fn iterative_opts_uses_config_iterations_when_no_override() {
        let cfg = IntrinsicsInitConfig {
            iterations: 3,
            fix_k3: false,
            ..IntrinsicsInitConfig::default()
        };
        let opts = cfg.iterative_opts(None, &CameraConfig::default());
        assert_eq!(opts.iterations, 3);
        assert_eq!(opts.distortion_opts.iters, 8);
    }

    #[test]
    fn iterative_opts_override_wins_over_config_iterations() {
        let cfg = IntrinsicsInitConfig::default();
        let opts = cfg.iterative_opts(Some(9), &CameraConfig::default());
        assert_eq!(opts.iterations, 9);
    }

    #[test]
    fn robot_pose_config_validate_accepts_default() {
        assert!(RobotPoseConfig::default().validate().is_ok());
    }

    #[test]
    fn robot_pose_config_validate_rejects_non_positive_rot_sigma() {
        let cfg = RobotPoseConfig::Refine(RobotPosePrior::new(0.0, 1.0e-3));
        let err = cfg.validate().expect_err("zero rot_sigma must be rejected");
        assert!(err.to_string().contains("rot_sigma"));
    }

    #[test]
    fn robot_pose_config_validate_rejects_non_positive_trans_sigma() {
        let cfg = RobotPoseConfig::Refine(RobotPosePrior::new(0.01, -1.0));
        let err = cfg
            .validate()
            .expect_err("negative trans_sigma must be rejected");
        assert!(err.to_string().contains("trans_sigma"));
    }

    #[test]
    fn robot_pose_config_validate_rejects_discount_without_estimate() {
        let mut prior = RobotPosePrior::new(0.01, 1.0e-3);
        prior.discount_view_scatter = true;
        assert!(RobotPoseConfig::Refine(prior.clone()).validate().is_ok());
        prior.estimate_sigma = false;
        let err = RobotPoseConfig::Refine(prior)
            .validate()
            .expect_err("discount_view_scatter without estimate_sigma must be rejected");
        assert!(err.to_string().contains("discount_view_scatter"));
    }

    #[test]
    fn robot_pose_config_discount_view_scatter_json() {
        // Always written, like `estimate_sigma`: one representation.
        let default = serde_json::to_value(RobotPoseConfig::default()).unwrap();
        assert_eq!(
            default,
            serde_json::json!({
                "kind": "refine",
                "rot_sigma": 0.5_f64.to_radians(),
                "trans_sigma": 1.0e-3,
                "estimate_sigma": true,
                "discount_view_scatter": false
            })
        );
        let back: RobotPoseConfig = serde_json::from_value(default).unwrap();
        assert!(!back.prior().expect("refine").discount_view_scatter);
        // A config written before the option existed still reads, with it off.
        let old: RobotPoseConfig = serde_json::from_value(serde_json::json!({
            "kind": "refine", "rot_sigma": 0.01, "trans_sigma": 0.002, "estimate_sigma": true
        }))
        .unwrap();
        assert!(!old.prior().expect("refine").discount_view_scatter);
        // On, it round-trips.
        let mut prior = RobotPosePrior::new(0.01, 0.002);
        prior.discount_view_scatter = true;
        let json = serde_json::to_value(RobotPoseConfig::Refine(prior)).unwrap();
        assert_eq!(json["discount_view_scatter"], true);
        let back: RobotPoseConfig = serde_json::from_value(json).unwrap();
        assert!(back.prior().expect("refine").discount_view_scatter);
    }

    #[test]
    fn robot_pose_config_exact_ignores_the_prior() {
        assert!(RobotPoseConfig::Exact.validate().is_ok());
        assert!(RobotPoseConfig::Exact.prior().is_none());
    }

    #[test]
    fn robot_pose_config_json_shape() {
        let exact = serde_json::to_value(RobotPoseConfig::Exact).unwrap();
        assert_eq!(exact, serde_json::json!({"kind": "exact"}));
        let refine = RobotPoseConfig::Refine(RobotPosePrior::new(0.01, 0.002));
        let json = serde_json::to_value(&refine).unwrap();
        assert_eq!(json["kind"], "refine");
        assert_eq!(json["rot_sigma"], 0.01);
        assert_eq!(json["trans_sigma"], 0.002);
        assert_eq!(json["estimate_sigma"], true);
        let back: RobotPoseConfig = serde_json::from_value(json).unwrap();
        let prior = back.prior().expect("refine");
        assert_eq!((prior.rot_sigma, prior.trans_sigma), (0.01, 0.002));
        // The old flat shape is rejected, not silently read.
        let old = serde_json::json!({
            "refine": true, "rot_sigma": 0.01, "trans_sigma": 0.002, "estimate_sigma": true
        });
        assert!(serde_json::from_value::<RobotPoseConfig>(old).is_err());
    }

    #[test]
    fn json_roundtrip() {
        let cfg = IntrinsicsInitConfig {
            iterations: 3,
            fix_k3: false,
            ..IntrinsicsInitConfig::default()
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let restored: IntrinsicsInitConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.iterations, 3);
        assert!(!restored.fix_k3);
        // The removed field is an unknown field, not silently ignored.
        let old = r#"{"iterations": 2, "fix_k3": true, "fix_tangential": true}"#;
        assert!(serde_json::from_str::<IntrinsicsInitConfig>(old).is_err());
    }

    #[test]
    fn camera_config_defaults_to_pinhole_brown_conrady() {
        let cfg = CameraConfig::default();
        assert_eq!(cfg.model.distortion, DistortionKind::BrownConrady5);
        assert_eq!(cfg.model.sensor, SensorKind::Identity);
        assert_eq!(cfg.fix, CameraFix::default());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn camera_config_json_roundtrip_and_validation() {
        let json = r#"{
            "model": {"projection": "pinhole", "distortion": "brown_conrady5", "sensor": "scheimpflug"},
            "fix": {"intrinsics": ["cx", "cy"], "sensor": ["tilt_y"]}
        }"#;
        let cfg: CameraConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.model.sensor, SensorKind::Scheimpflug);
        assert!(cfg.validate().is_ok());
        let back: CameraConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(back, cfg);

        let bad: CameraConfig = serde_json::from_str(
            r#"{"model": {"projection": "pinhole", "distortion": "brown_conrady5", "sensor": "identity"},
                "fix": {"sensor": ["tilt_x"]}}"#,
        )
        .unwrap();
        let err = bad.validate().unwrap_err().to_string();
        assert!(err.contains("tilt_x"), "{err}");
        assert!(serde_json::from_str::<CameraConfig>(r#"{"model": {}, "extra": 1}"#).is_err());
    }

    #[test]
    fn pose_averaging_json_is_tagged_and_strict() {
        let robust = PoseAveraging::Robust(RobustMeanOptions::new(0.03, 0.005));
        let json = serde_json::to_value(robust).unwrap();
        assert_eq!(json["kind"], "robust");
        assert_eq!(json["rotation_scale"], 0.03);
        assert_eq!(json["translation_scale"], 0.005);
        assert_eq!(
            serde_json::from_value::<PoseAveraging>(json).unwrap(),
            robust
        );
        assert_eq!(
            serde_json::to_value(PoseAveraging::Mean).unwrap(),
            serde_json::json!({"kind": "mean"})
        );

        // The scales are required, the rest defaults; an unknown key of the
        // robust options fails. (Serde ignores keys beside the tag of a unit
        // variant such as `mean`, as for every tagged enum of the configs.)
        let minimal: PoseAveraging = serde_json::from_str(
            r#"{"kind": "robust", "rotation_scale": 0.03, "translation_scale": 0.005}"#,
        )
        .unwrap();
        assert_eq!(minimal, robust);
        for bad in [
            r#"{"kind": "robust", "rotation_scale": 0.03}"#,
            r#"{"kind": "robust", "rotation_scale": 0.03, "translation_scale": 0.005, "bogus": 1}"#,
            r#"{"kind": "median"}"#,
        ] {
            assert!(serde_json::from_str::<PoseAveraging>(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rig_config_pose_averaging_defaults_to_mean_and_is_omitted() {
        let cfg = RigConfig::default();
        assert!(cfg.pose_averaging.is_mean());
        let json = serde_json::to_value(&cfg).unwrap();
        assert!(json.get("pose_averaging").is_none(), "{json}");
        let back: RigConfig = serde_json::from_value(json).unwrap();
        assert!(back.pose_averaging.is_mean());

        let robust = PoseAveraging::Robust(RobustMeanOptions::new(0.03, 0.005));
        let cfg = RigConfig {
            pose_averaging: robust,
            ..RigConfig::default()
        };
        let back: RigConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(back.pose_averaging, robust);
        assert!(back.validate().is_ok());

        let bad = RigConfig {
            pose_averaging: PoseAveraging::Robust(RobustMeanOptions::new(0.03, -1.0)),
            ..RigConfig::default()
        };
        let err = bad.validate().unwrap_err().to_string();
        assert!(
            err.contains("rig.pose_averaging") && err.contains("translation_scale"),
            "{err}"
        );
    }
}
