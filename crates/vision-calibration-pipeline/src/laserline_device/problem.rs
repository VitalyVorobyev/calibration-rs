//! [`ProblemType`] implementation for single laserline device calibration.

use crate::Error;
use crate::planar_family::validate_planar_views;
use serde::{Deserialize, Serialize};
use vision_calibration_core::{CameraFix, SensorKind};
use vision_calibration_core::{
    CameraParams, Iso3, LaserPlane, TargetCover, Uncertainty, build_feature_histogram,
    compute_planar_target_residuals_views,
};
use vision_calibration_optim::{
    LaserlineDataset, LaserlineEstimate, LaserlineResidualType, LaserlineSolveOptions,
    LaserlineStats, compute_laserline_feature_residuals,
};

use crate::common::config::{
    CameraConfig, CameraInitOptions, IntrinsicsInitConfig, SolverConfig, TargetConfig,
    check_laser_residual,
};
use crate::common::{
    ExportDiagnostics, ProblemKind, VersionedExport, one_camera_target_residuals,
    read_schema_version,
};
use crate::session::{ProblemState, ProblemType};
use vision_calibration_dataset::LaserScatter;

use super::state::LaserlineDeviceState;

/// Laserline device calibration problem (single camera + laser plane).
///
/// Each view pairs the board observation with the laser-stripe pixels on the
/// board. Here a plane tilted 17° about the y axis crosses the optical axis
/// at 0.5 m, and six board poses spread the stripe across it:
///
/// ```
/// use vision_calibration_core::View;
/// use vision_calibration_pipeline::laserline_device::{
///     LaserlineDataset, LaserlineDeviceProblem, LaserlineMeta, run_calibration,
/// };
/// use vision_calibration_pipeline::session::CalibrationSession;
/// # use vision_calibration_core::synthetic::{laser, noise::UniformPixelNoise, planar, poses};
/// # use vision_calibration_core::{BrownConrady5, FxFyCxCy, Iso3, Vec3, make_pinhole_camera};
/// # fn main() -> anyhow::Result<()> {
/// # let camera = make_pinhole_camera(
/// #     FxFyCxCy { fx: 900.0, fy: 900.0, cx: 640.0, cy: 360.0 },
/// #     BrownConrady5::default(),
/// # );
/// # let normal = Vec3::new(0.3, 0.0, 1.0).normalize();
/// # let distance = -normal.z * 0.5;
/// # let board = planar::grid_points(9, 7, 0.03);
/// # let extent = laser::BoardExtent::from_grid(9, 7, 0.03);
/// # let spec = poses::BoardPoseSpec::new;
/// # let board_poses = poses::centered_board_poses(&[
/// #     spec(0.00, 0.00, 0.00, 0.000),
/// #     spec(0.12, -0.05, 0.35, -0.012),
/// #     spec(-0.10, 0.09, -0.40, 0.010),
/// #     spec(0.06, 0.14, 0.60, 0.014),
/// #     spec(-0.13, -0.07, -0.25, -0.014),
/// #     spec(0.09, -0.15, 0.45, 0.008),
/// # ], (0.12, 0.09), 0.5);
/// # let no_noise = UniformPixelNoise { seed: 0, max_abs_px: 0.0 };
/// # let observe = |i: usize, cam_se3_target: &Iso3| -> anyhow::Result<_> {
/// #     let corners = planar::project_view_all(&camera, cam_se3_target, &board)?;
/// #     let stripe = laser::laser_stripe_pixels(&camera, cam_se3_target, &normal, distance, &extent, i, &no_noise);
/// #     Ok((corners, stripe))
/// # };
///
/// let mut views = Vec::new();
/// for (i, cam_se3_target) in board_poses.iter().enumerate() {
///     let (corners, laser_pixels) = observe(i, cam_se3_target)?;
///     let meta = LaserlineMeta::new(laser_pixels);
///     views.push(View::new(corners, meta));
/// }
/// let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
/// session.set_input(LaserlineDataset::new(views)?)?;
/// run_calibration(&mut session)?;
///
/// let plane = session.export()?.laser_plane;
/// assert!(plane.normal().dot(&normal).abs() > 1.0 - 1e-6);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct LaserlineDeviceProblem;

/// Input type for laserline device calibration.
pub type LaserlineDeviceInput = LaserlineDataset;

/// Configuration for laserline device calibration.
///
/// Settings are grouped by stage; the camera model and its fixed parameters
/// live in [`CameraConfig`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct LaserlineDeviceConfig {
    /// The camera model and the parameters the bundle adjustment holds
    /// fixed. Any distortion kind, and an identity or Scheimpflug sensor;
    /// the line-distance laser residual needs a projection that keeps lines
    /// straight. A Scheimpflug sensor's tilt is held by default at the
    /// manual-init `sensor` seed (zero when unseeded): a device's mount tilt
    /// is measured separately. An explicit `fix.sensor` list estimates it
    /// instead (`[]` refines both angles; unseeded, the tilt then comes from
    /// the linear tilt sweep and a staged multi-start).
    #[serde(default)]
    pub camera: CameraConfig,
    /// The target beyond its points: a transparent cover over the pattern
    /// of a stated thickness. The corners are then seen through the cover.
    /// The laser line scatters where the cover's `laser_scatter` says: on
    /// its top surface, the plane the thickness above the pattern toward
    /// the camera, or on the pattern under it, seen through the cover
    /// (which needs [`laser_apex`](Self::laser_apex)). One
    /// camera's views do not determine the thickness (each view's pose
    /// takes up almost all of the refraction), so an estimated thickness is
    /// an error here; estimate it with a rig. A blur shift is not supported
    /// in this workflow. Default: none.
    #[serde(default, skip_serializing_if = "TargetConfig::is_default")]
    pub target: TargetConfig,
    /// The apex of the laser's fan (the point its rays spread from) in the
    /// camera frame, metres. Required when the target's cover declares
    /// `laser_scatter: pattern`: the sheet refracts
    /// entering the cover, and a fan does not stay a plane inside it, so
    /// the fit traces each ray from the apex. Required too for a bend
    /// (`optimize.estimate_bend`), whichever surface the line scatters on,
    /// and used only for these two. Only the apex's position
    /// within the laser plane matters (its foot on the fitted plane is
    /// used), and weakly: an error of 5 mm at 0.2 m moves the plane by
    /// about 5 µm, so a value from the mechanical design serves. No
    /// default: the apex is a property of the device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_apex: Option<[f64; 3]>,
    /// Linear-initialization stage settings (`step_init`). The linear stage
    /// fits only the distortion terms the bundle adjustment estimates
    /// ([`Self::effective_fix`]). A Scheimpflug camera whose tilt is
    /// estimated and not seeded is solved alone by the staged tilt
    /// multi-start before the plane fit, in plain least squares.
    pub intrinsics_init: IntrinsicsInitConfig,
    /// Bundle-adjustment stage settings (`step_optimize`).
    pub optimize: DeviceOptimizeConfig,
    /// Solver engine settings.
    pub solver: SolverConfig,
}

/// Bundle-adjustment options for laserline device calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct DeviceOptimizeConfig {
    /// Robust loss on the target-corner reprojection residuals; its scale is
    /// in pixels.
    pub reprojection_loss: vision_calibration_optim::RobustLoss,
    /// Robust loss on the laser residuals. Its scale is in the residual's
    /// unit: pixels for the line distance (the default residual), meters for
    /// point-to-plane.
    pub laser_loss: vision_calibration_optim::RobustLoss,
    /// Weight of the reprojection residuals.
    pub reprojection_weight: f64,
    /// Weight of the laser residuals.
    pub laser_weight: f64,
    /// Indices of target poses to hold fixed. None by default: each view's
    /// pose is measured by its own corners, so there is no gauge to fix. A
    /// held pose keeps its initial value, and the linear init is not robust
    /// to outlying corners: holding one keeps the solve off the minimum when
    /// some corners are outliers.
    pub fix_poses: Vec<usize>,
    /// Fix laser plane parameters during optimization, with the bend of a
    /// seeded plane that has one.
    pub fix_plane: bool,
    /// Estimate the bend of the laser's sheet
    /// ([`LaserBend`](vision_calibration_core::LaserBend)): one more
    /// parameter, radians, for a laser whose fan leaves a plane (its line on
    /// a flat target is an arc). Needs `laser_apex`, and excludes
    /// `fix_plane`. The plane then carries the bend, and the covariance
    /// lists `plane.bend`. Lines that do not determine a bend, their fan too
    /// narrow, are an error.
    ///
    /// Default: `false`, a plane. Turn it on when a check on views the fit
    /// did not use shows that it helps: a line's shape can also come from
    /// the extraction or the lens, which the bend would then take up.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimate_bend: bool,
    /// Estimate the shape of the laser's sheet beyond its bend too
    /// ([`LaserShape`](vision_calibration_core::LaserShape)): four more
    /// coefficients, radians, of a smooth correction over the fan of
    /// the laser's rays, for a line that keeps a repeatable error along it
    /// with the bend. Needs `estimate_bend`. The covariance then lists
    /// `plane.shape3` to `plane.shape6`. At least three lines must cross every part of the
    /// fan; fewer, or lines too noisy, are an error.
    ///
    /// Default: `false`. It takes varied views of long lines, and takes up
    /// every error that depends only on the place along the line, the
    /// lens's and the extraction's with the laser's, so the result holds for the camera and the
    /// extraction it was fitted with. Turn it on when views the fit did not
    /// use show that it helps.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimate_shape: bool,
    /// Laser residual type.
    pub laser_residual_type: LaserlineResidualType,
}

impl Default for DeviceOptimizeConfig {
    fn default() -> Self {
        Self {
            reprojection_loss: vision_calibration_optim::RobustLoss::Huber { scale: 1.0 },
            laser_loss: vision_calibration_optim::RobustLoss::Huber { scale: 1.0 },
            reprojection_weight: 1.0,
            laser_weight: 1.0,
            fix_poses: Vec::new(),
            fix_plane: false,
            estimate_bend: false,
            estimate_shape: false,
            laser_residual_type: LaserlineResidualType::LineDistNormalized,
        }
    }
}

impl LaserlineDeviceConfig {
    /// The apex the fit traces the laser's rays from: the stated one when
    /// the line scatters on the pattern under the cover, else none.
    pub(crate) fn pattern_laser_apex(&self) -> Option<[f64; 3]> {
        self.laser_apex.filter(|_| {
            self.target.laser_scatter() == Some(vision_calibration_dataset::LaserScatter::Pattern)
        })
    }

    /// Whether the device's Scheimpflug tilt is held, not estimated: the
    /// default for a laserline device, whose mount tilt is a hardware
    /// property measured separately and given through the manual-init
    /// `sensor` seed (zero when unseeded). An explicit `camera.fix.sensor`
    /// list opts into estimating the tilt (`[]` refines both angles).
    pub fn holds_tilt(&self) -> bool {
        self.camera.model.sensor == SensorKind::Scheimpflug && self.camera.fix.sensor.is_none()
    }

    /// Convert to vision-calibration-linear initialization options. The
    /// linear stage fits only the distortion terms the bundle adjustment
    /// estimates ([`Self::effective_fix`]): with the tilt estimated, the
    /// default list holds the tangential terms, which trade off against it;
    /// with the tilt held, they are free.
    pub(crate) fn init_opts(&self) -> CameraInitOptions {
        let camera = CameraConfig {
            model: self.camera.model,
            fix: self.effective_fix(),
        };
        self.intrinsics_init.camera_init_opts(None, &camera)
    }

    /// The fix lists the bundle adjustment applies. A held tilt (see
    /// [`Self::holds_tilt`]) fixes `tilt_x` and `tilt_y`, and an unset
    /// distortion list takes the untilted default: with the tilt known, the
    /// tangential terms do not trade off against it.
    pub fn effective_fix(&self) -> CameraFix {
        let mut fix = self.camera.fix.clone();
        if self.holds_tilt() {
            let names = self.camera.model.sensor.param_names();
            fix.sensor = Some(names.iter().map(|n| n.to_string()).collect());
            if fix.distortion.is_none() {
                let mut untilted = self.camera.model;
                untilted.sensor = SensorKind::Identity;
                fix.distortion = untilted.default_fix().distortion;
            }
        }
        fix
    }

    /// Convert to vision-calibration-optim solve options; the camera's fix
    /// lists are [`Self::effective_fix`].
    pub(crate) fn solve_opts(&self) -> LaserlineSolveOptions {
        LaserlineSolveOptions {
            reprojection_loss: self.optimize.reprojection_loss,
            reprojection_weight: self.optimize.reprojection_weight,
            laser_loss: self.optimize.laser_loss,
            laser_weight: self.optimize.laser_weight,
            fix: self.effective_fix(),
            fix_poses: self.optimize.fix_poses.clone(),
            fix_plane: self.optimize.fix_plane,
            bend_apex: self.laser_apex.filter(|_| self.optimize.estimate_bend),
            estimate_shape: self.optimize.estimate_shape,
            laser_residual_type: self.optimize.laser_residual_type,
        }
    }
}

/// The laserline device's estimate: the bundle solve's estimate plus the
/// residual statistics the export reports.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LaserlineDeviceEstimate {
    /// Optimized camera/laser parameters and backend report.
    pub estimate: LaserlineEstimate,
    /// Aggregated reprojection and laser residual statistics.
    pub stats: LaserlineStats,
}

/// Export type for laserline device calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserlineDeviceExport {
    /// Export-type discriminator — always [`ProblemKind::LaserlineDevice`].
    pub kind: ProblemKind,

    /// Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
    /// Reading an export of another version is an error.
    #[serde(deserialize_with = "read_schema_version::<_, LaserlineDeviceExport>")]
    pub schema_version: u32,
    /// The calibrated camera, in its model.
    pub camera: CameraParams,
    /// Per-view target poses (`cam_se3_target`).
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub cam_se3_target: Vec<Iso3>,
    /// The laser plane in the camera frame.
    pub laser_plane: LaserPlane,
    /// The transparent cover over the target the calibration modelled (its
    /// stated thickness, held): the laser plane was fitted to the line on
    /// it, where `laser_scatter` says. Absent without a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Where the laser lines were taken to scatter on the cover
    /// ([`LaserScatter`]); present with a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_scatter: Option<LaserScatter>,
    /// Laserline statistics payload.
    pub stats: LaserlineStats,
    /// The laser residual the plane was fitted with, which sets the unit of
    /// `stats.mean_laser_error` and `stats.per_view_laser_errors`: metres for
    /// `point_to_plane`, pixels for `line_dist_normalized`. Absent in exports
    /// written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_residual_type: Option<LaserlineResidualType>,
    /// Mean reprojection error (pixels).
    pub mean_reproj_error: f64,
    /// Per-camera reprojection errors (single element for single-camera workflows).
    pub per_cam_reproj_errors: Vec<f64>,
    /// Covariance of the calibrated parameters (camera and laser plane), with
    /// the noise level the residuals imply.
    #[serde(default)]
    pub uncertainty: Uncertainty,
    /// Residuals and the image manifest: evidence for viewers and
    /// debugging, not part of the result.
    #[serde(default)]
    pub diagnostics: ExportDiagnostics,
}

impl VersionedExport for LaserlineDeviceExport {
    const SCHEMA_VERSION: u32 = 1;
}

impl ProblemState for LaserlineDeviceProblem {
    type State = LaserlineDeviceState;
}

impl ProblemType for LaserlineDeviceProblem {
    type Config = LaserlineDeviceConfig;
    type Input = LaserlineDeviceInput;
    type Output = LaserlineDeviceEstimate;
    type Export = LaserlineDeviceExport;

    fn name() -> &'static str {
        "laserline_device_v1"
    }

    fn schema_version() -> u32 {
        3
    }

    fn validate_input(input: &Self::Input) -> Result<(), Error> {
        validate_planar_views(input.views.iter().map(|v| &v.obs))?;
        // The per-view checks of `LaserlineDataset::new`, for an input that
        // was deserialized rather than constructed.
        input.validate().map_err(Error::from_optim_input)
    }

    fn validate_config(config: &Self::Config) -> Result<(), Error> {
        config.solver.validate()?;
        config.intrinsics_init.validate()?;
        if !(config.optimize.reprojection_weight.is_finite()
            && config.optimize.reprojection_weight > 0.0)
        {
            return Err(Error::invalid_input(
                "reprojection_weight must be finite and positive",
            ));
        }
        if !(config.optimize.laser_weight.is_finite() && config.optimize.laser_weight > 0.0) {
            return Err(Error::invalid_input(
                "laser_weight must be finite and positive",
            ));
        }
        crate::common::config::validate_robust_loss(
            config.optimize.reprojection_loss,
            "optimize.reprojection_loss",
        )?;
        crate::common::config::validate_robust_loss(
            config.optimize.laser_loss,
            "optimize.laser_loss",
        )?;
        config.camera.validate_single_camera()?;
        config.target.validate()?;
        config.target.require_stated_thickness("laserline device")?;
        config.target.refuse_blur_shift("laserline device")?;
        config.target.require_laser_scatter("target")?;
        crate::common::config::pattern_laser_apexes(
            config.target.laser_scatter(),
            config.laser_apex.as_slice(),
            Some(1),
            "laser_apex",
        )?;
        crate::common::config::bend_laser_apexes(
            config.optimize.estimate_bend,
            config.laser_apex.as_slice(),
            "laser_apex",
        )?;
        crate::common::config::check_estimate_shape(
            config.optimize.estimate_shape,
            config.optimize.estimate_bend,
        )?;
        if config.optimize.estimate_bend && config.optimize.fix_plane {
            return Err(Error::invalid_input(
                "optimize.estimate_bend with optimize.fix_plane: the bend of a plane that is \
                 held fixed cannot be estimated",
            ));
        }
        check_laser_residual(
            config.optimize.laser_residual_type,
            config.camera.model,
            "optimize.laser_residual_type",
        )
    }

    fn validate_input_config(input: &Self::Input, config: &Self::Config) -> Result<(), Error> {
        crate::planar_family::check_fix_poses(&config.optimize.fix_poses, input.num_views())
    }

    fn export(
        input: &Self::Input,
        output: &Self::Output,
        config: &Self::Config,
    ) -> Result<Self::Export, Error> {
        // Evaluate the target residuals in the calibrated camera's full
        // model (distortion and sensor), the model the optimizer used.
        let params = &output.estimate.params;
        let camera = params
            .camera
            .build()
            .map_err(|e| Error::invalid_input(format!("camera model: {e}")))?;
        let target = compute_planar_target_residuals_views(
            &camera,
            &input.views,
            &params.cam_se3_target,
            params.target_cover.as_ref(),
        )?;
        let mut per_feature_residuals = one_camera_target_residuals(target);

        let laser = compute_laserline_feature_residuals(input, params)?;
        per_feature_residuals.laser_hist_per_cam = Some(vec![build_feature_histogram(
            laser
                .features
                .iter()
                .filter_map(|r| r.residual_px.map(f64::abs)),
        )]);
        per_feature_residuals.laser = laser.features;
        per_feature_residuals.laser_lines = laser.lines;
        Ok(LaserlineDeviceExport {
            kind: ProblemKind::LaserlineDevice,
            schema_version: LaserlineDeviceExport::SCHEMA_VERSION,
            camera: output.estimate.params.camera.clone(),
            cam_se3_target: output.estimate.params.cam_se3_target.clone(),
            laser_plane: output.estimate.params.laser_plane.clone(),
            target_cover: output.estimate.params.target_cover,
            laser_scatter: config.target.laser_scatter(),
            stats: output.stats.clone(),
            laser_residual_type: Some(config.optimize.laser_residual_type),
            mean_reproj_error: output.stats.mean_reproj_error,
            per_cam_reproj_errors: vec![output.stats.mean_reproj_error],
            uncertainty: output.estimate.uncertainty.clone(),
            // Callers that have the images fill `image_manifest`; the
            // pipeline never has image paths.
            diagnostics: ExportDiagnostics::new(per_feature_residuals),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::LaserPlane;
    use vision_calibration_core::{
        BrownConrady5, Camera, CameraParams, CorrespondenceView, DistortionParams, FxFyCxCy, Iso3,
        Pinhole, ProjectionParams, Pt2, Pt3, ScheimpflugParams, SensorParams, View,
    };
    use vision_calibration_optim::{LaserlineMeta, LaserlineParams, SolveReport};

    fn bc_camera(
        intrinsics: FxFyCxCy<f64>,
        distortion: BrownConrady5<f64>,
        sensor: SensorParams,
    ) -> CameraParams {
        CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 { params: distortion },
            sensor,
            intrinsics,
        )
    }

    fn make_synthetic_scenario() -> (LaserlineDataset, LaserlineDeviceEstimate) {
        // Camera + target plane setup matching the laser feature residual
        // synthetic test: target plane at z=1 in camera frame, laser plane at
        // y=0.1 in camera frame. Pixels lie exactly on the projected line +
        // exactly on the projected target board.
        let intrinsics = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
        };
        let distortion = BrownConrady5::default();
        let camera = vision_calibration_core::make_pinhole_camera(intrinsics, distortion);

        let board = vec![
            Pt3::new(0.0, 0.0, 0.0),
            Pt3::new(0.05, 0.0, 0.0),
            Pt3::new(0.0, 0.05, 0.0),
            Pt3::new(0.05, 0.05, 0.0),
        ];
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 1.0, 0.0)).normalize(), -0.1).unwrap();

        let mut views = Vec::new();
        let mut poses = Vec::new();
        for view_idx in 0..3 {
            // Each view's target plane lives at depth z = 1.0 + 0.05*i in
            // camera frame. Generate laser pixels by projecting points along
            // the per-view intersection line (y = 0.1, z = view_z).
            let view_z = 1.0 + 0.05 * view_idx as f64;
            let pose = Iso3::from_parts(
                nalgebra::Translation3::new(0.0, 0.0, view_z),
                nalgebra::UnitQuaternion::identity(),
            );
            poses.push(pose);
            let target_pixels: Vec<Pt2> = board
                .iter()
                .map(|p| {
                    let p_cam = pose * p;
                    camera.project_point_c(&p_cam.coords).unwrap()
                })
                .collect();
            let laser_pixels: Vec<Pt2> = [-0.10, -0.05, 0.0, 0.05, 0.10]
                .iter()
                .map(|&x| {
                    camera
                        .project_point_c(&nalgebra::Vector3::new(x, 0.1, view_z))
                        .unwrap()
                })
                .collect();
            views.push(View::new(
                CorrespondenceView::new(board.clone(), target_pixels).unwrap(),
                LaserlineMeta::new(laser_pixels),
            ));
        }

        let params = LaserlineParams::new(
            bc_camera(intrinsics, distortion, SensorParams::Identity),
            poses,
            plane,
        )
        .unwrap();
        let estimate = LaserlineEstimate::new(params, SolveReport::new(0.0, 0), Default::default());
        let stats = LaserlineStats::new(0.0, 0.0, vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0]);
        (
            LaserlineDataset::new(views).unwrap(),
            LaserlineDeviceEstimate { estimate, stats },
        )
    }

    #[test]
    fn export_per_feature_residuals_zero_for_perfect_data() {
        let (dataset, output) = make_synthetic_scenario();
        let export =
            LaserlineDeviceProblem::export(&dataset, &output, &LaserlineDeviceConfig::default())
                .expect("export");

        // 3 views × 4 target features = 12; 3 views × 5 laser pixels = 15.
        assert_eq!(export.diagnostics.per_feature_residuals.target.len(), 12);
        assert_eq!(export.diagnostics.per_feature_residuals.laser.len(), 15);
        for r in &export.diagnostics.per_feature_residuals.target {
            assert!(r.error_px.unwrap() < 1e-9);
        }
        for r in &export.diagnostics.per_feature_residuals.laser {
            let res_m = r.residual_m.expect("ray must hit target plane");
            let res_px = r.residual_px.expect("line endpoints must be recoverable");
            assert!(res_m.abs() < 1e-6, "residual_m {res_m}");
            assert!(res_px.abs() < 1e-6, "residual_px {res_px}");
        }
        let target_hist = &export
            .diagnostics
            .per_feature_residuals
            .target_hist_per_cam
            .as_ref()
            .unwrap()[0];
        assert_eq!(target_hist.count, 12);
        assert_eq!(target_hist.counts, [12, 0, 0, 0, 0]);
        let laser_hist = &export
            .diagnostics
            .per_feature_residuals
            .laser_hist_per_cam
            .as_ref()
            .unwrap()[0];
        assert_eq!(laser_hist.count, 15);
        assert_eq!(laser_hist.counts, [15, 0, 0, 0, 0]);
    }

    #[test]
    fn export_uses_scheimpflug_sensor_for_target_residuals() {
        // Regression test: target reprojection
        // residuals must use the calibrated Scheimpflug sensor, not a plain
        // pinhole. The setup constructs ground-truth pixels with a non-zero
        // Scheimpflug tilt; if the export rebuilds a sensor-less PinholeCamera
        // (the bug), the resulting `error_px` values will be much larger than
        // 1e-6 px because the ground-truth pixels embed the tilt that the
        // bare pinhole projection ignores.
        let intrinsics = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
        };
        let distortion = BrownConrady5::default();
        let sensor = ScheimpflugParams {
            tilt_x: 0.05,
            tilt_y: -0.03,
        };
        // Project through the full Scheimpflug-tilted camera to generate
        // ground-truth pixels.
        let camera = Camera::new(Pinhole, distortion, sensor.compile(), intrinsics);

        let board = vec![
            Pt3::new(0.0, 0.0, 0.0),
            Pt3::new(0.05, 0.0, 0.0),
            Pt3::new(0.0, 0.05, 0.0),
            Pt3::new(0.05, 0.05, 0.0),
        ];
        let pose = Iso3::from_parts(
            nalgebra::Translation3::new(0.0, 0.0, 1.0),
            nalgebra::UnitQuaternion::identity(),
        );
        let pixels: Vec<Pt2> = board
            .iter()
            .map(|p| {
                let p_cam = pose * p;
                camera.project_point_c(&p_cam.coords).unwrap()
            })
            .collect();
        let dataset = LaserlineDataset::new(vec![View::new(
            CorrespondenceView::new(board.clone(), pixels).unwrap(),
            LaserlineMeta::new(vec![Pt2::new(320.0, 240.0)]),
        )])
        .unwrap();
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 0.0, 1.0)).normalize(), -1.0).unwrap();
        let params = LaserlineParams::new(
            bc_camera(
                intrinsics,
                distortion,
                SensorParams::Scheimpflug { params: sensor },
            ),
            vec![pose],
            plane,
        )
        .unwrap();
        let output = LaserlineDeviceEstimate {
            estimate: LaserlineEstimate::new(params, SolveReport::new(0.0, 0), Default::default()),
            stats: LaserlineStats::new(0.0, 0.0, vec![0.0], vec![0.0]),
        };

        let export =
            LaserlineDeviceProblem::export(&dataset, &output, &LaserlineDeviceConfig::default())
                .expect("export");
        assert_eq!(export.diagnostics.per_feature_residuals.target.len(), 4);
        for r in &export.diagnostics.per_feature_residuals.target {
            let err = r.error_px.expect("residual missing");
            assert!(
                err < 1e-6,
                "feature {} error_px {} should be near zero with correct sensor model",
                r.feature,
                err
            );
        }
    }

    #[test]
    fn validate_config_checks_the_camera() {
        use vision_calibration_core::{CameraModelSpec, DistortionKind};
        let config = LaserlineDeviceConfig {
            camera: CameraConfig::new(CameraModelSpec::pinhole(
                DistortionKind::None,
                SensorKind::Scheimpflug,
            )),
            ..LaserlineDeviceConfig::default()
        };
        let err = LaserlineDeviceProblem::validate_config(&config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("distortion model"), "{err}");
        let mut config = LaserlineDeviceConfig::default();
        config.camera.fix.sensor = Some(vec!["tilt_x".into()]);
        let err = LaserlineDeviceProblem::validate_config(&config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("tilt_x"), "{err}");
    }

    #[test]
    fn the_linear_stage_fits_only_what_the_bundle_adjustment_estimates() {
        use vision_calibration_core::{CameraModelSpec, DistortionKind};
        let tangential_held = |config: &LaserlineDeviceConfig| {
            config.init_opts().pinhole.distortion_opts.fix_tangential
        };
        // A frontal camera: free by default, held when its fix list holds them.
        let mut config = LaserlineDeviceConfig::default();
        assert!(!tangential_held(&config));
        config.camera.fix.distortion = Some(vec!["k3".into(), "p1".into(), "p2".into()]);
        assert!(tangential_held(&config));
        // A tilted device holds its tilt by default, so the tangential terms
        // follow the untilted default list; estimating the tilt holds them.
        let mut config = LaserlineDeviceConfig {
            camera: CameraConfig::new(CameraModelSpec::pinhole(
                DistortionKind::BrownConrady5,
                SensorKind::Scheimpflug,
            )),
            ..LaserlineDeviceConfig::default()
        };
        assert!(!tangential_held(&config));
        config.camera.fix.sensor = Some(Vec::new());
        assert!(tangential_held(&config));
    }

    /// A session embeds its input: one written before the input became an
    /// object (version 2) is rejected by the strict version check.
    #[test]
    fn a_session_of_the_list_input_is_rejected() {
        let (dataset, _) = make_synthetic_scenario();
        let mut session = crate::session::CalibrationSession::<LaserlineDeviceProblem>::new();
        session.set_input(dataset).unwrap();
        let json = session.to_json().unwrap();
        assert!(json.contains("\"schema_version\": 3"), "{json}");
        let old = json.replace("\"schema_version\": 3", "\"schema_version\": 2");
        let err = crate::session::CalibrationSession::<LaserlineDeviceProblem>::from_json(&old)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("session schema version 2 does not match expected version 3"),
            "{err}"
        );
    }

    #[test]
    fn export_names_the_laser_residual_and_reads_without_it() {
        let (dataset, output) = make_synthetic_scenario();
        let mut config = LaserlineDeviceConfig::default();
        config.optimize.laser_residual_type = LaserlineResidualType::PointToPlane;
        let export = LaserlineDeviceProblem::export(&dataset, &output, &config).expect("export");
        assert_eq!(
            export.laser_residual_type,
            Some(LaserlineResidualType::PointToPlane)
        );
        let mut json = serde_json::to_value(&export).unwrap();
        assert_eq!(json["laser_residual_type"], "point_to_plane");
        let restored: LaserlineDeviceExport = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(restored.laser_residual_type, export.laser_residual_type);

        // An export written before the field existed still reads, without it.
        json.as_object_mut().unwrap().remove("laser_residual_type");
        let old: LaserlineDeviceExport = serde_json::from_value(json).unwrap();
        assert_eq!(old.laser_residual_type, None);
        let rewritten = serde_json::to_value(&old).unwrap();
        assert!(rewritten.get("laser_residual_type").is_none());
    }

    #[test]
    fn export_per_feature_residuals_json_roundtrip() {
        let (dataset, output) = make_synthetic_scenario();
        let export =
            LaserlineDeviceProblem::export(&dataset, &output, &LaserlineDeviceConfig::default())
                .expect("export");
        let json = serde_json::to_string(&export).unwrap();
        let restored: LaserlineDeviceExport = serde_json::from_str(&json).unwrap();
        assert_eq!(
            restored.diagnostics.per_feature_residuals.target.len(),
            export.diagnostics.per_feature_residuals.target.len()
        );
        assert_eq!(
            restored.diagnostics.per_feature_residuals.laser.len(),
            export.diagnostics.per_feature_residuals.laser.len()
        );
        assert_eq!(
            restored
                .diagnostics
                .per_feature_residuals
                .target_hist_per_cam,
            export.diagnostics.per_feature_residuals.target_hist_per_cam
        );
        assert_eq!(
            restored
                .diagnostics
                .per_feature_residuals
                .laser_hist_per_cam,
            export.diagnostics.per_feature_residuals.laser_hist_per_cam
        );
    }
}
