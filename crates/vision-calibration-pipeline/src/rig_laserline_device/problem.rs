//! [`ProblemType`] implementation for rig-level laserline calibration.

use crate::Error;
use crate::rig_handeye::RigHandeyeExport;
use serde::{Deserialize, Serialize};
use vision_calibration_core::LaserPlane;
use vision_calibration_core::stated_covariance;
use vision_calibration_core::{
    CameraParams, Iso3, NoMeta, RigDataset, RigView, RigViewObs, TargetCover, Uncertainty,
};
use vision_calibration_optim::{
    LaserlineResidualType, LaserlineStats, RigLaserlineDataset, RigLaserlineEstimate, RobustLoss,
    compute_rig_laserline_feature_residuals, handeye_upstream_uncertainty,
};

use crate::common::config::{SolverConfig, check_laser_residual};
use crate::common::{ExportDiagnostics, ProblemKind, VersionedExport, read_schema_version};
use crate::rig_family::{add_rig_laser_residuals, rig_target_residuals};
use crate::session::{ProblemState, ProblemType};
use vision_calibration_dataset::LaserScatter;

use super::state::RigLaserlineDeviceState;

/// Upstream rig calibration (frozen starting point).
///
/// Mirrors a rig hand-eye result's per-camera parameters + cam→rig poses,
/// plus the per-view rig→target poses the downstream laserline dataset
/// spans. Each camera is evaluated in its own model: any distortion kind,
/// and an identity or Scheimpflug sensor.
///
/// The planes are fitted with these parameters held at their values; their
/// `uncertainty` decides whether the planes' covariance carries theirs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigUpstreamCalibration {
    /// Per-camera parameters, each in its camera's model.
    pub cameras: Vec<CameraParams>,
    /// Per-camera extrinsics `cam_se3_rig` (T_C_R).
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub cam_se3_rig: Vec<Iso3>,
    /// Per-view rig poses `rig_se3_target` (T_R_T).
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub rig_se3_target: Vec<Iso3>,
    /// The covariance of the parameters above, which the laser planes'
    /// covariance then carries: the cameras' parameters (`cam1.fx`, no
    /// prefix for a one-camera rig), their extrinsics
    /// (`cam1.cam_se3_rig.rx … tz`, a right perturbation of `cam_se3_rig`)
    /// and the views' target poses (`view3.rig_se3_target.rx … tz` among
    /// the shared parameters, correlated with the rest, or
    /// `rig_se3_target.rx … tz` in view 3's own block). Parameters it does
    /// not list count as exact. Unavailable, the default, holds all of them
    /// exact: the planes' covariance is then conditional on this
    /// calibration. [`RigHandeyeExport::to_upstream_calibration`] fills it
    /// from the hand-eye calibration's. With a cover it may list the
    /// thickness, `target.cover_thickness`.
    #[serde(default)]
    pub uncertainty: Uncertainty,
    /// The transparent cover over the target the calibration modelled, if
    /// any: its target poses are the pattern's under the cover, and the
    /// laser lines scatter where `laser_scatter` says, on the cover's top
    /// surface (the plane its thickness above the pattern) or on the
    /// pattern under it.
    /// [`RigHandeyeExport::to_upstream_calibration`] fills it from the
    /// hand-eye calibration's. Absent for an uncovered target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Where the laser lines scatter on `target_cover`, required with a
    /// cover (there is no default) and refused without one.
    /// [`RigHandeyeExport::to_upstream_calibration`] fills it from the
    /// hand-eye calibration's declaration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_scatter: Option<LaserScatter>,
}

impl RigUpstreamCalibration {
    /// An upstream calibration from per-camera parameters `cameras`,
    /// extrinsics `cam_se3_rig` and per-view target poses `rig_se3_target`,
    /// with no covariance: the planes' covariance is then conditional on it.
    pub fn new(
        cameras: Vec<CameraParams>,
        cam_se3_rig: Vec<Iso3>,
        rig_se3_target: Vec<Iso3>,
    ) -> Self {
        Self {
            cameras,
            cam_se3_rig,
            rig_se3_target,
            uncertainty: Uncertainty::default(),
            target_cover: None,
            laser_scatter: None,
        }
    }

    /// This calibration with the target seen through `cover` (`None`: an
    /// uncovered target).
    pub fn with_target_cover(mut self, cover: Option<TargetCover>) -> Self {
        self.target_cover = cover;
        self
    }

    /// This calibration with the laser lines scattering at `laser_scatter`
    /// on its cover (`None`: not declared).
    pub fn with_laser_scatter(mut self, laser_scatter: Option<LaserScatter>) -> Self {
        self.laser_scatter = laser_scatter;
        self
    }
}

impl RigHandeyeExport {
    /// Build a [`RigUpstreamCalibration`] from this hand-eye result, with
    /// one rig→target pose per view of the downstream laserline dataset.
    ///
    /// Each entry of `rig_se3_target` is the target's pose at one view of the
    /// laserline dataset, through this calibration's hand-eye chain: this
    /// export's own `rig_se3_target` when the laser views are its views, or
    /// the chain at the laser views' robot poses (`EyeInHand`: `T_R_T =
    /// T_G_R⁻¹ · T_B_G⁻¹ · T_B_T`; `EyeToHand`: `T_R_T = T_R_B · T_B_G ·
    /// T_G_T`).
    ///
    /// The upstream's cover is this calibration's `target_cover`, with its
    /// declared `laser_scatter`. Its
    /// `uncertainty` is this calibration's, in the upstream's terms: the cameras and extrinsics as they are, and the
    /// hand-eye and target poses as each view's `rig_se3_target`, correlated
    /// across views and with the cameras. The robot poses, with any per-view
    /// corrections this calibration estimated, count as exact.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if the export's camera and
    /// `cam_se3_rig` counts differ or the covariance lists part of a pose.
    pub fn to_upstream_calibration(
        &self,
        rig_se3_target: Vec<Iso3>,
    ) -> Result<RigUpstreamCalibration, Error> {
        if self.cam_se3_rig.len() != self.cameras.len() {
            return Err(Error::invalid_input(format!(
                "cam_se3_rig count {} != camera count {}",
                self.cam_se3_rig.len(),
                self.cameras.len()
            )));
        }
        let uncertainty = handeye_upstream_uncertainty(
            &self.uncertainty,
            self.handeye.mode(),
            self.handeye.handeye().pose(),
            self.cameras.len(),
            &rig_se3_target,
        )?;
        Ok(RigUpstreamCalibration {
            cameras: self.cameras.clone(),
            cam_se3_rig: self.cam_se3_rig.clone(),
            rig_se3_target,
            uncertainty,
            target_cover: self.target_cover,
            laser_scatter: self.laser_scatter,
        })
    }
}

/// Input for rig laserline calibration: dataset + frozen upstream calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigLaserlineDeviceInput {
    /// Per-view, per-camera observations.
    pub dataset: RigLaserlineDataset,
    /// Upstream rig calibration (frozen).
    pub upstream: RigUpstreamCalibration,
}

impl RigLaserlineDeviceInput {
    /// The laserline observations `dataset` over the frozen calibration
    /// `upstream`.
    pub fn new(dataset: RigLaserlineDataset, upstream: RigUpstreamCalibration) -> Self {
        Self { dataset, upstream }
    }
}

/// Configuration for rig laserline calibration.
///
/// Grouped by stage. `solver.max_iters` defaults to 200: this stage
/// refines only per-camera laser-plane parameters against an already-frozen
/// rig geometry (three parameters per camera), so iterations are nearly
/// free.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct RigLaserlineDeviceConfig {
    /// The apex of each camera's laser fan (the point its rays spread from)
    /// in that camera's frame, metres; one per camera, in camera order.
    /// Required when the laser lines scatter on the pattern under the
    /// target's cover (`laser_scatter: pattern`): a
    /// sheet refracts entering the cover, and a fan does not stay a plane
    /// inside it, so the fit traces each ray from the apex. Required too
    /// for a bend (`optimize.estimate_bend`), whichever surface the lines
    /// scatter on, and used only for these two. Only an apex's
    /// position within its laser plane matters (its foot on the fitted
    /// plane is used), and weakly: an error of 5 mm at 0.2 m moves the
    /// plane by about 5 µm, so values from the mechanical design serve.
    /// Default: none; the apexes are properties of the device.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub laser_apexes_cam: Vec<[f64; 3]>,
    /// Laser-plane refinement stage settings (`step_optimize`).
    pub optimize: PlaneOptimizeConfig,
    /// Solver engine settings.
    pub solver: SolverConfig,
}

impl Default for RigLaserlineDeviceConfig {
    fn default() -> Self {
        Self {
            laser_apexes_cam: Vec::new(),
            optimize: PlaneOptimizeConfig::default(),
            solver: SolverConfig {
                max_iters: 200,
                ..SolverConfig::default()
            },
        }
    }
}

/// The laser-plane refinement of a rig laserline calibration
/// (`step_optimize`): each camera's plane fitted to its laser pixels, the
/// cameras and the target poses held at the upstream calibration. The
/// target corners only place the target; with everything they constrain
/// held, they have no loss or weight here.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct PlaneOptimizeConfig {
    /// The laser residual: the line distance in pixels (the default) or the
    /// point-to-plane distance in meters.
    pub laser_residual_type: LaserlineResidualType,
    /// Robust loss on the laser residuals, its scale in the residual's unit:
    /// pixels for the line distance, meters for point-to-plane. Default
    /// Huber at 1, a pixel for the line distance; for point-to-plane a
    /// scale of 1 m is plain least squares in effect, so state one in
    /// meters to robustify it.
    pub laser_loss: RobustLoss,
    /// Estimate the bend of each laser's sheet
    /// ([`LaserBend`](vision_calibration_core::LaserBend)): one more
    /// parameter per camera, radians, for a laser whose fan leaves a plane
    /// (its line on a flat target is an arc). Needs
    /// `laser_apexes_cam`. The planes then carry the
    /// bend, and their covariance lists `cam<i>.plane.bend`. Lines that do
    /// not determine a bend, their fan too narrow, are an error.
    ///
    /// Default: `false`, planes. Turn it on when a check on views the fit
    /// did not use shows that it helps: a line's shape can also come from
    /// the extraction or the lens, which the bend would then take up.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimate_bend: bool,
    /// Estimate the shape of each laser's sheet beyond its bend too
    /// ([`LaserShape`](vision_calibration_core::LaserShape)): four more
    /// coefficients per camera, radians, of a smooth correction over the fan of
    /// the laser's rays, for a line that keeps a repeatable error along it
    /// with the bend. Needs `estimate_bend`. The covariance then lists
    /// `cam<i>.plane.shape3` to `cam<i>.plane.shape6`. At least three lines must cross every part of the
    /// fan; fewer, or lines too noisy, are an error.
    ///
    /// Default: `false`. It takes varied views of long lines, and takes up
    /// every error that depends only on the place along the line, the
    /// lens's and the extraction's with the laser's, so the result holds for the camera and the
    /// extraction it was fitted with. Turn it on when views the fit did not
    /// use show that it helps.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimate_shape: bool,
}

impl Default for PlaneOptimizeConfig {
    fn default() -> Self {
        Self {
            laser_residual_type: LaserlineResidualType::default(),
            laser_loss: RobustLoss::Huber { scale: 1.0 },
            estimate_bend: false,
            estimate_shape: false,
        }
    }
}

/// Export format for rig laserline calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigLaserlineDeviceExport {
    /// Export-type discriminator — always [`ProblemKind::RigLaserlineDevice`].
    pub kind: ProblemKind,

    /// Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
    /// Reading an export of another version is an error.
    #[serde(deserialize_with = "read_schema_version::<_, RigLaserlineDeviceExport>")]
    pub schema_version: u32,
    /// Per-camera laser planes in rig frame.
    pub laser_planes_rig: Vec<LaserPlane>,
    /// Per-camera laser planes in their own camera frames.
    pub laser_planes_cam: Vec<LaserPlane>,
    /// The upstream calibration's cover over the target: the planes were
    /// fitted to the lines on it, where `laser_scatter` says. Absent
    /// without a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Where the laser lines were taken to scatter on the cover
    /// ([`LaserScatter`]); present with a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_scatter: Option<LaserScatter>,
    /// The apex of each camera's laser fan in that camera's frame, metres,
    /// as the configuration stated them (`laser_apexes_cam`), in camera
    /// order: a measurement on the calibration's own covered target needs
    /// them ([`laser_snap`](crate::analysis::laser_snap)). Absent when the
    /// configuration stated none, and in exports of earlier versions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub laser_apexes_cam: Vec<[f64; 3]>,
    /// Per-camera stats (reprojection + laser residuals).
    pub per_cam_stats: Vec<LaserlineStats>,
    /// The laser residual the planes were fitted with, which sets the unit
    /// of each `per_cam_stats[i].mean_laser_error`: metres for
    /// `point_to_plane`, pixels for `line_dist_normalized`. Absent in exports
    /// written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_residual_type: Option<LaserlineResidualType>,

    /// Frozen upstream cameras, echoed so the export is self-contained for
    /// downstream viewers (3D rig scene, epipolar) — same field name as
    /// `RigHandeyeExport`. Empty when absent in the JSON (`serde(default)`).
    #[serde(default)]
    pub cameras: Vec<CameraParams>,
    /// Frozen upstream per-camera extrinsics `T_C_R`.
    #[serde(default)]
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub cam_se3_rig: Vec<Iso3>,
    /// Frozen upstream per-view rig poses `T_R_T`.
    #[serde(default)]
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub rig_se3_target: Vec<Iso3>,
    /// Mean target reprojection error (pixels) against the frozen
    /// upstream. Diagnostic echo — this problem type does not optimize
    /// reprojection.
    #[serde(default)]
    pub mean_reproj_error: f64,
    /// Per-camera mean target reprojection errors (pixels) against the frozen
    /// upstream, in camera order, over every target view of the camera
    /// (`per_cam_stats[i].mean_reproj_error` averages only the views that also
    /// have laser pixels); `0.0` for a camera with no projected feature, and
    /// empty in exports serialized before this field existed.
    #[serde(default)]
    pub per_cam_reproj_errors: Vec<f64>,
    /// Residuals and the image manifest: evidence for viewers and
    /// debugging, not part of the result.
    #[serde(default)]
    pub diagnostics: ExportDiagnostics,
    /// Covariance of the laser planes in their camera frames
    /// (`cam1.plane.nx … cam1.plane.d`). When the upstream calibration
    /// carries its covariance, the planes' carries its share, and the
    /// cameras' parameters and extrinsics are listed with it, correlated
    /// with the planes: a laser point's σ then has the whole calibration in
    /// it. The views' target poses enter the planes' share but are not
    /// listed. Without one, the covariance is conditional on the upstream
    /// calibration (its parameters are among `fixed`) and the planes of
    /// different cameras are uncorrelated. Each camera's plane is solved on
    /// its own, so each camera has its own noise levels.
    #[serde(default)]
    pub uncertainty: Uncertainty,
}

impl VersionedExport for RigLaserlineDeviceExport {
    const SCHEMA_VERSION: u32 = 1;
}

/// Rig laserline calibration problem.
#[derive(Debug)]
pub struct RigLaserlineDeviceProblem;

impl ProblemState for RigLaserlineDeviceProblem {
    type State = RigLaserlineDeviceState;
}

impl ProblemType for RigLaserlineDeviceProblem {
    type Config = RigLaserlineDeviceConfig;
    type Input = RigLaserlineDeviceInput;
    type Output = RigLaserlineEstimate;
    type Export = RigLaserlineDeviceExport;

    fn name() -> &'static str {
        "rig_laserline_device_v1"
    }

    fn schema_version() -> u32 {
        2
    }

    fn validate_input(input: &Self::Input) -> Result<(), Error> {
        stated_covariance(
            input
                .dataset
                .views
                .iter()
                .flat_map(|v| v.cameras.iter().flatten()),
        )?;
        let n = input.dataset.num_cameras;
        if input.dataset.views.is_empty() || n == 0 {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        match (&input.upstream.target_cover, input.upstream.laser_scatter) {
            (Some(_), None) => {
                return Err(Error::invalid_input(
                    "upstream.laser_scatter: a laser line on a covered target needs where it \
                     scatters (`cover_top`, on the cover's top surface, or `pattern`, on the \
                     pattern under it); there is no default. \
                     Declare it on the upstream calibration's cover \
                     (`target.cover.laser_scatter`) or set it on the upstream",
                ));
            }
            (None, Some(_)) => {
                return Err(Error::invalid_input(
                    "upstream.laser_scatter: set without a target_cover",
                ));
            }
            _ => {}
        }
        let mut cam_has_laser = vec![false; n];
        for (view_idx, view) in input.dataset.views.iter().enumerate() {
            if view.cameras.len() != n || view.laser_pixels.len() != n {
                return Err(Error::invalid_input(format!(
                    "view {view_idx} has {}/{} camera/laser slots, expected {n}",
                    view.cameras.len(),
                    view.laser_pixels.len()
                )));
            }
            for (c, pixels) in view.laser_pixels.iter().enumerate() {
                if pixels.as_ref().is_some_and(|p| !p.is_empty()) {
                    cam_has_laser[c] = true;
                }
            }
        }
        if !cam_has_laser.iter().any(|&has| has) {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        if input.upstream.cameras.len() != n || input.upstream.cam_se3_rig.len() != n {
            return Err(Error::invalid_input(format!(
                "upstream per-camera lengths must equal num_cameras ({n})"
            )));
        }
        if let Some(i) = input
            .upstream
            .cameras
            .iter()
            .position(|c| c.spec().is_none())
        {
            return Err(Error::invalid_input(format!(
                "upstream camera {i} has a general homography sensor; the laser residuals need \
                 a camera model (an identity or Scheimpflug sensor)"
            )));
        }
        if input.upstream.rig_se3_target.len() != input.dataset.num_views() {
            return Err(Error::invalid_input(format!(
                "upstream rig_se3_target has {} entries, expected {}",
                input.upstream.rig_se3_target.len(),
                input.dataset.num_views()
            )));
        }
        Ok(())
    }

    fn validate_config(config: &Self::Config) -> Result<(), Error> {
        config.solver.validate()?;
        crate::common::config::validate_robust_loss(
            config.optimize.laser_loss,
            "optimize.laser_loss",
        )?;
        crate::common::config::bend_laser_apexes(
            config.optimize.estimate_bend,
            &config.laser_apexes_cam,
            "laser_apexes_cam",
        )?;
        crate::common::config::check_estimate_shape(
            config.optimize.estimate_shape,
            config.optimize.estimate_bend,
        )?;
        Ok(())
    }

    fn validate_input_config(input: &Self::Input, config: &Self::Config) -> Result<(), Error> {
        crate::common::config::pattern_laser_apexes(
            input.upstream.laser_scatter,
            &config.laser_apexes_cam,
            Some(input.dataset.num_cameras),
            "laser_apexes_cam",
        )?;
        for (i, camera) in input.upstream.cameras.iter().enumerate() {
            if let Some(model) = camera.spec() {
                check_laser_residual(
                    config.optimize.laser_residual_type,
                    model,
                    &format!("optimize.laser_residual_type (camera {i})"),
                )?;
            }
        }
        Ok(())
    }

    fn export(
        input: &Self::Input,
        output: &Self::Output,
        config: &Self::Config,
    ) -> Result<Self::Export, Error> {
        let n = input.dataset.num_cameras;
        let upstream = &input.upstream;

        // Build a RigDataset<NoMeta> from the laser dataset's target slot for
        // target residual computation.
        let target_dataset = RigDataset::<NoMeta>::new(
            input
                .dataset
                .views
                .iter()
                .map(|v| RigView::new(RigViewObs::new(v.cameras.clone()), NoMeta))
                .collect(),
            n,
        )?;
        let mut per_feature_residuals = rig_target_residuals(
            &upstream.cameras,
            &target_dataset,
            &upstream.cam_se3_rig,
            &upstream.rig_se3_target,
            upstream.target_cover.as_ref(),
            None,
        )?;

        let laser = compute_rig_laserline_feature_residuals(
            &input.dataset,
            &upstream.cameras,
            &upstream.cam_se3_rig,
            &upstream.rig_se3_target,
            &output.laser_planes_cam,
            upstream.target_cover.as_ref(),
            crate::common::config::pattern_laser_apexes(
                upstream.laser_scatter,
                &config.laser_apexes_cam,
                Some(n),
                "laser_apexes_cam",
            )?
            .as_deref(),
        )?;
        add_rig_laser_residuals(&mut per_feature_residuals, n, laser);

        // Mean over all finite per-feature reprojection errors — the
        // viewer-facing headline number (against the frozen upstream).
        let mut per_cam_sums = vec![(0.0, 0usize); n];
        let mut err_sum = 0.0;
        let mut err_count = 0usize;
        for r in &per_feature_residuals.target {
            if let Some(e) = r.error_px.filter(|v| v.is_finite()) {
                err_sum += e;
                err_count += 1;
                if let Some(slot) = per_cam_sums.get_mut(r.camera) {
                    slot.0 += e;
                    slot.1 += 1;
                }
            }
        }
        if err_count == 0 {
            return Err(Error::numerical(
                "no target feature projects through the calibrated cameras, so the \
                 export has no reprojection error to report",
            ));
        }
        let mean_reproj_error = err_sum / err_count as f64;
        let per_cam_reproj_errors = per_cam_sums
            .into_iter()
            .map(|(s, c)| if c > 0 { s / c as f64 } else { 0.0 })
            .collect();

        Ok(RigLaserlineDeviceExport {
            kind: ProblemKind::RigLaserlineDevice,
            schema_version: RigLaserlineDeviceExport::SCHEMA_VERSION,
            laser_planes_rig: output.laser_planes_rig.clone(),
            laser_planes_cam: output.laser_planes_cam.clone(),
            target_cover: upstream.target_cover,
            laser_scatter: upstream.laser_scatter,
            laser_apexes_cam: config.laser_apexes_cam.clone(),
            per_cam_stats: output.per_cam_stats.clone(),
            laser_residual_type: Some(config.optimize.laser_residual_type),
            cameras: upstream.cameras.clone(),
            cam_se3_rig: upstream.cam_se3_rig.clone(),
            rig_se3_target: upstream.rig_se3_target.clone(),
            mean_reproj_error,
            per_cam_reproj_errors,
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

    fn make_minimal_export() -> RigLaserlineDeviceExport {
        // Construct an export directly — RigLaserlineDeviceExport is
        // `#[non_exhaustive]` so external callers can't, but in-module
        // tests can. This keeps the manifest tests independent of the
        // upstream calibration setup needed to drive `export()`.
        RigLaserlineDeviceExport {
            kind: ProblemKind::RigLaserlineDevice,
            schema_version: RigLaserlineDeviceExport::SCHEMA_VERSION,
            laser_planes_rig: Vec::new(),
            laser_planes_cam: Vec::new(),
            target_cover: None,
            laser_scatter: None,
            laser_apexes_cam: Vec::new(),
            per_cam_stats: Vec::new(),
            laser_residual_type: None,
            cameras: Vec::new(),
            cam_se3_rig: Vec::new(),
            rig_se3_target: Vec::new(),
            mean_reproj_error: 0.0,
            per_cam_reproj_errors: Vec::new(),
            diagnostics: ExportDiagnostics::default(),
            uncertainty: Uncertainty::default(),
        }
    }

    #[test]
    fn export_image_manifest_defaults_absent_from_wire() {
        // ADR 0014: when the pipeline emits an export the manifest is
        // None and `skip_serializing_if` keeps existing serialized JSON byte-stable.
        let export = make_minimal_export();
        assert!(export.diagnostics.image_manifest.is_none());

        let json = serde_json::to_string(&export).unwrap();
        assert!(
            !json.contains("image_manifest"),
            "absent manifest must not appear on the wire"
        );
        let restored: RigLaserlineDeviceExport = serde_json::from_str(&json).unwrap();
        assert!(restored.diagnostics.image_manifest.is_none());
    }

    #[test]
    fn export_laser_residual_type_roundtrips_and_is_optional() {
        let mut export = make_minimal_export();
        export.laser_residual_type = Some(LaserlineResidualType::LineDistNormalized);
        let json = serde_json::to_value(&export).unwrap();
        assert_eq!(json["laser_residual_type"], "line_dist_normalized");
        let restored: RigLaserlineDeviceExport = serde_json::from_value(json).unwrap();
        assert_eq!(
            restored.laser_residual_type,
            Some(LaserlineResidualType::LineDistNormalized)
        );

        // Absent in an export written before the field existed.
        let json = serde_json::to_string(&make_minimal_export()).unwrap();
        assert!(!json.contains("laser_residual_type"));
        let restored: RigLaserlineDeviceExport = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.laser_residual_type, None);
    }

    #[test]
    fn export_image_manifest_roundtrip_with_tiled_roi() {
        // A tiled six-camera rig writes a single 4320×540 PNG per pose
        // and references each of its six 720×540 camera tiles via ROI;
        // mirror that shape here so any future change to PixelRect or
        // FrameRef serialization is caught at PR time.
        use vision_calibration_core::{FrameRef, PixelRect};

        let mut export = make_minimal_export();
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
        let restored: RigLaserlineDeviceExport = serde_json::from_str(&json).unwrap();
        let manifest = restored
            .diagnostics
            .image_manifest
            .expect("manifest survives roundtrip");
        assert_eq!(manifest.frames.len(), 6);
        assert_eq!(manifest.frames[0].camera, 0);
        assert_eq!(manifest.frames[5].roi.unwrap().x, 5 * 720);
    }
}
