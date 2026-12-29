//! [`ProblemType`] implementation for joint rig hand-eye laserline calibration.

use crate::Error;
use crate::common::config::{RobotPoseConfig, SolverConfig, check_laser_residual};
use crate::common::{
    ExportDiagnostics, HandeyeSolution, ProblemKind, VersionedExport, read_schema_version,
};
use crate::rig_handeye::{RigHandeyeConfig, RigHandeyeProblem};
use crate::rig_laserline_device::{
    PlaneOptimizeConfig, RigLaserlineDeviceConfig, RigLaserlineDeviceProblem,
};
use serde::{Deserialize, Serialize};
use vision_calibration_core::LaserPlane;
use vision_calibration_core::stated_covariance;
use vision_calibration_core::{
    CameraFix, CameraModelSpec, CameraParams, Iso3, RigDataset, RigView, RigViewObs, TargetCover,
    Uncertainty,
};
use vision_calibration_dataset::LaserScatter;
use vision_calibration_optim::{
    HandeyeMode, LaserlineResidualType, RigHandeyeLaserlineDataset, RigHandeyeLaserlineEstimate,
    RigHandeyeLaserlinePerCamStats, RigHandeyeLaserlineView, RigLaserlineDataset, RobotRefinement,
    RobustLoss, SolverBackend, compute_rig_laserline_feature_residuals,
    handeye_observer_se3_target,
};

use crate::rig_family::{add_rig_laser_residuals, rig_target_residuals};
use crate::session::{InvalidationPolicy, ProblemState, ProblemType};

use super::state::RigHandeyeLaserlineState;

/// Input for joint rig hand-eye laserline calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigHandeyeLaserlineInput {
    /// Per-view target observations, laser pixels, and robot poses.
    pub views: Vec<RigHandeyeLaserlineView>,
    /// Number of cameras in the rig.
    pub num_cameras: usize,
}

impl RigHandeyeLaserlineInput {
    /// The views `views` of a rig of `num_cameras` cameras.
    pub fn new(views: Vec<RigHandeyeLaserlineView>, num_cameras: usize) -> Self {
        Self { views, num_cameras }
    }

    /// Number of views.
    pub fn num_views(&self) -> usize {
        self.views.len()
    }

    pub(crate) fn laserline_dataset(&self) -> Result<RigLaserlineDataset, Error> {
        RigLaserlineDataset::new(
            self.views.iter().map(|v| v.obs.clone()).collect(),
            self.num_cameras,
        )
        .map_err(Error::from)
    }

    pub(crate) fn joint_dataset(
        &self,
        mode: HandeyeMode,
    ) -> Result<RigHandeyeLaserlineDataset, Error> {
        RigHandeyeLaserlineDataset::new(self.views.clone(), self.num_cameras, mode)
            .map_err(Error::from)
    }

    pub(crate) fn handeye_dataset(
        &self,
    ) -> Result<RigDataset<vision_calibration_optim::RobotPoseMeta>, Error> {
        let views = self
            .views
            .iter()
            .map(|v| RigView::new(RigViewObs::new(v.obs.cameras.clone()), v.meta.clone()))
            .collect();
        RigDataset::new(views, self.num_cameras).map_err(Error::from)
    }
}

/// Configuration for joint rig hand-eye laserline calibration.
///
/// The calibration runs two warm-start problems and then its own joint
/// solve. Each warm start is configured by its problem's whole config —
/// `handeye` a rig hand-eye calibration, `laserline` a rig laserline
/// calibration of the planes against that frozen geometry — and every one
/// of their fields applies to that stage. The joint bundle adjustment is
/// configured by `joint_optimize` and `solver`, the same shape as a
/// single-camera laserline device's `optimize` and `solver`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct RigHandeyeLaserlineConfig {
    /// The warm-start rig hand-eye calibration: cameras, extrinsics,
    /// hand-eye transform and target reference pose. Its `rig`
    /// reference camera also fixes the rig gauge of the joint solve.
    pub handeye: RigHandeyeConfig,
    /// The warm-start laser-plane stage against the frozen hand-eye
    /// geometry: its `optimize` and `solver` settings.
    pub laserline: RigLaserlineDeviceConfig,
    /// The joint bundle-adjustment stage.
    pub joint_optimize: JointOptimizeConfig,
    /// Solver engine settings of the joint stage. `max_iters` defaults to
    /// 30: the stage starts from both warm starts and needs few iterations.
    pub solver: SolverConfig,
}

impl Default for RigHandeyeLaserlineConfig {
    fn default() -> Self {
        Self {
            handeye: RigHandeyeConfig::default(),
            laserline: RigLaserlineDeviceConfig {
                optimize: PlaneOptimizeConfig {
                    laser_residual_type: LaserlineResidualType::PointToPlane,
                    ..PlaneOptimizeConfig::default()
                },
                ..RigLaserlineDeviceConfig::default()
            },
            joint_optimize: JointOptimizeConfig::default(),
            solver: SolverConfig {
                max_iters: 30,
                ..SolverConfig::default()
            },
        }
    }
}

/// Final joint BA options.
///
/// The joint stage always pins the upstream rig's reference camera
/// (`handeye.rig.reference_camera_idx`) — see `joint_fix_extrinsics`. Each
/// camera's fixed parameters are named lists in that camera's model
/// (`fix`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct JointOptimizeConfig {
    /// Which laser residual drives the joint solve.
    pub laser_residual_type: LaserlineResidualType,
    /// Robust loss on the target-corner reprojection residuals; its scale is
    /// in pixels.
    pub reprojection_loss: RobustLoss,
    /// Robust loss on the laser residuals, its scale in the residual's unit
    /// (meters for point-to-plane, pixels for the line distance).
    pub laser_loss: RobustLoss,
    /// Weight of the reprojection residuals.
    pub reprojection_weight: f64,
    /// Weight of the laser residuals: each is scaled by
    /// `sqrt(laser_weight)`, so the weight multiplies its squared term in
    /// the cost. The residual is in metres for point-to-plane and in pixels
    /// for the line distance. Use a positive, finite value. Default
    /// `1.0e4`, sized for the point-to-plane residual (the default type):
    /// it scales a plane distance by 100, so a tenth of a millimetre weighs
    /// as a hundredth of a pixel of reprojection. With the line distance,
    /// already in pixels, a weight near 1 puts the two residuals on the same
    /// scale.
    pub laser_weight: f64,
    /// Camera parameters held fixed in the joint stage, one entry per camera
    /// in camera order, each named per slot in that camera's model
    /// (`{"distortion": ["k3", "p1", "p2"], "sensor": ["tilt_x"]}`); a slot
    /// left out of an entry keeps the model's default. Empty (the default)
    /// gives every camera the fix lists its warm start held: its `fix` in
    /// `handeye.camera` (or `handeye.camera_overrides`), the model's default
    /// where that leaves a slot unset (`k3` of Brown-Conrady; everything but
    /// the low-order radial terms under a Scheimpflug sensor). So the joint
    /// stage refines every camera parameter the warm start estimated, the
    /// tangential and higher-order distortion terms included: the joint
    /// covariance is conditional on what the stage holds, and a held term
    /// would keep its warm-start error out of the stated standard
    /// deviations of everything correlated with it. A name the camera's
    /// model does not have is a configuration error.
    #[serde(default)]
    pub fix: Vec<CameraFix>,
    /// Fix the hand-eye transform during the joint stage.
    pub fix_handeye: bool,
    /// Fix the static target's pose (the hand-eye solution's target pose:
    /// `base_se3_target` eye-in-hand, `gripper_se3_target` eye-to-hand)
    /// during the joint stage.
    pub fix_target_pose: bool,
    /// Robot-pose refinement settings for the joint stage.
    pub robot_poses: RobotPoseConfig,
}

impl Default for JointOptimizeConfig {
    fn default() -> Self {
        Self {
            laser_residual_type: LaserlineResidualType::PointToPlane,
            reprojection_loss: RobustLoss::None,
            laser_loss: RobustLoss::None,
            reprojection_weight: 1.0,
            laser_weight: 1.0e4,
            fix: Vec::new(),
            fix_handeye: false,
            fix_target_pose: false,
            robot_poses: RobotPoseConfig::default(),
        }
    }
}

/// Export format for joint rig hand-eye laserline calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigHandeyeLaserlineExport {
    /// Export-type discriminator — always [`ProblemKind::RigHandeyeLaserline`].
    pub kind: ProblemKind,

    /// Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
    /// Reading an export of another version is an error.
    #[serde(deserialize_with = "read_schema_version::<_, RigHandeyeLaserlineExport>")]
    pub schema_version: u32,
    /// Per-camera laser planes in rig frame.
    pub laser_planes_rig: Vec<LaserPlane>,
    /// Per-camera laser planes in camera frame.
    pub laser_planes_cam: Vec<LaserPlane>,
    /// The transparent cover over the target the calibration modelled, its
    /// thickness as the joint stage left it (estimated when the config says
    /// so; its standard deviation is `target.cover_thickness` in
    /// `uncertainty`): the corners are seen through it and the laser planes
    /// were fitted to the lines on it, where `laser_scatter` says. Absent
    /// without a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Where the laser lines were taken to scatter on the cover
    /// ([`LaserScatter`]); present with a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_scatter: Option<LaserScatter>,
    /// The apex of each camera's laser fan in that camera's frame, metres,
    /// as the configuration stated them (`laserline.laser_apexes_cam`), in
    /// camera order: a measurement on the calibration's own covered target
    /// needs them ([`laser_snap`](crate::analysis::laser_snap)). Absent when the
    /// configuration stated none, and in exports of earlier versions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub laser_apexes_cam: Vec<[f64; 3]>,
    /// Joint per-camera stats.
    pub per_cam_stats: Vec<RigHandeyeLaserlinePerCamStats>,
    /// Per-camera parameters, each in its camera's model.
    pub cameras: Vec<CameraParams>,
    /// Per-camera extrinsics `cam_se3_rig` (T_C_R).
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub cam_se3_rig: Vec<Iso3>,
    /// Per-view target poses `rig_se3_target` (T_R_T).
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
    /// Mean target reprojection error (pixels).
    pub mean_reproj_error: f64,
    /// Per-camera target reprojection errors (pixels).
    pub per_cam_reproj_errors: Vec<f64>,
    /// Residuals and the image manifest: evidence for viewers and
    /// debugging, not part of the result.
    #[serde(default)]
    pub diagnostics: ExportDiagnostics,
    /// Covariance of the jointly refined parameters, labelled as the export
    /// fields (`cam1.fx`, `cam1.cam_se3_rig.tx`, `gripper_se3_rig.rz`), with
    /// each camera's laser plane in its camera frame (`cam1.plane.nx`).
    #[serde(default)]
    pub uncertainty: Uncertainty,
}

impl VersionedExport for RigHandeyeLaserlineExport {
    const SCHEMA_VERSION: u32 = 1;
}

/// Joint rig hand-eye laserline problem.
#[derive(Debug)]
pub struct RigHandeyeLaserlineProblem;

impl ProblemState for RigHandeyeLaserlineProblem {
    type State = RigHandeyeLaserlineState;
}

impl ProblemType for RigHandeyeLaserlineProblem {
    type Config = RigHandeyeLaserlineConfig;
    type Input = RigHandeyeLaserlineInput;
    type Output = RigHandeyeLaserlineEstimate;
    type Export = RigHandeyeLaserlineExport;

    fn name() -> &'static str {
        "rig_handeye_laserline_v1"
    }

    fn schema_version() -> u32 {
        5
    }

    fn validate_input(input: &Self::Input) -> Result<(), Error> {
        stated_covariance(
            input
                .views
                .iter()
                .flat_map(|v| v.obs.cameras.iter().flatten()),
        )?;
        if input.views.is_empty() {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        // One camera carrying its laser (a triangulation head) is a rig of one.
        if input.num_cameras == 0 {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        let mut cam_has_laser = vec![false; input.num_cameras];
        for (view_idx, view) in input.views.iter().enumerate() {
            if view.obs.cameras.len() != input.num_cameras
                || view.obs.laser_pixels.len() != input.num_cameras
            {
                return Err(Error::invalid_input(format!(
                    "view {view_idx} has {}/{} target/laser slots, expected {}",
                    view.obs.cameras.len(),
                    view.obs.laser_pixels.len(),
                    input.num_cameras
                )));
            }
            let t = view.meta.base_se3_gripper.translation.vector;
            let q = view.meta.base_se3_gripper.rotation.quaternion();
            if !t.iter().chain(q.coords.iter()).all(|v| v.is_finite()) {
                return Err(Error::invalid_input(format!(
                    "view {view_idx} has non-finite robot pose"
                )));
            }
            for (c, pixels) in view.obs.laser_pixels.iter().enumerate() {
                if pixels.as_ref().is_some_and(|p| !p.is_empty()) {
                    cam_has_laser[c] = true;
                }
            }
        }
        if !cam_has_laser.iter().any(|&has| has) {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        Ok(())
    }

    fn validate_config(config: &Self::Config) -> Result<(), Error> {
        RigHandeyeProblem::validate_config(&config.handeye)?;
        config
            .handeye
            .target
            .require_laser_scatter("handeye.target")?;
        crate::common::config::pattern_laser_apexes(
            config.handeye.target.laser_scatter(),
            &config.laserline.laser_apexes_cam,
            None,
            "laserline.laser_apexes_cam",
        )?;
        if config.handeye.target.cover.is_some()
            && config.joint_optimize.robot_poses.prior().is_some()
            && config.solver.backend == SolverBackend::Factrs
        {
            // A covered laser residual with a robot-pose correction has
            // seven variables, one more than factrs takes.
            return Err(Error::invalid_input(
                "handeye.target.cover with joint_optimize.robot_poses refined needs the \
                 tiny-solver backend (solver.backend): factrs takes at most six variables per \
                 residual, and a laser line on a cover with a robot-pose correction has seven",
            ));
        }
        if config.handeye.target.blur_shift.is_some() {
            // The joint solve's target residuals do not model the shift; a
            // warm start that did would not match it.
            return Err(Error::invalid_input(
                "handeye.target.blur_shift: the joint laser calibration does not support a \
                 blur shift",
            ));
        }
        if config.laserline.optimize.estimate_bend {
            return Err(Error::invalid_input(
                "laserline.optimize.estimate_bend: the joint laser calibration does not estimate \
                 the bend of a laser's sheet; calibrate the rig's hand-eye first and the lasers \
                 against it (rig laserline device), which does",
            ));
        }
        if config.laserline.optimize.estimate_shape {
            return Err(Error::invalid_input(
                "laserline.optimize.estimate_shape: the joint laser calibration does not estimate \
                 the shape of a laser's sheet; calibrate the rig's hand-eye first and the lasers \
                 against it (rig laserline device), which does",
            ));
        }
        RigLaserlineDeviceProblem::validate_config(&config.laserline)?;
        config.solver.validate()?;
        crate::common::config::validate_robust_loss(
            config.joint_optimize.reprojection_loss,
            "joint_optimize.reprojection_loss",
        )?;
        crate::common::config::validate_robust_loss(
            config.joint_optimize.laser_loss,
            "joint_optimize.laser_loss",
        )?;
        config.joint_optimize.robot_poses.validate()?;
        Ok(())
    }

    fn validate_input_config(input: &Self::Input, config: &Self::Config) -> Result<(), Error> {
        crate::rig_handeye::RigHandeyeProblem::validate_input_config(
            &input.handeye_dataset()?,
            &config.handeye,
        )?;
        crate::common::config::pattern_laser_apexes(
            config.handeye.target.laser_scatter(),
            &config.laserline.laser_apexes_cam,
            Some(input.num_cameras),
            "laserline.laser_apexes_cam",
        )?;
        let models: Vec<CameraModelSpec> = (0..input.num_cameras)
            .map(|i| config.handeye.camera_for(i).model)
            .collect();
        for (i, &model) in models.iter().enumerate() {
            check_laser_residual(
                config.laserline.optimize.laser_residual_type,
                model,
                &format!("laserline.optimize.laser_residual_type (camera {i})"),
            )?;
            check_laser_residual(
                config.joint_optimize.laser_residual_type,
                model,
                &format!("joint_optimize.laser_residual_type (camera {i})"),
            )?;
        }
        joint_fix(config, &models).map(|_| ())
    }

    fn on_config_change() -> InvalidationPolicy {
        InvalidationPolicy::CLEAR_COMPUTED
    }

    fn export(
        input: &Self::Input,
        output: &Self::Output,
        config: &Self::Config,
    ) -> Result<Self::Export, Error> {
        export_joint(input, output, config)
    }
}

pub(crate) fn export_joint(
    input: &RigHandeyeLaserlineInput,
    estimate: &RigHandeyeLaserlineEstimate,
    config: &RigHandeyeLaserlineConfig,
) -> Result<RigHandeyeLaserlineExport, Error> {
    let params = &estimate.params;
    let cam_se3_rig = params.cam_se3_rig.clone();
    let solution = params.handeye;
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
        estimate
            .robot_refinement
            .as_ref()
            .map(|r| r.deltas.as_slice()),
    );
    let mut per_feature_residuals = rig_target_residuals(
        &params.cameras,
        &input.handeye_dataset()?,
        &cam_se3_rig,
        &rig_se3_target,
        params.target_cover.as_ref(),
        None,
    )?;

    let laser_dataset = input.laserline_dataset()?;
    let laser = compute_rig_laserline_feature_residuals(
        &laser_dataset,
        &params.cameras,
        &cam_se3_rig,
        &rig_se3_target,
        &params.laser_planes_cam,
        params.target_cover.as_ref(),
        params.laser_apexes_cam.as_deref(),
    )?;
    add_rig_laser_residuals(&mut per_feature_residuals, input.num_cameras, laser);

    Ok(RigHandeyeLaserlineExport {
        kind: ProblemKind::RigHandeyeLaserline,
        schema_version: RigHandeyeLaserlineExport::SCHEMA_VERSION,
        laser_planes_rig: estimate.laser_planes_rig.clone(),
        laser_planes_cam: params.laser_planes_cam.clone(),
        target_cover: params.target_cover,
        laser_scatter: config.handeye.target.laser_scatter(),
        laser_apexes_cam: config.laserline.laser_apexes_cam.clone(),
        per_cam_stats: estimate.per_cam_stats.clone(),
        cameras: params.cameras.clone(),
        cam_se3_rig,
        rig_se3_target,
        handeye: solution,
        robot_refinement: estimate.robot_refinement.clone(),
        mean_reproj_error: estimate.mean_reproj_error,
        per_cam_reproj_errors: estimate
            .per_cam_stats
            .iter()
            .map(|s| s.mean_reproj_error)
            .collect(),
        // Callers that have the images fill `image_manifest`; the
        // pipeline never has image paths.
        diagnostics: ExportDiagnostics::new(per_feature_residuals),
        uncertainty: estimate.uncertainty.clone(),
    })
}

/// The joint stage's fixed parameters of each camera of `models`: its entry
/// of `config.joint_optimize.fix`, or, when that list is empty, the camera's
/// own `fix` lists (`config.handeye.camera_for`), which its warm start held.
///
/// The joint covariance is conditional on what the stage holds, so it holds
/// nothing the warm start estimated: a held term would keep the warm start's
/// noisy value, and the stated σ of everything correlated with it would fall
/// short.
///
/// # Errors
///
/// [`Error::InvalidInput`] when `config.joint_optimize.fix` has neither zero
/// nor one entry per camera, or an entry names a parameter its camera's
/// model does not have.
pub(crate) fn joint_fix(
    config: &RigHandeyeLaserlineConfig,
    models: &[CameraModelSpec],
) -> Result<Vec<CameraFix>, Error> {
    let configured = &config.joint_optimize.fix;
    if configured.is_empty() {
        return Ok((0..models.len())
            .map(|i| config.handeye.camera_for(i).fix)
            .collect());
    }
    if configured.len() != models.len() {
        return Err(Error::invalid_input(format!(
            "joint_optimize.fix has {} entries; expected none or one per camera ({})",
            configured.len(),
            models.len()
        )));
    }
    for (i, (fix, model)) in configured.iter().zip(models).enumerate() {
        fix.resolve(*model)
            .map_err(|e| Error::invalid_input(format!("joint_optimize.fix[{i}]: {e}")))?;
    }
    Ok(configured.clone())
}

/// The joint stage pins the extrinsic of the configured reference camera
/// (`reference_camera_idx`), not camera 0.
pub(crate) fn joint_fix_extrinsics(reference_camera_idx: usize, n: usize) -> Vec<bool> {
    (0..n).map(|idx| idx == reference_camera_idx).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use vision_calibration_core::{DistortionKind, SensorKind};

    #[test]
    fn config_json_roundtrip_preserves_joint_defaults() {
        let cfg = RigHandeyeLaserlineConfig::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let restored: RigHandeyeLaserlineConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(
            restored.joint_optimize.laser_residual_type,
            LaserlineResidualType::PointToPlane
        );
        assert_eq!(restored.joint_optimize.laser_weight, 1.0e4);
        assert!(restored.joint_optimize.robot_poses.prior().is_some());
        assert!(restored.joint_optimize.fix.is_empty());
    }

    /// The hand-eye warm start's `rig.pose_averaging` reaches the joint
    /// config, round-trips, and is checked by its validation.
    #[test]
    fn config_accepts_the_nested_pose_averaging() {
        use crate::common::config::PoseAveraging;
        use vision_calibration_linear::extrinsics::RobustMeanOptions;

        let mut value = serde_json::to_value(RigHandeyeLaserlineConfig::default()).unwrap();
        assert!(value["handeye"]["rig"].get("pose_averaging").is_none());
        value["handeye"]["rig"]["pose_averaging"] = serde_json::json!({
            "kind": "robust", "rotation_scale": 0.03, "translation_scale": 0.005
        });
        let cfg: RigHandeyeLaserlineConfig = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            cfg.handeye.rig.pose_averaging,
            PoseAveraging::Robust(RobustMeanOptions::new(0.03, 0.005))
        );
        assert!(RigHandeyeLaserlineProblem::validate_config(&cfg).is_ok());

        value["handeye"]["rig"]["pose_averaging"]["rotation_scale"] = serde_json::json!(0.0);
        let bad: RigHandeyeLaserlineConfig = serde_json::from_value(value).unwrap();
        let err = RigHandeyeLaserlineProblem::validate_config(&bad)
            .unwrap_err()
            .to_string();
        assert!(err.contains("rig.pose_averaging"), "{err}");
    }

    /// The joint stage holds by default nothing its warm start estimated:
    /// for every camera model, with the model's default fix lists and with
    /// lists a configuration set, each parameter the joint stage holds is
    /// held by every warm-start stage that solves the camera (the
    /// per-camera intrinsics, the rig and the hand-eye bundle adjustments).
    #[test]
    fn joint_fix_default_holds_only_what_the_warm_start_held() {
        use crate::rig_family::HandeyeStages;
        use vision_calibration_core::{FixedParams, ProjectionKind};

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
        let subset = |joint: &FixedParams, stage: &FixedParams, what: &str| {
            for (j, w, slot) in [
                (&joint.intrinsics, &stage.intrinsics, "intrinsics"),
                (&joint.projection, &stage.projection, "projection"),
                (&joint.distortion, &stage.distortion, "distortion"),
                (&joint.sensor, &stage.sensor, "sensor"),
            ] {
                assert!(
                    j.iter().all(|i| w.contains(i)),
                    "{what}: the joint stage holds {slot} {j:?}, the warm start only {w:?}"
                );
            }
        };
        for model in models {
            for fix in [CameraFix::default(), freed.clone(), held.clone()] {
                let mut config = RigHandeyeLaserlineConfig::default();
                config.handeye.camera.model = model;
                config.handeye.camera.fix = fix.clone();
                let joint = joint_fix(&config, &[model]).unwrap()[0]
                    .resolve(model)
                    .unwrap();
                let what = format!("{model:?} with {fix:?}");
                let intrinsics_stage = config.handeye.camera_for(0).fix.resolve(model).unwrap();
                subset(&joint, &intrinsics_stage, &what);
                let rig_stage = crate::rig_family::rig_ba_fix(
                    &config.handeye.camera_for(0),
                    config.handeye.rig.refine_intrinsics,
                    config.handeye.rig.refine_sensor,
                )
                .resolve(model)
                .unwrap();
                subset(&joint, &rig_stage, &what);
                let handeye_stage = RigHandeyeProblem::handeye_solve_options(&config.handeye, 1)
                    .fix[0]
                    .resolve(model)
                    .unwrap();
                subset(&joint, &handeye_stage, &what);
            }
        }
        // Brown-Conrady's tangential terms, which the warm start estimates,
        // are refined; its `k3`, which it holds, stays held.
        let config = RigHandeyeLaserlineConfig::default();
        let joint = joint_fix(&config, &[models[0]]).unwrap()[0]
            .resolve(models[0])
            .unwrap();
        assert_eq!(joint.distortion, vec![2]);
        assert!(joint.intrinsics.is_empty() && joint.sensor.is_empty());
    }

    fn joint_config(joint: &JointOptimizeConfig) -> RigHandeyeLaserlineConfig {
        RigHandeyeLaserlineConfig {
            joint_optimize: joint.clone(),
            ..RigHandeyeLaserlineConfig::default()
        }
    }

    #[test]
    fn joint_fix_entries_are_checked_per_camera() {
        let untilted =
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity);
        let mut config = JointOptimizeConfig {
            fix: vec![CameraFix::default()],
            ..JointOptimizeConfig::default()
        };
        let err = joint_fix(&joint_config(&config), &[untilted, untilted])
            .unwrap_err()
            .to_string();
        assert!(err.contains("one per camera"), "{err}");
        config.fix = vec![CameraFix::default(), {
            let mut value = CameraFix::default();
            value.sensor = Some(vec!["tilt_x".into()]);
            value
        }];
        let err = joint_fix(&joint_config(&config), &[untilted, untilted])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("joint_optimize.fix[1]") && err.contains("tilt_x"),
            "{err}"
        );
    }
}
