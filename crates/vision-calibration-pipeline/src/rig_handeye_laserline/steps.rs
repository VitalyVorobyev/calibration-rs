//! Step runner for joint rig hand-eye laserline calibration.

use crate::Error;
use crate::common::ProblemKind;
use crate::rig_handeye::{
    RigHandeyeExport, RigHandeyeProblem, RigHandeyeSeed, run_seeded as run_rig_handeye_seeded,
};
use crate::rig_laserline_device::{
    PlaneManualInit, RigLaserlineDeviceInput, RigLaserlineDeviceProblem, step_init_with_seed,
    step_optimize as step_laser_optimize,
};
use crate::session::CalibrationSession;
use serde::{Deserialize, Serialize};
use vision_calibration_core::LaserPlane;
use vision_calibration_core::{CameraModelSpec, CameraParams};
use vision_calibration_optim::{
    RigHandeyeLaserlineParams, RigHandeyeLaserlineSolveOptions, optimize_rig_handeye_laserline,
};

use super::problem::{
    RigHandeyeLaserlineConfig, RigHandeyeLaserlineInput, RigHandeyeLaserlineProblem, joint_fix,
    joint_fix_extrinsics,
};

/// Manual seeds for the warm start of the joint solve.
///
/// The joint solve starts from a rig hand-eye calibration (cameras,
/// `cam_se3_rig`, the hand-eye transform and the target reference pose) and
/// one laser plane per camera. Each field replaces one warm-start stage:
///
/// - `rig_handeye` — a rig hand-eye result of the same views, for example
///   from an earlier [`crate::rig_handeye`] run on this input. The `handeye`
///   stage is skipped and its export used as is: cameras, extrinsics,
///   hand-eye transform, target reference pose, per-view `rig_se3_target`
///   and robot-pose corrections. It must have one camera per input camera,
///   each in the model `handeye.camera` / `handeye.camera_overrides`
///   configure, one `rig_se3_target` per view (and one robot-pose correction
///   per view, if it has corrections), and the configured
///   `handeye_init.handeye_mode` with its hand-eye transform and target
///   reference pose.
/// - `laser_planes_cam` — one laser plane per camera, each in its camera's frame
///   (a design value, say). The `laserline` stage refines these
///   instead of fitting its starting planes linearly.
///
/// A field left `None` runs its stage as [`run_calibration`] does.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct JointManualInit {
    /// Rig hand-eye result to start from instead of running the `handeye`
    /// stage.
    pub rig_handeye: Option<RigHandeyeExport>,
    /// Per-camera laser planes (camera frame) the `laserline` stage
    /// starts from.
    pub laser_planes_cam: Option<Vec<LaserPlane>>,
}

impl JointManualInit {
    /// Construct an unseeded [`JointManualInit`] (runs both warm-start stages).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Run the full joint rig hand-eye laserline pipeline.
///
/// The same as [`run_calibration_with_seed`] with an empty seed: runs rig
/// hand-eye, fits the laser planes against its frozen geometry, then refines
/// everything jointly.
///
/// # Errors
///
/// Returns [`Error`] if any warm-start or joint optimization stage fails.
pub fn run_calibration(
    session: &mut CalibrationSession<RigHandeyeLaserlineProblem>,
) -> Result<(), Error> {
    run_calibration_with_seed(session, JointManualInit::default())
}

/// Run the joint rig hand-eye laserline pipeline from manual seeds.
///
/// A seeded field replaces its warm-start stage (see [`JointManualInit`]);
/// the others run as in [`run_calibration`]. The joint solve is the same.
///
/// # Errors
///
/// - [`Error::InvalidInput`] when the seed does not fit the input or the
///   config (camera count or models, view count, hand-eye mode, plane
///   count), raised before any solve.
/// - Any error of a warm-start stage or of the joint optimization.
pub fn run_calibration_with_seed(
    session: &mut CalibrationSession<RigHandeyeLaserlineProblem>,
    manual: JointManualInit,
) -> Result<(), Error> {
    run_seeded(session, manual, None)
}

/// The steps of [`run_calibration_with_seed`], the rig hand-eye warm start
/// seeded from `rig_seed` when one is given (and `manual.rig_handeye` is
/// not): the one step list of the workflow, seeded or not.
pub(crate) fn run_seeded(
    session: &mut CalibrationSession<RigHandeyeLaserlineProblem>,
    manual: JointManualInit,
    rig_seed: Option<RigHandeyeSeed>,
) -> Result<(), Error> {
    session.validate()?;
    let input = session.require_input()?.clone();
    let config = session.config.clone();
    let mode = config.handeye.handeye_init.handeye_mode;

    if let Err(err) = check_manual_init(&input, &config, &manual) {
        session.log_failure("joint_optimize", err.to_string());
        return Err(err);
    }
    let mut seeded = Vec::new();
    if manual.rig_handeye.is_some() {
        seeded.push("rig_handeye");
    }
    if manual.laser_planes_cam.is_some() {
        seeded.push("laser_planes_cam");
    }
    // An explicit warm-start export replaces the warm start, seeded or not.
    let rig_seed = rig_seed.filter(|_| manual.rig_handeye.is_none());
    if rig_seed.is_some() {
        seeded.push("rig_handeye warm start");
    }

    // The warm-start runs report their own steps after these.
    let rig_export = match manual.rig_handeye {
        Some(export) => export,
        None => {
            session.begin_step("rig_handeye")?;
            let mut handeye_session = CalibrationSession::<RigHandeyeProblem>::with_description(
                "joint_warmstart_handeye",
            );
            handeye_session.set_input(input.handeye_dataset()?)?;
            handeye_session.set_config(config.handeye.clone())?;
            handeye_session.set_control(session.control().clone());
            run_rig_handeye_seeded(&mut handeye_session, rig_seed)?;
            handeye_session.export()?
        }
    };

    session.begin_step("laser_planes")?;
    let laserline_dataset = input.laserline_dataset()?;
    let target_cover = joint_cover(&config, &rig_export);
    let upstream = rig_export
        .to_upstream_calibration(rig_export.rig_se3_target.clone())?
        .with_target_cover(target_cover)
        .with_laser_scatter(target_cover.and(config.handeye.target.laser_scatter()));
    let mut laser_session =
        CalibrationSession::<RigLaserlineDeviceProblem>::with_description("joint_warmstart_laser");
    laser_session.set_input(RigLaserlineDeviceInput {
        dataset: laserline_dataset.clone(),
        upstream,
    })?;
    laser_session.set_config(config.laserline.clone())?;
    laser_session.set_control(session.control().clone());
    let plane_seed = PlaneManualInit {
        laser_planes_cam: manual.laser_planes_cam,
    };
    laser_session.begin_step("init")?;
    step_init_with_seed(&mut laser_session, plane_seed, None)?;
    laser_session.begin_step("optimize")?;
    step_laser_optimize(&mut laser_session, None)?;
    let laser_export = laser_session.export()?;

    session.begin_step("joint_optimize")?;
    let joint_dataset = input.joint_dataset(mode)?;
    let joint_initial = joint_initial_from_exports(&rig_export, &laser_export)?
        .with_target_cover(target_cover)
        .with_laser_apexes(
            target_cover.and(crate::common::config::pattern_laser_apexes(
                config.handeye.target.laser_scatter(),
                &config.laserline.laser_apexes_cam,
                Some(input.num_cameras),
                "laserline.laser_apexes_cam",
            )?),
        );
    let initial_robot_deltas = rig_export
        .robot_refinement
        .as_ref()
        .map(|r| r.deltas.clone())
        .filter(|deltas| deltas.len() == input.num_views());
    let n = input.num_cameras;
    let (
        refine_robot_poses,
        robot_rot_sigma,
        robot_trans_sigma,
        estimate_robot_sigma,
        discount_view_scatter,
    ) = config.joint_optimize.robot_poses.solver_terms();
    let joint_opts = RigHandeyeLaserlineSolveOptions {
        laser_residual_type: config.joint_optimize.laser_residual_type,
        reprojection_loss: config.joint_optimize.reprojection_loss,
        laser_loss: config.joint_optimize.laser_loss,
        reprojection_weight: config.joint_optimize.reprojection_weight,
        laser_weight: config.joint_optimize.laser_weight,
        fix: joint_fix(&config, &joint_models(&joint_initial.cameras)?)?,
        fix_extrinsics: joint_fix_extrinsics(config.handeye.rig.reference_camera_idx, n),
        fix_handeye: config.joint_optimize.fix_handeye,
        fix_target_pose: config.joint_optimize.fix_target_pose,
        fix_planes: vec![false; n],
        refine_robot_poses,
        robot_rot_sigma,
        robot_trans_sigma,
        estimate_robot_sigma,
        discount_view_scatter,
        initial_robot_deltas,
        estimate_cover_thickness: config.handeye.target.estimates_cover_thickness(),
    };
    let backend_opts = config.solver.backend_options(session.control());

    let estimate =
        optimize_rig_handeye_laserline(joint_dataset, joint_initial, joint_opts, backend_opts)?;
    session.set_output(estimate.clone());
    let mut notes = format!(
        "mean_reproj={:.3}px, final_cost={:.3e}",
        estimate.mean_reproj_error, estimate.report.final_cost
    );
    if !seeded.is_empty() {
        notes.push_str(&format!(" (manual: {})", seeded.join(", ")));
    }
    session.log_success_with_notes("joint_optimize", notes);
    Ok(())
}

/// Check that a seed fits the input and the config.
///
/// # Errors
///
/// [`Error::InvalidInput`] naming the first mismatch.
fn check_manual_init(
    input: &RigHandeyeLaserlineInput,
    config: &RigHandeyeLaserlineConfig,
    manual: &JointManualInit,
) -> Result<(), Error> {
    let n_cams = input.num_cameras;
    let n_views = input.num_views();
    if let Some(export) = &manual.rig_handeye {
        let fail = |what: String| Err(Error::invalid_input(format!("seed rig_handeye: {what}")));
        if export.kind != ProblemKind::RigHandeye {
            return fail(format!(
                "export kind {:?}, expected RigHandeye",
                export.kind
            ));
        }
        if export.cameras.len() != n_cams || export.cam_se3_rig.len() != n_cams {
            return fail(format!(
                "{} cameras / {} cam_se3_rig, expected {n_cams} (the input's cameras)",
                export.cameras.len(),
                export.cam_se3_rig.len()
            ));
        }
        for (i, camera) in export.cameras.iter().enumerate() {
            let configured = config.handeye.camera_for(i).model;
            if camera.spec() != Some(configured) {
                return fail(format!(
                    "camera {i} is a {:?}, the config's handeye.camera is {configured:?}",
                    camera.spec()
                ));
            }
        }
        if export.rig_se3_target.len() != n_views {
            return fail(format!(
                "{} rig_se3_target poses, expected {n_views} (the input's views)",
                export.rig_se3_target.len()
            ));
        }
        if let Some(deltas) = export.robot_refinement.as_ref().map(|r| &r.deltas)
            && deltas.len() != n_views
        {
            return fail(format!(
                "{} robot_refinement.deltas, expected {n_views} (the input's views)",
                deltas.len()
            ));
        }
        let mode = config.handeye.handeye_init.handeye_mode;
        if export.handeye.mode() != mode {
            return fail(format!(
                "handeye.mode {:?}, the config's handeye.handeye_init.handeye_mode is {mode:?}",
                export.handeye.mode()
            ));
        }
    }
    if let Some(planes) = &manual.laser_planes_cam
        && planes.len() != n_cams
    {
        return Err(Error::invalid_input(format!(
            "seed laser_planes_cam: {} planes, expected {n_cams} (one per camera)",
            planes.len()
        )));
    }
    Ok(())
}

/// The cover the laser stages start from: none without one in the config, a
/// stated one as stated, an estimated one at the hand-eye stage's estimate
/// (at its initial value when the warm start has none). The config decides,
/// so a seeded warm start with another cover does not.
fn joint_cover(
    config: &RigHandeyeLaserlineConfig,
    rig_export: &RigHandeyeExport,
) -> Option<vision_calibration_core::TargetCover> {
    let initial = config.handeye.target.initial_cover()?;
    if !config.handeye.target.estimates_cover_thickness() {
        return Some(initial);
    }
    rig_export
        .target_cover
        .and_then(|c| {
            vision_calibration_core::TargetCover::new(c.thickness_m(), initial.refractive_index())
                .ok()
        })
        .or(Some(initial))
}

/// The models of the warm-started cameras.
fn joint_models(cameras: &[CameraParams]) -> Result<Vec<CameraModelSpec>, Error> {
    cameras
        .iter()
        .enumerate()
        .map(|(i, camera)| {
            camera.spec().ok_or_else(|| {
                Error::invalid_input(format!("camera {i} has a general homography sensor"))
            })
        })
        .collect()
}

fn joint_initial_from_exports(
    rig_export: &RigHandeyeExport,
    laser_export: &crate::rig_laserline_device::RigLaserlineDeviceExport,
) -> Result<RigHandeyeLaserlineParams, Error> {
    Ok(RigHandeyeLaserlineParams::new(
        rig_export.cameras.clone(),
        rig_export.cam_se3_rig.clone(),
        rig_export.handeye,
        laser_export.laser_planes_cam.clone(),
    ))
}
