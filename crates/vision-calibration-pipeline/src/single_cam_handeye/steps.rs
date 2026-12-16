//! Step functions for single-camera hand-eye calibration.
//!
//! This module provides step functions that operate on
//! `CalibrationSession<SingleCamHandeyeProblem>` to perform calibration.
//!
//! [`SingleCamHandeyeProblem`](super::SingleCamHandeyeProblem) has a
//! runnable example of the sequence.

use crate::Error;
use serde::{Deserialize, Serialize};
use vision_calibration_core::SensorKind;
use vision_calibration_optim::PlanarIntrinsicsParams;

use crate::planar_family::{
    check_camera_model, init_camera_with_seed, optimize_camera, optimize_seeded_tilt,
    planar_dataset_of,
};
use crate::rig_family::{handeye_manual_init, init_handeye, optimize_handeye_stage};
use crate::session::CalibrationSession;

use super::problem::{SingleCamHandeyeProblem, SingleCamHandeyeSolution};

// ─────────────────────────────────────────────────────────────────────────────
// Step Options
// ─────────────────────────────────────────────────────────────────────────────

use crate::common::{
    HandeyeInitOptions, HandeyeOptimizeOptions, HandeyeOptimizeResult, IntrinsicsInitOptions,
    IntrinsicsInitResult, IntrinsicsManualInit, IntrinsicsOptimizeOptions,
    IntrinsicsOptimizeResult,
};

handeye_manual_init! {
    /// Manual initialization seeds for the **hand-eye stage** of single-camera
    /// hand-eye calibration.
    ///
    /// One variant per mounting, named like [`SingleCamHandeyeSolution`] and
    /// tagged by `mode` in JSON, so a seed reads like the export it seeds. The
    /// variant must be the one of `session.config.handeye_init.handeye_mode`; any
    /// other is an [`Error::InvalidInput`] before any work.
    ///
    /// A pose left `None` is estimated. With one pose seeded the other closes
    /// through the first view, without the closed-form solve; with neither
    /// seeded, the closed-form solver of `handeye_init.method` gives both.
    eye_in_hand:
        /// Camera mounted on the gripper: `T_G_C`.
        gripper_se3_cam,
    eye_to_hand:
        /// Camera fixed in the scene: `T_C_B`.
        cam_se3_base,
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper Functions
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
// Step Results
// ─────────────────────────────────────────────────────────────────────────────

/// Typed return value of [`step_handeye_init`] / [`step_handeye_init_with_seed`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HandeyeInitResult {
    /// The initial hand-eye and target pose of the configured mode; both
    /// poses are always present.
    pub handeye: SingleCamHandeyeSolution,
}

// ─────────────────────────────────────────────────────────────────────────────
// Step Functions
// ─────────────────────────────────────────────────────────────────────────────

/// Initialize the camera and per-view target poses from any combination of
/// manual seeds and auto-estimation.
///
/// This is the load-bearing intrinsics-stage init. [`step_intrinsics_init`] is a
/// thin delegate with `IntrinsicsManualInit::default()`.
///
/// The camera's model is `session.config.camera.model`: Zhang's method, or for a
/// Scheimpflug sensor its tilted variant with a linear tilt sweep. See
/// [`IntrinsicsManualInit`] for partial-seed semantics.
///
/// # Errors
///
/// - Input not set; a non-zero tilt seed for an untilted camera; manual
///   target poses whose count differs from the view count.
/// - The linear initialization fails.
pub fn step_intrinsics_init_with_seed(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
    manual: IntrinsicsManualInit,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<IntrinsicsInitResult, Error> {
    session.validate()?;
    let input = session.require_input()?;
    let opts = opts.unwrap_or_default();
    let config = &session.config;
    let model = config.camera.model;
    let init_opts = config
        .intrinsics_init
        .camera_init_opts(opts.iterations, &config.camera);
    let planar_dataset = planar_dataset_of(&input.views)?;
    // A seeded tilt is the start of the tilted solve in `step_intrinsics_optimize`.
    let sensor_manual = model.sensor == SensorKind::Scheimpflug && manual.sensor.is_some();
    let init = match init_camera_with_seed(model, &planar_dataset, manual, init_opts) {
        Ok(init) => init,
        Err(e) => {
            session.log_failure("intrinsics_init", e.to_string());
            return Err(e);
        }
    };

    session.state.initial_camera = Some(init.camera.clone());
    session.state.initial_cam_se3_target = Some(init.cam_se3_target.clone());
    session.state.initial_sensor_manual = sensor_manual;
    session.log_success_with_notes("intrinsics_init", init.log_note());

    Ok(IntrinsicsInitResult {
        camera: init.camera,
        cam_se3_target: init.cam_se3_target,
    })
}

/// Initialize intrinsics from observations using full auto-init.
///
/// Convenience wrapper around [`step_intrinsics_init_with_seed`] with default seeds.
pub fn step_intrinsics_init(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<IntrinsicsInitResult, Error> {
    step_intrinsics_init_with_seed(session, IntrinsicsManualInit::default(), opts)
}

/// Optimize intrinsics using non-linear least squares.
///
/// This step refines the initial intrinsics estimates by minimizing reprojection error.
/// A Scheimpflug camera whose tilt was seeded ([`step_intrinsics_init_with_seed`])
/// starts the tilted solve from that tilt, bounded around it; without a seed, the
/// staged tilt multi-start finds the tilt.
///
/// Requires [`step_intrinsics_init`] to be run first.
///
/// # Errors
///
/// - Input not set
/// - Initialization not run
/// - Optimization fails
pub fn step_intrinsics_optimize(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
    opts: Option<IntrinsicsOptimizeOptions>,
) -> Result<IntrinsicsOptimizeResult, Error> {
    session.validate()?;
    let input = session.require_input()?;

    if !session.state.has_intrinsics_init() {
        return Err(Error::not_available(
            "intrinsics init (call step_intrinsics_init first)",
        ));
    }

    let opts = opts.unwrap_or_default();
    let config = &session.config;

    // Get initial estimates
    let initial_camera = session
        .state
        .initial_camera
        .clone()
        .ok_or_else(|| Error::not_available("initial camera"))?;
    let initial_poses = session
        .state
        .initial_cam_se3_target
        .clone()
        .ok_or_else(|| Error::not_available("initial poses"))?;

    check_camera_model(&initial_camera, config.camera.model, "step_intrinsics_init")?;

    // Build initial params
    let initial_params = PlanarIntrinsicsParams::new(initial_camera, initial_poses)
        .map_err(|e| Error::numerical(format!("failed to build params: {e}")))?
        .with_target_cover(config.target.initial_cover());

    // Convert to PlanarDataset
    let planar_dataset = planar_dataset_of(&input.views)?;

    let backend_opts =
        config
            .solver
            .step_backend_options(session.control(), opts.max_iters, opts.verbosity);

    // Run optimization: a plain planar solve; for a Scheimpflug sensor, the
    // bounded solve from a seeded tilt, or the staged tilt multi-start
    // without a seed.
    let reprojection_loss = config.intrinsics_optimize.reprojection_loss;
    let solved = if session.state.initial_sensor_manual
        && config.camera.model.sensor == SensorKind::Scheimpflug
    {
        optimize_seeded_tilt(
            &planar_dataset,
            &initial_params,
            &config.camera,
            reprojection_loss,
            backend_opts,
        )
    } else {
        optimize_camera(
            0,
            &planar_dataset,
            &initial_params,
            &config.camera,
            reprojection_loss,
            backend_opts,
        )
    };
    let result = match solved {
        Ok(r) => r,
        Err(e) => {
            session.log_failure("intrinsics_optimize", e.to_string());
            return Err(e);
        }
    };

    // Update state
    let step_result = IntrinsicsOptimizeResult::from_estimate(&result);
    let mean_reproj_error = result.mean_reproj_error;
    session.state.optimized_camera = Some(step_result.camera.clone());
    session.state.optimized_cam_se3_target = Some(step_result.cam_se3_target.clone());
    session.state.intrinsics_reproj_error = Some(mean_reproj_error);

    session.log_success_with_notes(
        "intrinsics_optimize",
        format!(
            "reproj_err={:.3}px, cost={:.2e}",
            mean_reproj_error, result.report.final_cost
        ),
    );

    Ok(step_result)
}

/// Initialize the hand-eye stage from any combination of manual seeds and
/// estimation. [`step_handeye_init`] is this step with nothing seeded.
///
/// The seed's variant must be the one of
/// `session.config.handeye_init.handeye_mode`. A seeded pose is used as
/// given. With one pose seeded the other closes through the first view
/// (the mode's chain puts the target where the camera saw it), without the
/// closed-form solve; with neither seeded, the closed-form solver of
/// `handeye_init.method` gives both. The previous initialization is cleared
/// once the step starts its work, so a failed run leaves none behind.
///
/// # Errors
///
/// - [`Error::InvalidInput`] when the seed's variant is not the configured
///   mode's, raised before any work.
/// - Input not set, intrinsics optimization not run.
/// - The closed-form solve fails (nothing seeded).
pub fn step_handeye_init_with_seed(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
    manual: HandeyeManualInit,
    opts: Option<HandeyeInitOptions>,
) -> Result<HandeyeInitResult, Error> {
    let handeye = init_handeye(session, manual.mode(), manual.poses(), opts)?;
    Ok(HandeyeInitResult { handeye })
}

/// Initialize the hand-eye transform using full auto-init (the closed-form
/// solver of `handeye_init.method`).
///
/// Convenience wrapper around [`step_handeye_init_with_seed`] with nothing
/// seeded.
pub fn step_handeye_init(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
    opts: Option<HandeyeInitOptions>,
) -> Result<HandeyeInitResult, Error> {
    let manual = HandeyeManualInit::unseeded(session.config.handeye_init.handeye_mode);
    step_handeye_init_with_seed(session, manual, opts)
}

/// Optimize hand-eye calibration using bundle adjustment.
///
/// This step jointly optimizes:
/// - The camera (intrinsics, distortion, sensor), holding its `fix` lists
/// - The hand-eye transform
/// - The target pose of the mode
/// - Optionally: per-view robot pose corrections
///
/// Requires [`step_handeye_init`] to be run first.
///
/// # Errors
///
/// - Input not set
/// - Hand-eye initialization not run, or run in another mode
/// - Optimization fails
pub fn step_handeye_optimize(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
    opts: Option<HandeyeOptimizeOptions>,
) -> Result<HandeyeOptimizeResult, Error> {
    optimize_handeye_stage(session, opts)
}

// ─────────────────────────────────────────────────────────────────────────────
// Pipeline Function
// ─────────────────────────────────────────────────────────────────────────────

/// Run the full calibration pipeline.
///
/// Runs: intrinsics_init → intrinsics_optimize → handeye_init → handeye_optimize.
///
/// # Errors
///
/// Any error from the constituent steps.
pub fn run_calibration(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
) -> Result<(), Error> {
    run_seeded(session, None)
}

/// The seeds of a seeded run of the workflow: the camera's, and the
/// hand-eye's when the device seed has one.
#[derive(Debug, Clone)]
pub(crate) struct SingleCamSeed {
    /// The intrinsics stage's seed.
    pub intrinsics: IntrinsicsManualInit,
    /// The hand-eye stage's seed; `None` runs the closed-form solve.
    pub handeye: Option<HandeyeManualInit>,
}

/// The steps of [`run_calibration`], each initialization from `seed` when
/// one is given: the one step list of the workflow, seeded or not.
pub(crate) fn run_seeded(
    session: &mut CalibrationSession<SingleCamHandeyeProblem>,
    seed: Option<SingleCamSeed>,
) -> Result<(), Error> {
    let (intrinsics, handeye) = match seed {
        Some(seed) => (seed.intrinsics, seed.handeye),
        None => (IntrinsicsManualInit::default(), None),
    };
    session.begin_step("intrinsics_init")?;
    let _ = step_intrinsics_init_with_seed(session, intrinsics, None)?;
    session.begin_step("intrinsics_optimize")?;
    let _ = step_intrinsics_optimize(session, None)?;
    session.begin_step("handeye_init")?;
    let _ = match handeye {
        Some(manual) => step_handeye_init_with_seed(session, manual, None)?,
        None => step_handeye_init(session, None)?,
    };
    session.begin_step("handeye_optimize")?;
    let _ = step_handeye_optimize(session, None)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::problem::SingleCamHandeyeInput;
    use super::*;
    use vision_calibration_core::Iso3;

    #[test]
    fn a_seed_of_the_other_mode_is_an_invalid_input_before_any_work() {
        // Nothing has run: the mode check comes before the stage gates.
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_input(make_test_input()).unwrap();
        let seed = HandeyeManualInit::unseeded(HandeyeMode::EyeToHand);
        assert_eq!(
            session.config.handeye_init.handeye_mode,
            HandeyeMode::EyeInHand
        );
        let err = step_handeye_init_with_seed(&mut session, seed, None).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    #[test]
    fn handeye_seed_json_is_tagged_like_the_export() {
        let seed = HandeyeManualInit::EyeToHand {
            cam_se3_base: Some(Iso3::identity()),
            gripper_se3_target: None,
        };
        let json = serde_json::to_value(&seed).unwrap();
        assert_eq!(json["mode"], "eye_to_hand");
        let back: HandeyeManualInit = serde_json::from_value(json).unwrap();
        assert_eq!(back, seed);
        // Unseeded poses may be left out.
        let bare: HandeyeManualInit = serde_json::from_str(r#"{"mode":"eye_in_hand"}"#).unwrap();
        assert_eq!(bare, HandeyeManualInit::unseeded(HandeyeMode::EyeInHand));
    }
    use vision_calibration_core::synthetic::poses::make_iso;
    use vision_calibration_core::{
        BrownConrady5, CorrespondenceView, FxFyCxCy, Pt2, Pt3, make_pinhole_camera,
    };
    use vision_calibration_optim::HandeyeMode;

    fn make_test_camera() -> vision_calibration_core::PinholeCamera {
        make_pinhole_camera(
            FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            },
            BrownConrady5::default(),
        )
    }

    fn make_test_input() -> SingleCamHandeyeInput {
        // Ground truth
        let camera_gt = make_test_camera();
        let handeye_gt = make_iso((0.1, -0.05, 0.02), (0.05, -0.03, 0.1));
        let target_in_base_gt = make_iso((0.0, 0.0, 0.0), (0.0, 0.0, 1.0));

        // Board points
        let board_pts: Vec<Pt3> = (0..6)
            .flat_map(|i| (0..5).map(move |j| Pt3::new(i as f64 * 0.05, j as f64 * 0.05, 0.0)))
            .collect();

        // Generate views with different robot poses
        let robot_poses = [
            make_iso((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            make_iso((0.1, 0.0, 0.0), (0.1, 0.0, 0.0)),
            make_iso((0.0, 0.1, 0.0), (0.0, 0.1, 0.0)),
            make_iso((0.05, 0.05, 0.0), (0.05, -0.05, 0.0)),
        ];

        let views: Vec<_> = robot_poses
            .iter()
            .map(|robot_pose| {
                // Camera pose: T_C_T = (T_B_G * T_G_C)^-1 * T_B_T
                let cam_pose = (robot_pose * handeye_gt).inverse() * target_in_base_gt;

                // Project points
                let points_2d: Vec<Pt2> = board_pts
                    .iter()
                    .map(|p| {
                        let p_cam = cam_pose.transform_point(p);
                        camera_gt.project_point_c(&p_cam.coords).unwrap()
                    })
                    .collect();

                super::super::problem::SingleCamHandeyeView::new(
                    CorrespondenceView::new(board_pts.clone(), points_2d).unwrap(),
                    crate::common::RobotPoseMeta::new(*robot_pose),
                )
            })
            .collect();

        SingleCamHandeyeInput { views }
    }

    #[test]
    fn step_intrinsics_init_computes_estimate() {
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_input(make_test_input()).unwrap();

        step_intrinsics_init(&mut session, None).unwrap();

        assert!(session.state.has_intrinsics_init());
        let k = session.state.initial_camera.unwrap().intrinsics;
        // Check intrinsics are reasonable (within 20% of ground truth)
        assert!((k.fx - 800.0).abs() < 160.0);
        assert!((k.fy - 780.0).abs() < 160.0);
    }

    #[test]
    fn step_intrinsics_optimize_requires_init() {
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_input(make_test_input()).unwrap();

        let result = step_intrinsics_optimize(&mut session, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("init"));
    }

    #[test]
    fn step_handeye_init_requires_intrinsics() {
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_input(make_test_input()).unwrap();

        let result = step_handeye_init(&mut session, None);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("intrinsics optimization")
        );
    }

    #[test]
    fn step_handeye_optimize_requires_init() {
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_input(make_test_input()).unwrap();
        step_intrinsics_init(&mut session, None).unwrap();
        step_intrinsics_optimize(&mut session, None).unwrap();

        let result = step_handeye_optimize(&mut session, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("hand-eye"));
    }

    #[test]
    fn set_input_clears_state() {
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_input(make_test_input()).unwrap();
        step_intrinsics_init(&mut session, None).unwrap();

        assert!(session.state.has_intrinsics_init());

        // Set new input should clear state
        session.set_input(make_test_input()).unwrap();
        assert!(!session.state.has_intrinsics_init());
    }

    #[test]
    fn set_config_keeps_output_in_the_mode_it_was_solved_in() {
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_input(make_test_input()).unwrap();
        run_calibration(&mut session).unwrap();

        assert!(session.has_output());
        let solved = session.export_peek().unwrap().handeye;
        assert_eq!(solved.mode(), HandeyeMode::EyeInHand);

        // Change config
        session
            .set_config(super::super::problem::SingleCamHandeyeConfig {
                solver: crate::common::config::SolverConfig {
                    max_iters: 100,
                    ..Default::default()
                },
                handeye_init: crate::common::config::HandeyeInitConfig {
                    handeye_mode: HandeyeMode::EyeToHand,
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();

        // The output stays, and still reads as the eye-in-hand solution it
        // is: the export does not reinterpret it in the new config's mode.
        assert!(session.has_output());
        assert_eq!(session.export_peek().unwrap().handeye, solved);
    }

    #[test]
    fn json_roundtrip() {
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::with_description(
            "Test single-cam hand-eye",
        );
        session.set_input(make_test_input()).unwrap();
        run_calibration(&mut session).unwrap();
        session.export().unwrap();

        let json = session.to_json().unwrap();
        let restored = CalibrationSession::<SingleCamHandeyeProblem>::from_json(&json).unwrap();

        assert_eq!(
            restored.metadata.description,
            Some("Test single-cam hand-eye".to_string())
        );
        assert!(restored.has_input());
        assert!(restored.has_output());
        assert_eq!(restored.exports.len(), 1);
    }
}
