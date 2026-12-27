//! Step functions for multi-camera rig extrinsics calibration.
//!
//! This module provides step functions that operate on
//! `CalibrationSession<RigExtrinsicsProblem>` to perform calibration. The
//! steps are the rig stages every rig problem type shares.

use crate::Error;

use crate::common::{
    IntrinsicsInitOptions, IntrinsicsOptimizeOptions, RigInitOptions, RigInitResult,
    RigIntrinsicsInitResult, RigIntrinsicsManualInit, RigIntrinsicsOptimizeResult, RigManualInit,
    RigOptimizeOptions, RigOptimizeResult,
};
use crate::rig_family::{self, RigSeed, rig_ba_notes, seeded_rig_init};
use crate::session::CalibrationSession;

use super::problem::RigExtrinsicsProblem;

// ─────────────────────────────────────────────────────────────────────────────
// Step Functions
// ─────────────────────────────────────────────────────────────────────────────

/// Initialize intrinsics for all cameras from any combination of manual seeds
/// and auto-estimation (Zhang's method per camera).
///
/// This is the load-bearing intrinsics-stage init. [`step_intrinsics_init_all`]
/// is a thin delegate with `RigIntrinsicsManualInit::default()`.
///
/// See [`RigIntrinsicsManualInit`] for partial-seed semantics. Per-camera target
/// poses are *always* recovered from per-camera homographies — using the seeded
/// intrinsics if provided, otherwise the auto-fit intrinsics. Each camera is
/// initialized in its own model (`config.camera_for(i)`), and the linear
/// stage fits only the distortion terms that camera's solves estimate.
///
/// # Errors
///
/// - Input not set, or any camera has fewer than 3 views with observations.
/// - `manual.per_cam_intrinsics` (or `per_cam_distortion`, `per_cam_sensors`)
///   length mismatches `input.num_cameras`, or a non-zero tilt seed is given
///   for an untilted camera.
pub fn step_intrinsics_init_all_with_seed(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
    manual: RigIntrinsicsManualInit,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<RigIntrinsicsInitResult, Error> {
    rig_family::init_intrinsics(session, manual, opts)
}

/// Initialize intrinsics for all cameras using full auto-init (Zhang's per camera).
///
/// Convenience wrapper around [`step_intrinsics_init_all_with_seed`] with default seeds.
pub fn step_intrinsics_init_all(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<RigIntrinsicsInitResult, Error> {
    step_intrinsics_init_all_with_seed(session, RigIntrinsicsManualInit::default(), opts)
}

/// Optimize intrinsics for all cameras.
///
/// Refines each camera independently in its own model, holding its `fix`
/// lists, with every pose free. An untilted camera runs a plain planar
/// solve. A Scheimpflug camera runs the staged multi-start tilt solve;
/// after a full auto-init it runs a wider multi-start over
/// linear tilt seeds instead, and a Brown-Conrady tilted camera that still
/// fits badly is re-solved from a nominal seed built from the well-fitted
/// ones. Every candidate keeps a parameter the camera's `fix` lists hold at
/// its initial value.
///
/// Requires [`step_intrinsics_init_all`] to be run first.
///
/// # Errors
///
/// - Input not set
/// - Initialization not run, or the camera models changed since
/// - Optimization fails for any camera
pub fn step_intrinsics_optimize_all(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
    opts: Option<IntrinsicsOptimizeOptions>,
) -> Result<RigIntrinsicsOptimizeResult, Error> {
    rig_family::optimize_intrinsics(session, opts)
}

/// Initialize rig extrinsics from any combination of manual seeds and auto-
/// estimation (linear extrinsics fit).
///
/// This is the load-bearing rig-stage init. [`step_rig_init`] is a thin delegate
/// with `RigManualInit::default()`.
///
/// **Coupling rule**: `cam_se3_rig` and `rig_se3_target` are
/// geometrically coupled. Both must be `Some` or both `None`. Mismatched
/// configurations return `Error::InvalidInput`.
///
/// # Errors
///
/// - Input not set, or per-camera intrinsics not computed.
/// - Coupling rule violated (one of `cam_se3_rig` / `rig_se3_target` seeded
///   without the other).
/// - Vector length mismatches: `cam_se3_rig.len() != input.num_cameras`, or
///   `rig_se3_target.len() != input.num_views()`.
/// - `opts.pose_averaging` is robust with invalid options.
/// - Auto-init linear estimation fails.
pub fn step_rig_init_with_seed(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
    manual: RigManualInit,
    opts: Option<RigInitOptions>,
) -> Result<RigInitResult, Error> {
    rig_family::init_rig(session, manual, opts)
}

/// Initialize rig extrinsics using full auto-init (linear extrinsics fit),
/// averaging the per-camera target poses as `rig.pose_averaging` (or
/// `opts.pose_averaging`) says.
///
/// Convenience wrapper around [`step_rig_init_with_seed`] with default seeds.
pub fn step_rig_init(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
    opts: Option<RigInitOptions>,
) -> Result<RigInitResult, Error> {
    step_rig_init_with_seed(session, RigManualInit::default(), opts)
}

/// Optimize rig extrinsics using bundle adjustment.
///
/// Jointly optimizes:
/// - Per-camera extrinsics (camera-to-rig)
/// - Per-view rig poses (rig-to-target)
/// - Per-camera intrinsics and distortion (unless `rig.refine_intrinsics`
///   is false), holding each camera's `fix` lists
/// - The tilt of each Scheimpflug camera (unless `rig.refine_sensor` is
///   false), holding its `fix.sensor` list
///
/// The reference camera (`rig.reference_camera_idx`) alone removes the rig's
/// full 6-DOF gauge freedom; no rig-from-target pose is fixed; an extra
/// per-view pose constraint would be redundant and mildly pessimizing.
///
/// Requires [`step_rig_init`] to be run first.
///
/// # Errors
///
/// - Input not set
/// - Rig initialization not run
/// - Optimization fails
pub fn step_rig_optimize(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
    opts: Option<RigOptimizeOptions>,
) -> Result<RigOptimizeResult, Error> {
    let output = rig_family::optimize_rig(session, opts)?;
    let notes = rig_ba_notes(&output);
    let result = RigOptimizeResult::from_estimate(&output);
    session.state.rig_ba_final_cost = Some(output.report.final_cost);
    session.set_output(output);
    session.log_success_with_notes("rig_optimize", notes);
    Ok(result)
}

// ─────────────────────────────────────────────────────────────────────────────
// Pipeline Function
// ─────────────────────────────────────────────────────────────────────────────

/// Run the full rig extrinsics calibration pipeline.
///
/// Runs: intrinsics_init_all → intrinsics_optimize_all → rig_init → rig_optimize.
///
/// # Errors
///
/// Any error from the constituent steps.
pub fn run_calibration(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
) -> Result<(), Error> {
    run_seeded(session, None)
}

/// The steps of [`run_calibration`], each initialization from `seed` when
/// one is given: the one step list of the workflow, seeded or not.
pub(crate) fn run_seeded(
    session: &mut CalibrationSession<RigExtrinsicsProblem>,
    seed: Option<RigSeed>,
) -> Result<(), Error> {
    session.begin_step("intrinsics_init_all")?;
    let _ = match &seed {
        Some(seed) => step_intrinsics_init_all_with_seed(session, seed.intrinsics.clone(), None)?,
        None => step_intrinsics_init_all(session, None)?,
    };
    session.begin_step("intrinsics_optimize_all")?;
    let _ = step_intrinsics_optimize_all(session, None)?;
    session.begin_step("rig_init")?;
    let manual = seeded_rig_init(session, seed.as_ref())?;
    let _ = step_rig_init_with_seed(session, manual, None)?;
    session.begin_step("rig_optimize")?;
    let _ = step_rig_optimize(session, None)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::problem::{RigExtrinsicsConfig, RigExtrinsicsInput};
    use super::*;
    use crate::common::config::CameraConfig;
    use vision_calibration_core::synthetic::poses::make_iso;
    use vision_calibration_core::{
        BrownConrady5, CorrespondenceView, FxFyCxCy, PinholeCamera, Pt2, Pt3, RigDataset, RigView,
        RigViewObs, make_pinhole_camera,
    };
    use vision_calibration_core::{
        CameraModelSpec, DistortionKind, Iso3, NoMeta, Progress, RunControl, SensorKind,
    };

    fn make_test_camera(offset: f64) -> PinholeCamera {
        make_pinhole_camera(
            FxFyCxCy {
                fx: 800.0 + offset,
                fy: 780.0 + offset,
                cx: 640.0,
                cy: 360.0,
            },
            BrownConrady5::default(),
        )
    }

    fn make_test_input() -> RigExtrinsicsInput {
        // Ground truth cameras and rig
        let cam0 = make_test_camera(0.0);
        let cam1 = make_test_camera(10.0);
        let cam0_se3_rig = Iso3::identity();
        let cam1_se3_rig = make_iso((0.0, 0.0, 0.1), (0.2, 0.0, 0.0));

        // Board points
        let board_pts: Vec<Pt3> = (0..6)
            .flat_map(|i| (0..5).map(move |j| Pt3::new(i as f64 * 0.05, j as f64 * 0.05, 0.0)))
            .collect();

        // Rig poses
        let rig_poses = [
            make_iso((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            make_iso((0.1, 0.0, 0.0), (0.1, 0.0, 1.0)),
            make_iso((0.0, 0.1, 0.0), (0.0, 0.1, 1.0)),
            make_iso((0.05, 0.05, 0.0), (-0.1, 0.0, 1.0)),
        ];

        let views: Vec<RigView<NoMeta>> = rig_poses
            .iter()
            .map(|rig_se3_target| {
                // cam_se3_target = cam_se3_rig * rig_se3_target
                let cam0_se3_target = cam0_se3_rig * rig_se3_target;
                let cam1_se3_target = cam1_se3_rig * rig_se3_target;

                let project_points = |cam: &PinholeCamera, pose: &Iso3| -> Vec<Pt2> {
                    board_pts
                        .iter()
                        .map(|p| {
                            let p_cam = pose.transform_point(p);
                            cam.project_point_c(&p_cam.coords).unwrap()
                        })
                        .collect()
                };

                let pts0 = project_points(&cam0, &cam0_se3_target);
                let pts1 = project_points(&cam1, &cam1_se3_target);

                RigView::new(
                    RigViewObs::new(vec![
                        Some(CorrespondenceView::new(board_pts.clone(), pts0).unwrap()),
                        Some(CorrespondenceView::new(board_pts.clone(), pts1).unwrap()),
                    ]),
                    NoMeta,
                )
            })
            .collect();

        RigDataset::new(views, 2).unwrap()
    }

    #[test]
    fn step_intrinsics_init_all_computes_estimate() {
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(make_test_input()).unwrap();

        step_intrinsics_init_all(&mut session, None).unwrap();

        assert!(session.state.rig.has_per_cam_intrinsics());
        let cameras = session.state.rig.cameras.as_ref().unwrap();
        assert_eq!(cameras.len(), 2);
    }

    #[test]
    fn step_rig_init_requires_intrinsics() {
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(make_test_input()).unwrap();

        let result = step_rig_init(&mut session, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("intrinsics"));
    }

    #[test]
    fn step_rig_optimize_requires_init() {
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(make_test_input()).unwrap();
        step_intrinsics_init_all(&mut session, None).unwrap();
        step_intrinsics_optimize_all(&mut session, None).unwrap();

        let result = step_rig_optimize(&mut session, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("rig"));
    }

    #[test]
    fn set_input_clears_state() {
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(make_test_input()).unwrap();
        step_intrinsics_init_all(&mut session, None).unwrap();

        assert!(session.state.rig.has_per_cam_intrinsics());

        session.set_input(make_test_input()).unwrap();
        assert!(!session.state.rig.has_per_cam_intrinsics());
    }

    #[test]
    fn set_config_keeps_output() {
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(make_test_input()).unwrap();
        run_calibration(&mut session).unwrap();

        assert!(session.has_output());

        session
            .set_config(super::super::problem::RigExtrinsicsConfig {
                solver: crate::common::config::SolverConfig {
                    max_iters: 100,
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();

        assert!(session.has_output());
    }

    /// `run_calibration` reports its steps in order, an observer leaves the
    /// export unchanged, and a token cancelled at a step boundary stops the
    /// run there with no output.
    #[test]
    fn run_calibration_reports_steps_and_stops_between_them() {
        use std::sync::{Arc, Mutex};
        use vision_calibration_core::{CancelToken, Progress, RunControl};

        let mut plain = CalibrationSession::<RigExtrinsicsProblem>::new();
        plain.set_input(make_test_input()).unwrap();
        run_calibration(&mut plain).unwrap();

        let run = |stop_at: Option<&'static str>| {
            let seen = Arc::new(Mutex::new(Vec::new()));
            let log = Arc::clone(&seen);
            let token = CancelToken::new();
            let trigger = token.clone();
            let control = RunControl::new()
                .with_cancel(token)
                .with_observer(move |progress| {
                    if let Progress::Step { name, .. } = progress {
                        log.lock().unwrap().push(name);
                        if stop_at == Some(name) {
                            trigger.cancel();
                        }
                    }
                });
            let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
            session.set_input(make_test_input()).unwrap();
            session.set_control(control);
            let result = run_calibration(&mut session);
            let steps = seen.lock().unwrap().clone();
            (session, result, steps)
        };

        let (observed, result, steps) = run(None);
        result.unwrap();
        assert_eq!(
            steps,
            [
                "intrinsics_init_all",
                "intrinsics_optimize_all",
                "rig_init",
                "rig_optimize"
            ]
        );
        assert_eq!(
            serde_json::to_value(plain.export().unwrap()).unwrap(),
            serde_json::to_value(observed.export_peek().unwrap()).unwrap()
        );

        // Cancelled as `rig_optimize` is announced: the step never starts.
        let (session, result, steps) = run(Some("rig_optimize"));
        assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
        assert_eq!(steps.len(), 4);
        assert!(!session.has_output());
    }

    /// `step_intrinsics_optimize_all` on `num_cameras` cameras and a pool of
    /// `threads`, the cameras in `broken` started at a focal that is not a
    /// number: what it returned, the state it left and what it reported.
    fn optimize_all_on(
        threads: usize,
        num_cameras: usize,
        sensor: SensorKind,
        broken: &[usize],
    ) -> (String, String, Vec<Progress>) {
        use std::sync::{Arc, Mutex};

        let pair = make_test_input();
        let views = pair
            .views
            .iter()
            .map(|view| {
                let cameras = (0..num_cameras).map(|c| view.obs.cameras[c % 2].clone());
                RigView::new(RigViewObs::new(cameras.collect()), NoMeta)
            })
            .collect();
        let config = RigExtrinsicsConfig {
            camera: CameraConfig::new(CameraModelSpec::pinhole(
                DistortionKind::BrownConrady5,
                sensor,
            )),
            ..Default::default()
        };
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_config(config).unwrap();
        session
            .set_input(RigDataset::new(views, num_cameras).unwrap())
            .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        session.set_control(
            RunControl::new().with_observer(move |progress| log.lock().unwrap().push(progress)),
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| {
            step_intrinsics_init_all(&mut session, None).unwrap();
            for &cam in broken {
                session.state.rig.cameras.as_mut().unwrap()[cam]
                    .intrinsics
                    .fx = f64::NAN;
            }
            step_intrinsics_optimize_all(&mut session, None)
        });
        // Debug prints an f64 with every digit it needs, so equal text is
        // equal bits.
        let seen = seen.lock().unwrap().clone();
        (
            format!("{result:?}"),
            format!("{:?}", session.state.rig),
            seen,
        )
    }

    /// The cameras are refined in parallel; the outcome is a loop's (a pool
    /// of one thread runs one): the same bits and the same reports in the
    /// same order.
    #[test]
    fn step_intrinsics_optimize_all_is_the_one_of_a_loop() {
        for sensor in [SensorKind::Identity, SensorKind::Scheimpflug] {
            let a_loop = optimize_all_on(1, 4, sensor, &[]);
            assert!(a_loop.0.starts_with("Ok"), "{sensor:?}: {}", a_loop.0);
            assert!(!a_loop.2.is_empty());
            assert_eq!(optimize_all_on(4, 4, sensor, &[]), a_loop, "{sensor:?}");
        }
    }

    /// With two cameras failing, the error is the first one's, and the
    /// cameras after it report nothing.
    #[test]
    fn step_intrinsics_optimize_all_returns_the_first_cameras_error() {
        let a_loop = optimize_all_on(1, 4, SensorKind::Identity, &[1, 2]);
        assert!(
            a_loop.0.starts_with("Err") && a_loop.0.contains("camera 1"),
            "{}",
            a_loop.0
        );
        assert_eq!(optimize_all_on(4, 4, SensorKind::Identity, &[1, 2]), a_loop);
    }

    #[test]
    fn json_roundtrip() {
        let mut session =
            CalibrationSession::<RigExtrinsicsProblem>::with_description("Test rig extrinsics");
        session.set_input(make_test_input()).unwrap();
        run_calibration(&mut session).unwrap();
        session.export().unwrap();

        let json = session.to_json().unwrap();
        let restored = CalibrationSession::<RigExtrinsicsProblem>::from_json(&json).unwrap();

        assert_eq!(
            restored.metadata.description,
            Some("Test rig extrinsics".to_string())
        );
        assert!(restored.has_input());
        assert!(restored.has_output());
        assert_eq!(restored.exports.len(), 1);
    }

    #[test]
    fn rig_optimize_keeps_reprojection_error_reasonable() {
        let input = make_test_input();
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(input.clone()).unwrap();

        run_calibration(&mut session).unwrap();
        let output = session.require_output().unwrap().clone();

        let cam_se3_rig = output.params.cam_se3_rig.clone();
        let models = crate::rig_family::rig_camera_models(&output.params.cameras).unwrap();
        let reproj_stats = vision_calibration_core::compute_rig_reprojection_stats(
            &models,
            &input,
            &cam_se3_rig,
            &output.params.rig_se3_target,
        )
        .unwrap();
        let per_cam_stats = vision_calibration_core::compute_rig_reprojection_stats_per_camera(
            &models,
            &input,
            &cam_se3_rig,
            &output.params.rig_se3_target,
        )
        .unwrap();
        let mean_err = reproj_stats.mean;
        assert!(
            mean_err.is_finite() && mean_err < 1.0e-3,
            "mean reprojection error too large: {} px",
            mean_err
        );

        let state_mean = session.state.rig.rig_ba_reproj_error.unwrap();
        assert!(
            (state_mean - mean_err).abs() < 1e-12,
            "state reprojection error mismatch: state={}, computed={}",
            state_mean,
            mean_err
        );

        let state_per_cam = session
            .state
            .rig
            .rig_ba_per_cam_reproj_errors
            .as_ref()
            .unwrap();
        assert_eq!(state_per_cam.len(), per_cam_stats.len());
        for (i, (state_mean, computed)) in state_per_cam
            .iter()
            .zip(per_cam_stats.iter().map(|s| s.mean))
            .enumerate()
        {
            assert!(
                (state_mean - computed).abs() < 1e-12,
                "camera {} error mismatch: state={}, computed={}",
                i,
                state_mean,
                computed
            );
        }

        // Export should use `cam_se3_rig` convention.
        let export = session.export().unwrap();
        assert_eq!(export.cam_se3_rig.len(), cam_se3_rig.len());
        for (a, b) in export.cam_se3_rig.iter().zip(cam_se3_rig.iter()) {
            let dt = (a.translation.vector - b.translation.vector).norm();
            assert!(dt < 1e-10, "export translation error {}", dt);
        }
    }

    /// `rig.pose_averaging` in `step_rig_init`: a three-camera rig over
    /// twelve views whose per-camera target poses are replaced, after the
    /// intrinsics stage, by the ground truth with a small deterministic
    /// perturbation and, where a test asks, gross outliers.
    mod pose_averaging {
        use super::*;
        use crate::common::config::PoseAveraging;
        use crate::rig_extrinsics::RigExtrinsicsConfig;
        use crate::session::ProblemType;
        use vision_calibration_core::synthetic::poses::{pose_error, rig_layout};
        use vision_calibration_linear::extrinsics::RobustMeanOptions;

        const NUM_CAMERAS: usize = 3;
        const NUM_VIEWS: usize = 12;
        /// Views and cameras whose target pose is replaced by a gross outlier.
        const OUTLIERS: [(usize, usize); 3] = [(2, 1), (7, 2), (9, 1)];

        struct Scene {
            input: RigExtrinsicsInput,
            cam_se3_rig: Vec<Iso3>,
            rig_se3_target: Vec<Iso3>,
            /// Distance units per metre: 1 for metres, 1000 for millimetres.
            unit: f64,
        }

        /// The rig in metres (`unit = 1`) or millimetres (`unit = 1000`).
        fn scene(unit: f64) -> Scene {
            let cam_se3_rig: Vec<Iso3> = rig_layout(NUM_CAMERAS, 0.1, 0.03)
                .into_iter()
                .map(|p| scaled(p, unit))
                .collect();
            let board_pts: Vec<Pt3> = (0..6)
                .flat_map(|i| {
                    (0..5)
                        .map(move |j| Pt3::new(i as f64 * 0.04 * unit, j as f64 * 0.04 * unit, 0.0))
                })
                .collect();
            let rig_se3_target: Vec<Iso3> = (0..NUM_VIEWS)
                .map(|k| {
                    let k = k as f64;
                    make_iso(
                        (
                            0.25 * k.sin(),
                            0.25 * (1.3 * k).cos(),
                            0.1 * (0.7 * k).sin(),
                        ),
                        (
                            (0.05 + 0.03 * (0.9 * k).sin()) * unit,
                            (-0.08 + 0.03 * (1.1 * k).cos()) * unit,
                            (1.0 + 0.1 * (0.5 * k).sin()) * unit,
                        ),
                    )
                })
                .collect();
            let cameras: Vec<PinholeCamera> = (0..NUM_CAMERAS)
                .map(|i| make_test_camera(5.0 * i as f64))
                .collect();
            let views = rig_se3_target
                .iter()
                .map(|rig_se3_target| {
                    let obs = cameras
                        .iter()
                        .zip(&cam_se3_rig)
                        .map(|(cam, cam_se3_rig)| {
                            let pose = cam_se3_rig * rig_se3_target;
                            let pixels = board_pts
                                .iter()
                                .map(|p| {
                                    cam.project_point_c(&pose.transform_point(p).coords)
                                        .unwrap()
                                })
                                .collect();
                            Some(CorrespondenceView::new(board_pts.clone(), pixels).unwrap())
                        })
                        .collect();
                    RigView::new(RigViewObs::new(obs), NoMeta)
                })
                .collect();
            Scene {
                input: RigDataset::new(views, NUM_CAMERAS).unwrap(),
                cam_se3_rig,
                rig_se3_target,
                unit,
            }
        }

        fn scaled(mut pose: Iso3, unit: f64) -> Iso3 {
            pose.translation.vector *= unit;
            pose
        }

        /// A deterministic value in `[-1, 1]` for sample `(view, cam, k)`.
        fn jitter(view: usize, cam: usize, k: usize) -> f64 {
            ((view * 31 + cam * 7 + k * 3) as f64 * 1.618_033_988_75).sin()
        }

        /// Each camera's target pose: the ground truth, moved by up to 0.2°
        /// per axis and 1 mm per axis, and the listed `outliers` moved further
        /// by about 25° and 27 cm.
        fn perturbed_poses(scene: &Scene, outliers: &[(usize, usize)]) -> Vec<Vec<Option<Iso3>>> {
            let unit = scene.unit;
            let rot = 0.2_f64.to_radians();
            (0..NUM_VIEWS)
                .map(|v| {
                    (0..NUM_CAMERAS)
                        .map(|c| {
                            let j = |k| jitter(v, c, k);
                            let noise = make_iso(
                                (rot * j(0), rot * j(1), rot * j(2)),
                                (
                                    0.001 * j(3) * unit,
                                    0.001 * j(4) * unit,
                                    0.001 * j(5) * unit,
                                ),
                            );
                            let mut pose = noise * scene.cam_se3_rig[c] * scene.rig_se3_target[v];
                            if outliers.contains(&(v, c)) {
                                let gross = (0.15 * unit, -0.1 * unit, 0.2 * unit);
                                pose = make_iso((0.3, -0.2, 0.25), gross) * pose;
                            }
                            Some(pose)
                        })
                        .collect()
                })
                .collect()
        }

        /// A session past the intrinsics stage, its target poses replaced.
        fn session_at_rig_init(
            scene: &Scene,
            config: RigExtrinsicsConfig,
            outliers: &[(usize, usize)],
        ) -> CalibrationSession<RigExtrinsicsProblem> {
            let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
            session.set_config(config).unwrap();
            session.set_input(scene.input.clone()).unwrap();
            step_intrinsics_init_all(&mut session, None).unwrap();
            step_intrinsics_optimize_all(&mut session, None).unwrap();
            session.state.rig.cam_se3_target = Some(perturbed_poses(scene, outliers));
            session
        }

        fn config(pose_averaging: PoseAveraging) -> RigExtrinsicsConfig {
            let mut config = RigExtrinsicsConfig::default();
            config.rig.pose_averaging = pose_averaging;
            config
        }

        /// Robust averaging at one degree and 2 mm, in the scene's unit.
        fn robust(scene: &Scene) -> PoseAveraging {
            PoseAveraging::Robust(RobustMeanOptions::new(
                1.0_f64.to_radians(),
                0.002 * scene.unit,
            ))
        }

        /// The worst rotation (degrees) and translation (metres) error of the
        /// initial rig against the ground truth, over cameras and views.
        fn init_error(scene: &Scene, init: &RigInitResult) -> (f64, f64) {
            let cameras = init.initial_cam_se3_rig.iter().zip(&scene.cam_se3_rig);
            let views = init
                .initial_rig_se3_target
                .iter()
                .zip(&scene.rig_se3_target);
            cameras
                .chain(views)
                .fold((0.0_f64, 0.0_f64), |(rot, trans), (a, b)| {
                    let e = pose_error(a, b);
                    (rot.max(e.rot_deg), trans.max(e.trans / scene.unit))
                })
        }

        fn run(
            scene: &Scene,
            config_averaging: PoseAveraging,
            override_averaging: Option<PoseAveraging>,
            outliers: &[(usize, usize)],
        ) -> (CalibrationSession<RigExtrinsicsProblem>, RigInitResult) {
            let mut session = session_at_rig_init(scene, config(config_averaging), outliers);
            let opts = RigInitOptions {
                pose_averaging: override_averaging,
            };
            let init = step_rig_init(&mut session, Some(opts)).unwrap();
            (session, init)
        }

        fn last_note(session: &CalibrationSession<RigExtrinsicsProblem>) -> String {
            session.log().last().unwrap().notes.clone().unwrap()
        }

        #[test]
        fn robust_init_resists_outliers_the_mean_does_not() {
            let scene = scene(1.0);
            let (_, mean) = run(&scene, PoseAveraging::Mean, None, &OUTLIERS);
            let (session, robust) = run(&scene, robust(&scene), None, &OUTLIERS);
            let (mean_rot, mean_trans) = init_error(&scene, &mean);
            let (robust_rot, robust_trans) = init_error(&scene, &robust);
            eprintln!(
                "outliers: mean {mean_rot:.3} deg / {:.2} mm, robust {robust_rot:.3} deg / {:.2} mm",
                mean_trans * 1e3,
                robust_trans * 1e3
            );
            assert!(
                mean_rot > 3.0 && mean_trans > 0.03,
                "the outliers pull the mean"
            );
            assert!(
                robust_rot < 0.5 && robust_trans < 0.005,
                "robust stays near the truth"
            );
            assert!(robust_rot < mean_rot / 5.0 && robust_trans < mean_trans / 5.0);
            let note = last_note(&session);
            assert!(note.ends_with(", robust pose averaging"), "{note}");
        }

        #[test]
        fn robust_and_mean_agree_on_clean_poses() {
            let scene = scene(1.0);
            let (session, mean) = run(&scene, PoseAveraging::Mean, None, &[]);
            let (_, robust) = run(&scene, robust(&scene), None, &[]);
            let (mean_rot, mean_trans) = init_error(&scene, &mean);
            let (robust_rot, robust_trans) = init_error(&scene, &robust);
            eprintln!(
                "clean: mean {mean_rot:.3} deg / {:.2} mm, robust {robust_rot:.3} deg / {:.2} mm",
                mean_trans * 1e3,
                robust_trans * 1e3
            );
            for (rot, trans) in [(mean_rot, mean_trans), (robust_rot, robust_trans)] {
                assert!(rot < 0.5 && trans < 0.005, "{rot} deg, {trans} m");
            }
            for (a, b) in mean
                .initial_cam_se3_rig
                .iter()
                .zip(&robust.initial_cam_se3_rig)
            {
                let e = pose_error(a, b);
                assert!(e.rot_deg < 0.05 && e.trans < 0.0005, "{e:?}");
            }
            // The plain mean keeps the note it always had.
            let note = last_note(&session);
            assert!(!note.contains("robust"), "{note}");
        }

        #[test]
        fn robust_init_is_the_same_in_millimetres() {
            let metres = scene(1.0);
            let millimetres = scene(1000.0);
            let (_, m) = run(&metres, robust(&metres), None, &OUTLIERS);
            let (_, mm) = run(&millimetres, robust(&millimetres), None, &OUTLIERS);
            let cameras = m.initial_cam_se3_rig.iter().zip(&mm.initial_cam_se3_rig);
            let views = m
                .initial_rig_se3_target
                .iter()
                .zip(&mm.initial_rig_se3_target);
            for (a, b) in cameras.chain(views) {
                let e = pose_error(&scaled(*a, 1000.0), b);
                assert!(e.rot_deg < 1e-9 && e.trans < 1e-8, "{e:?}");
            }
        }

        #[test]
        fn the_step_override_wins_over_the_config() {
            let scene = scene(1.0);
            let robust = robust(&scene);
            let (_, mean) = run(&scene, PoseAveraging::Mean, None, &OUTLIERS);
            let (_, robust_config) = run(&scene, robust, None, &OUTLIERS);
            let (_, mean_override) = run(&scene, robust, Some(PoseAveraging::Mean), &OUTLIERS);
            let (_, robust_override) = run(&scene, PoseAveraging::Mean, Some(robust), &OUTLIERS);
            assert_eq!(mean_override.initial_cam_se3_rig, mean.initial_cam_se3_rig);
            assert_eq!(
                mean_override.initial_rig_se3_target,
                mean.initial_rig_se3_target
            );
            assert_eq!(
                robust_override.initial_cam_se3_rig,
                robust_config.initial_cam_se3_rig
            );
            assert_eq!(
                robust_override.initial_rig_se3_target,
                robust_config.initial_rig_se3_target
            );
            assert_ne!(mean.initial_cam_se3_rig, robust_config.initial_cam_se3_rig);
        }

        #[test]
        fn invalid_scales_fail_before_any_step() {
            let scene = scene(1.0);
            let bad = PoseAveraging::Robust(RobustMeanOptions::new(0.0, 0.002));
            let err = RigExtrinsicsProblem::validate_config(&config(bad))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("rig.pose_averaging") && err.contains("rotation_scale"),
                "{err}"
            );
            let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
            assert!(session.set_config(config(bad)).is_err());

            // A per-call override is checked before the step does any work.
            let mut session = session_at_rig_init(&scene, config(PoseAveraging::Mean), &[]);
            let bad = PoseAveraging::Robust(RobustMeanOptions::new(0.01, f64::NAN));
            let opts = RigInitOptions {
                pose_averaging: Some(bad),
            };
            let err = step_rig_init(&mut session, Some(opts))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("pose_averaging") && err.contains("translation_scale"),
                "{err}"
            );
            assert!(session.state.rig.initial_cam_se3_rig.is_none());
        }
    }
}
