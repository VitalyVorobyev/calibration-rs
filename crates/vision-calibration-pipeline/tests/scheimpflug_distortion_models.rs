//! End-to-end synthetic GT round-trip tests for planar intrinsics with a
//! Scheimpflug sensor across every distortion model:
//!
//!   config.camera.model.distortion = X  →  seeded step_init  →  step_optimize  →  export
//!
//! All scenarios use noiseless synthetic data (modest Scheimpflug tilt) so the
//! reprojection RMS through the exported camera must be below 1e-2 px.
//! Brown-Conrady5 is the default-path regression. A config JSON roundtrip
//! guards the serde contract.

#![allow(missing_docs)]

use nalgebra::{Translation3, UnitQuaternion};
use vision_calibration_core::{
    BrownConrady5, Camera, CameraModelSpec, CameraProject, CorrespondenceView, DistortionKind,
    DistortionParams, Division, FxFyCxCy, Iso3, Pinhole, PlanarDataset, Pt2, Pt3,
    RationalPolynomial, ScheimpflugParams, SensorKind, ThinPrism, View,
};
use vision_calibration_pipeline::common::IntrinsicsManualInit;
use vision_calibration_pipeline::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsExport, PlanarIntrinsicsProblem, step_init_with_seed,
    step_optimize,
};
use vision_calibration_pipeline::session::CalibrationSession;

// ─────────────────────────────────────────────────────────────────────────────
// Shared GT infrastructure
// ─────────────────────────────────────────────────────────────────────────────

fn gt_intrinsics() -> FxFyCxCy<f64> {
    FxFyCxCy {
        fx: 1150.0,
        fy: 1155.0,
        cx: 372.0,
        cy: 258.0,
    }
}

fn gt_sensor() -> ScheimpflugParams {
    ScheimpflugParams {
        tilt_x: 0.05,
        tilt_y: -0.02,
    }
}

fn make_pose(rx: f64, ry: f64, rz: f64, tx: f64, ty: f64, tz: f64) -> Iso3 {
    Iso3::from_parts(
        Translation3::new(tx, ty, tz),
        UnitQuaternion::from_euler_angles(rx, ry, rz),
    )
}

fn gt_poses() -> Vec<Iso3> {
    vec![
        make_pose(0.0, 0.0, 0.0, -0.01, -0.01, 0.45),
        make_pose(0.20, 0.0, 0.0, -0.02, 0.0, 0.50),
        make_pose(-0.20, 0.0, 0.0, 0.01, -0.02, 0.48),
        make_pose(0.0, 0.20, 0.0, -0.01, 0.01, 0.52),
        make_pose(0.0, -0.20, 0.0, 0.02, -0.01, 0.47),
        make_pose(0.15, 0.15, 0.0, -0.02, -0.02, 0.55),
        make_pose(-0.15, 0.15, 0.05, 0.01, 0.0, 0.49),
        make_pose(0.15, -0.15, -0.05, -0.01, 0.02, 0.53),
        make_pose(-0.15, -0.15, 0.0, 0.0, -0.01, 0.46),
        make_pose(0.10, -0.10, 0.10, -0.02, 0.01, 0.51),
    ]
}

fn board_points() -> Vec<Pt3> {
    let mut pts = Vec::new();
    for iy in 0..9 {
        for ix in 0..9 {
            pts.push(Pt3::new(
                (ix as f64 - 4.0) * 0.02,
                (iy as f64 - 4.0) * 0.02,
                0.0,
            ));
        }
    }
    pts
}

fn make_dataset<C: CameraProject>(camera: &C, poses: &[Iso3]) -> PlanarDataset {
    let object = board_points();
    let views: Vec<_> = poses
        .iter()
        .map(|pose| {
            let (p3, p2): (Vec<Pt3>, Vec<Pt2>) = object
                .iter()
                .filter_map(|o| {
                    let p_cam = pose.transform_point(o);
                    camera
                        .project_camera_point(&p_cam.coords)
                        .map(|uv| (*o, uv))
                })
                .unzip();
            View::without_meta(CorrespondenceView::new(p3, p2).expect("non-empty view"))
        })
        .collect();
    PlanarDataset::new(views).expect("valid dataset")
}

fn reproj_rms(export: &PlanarIntrinsicsExport, dataset: &PlanarDataset) -> f64 {
    let camera = export.camera.build().unwrap();
    let poses = &export.cam_se3_target;
    let mut sum_sq = 0.0;
    let mut n = 0usize;
    for (view, pose) in dataset.views.iter().zip(poses.iter()) {
        for (p3, p2) in view.obs.points_3d.iter().zip(view.obs.points_2d.iter()) {
            let p_cam = pose.transform_point(p3);
            if let Some(proj) = camera.project_camera_point(&p_cam.coords) {
                sum_sq += (proj - *p2).norm_squared();
                n += 1;
            }
        }
    }
    if n == 0 {
        f64::INFINITY
    } else {
        (sum_sq / n as f64).sqrt()
    }
}

/// Seed the pipeline near GT (manual intrinsics + manual sensor tilt), which
/// takes the trusted warm-start path (exercising the leading-radial multi-start),
/// then optimize and export.
///
/// A planar config for a Scheimpflug camera with distortion `model`.
fn tilted_config(model: DistortionKind) -> PlanarIntrinsicsConfig {
    let mut config = PlanarIntrinsicsConfig::default();
    config.camera.model = CameraModelSpec::pinhole(model, SensorKind::Scheimpflug);
    config.solver.max_iters = 200;
    // Free k3 so the linear stage does not clamp a coefficient the extended
    // models want.
    config.intrinsics_init.fix_k3 = false;
    config
}

/// `fix_distortion` selects the fixed coefficients: BC5 uses the model default
/// (`None`: `k3, p1, p2`); the extended-model round trips free every
/// coefficient (`Some(vec![])`) because their GT carries nonzero higher-order /
/// prism terms.
fn run_pipeline(
    dataset: &PlanarDataset,
    model: DistortionKind,
    fix_distortion: Option<Vec<String>>,
    manual: IntrinsicsManualInit,
) -> (
    PlanarIntrinsicsExport,
    CalibrationSession<PlanarIntrinsicsProblem>,
) {
    let mut config = tilted_config(model);
    config.camera.fix.distortion = fix_distortion;

    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(dataset.clone()).unwrap();

    step_init_with_seed(&mut session, manual, None).expect("seeded init");
    step_optimize(&mut session, None).expect("optimize");
    let export = session.export().expect("export");
    (export, session)
}

fn near_gt_manual() -> IntrinsicsManualInit {
    let mut manual = IntrinsicsManualInit::default();
    manual.intrinsics = Some(FxFyCxCy {
        fx: gt_intrinsics().fx * 1.01,
        fy: gt_intrinsics().fy * 1.01,
        cx: gt_intrinsics().cx + 3.0,
        cy: gt_intrinsics().cy - 3.0,
    });
    manual.sensor = Some(ScheimpflugParams {
        tilt_x: 0.04,
        tilt_y: -0.015,
    });
    manual
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-model round trips
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn bc5_pipeline_round_trip() {
    let dist_gt = BrownConrady5 {
        k1: -0.10,
        k2: 0.03,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
        iters: 8,
    };
    let cam_gt = Camera::new(Pinhole, dist_gt, gt_sensor().compile(), gt_intrinsics());
    let dataset = make_dataset(&cam_gt, &gt_poses());

    let (export, _s) = run_pipeline(
        &dataset,
        DistortionKind::BrownConrady5,
        None,
        near_gt_manual(),
    );
    let rms = reproj_rms(&export, &dataset);
    println!("[BC5 pipeline] rms={rms:.4e} px");
    assert!(rms < 1e-2, "BC5 pipeline reproj RMS too large: {rms:.4e}");
}

#[test]
fn rational8_pipeline_round_trip() {
    let dist_gt = RationalPolynomial {
        k1: -0.12,
        k2: 0.04,
        k3: 0.0,
        k4: 0.008,
        k5: 0.0,
        k6: 0.0,
        p1: 0.0006,
        p2: -0.0004,
        iters: 10,
    };
    let cam_gt = Camera::new(Pinhole, dist_gt, gt_sensor().compile(), gt_intrinsics());
    let dataset = make_dataset(&cam_gt, &gt_poses());

    let (export, _s) = run_pipeline(
        &dataset,
        DistortionKind::Rational8,
        Some(Vec::new()),
        near_gt_manual(),
    );
    let rms = reproj_rms(&export, &dataset);
    println!("[Rational8 pipeline] rms={rms:.4e} px");
    assert!(
        rms < 1e-2,
        "Rational8 pipeline reproj RMS too large: {rms:.4e}"
    );
}

#[test]
fn thinprism9_pipeline_round_trip() {
    let dist_gt = ThinPrism {
        k1: -0.11,
        k2: 0.03,
        k3: 0.0,
        p1: 0.0006,
        p2: -0.0004,
        s1: 0.0003,
        s2: -0.0002,
        s3: 0.0002,
        s4: 0.0,
        iters: 8,
    };
    let cam_gt = Camera::new(Pinhole, dist_gt, gt_sensor().compile(), gt_intrinsics());
    let dataset = make_dataset(&cam_gt, &gt_poses());

    let (export, _s) = run_pipeline(
        &dataset,
        DistortionKind::ThinPrism9,
        Some(Vec::new()),
        near_gt_manual(),
    );
    let rms = reproj_rms(&export, &dataset);
    println!("[ThinPrism9 pipeline] rms={rms:.4e} px");
    assert!(
        rms < 1e-2,
        "ThinPrism9 pipeline reproj RMS too large: {rms:.4e}"
    );
}

#[test]
fn division1_pipeline_round_trip() {
    let cam_gt = Camera::new(
        Pinhole,
        Division { lambda: -0.20 },
        gt_sensor().compile(),
        gt_intrinsics(),
    );
    let dataset = make_dataset(&cam_gt, &gt_poses());

    let (export, _s) = run_pipeline(
        &dataset,
        DistortionKind::Division1,
        Some(Vec::new()),
        near_gt_manual(),
    );
    let rms = reproj_rms(&export, &dataset);
    println!("[Division1 pipeline] rms={rms:.4e} px");
    assert!(
        rms < 1e-2,
        "Division1 pipeline reproj RMS too large: {rms:.4e}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// Rider: a manual seed in the camera's own non-BC5 model is used as given; the
// fit must still converge. A seed of another kind is a typed error.
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn manual_rational8_seed_is_used_as_given_and_converges() {
    let dist_gt = RationalPolynomial {
        k1: -0.12,
        k2: 0.04,
        k3: 0.0,
        k4: 0.008,
        k5: 0.0,
        k6: 0.0,
        p1: 0.0006,
        p2: -0.0004,
        iters: 10,
    };
    let cam_gt = Camera::new(Pinhole, dist_gt, gt_sensor().compile(), gt_intrinsics());
    let dataset = make_dataset(&cam_gt, &gt_poses());

    let mut manual = near_gt_manual();
    let seed = DistortionParams::from_values(
        DistortionKind::Rational8,
        &[-0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    manual.distortion = Some(seed.clone());

    let (export, mut session) = run_pipeline(
        &dataset,
        DistortionKind::Rational8,
        Some(Vec::new()),
        manual,
    );
    let rms = reproj_rms(&export, &dataset);
    println!("[manual Rational8 seed] rms={rms:.4e} px");
    assert!(
        rms < 1e-2,
        "manual-seed + Rational8 reproj RMS too large: {rms:.4e}"
    );

    assert_eq!(
        session.export().unwrap().camera.distortion.kind(),
        DistortionKind::Rational8
    );
    assert!(rms.is_finite());
}

// ─────────────────────────────────────────────────────────────────────────────
// Cache-free model selection: a set_config(model) BETWEEN init and optimize
// must be honoured (on_config_change keeps state, so a stale init-time cache
// would silently use the wrong model — regression for that defect).
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn set_config_model_after_init_is_honoured() {
    let dist_gt = RationalPolynomial {
        k1: -0.12,
        k2: 0.04,
        k3: 0.0,
        k4: 0.008,
        k5: 0.0,
        k6: 0.0,
        p1: 0.0006,
        p2: -0.0004,
        iters: 10,
    };
    let cam_gt = Camera::new(Pinhole, dist_gt, gt_sensor().compile(), gt_intrinsics());
    let dataset = make_dataset(&cam_gt, &gt_poses());

    // Init with BrownConrady5 …
    let cfg_bc5 = tilted_config(DistortionKind::BrownConrady5);

    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_config(cfg_bc5).unwrap();
    session.set_input(dataset.clone()).unwrap();
    step_init_with_seed(&mut session, near_gt_manual(), None).expect("seeded init (BC5)");

    // … then swap to Rational8 AFTER init (state is kept by on_config_change).
    let mut cfg_rational = tilted_config(DistortionKind::Rational8);
    // Free every coefficient so the nonzero GT k4 is recoverable.
    cfg_rational.camera.fix.distortion = Some(Vec::new());
    session.set_config(cfg_rational).unwrap();

    step_optimize(&mut session, None).expect("optimize (Rational8)");
    let export = session.export().expect("export");

    assert!(
        matches!(export.camera.distortion, DistortionParams::Rational { .. }),
        "export must reflect the post-init Rational8 config, got {:?}",
        export.camera.distortion
    );
    let rms = reproj_rms(&export, &dataset);
    println!("[set_config-after-init] rms={rms:.4e} px");
    assert!(
        rms < 1e-2,
        "Rational8-after-swap reproj RMS too large: {rms:.4e}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// Config serde contract
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn config_camera_model_json_roundtrip() {
    for model in [
        DistortionKind::BrownConrady5,
        DistortionKind::Rational8,
        DistortionKind::ThinPrism9,
        DistortionKind::Division1,
    ] {
        let config = tilted_config(model);
        let json = serde_json::to_string(&config).unwrap();
        let restored: PlanarIntrinsicsConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(
            restored.camera, config.camera,
            "camera roundtrip failed for {model:?}"
        );
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Held radial terms: the trusted warm start sweeps and frees the low-order
// radial terms before its joint solve. A term the config holds keeps its
// initial value through every stage, exactly.
// ─────────────────────────────────────────────────────────────────────────────

/// Runs the seeded pipeline with distortion seed `values` of `model`, holding
/// `fixed`; returns the exported distortion values and the reprojection RMS.
fn held_run(
    dataset: &PlanarDataset,
    model: DistortionKind,
    values: &[f64],
    fixed: &[&str],
) -> (Vec<f64>, f64) {
    let mut manual = near_gt_manual();
    manual.distortion = Some(DistortionParams::from_values(model, values).unwrap());
    let fixed = fixed.iter().map(|s| s.to_string()).collect();
    let (export, _s) = run_pipeline(dataset, model, Some(fixed), manual);
    let rms = reproj_rms(&export, dataset);
    (export.camera.distortion.values(), rms)
}

fn bc5_gt_dataset() -> PlanarDataset {
    let dist_gt = BrownConrady5 {
        k1: -0.10,
        k2: 0.03,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
        iters: 8,
    };
    let cam_gt = Camera::new(Pinhole, dist_gt, gt_sensor().compile(), gt_intrinsics());
    make_dataset(&cam_gt, &gt_poses())
}

#[test]
fn held_k1_keeps_its_seed_through_the_warm_start() {
    let dataset = bc5_gt_dataset();
    let bc5 = DistortionKind::BrownConrady5;
    let fixed = ["k1", "k3", "p1", "p2"];
    // At the truth: k1 does not move and the fit converges.
    let (values, rms) = held_run(&dataset, bc5, &[-0.10, 0.03, 0.0, 0.0, 0.0], &fixed);
    println!("[held k1 at truth] k1={:.15} rms={rms:.4e}", values[0]);
    assert_eq!(values[0], -0.10, "a held k1 moved");
    assert!(rms < 1e-2, "held-k1 reproj RMS too large: {rms:.4e}");

    // Off the truth: k1 stays where the config holds it.
    let (values, rms) = held_run(&dataset, bc5, &[-0.08, 0.03, 0.0, 0.0, 0.0], &fixed);
    println!("[held k1 off truth] k1={:.15} rms={rms:.4e}", values[0]);
    assert_eq!(values[0], -0.08, "a held k1 moved");
}

#[test]
fn held_k1_k2_keep_their_seed_through_the_warm_start() {
    let dataset = bc5_gt_dataset();
    let (values, rms) = held_run(
        &dataset,
        DistortionKind::BrownConrady5,
        &[-0.10, 0.03, 0.0, 0.0, 0.0],
        &["k1", "k2", "k3", "p1", "p2"],
    );
    println!(
        "[held k1,k2] k1={:.15} k2={:.15} rms={rms:.4e}",
        values[0], values[1]
    );
    assert_eq!((values[0], values[1]), (-0.10, 0.03), "a held term moved");
    assert!(rms < 1e-2, "held-k1,k2 reproj RMS too large: {rms:.4e}");
}

#[test]
fn held_k2_keeps_its_seed_and_free_k1_is_still_found() {
    let dataset = bc5_gt_dataset();
    // k1 free from a zero start (the sweep still has to find its basin), k2
    // held at the truth.
    let (values, rms) = held_run(
        &dataset,
        DistortionKind::BrownConrady5,
        &[0.0, 0.03, 0.0, 0.0, 0.0],
        &["k2", "k3", "p1", "p2"],
    );
    println!(
        "[held k2] k1={:.15} k2={:.15} rms={rms:.4e}",
        values[0], values[1]
    );
    assert_eq!(values[1], 0.03, "a held k2 moved");
    assert!(
        (values[0] + 0.10).abs() < 1e-6,
        "k1 not recovered: {}",
        values[0]
    );
    assert!(rms < 1e-2, "held-k2 reproj RMS too large: {rms:.4e}");
}

#[test]
fn held_division_lambda_keeps_its_seed_through_the_warm_start() {
    let cam_gt = Camera::new(
        Pinhole,
        Division { lambda: -0.20 },
        gt_sensor().compile(),
        gt_intrinsics(),
    );
    let dataset = make_dataset(&cam_gt, &gt_poses());
    let (values, rms) = held_run(&dataset, DistortionKind::Division1, &[-0.20], &["lambda"]);
    println!("[held lambda] lambda={:.15} rms={rms:.4e}", values[0]);
    assert_eq!(values[0], -0.20, "a held lambda moved");
    assert!(rms < 1e-2, "held-lambda reproj RMS too large: {rms:.4e}");
}
