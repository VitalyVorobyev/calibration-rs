//! `intrinsics_init.hold_fixed_k1_k2`: a camera that holds `k1`, `k2` gets
//! its linear intrinsics estimated under the values the non-linear solves
//! keep — a distortion seed's, else zero — in every workflow that
//! initializes a pinhole camera. Turned off, those terms are fitted linearly
//! and one held without a seed stays at that fit.

#![allow(missing_docs)]

use nalgebra::{Isometry3, Rotation3, Translation3};
use vision_calibration_core::{
    BrownConrady5, CameraModelSpec, CameraParams, CorrespondenceView, DistortionKind,
    DistortionParams, FxFyCxCy, Iso3, NoMeta, PlanarDataset, ProjectionKind, ProjectionParams, Pt3,
    Real, RigDataset, RigView, RigViewObs, ScheimpflugParams, SensorKind, SensorParams, View,
};
use vision_calibration_optim::RobotPoseMeta;
use vision_calibration_pipeline::common::config::{CameraConfig, CameraOverride};
use vision_calibration_pipeline::common::{IntrinsicsManualInit, RigIntrinsicsManualInit};
use vision_calibration_pipeline::session::CalibrationSession;
use vision_calibration_pipeline::{
    planar_intrinsics::{PlanarIntrinsicsProblem, step_init, step_init_with_seed, step_optimize},
    rig_extrinsics::RigExtrinsicsProblem,
    single_cam_handeye::{SingleCamHandeyeInput, SingleCamHandeyeProblem, SingleCamHandeyeView},
};

const K: FxFyCxCy<Real> = FxFyCxCy {
    fx: 800.0,
    fy: 790.0,
    cx: 640.0,
    cy: 360.0,
};

fn brown_conrady(k1: Real, k2: Real, p1: Real, p2: Real) -> DistortionParams {
    DistortionParams::BrownConrady5 {
        params: BrownConrady5 {
            k1,
            k2,
            p1,
            p2,
            ..BrownConrady5::default()
        },
    }
}

/// The true lens: strong radial distortion, so a linear `k1`, `k2` fit and
/// the truth differ visibly, and some tangential distortion.
fn lens() -> DistortionParams {
    brown_conrady(-0.2, 0.05, 1.0e-3, -5.0e-4)
}

fn pinhole(distortion: DistortionParams, sensor: SensorParams) -> CameraParams {
    CameraParams::new(ProjectionParams::Pinhole, distortion, sensor, K)
}

/// Brown-Conrady with `k1`, `k2` (and the default `k3`) held.
fn held_radial() -> CameraConfig {
    let mut camera = CameraConfig::default();
    camera.fix.distortion = Some(vec!["k1".into(), "k2".into(), "k3".into()]);
    camera
}

/// Twelve oblique board poses (camera frame), the board centred ~0.6 m ahead.
fn board_poses() -> Vec<Iso3> {
    [
        (0.0, 0.0),
        (0.25, 0.0),
        (-0.25, 0.0),
        (0.0, 0.25),
        (0.0, -0.25),
        (0.18, 0.18),
        (-0.18, 0.18),
        (0.18, -0.18),
        (-0.18, -0.18),
        (0.1, -0.05),
        (-0.12, 0.08),
        (0.05, 0.15),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(rx, ry))| {
        Isometry3::from_parts(
            Translation3::new(-0.12, -0.09, 0.6 + 0.03 * (i % 3) as Real),
            Rotation3::from_euler_angles(rx, ry, 0.05 * i as Real).into(),
        )
    })
    .collect()
}

/// Noise-free view of a 9×7 board at `cam_se3_target` through `truth`.
fn view(truth: &CameraParams, cam_se3_target: &Iso3) -> CorrespondenceView {
    let model = truth.build().unwrap();
    let (mut p3, mut p2) = (Vec::new(), Vec::new());
    for y in 0..7 {
        for x in 0..9 {
            let pw = Pt3::new(x as Real * 0.03, y as Real * 0.03, 0.0);
            if let Some(px) = model.project_point(&cam_se3_target.transform_point(&pw)) {
                p3.push(pw);
                p2.push(px);
            }
        }
    }
    CorrespondenceView::new(p3, p2).unwrap()
}

fn planar_input(truth: &CameraParams) -> PlanarDataset {
    let views = board_poses()
        .iter()
        .map(|p| View::without_meta(view(truth, p)))
        .collect();
    PlanarDataset::new(views).unwrap()
}

fn radial(camera: &CameraParams) -> (Real, Real) {
    let names = camera.distortion.kind().param_names();
    let values = camera.distortion.values();
    let get = |n: &str| {
        names
            .iter()
            .position(|m| *m == n)
            .map_or(0.0, |i| values[i])
    };
    (get("k1"), get("k2"))
}

/// The largest relative error of the four intrinsics against `K`.
fn k_error(camera: &CameraParams) -> Real {
    let k = camera.intrinsics;
    [(k.fx, K.fx), (k.fy, K.fy), (k.cx, K.cx), (k.cy, K.cy)]
        .iter()
        .map(|(est, want)| ((est - want) / want).abs())
        .fold(0.0, Real::max)
}

fn seed(distortion: DistortionParams) -> IntrinsicsManualInit {
    let mut seed = IntrinsicsManualInit::new();
    seed.distortion = Some(distortion);
    seed
}

/// Planar intrinsics on `truth`'s views with `camera`, the flag set to
/// `hold`: the init and the optimized camera.
fn planar(
    truth: &CameraParams,
    camera: CameraConfig,
    hold: bool,
    manual: Option<IntrinsicsManualInit>,
) -> (CameraParams, CameraParams) {
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_input(planar_input(truth)).unwrap();
    let mut config = session.config().clone();
    config.camera = camera;
    config.intrinsics_init.hold_fixed_k1_k2 = hold;
    session.set_config(config).unwrap();
    let init = match manual {
        Some(manual) => step_init_with_seed(&mut session, manual, None).unwrap(),
        None => step_init(&mut session, None).unwrap(),
    };
    step_optimize(&mut session, None).unwrap();
    (init.camera, session.export().unwrap().camera)
}

/// k1, k2 held and seeded at the truth: with the flag, Zhang's method runs
/// under the true radial distortion and starts within 1 % of the true
/// intrinsics (its two rounds start from the distorted pixels, so not at
/// them), closer than without the flag; the seeded values reach the result
/// exactly either way (a distortion seed replaces the linear fit), and the
/// solve recovers the intrinsics.
#[test]
fn planar_intrinsics_seeded() {
    let truth = pinhole(lens(), SensorParams::Identity);
    let (on_init, on) = planar(&truth, held_radial(), true, Some(seed(lens())));
    let (off_init, off) = planar(&truth, held_radial(), false, Some(seed(lens())));
    eprintln!(
        "planar seeded: init K error on {:.3e}, off {:.3e}; final on {:.3e}, off {:.3e}",
        k_error(&on_init),
        k_error(&off_init),
        k_error(&on),
        k_error(&off)
    );
    for camera in [&on_init, &on, &off] {
        assert_eq!(radial(camera), (-0.2, 0.05));
    }
    assert!(k_error(&on_init) < 0.01, "{:?}", on_init.intrinsics);
    assert!(k_error(&on) < 0.01, "{:?}", on.intrinsics);
    assert!(k_error(&off) < 0.01, "{:?}", off.intrinsics);
    // Off, Zhang's method ran under a linear k1, k2 fit, not the seed.
    assert!(k_error(&off_init) > k_error(&on_init));
}

/// k1, k2 held without a seed: the flag holds them at exactly zero through
/// the solve; off, they stay at the linear fit.
#[test]
fn planar_intrinsics_unseeded() {
    let truth = pinhole(lens(), SensorParams::Identity);
    let (on_init, on) = planar(&truth, held_radial(), true, None);
    let (off_init, off) = planar(&truth, held_radial(), false, None);
    eprintln!(
        "planar unseeded: off (k1, k2) init {:?} final {:?}; on init {:?} final {:?}",
        radial(&off_init),
        radial(&off),
        radial(&on_init),
        radial(&on)
    );
    assert_eq!(radial(&on_init), (0.0, 0.0));
    assert_eq!(radial(&on), (0.0, 0.0));
    let fit = radial(&off_init);
    assert!(fit.0 != 0.0 && fit.1 != 0.0, "{fit:?}");
    assert_eq!(radial(&off), fit);
}

/// The init step's log note names the terms that stay at zero for want of a
/// value, and only those.
#[test]
fn the_log_names_the_terms_held_at_zero() {
    let note = |held: &[&str], manual: Option<IntrinsicsManualInit>| {
        let truth = pinhole(lens(), SensorParams::Identity);
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(planar_input(&truth)).unwrap();
        let mut config = session.config().clone();
        config.camera.fix.distortion = Some(held.iter().map(|n| n.to_string()).collect());
        session.set_config(config).unwrap();
        step_init_with_seed(&mut session, manual.unwrap_or_default(), None).unwrap();
        session.log().last().unwrap().notes.clone().unwrap()
    };
    assert!(note(&["k1", "k2", "k3"], None).contains("held at zero: k1, k2"));
    assert!(note(&["k2", "k3"], None).contains("held at zero: k2"));
    assert!(!note(&["k3"], None).contains("held at zero"));
    assert!(!note(&["k1", "k2", "k3"], Some(seed(lens()))).contains("held at zero"));
}

/// A rig names a term when any of its cameras holds it at zero, once.
#[test]
fn the_log_of_a_rig_names_the_terms_held_at_zero() {
    use vision_calibration_pipeline::rig_extrinsics::step_intrinsics_init_all_with_seed;
    let note = |camera0: &[&str], camera1: &[&str], seeded: bool| {
        let truth = pinhole(lens(), SensorParams::Identity);
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(rig_input(&truth)).unwrap();
        let mut config = session.config().clone();
        let fix = |held: &[&str]| Some(held.iter().map(|n| n.to_string()).collect());
        config.camera.fix.distortion = fix(camera0);
        let mut other = CameraOverride::new(1, config.camera.model);
        other.fix.distortion = fix(camera1);
        config.camera_overrides = vec![other];
        session.set_config(config).unwrap();
        let mut manual = RigIntrinsicsManualInit::new();
        manual.per_cam_distortion = seeded.then(|| vec![lens(), lens()]);
        step_intrinsics_init_all_with_seed(&mut session, manual, None).unwrap();
        session.log().last().unwrap().notes.clone().unwrap()
    };
    let held = note(&["k1", "k3"], &["k1", "k2", "k3"], false);
    assert!(held.contains("held at zero: k1, k2)"), "{held}");
    let one = note(&["k3"], &["k2", "k3"], false);
    assert!(one.contains("held at zero: k2)"), "{one}");
    for free in [
        note(&["k3"], &["k3"], false),
        note(&["k1", "k3"], &["k1", "k2", "k3"], true),
    ] {
        assert!(!free.contains("held at zero"), "{free}");
    }
}

/// The same for single-camera hand-eye's intrinsics stage.
#[test]
fn single_cam_handeye_seeded() {
    use vision_calibration_pipeline::single_cam_handeye::{
        step_intrinsics_init_with_seed, step_intrinsics_optimize,
    };
    let truth = pinhole(lens(), SensorParams::Identity);
    let gripper_se3_cam = Isometry3::from_parts(
        Translation3::new(0.05, -0.03, 0.12),
        Rotation3::from_euler_angles(0.1, -0.05, 0.2).into(),
    );
    let base_se3_target = Isometry3::from_parts(
        Translation3::new(0.4, 0.1, -0.2),
        Rotation3::from_euler_angles(0.0, 0.0, 0.3).into(),
    );
    let views = board_poses()
        .iter()
        .map(|p| {
            let base_se3_gripper = base_se3_target * p.inverse() * gripper_se3_cam.inverse();
            SingleCamHandeyeView::new(view(&truth, p), RobotPoseMeta::new(base_se3_gripper))
        })
        .collect();
    let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
    session
        .set_input(SingleCamHandeyeInput::new(views).unwrap())
        .unwrap();
    let mut config = session.config().clone();
    config.camera = held_radial();
    config.intrinsics_init.hold_fixed_k1_k2 = true;
    session.set_config(config).unwrap();
    let init = step_intrinsics_init_with_seed(&mut session, seed(lens()), None).unwrap();
    let refined = step_intrinsics_optimize(&mut session, None).unwrap();
    assert!(k_error(&init.camera) < 0.01, "{:?}", init.camera.intrinsics);
    assert_eq!(radial(&refined.camera), (-0.2, 0.05));
    assert!(k_error(&refined.camera) < 0.01);
}

/// The views of two cameras 2 cm apart, both `truth`.
fn rig_input(truth: &CameraParams) -> RigDataset<NoMeta> {
    let cam1_se3_cam0 = Isometry3::translation(-0.02, 0.0, 0.0);
    let views = board_poses()
        .iter()
        .map(|cam0_se3_target| {
            RigView::new(
                RigViewObs::new(vec![
                    Some(view(truth, cam0_se3_target)),
                    Some(view(truth, &(cam1_se3_cam0 * cam0_se3_target))),
                ]),
                NoMeta,
            )
        })
        .collect();
    RigDataset::new(views, 2).unwrap()
}

/// The same for each camera of a rig, seeded per camera.
#[test]
fn rig_extrinsics_seeded() {
    use vision_calibration_pipeline::rig_extrinsics::{
        step_intrinsics_init_all_with_seed, step_intrinsics_optimize_all,
    };
    let input = rig_input(&pinhole(lens(), SensorParams::Identity));
    let run = |hold: bool| {
        let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
        session.set_input(input.clone()).unwrap();
        let mut config = session.config().clone();
        config.camera = held_radial();
        config.intrinsics_init.hold_fixed_k1_k2 = hold;
        session.set_config(config).unwrap();
        let mut manual = RigIntrinsicsManualInit::new();
        manual.per_cam_distortion = Some(vec![lens(), lens()]);
        let init = step_intrinsics_init_all_with_seed(&mut session, manual, None).unwrap();
        let refined = step_intrinsics_optimize_all(&mut session, None).unwrap();
        (init.cameras, refined.cameras)
    };
    let (on_init, on) = run(true);
    let (off_init, _) = run(false);
    for cam in 0..2 {
        eprintln!(
            "rig camera {cam}: init K error on {:.3e}, off {:.3e}; final on {:.3e}",
            k_error(&on_init[cam]),
            k_error(&off_init[cam]),
            k_error(&on[cam])
        );
        // The second camera sees the boards 2 cm off-centre; its two linear
        // rounds end a little further from the truth.
        assert!(
            k_error(&on_init[cam]) < 0.02,
            "{:?}",
            on_init[cam].intrinsics
        );
        assert!(k_error(&on_init[cam]) < k_error(&off_init[cam]));
        assert_eq!(radial(&on[cam]), (-0.2, 0.05));
        assert!(k_error(&on[cam]) < 0.01, "{:?}", on[cam].intrinsics);
    }
}

/// A Scheimpflug camera's linear stage (the tilted Zhang's method) honours
/// the held, seeded k1, k2 too.
#[test]
fn scheimpflug_linear_init_seeded() {
    let tilt = ScheimpflugParams {
        tilt_x: 0.02,
        tilt_y: -0.015,
    };
    let lens = brown_conrady(-0.2, 0.05, 0.0, 0.0);
    let truth = pinhole(lens.clone(), SensorParams::Scheimpflug { params: tilt });
    let mut camera = CameraConfig::new(CameraModelSpec::pinhole(
        DistortionKind::BrownConrady5,
        SensorKind::Scheimpflug,
    ));
    camera.fix.distortion = Some(["k1", "k2", "k3", "p1", "p2"].map(String::from).to_vec());
    let init = |hold: bool| {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(planar_input(&truth)).unwrap();
        let mut config = session.config().clone();
        config.camera = camera.clone();
        config.intrinsics_init.hold_fixed_k1_k2 = hold;
        session.set_config(config).unwrap();
        step_init_with_seed(&mut session, seed(lens.clone()), None)
            .unwrap()
            .camera
    };
    let (on, off) = (init(true), init(false));
    eprintln!(
        "scheimpflug seeded: init K error on {:.3e}, off {:.3e}",
        k_error(&on),
        k_error(&off)
    );
    assert_eq!(radial(&on), (-0.2, 0.05));
    // The tilted linear init trades the principal point against the tilt
    // (here ~2 % in `cx`); the held seed cuts its error about fourfold.
    assert!(k_error(&on) < 0.03, "{:?}", on.intrinsics);
    assert!(k_error(&on) < 0.5 * k_error(&off));
}

/// Every term held: seeded, the linear stage starts at the seed; unseeded,
/// at zero distortion.
#[test]
fn every_term_held() {
    let truth = pinhole(lens(), SensorParams::Identity);
    let mut camera = CameraConfig::default();
    camera.fix.distortion = Some(
        DistortionKind::BrownConrady5
            .param_names()
            .iter()
            .map(|n| n.to_string())
            .collect(),
    );
    let (init, refined) = planar(&truth, camera.clone(), true, Some(seed(lens())));
    assert!(k_error(&init) < 0.01, "{:?}", init.intrinsics);
    assert_eq!(refined.distortion.values(), lens().values());
    assert!(k_error(&refined) < 1e-6, "{:?}", refined.intrinsics);
    let (init, refined) = planar(&truth, camera, true, None);
    assert!(init.distortion.values().iter().all(|v| *v == 0.0));
    assert!(refined.distortion.values().iter().all(|v| *v == 0.0));
}

/// A camera without distortion: the flag holds both terms at zero, so Zhang's
/// method on undistorted views recovers the intrinsics.
#[test]
fn a_camera_without_distortion() {
    let none = DistortionKind::None;
    let truth = pinhole(DistortionParams::None, SensorParams::Identity);
    let camera = CameraConfig::new(CameraModelSpec::pinhole(none, SensorKind::Identity));
    let (init, refined) = planar(&truth, camera, true, None);
    assert!(k_error(&init) < 1e-6, "{:?}", init.intrinsics);
    assert!(k_error(&refined) < 1e-6, "{:?}", refined.intrinsics);
}

/// The division model has other terms than `k1`, `k2`: the flag does not
/// change its calibration. Zhang's method fits the two all the same, which
/// gives a distorted view a better start than a fit without distortion, above
/// all on a tilted sensor.
#[test]
fn the_division_model_is_not_affected() {
    let tilt = ScheimpflugParams {
        tilt_x: 0.1,
        tilt_y: 0.02,
    };
    for (sensor, kind) in [
        (SensorParams::Identity, SensorKind::Identity),
        (
            SensorParams::Scheimpflug { params: tilt },
            SensorKind::Scheimpflug,
        ),
    ] {
        let truth = pinhole(DistortionParams::Division { lambda: -0.15 }, sensor);
        let camera = CameraConfig::new(CameraModelSpec::pinhole(DistortionKind::Division1, kind));
        let on = planar(&truth, camera.clone(), true, None);
        let off = planar(&truth, camera, false, None);
        assert_eq!(format!("{on:?}"), format!("{off:?}"), "{kind:?}");
    }
}

/// Fisheye intrinsics of the seeded test.
const FISHEYE_K: FxFyCxCy<Real> = FxFyCxCy {
    fx: 330.0,
    fy: 330.0,
    cx: 645.0,
    cy: 395.0,
};

/// Six noise-free views of a 9×7 board through `truth`, close to the camera
/// and far off-axis, some beyond 90°.
fn fisheye_input(truth: &CameraParams) -> PlanarDataset {
    let model = truth.build().unwrap();
    let poses = [
        ([0.0, 0.0, 0.0], [-0.2, -0.15, 0.35]),
        ([0.3, -0.5, 0.1], [-0.4, -0.1, 0.25]),
        ([-0.4, 0.6, -0.2], [0.15, -0.2, 0.3]),
        ([0.0, 1.4, 0.0], [0.3, -0.15, 0.05]),
        ([0.2, -1.5, 0.3], [-0.3, -0.1, 0.0]),
        ([1.3, 0.2, 0.0], [-0.2, 0.25, 0.05]),
    ];
    let views = poses
        .iter()
        .map(|(r, t)| {
            let pose = Isometry3::from_parts(
                Translation3::new(t[0], t[1], t[2]),
                Rotation3::from_euler_angles(r[0], r[1], r[2]).into(),
            );
            let board: Vec<Pt3> = (0..9)
                .flat_map(|i| {
                    (0..7).map(move |j| Pt3::new(i as Real * 0.05, j as Real * 0.05, 0.0))
                })
                .collect();
            let pixels = board
                .iter()
                .map(|p| model.project_point(&pose.transform_point(p)).unwrap())
                .collect();
            View::without_meta(CorrespondenceView::new(board, pixels).unwrap())
        })
        .collect();
    PlanarDataset::new(views).unwrap()
}

/// The largest relative error of the four intrinsics against `want`.
fn k_error_to(camera: &CameraParams, want: FxFyCxCy<Real>) -> Real {
    let k = camera.intrinsics;
    [
        (k.fx, want.fx),
        (k.fy, want.fy),
        (k.cx, want.cx),
        (k.cy, want.cy),
    ]
    .iter()
    .map(|(est, want)| ((est - want) / want).abs())
    .fold(0.0, Real::max)
}

/// A fisheye camera holding `k1`, `k2` with a Kannala-Brandt seed at the
/// truth: with the flag, the bearing-based initializer runs under the
/// seeded `k1`, `k2` and starts on the true intrinsics; off, it holds them
/// at zero and starts off the truth. The seeded values reach the result
/// exactly either way (a distortion seed replaces the linear stage's), and
/// the solve recovers the intrinsics.
#[test]
fn fisheye_seeded() {
    let lens =
        DistortionParams::from_values(DistortionKind::KannalaBrandt4, &[-0.05, 0.003, 0.0, 0.0])
            .unwrap();
    let truth = CameraParams::new(
        ProjectionParams::Equidistant,
        lens.clone(),
        SensorParams::Identity,
        FISHEYE_K,
    );
    let mut camera = CameraConfig::new(CameraModelSpec::new(
        ProjectionKind::Equidistant,
        DistortionKind::KannalaBrandt4,
        SensorKind::Identity,
    ));
    camera.fix.distortion = Some(vec!["k1".into(), "k2".into()]);
    let run = |hold: bool| {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(fisheye_input(&truth)).unwrap();
        let mut config = session.config().clone();
        config.camera = camera.clone();
        config.intrinsics_init.hold_fixed_k1_k2 = hold;
        session.set_config(config).unwrap();
        let init = step_init_with_seed(&mut session, seed(lens.clone()), None).unwrap();
        step_optimize(&mut session, None).unwrap();
        (init.camera, session.export().unwrap().camera)
    };
    let (on_init, on) = run(true);
    let (off_init, off) = run(false);
    eprintln!(
        "fisheye seeded: init K error on {:.3e}, off {:.3e}; final on {:.3e}, off {:.3e}",
        k_error_to(&on_init, FISHEYE_K),
        k_error_to(&off_init, FISHEYE_K),
        k_error_to(&on, FISHEYE_K),
        k_error_to(&off, FISHEYE_K)
    );
    for camera in [&on_init, &on, &off_init, &off] {
        assert_eq!(radial(camera), (-0.05, 0.003));
    }
    // Exact views and the true k1, k2 (k3 = k4 = 0): the initializer lands
    // on the truth.
    assert!(
        k_error_to(&on_init, FISHEYE_K) < 1e-4,
        "{:?}",
        on_init.intrinsics
    );
    assert!(k_error_to(&off_init, FISHEYE_K) > 1e-3);
    for camera in [&on, &off] {
        assert!(
            k_error_to(camera, FISHEYE_K) < 1e-6,
            "{:?}",
            camera.intrinsics
        );
    }
}

/// Unseeded, a fisheye camera already holds the terms it does not estimate
/// at zero: the flag changes nothing.
#[test]
fn fisheye_is_unaffected() {
    let model = CameraModelSpec::new(
        ProjectionKind::Equidistant,
        DistortionKind::KannalaBrandt4,
        SensorKind::Identity,
    );
    let truth = CameraParams::new(
        ProjectionParams::Equidistant,
        DistortionParams::from_values(DistortionKind::KannalaBrandt4, &[-0.02, 0.002, 0.0, 0.0])
            .unwrap(),
        SensorParams::Identity,
        FxFyCxCy {
            fx: 300.0,
            fy: 302.0,
            cx: 640.0,
            cy: 400.0,
        },
    );
    let mut camera = CameraConfig::new(model);
    camera.fix.distortion = Some(vec!["k2".into(), "k3".into(), "k4".into()]);
    let run = |hold: bool| {
        let (init, refined) = planar(&truth, camera.clone(), hold, None);
        (
            serde_json::to_string(&init).unwrap(),
            serde_json::to_string(&refined).unwrap(),
        )
    };
    assert_eq!(run(true), run(false));
}
