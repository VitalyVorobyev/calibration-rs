//! A blur-coupled centre shift through the workflows: the planar, rig
//! extrinsics and rig hand-eye calibrations estimate each camera's shift
//! from scratch and export it with its standard deviation, and the configs
//! refuse features that cannot carry one before any work.

use nalgebra::{Rotation3, Translation3, UnitQuaternion, Vector3};
use vision_calibration_core::{
    BlurShift, BrownConrady5, CorrespondenceView, FxFyCxCy, Iso3, NoMeta, PlanarDataset, PointBlur,
    Pt2, Pt3, RigDataset, RigView, RigViewObs, View, make_pinhole_camera,
};
use vision_calibration_optim::{HandeyeMode, RobotPoseMeta};
use vision_calibration_pipeline::Error;
use vision_calibration_pipeline::common::config::BlurShiftConfig;
use vision_calibration_pipeline::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem,
};
use vision_calibration_pipeline::rig_extrinsics::{RigExtrinsicsConfig, RigExtrinsicsProblem};
use vision_calibration_pipeline::rig_handeye::{RigHandeyeConfig, RigHandeyeProblem};
use vision_calibration_pipeline::rig_handeye_laserline::RigHandeyeLaserlineConfig;
use vision_calibration_pipeline::session::CalibrationSession;

/// Each camera's shift per pixel of blur.
const SHIFTS: [(f64, f64); 3] = [(0.12, -0.2), (-0.1, 0.06), (0.05, 0.15)];
const DISTANCE_M: f64 = 0.2;

/// SplitMix64 with Box-Muller, for seeded noise without a dependency.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }

    fn range(&mut self, half: f64) -> f64 {
        (2.0 * self.uniform() - 1.0) * half
    }
}

/// `cam_se3_nominal` of a camera 0.2 m from the nominal board origin, 35°
/// off its normal at `azimuth`, looking at the origin.
fn look_at(azimuth: f64) -> Iso3 {
    let polar = 35f64.to_radians();
    let centre = Vector3::new(
        polar.sin() * azimuth.cos(),
        polar.sin() * azimuth.sin(),
        -polar.cos(),
    ) * DISTANCE_M;
    let z = (-centre).normalize();
    let x = Vector3::y().cross(&z).normalize();
    let y = z.cross(&x);
    let rotation = Rotation3::from_basis_unchecked(&[x, y, z]);
    Iso3::from_parts(
        Translation3::from(centre),
        UnitQuaternion::from_rotation_matrix(&rotation),
    )
    .inverse()
}

/// Three cameras in a ring over `num_views` poses of a 120 × 90 mm board,
/// focused at 0.2 m: each feature is blurred by its defocus
/// (`σ = 0.6 + 8·|z − 0.2|/0.2` px), observed at its projection plus its
/// camera's `σ·c` and 0.1 px of noise. The observations and each view's
/// `rig_se3_target`.
fn scene(num_views: usize) -> (RigDataset<NoMeta>, Vec<Iso3>) {
    let camera = make_pinhole_camera(
        FxFyCxCy {
            fx: 1150.0,
            fy: 1148.0,
            cx: 362.0,
            cy: 268.0,
        },
        BrownConrady5 {
            k1: -0.12,
            k2: 0.05,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        },
    );
    let board: Vec<Pt3> = (0..16)
        .flat_map(|j| {
            (0..21).map(move |i| Pt3::new(-0.06 + 0.006 * i as f64, -0.045 + 0.006 * j as f64, 0.0))
        })
        .collect();
    let cam_se3_nominal: Vec<Iso3> = (0..3)
        .map(|i| look_at(2.0 * std::f64::consts::PI * i as f64 / 3.0 + 0.3))
        .collect();
    let mut poses = Rng(0xC0FFEE);
    let mut noise = Rng(17);
    let mut views = Vec::new();
    let mut rig_se3_target = Vec::new();
    for _ in 0..num_views {
        let nominal_se3_target = Iso3::from_parts(
            Translation3::new(poses.range(0.012), poses.range(0.010), poses.range(0.02)),
            UnitQuaternion::from_euler_angles(
                poses.range(15f64.to_radians()),
                poses.range(15f64.to_radians()),
                poses.range(25f64.to_radians()),
            ),
        );
        rig_se3_target.push(cam_se3_nominal[0] * nominal_se3_target);
        let cameras = cam_se3_nominal
            .iter()
            .zip(SHIFTS)
            .map(|(cam_se3_nominal, (u, v))| {
                let shift = BlurShift::new(u, v).unwrap();
                let cam_se3_target = cam_se3_nominal * nominal_se3_target;
                let (mut p3, mut p2, mut blur) = (Vec::new(), Vec::new(), Vec::new());
                for p in &board {
                    let seen = cam_se3_target * p;
                    let Some(uv) = camera.project_point(&seen) else {
                        continue;
                    };
                    if !(10.0..710.0).contains(&uv.x) || !(10.0..530.0).contains(&uv.y) {
                        continue;
                    }
                    let sigma = 0.6 + 8.0 * (seen.z - DISTANCE_M).abs() / DISTANCE_M;
                    let [du, dv] = shift.shift_px(sigma);
                    p3.push(*p);
                    p2.push(Pt2::new(
                        uv.x + du + 0.1 * noise.gauss(),
                        uv.y + dv + 0.1 * noise.gauss(),
                    ));
                    blur.push(Some(
                        PointBlur::new([sigma * sigma, 0.0, sigma * sigma], [[0.0; 3]; 3]).unwrap(),
                    ));
                }
                (p3.len() >= 40).then(|| {
                    CorrespondenceView::new(p3, p2)
                        .unwrap()
                        .with_blur(blur)
                        .unwrap()
                })
            })
            .collect();
        views.push(RigView::new(RigViewObs::new(cameras), NoMeta));
    }
    (RigDataset::new(views, 3).unwrap(), rig_se3_target)
}

fn std_dev(uncertainty: &vision_calibration_core::Uncertainty, label: &str) -> f64 {
    uncertainty
        .covariance()
        .and_then(|c| c.std_dev(label))
        .unwrap_or_else(|| panic!("no standard deviation for {label}"))
}

/// Each estimated shift within 3 σ of its camera's truth, `prefix` naming
/// the camera's labels.
fn assert_recovered(
    what: &str,
    shifts: &[BlurShift],
    uncertainty: &vision_calibration_core::Uncertainty,
    prefix: impl Fn(usize) -> String,
) {
    for (cam, (c, truth)) in shifts.iter().zip(SHIFTS).enumerate() {
        let su = std_dev(uncertainty, &format!("{}blur_shift.u", prefix(cam)));
        let sv = std_dev(uncertainty, &format!("{}blur_shift.v", prefix(cam)));
        eprintln!(
            "{what}, camera {cam}: c = ({:.4} ± {su:.4}, {:.4} ± {sv:.4})",
            c.u(),
            c.v()
        );
        assert!(
            (c.u() - truth.0).abs() < 3.0 * su && su < 0.05,
            "{c:?} ± {su}"
        );
        assert!(
            (c.v() - truth.1).abs() < 3.0 * sv && sv < 0.05,
            "{c:?} ± {sv}"
        );
    }
}

fn camera_views(dataset: &RigDataset<NoMeta>, cam: usize) -> PlanarDataset {
    let views: Vec<View<NoMeta>> = dataset
        .views
        .iter()
        .filter_map(|v| v.obs.cameras[cam].clone().map(View::without_meta))
        .collect();
    PlanarDataset::new(views).unwrap()
}

fn with_shift<T>(mut config: T, target: impl Fn(&mut T) -> &mut Option<BlurShiftConfig>) -> T {
    *target(&mut config) = Some(BlurShiftConfig::new());
    config
}

/// From scratch, a planar calibration estimates the camera's shift and
/// exports it with its σ and the residuals against the shifted prediction;
/// the plain config exports no shift and fits worse.
#[test]
fn planar_intrinsics_estimates_the_shift() {
    let (dataset, _) = scene(14);
    let input = camera_views(&dataset, 0);
    let config = with_shift(PlanarIntrinsicsConfig::default(), |c| {
        &mut c.target.blur_shift
    });
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(input.clone()).unwrap();
    vision_calibration_pipeline::planar_intrinsics::run_calibration(&mut session).unwrap();
    let export = session.export().unwrap();
    let shift = export.blur_shift.unwrap();
    assert_recovered("planar", &[shift], &export.uncertainty, |_| String::new());
    let json = serde_json::to_value(&export).unwrap();
    assert_eq!(json["blur_shift"]["u"], shift.u());
    // The exported residuals are against the shifted prediction.
    let residuals = &export.diagnostics.per_feature_residuals.target;
    let mean = residuals.iter().filter_map(|r| r.error_px).sum::<f64>() / residuals.len() as f64;
    assert!(
        (mean - export.mean_reproj_error).abs() < 1e-6,
        "{mean} vs {}",
        export.mean_reproj_error
    );

    let mut plain = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    plain.set_input(input).unwrap();
    vision_calibration_pipeline::planar_intrinsics::run_calibration(&mut plain).unwrap();
    let plain = plain.export().unwrap();
    assert!(plain.blur_shift.is_none());
    assert!(
        serde_json::to_value(&plain)
            .unwrap()
            .get("blur_shift")
            .is_none()
    );
    assert!(plain.mean_reproj_error > export.mean_reproj_error);
}

/// From scratch, the rig extrinsics calibration estimates each camera's
/// shift (per-camera stage, then the rig bundle adjustment) and exports
/// them with their σ.
#[test]
fn rig_extrinsics_estimates_each_cameras_shift() {
    let (dataset, _) = scene(14);
    let config = with_shift(RigExtrinsicsConfig::default(), |c| &mut c.target.blur_shift);
    let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(dataset).unwrap();
    vision_calibration_pipeline::rig_extrinsics::run_calibration(&mut session).unwrap();
    let export = session.export().unwrap();
    let shifts = export.blur_shifts.clone().unwrap();
    assert_eq!(shifts.len(), 3);
    // One shift per camera, under the plural key.
    let json = serde_json::to_value(&export).unwrap();
    assert_eq!(json["blur_shifts"][1]["u"], shifts[1].u());
    assert!(json.get("blur_shift").is_none());
    assert_recovered("rig extrinsics", &shifts, &export.uncertainty, |i| {
        format!("cam{i}.")
    });
}

/// The rig hand-eye calibration carries the rig stage's shifts into the
/// hand-eye bundle adjustment.
#[test]
fn rig_handeye_estimates_each_cameras_shift() {
    let (dataset, rig_se3_target) = scene(14);
    let gripper_se3_rig = Iso3::from_parts(
        Translation3::new(0.02, -0.01, 0.15),
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
    );
    let base_se3_target = Iso3::from_parts(
        Translation3::new(0.5, 0.1, 0.02),
        UnitQuaternion::from_euler_angles(3.1, 0.05, -0.4),
    );
    let views = dataset
        .views
        .iter()
        .zip(&rig_se3_target)
        .map(|(v, rig_se3_target)| {
            let base_se3_gripper =
                base_se3_target * rig_se3_target.inverse() * gripper_se3_rig.inverse();
            RigView::new(v.obs.clone(), RobotPoseMeta::new(base_se3_gripper))
        })
        .collect();
    let mut config = with_shift(RigHandeyeConfig::default(), |c| &mut c.target.blur_shift);
    config.handeye_init.handeye_mode = HandeyeMode::EyeInHand;
    let mut session = CalibrationSession::<RigHandeyeProblem>::new();
    session.set_config(config).unwrap();
    session
        .set_input(RigDataset::new(views, 3).unwrap())
        .unwrap();
    vision_calibration_pipeline::rig_handeye::run_calibration(&mut session).unwrap();
    let export = session.export().unwrap();
    let shifts = export.blur_shifts.clone().unwrap();
    // The hand-eye BA refines the intrinsics by default, and the shifts
    // with them.
    assert_recovered("rig hand-eye", &shifts, &export.uncertainty, |i| {
        format!("cam{i}.")
    });
    let report =
        vision_calibration_pipeline::analysis::RigStageReprojection::from_session(&session)
            .unwrap();
    // The rig stage's report carries the rig BA's shifts, which the
    // hand-eye BA then refined.
    let rig_stage = report.blur_shifts.unwrap();
    assert_eq!(rig_stage.len(), 3);
    assert_ne!(rig_stage, shifts);
}

/// Features without a blur, or all blurred alike, are refused at the first
/// step with a typed error naming the camera, before any work; the joint
/// laser calibration refuses the shift at `set_config`; the config
/// round-trips through JSON.
#[test]
fn configs_refuse_features_that_cannot_carry_a_shift() {
    let (dataset, _) = scene(6);
    let config = with_shift(RigExtrinsicsConfig::default(), |c| &mut c.target.blur_shift);

    // Camera 1's features without a blur.
    let mut missing = dataset.clone();
    for view in &mut missing.views {
        if let Some(obs) = view.obs.cameras[1].as_mut() {
            let n = obs.len();
            *obs = obs.clone().with_blur(vec![None; n]).unwrap();
        }
    }
    let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
    session.set_config(config.clone()).unwrap();
    session.set_input(missing).unwrap();
    let err =
        vision_calibration_pipeline::rig_extrinsics::step_intrinsics_init_all(&mut session, None)
            .unwrap_err();
    assert!(matches!(err, Error::MissingBlur { camera: 1, .. }), "{err}");
    assert!(session.output().is_none());

    // Camera 2's features all blurred alike.
    let mut flat = dataset.clone();
    for view in &mut flat.views {
        if let Some(obs) = view.obs.cameras[2].as_mut() {
            let n = obs.len();
            let same = PointBlur::new([1.2, 0.0, 1.2], [[0.0; 3]; 3]).unwrap();
            *obs = obs.clone().with_blur(vec![Some(same); n]).unwrap();
        }
    }
    let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
    session.set_config(config.clone()).unwrap();
    session.set_input(flat).unwrap();
    let err =
        vision_calibration_pipeline::rig_extrinsics::step_intrinsics_init_all(&mut session, None)
            .unwrap_err();
    assert!(
        matches!(err, Error::BlurShiftUnobservable { camera: 2, .. }),
        "{err}"
    );

    // The planar workflow checks its camera the same way.
    let mut planar = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    planar
        .set_config(with_shift(PlanarIntrinsicsConfig::default(), |c| {
            &mut c.target.blur_shift
        }))
        .unwrap();
    let mut no_blur = camera_views(&dataset, 0);
    for view in &mut no_blur.views {
        let n = view.obs.len();
        view.obs = view.obs.clone().with_blur(vec![None; n]).unwrap();
    }
    planar.set_input(no_blur).unwrap();
    let err =
        vision_calibration_pipeline::planar_intrinsics::run_calibration(&mut planar).unwrap_err();
    assert!(matches!(err, Error::MissingBlur { camera: 0, .. }), "{err}");

    let mut laser = RigHandeyeLaserlineConfig::default();
    laser.handeye.target.blur_shift = Some(BlurShiftConfig::new());
    let mut laser_session = CalibrationSession::<
        vision_calibration_pipeline::rig_handeye_laserline::RigHandeyeLaserlineProblem,
    >::new();
    let err = laser_session.set_config(laser).unwrap_err();
    assert!(err.to_string().contains("blur_shift"), "{err}");

    let json = serde_json::to_value(&config).unwrap();
    assert_eq!(json["target"], serde_json::json!({ "blur_shift": {} }));
    let back: RigExtrinsicsConfig = serde_json::from_value(json).unwrap();
    assert_eq!(back.target, config.target);
    assert!(serde_json::from_value::<BlurShiftConfig>(serde_json::json!({ "x": 1 })).is_err());
}
