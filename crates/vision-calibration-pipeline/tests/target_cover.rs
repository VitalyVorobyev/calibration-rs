//! A transparent cover over the target through the workflows: the rig
//! extrinsics and rig hand-eye calibrations estimate its thickness from
//! scratch (per-camera init, rig init, bundle adjustments), a planar
//! calibration applies a stated one, and the configs refuse what is not
//! observable before any work.

use nalgebra::{Rotation3, Translation3, UnitQuaternion, Vector3};
use vision_calibration_core::{
    BrownConrady5, CorrespondenceView, FxFyCxCy, Iso3, NoMeta, PlanarDataset, Pt2, Pt3, RigDataset,
    RigView, RigViewObs, TargetCover, View, make_pinhole_camera,
};
use vision_calibration_dataset::TargetCoverSpec;
use vision_calibration_optim::{HandeyeMode, RobotPoseMeta};
use vision_calibration_pipeline::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem,
};
use vision_calibration_pipeline::rig_extrinsics::{RigExtrinsicsConfig, RigExtrinsicsProblem};
use vision_calibration_pipeline::rig_handeye::{RigHandeyeConfig, RigHandeyeProblem};
use vision_calibration_pipeline::session::CalibrationSession;
use vision_calibration_pipeline::single_cam_handeye::{
    SingleCamHandeyeConfig, SingleCamHandeyeInput, SingleCamHandeyeProblem, SingleCamHandeyeView,
};

const TRUTH_M: f64 = 0.0015;
const INDEX: f64 = 1.5;
const LABEL: &str = "target.cover_thickness";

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
    ) * 0.2;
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

/// Three cameras in a ring over `num_views` poses of a 120 × 90 mm board
/// under a cover of `thickness`, 0.1 px of noise: the observations and each
/// view's `rig_se3_target`.
fn scene(thickness: f64, num_views: usize) -> (RigDataset<NoMeta>, Vec<Iso3>) {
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
    let cover = TargetCover::new(thickness, INDEX).unwrap();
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
            .map(|cam_se3_nominal| {
                let cam_se3_target = cam_se3_nominal * nominal_se3_target;
                let (mut p3, mut p2) = (Vec::new(), Vec::new());
                for p in &board {
                    let seen = cam_se3_target * cover.exit_point_in_view(&cam_se3_target, p);
                    let Some(uv) = camera.project_point(&seen) else {
                        continue;
                    };
                    if !(10.0..710.0).contains(&uv.x) || !(10.0..530.0).contains(&uv.y) {
                        continue;
                    }
                    p3.push(*p);
                    p2.push(Pt2::new(
                        uv.x + 0.1 * noise.gauss(),
                        uv.y + 0.1 * noise.gauss(),
                    ));
                }
                (p3.len() >= 40).then(|| CorrespondenceView::new(p3, p2).unwrap())
            })
            .collect();
        views.push(RigView::new(RigViewObs::new(cameras), NoMeta));
    }
    (RigDataset::new(views, 3).unwrap(), rig_se3_target)
}

fn sigma(uncertainty: &vision_calibration_core::Uncertainty) -> f64 {
    uncertainty
        .covariance()
        .and_then(|c| c.std_dev(LABEL))
        .expect("an estimated thickness has a standard deviation")
}

/// From scratch, the rig extrinsics calibration estimates a 1.5 mm cover
/// within its stated standard deviation and exports it; the plain config
/// exports no cover.
#[test]
fn rig_extrinsics_estimates_the_cover_thickness() {
    let (dataset, _) = scene(TRUTH_M, 14);
    let mut config = RigExtrinsicsConfig::default();
    config.target.cover = Some(TargetCoverSpec::estimated(0.0));
    let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(dataset.clone()).unwrap();
    vision_calibration_pipeline::rig_extrinsics::run_calibration(&mut session).unwrap();
    let export = session.export().unwrap();
    let t = export.target_cover.unwrap().thickness_m();
    let s = sigma(&export.uncertainty);
    eprintln!("rig extrinsics: t = {:.4} ± {:.4} mm", t * 1e3, s * 1e3);
    assert!((t - TRUTH_M).abs() < 3.0 * s && s < 0.1e-3, "{t} ± {s}");
    let json = serde_json::to_value(&export).unwrap();
    assert_eq!(json["target_cover"]["refractive_index"], 1.5);

    let mut plain = CalibrationSession::<RigExtrinsicsProblem>::new();
    plain.set_input(dataset).unwrap();
    vision_calibration_pipeline::rig_extrinsics::run_calibration(&mut plain).unwrap();
    let plain = plain.export().unwrap();
    assert!(plain.target_cover.is_none());
    assert!(
        serde_json::to_value(&plain)
            .unwrap()
            .get("target_cover")
            .is_none()
    );
    assert!(plain.mean_reproj_error > export.mean_reproj_error);
}

/// The rig hand-eye calibration carries the rig stage's estimate into the
/// hand-eye bundle adjustment, which refines it.
#[test]
fn rig_handeye_estimates_the_cover_thickness() {
    let (dataset, rig_se3_target) = scene(TRUTH_M, 14);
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
    let mut config = RigHandeyeConfig::default();
    config.target.cover = Some(TargetCoverSpec::estimated(0.0));
    config.handeye_init.handeye_mode = HandeyeMode::EyeInHand;
    let mut session = CalibrationSession::<RigHandeyeProblem>::new();
    session.set_config(config).unwrap();
    session
        .set_input(RigDataset::new(views, 3).unwrap())
        .unwrap();
    vision_calibration_pipeline::rig_handeye::run_calibration(&mut session).unwrap();
    let export = session.export().unwrap();
    let t = export.target_cover.unwrap().thickness_m();
    let s = sigma(&export.uncertainty);
    eprintln!("rig hand-eye: t = {:.4} ± {:.4} mm", t * 1e3, s * 1e3);
    assert!((t - TRUTH_M).abs() < 3.0 * s && s < 0.1e-3, "{t} ± {s}");

    // The hand-eye stage follows the config, not the rig stage's state: a
    // cover stated after the rig stage is the one it applies.
    let mut stated = session.config().clone();
    stated.target.cover = Some(TargetCoverSpec::stated(0.002));
    session.set_config(stated).unwrap();
    vision_calibration_pipeline::rig_handeye::step_handeye_optimize(&mut session, None).unwrap();
    let export = session.export().unwrap();
    assert_eq!(
        export.target_cover,
        Some(TargetCover::new(0.002, INDEX).unwrap())
    );
}

/// A planar calibration applies a stated cover and exports it; it refuses
/// to estimate one, at `set_config`.
#[test]
fn planar_intrinsics_takes_a_stated_cover_and_refuses_an_estimate() {
    let (dataset, _) = scene(TRUTH_M, 14);
    let views: Vec<View<NoMeta>> = dataset
        .views
        .iter()
        .filter_map(|v| v.obs.cameras[0].clone().map(View::without_meta))
        .collect();
    let input = PlanarDataset::new(views).unwrap();

    let mut config = PlanarIntrinsicsConfig::default();
    config.target.cover = Some(TargetCoverSpec::estimated(0.0));
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    let err = session.set_config(config.clone()).unwrap_err();
    assert!(err.to_string().contains("cannot estimate"), "{err}");

    config.target.cover = Some(TargetCoverSpec::stated(TRUTH_M));
    session.set_config(config).unwrap();
    session.set_input(input).unwrap();
    vision_calibration_pipeline::planar_intrinsics::run_calibration(&mut session).unwrap();
    let export = session.export().unwrap();
    assert_eq!(
        export.target_cover,
        Some(TargetCover::new(TRUTH_M, INDEX).unwrap())
    );
    assert!(
        export.mean_reproj_error < 0.2,
        "{}",
        export.mean_reproj_error
    );
}

/// A single-camera hand-eye calibration with exact robot poses applies a
/// stated cover in both stages and exports it: the target comes out where
/// the pattern is, and without the cover about the paraxial rise
/// `t (1 − 1/n)` nearer the camera. It refuses to estimate the thickness.
#[test]
fn single_cam_handeye_takes_a_stated_cover_and_refuses_an_estimate() {
    use vision_calibration_pipeline::common::config::RobotPoseConfig;

    let (dataset, cam_se3_target) = scene(TRUTH_M, 14);
    let gripper_se3_cam = Iso3::from_parts(
        Translation3::new(0.02, -0.01, 0.15),
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
    );
    let base_se3_target = Iso3::from_parts(
        Translation3::new(0.5, 0.1, 0.02),
        UnitQuaternion::from_euler_angles(3.1, 0.05, -0.4),
    );
    let views: Vec<SingleCamHandeyeView> = dataset
        .views
        .iter()
        .zip(&cam_se3_target)
        .filter_map(|(v, cam_se3_target)| {
            let base_se3_gripper =
                base_se3_target * cam_se3_target.inverse() * gripper_se3_cam.inverse();
            v.obs.cameras[0]
                .clone()
                .map(|obs| SingleCamHandeyeView::new(obs, RobotPoseMeta::new(base_se3_gripper)))
        })
        .collect();
    let input = SingleCamHandeyeInput::new(views).unwrap();

    let mut config = SingleCamHandeyeConfig::default();
    config.handeye_init.handeye_mode = HandeyeMode::EyeInHand;
    config.handeye_optimize.robot_poses = RobotPoseConfig::Exact;
    let mut estimated = config.clone();
    estimated.target.cover = Some(TargetCoverSpec::estimated(0.0));
    let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
    let err = session.set_config(estimated).unwrap_err();
    assert!(err.to_string().contains("cannot estimate"), "{err}");

    // The target's height along its own normal, against the truth, in metres.
    let run = |cover: Option<TargetCoverSpec>| {
        let mut config = config.clone();
        config.target.cover = cover;
        let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(input.clone()).unwrap();
        vision_calibration_pipeline::single_cam_handeye::run_calibration(&mut session).unwrap();
        let export = session.export().unwrap();
        let estimate = export.handeye.target_pose();
        let height = (base_se3_target.inverse() * estimate).translation.vector.z;
        (export, height)
    };
    let (covered, height) = run(Some(TargetCoverSpec::stated(TRUTH_M)));
    let (plain, plain_height) = run(None);
    eprintln!(
        "single-camera hand-eye: target height error {:.1} µm with the cover, {:.1} µm without; \
         reprojection {:.4} / {:.4} px",
        height * 1e6,
        plain_height * 1e6,
        covered.mean_reproj_error,
        plain.mean_reproj_error
    );
    assert_eq!(
        covered.target_cover,
        Some(TargetCover::new(TRUTH_M, INDEX).unwrap())
    );
    assert_eq!(plain.target_cover, None);
    assert!(height.abs() < 0.1e-3, "{height}");
    // The uncovered fit moves the target along its normal by the paraxial
    // rise t (1 − 1/n) = 0.5 mm and what else the exact robot poses leave it.
    assert!(
        (0.3e-3..0.9e-3).contains(&plain_height.abs()),
        "{plain_height}"
    );
    assert!(covered.mean_reproj_error <= plain.mean_reproj_error + 1e-4);
}

/// Estimating the thickness where no view shows the target to two cameras
/// is refused at the first step, before any work; an invalid cover is refused at `set_config`;
/// the config's `target` group round-trips through JSON and is absent from
/// a default config.
#[test]
fn configs_refuse_what_is_not_observable_and_round_trip() {
    let (dataset, _) = scene(TRUTH_M, 6);
    // Each view keeps one camera only.
    let views = dataset
        .views
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let cameras = (0..3)
                .map(|c| (c == i % 3).then(|| v.obs.cameras[c].clone()).flatten())
                .collect();
            RigView::new(RigViewObs::new(cameras), NoMeta)
        })
        .collect();
    let mut config = RigExtrinsicsConfig::default();
    config.target.cover = Some(TargetCoverSpec::estimated(0.0));
    let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
    session.set_config(config.clone()).unwrap();
    session
        .set_input(RigDataset::new(views, 3).unwrap())
        .unwrap();
    let err =
        vision_calibration_pipeline::rig_extrinsics::step_intrinsics_init_all(&mut session, None)
            .unwrap_err();
    assert!(err.to_string().contains("two or more cameras"), "{err}");
    assert!(session.output().is_none());

    let mut bad = config.clone();
    bad.target.cover = Some(TargetCoverSpec::stated(0.001).with_refractive_index(0.9));
    assert!(session.set_config(bad).is_err());

    let json = serde_json::to_value(&config).unwrap();
    assert_eq!(
        json["target"],
        serde_json::json!({ "cover": {
            "thickness": { "kind": "estimate", "initial_m": 0.0 },
            "refractive_index": 1.5,
        }})
    );
    let back: RigExtrinsicsConfig = serde_json::from_value(json).unwrap();
    assert_eq!(back.target, config.target);
    let default = serde_json::to_value(RigExtrinsicsConfig::default()).unwrap();
    assert!(default.get("target").is_none());
    let short: TargetCoverSpec = serde_json::from_value(
        serde_json::json!({ "thickness": { "kind": "stated", "thickness_m": 0.002 } }),
    )
    .unwrap();
    assert_eq!(short, TargetCoverSpec::stated(0.002));
}
