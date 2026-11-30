//! The stated σ of the rig hand-eye calibration matches its Monte-Carlo
//! scatter, with the default configuration.
//!
//! Each trial solves the synthetic two-camera rig on a robot
//! (`rig_handeye/<camera>/medium/n0.5/clean`: 20 stations, uniform pixel
//! noise of σ 0.5 px, exact robot poses refined under the default prior)
//! with its pixel noise redrawn, through the whole public workflow. Every
//! estimated parameter's error against the truth, in the units and tangent
//! of its covariance label, is divided by its stated σ; per group of
//! parameters (focal lengths, principal points, distortion, the extrinsic of
//! the second camera, the hand-eye, the board's base pose) the RMS of that
//! ratio is about 1 when the stated σ is honest.
//!
//! The final hand-eye stage's covariance is conditional on what it holds.
//! The rig stage estimates the camera extrinsics; a final stage that held
//! them would keep their noisy values, leave them out of the covariance and
//! understate the σ of everything correlated with them. Every group, the
//! extrinsics included, must be stated: this is the gate that the final
//! stage's default holds nothing the earlier stages estimated.
//!
//! Freed extrinsics could absorb robot-pose error that the rig stage, which
//! never reads the robot poses, keeps out. The default refines the robot
//! poses under an estimated prior, which keeps it out: the last gate
//! perturbs every robot pose and checks that the freed extrinsics, hand-eye
//! and intrinsics are no further from the truth than the held ones.

use nalgebra::{Translation3, UnitQuaternion, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use vision_calibration::core::Iso3;
use vision_calibration::optim::RobustLoss;
use vision_calibration::rig_handeye::{RigHandeyeExport, RigHandeyeProblem, run_calibration};
use vision_calibration::session::CalibrationSession;
use vision_calibration_bench::solver::metrics::ModelParams;
use vision_calibration_bench::solver::scenes::{
    CameraKind, OutlierSpec, Problem, Scale, Scene, SceneData, SceneSpec,
};

/// Noise redraws per camera kind. A group's RMS z from `n` trials of `k`
/// independent parameters has a relative error of `1/sqrt(2nk)`. Every
/// group pools at least two cameras or three axes, so 200 trials resolve it
/// to 3.5 % or better and the ±0.12 band is at least 3.4 of them. With the
/// final stage holding the extrinsics, the extrinsics had no σ at all and
/// the pinhole hand-eye rotation read 1.5, the focal lengths 1.3.
const TRIALS: u64 = 200;
/// Allowed departure of a group's RMS z from 1.
const TOLERANCE: f64 = 0.12;
/// The groups every trial must state a σ for.
const GROUPS: [&str; 10] = [
    "extrinsic rotation",
    "extrinsic translation",
    "hand-eye rotation",
    "hand-eye translation",
    "target rotation",
    "target translation",
    "focal",
    "principal point",
    "k1, k2",
    "higher-order distortion",
];

fn spec(camera: CameraKind) -> SceneSpec {
    SceneSpec {
        problem: Problem::RigHandeye,
        camera,
        scale: Scale::Medium,
        noise_px: 0.5,
        outliers: OutlierSpec::None,
        loss: RobustLoss::None,
    }
}

/// One estimated parameter of a trial: its group, label, error against the
/// truth and stated σ.
struct Component {
    group: &'static str,
    label: String,
    error: f64,
    sigma: f64,
}

/// The group a covariance label belongs to, `None` for a label the gate
/// does not score.
fn group_of(label: &str) -> Option<&'static str> {
    let field = label.rsplit('.').next()?;
    let rotation = field.starts_with('r');
    Some(if label.contains("cam_se3_rig.") {
        if rotation {
            "extrinsic rotation"
        } else {
            "extrinsic translation"
        }
    } else if label.contains("_se3_rig.") {
        if rotation {
            "hand-eye rotation"
        } else {
            "hand-eye translation"
        }
    } else if label.contains("_se3_target.") {
        if rotation {
            "target rotation"
        } else {
            "target translation"
        }
    } else {
        match field {
            "fx" | "fy" => "focal",
            "cx" | "cy" => "principal point",
            "k1" | "k2" => "k1, k2",
            "k3" | "k4" | "p1" | "p2" => "higher-order distortion",
            _ => return None,
        }
    })
}

/// `Log(truth⁻¹ · estimate)`: the right perturbation of the covariance
/// labels, `[rx, ry, rz, tx, ty, tz]` (first order in the error).
fn pose_error(truth: &Iso3, estimate: &Iso3) -> [f64; 6] {
    let r: UnitQuaternion<f64> = truth.rotation.inverse() * estimate.rotation;
    let w = r.scaled_axis();
    let t = truth.rotation.inverse() * (estimate.translation.vector - truth.translation.vector);
    [w.x, w.y, w.z, t.x, t.y, t.z]
}

/// The labelled components of one trial's export against the truth.
fn components(truth: &ModelParams, export: &RigHandeyeExport) -> Vec<Component> {
    let cov = export
        .uncertainty
        .covariance()
        .expect("the hand-eye solve states a covariance");
    let mut out = Vec::new();
    let mut push = |label: String, error: f64| {
        if let (Some(group), Some(sigma)) = (group_of(&label), cov.std_dev(&label)) {
            out.push(Component {
                group,
                label,
                error,
                sigma,
            });
        }
    };
    let poses: Vec<(String, [f64; 6])> = (0..truth.cameras.len())
        .map(|c| {
            (
                format!("cam{c}.cam_se3_rig"),
                pose_error(&truth.cam_se3_rig[c], &export.cam_se3_rig[c]),
            )
        })
        .chain([
            (
                "gripper_se3_rig".to_string(),
                pose_error(
                    truth.handeye.as_ref().unwrap(),
                    export.handeye.handeye().pose(),
                ),
            ),
            (
                "base_se3_target".to_string(),
                pose_error(
                    truth.base_se3_target.as_ref().unwrap(),
                    export.handeye.target_pose(),
                ),
            ),
        ])
        .collect();
    for (prefix, error) in &poses {
        for (k, axis) in ["rx", "ry", "rz", "tx", "ty", "tz"].iter().enumerate() {
            push(format!("{prefix}.{axis}"), error[k]);
        }
    }
    for (c, (t, e)) in truth.cameras.iter().zip(&export.cameras).enumerate() {
        let intr = [
            ("fx", e.intrinsics.fx - t.intrinsics.fx),
            ("fy", e.intrinsics.fy - t.intrinsics.fy),
            ("cx", e.intrinsics.cx - t.intrinsics.cx),
            ("cy", e.intrinsics.cy - t.intrinsics.cy),
        ];
        let estimated = e.distortion.values();
        let dist = t
            .distortion
            .kind()
            .param_names()
            .iter()
            .zip(estimated.iter().zip(t.distortion.values()))
            .map(|(n, (e, t))| (*n, e - t));
        for (name, error) in intr.into_iter().chain(dist) {
            push(format!("cam{c}.{name}"), error);
        }
    }
    out
}

/// The components of `trials` noise redraws of `camera`'s scene, solved in
/// parallel; one list per trial, in trial order.
fn monte_carlo(camera: CameraKind, trials: u64) -> Vec<Vec<Component>> {
    let spec = spec(camera);
    let next = AtomicU64::new(0);
    let results: Mutex<Vec<(u64, Vec<Component>)>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let trial = next.fetch_add(1, Ordering::Relaxed);
                    if trial >= trials {
                        break;
                    }
                    let scene = Scene::build_with_noise_draw(&spec, 1 + trial).expect("scene");
                    let SceneData::RigHandeye { input, config } = scene.data else {
                        unreachable!("a rig hand-eye scene")
                    };
                    let mut session = CalibrationSession::<RigHandeyeProblem>::new();
                    session.set_config(config).unwrap();
                    session.set_input(input).unwrap();
                    run_calibration(&mut session).unwrap();
                    let export = session.export().unwrap();
                    let c = components(&scene.truth, &export);
                    results.lock().unwrap().push((trial, c));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(t, _)| *t);
    results.into_iter().map(|(_, c)| c).collect()
}

/// Per group: `(group, labels, RMS z about the truth, RMS z about the
/// Monte-Carlo mean)`, in first-seen order.
fn group_rms_z(trials: &[Vec<Component>]) -> Vec<(&'static str, usize, f64, f64)> {
    let labels: Vec<(&'static str, &str)> = trials[0]
        .iter()
        .map(|c| (c.group, c.label.as_str()))
        .collect();
    for t in trials {
        assert!(
            t.iter()
                .map(|c| c.label.as_str())
                .eq(labels.iter().map(|l| l.1)),
            "every trial states the same labels"
        );
    }
    let n = trials.len() as f64;
    let mean: Vec<f64> = (0..labels.len())
        .map(|i| trials.iter().map(|t| t[i].error).sum::<f64>() / n)
        .collect();
    let mut groups: Vec<&'static str> = Vec::new();
    for (g, _) in &labels {
        if !groups.contains(g) {
            groups.push(g);
        }
    }
    groups
        .into_iter()
        .map(|g| {
            let idx: Vec<usize> = (0..labels.len()).filter(|&i| labels[i].0 == g).collect();
            let (mut truth_sq, mut mean_sq, mut count) = (0.0, 0.0, 0.0);
            for t in trials {
                for &i in &idx {
                    truth_sq += (t[i].error / t[i].sigma).powi(2);
                    mean_sq += ((t[i].error - mean[i]) / t[i].sigma).powi(2);
                    count += 1.0;
                }
            }
            (
                g,
                idx.len(),
                (truth_sq / count).sqrt(),
                (mean_sq * n / (n - 1.0) / count).sqrt(),
            )
        })
        .collect()
}

fn check(camera: CameraKind) {
    let trials = monte_carlo(camera, TRIALS);
    let groups = group_rms_z(&trials);
    eprintln!("{camera}: {TRIALS} trials, RMS z (about the truth / about the mean)");
    for (group, k, truth, mean) in &groups {
        eprintln!("  {group:<24} {k:>2} labels  {truth:.3}  {mean:.3}");
    }
    for expected in GROUPS {
        assert!(
            groups.iter().any(|(g, ..)| *g == expected),
            "{camera}: no stated σ for the {expected} group"
        );
    }
    for (group, _, truth, _) in &groups {
        assert!(
            (truth - 1.0).abs() < TOLERANCE,
            "{camera} {group}: RMS z {truth:.3}"
        );
    }
}

#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn handeye_sigma_matches_monte_carlo_pinhole() {
    check(CameraKind::Pinhole);
}

#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn handeye_sigma_matches_monte_carlo_fisheye() {
    check(CameraKind::Fisheye);
}

/// Robot-pose error of the accuracy gate, per axis: 0.1° and 0.5 mm, the
/// upper end of an industrial arm's absolute accuracy.
const ROBOT_ROT_DEG: f64 = 0.1;
const ROBOT_TRANS_M: f64 = 0.5e-3;
/// Paired trials of the accuracy gate. Over 100 trials of this scene the
/// RMS error ratio (freed / held) of every group was 0.98–1.02 (pinhole)
/// and 1.00–1.01 (fisheye); 50 trials resolve it to about ±2 %.
const ACCURACY_TRIALS: u64 = 50;
/// Allowed growth of a group's RMS error when the extrinsics are freed.
const ACCURACY_TOLERANCE: f64 = 1.06;

/// A standard normal draw (Box-Muller).
fn gauss(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.random_range(f64::EPSILON..1.0);
    let u2: f64 = rng.random_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Parameter errors, each with its group.
type GroupErrors = Vec<(&'static str, f64)>;

/// Every estimated parameter's error against the truth, by group, whether
/// or not the covariance states it.
fn errors(truth: &ModelParams, export: &RigHandeyeExport) -> GroupErrors {
    let mut poses = vec![
        (
            ["hand-eye rotation", "hand-eye translation"],
            pose_error(
                truth.handeye.as_ref().unwrap(),
                export.handeye.handeye().pose(),
            ),
        ),
        (
            ["target rotation", "target translation"],
            pose_error(
                truth.base_se3_target.as_ref().unwrap(),
                export.handeye.target_pose(),
            ),
        ),
    ];
    for c in 1..truth.cameras.len() {
        poses.push((
            ["extrinsic rotation", "extrinsic translation"],
            pose_error(&truth.cam_se3_rig[c], &export.cam_se3_rig[c]),
        ));
    }
    let mut out = Vec::new();
    for ([rotation, translation], e) in poses {
        out.extend(e[..3].iter().map(|v| (rotation, *v)));
        out.extend(e[3..].iter().map(|v| (translation, *v)));
    }
    for (t, e) in truth.cameras.iter().zip(&export.cameras) {
        out.push(("focal", e.intrinsics.fx - t.intrinsics.fx));
        out.push(("focal", e.intrinsics.fy - t.intrinsics.fy));
        out.push(("principal point", e.intrinsics.cx - t.intrinsics.cx));
        out.push(("principal point", e.intrinsics.cy - t.intrinsics.cy));
    }
    out
}

/// Per group, the sum of squared errors against the truth with the
/// extrinsics held and freed, over `trials` redraws of the pixel noise and
/// of a robot-pose error.
fn paired_errors(camera: CameraKind, trials: u64) -> Vec<(&'static str, [f64; 2])> {
    let spec = spec(camera);
    let next = AtomicU64::new(0);
    let results: Mutex<Vec<[GroupErrors; 2]>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let trial = next.fetch_add(1, Ordering::Relaxed);
                    if trial >= trials {
                        break;
                    }
                    let scene = Scene::build_with_noise_draw(&spec, 1 + trial).expect("scene");
                    let SceneData::RigHandeye { mut input, config } = scene.data else {
                        unreachable!("a rig hand-eye scene")
                    };
                    // The pose the robot reports is the true one times an
                    // error in the gripper frame.
                    let mut rng = StdRng::seed_from_u64(0x5EED_0000 ^ trial);
                    for view in &mut input.views {
                        let mut draw = |scale: f64| {
                            Vector3::new(gauss(&mut rng), gauss(&mut rng), gauss(&mut rng)) * scale
                        };
                        let w = draw(ROBOT_ROT_DEG.to_radians());
                        let t = draw(ROBOT_TRANS_M);
                        view.meta.base_se3_gripper *= Iso3::from_parts(
                            Translation3::from(t),
                            UnitQuaternion::from_scaled_axis(w),
                        );
                    }
                    let pair = [false, true].map(|refine| {
                        let mut config = config.clone();
                        config.handeye_optimize.refine_cam_se3_rig = refine;
                        let mut session = CalibrationSession::<RigHandeyeProblem>::new();
                        session.set_config(config).unwrap();
                        session.set_input(input.clone()).unwrap();
                        run_calibration(&mut session).unwrap();
                        errors(&scene.truth, &session.export().unwrap())
                    });
                    results.lock().unwrap().push(pair);
                }
            });
        }
    });
    let mut groups: Vec<(&'static str, [f64; 2])> = Vec::new();
    for pair in results.into_inner().unwrap() {
        for (k, errors) in pair.iter().enumerate() {
            for &(group, e) in errors {
                let at = groups
                    .iter()
                    .position(|(g, _)| *g == group)
                    .unwrap_or_else(|| {
                        groups.push((group, [0.0; 2]));
                        groups.len() - 1
                    });
                groups[at].1[k] += e * e;
            }
        }
    }
    groups
}

#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn freed_extrinsics_are_as_accurate_under_robot_error() {
    let groups = paired_errors(CameraKind::Pinhole, ACCURACY_TRIALS);
    eprintln!(
        "pinhole, robot error {ROBOT_ROT_DEG}° / {} mm per axis, {ACCURACY_TRIALS} trials: \
         RMS error freed / held",
        ROBOT_TRANS_M * 1e3
    );
    for (group, [held, freed]) in &groups {
        let ratio = (freed / held).sqrt();
        eprintln!("  {group:<24} {ratio:.3}");
        assert!(
            ratio < ACCURACY_TOLERANCE,
            "{group}: freeing the extrinsics grows the RMS error {ratio:.3}x"
        );
    }
}
