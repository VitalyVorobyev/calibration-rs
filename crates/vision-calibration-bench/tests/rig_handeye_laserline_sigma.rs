//! The stated σ of the joint rig hand-eye laser calibration matches its
//! Monte-Carlo scatter, with the default configuration.
//!
//! Each trial solves the regression suite's synthetic two-camera rig on a
//! robot (`rig_handeye_laserline/<camera>/medium/n0.5/clean`: 20 stations,
//! uniform pixel noise of σ 0.5 px, a laser plane per camera) with its pixel
//! noise redrawn, through the whole public workflow: the rig hand-eye warm
//! start, the laser-plane warm start and the joint solve. Every estimated
//! parameter's error against the truth, in the units and tangent of its
//! covariance label, is divided by its stated σ; per group of parameters
//! (focal lengths, principal points, distortion, the extrinsic of the
//! second camera, the hand-eye, the board's base pose, the plane normals and
//! offsets) the RMS of that ratio is about 1 when the stated σ is honest.
//!
//! The joint solve's covariance is conditional on what it holds. A term
//! the warm start estimated and the joint stage held keeps the warm start's
//! noisy value, and the stated σ of everything correlated with it falls
//! short: this is the gate that the joint stage's default holds nothing the
//! warm start estimated.

use nalgebra::{UnitQuaternion, Vector3};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use vision_calibration::core::{Iso3, LaserPlane};
use vision_calibration::optim::RobustLoss;
use vision_calibration::rig_handeye_laserline::{
    RigHandeyeLaserlineExport, RigHandeyeLaserlineProblem, run_calibration,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration_bench::solver::metrics::ModelParams;
use vision_calibration_bench::solver::scenes::{
    CameraKind, OutlierSpec, Problem, Scale, Scene, SceneData, SceneSpec,
};

/// Noise redraws per camera kind. A group's RMS z from `n` trials of `k`
/// independent parameters has a relative error of `1/sqrt(2nk)`. Every
/// group pools at least two cameras or three axes, so 200 trials resolve it
/// to 3.5 % or better and the ±0.12 band is at least 3.4 of them. The
/// default joint stage before it refined the warm start's distortion terms
/// read 2.2 (pinhole principal points, rotations, plane normals) and 14.8
/// (fisheye `k1`, `k2`).
const TRIALS: u64 = 200;
/// Allowed departure of a group's RMS z from 1.
const TOLERANCE: f64 = 0.12;

fn spec(camera: CameraKind) -> SceneSpec {
    SceneSpec {
        problem: Problem::RigHandeyeLaserline,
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
    group: String,
    label: String,
    error: f64,
    sigma: f64,
}

/// The group a covariance label belongs to, `None` for a label the gate
/// does not score.
fn group_of(label: &str) -> Option<&'static str> {
    let field = label.rsplit('.').next()?;
    Some(if label.contains("cam_se3_rig.") {
        if field.starts_with('r') {
            "extrinsic rotation"
        } else {
            "extrinsic translation"
        }
    } else if label.contains("_se3_rig.") || label.contains("rig_se3_base.") {
        if field.starts_with('r') {
            "hand-eye rotation"
        } else {
            "hand-eye translation"
        }
    } else if label.contains("_se3_target.") {
        if field.starts_with('r') {
            "target rotation"
        } else {
            "target translation"
        }
    } else if label.contains(".plane.") {
        if field == "d" {
            "plane d"
        } else {
            "plane normal"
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

/// The plane error, sign-aligned with the truth: the normal's change and
/// the offset's.
fn plane_error(truth: &LaserPlane, estimate: &LaserPlane) -> (Vector3<f64>, f64) {
    let s = if truth.normal().dot(&estimate.normal()) < 0.0 {
        -1.0
    } else {
        1.0
    };
    (
        s * estimate.normal().into_inner() - truth.normal().into_inner(),
        s * estimate.distance() - truth.distance(),
    )
}

/// The labelled components of one trial's export against the truth.
fn components(truth: &ModelParams, export: &RigHandeyeLaserlineExport) -> Vec<Component> {
    let cov = export
        .uncertainty
        .covariance()
        .expect("the joint solve states a covariance");
    let entry = |i: usize, j: usize| cov.covariance[i][j];
    let mut out = Vec::new();
    let mut push = |label: &str, error: f64, sigma: f64| {
        if let Some(group) = group_of(label) {
            out.push(Component {
                group: group.to_string(),
                label: label.to_string(),
                error,
                sigma,
            });
        }
    };
    let he = export.handeye.handeye();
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
                pose_error(truth.handeye.as_ref().unwrap(), he.pose()),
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
            let label = format!("{prefix}.{axis}");
            if let Some(sigma) = cov.std_dev(&label) {
                push(&label, error[k], sigma);
            }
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
            let label = format!("cam{c}.{name}");
            if let Some(sigma) = cov.std_dev(&label) {
                push(&label, error, sigma);
            }
        }
        // The normal has two degrees of freedom: score its error along two
        // directions orthogonal to the true normal.
        let (dn, dd) = plane_error(&truth.planes_cam[c], &export.laser_planes_cam[c]);
        let at: Option<Vec<usize>> = ["nx", "ny", "nz"]
            .iter()
            .map(|a| cov.index(&format!("cam{c}.plane.{a}")))
            .collect();
        if let Some(at) = at {
            let n = truth.planes_cam[c].normal().into_inner();
            let u1 = n
                .cross(&Vector3::x())
                .try_normalize(1e-6)
                .unwrap_or_else(|| n.cross(&Vector3::y()).normalize());
            let u2 = n.cross(&u1);
            for (k, u) in [u1, u2].iter().enumerate() {
                let var: f64 = (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| u[i] * u[j] * entry(at[i], at[j]))
                    .sum();
                push(&format!("cam{c}.plane.u{k}"), u.dot(&dn), var.sqrt());
            }
            let label = format!("cam{c}.plane.d");
            push(&label, dd, cov.std_dev(&label).unwrap());
        }
    }
    out
}

/// The components of `trials` noise redraws of `camera`'s scene, solved in
/// parallel; one list per trial, in trial order.
///
/// The trials keep every core busy, so each solves on a one-thread rayon
/// pool: the solver's own parallel loops would only add idle spinning and
/// oversubscription. A solve's result does not depend on its pool.
fn monte_carlo(camera: CameraKind, trials: u64) -> Vec<Vec<Component>> {
    let spec = spec(camera);
    let next = AtomicU64::new(0);
    let results: Mutex<Vec<(u64, Vec<Component>)>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("a one-thread pool");
                loop {
                    let trial = next.fetch_add(1, Ordering::Relaxed);
                    if trial >= trials {
                        break;
                    }
                    let scene = Scene::build_with_noise_draw(&spec, 1 + trial).expect("scene");
                    let SceneData::RigHandeyeLaserline { input, config } = scene.data else {
                        unreachable!("a rig hand-eye laserline scene")
                    };
                    let mut session = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
                    session.set_config(config).unwrap();
                    session.set_input(input).unwrap();
                    pool.install(|| run_calibration(&mut session)).unwrap();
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
fn group_rms_z(trials: &[Vec<Component>]) -> Vec<(String, usize, f64, f64)> {
    let labels: Vec<(String, String)> = trials[0]
        .iter()
        .map(|c| (c.group.clone(), c.label.clone()))
        .collect();
    for t in trials {
        assert_eq!(t.len(), labels.len(), "every trial states the same labels");
    }
    let n = trials.len() as f64;
    let mean: Vec<f64> = (0..labels.len())
        .map(|i| trials.iter().map(|t| t[i].error).sum::<f64>() / n)
        .collect();
    let mut groups: Vec<String> = Vec::new();
    for (g, _) in &labels {
        if !groups.contains(g) {
            groups.push(g.clone());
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
    for (group, _, truth, _) in &groups {
        assert!(
            (truth - 1.0).abs() < TOLERANCE,
            "{camera} {group}: RMS z {truth:.3}"
        );
    }
}

#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn joint_sigma_matches_monte_carlo_pinhole() {
    check(CameraKind::Pinhole);
}

#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn joint_sigma_matches_monte_carlo_fisheye() {
    check(CameraKind::Fisheye);
}
