//! The view scatter per group of parameters, and the covariance scaled by
//! it, on synthetic truth and on the public sets.
//!
//! One view-scatter factor for every parameter takes them to scatter alike.
//! Where a view's corners share an error that the camera model absorbs, they
//! do not: the cameras' parameters scatter tens of times more than the
//! residual noise predicts, the hand-eye a few times, and only because its
//! error follows the cameras'. The single factor then understates the
//! cameras' σ and overstates the hand-eye's.
//! `ParameterCovariance::scaled_by_group` states both closer to the truth,
//! with the joint covariance honest.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use vision_calibration::core::{
    CorrespondenceView, Iso3, ParameterCovariance, ParameterGroup, Pt2, Uncertainty,
};
use vision_calibration::optim::RobustLoss;
use vision_calibration::session::CalibrationSession;
use vision_calibration::single_cam_handeye::{
    SingleCamHandeyeExport, SingleCamHandeyeProblem, run_calibration,
};
use vision_calibration_bench::solver::scenes::{
    CameraKind, OutlierSpec, Problem, Scale, Scene, SceneData, SceneSpec,
};
use vision_calibration_bench::suite::observations::{ObservationSet, ProblemInput};

/// Monte-Carlo trials per scene. A group's mean `z²` over its 8 or 12
/// parameters has a relative error of 5 % or less from 200.
const TRIALS: u64 = 200;

/// The labels of a pose's tangent coordinates.
const AXES: [&str; 6] = ["rx", "ry", "rz", "tx", "ty", "tz"];

/// Deterministic splitmix64 generator.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal (Box–Muller).
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().max(1e-300).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// The error each view adds to its noise of 0.1 px per axis.
#[derive(Clone, Copy)]
enum ViewError {
    /// A robot-pose error of 0.03° and 0.2 mm per axis, which the solve's
    /// estimated prior models.
    Robot,
    /// A smooth field over the image: quadratic and cubic terms per axis,
    /// each of σ 0.3 px at the image's half width.
    Field,
}

/// `exp(d)` with `d = [rotation, translation]`, first order.
fn small_pose(d: &[f64; 6]) -> Iso3 {
    Iso3::from_parts(
        nalgebra::Translation3::new(d[3], d[4], d[5]),
        nalgebra::UnitQuaternion::from_scaled_axis(nalgebra::Vector3::new(d[0], d[1], d[2])),
    )
}

/// `Log(truth⁻¹ · estimate)`, `[rx, ry, rz, tx, ty, tz]`.
fn pose_error(truth: &Iso3, estimate: &Iso3) -> [f64; 6] {
    let w = (truth.rotation.inverse() * estimate.rotation).scaled_axis();
    let t = truth.rotation.inverse() * (estimate.translation.vector - truth.translation.vector);
    [w.x, w.y, w.z, t.x, t.y, t.z]
}

/// Adds the smooth field of a view drawn from `rng` to its pixels.
fn add_field(view: &mut CorrespondenceView, center: [f64; 2], rng: &mut Rng) {
    let c: Vec<f64> = (0..14).map(|_| 0.3 * rng.normal()).collect();
    for p in &mut view.points_2d {
        let (x, y) = (p.x - center[0], p.y - center[1]);
        let (x, y) = (x / center[0], y / center[0]);
        let basis = [
            x * x,
            x * y,
            y * y,
            x * x * x,
            x * x * y,
            x * y * y,
            y * y * y,
        ];
        let along = |c: &[f64]| basis.iter().zip(c).map(|(b, c)| b * c).sum::<f64>();
        *p = Pt2::new(p.x + along(&c[..7]), p.y + along(&c[7..]));
    }
}

/// One trial: the export and the error of each of its covariance's
/// parameters against the truth.
fn trial(error: ViewError, trial: u64) -> (ParameterCovariance, DVector<f64>) {
    let spec = SceneSpec {
        problem: Problem::SingleCamHandeye,
        camera: CameraKind::Pinhole,
        scale: Scale::Medium,
        noise_px: 0.1,
        outliers: OutlierSpec::None,
        loss: RobustLoss::None,
    };
    let scene = Scene::build_with_noise_draw(&spec, 1 + trial).unwrap();
    let SceneData::SingleCamHandeye { mut input, config } = scene.data else {
        unreachable!("a single-camera hand-eye scene")
    };
    let truth = &scene.truth;
    let k = truth.cameras[0].intrinsics;
    let mut rng = Rng(77_000 + trial);
    for view in &mut input.views {
        match error {
            ViewError::Robot => {
                let mut d = [0.0; 6];
                for (i, x) in d.iter_mut().enumerate() {
                    let sigma = if i < 3 { 0.03_f64.to_radians() } else { 0.2e-3 };
                    *x = sigma * rng.normal();
                }
                view.meta.base_se3_gripper *= small_pose(&d);
            }
            ViewError::Field => add_field(&mut view.obs, [k.cx, k.cy], &mut rng),
        }
    }
    let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(input).unwrap();
    run_calibration(&mut session).unwrap();
    let export: SingleCamHandeyeExport = session.export().unwrap();
    let covariance = export.uncertainty.covariance().unwrap().clone();

    let e = &export.camera;
    let hand_eye = pose_error(
        truth.handeye.as_ref().unwrap(),
        export.handeye.handeye().pose(),
    );
    let target = pose_error(
        truth.base_se3_target.as_ref().unwrap(),
        export.handeye.target_pose(),
    );
    let names = truth.cameras[0].distortion.kind().param_names();
    let errors = covariance.labels.iter().map(|label| {
        if let Some((pose, axis)) = label.split_once('.') {
            let axis = AXES.iter().position(|a| *a == axis).unwrap();
            return if pose == "gripper_se3_cam" {
                hand_eye[axis]
            } else {
                target[axis]
            };
        }
        match label.as_str() {
            "fx" => e.intrinsics.fx - k.fx,
            "fy" => e.intrinsics.fy - k.fy,
            "cx" => e.intrinsics.cx - k.cx,
            "cy" => e.intrinsics.cy - k.cy,
            name => {
                let i = names.iter().position(|n| *n == name).unwrap();
                e.distortion.values()[i] - truth.cameras[0].distortion.values()[i]
            }
        }
    });
    let errors = DVector::from_iterator(covariance.labels.len(), errors);
    (covariance, errors)
}

/// `eᵀ Σ⁻¹ e` per parameter over the parameters `at`.
fn nees(covariance: &ParameterCovariance, errors: &DVector<f64>, at: &[usize]) -> f64 {
    let n = at.len();
    let sigma = DMatrix::from_fn(n, n, |a, b| covariance.covariance[at[a]][at[b]]);
    let e = DVector::from_fn(n, |a, _| errors[at[a]]);
    e.dot(&sigma.cholesky().unwrap().solve(&e)) / n as f64
}

/// Mean NEES per parameter, `[cameras, hand-eye, all]`, as stated and
/// scaled by group, and the share of trials in which a group scatters
/// significantly beyond the groups before it.
fn honesty(error: ViewError) -> ([f64; 3], [f64; 3], [f64; 2]) {
    let trials: Vec<_> = (0..TRIALS)
        .into_par_iter()
        .map(|t| {
            let (stated, errors) = trial(error, t);
            let scaled = stated.scaled_by_group().expect("two groups");
            let groups = &stated.view_scatter_groups;
            assert_eq!(groups[0].group, ParameterGroup::Camera);
            assert_eq!(groups[1].group, ParameterGroup::HandEye);
            let mut sets: Vec<Vec<usize>> = groups
                .iter()
                .map(|g| g.labels.iter().map(|l| stated.index(l).unwrap()).collect())
                .collect();
            sets.push((0..errors.len()).collect());
            let score = |c: &ParameterCovariance| [0, 1, 2].map(|i| nees(c, &errors, &sets[i]));
            let added = [0, 1].map(|i| f64::from(u8::from(groups[i].added.is_some())));
            (score(&stated), score(&scaled), added)
        })
        .collect();
    let n = trials.len() as f64;
    let mean = |f: &dyn Fn(usize) -> f64| (0..trials.len()).map(f).sum::<f64>() / n;
    (
        [0, 1, 2].map(|i| mean(&|t| trials[t].0[i])),
        [0, 1, 2].map(|i| mean(&|t| trials[t].1[i])),
        [0, 1].map(|i| mean(&|t| trials[t].2[i])),
    )
}

/// Robot-pose errors are in the noise model: no group scatters beyond it but
/// for the test's own 2.5 %, and both covariances are honest.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn modelled_errors_leave_the_groups_unscaled() {
    let (stated, scaled, added) = honesty(ViewError::Robot);
    eprintln!("robot: NEES stated {stated:.2?}, by group {scaled:.2?}, scaled in {added:.3?}");
    for share in added {
        assert!(share <= 0.06, "a group scaled in {share} of the trials");
    }
    for (stated, scaled) in stated.iter().zip(scaled) {
        assert!((0.85..=1.2).contains(&scaled), "NEES {scaled}");
        assert!((scaled - stated).abs() <= 0.05, "{scaled} for {stated}");
    }
}

/// Errors shared by a view's corners go into the camera: the single factor
/// is short for the camera and too large for the hand-eye; scaling by group
/// is honest for the camera and for all parameters jointly, and closer for
/// the hand-eye, which scatters no more than its regression on the camera.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn scaling_by_group_is_honest_when_the_camera_absorbs_the_errors() {
    let (stated, scaled, added) = honesty(ViewError::Field);
    eprintln!("field: NEES stated {stated:.2?}, by group {scaled:.2?}, scaled in {added:.3?}");
    assert!(added[0] > 0.99 && added[1] < 0.06, "scaled in {added:?}");
    assert!(stated[0] > 1.8, "one factor, camera: {}", stated[0]);
    assert!(stated[1] < 0.4, "one factor, hand-eye: {}", stated[1]);
    assert!((0.8..=1.2).contains(&scaled[0]), "camera: {}", scaled[0]);
    assert!((0.4..=1.2).contains(&scaled[1]), "hand-eye: {}", scaled[1]);
    assert!((0.8..=1.2).contains(&scaled[2]), "all: {}", scaled[2]);
}

/// A public set's stored observations.
fn observations(id: &str) -> ProblemInput {
    let path = format!(
        "{}/../../regression/observations/{id}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let set: ObservationSet =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    set.input
}

/// The covariance of a calibration export.
fn covariance_of(export: &serde_json::Value) -> ParameterCovariance {
    let uncertainty: Uncertainty = serde_json::from_value(export["uncertainty"].clone()).unwrap();
    uncertainty.covariance().unwrap().clone()
}

/// The parameters named `labels` of a hand-eye export: each as a value, or
/// as the pose it is a tangent coordinate of.
fn difference(a: &serde_json::Value, b: &serde_json::Value, labels: &[String]) -> DVector<f64> {
    let error = |label: &String| {
        let (camera, name) = match label.strip_prefix("cam").and_then(|l| l.split_once('.')) {
            Some((i, name)) if i.parse::<usize>().is_ok() => (i.parse().unwrap(), name),
            _ => (0, label.as_str()),
        };
        let part = |e: &serde_json::Value| match name.split_once('.') {
            Some(("cam_se3_rig", _)) => e["cam_se3_rig"][camera].clone(),
            Some((pose, _)) => e["handeye"][pose].clone(),
            None => {
                let c = e.get("cameras").map_or(&e["camera"], |c| &c[camera]);
                let intrinsic = c["intrinsics"].get(name);
                intrinsic.unwrap_or(&c["distortion"][name]).clone()
            }
        };
        match name.split_once('.') {
            Some((_, axis)) => {
                let pose = |e| serde_json::from_value::<Iso3>(part(e)).unwrap();
                let axis = AXES.iter().position(|x| *x == axis).unwrap();
                pose_error(&pose(a), &pose(b))[axis]
            }
            None => part(b).as_f64().unwrap() - part(a).as_f64().unwrap(),
        }
    };
    DVector::from_iterator(labels.len(), labels.iter().map(error))
}

/// Calibrations of disjoint random halves of a set's views against the sum
/// of their covariances: per group, then jointly, the mean NEES per
/// parameter as stated and scaled by group; and per parameter the mean `z²`.
fn split_halves(id: &str, splits: u64) -> (Vec<[f64; 2]>, Vec<(String, [f64; 2])>) {
    let input = observations(id);
    let solve = |keep: &[bool]| {
        let mut half = input.clone();
        let mut at = keep.iter();
        match &mut half {
            ProblemInput::RigHandeye(d) => d.views.retain(|_| *at.next().unwrap()),
            ProblemInput::SingleCamHandeye(d) => d.views.retain(|_| *at.next().unwrap()),
            _ => unreachable!("a hand-eye set"),
        }
        let export = half.calibrate(None, None).unwrap();
        let covariance = covariance_of(&export);
        (export, covariance)
    };
    let views = match &input {
        ProblemInput::RigHandeye(d) => d.views.len(),
        ProblemInput::SingleCamHandeye(d) => d.views.len(),
        _ => unreachable!("a hand-eye set"),
    };
    let per_split: Vec<_> = (0..splits)
        .into_par_iter()
        .map(|split| {
            let mut rng = Rng(553 + split);
            let mut order: Vec<(f64, usize)> = (0..views).map(|v| (rng.uniform(), v)).collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut keep = vec![false; views];
            order[..views / 2].iter().for_each(|&(_, v)| keep[v] = true);
            let (a, ca) = solve(&keep);
            let rest: Vec<bool> = keep.iter().map(|k| !k).collect();
            let (b, cb) = solve(&rest);
            assert_eq!(ca.labels, cb.labels);
            let d = difference(&a, &b, &ca.labels);
            let mut sets: Vec<Vec<usize>> = ca
                .view_scatter_groups
                .iter()
                .map(|g| g.labels.iter().map(|l| ca.index(l).unwrap()).collect())
                .collect();
            sets.push((0..d.len()).collect());
            let scaled = [&ca, &cb].map(|c| c.scaled_by_group().unwrap());
            let sums = [[&ca, &cb], [&scaled[0], &scaled[1]]].map(|[a, b]| {
                let mut sum = a.clone();
                for (row, other) in sum.covariance.iter_mut().zip(&b.covariance) {
                    row.iter_mut().zip(other).for_each(|(x, y)| *x += y);
                }
                sum
            });
            let by_group: Vec<[f64; 2]> = sets
                .iter()
                .map(|at| sums.each_ref().map(|s| nees(s, &d, at)))
                .collect();
            let by_label: Vec<[f64; 2]> = (0..d.len())
                .map(|i| sums.each_ref().map(|s| d[i] * d[i] / s.covariance[i][i]))
                .collect();
            (ca.labels.clone(), by_group, by_label)
        })
        .collect();
    let mean = |f: &dyn Fn(usize) -> [f64; 2]| {
        [0, 1].map(|c| (0..per_split.len()).map(|s| f(s)[c]).sum::<f64>() / splits as f64)
    };
    let groups = (0..per_split[0].1.len()).map(|g| mean(&|s| per_split[s].1[g]));
    let labels = per_split[0].0.iter().enumerate();
    (
        groups.collect(),
        labels
            .map(|(i, l)| (l.clone(), mean(&|s| per_split[s].2[i])))
            .collect(),
    )
}

/// Calibrations of disjoint halves of `ds8` and of `kuka_1` differ by no
/// more than the covariance scaled by group says, group by group and
/// jointly; the single factor overstates the `ds8` hand-eye's variance
/// several times.
#[test]
#[ignore = "calibrates 84 halves of real sets; run in release with --ignored"]
fn disjoint_halves_agree_with_the_covariance_scaled_by_group() {
    for id in ["ds8", "kuka_1"] {
        let (groups, labels) = split_halves(id, 21);
        eprintln!("{id}: NEES per group and jointly, [stated, by group]: {groups:.2?}");
        for (label, z2) in labels.iter().filter(|(l, _)| l.contains("_se3_")) {
            eprintln!("  {label}: z² {z2:.2?}");
        }
        for [_, scaled] in &groups {
            assert!((0.25..=1.5).contains(scaled), "{id}: {scaled}");
        }
        if id == "ds8" {
            assert!(groups[2][0] < 0.2, "hand-eye, stated: {}", groups[2][0]);
            assert!(groups[2][1] > 2.0 * groups[2][0], "{:?}", groups[2]);
        }
    }
}

/// The covariance of a public set's calibration.
fn public_set(id: &str) -> ParameterCovariance {
    covariance_of(&observations(id).calibrate(None, None).unwrap())
}

/// On `ds8` the rig's extrinsics and the cameras scatter most, and the
/// hand-eye only through them; on `kuka_1` the hand-eye adds scatter of its
/// own. Where every group is significant, the `added` ratios average, over
/// the parameters, to the single factor.
#[test]
#[ignore = "calibrates two real sets; run in release with --ignored"]
fn public_sets_scatter_by_group() {
    let close = |got: Option<f64>, want: f64| {
        let got = got.expect("significant");
        assert!((got / want - 1.0).abs() < 0.02, "{got} against {want}");
    };
    let ds8 = public_set("ds8");
    let [camera, rig, hand_eye] = ds8.view_scatter_groups.as_slice() else {
        panic!("three groups: {:?}", ds8.view_scatter_groups);
    };
    close(ds8.view_scatter, 52.98);
    close(camera.total, 48.03);
    close(rig.total, 90.65);
    close(rig.added, 115.09);
    close(hand_eye.total, 7.48);
    assert_eq!(hand_eye.added, None);
    // σ of the hand-eye translation, metres: 4.0–5.6 mm without scatter.
    let scaled = ds8.scaled_by_group().unwrap();
    for axis in ["tx", "ty", "tz"] {
        let label = format!("gripper_se3_rig.{axis}");
        let ratio = ds8.std_dev(&label).unwrap() / scaled.std_dev(&label).unwrap();
        eprintln!(
            "{label}: {:.1} mm, by group {:.1} mm",
            1e3 * ds8.std_dev(&label).unwrap(),
            1e3 * scaled.std_dev(&label).unwrap()
        );
        assert!(ratio > 1.2, "{label}: {ratio}");
    }

    let kuka = public_set("kuka_1");
    let [camera, hand_eye] = kuka.view_scatter_groups.as_slice() else {
        panic!("two groups: {:?}", kuka.view_scatter_groups);
    };
    close(camera.total, 5.36);
    assert_eq!(camera.total, camera.added, "nothing comes before it");
    close(hand_eye.total, 2.20);
    close(hand_eye.added, 1.73);
    let mean = (8.0 * camera.added.unwrap() + 12.0 * hand_eye.added.unwrap()) / 20.0;
    assert!((mean / kuka.view_scatter.unwrap() - 1.0).abs() < 1e-6);
}
