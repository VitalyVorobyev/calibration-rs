//! The library run as WebAssembly (`wasm32-unknown-unknown`), under Node:
//!
//! ```text
//! wasm-pack test --node --release crates/vision-calibration-bench --test wasm
//! ```
//!
//! Building for the target says nothing about what panics on it: the clock,
//! threads, entropy and files are the host's. So each workflow is run, on
//! the solver benchmark's scenes, and what the target cannot do is checked
//! to be an error.

#![cfg(all(target_family = "wasm", target_os = "unknown"))]

use serde_json::Value;
use vision_calibration::analysis::{ReportOptions, html_report};
use vision_calibration::common::calibrated_cameras;
use vision_calibration::control::RunControl;
use vision_calibration::core::{Iso3, Mat3, PointCovariance, Pt2, Pt3};
use vision_calibration::detect::{
    CharucoConfig, ChessboardConfig, DetectorConfig, GrayImageView, PuzzleboardConfig,
    RinggridConfig,
};
use vision_calibration::mvg::RansacOptions;
use vision_calibration::mvg::bundle_adjust::{BundleAdjustOptions, Scale, bundle_adjust};
use vision_calibration::mvg::pose::{PoseObservation, PoseOptions, estimate_pose};
use vision_calibration::mvg::refine::refine_homography;
use vision_calibration::mvg::robust::estimate_essential;
use vision_calibration::mvg::triangulation::{RigObservation, triangulate};
use vision_calibration::mvg::types::{Captures, PixelMatch};
use vision_calibration::nalgebra::{DVector, RealField, Vector3};
use vision_calibration::optim::problem::{
    Manifold, Noise, Problem, Residual, SolveOptions, Use, solve,
};
use vision_calibration::optim::{RobustLoss, SolverBackend};
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsConfig, PlanarIntrinsicsProblem};
use vision_calibration::project::{Project, ProjectError};
use vision_calibration::session::CalibrationSession;
use vision_calibration_bench::suite::synthetic::synthesize;
use vision_calibration_bench::suite::{
    ObservationSet, ReferenceResult, TRUTH_SIGMA, parameter_changes, truth_errors,
};
use wasm_bindgen_test::wasm_bindgen_test;

/// Both run here; factrs is the default.
const BACKENDS: [SolverBackend; 2] = [SolverBackend::Factrs, SolverBackend::TinySolver];

/// The small pinhole scene of `problem`, calibrated with its default config
/// on `backend`: the covariance is there and every parameter is within
/// [`TRUTH_SIGMA`] of the truth. Returns the export.
fn calibrate(problem: &str, backend: SolverBackend) -> Value {
    let (set, truth) = synthesize(&format!("{problem}/pinhole/small/n0.5/clean")).unwrap();
    let export = set
        .input
        .calibrate(None, Some(backend))
        .unwrap_or_else(|e| panic!("{problem} on {backend:?}: {e:#}"));
    let errors = truth_errors(&export, &truth).unwrap();
    assert!(
        !errors.is_empty(),
        "{problem}: no covariance on {backend:?}"
    );
    for e in &errors {
        assert!(
            e.z().abs() < TRUTH_SIGMA,
            "{problem} on {backend:?}: {} is {:.2} sigma off the truth",
            e.label,
            e.z()
        );
    }
    export
}

#[wasm_bindgen_test]
fn single_camera_workflows_calibrate() {
    for problem in [
        "planar_intrinsics",
        "single_cam_handeye",
        "laserline_device",
    ] {
        for backend in BACKENDS {
            calibrate(problem, backend);
        }
    }
}

#[wasm_bindgen_test]
fn rig_workflows_calibrate() {
    for problem in [
        "rig_extrinsics",
        "rig_handeye",
        "rig_laserline_device",
        "rig_handeye_laserline",
    ] {
        for backend in BACKENDS {
            calibrate(problem, backend);
        }
    }
}

/// The regression suite's planar entry against its stored result, which
/// `TinySolver` produced on a native machine: both backends reach the same
/// minimum and the same uncertainty, the second-order prediction included.
#[wasm_bindgen_test]
fn planar_intrinsics_reach_the_native_reference() {
    let set: ObservationSet = serde_json::from_str(include_str!(
        "../../../regression/observations/synth_planar.json"
    ))
    .unwrap();
    let reference: ReferenceResult = serde_json::from_str(include_str!(
        "../../../regression/results/synth_planar/calibration-rs.json"
    ))
    .unwrap();
    for backend in BACKENDS {
        let export = set.input.calibrate(None, Some(backend)).unwrap();
        let changes = parameter_changes(&reference.export, &export).unwrap();
        assert!(!changes.is_empty());
        for c in &changes {
            // Each solve stops within 0.01 sigma of the minimum.
            assert!(
                c.z().abs() < 0.02,
                "{} on {backend:?}: {:.4} sigma",
                c.label,
                c.z()
            );
        }
        let (native, wasm) = (
            reference.export.pointer("/uncertainty").unwrap(),
            export.pointer("/uncertainty").unwrap(),
        );
        assert_close("uncertainty", native, wasm);
    }
}

/// Every number of `a` is that of `b` to 0.1 % of the larger, and all else
/// is equal. A covariance entry near zero is a difference of larger ones, so
/// it is compared in units of its row's and column's scale.
fn assert_close(path: &str, a: &Value, b: &Value) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            assert!(x.keys().eq(y.keys()), "{path}: the keys differ");
            for (key, value) in x {
                let at = format!("{path}/{key}");
                match (key.as_str(), matrix(value), matrix(&y[key])) {
                    ("covariance", Some(p), Some(q)) => {
                        for (i, row) in p.iter().enumerate() {
                            for (j, v) in row.iter().enumerate() {
                                let scale = (p[i][i] * p[j][j]).sqrt();
                                let change = (v - q[i][j]).abs() / scale;
                                assert!(change < 1e-3, "{at}[{i}][{j}]: {change:.2e}");
                            }
                        }
                    }
                    _ => assert_close(&at, value, &y[key]),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{path}: the lengths differ");
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                assert_close(&format!("{path}/{i}"), p, q);
            }
        }
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!(
                (x - y).abs() <= 1e-3 * x.abs().max(y.abs()),
                "{path}: {x} natively, {y} here"
            );
        }
        _ => assert_eq!(a, b, "{path}"),
    }
}

fn matrix(value: &Value) -> Option<Vec<Vec<f64>>> {
    serde_json::from_value(value.clone()).ok()
}

/// The default backend is factrs here, and a config that names the native
/// default, as one saved by a native build does, is taken.
#[wasm_bindgen_test]
fn the_default_is_factrs_and_the_native_default_is_accepted() {
    assert_eq!(SolverBackend::default(), SolverBackend::Factrs);
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    let mut config = PlanarIntrinsicsConfig::default();
    assert_eq!(config.solver.backend, SolverBackend::Factrs);
    config.solver.backend = SolverBackend::TinySolver;
    session.set_config(config).unwrap();
}

/// A residual from outside the library, here the distance to a known point,
/// solves on `TinySolver`; factrs refuses it, and no other backend replaces
/// it.
#[wasm_bindgen_test]
fn a_residual_of_the_users_own_solves() {
    struct Range {
        from: [f64; 3],
        measured: f64,
    }
    impl Residual for Range {
        fn dim(&self) -> usize {
            1
        }
        fn block_dims(&self) -> Vec<usize> {
            vec![3]
        }
        fn eval<T: RealField>(&self, blocks: &[DVector<T>]) -> DVector<T> {
            let lift = |v: f64| T::from_f64(v).unwrap();
            let d = Vector3::from_fn(|i, _| blocks[0][i].clone() - lift(self.from[i]));
            DVector::from_element(1, d.norm() - lift(self.measured))
        }
    }
    let truth = Vector3::new(0.3, -0.2, 0.9);
    let mut problem = Problem::new();
    let point = problem
        .add_block("point", &[0.2, 0.0, 0.7], Manifold::Euclidean)
        .unwrap();
    for from in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.1],
    ] {
        let measured = (truth - Vector3::from(from)).norm();
        problem
            .add_residual(
                Range { from, measured },
                &[point],
                RobustLoss::None,
                Noise::Stated(1e-3),
            )
            .unwrap();
    }
    let mut options = SolveOptions::default();
    let err = solve(&problem, &options).unwrap_err().to_string();
    assert!(err.contains("use the tiny-solver backend"), "{err}");
    options.backend = SolverBackend::TinySolver;
    let solution = solve(&problem, &options).unwrap();
    let found = Vector3::from_column_slice(solution.value(point).unwrap());
    assert!((found - truth).norm() < 1e-6, "{found}");
}

/// The host's clock stamps the session.
#[wasm_bindgen_test]
fn a_session_has_a_time() {
    let session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    // 2025-01-01.
    assert!(session.metadata().created_at > 1_735_689_600);
}

/// A calibrated rig triangulates with its covariance, places an object and
/// adjusts a bundle. What factrs cannot solve (a calibration as a prior, a
/// known distance, a relative pose, a homography) runs without a setting.
#[wasm_bindgen_test]
fn measurements_run() {
    let export = calibrate("rig_extrinsics", SolverBackend::default());
    let cameras = calibrated_cameras(&export.to_string()).unwrap();
    let rig = cameras.calibrated_rig().unwrap();
    let noise = PointCovariance::isotropic(0.3).unwrap();
    let point = Pt3::new(0.05, 0.03, 0.9);
    let pixel = |camera: usize, p: &Pt3| -> Pt2 {
        let model = rig.model(camera).unwrap();
        model
            .project_point(&(rig.cam_se3_rig()[camera] * p))
            .unwrap()
    };
    let track = (0..2)
        .map(|c| RigObservation::new(0, c, pixel(c, &point), noise))
        .collect();
    let control = RunControl::default();
    let found = triangulate(&rig, Captures::Rig, &[track], &control).unwrap();
    assert!((found.points[0].point - point).norm() < 1e-9);
    assert!(found.point_covariance(0).unwrap()[(2, 2)] > 0.0);

    let points: Vec<Pt3> = (0..12)
        .map(|i| {
            let a = f64::from(i);
            Pt3::new(0.2 * a.sin(), 0.15 * (1.7 * a).cos(), 0.8 + 0.03 * a)
        })
        .collect();
    let seen: Vec<PoseObservation> = points
        .iter()
        .flat_map(|p| (0..2).map(|c| PoseObservation::new(c, *p, pixel(c, p), noise)))
        .collect();
    let pose = estimate_pose(&rig, &seen, &PoseOptions::default()).unwrap();
    assert!(pose.rig_se3_object.translation.vector.norm() < 1e-6);

    // Two captures, the rig moved by 5 cm between them, from perturbed points.
    let captures = [Iso3::identity(), Iso3::translation(0.05, 0.0, 0.01)];
    let tracks: Vec<Vec<RigObservation>> = points
        .iter()
        .map(|p| {
            (0..4)
                .map(|i| {
                    let (capture, camera) = (i / 2, i % 2);
                    let at = pixel(camera, &(captures[capture] * p));
                    RigObservation::new(capture, camera, at, noise)
                })
                .collect()
        })
        .collect();
    let start: Vec<Pt3> = points
        .iter()
        .map(|p| p + Vector3::new(1e-3, -1e-3, 2e-3))
        .collect();
    let mut options = BundleAdjustOptions::new(Scale::Rig);
    let check = |options: &BundleAdjustOptions, what: &str| {
        let adjusted = bundle_adjust(&rig, &captures, &start, &tracks, options).unwrap();
        for (found, truth) in adjusted.points.iter().zip(&points) {
            assert!((found - truth).norm() < 1e-6, "{what}: {found} for {truth}");
        }
    };
    check(&options, "the rig's scale");
    options.calibration = Use::Prior;
    check(&options, "a prior on the calibration");
    let distance = Scale::Distance {
        points: [0, 5],
        distance: (points[0] - points[5]).norm(),
        sigma: 1e-4,
    };
    check(&BundleAdjustOptions::new(distance), "a known distance");

    let matches: Vec<PixelMatch> = points
        .iter()
        .map(|p| PixelMatch::new(pixel(0, p), noise, pixel(1, p), noise))
        .collect();
    let essential =
        estimate_essential(&rig, [0, 1], &matches, &RansacOptions::new(3.0), &control).unwrap();
    assert_eq!(essential.inliers.len(), matches.len());
    assert!(essential.inlier_rms < 1e-3, "{}", essential.inlier_rms);

    let h = Mat3::new(1.1, 0.02, 5.0, -0.03, 0.95, -8.0, 1e-5, 2e-5, 1.0);
    let from: Vec<Pt2> = points.iter().map(|p| pixel(0, p)).collect();
    let to: Vec<Pt2> = from
        .iter()
        .map(|p| Pt2::from_homogeneous(h * p.to_homogeneous()).unwrap())
        .collect();
    let mut start = h;
    start[(0, 2)] += 2.0;
    start[(1, 1)] += 0.01;
    let refined = refine_homography(&start, &from, &to).unwrap();
    assert!((refined - h).norm() < 1e-5, "{refined}");

    let sizes = [[1280, 960], [1280, 960]];
    let report = html_report(cameras.as_ref(), &sizes, &ReportOptions::default()).unwrap();
    assert!(report.contains("<html"));
}

/// The detectors read an image from memory: the chessboard's corners are
/// found, and the other three run on it.
#[wasm_bindgen_test]
fn detectors_run_on_an_image_in_memory() {
    const SQUARE: i64 = 40;
    let (width, height) = (480_i64, 400_i64);
    // 9 x 7 squares, turned by 0.1 rad, averaged over 4 x 4 samples a pixel.
    let (sin, cos) = 0.1_f64.sin_cos();
    let ink = |x: f64, y: f64| {
        let (dx, dy) = (x - 240.0, y - 200.0);
        let size = SQUARE as f64;
        let u = (cos * dx + sin * dy) / size + 4.5;
        let v = (-sin * dx + cos * dy) / size + 3.5;
        let inside = (0.0..9.0).contains(&u) && (0.0..7.0).contains(&v);
        inside && (u.floor() as i64 + v.floor() as i64) % 2 == 0
    };
    let pixels: Vec<u8> = (0..width * height)
        .map(|i| {
            let (x, y) = ((i % width) as f64, (i / width) as f64);
            let dark = (0..16)
                .filter(|s| {
                    let (a, b) = (f64::from(s % 4), f64::from(s / 4));
                    ink(x + (a - 1.5) / 4.0, y + (b - 1.5) / 4.0)
                })
                .count();
            (220 - 12 * dark) as u8
        })
        .collect();
    let image = GrayImageView::new(width as u32, height as u32, &pixels).unwrap();
    let corners = DetectorConfig::Chessboard(ChessboardConfig::new(6, 8, 0.03))
        .detect(image)
        .unwrap();
    assert_eq!(corners.len(), 48);
    for other in [
        DetectorConfig::Charuco(CharucoConfig::new(7, 9, 0.03, 0.02, "DICT_4X4_50")),
        DetectorConfig::Puzzleboard(PuzzleboardConfig::new(7, 9, 0.03)),
        DetectorConfig::Ringgrid(RinggridConfig::new(0.03, 7, 9, 0.01, 0.006, 0.002)),
    ] {
        let found = other.detect(image).unwrap();
        assert!(found.is_empty(), "{}: {found:?}", other.name());
    }
}

/// There is no filesystem: a project is an error, not a panic.
#[wasm_bindgen_test]
fn a_project_is_an_io_error() {
    let err = Project::open("/project").unwrap_err();
    assert!(matches!(err, ProjectError::Io { .. }), "{err}");
}
