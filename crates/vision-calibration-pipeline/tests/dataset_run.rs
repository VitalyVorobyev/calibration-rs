//! `DatasetRun`, end to end on rendered chessboard images: it gives what the
//! converter and a session give, reports its progress, and stops when
//! cancelled.
//!
//! The scene is a printed board rendered by `calib-targets`, warped into six
//! views of an ideal pinhole camera.

#![allow(missing_docs)]

use std::path::Path;

use nalgebra::{Matrix3, Rotation3, Vector3};
use serde_json::json;
use vision_calibration_core::RunControl;
use vision_calibration_dataset::DatasetSpec;
use vision_calibration_detect::FsDetectionCache;
use vision_calibration_pipeline::dataset_runner::Detection;
use vision_calibration_pipeline::{
    dataset_runner::build_planar_input,
    planar_intrinsics::{PlanarIntrinsicsProblem, run_calibration},
    session::CalibrationSession,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;
const FOCAL: f64 = 600.0;
const DPI: u32 = 50;

/// The rendered board as a gray image, with its pixel size in metres and the
/// board's center in image pixels.
struct Scene {
    image: image::GrayImage,
    metres_per_px: f64,
    center_px: [f64; 2],
}

fn render_scene() -> Scene {
    let mut doc = calib_targets::generate::chessboard_document(6, 8, 20.0);
    doc.render.png_dpi = DPI;
    let layout = doc.resolve_layout().expect("layout");
    let bundle = calib_targets::printable::render_target_bundle(&doc).expect("render bundle");
    let image = image::load_from_memory(&bundle.png_bytes)
        .expect("decode rendered PNG")
        .to_luma8();
    let px_per_mm = f64::from(DPI) / 25.4;
    // 9 x 7 squares of 20 mm.
    let center_mm = [
        layout.board_origin_mm[0] + 90.0,
        layout.board_origin_mm[1] + 70.0,
    ];
    Scene {
        image,
        metres_per_px: 1.0e-3 / px_per_mm,
        center_px: [center_mm[0] * px_per_mm, center_mm[1] * px_per_mm],
    }
}

/// The view of the board seen with the given pose, as a `WIDTH x HEIGHT` image.
fn render_view(scene: &Scene, rx: f64, ry: f64, rz: f64, distance: f64) -> image::GrayImage {
    let r = Rotation3::from_euler_angles(rx, ry, rz);
    let t = Vector3::new(0.0, 0.0, distance);
    let k = Matrix3::new(FOCAL, 0.0, 320.0, 0.0, FOCAL, 240.0, 0.0, 0.0, 1.0);
    let cols = r.matrix().fixed_columns::<2>(0);
    let h = k * Matrix3::from_columns(&[cols.column(0).into(), cols.column(1).into(), t]);
    let h_inv = h.try_inverse().expect("invertible homography");
    let (w, hgt) = scene.image.dimensions();
    image::GrayImage::from_fn(WIDTH, HEIGHT, |u, v| {
        let p = h_inv * Vector3::new(f64::from(u), f64::from(v), 1.0);
        let (x, y) = (p.x / p.z, p.y / p.z);
        let sx = x / scene.metres_per_px + scene.center_px[0];
        let sy = y / scene.metres_per_px + scene.center_px[1];
        if sx < 0.0 || sy < 0.0 || sx >= f64::from(w - 1) || sy >= f64::from(hgt - 1) {
            return image::Luma([255]);
        }
        let (x0, y0) = (sx.floor(), sy.floor());
        let (fx, fy) = (sx - x0, sy - y0);
        let at =
            |dx: u32, dy: u32| f64::from(scene.image.get_pixel(x0 as u32 + dx, y0 as u32 + dy)[0]);
        let value = at(0, 0) * (1.0 - fx) * (1.0 - fy)
            + at(1, 0) * fx * (1.0 - fy)
            + at(0, 1) * (1.0 - fx) * fy
            + at(1, 1) * fx * fy;
        image::Luma([value.round() as u8])
    })
}

fn write_views(dir: &Path) -> Vec<String> {
    let scene = render_scene();
    let poses = [
        (0.0, 0.0, 0.0, 0.40),
        (0.35, 0.0, 0.1, 0.38),
        (-0.35, 0.1, -0.1, 0.40),
        (0.1, 0.40, 0.0, 0.42),
        (-0.1, -0.40, 0.2, 0.40),
        (0.25, -0.25, -0.2, 0.37),
    ];
    poses
        .iter()
        .enumerate()
        .map(|(i, &(rx, ry, rz, d))| {
            let name = format!("view{i}.png");
            render_view(&scene, rx, ry, rz, d)
                .save(dir.join(&name))
                .expect("write view");
            name
        })
        .collect()
}

fn spec(files: &[String]) -> DatasetSpec {
    serde_json::from_value(json!({
        "version": 1,
        "topology": "planar_intrinsics",
        "cameras": [{ "id": "cam0", "images": { "kind": "list", "paths": files } }],
        "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.02 },
    }))
    .expect("manifest")
}

#[test]
fn a_dataset_run_matches_the_session_route() {
    use vision_calibration_pipeline::dataset_runner::{CalibrationExport, DatasetRun};

    let dir = tempfile::tempdir().unwrap();
    let files = write_views(dir.path());
    let cache = FsDetectionCache::new(dir.path().join("cache"));
    let spec = spec(&files);

    let run = build_planar_input(
        &spec,
        dir.path(),
        Detection::Cached(&cache),
        &RunControl::default(),
    )
    .unwrap();
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_input(run.input).unwrap();
    run_calibration(&mut session).unwrap();
    let by_session = session.export().unwrap();

    let one_call = DatasetRun::new(spec.clone(), dir.path())
        .cache(&cache)
        .calibrate()
        .expect("a dataset run");
    assert_eq!(one_call.usable_views, run.usable_views);
    assert_eq!(one_call.total_views, run.total_views);
    assert_eq!(one_call.rejected.len(), run.rejected.len());
    let CalibrationExport::PlanarIntrinsics(export) = &one_call.export else {
        panic!("a planar manifest exports a planar calibration");
    };
    // The one call adds the image of each view, which a session cannot
    // know; the rest is the session's export.
    let images = export
        .diagnostics
        .image_manifest
        .clone()
        .expect("a dataset run records the views' images");
    assert_eq!(images.frames.len(), run.usable_views);
    let mut by_session = by_session;
    by_session.diagnostics.image_manifest = Some(images);
    // The same route, so the same numbers, bit for bit.
    assert_eq!(
        serde_json::to_value(export).unwrap(),
        serde_json::to_value(&by_session).unwrap()
    );
    // The enum serializes as the problem's own export.
    assert_eq!(
        serde_json::to_value(&one_call.export).unwrap(),
        serde_json::to_value(&by_session).unwrap()
    );
    // And the analyses take it as they take the problem's export.
    use vision_calibration_pipeline::analysis::{QualityThresholds, assess};
    let sizes = [[WIDTH, HEIGHT]];
    let thresholds = QualityThresholds::default();
    assert_eq!(
        serde_json::to_value(assess(&one_call.export, &sizes, &thresholds).unwrap()).unwrap(),
        serde_json::to_value(assess(&by_session, &sizes, &thresholds).unwrap()).unwrap()
    );
}

/// Every report of a run, and the run's control; `stop` cancels the token
/// from the observer at the first report it accepts.
fn recording(
    stop: fn(&vision_calibration_core::Progress) -> bool,
) -> (
    RunControl,
    std::sync::Arc<std::sync::Mutex<Vec<vision_calibration_core::Progress>>>,
) {
    use std::sync::{Arc, Mutex};
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let token = vision_calibration_core::CancelToken::new();
    let trigger = token.clone();
    let control = RunControl::new()
        .with_cancel(token)
        .with_observer(move |progress| {
            log.lock().unwrap().push(progress);
            if stop(&progress) {
                trigger.cancel();
            }
        });
    (control, seen)
}

#[test]
fn a_dataset_run_reports_progress_and_stops_when_cancelled() {
    use vision_calibration_core::Progress;
    use vision_calibration_pipeline::dataset_runner::{CalibrateDatasetError, DatasetRun};

    let dir = tempfile::tempdir().unwrap();
    let files = write_views(dir.path());
    let spec = spec(&files);
    let run = |control: &RunControl| {
        DatasetRun::new(spec.clone(), dir.path())
            .control(control)
            .calibrate()
    };

    let plain = run(&RunControl::default()).expect("a dataset run");
    let (control, seen) = recording(|_| false);
    let observed = run(&control).expect("a dataset run with an observer");
    // A side channel: the export is the same, bit for bit.
    assert_eq!(
        serde_json::to_value(&plain.export).unwrap(),
        serde_json::to_value(&observed.export).unwrap()
    );

    let seen = seen.lock().unwrap();
    let detections: Vec<(usize, usize)> = seen
        .iter()
        .filter_map(|p| match *p {
            Progress::Detection { done, total, .. } => Some((done, total)),
            _ => None,
        })
        .collect();
    let images = files.len();
    assert_eq!(
        detections,
        (1..=images).map(|done| (done, images)).collect::<Vec<_>>()
    );
    let steps: Vec<&str> = seen
        .iter()
        .filter_map(|p| match *p {
            Progress::Step { name, .. } => Some(name),
            _ => None,
        })
        .collect();
    assert_eq!(steps, ["init", "optimize"]);
    // Iterations count from 1 within each solve, one apart.
    let iterations: Vec<usize> = seen
        .iter()
        .filter_map(|p| match *p {
            Progress::Iteration { iter, .. } => Some(iter),
            _ => None,
        })
        .collect();
    assert_eq!(iterations.first(), Some(&1));
    assert!(
        iterations.windows(2).all(|w| w[1] == w[0] + 1 || w[1] == 1),
        "{iterations:?}"
    );
    // Detection, then the steps, in that order.
    let first_step = seen
        .iter()
        .position(|p| matches!(p, Progress::Step { .. }))
        .unwrap();
    assert!(
        seen[first_step..]
            .iter()
            .all(|p| !matches!(p, Progress::Detection { .. }))
    );

    // Cancelled while detecting: no more images are read.
    let (control, seen) = recording(|p| matches!(p, Progress::Detection { done: 3, .. }));
    assert!(matches!(
        run(&control),
        Err(CalibrateDatasetError::Cancelled)
    ));
    assert_eq!(seen.lock().unwrap().len(), 3);

    // Cancelled in a solve: no iteration after the one that saw it.
    let (control, seen) = recording(|p| matches!(p, Progress::Iteration { iter: 2, .. }));
    assert!(matches!(
        run(&control),
        Err(CalibrateDatasetError::Cancelled)
    ));
    let seen = seen.lock().unwrap();
    assert!(matches!(
        seen.last(),
        Some(Progress::Iteration { iter: 2, .. })
    ));
}
