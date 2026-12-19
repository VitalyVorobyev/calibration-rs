//! Ring centres on a strongly distorting lens, and the distortion-aware
//! detection pass (`detector.ringgrid.distortion_aware`).
//!
//! A coded ring grid rendered by `ringgrid` is imaged through a camera with
//! `k1 = −0.38`: each view pixel is traced back through the lens onto the
//! board and sampled from the render, then the view is blurred as a
//! defocused lens would. The true centre of every marker is its board
//! position projected through the same camera.
//!
//! - **The bias, and the mapper.** Photometric centres found without a lens
//!   model are pulled towards the principal point (the marker cannot be
//!   bent by the board homography and a per-marker affine map); detected
//!   through the true lens they are not.
//! - **Through the runner.** With the manifest key the run calibrates,
//!   re-detects through the calibrated lens, and calibrates again: its
//!   camera is closer to the truth than the single pass's, and the result
//!   records the first pass. On a rig with different lenses each camera is
//!   re-detected through its own, and a camera whose first calibration
//!   fails its checks keeps its plain detections.

#![allow(missing_docs)]

use std::path::Path;

use nalgebra::{Point2, Rotation3, Translation3, UnitQuaternion, Vector3};
use serde_json::json;
use vision_calibration_core::{
    BrownConrady5, CameraModel, CameraParams, DistortionParams, FxFyCxCy, IntrinsicsModel, Iso3,
    ProjectionParams, SensorParams,
};
use vision_calibration_dataset::DatasetSpec;
use vision_calibration_detect::{
    DetectorConfig, Feature, FsDetectionCache, GrayImageView, PixelMapper, RinggridCenterMethod,
    RinggridConfig,
};
use vision_calibration_pipeline::analysis::CheckKind;
use vision_calibration_pipeline::common::CalibratedCameras;
use vision_calibration_pipeline::dataset_runner::{
    CalibrationExport, DatasetRun, LensFallback, cached_detection, cached_detection_through,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 960;
/// Board: a coded hex ring grid, 20 mm pitch, 8 / 4 mm rings.
const PITCH_MM: f32 = 20.0;
const ROWS: usize = 9;
const COLS: usize = 9;
const OUTER_MM: f32 = 8.0;
const INNER_MM: f32 = 4.0;
const RING_WIDTH_MM: f32 = 1.3;
/// The render's resolution: about four source pixels per view pixel.
const DPI: f32 = 400.0;
/// The views' Gaussian blur, px: the photometric fit models a blurred
/// marker.
const BLUR_PX: f32 = 1.5;
/// Samples per view pixel, per axis.
const SUPERSAMPLE: u32 = 3;

fn camera() -> CameraParams {
    brown_conrady(-0.38, 0.10, [900.0, 900.0, 640.0, 480.0])
}

fn brown_conrady(k1: f64, k2: f64, [fx, fy, cx, cy]: [f64; 4]) -> CameraParams {
    CameraParams::new(
        ProjectionParams::Pinhole,
        DistortionParams::BrownConrady5 {
            params: BrownConrady5 {
                k1,
                k2,
                k3: 0.0,
                p1: 0.0,
                p2: 0.0,
                iters: 12,
            },
        },
        SensorParams::Identity,
        FxFyCxCy { fx, fy, cx, cy },
    )
}

/// The rendered board, its pixel size in millimetres, and the render pixel
/// of the board frame's origin.
struct Board {
    image: image::GrayImage,
    mm_per_px: f64,
    origin: [f64; 2],
}

fn render_board() -> Board {
    let layout =
        ringgrid::TargetLayout::coded_hex(PITCH_MM, ROWS, COLS, OUTER_MM, INNER_MM, RING_WIDTH_MM)
            .expect("layout");
    // No scale bar: its strip below the board would move the markers off
    // the page centre, which the board origin below assumes.
    let options = ringgrid::TargetRenderOptions::default()
        .with_png_dpi(DPI)
        .with_scale_bar(false);
    let image = layout.render_target_png(&options).expect("render");
    // The render centres the markers' extent on its page and samples pixel
    // `i` at `i`.
    let (min, max) = layout.marker_bounds_mm();
    let px_per_mm = f64::from(DPI) / 25.4;
    let origin = std::array::from_fn(|axis| {
        0.5 * f64::from(image.dimensions().0) - 0.5 * f64::from(min[axis] + max[axis]) * px_per_mm
    });
    Board {
        image,
        mm_per_px: 1.0 / px_per_mm,
        origin,
    }
}

/// The camera's pose over the board: tilted by `(rx, ry)` about the board
/// centre at `distance` metres.
fn pose((rx, ry, rz, distance): (f64, f64, f64, f64)) -> Iso3 {
    let r = Rotation3::from_euler_angles(rx, ry, rz);
    // The board frame's origin is its first marker: look at the board's
    // centre instead.
    let centre = Vector3::new(
        0.5 * (COLS - 1) as f64 * 3f64.sqrt() * f64::from(PITCH_MM) * 1e-3,
        0.5 * (ROWS - 1) as f64 * 1.5 * f64::from(PITCH_MM) * 1e-3,
        0.0,
    );
    let t = Vector3::new(0.0, 0.0, distance) - (r * centre);
    Iso3::from_parts(
        Translation3::from(t),
        UnitQuaternion::from_rotation_matrix(&r),
    )
}

/// The board seen by `model` from `cam_se3_board`, blurred.
fn render_view(board: &Board, model: &CameraModel, cam_se3_board: &Iso3) -> image::GrayImage {
    let board_se3_cam = cam_se3_board.inverse();
    let (w, h) = board.image.dimensions();
    let n = f64::from(SUPERSAMPLE);
    let view = image::GrayImage::from_fn(WIDTH, HEIGHT, |u, v| {
        let mut sum = 0.0;
        for sy in 0..SUPERSAMPLE {
            for sx in 0..SUPERSAMPLE {
                let px = Point2::new(
                    f64::from(u) + (f64::from(sx) + 0.5) / n - 0.5,
                    f64::from(v) + (f64::from(sy) + 0.5) / n - 0.5,
                );
                let ray = model.backproject_pixel(&px);
                // The ray in the board frame, to the plane z = 0.
                let o = board_se3_cam.translation.vector;
                let d = board_se3_cam.rotation * ray.direction;
                let s = -o.z / d.z;
                let p = o + d * s;
                let x = p.x * 1e3 / board.mm_per_px + board.origin[0];
                let y = p.y * 1e3 / board.mm_per_px + board.origin[1];
                sum += if s <= 0.0
                    || x < 0.0
                    || y < 0.0
                    || x >= f64::from(w - 1)
                    || y >= f64::from(h - 1)
                {
                    255.0
                } else {
                    bilinear(&board.image, x, y)
                };
            }
        }
        image::Luma([(sum / (n * n)).round() as u8])
    });
    image::imageops::blur(&view, BLUR_PX)
}

/// The render's value at `(x, y)`, bilinear between its pixels.
fn bilinear(image: &image::GrayImage, x: f64, y: f64) -> f64 {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |dx: u32, dy: u32| f64::from(image.get_pixel(x0 as u32 + dx, y0 as u32 + dy)[0]);
    (1.0 - fy) * ((1.0 - fx) * at(0, 0) + fx * at(1, 0))
        + fy * ((1.0 - fx) * at(0, 1) + fx * at(1, 1))
}

/// Where `model` sees board point `xyz` (metres).
fn project(model: &CameraModel, cam_se3_board: &Iso3, xyz: [f64; 3]) -> [f64; 2] {
    let p = cam_se3_board * nalgebra::Point3::new(xyz[0], xyz[1], xyz[2]);
    let px = model.project_point(&p).expect("in front of the camera");
    [px.x, px.y]
}

/// A camera's lens as a pixel mapper: its pinhole as the working frame.
struct Lens(CameraModel, FxFyCxCy<f64>);

impl PixelMapper for Lens {
    fn image_to_working(&self, [u, v]: [f64; 2]) -> Option<[f64; 2]> {
        let p = self
            .0
            .backproject_pixel(&Point2::new(u, v))
            .point_at_unit_depth()?;
        let w = self.1.sensor_to_pixel(&Point2::new(p.x, p.y));
        Some([w.x, w.y])
    }

    fn working_to_image(&self, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
        let n = self.1.pixel_to_sensor(&Point2::new(x, y));
        let px = self.0.project_point_c(&Vector3::new(n.x, n.y, 1.0))?;
        Some([px.x, px.y])
    }
}

fn rings() -> DetectorConfig {
    let mut cfg = RinggridConfig::new(
        f64::from(PITCH_MM) * 1e-3,
        ROWS as u32,
        COLS as u32,
        f64::from(OUTER_MM) * 1e-3,
        f64::from(INNER_MM) * 1e-3,
        f64::from(RING_WIDTH_MM) * 1e-3,
    );
    cfg.center_method = RinggridCenterMethod::Photometric;
    DetectorConfig::Ringgrid(cfg)
}

/// Each feature's error against its true centre: `(RMS px, mean radial
/// component px)`, the radial component positive away from the principal
/// point.
fn centre_errors(features: &[Feature], model: &CameraModel, cam_se3_board: &Iso3) -> (f64, f64) {
    let c = [640.0, 480.0];
    let (mut sq, mut radial) = (0.0, 0.0);
    for f in features {
        let truth = project(model, cam_se3_board, f.world_xyz);
        let e = [f.image_xy[0] - truth[0], f.image_xy[1] - truth[1]];
        let r = [truth[0] - c[0], truth[1] - c[1]];
        let rn = r[0].hypot(r[1]).max(1e-9);
        sq += e[0] * e[0] + e[1] * e[1];
        radial += (e[0] * r[0] + e[1] * r[1]) / rn;
    }
    let n = features.len() as f64;
    ((sq / n).sqrt(), radial / n)
}

/// Without a lens model the centres are pulled towards the principal
/// point; through the true lens the error is a fraction of that.
#[test]
fn ring_centres_through_the_lens_lose_the_distortion_bias() {
    let params = camera();
    let model = params.build().unwrap();
    let board = render_board();
    let cam_se3_board = pose((0.12, -0.10, 0.05, 0.22));
    let view = render_view(&board, &model, &cam_se3_board);
    let image = GrayImageView::new(WIDTH, HEIGHT, view.as_raw()).unwrap();

    let plain = rings().detect(image).unwrap();
    let mapped = rings()
        .detect_with_mapper(image, &Lens(model.clone(), params.intrinsics))
        .unwrap();
    let (rms_plain, radial_plain) = centre_errors(&plain, &model, &cam_se3_board);
    let (rms_mapped, radial_mapped) = centre_errors(&mapped, &model, &cam_se3_board);
    eprintln!(
        "plain: {} markers, RMS {rms_plain:.4} px, radial {radial_plain:+.4} px; \
         mapped: {} markers, RMS {rms_mapped:.4} px, radial {radial_mapped:+.4} px",
        plain.len(),
        mapped.len()
    );
    // Measured: plain 0.31 px RMS, −0.29 px radial; mapped 0.10 / −0.08.
    // Without distortion both are 0.06 px RMS with no radial component.
    // The mapped detection finds about as many markers (measured 61 of 59).
    assert!(plain.len() >= 50 && mapped.len() + 5 >= plain.len());
    assert!(radial_plain < -0.2, "pulled inwards: {radial_plain}");
    assert!(rms_mapped < 0.5 * rms_plain, "{rms_mapped} vs {rms_plain}");
    assert!(radial_mapped.abs() < 0.4 * radial_plain.abs());
}

// ── Through the runner ───────────────────────────────────────────────────────

const POSES: [(f64, f64, f64, f64); 6] = [
    (0.0, 0.0, 0.0, 0.22),
    (0.30, 0.0, 0.1, 0.23),
    (-0.30, 0.1, -0.1, 0.23),
    (0.1, 0.35, 0.0, 0.24),
    (-0.1, -0.35, 0.2, 0.23),
    (0.25, -0.25, -0.2, 0.22),
];

fn write_views(dir: &Path, model: &CameraModel) -> Vec<String> {
    write_views_from(dir, model, &Iso3::identity(), "view")
}

/// The views of a camera mounted at `cam_se3_cam0` from the first camera.
fn write_views_from(
    dir: &Path,
    model: &CameraModel,
    cam_se3_cam0: &Iso3,
    prefix: &str,
) -> Vec<String> {
    let board = render_board();
    POSES
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let name = format!("{prefix}{i}.png");
            render_view(&board, model, &(cam_se3_cam0 * pose(p)))
                .save(dir.join(&name))
                .expect("write view");
            name
        })
        .collect()
}

fn spec(files: &[String], ringgrid: serde_json::Value) -> DatasetSpec {
    serde_json::from_value(json!({
        "version": 1,
        "topology": "planar_intrinsics",
        "cameras": [{ "id": "cam0", "images": { "kind": "list", "paths": files } }],
        "target": {
            "kind": "ringgrid", "pitch_m": f64::from(PITCH_MM) * 1e-3,
            "rows": ROWS, "long_row_cols": COLS,
            "marker_outer_radius_m": f64::from(OUTER_MM) * 1e-3,
            "marker_inner_radius_m": f64::from(INNER_MM) * 1e-3,
            "marker_ring_width_m": f64::from(RING_WIDTH_MM) * 1e-3,
        },
        "detector": { "ringgrid": ringgrid },
    }))
    .expect("manifest")
}

/// The calibrated camera's `[fx, fy, cx, cy, k1, k2]`.
fn intrinsics(export: &CalibrationExport) -> [f64; 6] {
    let CalibrationExport::PlanarIntrinsics(e) = export else {
        panic!("a planar export");
    };
    let k = e.camera.intrinsics;
    let DistortionParams::BrownConrady5 { params: d } = e.camera.distortion else {
        panic!("Brown-Conrady distortion");
    };
    [k.fx, k.fy, k.cx, k.cy, d.k1, d.k2]
}

#[test]
fn the_distortion_aware_pass_brings_the_camera_closer_to_the_truth() {
    let params = camera();
    let model = params.build().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let files = write_views(dir.path(), &model);
    let run = |ringgrid| {
        DatasetRun::new(spec(&files, ringgrid), dir.path())
            .cache_dir("cache")
            .calibrate()
            .unwrap()
    };
    let one = run(json!({ "center_method": "photometric" }));
    let two = run(json!({ "center_method": "photometric", "distortion_aware": {} }));
    assert_eq!(one.usable_views, POSES.len());
    assert_eq!(two.usable_views, POSES.len());
    let truth = [900.0, 900.0, 640.0, 480.0, -0.38, 0.10];
    let (a, b) = (intrinsics(&one.export), intrinsics(&two.export));
    eprintln!("truth {truth:?}\none pass {a:?}\ntwo passes {b:?}");
    let err = |x: [f64; 6], i: usize| (x[i] - truth[i]).abs();
    // The focal lengths and k1 move towards the truth.
    for i in [0, 1, 4] {
        assert!(err(b, i) < err(a, i), "parameter {i}: {} vs {}", b[i], a[i]);
    }
    // The first pass is recorded: the single pass's camera, re-detected.
    assert!(one.first_pass.is_none());
    let first = two.first_pass.as_ref().expect("a first pass");
    assert_eq!(first.cameras.len(), 1);
    let cam = &first.cameras[0];
    assert!(cam.fallback.is_none(), "{:?}", cam.fallback);
    assert!(cam.features > 0 && cam.rms_px.is_some_and(|r| r > 0.0));
    assert!((cam.lens.intrinsics.fx - a[0]).abs() < 1e-9);
}

/// `[fx, k1]` of `params`.
fn fx_k1(params: &CameraParams) -> [f64; 2] {
    let DistortionParams::BrownConrady5 { params: d } = params.distortion else {
        panic!("Brown-Conrady distortion");
    };
    [params.intrinsics.fx, d.k1]
}

/// A three-camera rig. The first two cameras' lenses differ: the first pass
/// records each camera's own lens, and each camera re-detected through it
/// ends closer to its truth (through the other camera's lens it would not).
/// The third camera sees the board only in its image's bottom-right
/// corner: its first calibration fails the coverage check, so it keeps
/// its plain detections, and the result's detections of its images are the
/// plain ones (in the cache under the plain key, none through its lens),
/// while the others' went through their lenses.
#[test]
fn a_rig_redetects_each_camera_through_its_own_lens() {
    let lenses = [
        camera(),
        brown_conrady(-0.12, 0.02, [1000.0, 1000.0, 650.0, 470.0]),
        brown_conrady(-0.20, 0.04, [950.0, 950.0, 640.0, 480.0]),
    ];
    let models: Vec<CameraModel> = lenses.iter().map(|p| p.build().unwrap()).collect();
    // The second camera 3 cm to the first's right, turned slightly towards
    // the board; the third 8 cm further back, the board's centre just past
    // its image's bottom-right corner.
    let cam1_se3_cam0 = Iso3::from_parts(
        Translation3::new(-0.03, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(0.0, -0.08, 0.0),
    );
    let cam2_se3_cam0 = Iso3::from_parts(
        Translation3::new(0.2274, 0.1768, 0.08),
        UnitQuaternion::identity(),
    );
    let dir = tempfile::tempdir().unwrap();
    let files = [
        write_views_from(dir.path(), &models[0], &Iso3::identity(), "a"),
        write_views_from(dir.path(), &models[1], &cam1_se3_cam0, "b"),
        write_views_from(dir.path(), &models[2], &cam2_se3_cam0, "c"),
    ];
    let spec = {
        let mut value = serde_json::to_value(spec(
            &files[0],
            json!({ "center_method": "photometric", "distortion_aware": {} }),
        ))
        .unwrap();
        value["topology"] = json!("rig_extrinsics");
        value["cameras"] = json!([
            { "id": "cam0", "images": { "kind": "list", "paths": files[0] } },
            { "id": "cam1", "images": { "kind": "list", "paths": files[1] } },
            { "id": "cam2", "images": { "kind": "list", "paths": files[2] } },
        ]);
        value["pose_pairing"] = json!({ "kind": "by_index" });
        serde_json::from_value::<DatasetSpec>(value).unwrap()
    };
    let run = DatasetRun::new(spec.clone(), dir.path())
        .cache_dir("cache")
        .calibrate()
        .unwrap();
    let first = run.first_pass.as_ref().expect("a first pass");
    assert_eq!(first.cameras.len(), 3);
    assert!(
        first.second_pass_error.is_none(),
        "{:?}",
        first.second_pass_error
    );
    let result = run.export.camera_params();
    for (i, truth) in lenses.iter().enumerate().take(2) {
        let cam = &first.cameras[i];
        assert!(cam.fallback.is_none(), "camera {i}: {:?}", cam.fallback);
        assert!(first.detection_lens(i).is_some());
        let (t, a, b) = (fx_k1(truth), fx_k1(&cam.lens), fx_k1(&result[i]));
        eprintln!("camera {i}: truth {t:?}, first pass {a:?}, result {b:?}");
        // The record holds this camera's lens, not the other's.
        assert!(
            (a[1] - t[1]).abs() < 0.05,
            "camera {i} k1 {} vs {}",
            a[1],
            t[1]
        );
        // Re-detected through it, the camera's focal length moves towards
        // its truth (or stays within a tenth of a pixel of it).
        assert!(
            (b[0] - t[0]).abs() < (a[0] - t[0]).abs().max(0.1),
            "camera {i} fx {} -> {} (truth {})",
            a[0],
            b[0],
            t[0]
        );
    }
    // The corner camera fell back on its coverage.
    let corner = &first.cameras[2];
    match &corner.fallback {
        Some(LensFallback::QualityFailed { checks }) => {
            assert!(checks.contains(&CheckKind::FeatureCoverage), "{checks:?}");
        }
        other => panic!("camera 2: expected a coverage fallback, got {other:?}"),
    }
    assert!(first.detection_lens(2).is_none());
    // Its images were read plainly; the others' through their lenses.
    let cache = FsDetectionCache::new(dir.path().join("cache"));
    let image = |camera: usize| Path::new(&files[camera][0]).to_path_buf();
    let plain = |camera| cached_detection(&spec, dir.path(), camera, &image(camera), &cache);
    let through = |camera, lens: &CameraParams| {
        cached_detection_through(&spec, dir.path(), camera, &image(camera), &cache, lens)
    };
    assert!(plain(2).unwrap().is_some());
    assert!(through(2, &corner.lens).unwrap().is_none());
    assert!(through(0, &first.cameras[0].lens).unwrap().is_some());
}
