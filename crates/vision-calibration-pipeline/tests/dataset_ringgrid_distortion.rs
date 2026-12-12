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
//!   camera is closer to the truth than the single pass's.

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
    DetectorConfig, Feature, GrayImageView, PixelMapper, RinggridCenterMethod, RinggridConfig,
};
use vision_calibration_pipeline::dataset_runner::{CalibrationExport, DatasetRun};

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
    CameraParams::new(
        ProjectionParams::Pinhole,
        DistortionParams::BrownConrady5 {
            params: BrownConrady5 {
                k1: -0.38,
                k2: 0.10,
                k3: 0.0,
                p1: 0.0,
                p2: 0.0,
                iters: 12,
            },
        },
        SensorParams::Identity,
        FxFyCxCy {
            fx: 900.0,
            fy: 900.0,
            cx: 640.0,
            cy: 480.0,
        },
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
    let options = ringgrid::TargetRenderOptions {
        png_dpi: DPI,
        ..ringgrid::TargetRenderOptions::default()
    };
    let image = layout.render_target_png(&options).expect("render");
    // The render centres the markers' extent on its page and samples pixel
    // `i` at `i`.
    let (min, max) = layout.marker_bounds_mm().expect("bounds");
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
    // The mapped detection finds about as many markers (measured 58 of 59).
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
    let board = render_board();
    POSES
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let name = format!("view{i}.png");
            render_view(&board, model, &pose(p))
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
}
