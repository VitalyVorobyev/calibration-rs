//! End to end: `[laser] line_sigma_px` on rendered images of a laserline
//! device. A laser line drawn over a chessboard is pulled toward its white
//! squares; the correction makes the lines fit one plane better.

#![allow(missing_docs)]

use std::path::Path;

use nalgebra::{Rotation3, Vector3};
use serde_json::json;
use vision_calibration_dataset::{DatasetSpec, LaserExtractionSpec};
use vision_calibration_detect::GrayImageView;
use vision_calibration_pipeline::dataset_runner::{
    CalibrationExport, DatasetRun, LaserPixelExtractor,
};
use vision_calibration_pipeline::laserline_device::LaserlineDeviceExport;

const WIDTH: usize = 640;
const HEIGHT: usize = 480;
const FOCAL: f64 = 600.0;
const CENTRE: [f64; 2] = [320.0, 240.0];
/// 8 × 6 squares of 30 mm: 7 × 5 inner corners.
const SQUARE_M: f64 = 0.03;
const SQUARES: [i32; 2] = [8, 6];
/// The laser line's width and the lens's blur in the image, pixels.
const LINE_SIGMA_PX: f64 = 0.84;
const LENS_SIGMA_PX: f64 = 0.7;

/// A board pose, `cam_se3_target`.
struct Pose {
    r: Rotation3<f64>,
    t: Vector3<f64>,
}

fn poses() -> Vec<Pose> {
    let centre = Vector3::new(3.0 * SQUARE_M, 2.0 * SQUARE_M, 0.0);
    (0..6)
        .map(|i| {
            let i = f64::from(i);
            let r = Rotation3::from_euler_angles(
                0.35 * (1.3 * i + 0.4).sin(),
                0.35 * (1.1 * i).cos(),
                0.15 * (0.7 * i).sin(),
            );
            let at = Vector3::new(0.01 * i.sin(), 0.01 * (2.0 * i).cos(), 0.52 + 0.015 * i);
            Pose {
                t: at - r * centre,
                r,
            }
        })
        .collect()
}

/// The laser plane `n·p + d = 0` in the camera frame: it crosses every board
/// roughly along an image row.
fn laser_plane() -> (Vector3<f64>, f64) {
    let n = Vector3::new(0.0, 0.95, -0.3).normalize();
    (n, -n.dot(&Vector3::new(0.0, 0.02, 0.55)))
}

fn ray(x: f64, y: f64) -> Vector3<f64> {
    Vector3::new((x - CENTRE[0]) / FOCAL, (y - CENTRE[1]) / FOCAL, 1.0)
}

/// The board's reflectance where the ray of `(x, y)` meets it.
fn reflectance(pose: &Pose, x: f64, y: f64) -> f64 {
    let (ray, normal) = (ray(x, y), pose.r * Vector3::z());
    let p = pose.r.inverse() * (ray * (normal.dot(&pose.t) / normal.dot(&ray)) - pose.t);
    let square = |v: f64| (v / SQUARE_M).floor() as i32 + 1;
    let (i, j) = (square(p.x), square(p.y));
    let black = (0..SQUARES[0]).contains(&i) && (0..SQUARES[1]).contains(&j) && (i + j) % 2 == 0;
    if black { 0.15 } else { 1.0 }
}

/// The board as the lens sees it: the reflectance, averaged over each pixel
/// and blurred.
fn seen(pose: &Pose) -> Vec<f64> {
    let sampled: Vec<f64> = (0..WIDTH * HEIGHT)
        .map(|i| {
            let (x, y) = ((i % WIDTH) as f64, (i / WIDTH) as f64);
            let steps = [-0.375, -0.125, 0.125, 0.375];
            let sum: f64 = steps
                .iter()
                .flat_map(|dy| steps.iter().map(move |dx| (dx, dy)))
                .map(|(dx, dy)| reflectance(pose, x + dx, y + dy))
                .sum();
            sum / 16.0
        })
        .collect();
    let kernel: Vec<f64> = (-3..=3)
        .map(|d| (-0.5 * (f64::from(d) / LENS_SIGMA_PX).powi(2)).exp())
        .collect();
    let weight: f64 = kernel.iter().sum();
    let blur = |image: &[f64], step: usize, len: usize| -> Vec<f64> {
        (0..image.len())
            .map(|i| {
                let at = i / step % len;
                let start = i - at * step;
                let sum: f64 = kernel
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * image[start + (at + k).saturating_sub(3).min(len - 1) * step])
                    .sum();
                sum / weight
            })
            .collect()
    };
    blur(&blur(&sampled, 1, WIDTH), WIDTH, HEIGHT)
}

/// The row at which the laser line crosses image column `x`.
fn laser_row(pose: &Pose, x: f64) -> f64 {
    let (n, d) = laser_plane();
    let normal = pose.r * Vector3::z();
    // On both planes: (n·ray)(normal·t) + d (normal·ray) = 0, linear in y.
    let both = n * normal.dot(&pose.t) + normal * d;
    let at = |y: f64| both.dot(&ray(x, y));
    -at(0.0) / (at(1.0) - at(0.0))
}

fn write_image(path: &Path, value: impl Fn(usize) -> f64) {
    let pixels = (0..WIDTH * HEIGHT).map(|i| value(i).round() as u8);
    image::GrayImage::from_raw(WIDTH as u32, HEIGHT as u32, pixels.collect())
        .expect("one byte per pixel")
        .save(path)
        .expect("write image");
}

fn write_dataset(dir: &Path) {
    for (view, pose) in poses().iter().enumerate() {
        let board = seen(pose);
        let rows: Vec<f64> = (0..WIDTH).map(|x| laser_row(pose, x as f64)).collect();
        write_image(&dir.join(format!("target_{view}.png")), |i| {
            230.0 * board[i]
        });
        write_image(&dir.join(format!("laser_{view}.png")), |i| {
            let off = (i / WIDTH) as f64 - rows[i % WIDTH];
            240.0 * board[i] * (-0.5 * (off / LINE_SIGMA_PX).powi(2)).exp()
        });
    }
}

/// Per column, the centroid of the pixels within 4 of the brightest.
struct Centroid;

impl LaserPixelExtractor for Centroid {
    fn name(&self) -> &str {
        "test-centroid"
    }

    fn extract(
        &self,
        image: GrayImageView<'_>,
        _spec: &LaserExtractionSpec,
    ) -> Result<Vec<[f64; 2]>, Box<dyn std::error::Error + Send + Sync>> {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let gray = |x: usize, y: usize| image.pixels()[y * width + x];
        Ok((0..width)
            .filter_map(|x| {
                let peak = (4..height - 4).max_by_key(|y| gray(x, *y))?;
                if gray(x, peak) < 20 {
                    return None;
                }
                let (mut sum, mut moment) = (0.0, 0.0);
                for y in peak - 4..=peak + 4 {
                    sum += f64::from(gray(x, y));
                    moment += f64::from(gray(x, y)) * y as f64;
                }
                Some([x as f64, moment / sum])
            })
            .collect())
    }
}

fn calibrate(dir: &Path, laser: serde_json::Value) -> LaserlineDeviceExport {
    let spec: DatasetSpec = serde_json::from_value(json!({
        "version": 1,
        "topology": "laserline_device",
        "cameras": [{
            "id": "cam0",
            "images": { "kind": "glob", "pattern": "target_*.png" },
            "laser_images": { "kind": "glob", "pattern": "laser_*.png" },
        }],
        "target": { "kind": "chessboard", "rows": 5, "cols": 7, "square_size_m": SQUARE_M },
        "pose_pairing": { "kind": "by_index" },
        "laser": laser,
    }))
    .expect("manifest");
    let run = DatasetRun::new(spec, dir)
        .cache_dir("cache")
        .laser_extractor(&Centroid)
        .calibrate()
        .expect("calibration");
    let CalibrationExport::LaserlineDevice(export) = run.export else {
        panic!("a laserline device manifest gives its export");
    };
    export
}

/// The RMS distance of the lines from the calibrated plane, metres.
fn laser_rms(export: &LaserlineDeviceExport) -> f64 {
    let laser = &export.diagnostics.per_feature_residuals.laser;
    let squares: Vec<f64> = laser
        .iter()
        .filter_map(|r| r.residual_m)
        .map(|r| r * r)
        .collect();
    assert_eq!(squares.len(), laser.len());
    (squares.iter().sum::<f64>() / squares.len() as f64).sqrt()
}

#[test]
fn the_correction_lowers_the_laser_residual() {
    let dir = tempfile::tempdir().unwrap();
    write_dataset(dir.path());
    let off = calibrate(dir.path(), json!({}));
    let on = calibrate(dir.path(), json!({ "line_sigma_px": LINE_SIGMA_PX }));
    let (before, after) = (laser_rms(&off), laser_rms(&on));
    println!(
        "laser residual {:.1} -> {:.1} um RMS",
        1e6 * before,
        1e6 * after
    );
    // The plane against the true one is no check here: with six views it is
    // off by what the camera is, as much with undisturbed lines.
    assert!(after < 0.7 * before, "{before} -> {after}");
    // The points moved, none was lost, and the camera saw the same corners.
    let count = |e: &LaserlineDeviceExport| e.diagnostics.per_feature_residuals.laser.len();
    assert_eq!(count(&off), count(&on));
}
