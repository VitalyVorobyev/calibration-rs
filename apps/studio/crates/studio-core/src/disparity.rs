//! Server-side dense stereo matching for the Depth workspace.
//!
//! Given a synchronized stereo pair and the loaded rig calibration, this
//! rectifies the pair from the calibration
//! ([`vision_calibration::mvg::rectification::rectify`], any camera model),
//! dense-matches it ([`vision_calibration::mvg::dense::match_block`], block or
//! semi-global), and returns the fields themselves — disparity, metric
//! depth and the rectified left image as one value plane, the point cloud as
//! raw floats, the rectified pair as a PNG — plus quality metrics. Colour
//! mapping is the frontend's.
//! Math lives here, not in the frontend, so rectification uses the canonical
//! [`vision_calibration`] models — the same reason the epipolar overlay is
//! server-side.

use std::path::Path;

use nalgebra::Matrix3;
use serde::{Deserialize, Serialize};
use vision_calibration::common::calibrated_cameras;
use vision_calibration::core::{CalibratedRig, Iso3, PixelRect, Pt2, Pt3, Vec3};
use vision_calibration::mvg::dense::{BlockMatchOptions, DisparityMap, GrayImage, match_block};
use vision_calibration::mvg::rectification::{RectifyOptions, StereoRectification, rectify};

/// Frontend-supplied matching controls.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DisparityParams {
    /// Matching-window side length (odd). 11 is a good default for real imagery.
    pub block_size: usize,
    /// Use semi-global aggregation (fills low-texture regions) vs block matching.
    pub semi_global: bool,
    /// Integer image downscale before matching (keeps the search tractable).
    pub downscale: usize,
}

/// What a dense match computes, before it is stored as blobs.
#[derive(Debug, Clone)]
pub struct DisparityData {
    /// Matched (downscaled) image width.
    pub width: usize,
    /// Matched (downscaled) image height.
    pub height: usize,
    /// Disparity per rectified pixel (px), row-major; `NaN` where invalid.
    pub disparity: Vec<f32>,
    /// Metric depth `Z = f·B / d` per rectified pixel (m); `NaN` where
    /// invalid.
    pub depth: Vec<f32>,
    /// The rectified left image's luminance (0–255), the overlay's base.
    pub left: Vec<f32>,
    /// Rectified left | right side by side with shared horizontal epipolar
    /// lines (a PNG).
    pub pair_png: Vec<u8>,
    /// The reprojected point cloud (reference-camera frame, metres).
    pub point_cloud: PointCloud,
    pub metrics: DisparityMetrics,
}

/// The quality of a dense match.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DisparityMetrics {
    /// Fraction of pixels with a valid disparity.
    pub density: f64,
    /// Min / max recovered disparity (px).
    pub disp_min: f32,
    /// See [`DisparityMetrics::disp_min`].
    pub disp_max: f32,
    /// Robust planar-fit RMS over the dominant surface (px) — low ⇒ coherent;
    /// `None` when fewer than 3 finite disparities are available or the fit is degenerate.
    pub plane_rms: Option<f64>,
    /// Inlier pixel count of that planar fit.
    pub plane_inliers: usize,
    /// The inliers' share of the valid pixels (`plane_inliers / valid`,
    /// 0–1; 0 with no valid pixel). Low ⇒ the map holds more than the one
    /// surface `plane_rms` describes.
    pub plane_inlier_fraction: f64,
    /// Stereo baseline in calibration units (m).
    pub baseline_m: f64,
    /// Whether semi-global aggregation was used.
    pub semi_global: bool,
}

/// A reprojected 3D point cloud for the frontend's WebGL renderer.
#[derive(Debug, Clone)]
pub struct PointCloud {
    /// Flat `[x, y, z, …]` positions in the reference-camera frame (metres).
    pub positions: Vec<f32>,
    /// Flat `[r, g, b, …]` per-point grayscale colours in `[0, 1]`.
    pub colors: Vec<f32>,
    /// Number of points (`positions.len() / 3`).
    pub count: usize,
}

/// Upper bound on rendered points; the cloud is grid-subsampled past this.
const MAX_POINTS: usize = 60_000;

/// One side of the stereo pair: an image file, cropped to `roi` when the
/// camera is a tile of it (the calibration's pixels are the tile's).
#[derive(Debug, Clone, Copy)]
pub struct StereoSource<'a> {
    pub path: &'a Path,
    pub roi: Option<PixelRect>,
}

/// Core pipeline: parse calibration → rectify → match → render. `sources`
/// and `cams` are `[left, right]`.
pub fn compute(
    export: &serde_json::Value,
    sources: [StereoSource<'_>; 2],
    cams: [usize; 2],
    pose: usize,
    params: &DisparityParams,
) -> Result<DisparityData, String> {
    if params.block_size == 0 || params.block_size.is_multiple_of(2) {
        return Err("block_size must be odd".to_string());
    }
    let s = params.downscale.max(1);

    let rig = calibrated_cameras(&export.to_string())
        .map_err(|e| format!("calibration decode: {e}"))?
        .calibrated_rig()
        .map_err(|e| format!("calibration decode: {e}"))?;
    let n_cams = rig.num_cameras();
    let [cam_a, cam_b] = cams;
    if cam_a >= n_cams || cam_b >= n_cams || cam_a == cam_b {
        return Err(format!(
            "invalid camera pair (cam_a={cam_a}, cam_b={cam_b}, num_cameras={n_cams})"
        ));
    }

    // Rectify the full-resolution images straight into the matching size:
    // `scale` shrinks the rectified intrinsics, so the output is 1/s of the
    // source. The source is prefiltered by the same factor to avoid aliasing.
    let left_src = load_gray(sources[0])?;
    let right_src = load_gray(sources[1])?;
    let (w, h) = (left_src.width() / s, left_src.height() / s);
    if w == 0 || h == 0 {
        return Err("image too small for the chosen downscale".to_string());
    }
    let mut rect_opts = RectifyOptions::default();
    rect_opts.scale = 1.0 / s as f64;
    let rect = rectify(&rig, cams, &rect_opts).map_err(|e| format!("rectify: {e}"))?;
    let rect_left = rect
        .rectify_image(0, &box_filter(&left_src, s)?, w, h)
        .map_err(|e| format!("rectify: {e}"))?;
    let rect_right = rect
        .rectify_image(1, &box_filter(&right_src, s)?, w, h)
        .map_err(|e| format!("rectify: {e}"))?;

    let raw_sizes = [
        (left_src.width(), left_src.height()),
        (right_src.width(), right_src.height()),
    ];
    let window = search_window(export, &rig, &rect, pose, raw_sizes, (w, h));

    let mut opts = BlockMatchOptions::default();
    opts.min_disparity = window.min;
    opts.num_disparities = window.count;
    opts.block_size = params.block_size;
    if params.semi_global {
        opts.semi_global = true;
    } else {
        opts.min_correlation = 0.5;
        opts.uniqueness_ratio = 0.05;
    }
    let disp = match_block(&rect_left, &rect_right, &opts).map_err(|e| format!("match: {e}"))?;

    let valid = disp.data().iter().filter(|v| v.is_finite()).count();
    let density = valid as f64 / (w * h) as f64;
    let (lo, hi) = valid_range(&disp).unwrap_or((0.0, 1.0));
    let (plane_rms, plane_inliers) = planarity_rms(&disp);
    let plane_inlier_fraction = if valid == 0 {
        0.0
    } else {
        plane_inliers as f64 / valid as f64
    };

    // Reproject to metric depth + a 3D point cloud (reference-camera frame).
    let (point_cloud, depth) = reproject(&disp, &rect_left, &rect);

    Ok(DisparityData {
        width: w,
        height: h,
        disparity: disp.data().to_vec(),
        depth,
        left: rect_left.data().iter().map(|&g| f32::from(g)).collect(),
        pair_png: pair_with_epilines_png(&rect_left, &rect_right)?,
        point_cloud,
        metrics: DisparityMetrics {
            density,
            disp_min: lo,
            disp_max: hi,
            plane_rms,
            plane_inliers,
            plane_inlier_fraction,
            baseline_m: rect.baseline(),
            semi_global: params.semi_global,
        },
    })
}

// ---------------------------------------------------------------------------
// Disparity search window
// ---------------------------------------------------------------------------

/// A disparity search range `[min, min + count)`, in matched pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SearchWindow {
    min: i32,
    count: i32,
}

/// Fewest disparities searched (room for the matcher's sub-pixel and
/// uniqueness neighbours on a fronto-parallel board).
const MIN_SEARCH: i32 = 16;

/// The search window of the board at `pose`: its features' disparity range
/// where they are visible in both rectified images
/// ([`board_disparity_range`]), widened by a margin ([`window_around`]).
/// Without a feature visible in both (or without the features in the
/// export), the range around the board origin's depth.
fn search_window(
    export: &serde_json::Value,
    rig: &CalibratedRig,
    rect: &StereoRectification,
    pose: usize,
    raw_sizes: [(usize, usize); 2],
    canvas: (usize, usize),
) -> SearchWindow {
    let rig_se3_target = export
        .get("rig_se3_target")
        .and_then(|v| serde_json::from_value::<Vec<Iso3>>(v.clone()).ok())
        .and_then(|poses| poses.get(pose).copied());
    let board = board_points(export);
    rig_se3_target
        .and_then(|pose| board_disparity_range(rig, rect, &pose, &board, raw_sizes, canvas))
        .and_then(|range| window_around(range, canvas.0))
        .unwrap_or_else(|| {
            // The board origin's depth in the reference frame, 1 m when unknown.
            let z = rig_se3_target
                .map(|p| p.translation.z)
                .filter(|z| z.is_finite() && *z > 0.05)
                .unwrap_or(1.0);
            origin_window(rect.k_rect().fx * rect.baseline() / z)
        })
}

/// The board's feature points (target frame, metres) the calibration
/// observed, from the export's per-feature residuals; empty when it has
/// none.
fn board_points(export: &serde_json::Value) -> Vec<Pt3> {
    export
        .pointer("/diagnostics/per_feature_residuals/target")
        .and_then(|v| v.as_array())
        .map(|features| {
            features
                .iter()
                .filter_map(|f| {
                    let xyz = f.get("target_xyz_m")?.as_array()?;
                    let c = |i: usize| xyz.get(i).and_then(|v| v.as_f64());
                    Some(Pt3::new(c(0)?, c(1)?, c(2)?))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The disparity range (min, max), in rectified pixels of `rect`, of the
/// board points `board` (target frame) at `rig_se3_target`, over the points
/// visible in both cameras: inside each raw image of `raw_sizes` and inside
/// both rectified images of size `canvas`. `None` when none is.
fn board_disparity_range(
    rig: &CalibratedRig,
    rect: &StereoRectification,
    rig_se3_target: &Iso3,
    board: &[Pt3],
    raw_sizes: [(usize, usize); 2],
    canvas: (usize, usize),
) -> Option<(f64, f64)> {
    let k = rect.k_rect();
    let cams = rect.cameras();
    let (cw, ch) = (canvas.0 as f64 - 1.0, canvas.1 as f64 - 1.0);
    // The rectified column of the board point `p_rig` on `side`, if visible.
    let column = |side: usize, p_rig: &Pt3| -> Option<f64> {
        let cam = cams[side];
        let p_cam = rig.cam_se3_rig().get(cam)? * p_rig;
        let raw = rig.model(cam)?.project_point(&p_cam)?;
        let (rw, rh) = (
            raw_sizes[side].0 as f64 - 1.0,
            raw_sizes[side].1 as f64 - 1.0,
        );
        if !(raw.x >= 0.0 && raw.y >= 0.0 && raw.x <= rw && raw.y <= rh) {
            return None;
        }
        let v = rect.rect_r_cam(side) * p_cam.coords;
        if !(v.z.is_finite() && v.z > 0.0) {
            return None;
        }
        let (x, y) = (k.fx * v.x / v.z + k.cx, k.fy * v.y / v.z + k.cy);
        (x >= 0.0 && y >= 0.0 && x <= cw && y <= ch).then_some(x)
    };
    board
        .iter()
        .filter_map(|p| {
            let p_rig = rig_se3_target * p;
            Some(column(0, &p_rig)? - column(1, &p_rig)?)
        })
        .filter(|d| d.is_finite())
        .fold(None, |acc, d| match acc {
            None => Some((d, d)),
            Some((lo, hi)) => Some((f64::min(lo, d), f64::max(hi, d))),
        })
}

/// The search window around the disparity range `(lo, hi)`: widened by 15 %
/// of its span on each side, at least 4 px (the board extends past its
/// outermost features, and the window needs room around the extremes),
/// clamped to positive disparities and the canvas width `width`, and at
/// least [`MIN_SEARCH`] wide. `None` when the range lies outside the canvas.
fn window_around((lo, hi): (f64, f64), width: usize) -> Option<SearchWindow> {
    let margin = (0.15 * (hi - lo)).max(4.0);
    let min = ((lo - margin).floor().max(0.0)) as i32;
    let max = ((hi + margin).ceil().min(width as f64 - 1.0)) as i32;
    if max <= min {
        return None;
    }
    let count = max - min + 1;
    if count >= MIN_SEARCH {
        return Some(SearchWindow { min, count });
    }
    let min = (min - (MIN_SEARCH - count) / 2).max(0);
    Some(SearchWindow {
        min,
        count: MIN_SEARCH,
    })
}

/// The window around a nominal disparity `nominal` (px) when the board's
/// extent is unknown: `[0.6, 1.45]·nominal`.
fn origin_window(nominal: f64) -> SearchWindow {
    SearchWindow {
        min: (nominal * 0.6).round().max(0.0) as i32,
        count: ((nominal * 0.85).round() as i32).max(MIN_SEARCH),
    }
}

// ---------------------------------------------------------------------------
// Image loading
// ---------------------------------------------------------------------------

/// The source's luminance, cropped to its ROI (the camera's tile).
fn load_gray(source: StereoSource<'_>) -> Result<GrayImage, String> {
    let path = source.path;
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut img = image::load_from_memory(&bytes)
        .map_err(|e| format!("decode {}: {e}", path.display()))?
        .to_luma8();
    if let Some(roi) = source.roi {
        let inside = roi.w > 0
            && roi.h > 0
            && roi.x.checked_add(roi.w).is_some_and(|r| r <= img.width())
            && roi.y.checked_add(roi.h).is_some_and(|b| b <= img.height());
        if !inside {
            return Err(format!(
                "roi {}×{} at ({}, {}) is not inside {} ({}×{})",
                roi.w,
                roi.h,
                roi.x,
                roi.y,
                path.display(),
                img.width(),
                img.height()
            ));
        }
        img = image::imageops::crop_imm(&img, roi.x, roi.y, roi.w, roi.h).to_image();
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    GrayImage::new(w, h, img.into_raw()).map_err(|e| format!("decode {}: {e}", path.display()))
}

/// A separable box filter of side `factor` (the anti-aliasing prefilter of a
/// `factor`× reduction); the image keeps its size. `factor == 1` is a copy.
fn box_filter(src: &GrayImage, factor: usize) -> Result<GrayImage, String> {
    if factor <= 1 {
        return Ok(src.clone());
    }
    let (w, h) = (src.width(), src.height());
    // The window of pixel `x` is `[x - lo, x - lo + factor)`, clipped to the image.
    let lo = factor / 2;
    let pass = |input: &[f32], horizontal: bool| -> Vec<f32> {
        let mut out = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let (mut acc, mut n) = (0f32, 0f32);
                for k in 0..factor {
                    let (xx, yy) = if horizontal {
                        ((x + k).checked_sub(lo), Some(y))
                    } else {
                        (Some(x), (y + k).checked_sub(lo))
                    };
                    if let (Some(xx), Some(yy)) = (xx, yy)
                        && xx < w
                        && yy < h
                    {
                        acc += input[yy * w + xx];
                        n += 1.0;
                    }
                }
                out[y * w + x] = acc / n;
            }
        }
        out
    };
    let gray: Vec<f32> = src.data().iter().map(|&v| f32::from(v)).collect();
    let blurred = pass(&pass(&gray, true), false);
    GrayImage::new(
        w,
        h,
        blurred
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect(),
    )
    .map_err(|e| format!("prefilter: {e}"))
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

fn valid_range(d: &DisparityMap) -> Option<(f32, f32)> {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let mut any = false;
    for &v in d.data() {
        if v.is_finite() {
            any = true;
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    any.then_some((lo, hi))
}

/// Robust planar fit `d ≈ a·x + b·y + c`, refit once on inliers (≤3 px).
fn planarity_rms(d: &DisparityMap) -> (Option<f64>, usize) {
    let samples: Vec<(f64, f64, f64)> = (0..d.height())
        .flat_map(|y| (0..d.width()).map(move |x| (x, y)))
        .filter_map(|(x, y)| {
            let v = d.get(x, y);
            v.is_finite().then_some((x as f64, y as f64, v as f64))
        })
        .collect();
    if samples.len() < 3 {
        return (None, samples.len());
    }
    let fit = |pts: &[(f64, f64, f64)]| -> Option<Vec3> {
        let mut ata = Matrix3::<f64>::zeros();
        let mut atb = Vec3::zeros();
        for &(x, y, v) in pts {
            let f = Vec3::new(x, y, 1.0);
            ata += f * f.transpose();
            atb += f * v;
        }
        ata.try_inverse().map(|inv| inv * atb)
    };
    let resid = |c: &Vec3, x: f64, y: f64, v: f64| (v - (c.x * x + c.y * y + c.z)).abs();
    let Some(c0) = fit(&samples) else {
        return (None, samples.len());
    };
    let inliers: Vec<(f64, f64, f64)> = samples
        .iter()
        .copied()
        .filter(|&(x, y, v)| resid(&c0, x, y, v) < 3.0)
        .collect();
    let pts = if inliers.len() >= 3 {
        &inliers
    } else {
        &samples
    };
    let Some(c) = fit(pts) else {
        return (None, pts.len());
    };
    let sum_sq: f64 = pts
        .iter()
        .map(|&(x, y, v)| resid(&c, x, y, v).powi(2))
        .sum();
    let rms = (sum_sq / pts.len() as f64).sqrt();
    (rms.is_finite().then_some(rms), pts.len())
}

// ---------------------------------------------------------------------------
// Reprojection (disparity → metric depth + point cloud)
// ---------------------------------------------------------------------------

/// Reproject the disparity map to metric depth and a 3D point cloud through
/// the rectification: the depth map holds the rectified-frame `Z = f·B / d`
/// (it is indexed by rectified pixels), the cloud the points of
/// [`StereoRectification::point`] in the reference (left) camera's frame,
/// matching the 3D view's axes gizmo. Returns the (grid-subsampled) point
/// cloud and a per-pixel depth map (`NaN` where disparity is invalid).
fn reproject(
    disp: &DisparityMap,
    rect_left: &GrayImage,
    rect: &StereoRectification,
) -> (PointCloud, Vec<f32>) {
    let (w, h) = (disp.width(), disp.height());
    let f_b = (rect.k_rect().fx * rect.baseline()) as f32;

    let mut depth = vec![f32::NAN; w * h];
    // Grid subsample so the rendered cloud stays under MAX_POINTS.
    let step = (((w * h) as f64 / MAX_POINTS as f64).sqrt().ceil() as usize).max(1);
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let d = disp.get(x, y);
            if !(d.is_finite() && d > 0.0) {
                continue;
            }
            depth[y * w + x] = f_b / d;
            if x % step == 0 && y % step == 0 {
                let Some(p) = rect.point(&Pt2::new(x as f64, y as f64), f64::from(d)) else {
                    continue;
                };
                positions.extend([p.x as f32, p.y as f32, p.z as f32]);
                let g = rect_left.get(x, y) as f32 / 255.0;
                colors.extend([g, g, g]);
            }
        }
    }
    let count = positions.len() / 3;
    (
        PointCloud {
            positions,
            colors,
            count,
        },
        depth,
    )
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// Rectified left | right side-by-side with shared horizontal epipolar lines.
fn pair_with_epilines_png(left: &GrayImage, right: &GrayImage) -> Result<Vec<u8>, String> {
    let (w, h) = (left.width(), left.height());
    let gap = 6usize;
    let total_w = w * 2 + gap;
    let mut rgb = vec![[255u8, 255, 255]; total_w * h];
    for y in 0..h {
        for x in 0..w {
            let l = left.get(x, y);
            rgb[y * total_w + x] = [l, l, l];
            let r = right.get(x, y);
            rgb[y * total_w + w + gap + x] = [r, r, r];
        }
    }
    let step = (h / 12).max(1);
    let mut yy = step;
    while yy < h {
        for x in 0..total_w {
            rgb[yy * total_w + x] = [40, 220, 90];
        }
        yy += step;
    }
    rgb_to_png(total_w, h, &rgb)
}

fn rgb_to_png(w: usize, h: usize, rgb: &[[u8; 3]]) -> Result<Vec<u8>, String> {
    let flat: Vec<u8> = rgb.iter().flat_map(|p| p.iter().copied()).collect();
    let img =
        image::RgbImage::from_raw(w as u32, h as u32, flat).ok_or("rgb buffer size mismatch")?;
    crate::images::encode(
        &image::DynamicImage::ImageRgb8(img),
        image::ImageFormat::Png,
    )
    .map_err(|e| e.message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sources<'a>(a: &'a Path, b: &'a Path) -> [StereoSource<'a>; 2] {
        [
            StereoSource { path: a, roi: None },
            StereoSource { path: b, roi: None },
        ]
    }

    // -- the search window ---------------------------------------------------

    use vision_calibration::core::{
        BrownConrady5, FxFyCxCy, Uncertainty, make_pinhole_camera, pinhole_camera_params,
    };
    use vision_calibration::nalgebra::{Translation3, UnitQuaternion, Vector3};

    const RAW: (usize, usize) = (640, 480);

    /// A two-camera rig with barrel distortion: camera 1 is 12 cm along the
    /// baseline and, when `rolled`, turned 35° about its optical axis with
    /// the baseline 3 cm out of the image row (a strongly rolled pair).
    fn rig(rolled: bool) -> CalibratedRig {
        let k = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
        };
        let distortion = BrownConrady5 {
            k1: -0.1,
            iters: 30,
            ..Default::default()
        };
        let camera = pinhole_camera_params(&make_pinhole_camera(k, distortion));
        let right = if rolled {
            Iso3::from_parts(
                Translation3::new(-0.12, 0.03, 0.01),
                UnitQuaternion::from_euler_angles(0.02, -0.03, 35f64.to_radians()),
            )
        } else {
            Iso3::translation(-0.12, 0.0, 0.0)
        };
        CalibratedRig::new(
            vec![camera.clone(), camera],
            vec![Iso3::identity(), right],
            Uncertainty::default(),
        )
        .unwrap()
    }

    /// A 12 × 9 board of 6 mm pitch, its centre on the target origin.
    fn board() -> Vec<Pt3> {
        (0..12)
            .flat_map(|i| {
                (0..9)
                    .map(move |j| Pt3::new((i as f64 - 5.5) * 0.006, (j as f64 - 4.0) * 0.006, 0.0))
            })
            .collect()
    }

    /// The board slanted 30° about the vertical, its centre at `centre`.
    fn board_pose(centre: Vector3<f64>) -> Iso3 {
        Iso3::from_parts(
            Translation3::from(centre),
            UnitQuaternion::from_euler_angles(0.0, 30f64.to_radians(), 0.0),
        )
    }

    fn rectified(rig: &CalibratedRig) -> StereoRectification {
        let mut opts = RectifyOptions::default();
        opts.scale = 0.5;
        rectify(rig, [0, 1], &opts).unwrap()
    }

    /// The disparity of a point (rig frame) from its depth in the rectified
    /// frame, `fx·B / Z` — independent of the image projection.
    fn depth_disparity(rect: &StereoRectification, p_rig: &Pt3) -> f64 {
        let z = (rect.rect_r_cam(0) * p_rig.coords).z;
        rect.k_rect().fx * rect.baseline() / z
    }

    #[test]
    fn the_window_spans_the_boards_disparities_on_a_plain_and_a_rolled_pair() {
        for rolled in [false, true] {
            let rig = rig(rolled);
            let rect = rectified(&rig);
            let canvas = (RAW.0 / 2, RAW.1 / 2);
            let pose = board_pose(Vector3::new(0.05, 0.0, 0.4));
            let (lo, hi) = board_disparity_range(&rig, &rect, &pose, &board(), [RAW, RAW], canvas)
                .expect("the whole board is in view");
            // The whole board is in both images: its range is the depth's.
            let truth: Vec<f64> = board()
                .iter()
                .map(|p| depth_disparity(&rect, &(pose * p)))
                .collect();
            let (tlo, thi) = truth
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &d| {
                    (a.min(d), b.max(d))
                });
            assert!(
                (lo - tlo).abs() < 1e-6 && (hi - thi).abs() < 1e-6,
                "rolled={rolled}: range {lo:.3}..{hi:.3}, from depth {tlo:.3}..{thi:.3}"
            );
            // The slanted board spans a real range; the window holds it
            // with a margin of 15 % of the span, at least 4 px.
            assert!(hi - lo > 8.0, "rolled={rolled}: span {}", hi - lo);
            let w = window_around((lo, hi), canvas.0).unwrap();
            let margin = (0.15 * (hi - lo)).max(4.0);
            assert!(f64::from(w.min) <= lo - margin + 1e-9, "{w:?}");
            assert!(f64::from(w.min) > lo - margin - 1.0, "{w:?}");
            let top = f64::from(w.min + w.count - 1);
            assert!(
                top >= hi + margin - 1e-9 && top < hi + margin + 1.0,
                "{w:?}"
            );
        }
    }

    #[test]
    fn only_board_points_seen_in_both_images_set_the_window() {
        let rig = rig(true);
        let rect = rectified(&rig);
        let canvas = (RAW.0 / 2, RAW.1 / 2);
        // A board partly out of the right image (whose view starts 12 cm to
        // the right): part of it is not seen by both, so the range is
        // narrower than the whole board's.
        let pose = board_pose(Vector3::new(-0.04, 0.0, 0.4));
        let whole = board()
            .iter()
            .map(|p| depth_disparity(&rect, &(pose * p)))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), d| {
                (a.min(d), b.max(d))
            });
        let (lo, hi) =
            board_disparity_range(&rig, &rect, &pose, &board(), [RAW, RAW], canvas).unwrap();
        assert!(lo >= whole.0 - 1e-9 && hi <= whole.1 + 1e-9);
        assert!(
            hi - lo < 0.8 * (whole.1 - whole.0),
            "{lo}..{hi} of {whole:?}"
        );

        // A board behind the cameras has no visible point.
        let behind = board_pose(Vector3::new(0.0, 0.0, -0.4));
        assert_eq!(
            board_disparity_range(&rig, &rect, &behind, &board(), [RAW, RAW], canvas),
            None
        );
    }

    #[test]
    fn without_a_visible_board_the_window_follows_the_origins_depth() {
        let rig = rig(false);
        let rect = rectified(&rig);
        let canvas = (RAW.0 / 2, RAW.1 / 2);
        let pose = board_pose(Vector3::new(0.0, 0.0, 0.4));
        let export = |features: serde_json::Value| {
            serde_json::json!({
                "rig_se3_target": [pose],
                "diagnostics": {"per_feature_residuals": {"target": features}},
            })
        };
        let nominal = rect.k_rect().fx * rect.baseline() / 0.4;
        let fallback = origin_window(nominal);
        assert_eq!(fallback.min, (0.6 * nominal).round() as i32);
        // No features in the export, or none in view: the origin's depth.
        let none = export(serde_json::json!([]));
        assert_eq!(
            search_window(&none, &rig, &rect, 0, [RAW, RAW], canvas),
            fallback
        );
        let far = export(serde_json::json!([{"target_xyz_m": [5.0, 5.0, 0.0]}]));
        assert_eq!(
            search_window(&far, &rig, &rect, 0, [RAW, RAW], canvas),
            fallback
        );
        // With the board's features, the window is the board's.
        let features: Vec<_> = board()
            .iter()
            .map(|p| serde_json::json!({"target_xyz_m": [p.x, p.y, p.z]}))
            .collect();
        let with_board = export(serde_json::Value::Array(features));
        let w = search_window(&with_board, &rig, &rect, 0, [RAW, RAW], canvas);
        let (lo, hi) =
            board_disparity_range(&rig, &rect, &pose, &board(), [RAW, RAW], canvas).unwrap();
        assert_eq!(Some(w), window_around((lo, hi), canvas.0));
        assert_ne!(w, fallback);
    }

    #[test]
    fn the_window_is_clamped_and_never_narrower_than_the_minimum() {
        // A fronto-parallel board: 4 px each side, widened to 16.
        let w = window_around((50.2, 50.4), 320).unwrap();
        assert_eq!(w.count, MIN_SEARCH);
        assert!(w.min <= 46 && w.min + w.count > 54, "{w:?}");
        // Clamped at zero and at the canvas.
        assert_eq!(window_around((1.0, 30.0), 320).unwrap().min, 0);
        let edge = window_around((280.0, 330.0), 320).unwrap();
        assert_eq!(edge.min + edge.count - 1, 319);
        // A range beyond the canvas has no window.
        assert_eq!(window_around((400.0, 420.0), 320), None);
    }

    // -- tiled cameras -------------------------------------------------------

    /// Two cameras that are tiles of one file, with their ROIs, match exactly
    /// as the two files do: the calibration's pixels are the tile's.
    #[test]
    fn tiles_of_one_file_match_as_separate_files() {
        let project =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../e2e/fixtures/library/rig-demo");
        let export: serde_json::Value = serde_json::from_reader(
            std::fs::File::open(project.join("runs/run-001/export.json")).unwrap(),
        )
        .unwrap();
        let (pa, pb) = (
            project.join("images/cam0_view0.png"),
            project.join("images/cam1_view0.png"),
        );
        let (a, b) = (
            image::open(&pa).unwrap().to_luma8(),
            image::open(&pb).unwrap().to_luma8(),
        );
        // One 2-tile frame: camera 1 to the right of camera 0, offset in
        // both axes, on a textured background.
        let (ra, rb) = (
            PixelRect::new(5, 3, a.width(), a.height()),
            PixelRect::new(a.width() + 13, 9, b.width(), b.height()),
        );
        let mut tiled = image::GrayImage::from_fn(rb.x + rb.w + 4, rb.y + rb.h + 6, |x, y| {
            image::Luma([((x * 37 + y * 11) % 251) as u8])
        });
        image::imageops::replace(&mut tiled, &a, ra.x.into(), ra.y.into());
        image::imageops::replace(&mut tiled, &b, rb.x.into(), rb.y.into());
        let dir = tempfile::tempdir().unwrap();
        let tiled_path = dir.path().join("frame.png");
        tiled.save(&tiled_path).unwrap();

        let params = DisparityParams {
            block_size: 5,
            semi_global: true,
            downscale: 1,
        };
        let separate = compute(&export, sources(&pa, &pb), [0, 1], 0, &params).unwrap();
        let from_tiles = compute(
            &export,
            [
                StereoSource {
                    path: &tiled_path,
                    roi: Some(ra),
                },
                StereoSource {
                    path: &tiled_path,
                    roi: Some(rb),
                },
            ],
            [0, 1],
            0,
            &params,
        )
        .unwrap();
        assert!(separate.metrics.density > 0.05, "{:?}", separate.metrics);
        assert_eq!(
            (from_tiles.width, from_tiles.height),
            (separate.width, separate.height)
        );
        let bits = |d: &[f32]| d.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&from_tiles.disparity), bits(&separate.disparity));

        // A ROI outside the file is refused.
        let outside = PixelRect::new(rb.x, rb.y, rb.w + 100, rb.h);
        let err = compute(
            &export,
            [
                StereoSource {
                    path: &tiled_path,
                    roi: Some(ra),
                },
                StereoSource {
                    path: &tiled_path,
                    roi: Some(outside),
                },
            ],
            [0, 1],
            0,
            &params,
        )
        .unwrap_err();
        assert!(err.contains("not inside"), "{err}");
    }

    /// End-to-end: the actual command pipeline on the committed `data/stereo`
    /// rig must rectify, dense-match, and recover a coherent planar board.
    /// Skips gracefully if the committed dataset is absent.
    #[test]
    fn compute_disparity_recovers_board_on_committed_rig() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../data/stereo");
        let export_path = dir.join("viewer_export.json");
        if !export_path.exists() {
            eprintln!("skipping: {} absent", export_path.display());
            return;
        }
        let export: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(&export_path).unwrap()).unwrap();
        let pa = dir.join("imgs/leftcamera/Im_L_1.png");
        let pb = dir.join("imgs/rightcamera/Im_R_1.png");
        let params = DisparityParams {
            block_size: 11,
            semi_global: true,
            downscale: 4,
        };
        let res =
            compute(&export, sources(&pa, &pb), [0, 1], 0, &params).expect("compute disparity");

        let m = &res.metrics;
        assert!(m.density > 0.1, "density too low: {}", m.density);
        assert!(m.plane_inliers > 1000, "few inliers: {}", m.plane_inliers);
        let plane_rms = m
            .plane_rms
            .expect("calibrated stereo pair should yield finite planarity RMS");
        assert!(plane_rms < 2.0, "planarity RMS too high: {plane_rms}");
        assert!(m.baseline_m > 0.0);
        assert!(m.semi_global);
        let pixels = res.width * res.height;
        assert_eq!(
            (res.disparity.len(), res.depth.len(), res.left.len()),
            (pixels, pixels, pixels)
        );
        assert!(res.pair_png.starts_with(b"\x89PNG"));

        // Point cloud: reprojected board points cluster near the calibrated
        // board depth (~0.5 m) in the reference frame.
        let pc = &res.point_cloud;
        assert!(pc.count > 1000, "few cloud points: {}", pc.count);
        assert_eq!(pc.positions.len(), pc.count * 3);
        assert_eq!(pc.colors.len(), pc.count * 3);
        let mean_z: f32 = pc.positions.iter().skip(2).step_by(3).sum::<f32>() / pc.count as f32;
        assert!(
            (0.3..0.9).contains(&mean_z),
            "mean reprojected depth off: {mean_z} m"
        );
    }
}
