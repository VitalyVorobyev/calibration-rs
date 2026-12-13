//! Supporting evidence with truth: rendered chessboards over a grid of
//! square sizes, blur widths and perspective, each localizer's corners
//! against the rendered ones. Rendered images favour no real lens or
//! sensor; the real-data tests decide, this only shows the trends.

use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result};
use image::{GrayImage, Luma};
use nalgebra::{Matrix3, Rotation3, Vector3};
use serde::Serialize;
use vision_calibration_core::RunControl;
use vision_calibration_dataset::DatasetSpec;
use vision_calibration_pipeline::dataset_runner::{Detection, build_planar_input};

use super::variant::Variant;

/// Interior corners of the rendered board.
const ROWS: usize = 7;
const COLS: usize = 9;
/// Gray levels of the dark and light squares, and the noise σ.
const DARK: f64 = 40.0;
const LIGHT: f64 = 210.0;
const NOISE: f64 = 2.0;
/// Images per cell (subpixel placements and noise draws).
const IMAGES: usize = 6;

/// One cell of the sweep for one localizer.
#[derive(Debug, Clone, Serialize)]
pub struct SynthCell {
    /// The localizer.
    pub variant: String,
    /// Projected square size at the board centre, px.
    pub square_px: f64,
    /// Gaussian blur σ, px.
    pub blur_px: f64,
    /// Board tilt, degrees.
    pub tilt_deg: f64,
    /// Corners found of those rendered.
    pub found: usize,
    /// Corners rendered.
    pub rendered: usize,
    /// RMS error about each image's mean offset, px.
    pub rms_px: Option<f64>,
    /// Length of the mean offset over the cell, px.
    pub bias_px: Option<f64>,
}

fn splitmix(z: &mut u64) -> f64 {
    *z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn gauss(z: &mut u64) -> f64 {
    let (u, v) = (splitmix(z).max(1e-300), splitmix(z));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Separable Gaussian blur of a row-major `w × h` buffer.
fn blur(buf: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f64> = (-r..=r)
        .map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = k.iter().sum();
    let pass = |src: &[f64], horizontal: bool| -> Vec<f64> {
        let mut out = vec![0.0; src.len()];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (i, kv) in k.iter().enumerate() {
                    let d = i as isize - r;
                    let (sx, sy) = if horizontal {
                        ((x as isize + d).clamp(0, w as isize - 1) as usize, y)
                    } else {
                        (x, (y as isize + d).clamp(0, h as isize - 1) as usize)
                    };
                    acc += kv * src[sy * w + sx];
                }
                out[y * w + x] = acc / sum;
            }
        }
        out
    };
    pass(&pass(buf, true), false)
}

/// Render one board: the image and its interior corners (pixel centres at
/// integer coordinates).
fn render(
    square_px: f64,
    blur_px: f64,
    tilt_deg: f64,
    seed: &mut u64,
) -> (GrayImage, Vec<[f64; 2]>) {
    // Board coordinates in squares, origin at the board centre; the
    // camera 12 squares away, focal length so a square is `square_px`.
    let (sw, sh) = ((COLS + 1) as f64, (ROWS + 1) as f64);
    let z = 12.0;
    let f = square_px * z;
    let rot = Rotation3::from_axis_angle(&Vector3::z_axis(), 0.35)
        * Rotation3::from_axis_angle(&Vector3::x_axis(), tilt_deg.to_radians());
    let r = rot.matrix();
    let pose = Matrix3::from_columns(&[
        r.column(0).into_owned(),
        r.column(1).into_owned(),
        Vector3::new(0.0, 0.0, z),
    ]);
    let project = |h: &Matrix3<f64>, u: f64, v: f64| {
        let p = h * Vector3::new(u, v, 1.0);
        [p.x / p.z, p.y / p.z]
    };
    let k0 = Matrix3::new(f, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 1.0);
    let outline: Vec<[f64; 2]> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .iter()
        .map(|(a, b)| project(&(k0 * pose), a * (sw / 2.0 + 1.0), b * (sh / 2.0 + 1.0)))
        .collect();
    let (min_x, max_x) = outline.iter().fold((f64::MAX, f64::MIN), |(lo, hi), p| {
        (lo.min(p[0]), hi.max(p[0]))
    });
    let (min_y, max_y) = outline.iter().fold((f64::MAX, f64::MIN), |(lo, hi), p| {
        (lo.min(p[1]), hi.max(p[1]))
    });
    let margin = 2.0 * square_px + 8.0;
    let (w, h) = (
        (max_x - min_x + 2.0 * margin).ceil() as usize,
        (max_y - min_y + 2.0 * margin).ceil() as usize,
    );
    let (cx, cy) = (
        margin - min_x + splitmix(seed),
        margin - min_y + splitmix(seed),
    );
    let hmat = Matrix3::new(f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0) * pose;
    let inv = hmat
        .try_inverse()
        .expect("the board homography is invertible");
    const SS: usize = 4;
    let mut buf = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for sy in 0..SS {
                for sx in 0..SS {
                    let px = x as f64 - 0.5 + (sx as f64 + 0.5) / SS as f64;
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / SS as f64;
                    let [u, v] = project(&inv, px, py);
                    let (bu, bv) = (u + sw / 2.0, v + sh / 2.0);
                    let dark = (0.0..sw).contains(&bu)
                        && (0.0..sh).contains(&bv)
                        && (bu.floor() as i64 + bv.floor() as i64) % 2 == 0;
                    acc += if dark { DARK } else { LIGHT };
                }
            }
            buf[y * w + x] = acc / (SS * SS) as f64;
        }
    }
    let buf = if blur_px > 0.0 {
        blur(&buf, w, h, blur_px)
    } else {
        buf
    };
    let mut img = GrayImage::new(w as u32, h as u32);
    for (i, p) in img.pixels_mut().enumerate() {
        *p = Luma([(buf[i] + NOISE * gauss(seed)).round().clamp(0.0, 255.0) as u8]);
    }
    let corners = (1..=ROWS)
        .flat_map(|j| (1..=COLS).map(move |i| (i, j)))
        .map(|(i, j)| project(&hmat, i as f64 - sw / 2.0, j as f64 - sh / 2.0))
        .collect();
    (img, corners)
}

/// Run the sweep, rendering into `dir`.
pub fn sweep(variants: &[Variant], dir: &Path) -> Result<Vec<SynthCell>> {
    let mut cells = Vec::new();
    for &square_px in &[6.0, 9.0, 14.0, 24.0] {
        for &blur_px in &[0.5, 1.0, 2.0, 3.0] {
            for &tilt_deg in &[0.0, 50.0] {
                let mut seed = (square_px * 1e4 + blur_px * 100.0 + tilt_deg) as u64;
                let cell_dir = dir.join(format!("s{square_px}_b{blur_px}_t{tilt_deg}"));
                std::fs::create_dir_all(&cell_dir)?;
                let mut truth = Vec::new();
                for i in 0..IMAGES {
                    let (img, corners) = render(square_px, blur_px, tilt_deg, &mut seed);
                    img.save(cell_dir.join(format!("{i:02}.png")))?;
                    truth.push(corners);
                }
                for &variant in variants {
                    cells.push(score(
                        variant, &cell_dir, &truth, square_px, blur_px, tilt_deg,
                    )?);
                }
            }
        }
    }
    Ok(cells)
}

fn score(
    variant: Variant,
    dir: &Path,
    truth: &[Vec<[f64; 2]>],
    square_px: f64,
    blur_px: f64,
    tilt_deg: f64,
) -> Result<SynthCell> {
    let mut spec: DatasetSpec = serde_json::from_value(serde_json::json!({
        "version": 1,
        "topology": "planar_intrinsics",
        "cameras": [{ "id": "synth", "images": { "kind": "glob", "pattern": "*.png" } }],
        "target": { "kind": "chessboard", "rows": ROWS, "cols": COLS, "square_size_m": 0.01 },
        "detector": { "min_features_per_view": 4 }
    }))
    .context("synthetic manifest")?;
    variant.apply(&mut spec)?;
    let built = build_planar_input(&spec, dir, Detection::Uncached, &RunControl::default());
    let (mut errs, mut mean_all, mut found) = (Vec::new(), [0.0f64; 2], 0usize);
    if let Ok(built) = built {
        for (view, path) in built.input.views.iter().zip(&built.view_paths) {
            let idx: usize = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse().ok())
                .context("rendered image name")?;
            let corners = &truth[idx];
            let mut offsets = Vec::new();
            for u in &view.obs.points_2d {
                let nearest = corners
                    .iter()
                    .map(|c| [u.x - c[0], u.y - c[1]])
                    .min_by(|a, b| a[0].hypot(a[1]).total_cmp(&b[0].hypot(b[1])))
                    .context("no corners")?;
                if nearest[0].hypot(nearest[1]) < 0.4 * square_px {
                    offsets.push(nearest);
                }
            }
            if offsets.is_empty() {
                continue;
            }
            found += offsets.len();
            let n = offsets.len() as f64;
            let mean = offsets
                .iter()
                .fold([0.0; 2], |m, o| [m[0] + o[0] / n, m[1] + o[1] / n]);
            mean_all = [mean_all[0] + mean[0], mean_all[1] + mean[1]];
            errs.extend(
                offsets
                    .iter()
                    .map(|o| (o[0] - mean[0]).hypot(o[1] - mean[1])),
            );
        }
    }
    let views = truth.len() as f64;
    Ok(SynthCell {
        variant: variant.to_string(),
        square_px,
        blur_px,
        tilt_deg,
        found,
        rendered: truth.iter().map(Vec::len).sum(),
        rms_px: (!errs.is_empty())
            .then(|| (errs.iter().map(|e| e * e).sum::<f64>() / errs.len() as f64).sqrt()),
        bias_px: (found > 0).then(|| (mean_all[0] / views).hypot(mean_all[1] / views)),
    })
}

/// The sweep as Markdown: per tilt, rows square size × blur, a column per
/// localizer with `rms (found %)`.
pub fn markdown(cells: &[SynthCell]) -> String {
    let mut variants: Vec<&str> = Vec::new();
    for c in cells {
        if !variants.contains(&c.variant.as_str()) {
            variants.push(&c.variant);
        }
    }
    let mut out = String::from(
        "# Rendered chessboards: RMS error about each image's mean offset, px (corners found)\n\n",
    );
    for tilt in [0.0, 50.0] {
        let _ = writeln!(out, "## Tilt {tilt}°\n");
        out.push_str("| square px | blur σ px |");
        for v in &variants {
            let _ = write!(out, " {v} |");
        }
        out.push_str("\n|---|---|");
        out.push_str(&"---|".repeat(variants.len()));
        out.push('\n');
        let mut keys: Vec<(f64, f64)> = cells
            .iter()
            .filter(|c| c.tilt_deg == tilt)
            .map(|c| (c.square_px, c.blur_px))
            .collect();
        keys.dedup();
        for (s, b) in keys {
            let _ = write!(out, "| {s} | {b} |");
            for v in &variants {
                let cell = cells.iter().find(|c| {
                    c.variant == *v && c.square_px == s && c.blur_px == b && c.tilt_deg == tilt
                });
                let text = cell.map_or("–".to_owned(), |c| match c.rms_px {
                    Some(r) => format!("{r:.3} ({}%)", 100 * c.found / c.rendered.max(1)),
                    None => "lost".to_owned(),
                });
                let _ = write!(out, " {text} |");
            }
            out.push('\n');
        }
        out.push('\n');
    }
    out
}
