//! Ring-centre covariance weighting through the dataset runner.
//!
//! - **End to end, rendered.** A coded ring grid rendered by `ringgrid`,
//!   warped into six blurred views of an ideal pinhole camera, detected with
//!   photometric centres: with `detector.ringgrid.covariance` every
//!   observation carries its centre's covariance and the calibration reports
//!   σ̂₀; without it the same markers, at the same pixels, carry none. With
//!   ellipse centres the setting is refused before any image is read.
//! - **Monte Carlo, structured covariances.** Ring centres whose stated
//!   covariance has the photometric fit's structure: a statistical part that
//!   grows with the blur, which grows across the image as under a tilted
//!   focal plane, elongated along the blur gradient, plus the outer product
//!   of the blur-gradient displacement. Their noise is drawn from that
//!   covariance and the features enter the runner through its detection
//!   cache under a ring-grid manifest with the covariance on. The whitened
//!   calibration's stated σ of every camera parameter must match the
//!   Monte-Carlo scatter, `σ̂₀` must be about 1, and the whitened solve must
//!   be more accurate than the one that weighs every centre alike.
//!
//! The Monte-Carlo gate is ignored in the default (debug) run:
//! `cargo test --release -p vision-calibration-pipeline --test dataset_ringgrid_covariance -- --ignored --nocapture`.

#![allow(missing_docs)]

use std::path::Path;

use nalgebra::{Matrix2, Matrix3, Rotation3, Translation3, UnitQuaternion, Vector2, Vector3};
use serde_json::json;
use vision_calibration_core::{
    BrownConrady5, CameraParams, DistortionParams, FxFyCxCy, Iso3, NoiseLevel, PinholeCamera, Pt3,
    ResidualKind, RunControl, Uncertainty, make_pinhole_camera,
};
use vision_calibration_dataset::DatasetSpec;
use vision_calibration_detect::{
    CacheKey, CachedFeatures, DetectionCache, DetectorConfig, Feature, FsDetectionCache,
    RinggridCenterMethod, RinggridConfig, RinggridCovariance,
};
use vision_calibration_pipeline::dataset_runner::{Detection, RunError, build_planar_input};
use vision_calibration_pipeline::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsInput, PlanarIntrinsicsProblem, run_calibration,
};
use vision_calibration_pipeline::session::CalibrationSession;

// ── End to end on rendered views ─────────────────────────────────────────────

const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;
const FOCAL: f64 = 600.0;
/// The render's resolution; the views sample it at about 2.4 px/mm, so the
/// source is four times finer than the views.
const DPI: f32 = 250.0;
/// The views' Gaussian blur, px: the photometric fit models a blurred
/// marker and declines much sharper ones.
const BLUR_PX: f32 = 1.5;

fn board_json() -> serde_json::Value {
    json!({
        "kind": "ringgrid", "pitch_m": 0.02, "rows": 5, "long_row_cols": 5,
        "marker_outer_radius_m": 0.006, "marker_inner_radius_m": 0.003,
        "marker_ring_width_m": 0.001,
    })
}

/// The rendered board, its pixel size in metres and the pixel of the board
/// frame's origin.
fn render_board() -> (image::GrayImage, f64, [f64; 2]) {
    let layout = ringgrid::TargetLayout::coded_hex(20.0, 5, 5, 6.0, 3.0, 1.0).expect("layout");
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
    (image, 1e-3 / px_per_mm, origin)
}

/// The board seen with the given pose, blurred, as a `WIDTH × HEIGHT` image.
fn render_view(
    board: &(image::GrayImage, f64, [f64; 2]),
    (rx, ry, rz, distance): (f64, f64, f64, f64),
) -> image::GrayImage {
    let (src, metres_per_px, origin) = board;
    let r = Rotation3::from_euler_angles(rx, ry, rz);
    let k = Matrix3::new(
        FOCAL,
        0.0,
        f64::from(WIDTH) / 2.0,
        0.0,
        FOCAL,
        f64::from(HEIGHT) / 2.0,
        0.0,
        0.0,
        1.0,
    );
    let cols = r.matrix().fixed_columns::<2>(0);
    let t = Vector3::new(0.0, 0.0, distance);
    let h = k * Matrix3::from_columns(&[cols.column(0).into(), cols.column(1).into(), t]);
    let h_inv = h.try_inverse().expect("invertible homography");
    let (w, hgt) = src.dimensions();
    // Average 4 × 4 samples per pixel: the source is finer than the view.
    let view = image::GrayImage::from_fn(WIDTH, HEIGHT, |u, v| {
        let mut sum = 0.0;
        for sy in 0..4 {
            for sx in 0..4 {
                let p = h_inv
                    * Vector3::new(
                        f64::from(u) + (f64::from(sx) + 0.5) / 4.0 - 0.5,
                        f64::from(v) + (f64::from(sy) + 0.5) / 4.0 - 0.5,
                        1.0,
                    );
                let (x, y) = (
                    p.x / p.z / metres_per_px + origin[0],
                    p.y / p.z / metres_per_px + origin[1],
                );
                sum += if x < 0.0 || y < 0.0 || x >= f64::from(w - 1) || y >= f64::from(hgt - 1) {
                    255.0
                } else {
                    f64::from(src.get_pixel(x.round() as u32, y.round() as u32)[0])
                };
            }
        }
        image::Luma([(sum / 16.0).round() as u8])
    });
    image::imageops::blur(&view, BLUR_PX)
}

fn write_views(dir: &Path) -> Vec<String> {
    let board = render_board();
    let poses = [
        (0.0, 0.0, 0.0, 0.26),
        (0.30, 0.0, 0.1, 0.25),
        (-0.30, 0.1, -0.1, 0.26),
        (0.1, 0.35, 0.0, 0.27),
        (-0.1, -0.35, 0.2, 0.26),
        (0.25, -0.25, -0.2, 0.25),
    ];
    poses
        .iter()
        .enumerate()
        .map(|(i, &pose)| {
            let name = format!("view{i}.png");
            render_view(&board, pose)
                .save(dir.join(&name))
                .expect("write view");
            name
        })
        .collect()
}

fn spec(files: &[String], detector: serde_json::Value) -> DatasetSpec {
    serde_json::from_value(json!({
        "version": 1,
        "topology": "planar_intrinsics",
        "cameras": [{ "id": "cam0", "images": { "kind": "list", "paths": files } }],
        "target": board_json(),
        "detector": detector,
    }))
    .expect("manifest")
}

fn reprojection_noise(uncertainty: &Uncertainty) -> NoiseLevel {
    let Uncertainty::Available(cov) = uncertainty else {
        panic!("no parameter covariance: {uncertainty:?}");
    };
    cov.noise
        .iter()
        .find(|n| n.kind == ResidualKind::Reprojection)
        .expect("a reprojection noise level")
        .level
}

fn calibrate(
    input: PlanarIntrinsicsInput,
) -> vision_calibration_pipeline::planar_intrinsics::PlanarIntrinsicsExport {
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_input(input).unwrap();
    session
        .set_config(PlanarIntrinsicsConfig::default())
        .unwrap();
    run_calibration(&mut session).unwrap();
    session.export().unwrap()
}

#[test]
fn ring_centre_covariance_in_the_manifest_whitens_the_calibration() {
    let dir = tempfile::tempdir().unwrap();
    let files = write_views(dir.path());
    let cache = FsDetectionCache::new(dir.path().join("cache"));
    let run = |detector| {
        build_planar_input(
            &spec(&files, detector),
            dir.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap()
    };

    // Photometric centres without the covariance: none attached, residual
    // noise in pixels; every centre carries its measured blur.
    let off = run(json!({ "ringgrid": { "center_method": "photometric" } }));
    assert!(off.usable_views >= 5, "{} usable views", off.usable_views);
    for view in &off.input.views {
        assert!(view.obs.covariances().is_none());
        for i in 0..view.obs.len() {
            let blur = view.obs.blur(i).expect("a photometric centre's blur");
            let [xx, _, yy] = blur.psf_px();
            let sigma = (0.5 * (xx + yy)).sqrt();
            assert!((0.8..3.0).contains(&sigma), "blur σ {sigma} px");
        }
    }
    assert!(matches!(
        reprojection_noise(&calibrate(off.input.clone()).uncertainty),
        NoiseLevel::Sigma(_)
    ));

    // With it: the same markers at the same pixels, each with a covariance;
    // the noise is σ̂₀.
    let on = run(json!({ "ringgrid": { "center_method": "photometric", "covariance": {} } }));
    assert_eq!(on.usable_views, off.usable_views);
    for (a, b) in on.input.views.iter().zip(&off.input.views) {
        assert_eq!(a.obs.points_2d, b.obs.points_2d);
        assert_eq!(a.obs.points_3d, b.obs.points_3d);
        let cov = a.obs.covariances().expect("covariances attached");
        assert!(
            cov.iter().all(|c| c.xx().max(c.yy()).sqrt() < 0.5),
            "{cov:?}"
        );
    }
    let NoiseLevel::Sigma0(sigma0) = reprojection_noise(&calibrate(on.input).uncertainty) else {
        panic!("a whitened calibration reports σ̂₀");
    };
    assert!(sigma0.is_finite() && sigma0 > 0.0, "σ̂₀ = {sigma0}");
}

#[test]
fn ring_centre_covariance_with_ellipse_centres_fails_before_detection() {
    let dir = tempfile::tempdir().unwrap();
    let cache = FsDetectionCache::new(dir.path().join("cache"));
    for detector in [
        json!({ "ringgrid": { "covariance": {} } }),
        json!({ "ringgrid": { "center_method": "ellipse", "covariance": {} } }),
    ] {
        // The image does not exist: only a check made before any I/O gets
        // here.
        let err = build_planar_input(
            &spec(&["missing.png".to_string()], detector),
            dir.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap_err();
        match err {
            RunError::Validation(e) => {
                assert!(e.to_string().contains("ringgrid.covariance"), "{e}");
            }
            RunError::InvalidTargetConfig { message } => {
                assert!(message.contains("ringgrid.covariance"), "{message}");
            }
            other => panic!("expected a typed config error, got {other:?}"),
        }
    }
}

// ── Monte Carlo with the photometric fit's covariance structure ─────────────

/// SplitMix64 of a key.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A standard normal pair keyed by `parts`.
fn gauss2(parts: &[u64]) -> Vector2<f64> {
    let key = |k: u64| {
        let h = parts.iter().fold(0x5EED_u64 ^ k, |h, &p| mix(h ^ mix(p)));
        ((mix(h) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (u, v) = (key(0), key(1));
    let r = (-2.0 * u.ln()).sqrt();
    let a = std::f64::consts::TAU * v;
    Vector2::new(r * a.cos(), r * a.sin())
}

const MC_HEIGHT: f64 = 960.0;

fn truth() -> PinholeCamera {
    make_pinhole_camera(
        FxFyCxCy {
            fx: 1200.0,
            fy: 1205.0,
            cx: 640.0,
            cy: 480.0,
        },
        BrownConrady5 {
            k1: -0.12,
            k2: 0.08,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        },
    )
}

/// A hexagonal lattice of 15 rows of 15 or 14 rings, 8 mm apart.
fn rings() -> Vec<Pt3> {
    let mut out = Vec::new();
    for row in 0..15 {
        let cols = if row % 2 == 0 { 15 } else { 14 };
        for col in 0..cols {
            let x = (f64::from(col) + if row % 2 == 0 { 0.0 } else { 0.5 }) * 0.008 - 0.056;
            let y = f64::from(row) * 0.008 * 0.866 - 0.0485;
            out.push(Pt3::new(x, y, 0.0));
        }
    }
    out
}

fn poses() -> Vec<Iso3> {
    [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.40),
        (0.25, 0.0, 0.0, 0.0, 0.01, 0.42),
        (-0.25, 0.0, 0.1, 0.01, -0.01, 0.39),
        (0.0, 0.25, 0.0, -0.01, 0.0, 0.41),
        (0.0, -0.25, -0.1, 0.01, 0.01, 0.40),
        (0.18, 0.18, 0.0, -0.02, -0.01, 0.43),
        (-0.18, 0.18, 0.2, 0.02, 0.0, 0.38),
        (0.18, -0.18, -0.2, 0.0, 0.02, 0.42),
        (-0.18, -0.18, 0.0, 0.01, -0.02, 0.40),
        (0.1, -0.1, 0.3, -0.01, 0.01, 0.44),
    ]
    .map(|(rx, ry, rz, tx, ty, tz)| {
        Iso3::from_parts(
            Translation3::new(tx, ty, tz),
            UnitQuaternion::from_euler_angles(rx, ry, rz),
        )
    })
    .to_vec()
}

/// The stated covariance of a ring centre at image row `v`, and its square
/// root. A tilted focal plane makes the blur grow down the image, from 0.8
/// to 3.2 px; the photometric centre's statistical σ grows with it (0.02 to
/// 0.12 px), twice as large along the gradient (the image's v axis) as
/// across it, and the predicted blur-gradient displacement `b`, along the
/// gradient, enters as `b bᵀ`.
fn ring_covariance(v: f64) -> (Matrix2<f64>, Matrix2<f64>) {
    let blur = 0.8 + 2.4 * (v / MC_HEIGHT).clamp(0.0, 1.0);
    let along = 0.0075 * blur * blur;
    let across = 0.5 * along;
    let b = 0.015 * blur;
    let cov = Matrix2::new(across * across, 0.0, 0.0, along * along + b * b);
    let root = cov.cholesky().expect("positive definite").l();
    (cov, root)
}

/// The features of view `view` in realization `seed`: noise drawn from each
/// centre's stated covariance, which each feature carries.
fn features(camera: &PinholeCamera, pose: &Iso3, seed: u64, view: usize) -> Vec<Feature> {
    rings()
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let uv = camera.project_point(&pose.transform_point(p))?;
            let (cov, root) = ring_covariance(uv.y);
            let e = root * gauss2(&[seed, view as u64, i as u64]);
            Some(
                Feature::new([uv.x + e.x, uv.y + e.y], [p.x, p.y, p.z]).with_cov_px(Some([
                    cov[(0, 0)],
                    cov[(0, 1)],
                    cov[(1, 1)],
                ])),
            )
        })
        .collect()
}

/// The ring-grid detector config the MC manifest lowers to.
fn mc_detector() -> DetectorConfig {
    let mut config = RinggridConfig::new(0.008, 15, 15, 0.0024, 0.0016, 0.000576);
    config.center_method = RinggridCenterMethod::Photometric;
    config.covariance = Some(RinggridCovariance::new());
    DetectorConfig::Ringgrid(config)
}

/// The planar input of realization `seed`, through the runner and its
/// detection cache, weighted (the features' covariances) and not.
fn realization(dir: &Path, seed: u64) -> (PlanarIntrinsicsInput, PlanarIntrinsicsInput) {
    let camera = truth();
    let cache = FsDetectionCache::new(dir.join(format!("cache{seed}")));
    let mut files = Vec::new();
    for (view, pose) in poses().iter().enumerate() {
        // The image bytes key the cache: one stand-in file per view.
        let name = format!("s{seed}_v{view}.png");
        let bytes = name.as_bytes();
        std::fs::write(dir.join(&name), bytes).unwrap();
        let key = CacheKey::for_detection(bytes, &mc_detector(), None);
        cache
            .put(
                &key,
                &CachedFeatures::new(features(&camera, pose, seed, view)),
            )
            .unwrap();
        files.push(name);
    }
    let spec: DatasetSpec = serde_json::from_value(json!({
        "version": 1,
        "topology": "planar_intrinsics",
        "cameras": [{ "id": "cam0", "images": { "kind": "list", "paths": files } }],
        "target": {
            "kind": "ringgrid", "pitch_m": 0.008, "rows": 15, "long_row_cols": 15,
            "marker_outer_radius_m": 0.0024, "marker_inner_radius_m": 0.0016,
            "marker_ring_width_m": 0.000576,
        },
        "detector": { "ringgrid": { "center_method": "photometric", "covariance": {} } },
    }))
    .unwrap();
    let weighted = build_planar_input(
        &spec,
        dir,
        Detection::Cached(&cache),
        &RunControl::default(),
    )
    .expect("the runner reads the primed cache")
    .input;
    assert!(weighted.views.iter().all(|v| v.obs.covariances().is_some()));
    let mut uniform = weighted.clone();
    for view in &mut uniform.views {
        view.obs = vision_calibration_core::CorrespondenceView::new(
            view.obs.points_3d.clone(),
            view.obs.points_2d.clone(),
        )
        .unwrap();
    }
    (weighted, uniform)
}

const LABELS: [&str; 6] = ["fx", "fy", "cx", "cy", "k1", "k2"];

fn errors(estimate: &CameraParams) -> [f64; 6] {
    let t = truth();
    let DistortionParams::BrownConrady5 { params: d } = &estimate.distortion else {
        panic!("the estimate lost its Brown-Conrady model");
    };
    let k = &estimate.intrinsics;
    [
        k.fx - t.k.fx,
        k.fy - t.k.fy,
        k.cx - t.k.cx,
        k.cy - t.k.cy,
        d.k1 - t.dist.k1,
        d.k2 - t.dist.k2,
    ]
}

/// Per run: the weighted solve's errors, stated σ and σ̂₀, and the uniform
/// solve's errors.
struct Run {
    weighted: [f64; 6],
    stated: [f64; 6],
    sigma0: f64,
    uniform: [f64; 6],
    /// Whether the view-scatter check inflated the stated covariance.
    scattered: bool,
}

fn run(dir: &Path, seed: u64) -> Run {
    let (weighted, uniform) = realization(dir, seed);
    let w = calibrate(weighted);
    let u = calibrate(uniform);
    let Uncertainty::Available(cov) = &w.uncertainty else {
        panic!("no covariance");
    };
    let NoiseLevel::Sigma0(sigma0) = reprojection_noise(&w.uncertainty) else {
        panic!("a whitened calibration reports σ̂₀");
    };
    let stated = LABELS.map(|l| {
        let label = cov
            .labels
            .iter()
            .find(|c| c.as_str() == l || c.ends_with(&format!(".{l}")))
            .unwrap_or_else(|| panic!("no label {l} in {:?}", cov.labels));
        cov.std_dev(label).unwrap()
    });
    Run {
        weighted: errors(&w.camera),
        stated,
        sigma0,
        uniform: errors(&u.camera),
        scattered: cov.view_scatter.is_some(),
    }
}

fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x * x, n + 1));
    (s / n as f64).sqrt()
}

/// A few realizations: σ̂₀ near 1 and the whitened solve no less accurate.
#[test]
fn ring_centre_weighting_is_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let runs: Vec<Run> = (0..4).map(|s| run(dir.path(), s)).collect();
    for r in &runs {
        assert!((r.sigma0 - 1.0).abs() < 0.15, "σ̂₀ = {}", r.sigma0);
        for (i, (e, s)) in r.weighted.iter().zip(&r.stated).enumerate() {
            assert!(e.abs() < 4.0 * s, "{}: error {e} vs σ {s}", LABELS[i]);
        }
    }
}

/// The Monte-Carlo gate: over `STUDY_RUNS` realizations (default 500, at
/// which the Monte-Carlo σ alone scatters by about 3 %) the stated σ of each
/// camera parameter is within 10 % of the scatter, the mean σ̂₀ within 3 %
/// of 1, and the weighted solve's RMSE below the uniform one's for every
/// parameter.
#[test]
#[ignore = "Monte Carlo, ~30 s in release; run by the uncertainty gates"]
fn ring_centre_weighting_matches_monte_carlo() {
    let runs: u64 = std::env::var("STUDY_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(500);
    let dir = tempfile::tempdir().unwrap();
    let runs: Vec<Run> = (0..runs).map(|s| run(dir.path(), s)).collect();
    let sigma0 = runs.iter().map(|r| r.sigma0).sum::<f64>() / runs.len() as f64;
    let scattered = runs.iter().filter(|r| r.scattered).count();
    println!(
        "{} runs, mean σ̂₀ {sigma0:.4}, view scatter flagged in {scattered}",
        runs.len()
    );
    let rows: Vec<(&str, f64, f64)> = LABELS
        .iter()
        .enumerate()
        .map(|(i, label)| {
            let mc = rms(runs.iter().map(|r| r.weighted[i]));
            let stated = rms(runs.iter().map(|r| r.stated[i]));
            let uniform = rms(runs.iter().map(|r| r.uniform[i]));
            println!(
                "{label}: stated σ / MC RMSE {:.3}, weighted / uniform RMSE {:.3}",
                stated / mc,
                mc / uniform
            );
            (*label, stated / mc, mc / uniform)
        })
        .collect();
    assert!((sigma0 - 1.0).abs() < 0.03, "mean σ̂₀ {sigma0}");
    for (label, ratio, efficiency) in rows {
        assert!((ratio - 1.0).abs() < 0.10, "{label}: σ ratio {ratio}");
        assert!(
            efficiency < 1.0,
            "{label}: weighted / uniform RMSE {efficiency}"
        );
    }
}
