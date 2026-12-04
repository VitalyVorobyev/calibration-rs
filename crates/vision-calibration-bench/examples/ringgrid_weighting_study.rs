//! Does weighting a tilted-camera calibration by the ring-grid detector's
//! per-marker centre covariance make it more accurate, and its stated
//! uncertainty more honest? A study over registry datasets.
//!
//! Two subcommands:
//!
//! - `dump --registry R --out DIR <id>...` detects each planar Scheimpflug
//!   entry through the bench's acceptance route (the dataset runner and its
//!   cache) and writes the detected views, the device-spec seed and each
//!   view's source image to `DIR/<id>.json`. Run it with each detector build
//!   and manifest variant to compare (the features differ between builds,
//!   so a dump pins one build's detections).
//! - `score --variant NAME=DIR[:HUBER] ... --sharp-from NAME --out FILE
//!   <id>...` scores each variant's dump of each entry:
//!   - the fit to all views (the seeded acceptance route, Huber loss of
//!     scale `HUBER`, 1 by default; with point covariances that scale is in
//!     units of each point's stated σ): feature count, the pixel errors'
//!     mean and RMS, the noise level, the view scatter, and every camera
//!     parameter with its stated σ;
//!   - a held-out score on sharp markers: the views are split into `K` folds
//!     by their image's index (`target_<i>.png`, fold `i mod K`), the route
//!     is fitted to the other folds, and each held-out view's pose is
//!     solved, the camera held, on its sharp markers only (unweighted, Huber
//!     1 px), which are then scored (Euclidean pixel error). A marker is
//!     sharp when the blur `--sharp-from`'s dump measured at the same image
//!     and board point is below `--sharp-px` (1.5 px). The score is given on
//!     each variant's own sharp markers and on the markers every variant has.
//!
//! ```text
//! cargo run --release -p vision-calibration-bench --features tier-b \
//!     --example ringgrid_weighting_study -- dump --registry R --out DIR ID...
//! cargo run --release -p vision-calibration-bench --features tier-b \
//!     --example ringgrid_weighting_study -- score --variant a=DIR_A \
//!     --variant b=DIR_B --variant c=DIR_C --sharp-from b --out FILE ID...
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use vision_calibration::common::IntrinsicsManualInit;
use vision_calibration::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem, step_init_with_seed, step_optimize,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration_bench::registry::load_registry;
use vision_calibration_bench::run::tier_b::detect_scheimpflug_seeded_input;
use vision_calibration_core::{
    CameraFix, CameraModelSpec, CameraParams, CorrespondenceView, DistortionKind, DistortionParams,
    Iso3, NoiseLevel, PlanarDataset, SensorKind, SensorParams, View,
};
use vision_calibration_optim::{
    BackendSolveOptions, PlanarIntrinsicsEstimate, PlanarIntrinsicsParams,
    PlanarIntrinsicsSolveOptions, RobustLoss, SolverBackend, optimize_planar_intrinsics,
};

/// One entry's detections under one detector build and manifest.
#[derive(Serialize, Deserialize)]
struct Dump {
    camera_id: String,
    seed: IntrinsicsManualInit,
    dataset: PlanarDataset,
    /// The source image of each view, file name only.
    view_files: Vec<String>,
}

fn dump(registry: &Path, out: &Path, ids: &[String]) -> Result<()> {
    let registry = load_registry(registry)?;
    std::fs::create_dir_all(out)?;
    for id in ids {
        let entry = registry
            .find(id)
            .with_context(|| format!("no entry {id}"))?;
        match detect_scheimpflug_seeded_input(entry) {
            Ok(d) => {
                let view_files = d
                    .view_paths
                    .iter()
                    .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
                    .collect();
                let dump = Dump {
                    camera_id: d.camera_id,
                    seed: d.seed,
                    dataset: d.dataset,
                    view_files,
                };
                std::fs::write(out.join(format!("{id}.json")), serde_json::to_vec(&dump)?)?;
                eprintln!("{id}: {} views", dump.dataset.views.len());
            }
            Err(e) => {
                eprintln!("{id}: detection failed: {e:#}");
                std::fs::write(out.join(format!("{id}.error.txt")), format!("{e:#}"))?;
            }
        }
    }
    Ok(())
}

// ───────────────────────────── fitting ─────────────────────────────

/// The seeded acceptance route (`solve_scheimpflug_seeded`), with the loss
/// scale a parameter.
fn route(
    dataset: &PlanarDataset,
    seed: &IntrinsicsManualInit,
    huber: f64,
) -> Result<PlanarIntrinsicsEstimate> {
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_input(dataset.clone())?;
    let mut config = PlanarIntrinsicsConfig::default();
    config.camera.model =
        CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug);
    config.solver.max_iters = 120;
    config.optimize.reprojection_loss = RobustLoss::Huber { scale: huber };
    session.set_config(config)?;
    step_init_with_seed(&mut session, seed.clone(), None)?;
    step_optimize(&mut session, None)?;
    session
        .output()
        .cloned()
        .context("step_optimize left no estimate")
}

/// Solve the pose of one view, the camera held, unweighted, Huber 1 px.
fn pose_only(
    view: View<vision_calibration_core::NoMeta>,
    camera: &CameraParams,
    pose: Iso3,
) -> Result<Iso3> {
    let spec = camera.spec().context("camera spec")?;
    let dataset = PlanarDataset::new(vec![view])?;
    let params = PlanarIntrinsicsParams::new(camera.clone(), vec![pose])?;
    let opts = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::Huber { scale: 1.0 },
        fix: CameraFix::all(spec),
        fix_poses: Vec::new(),
        bounds: None,
    };
    let solve = BackendSolveOptions {
        backend: SolverBackend::TinySolver,
        max_iters: 200,
        ..BackendSolveOptions::default()
    };
    let est = optimize_planar_intrinsics(&dataset, &params, opts, solve)?;
    Ok(est.params.cam_se3_target[0])
}

/// A board point's key: its coordinates in micrometres.
fn point_key(p: &vision_calibration_core::Pt3) -> (i64, i64) {
    ((p.x * 1e6).round() as i64, (p.y * 1e6).round() as i64)
}

/// The index `i` of an image `target_<i>.png` (any digits in the name).
fn image_index(file: &str) -> usize {
    file.chars()
        .filter(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap_or(0)
}

/// The blur σ (px) of a point, `√(tr Σ / 2)`.
fn blur_sigma(view: &View<vision_calibration_core::NoMeta>, i: usize) -> Option<f64> {
    view.obs.blur(i).map(|b| {
        let [xx, _, yy] = b.psf_px();
        (0.5 * (xx + yy)).sqrt()
    })
}

#[derive(Serialize, Default)]
struct VariantScore {
    available: bool,
    error: Option<String>,
    views: usize,
    features: usize,
    weighted: bool,
    huber: f64,
    fit_mean_px: f64,
    fit_rms_px: f64,
    /// RMS of the whitened errors, when weighted.
    fit_rms_whitened: Option<f64>,
    /// The fit's noise level: σ̂ (px) or σ̂₀.
    noise: Option<f64>,
    view_scatter: Option<f64>,
    /// name → (value, stated σ)
    params: BTreeMap<String, (f64, Option<f64>)>,
    heldout_sharp_rms_px: f64,
    heldout_sharp_points: usize,
    heldout_common_rms_px: f64,
    heldout_common_points: usize,
    /// Per-fold camera parameter values (for the fold scatter).
    fold_params: Vec<BTreeMap<String, f64>>,
}

fn camera_values(camera: &CameraParams) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    let k = &camera.intrinsics;
    m.insert("fx".into(), k.fx);
    m.insert("fy".into(), k.fy);
    m.insert("cx".into(), k.cx);
    m.insert("cy".into(), k.cy);
    if let DistortionParams::BrownConrady5 { params } = &camera.distortion {
        m.insert("k1".into(), params.k1);
        m.insert("k2".into(), params.k2);
    }
    if let SensorParams::Scheimpflug { params } = &camera.sensor {
        m.insert("tilt_x".into(), params.tilt_x);
        m.insert("tilt_y".into(), params.tilt_y);
    }
    m
}

/// The stated σ of `name` in `est`'s covariance (labels end in the name).
fn stated_sigma(est: &PlanarIntrinsicsEstimate, name: &str) -> Option<f64> {
    let cov = est.uncertainty.covariance()?;
    let label = cov
        .labels
        .iter()
        .find(|l| l.as_str() == name || l.ends_with(&format!(".{name}")))?;
    cov.std_dev(label)
}

/// (view file, board key) → per-point held-out error.
type HeldOut = BTreeMap<(String, (i64, i64)), f64>;

fn score_variant(
    dump: &Dump,
    huber: f64,
    sharp: &BTreeMap<(String, (i64, i64)), f64>,
    sharp_px: f64,
    folds: usize,
) -> Result<(VariantScore, HeldOut)> {
    let ds = &dump.dataset;
    let weighted = ds.views.iter().any(|v| v.obs.covariances().is_some());
    let est = route(ds, &dump.seed, huber)?;
    let model = est.params.camera.build()?;
    let (mut sum, mut sum_sq, mut sum_w, mut n) = (0.0, 0.0, 0.0, 0usize);
    for (view, pose) in ds.views.iter().zip(&est.params.cam_se3_target) {
        for (i, (p3, p2)) in view
            .obs
            .points_3d
            .iter()
            .zip(&view.obs.points_2d)
            .enumerate()
        {
            let Some(proj) = model.project_point(&(pose * p3)) else {
                continue;
            };
            let e = [p2.x - proj.x, p2.y - proj.y];
            let d = e[0].hypot(e[1]);
            sum += d;
            sum_sq += d * d;
            n += 1;
            if let Some(c) = view.obs.covariance(i) {
                let [xx, xy, yy] = [c.xx(), c.xy(), c.yy()];
                let det = xx * yy - xy * xy;
                sum_w += (yy * e[0] * e[0] - 2.0 * xy * e[0] * e[1] + xx * e[1] * e[1]) / det;
            }
        }
    }
    let cov = est.uncertainty.covariance();
    let noise = cov.and_then(|c| {
        c.noise.first().map(|n| match n.level {
            NoiseLevel::Sigma(s) | NoiseLevel::Sigma0(s) => s,
            _ => f64::NAN,
        })
    });
    let values = camera_values(&est.params.camera);
    let params = values
        .iter()
        .map(|(k, v)| (k.clone(), (*v, stated_sigma(&est, k))))
        .collect();

    // Held-out folds by image index.
    let fold_of: Vec<usize> = dump
        .view_files
        .iter()
        .map(|f| image_index(f) % folds)
        .collect();
    let mut held: HeldOut = BTreeMap::new();
    let mut fold_params = Vec::new();
    for k in 0..folds {
        let train: Vec<_> = (0..ds.views.len()).filter(|&v| fold_of[v] != k).collect();
        let test: Vec<_> = (0..ds.views.len()).filter(|&v| fold_of[v] == k).collect();
        if test.is_empty() || train.len() < 3 {
            continue;
        }
        let train_ds = PlanarDataset::new(train.iter().map(|&v| ds.views[v].clone()).collect())?;
        let fold_est = route(&train_ds, &dump.seed, huber)?;
        fold_params.push(camera_values(&fold_est.params.camera));
        let fold_model = fold_est.params.camera.build()?;
        for &v in &test {
            let view = &ds.views[v];
            let file = &dump.view_files[v];
            let (mut p3s, mut p2s, mut keys) = (Vec::new(), Vec::new(), Vec::new());
            for (p3, p2) in view.obs.points_3d.iter().zip(&view.obs.points_2d) {
                let key = (file.clone(), point_key(p3));
                if sharp.get(&key).is_some_and(|&s| s < sharp_px) {
                    p3s.push(*p3);
                    p2s.push(*p2);
                    keys.push(key);
                }
            }
            if p3s.len() < 8 {
                continue;
            }
            let sharp_view = View::without_meta(CorrespondenceView::new(p3s.clone(), p2s.clone())?);
            let pose = pose_only(
                sharp_view,
                &fold_est.params.camera,
                est.params.cam_se3_target[v],
            )?;
            for ((p3, p2), key) in p3s.iter().zip(&p2s).zip(keys) {
                if let Some(proj) = fold_model.project_point(&(pose * p3)) {
                    held.insert(key, (p2.x - proj.x).hypot(p2.y - proj.y));
                }
            }
        }
    }
    let rms = |v: &mut dyn Iterator<Item = f64>| {
        let (s, c) = v.fold((0.0, 0usize), |(s, c), e| (s + e * e, c + 1));
        ((s / c.max(1) as f64).sqrt(), c)
    };
    let (heldout_sharp_rms_px, heldout_sharp_points) = rms(&mut held.values().copied());
    Ok((
        VariantScore {
            available: true,
            error: None,
            views: ds.views.len(),
            features: n,
            weighted,
            huber,
            fit_mean_px: sum / n as f64,
            fit_rms_px: (sum_sq / n as f64).sqrt(),
            fit_rms_whitened: weighted.then(|| (sum_w / n as f64).sqrt()),
            noise,
            view_scatter: cov.and_then(|c| c.view_scatter),
            params,
            heldout_sharp_rms_px,
            heldout_sharp_points,
            heldout_common_rms_px: f64::NAN,
            heldout_common_points: 0,
            fold_params,
        },
        held,
    ))
}

fn load_dump(dir: &Path, id: &str) -> Result<Option<Dump>> {
    let path = dir.join(format!("{id}.json"));
    if !path.exists() {
        return Ok(None);
    }
    Ok(Some(serde_json::from_slice(&std::fs::read(&path)?)?))
}

fn score(
    variants: &[(String, PathBuf, f64)],
    sharp_from: &str,
    sharp_px: f64,
    folds: usize,
    out: &Path,
    ids: &[String],
) -> Result<()> {
    let mut report: BTreeMap<String, BTreeMap<String, VariantScore>> = BTreeMap::new();
    for id in ids {
        let (_, sharp_dir, _) = variants
            .iter()
            .find(|(n, _, _)| n == sharp_from)
            .context("--sharp-from names no variant")?;
        let Some(sharp_dump) = load_dump(sharp_dir, id)? else {
            eprintln!("{id}: no sharp-mask dump, skipped");
            continue;
        };
        let mut sharp = BTreeMap::new();
        for (view, file) in sharp_dump.dataset.views.iter().zip(&sharp_dump.view_files) {
            for (i, p3) in view.obs.points_3d.iter().enumerate() {
                if let Some(s) = blur_sigma(view, i) {
                    sharp.insert((file.clone(), point_key(p3)), s);
                }
            }
        }
        let mut scores = BTreeMap::new();
        let mut helds: BTreeMap<String, HeldOut> = BTreeMap::new();
        for (name, dir, huber) in variants {
            eprintln!("{id} / {name}");
            let score = match load_dump(dir, id)? {
                None => VariantScore {
                    error: std::fs::read_to_string(dir.join(format!("{id}.error.txt"))).ok(),
                    ..VariantScore::default()
                },
                Some(d) => match score_variant(&d, *huber, &sharp, sharp_px, folds) {
                    Ok((s, h)) => {
                        helds.insert(name.clone(), h);
                        s
                    }
                    Err(e) => VariantScore {
                        error: Some(format!("{e:#}")),
                        ..VariantScore::default()
                    },
                },
            };
            scores.insert(name.clone(), score);
        }
        let common: BTreeSet<_> = helds
            .values()
            .map(|h| h.keys().cloned().collect::<BTreeSet<_>>())
            .reduce(|a, b| a.intersection(&b).cloned().collect())
            .unwrap_or_default();
        for (name, h) in &helds {
            let errs: Vec<f64> = common.iter().map(|k| h[k]).collect();
            let s = scores.get_mut(name).unwrap();
            s.heldout_common_points = errs.len();
            s.heldout_common_rms_px =
                (errs.iter().map(|e| e * e).sum::<f64>() / errs.len().max(1) as f64).sqrt();
        }
        report.insert(id.clone(), scores);
        std::fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        bail!("usage: dump|score ...");
    };
    let mut registry = None;
    let mut out = None;
    let mut variants = Vec::new();
    let mut sharp_from = "b".to_string();
    let mut sharp_px = 1.5;
    let mut folds = 5;
    let mut ids = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().context("missing value");
        match a.as_str() {
            "--registry" => registry = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--sharp-from" => sharp_from = val()?,
            "--sharp-px" => sharp_px = val()?.parse()?,
            "--folds" => folds = val()?.parse()?,
            "--variant" => {
                let v = val()?;
                let (name, rest) = v.split_once('=').context("NAME=DIR[:HUBER]")?;
                let (dir, huber) = match rest.rsplit_once(':') {
                    Some((d, h)) => (d, h.parse()?),
                    None => (rest, 1.0),
                };
                variants.push((name.to_string(), PathBuf::from(dir), huber));
            }
            other => ids.push(other.to_string()),
        }
    }
    let out = out.context("--out")?;
    match cmd.as_str() {
        "dump" => dump(&registry.context("--registry")?, &out, &ids),
        "score" => score(&variants, &sharp_from, sharp_px, folds, &out, &ids),
        other => bail!("unknown command {other}"),
    }
}
