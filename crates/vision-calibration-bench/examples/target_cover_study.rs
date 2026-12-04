//! Study harness: does a transparent cover over the target show in a rig's
//! held-out residual, and what thickness does the rig find?
//!
//! For a rig registry entry (rig extrinsics or rig hand-eye), it runs the
//! library's rig stages (per-camera intrinsics, rig init, rig bundle
//! adjustment) three ways: without a cover, with a given thickness, and
//! with the thickness estimated from zero. Each is scored on the full
//! capture (fitted RMS) and by k-fold held-out views: the folds' training
//! views calibrate the rig, and each held-out view seen by two or more
//! cameras gets one rig pose (cameras, extrinsics and the cover held) whose
//! residual is the score. RMS is of the per-point pixel error `|e|`.
//!
//! ```text
//! cargo run --release -p vision-calibration-bench --features tier-b \
//!     --example target_cover_study -- REGISTRY ENTRY [GIVEN_MM] [FOLDS]
//! ```
//!
//! Run from the directory the registry's `data_root`s are relative to.
//! Prints aggregate numbers only.

use std::path::PathBuf;

use anyhow::{Context, Result};
use vision_calibration::common::RigIntrinsicsManualInit;
use vision_calibration::dataset::TargetCoverSpec;
use vision_calibration::rig_extrinsics::{
    RigExtrinsicsConfig, RigExtrinsicsExport, RigExtrinsicsProblem,
    step_intrinsics_init_all_with_seed, step_intrinsics_optimize_all, step_rig_init,
    step_rig_optimize,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration_bench::detect::{
    detect_rig_extrinsics, detect_rig_handeye, detection_cache,
};
use vision_calibration_bench::manifest::dataset_spec;
use vision_calibration_bench::registry::{ProblemKind, load_registry};
use vision_calibration_bench::run::tier_b::{
    rig_extrinsics_config, rig_handeye_config, rig_handeye_intrinsics_seed,
};
use vision_calibration_core::{
    CameraFix, CameraModel, Iso3, NoMeta, RigDataset, RigView, compute_rig_target_residuals,
};
use vision_calibration_optim::{
    BackendSolveOptions, RigExtrinsicsParams, RigExtrinsicsSolveOptions, optimize_rig_extrinsics,
};

const LABEL: &str = "target.cover_thickness";

#[derive(Clone, Copy, Debug)]
enum Variant {
    None,
    Given(f64),
    Estimate,
}

impl Variant {
    fn name(self) -> String {
        match self {
            Self::None => "none".into(),
            Self::Given(t) => format!("given {:.2} mm", t * 1e3),
            Self::Estimate => "estimated".into(),
        }
    }

    fn cover(self) -> Option<TargetCoverSpec> {
        match self {
            Self::None => None,
            Self::Given(t) => Some(TargetCoverSpec::given(t)),
            Self::Estimate => Some(TargetCoverSpec::estimated(0.0)),
        }
    }
}

struct Setup {
    dataset: RigDataset<NoMeta>,
    config: RigExtrinsicsConfig,
    seed: RigIntrinsicsManualInit,
}

fn setup(registry: &std::path::Path, id: &str) -> Result<Setup> {
    let registry = load_registry(registry)?;
    let entry = registry
        .find(id)
        .with_context(|| format!("no entry {id}"))?
        .clone();
    let spec = dataset_spec(&entry)?;
    let cache = detection_cache();
    let (dataset, config) = match entry.problem {
        ProblemKind::RigHandeye => {
            let detected =
                detect_rig_handeye(&spec, &entry.data_root, entry.board.as_ref(), &cache)?;
            let views = detected
                .input
                .views
                .iter()
                .map(|v| RigView::new(v.obs.clone(), NoMeta))
                .collect();
            let handeye = rig_handeye_config(&entry);
            let mut config = RigExtrinsicsConfig::default();
            config.camera = handeye.camera.clone();
            config.camera_overrides = handeye.camera_overrides.clone();
            config.intrinsics_init = handeye.intrinsics_init.clone();
            config.intrinsics_optimize = handeye.intrinsics_optimize.clone();
            config.rig = handeye.rig.clone();
            config.solver = handeye.solver.clone();
            (RigDataset::new(views, detected.input.num_cameras)?, config)
        }
        ProblemKind::RigExtrinsics => {
            let detected =
                detect_rig_extrinsics(&spec, &entry.data_root, entry.board.as_ref(), &cache)?;
            (detected.input, rig_extrinsics_config(&entry))
        }
        other => anyhow::bail!("{id}: a rig entry is needed, got {other:?}"),
    };
    let seed = rig_handeye_intrinsics_seed(&entry, &spec)?;
    Ok(Setup {
        dataset,
        config,
        seed,
    })
}

fn calibrate(
    setup: &Setup,
    dataset: RigDataset<NoMeta>,
    variant: Variant,
) -> Result<RigExtrinsicsExport> {
    let mut config = setup.config.clone();
    config.target.cover = variant.cover();
    let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
    session.set_config(config)?;
    session.set_input(dataset)?;
    step_intrinsics_init_all_with_seed(&mut session, setup.seed.clone(), None)?;
    step_intrinsics_optimize_all(&mut session, None)?;
    step_rig_init(&mut session, None)?;
    step_rig_optimize(&mut session, None)?;
    Ok(session.export()?)
}

fn models(export: &RigExtrinsicsExport) -> Result<Vec<CameraModel>> {
    Ok(export
        .cameras
        .iter()
        .map(|c| c.build())
        .collect::<Result<_, _>>()?)
}

/// `(Σ|e|², n)` of `dataset` under the export's rig and the poses given.
fn sum_sq(
    export: &RigExtrinsicsExport,
    dataset: &RigDataset<NoMeta>,
    rig_se3_target: &[Iso3],
) -> Result<(f64, usize)> {
    let residuals = compute_rig_target_residuals(
        &models(export)?,
        dataset,
        &export.cam_se3_rig,
        rig_se3_target,
        export.target_cover.as_ref(),
    )?;
    let errors: Vec<f64> = residuals.iter().filter_map(|r| r.error_px).collect();
    Ok((errors.iter().map(|e| e * e).sum(), errors.len()))
}

/// The held-out views' rig poses under a trained rig, everything but the
/// poses held; seeded from `seed` (a pose of each view from another fit:
/// the solve moves it to the held-out optimum).
fn held_out(
    export: &RigExtrinsicsExport,
    held: &RigDataset<NoMeta>,
    seed: &[Iso3],
) -> Result<(f64, usize)> {
    let fix = export
        .cameras
        .iter()
        .map(|c| c.spec().map(CameraFix::all).context("a general sensor"))
        .collect::<Result<Vec<_>>>()?;
    let initial = RigExtrinsicsParams::new(
        export.cameras.clone(),
        export.cam_se3_rig.clone(),
        seed.to_vec(),
    )
    .with_target_cover(export.target_cover);
    let solved = optimize_rig_extrinsics(
        held.clone(),
        initial,
        RigExtrinsicsSolveOptions {
            fix,
            fix_extrinsics: vec![true; held.num_cameras],
            ..Default::default()
        },
        BackendSolveOptions {
            max_iters: 100,
            ..Default::default()
        },
    )?;
    sum_sq(export, held, &solved.params.rig_se3_target)
}

/// Largest and median camera rotation (mrad) and translation (mm) between
/// two rigs' `cam_se3_rig`.
fn rig_change(a: &[Iso3], b: &[Iso3]) -> (f64, f64, f64, f64) {
    let mut rot: Vec<f64> = Vec::new();
    let mut tr: Vec<f64> = Vec::new();
    for (a, b) in a.iter().zip(b) {
        let d = a.inverse() * b;
        rot.push(d.rotation.angle() * 1e3);
        tr.push(d.translation.vector.norm() * 1e3);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (rmax, tmax) = (
        rot.iter().cloned().fold(0.0, f64::max),
        tr.iter().cloned().fold(0.0, f64::max),
    );
    (rmax, med(&mut rot), tmax, med(&mut tr))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() >= 3, "usage: REGISTRY ENTRY [GIVEN_MM] [FOLDS]");
    let registry = PathBuf::from(&args[1]);
    let id = &args[2];
    let given_mm: f64 = args.get(3).map_or(Ok(1.5), |s| s.parse())?;
    let folds: usize = args.get(4).map_or(Ok(5), |s| s.parse())?;
    let setup = setup(&registry, id)?;
    let n_views = setup.dataset.views.len();
    let n_cam = setup.dataset.num_cameras;
    let shared = setup
        .dataset
        .views
        .iter()
        .filter(|v| v.obs.cameras.iter().flatten().count() >= 2)
        .count();
    println!("{id}: {n_cam} cameras, {n_views} views, {shared} with two or more cameras");
    let variants = [
        Variant::None,
        Variant::Given(given_mm * 1e-3),
        Variant::Estimate,
    ];

    // Full-capture fits.
    let mut full = Vec::new();
    for v in variants {
        let export = calibrate(&setup, setup.dataset.clone(), v)?;
        let (s, n) = sum_sq(&export, &setup.dataset, &export.rig_se3_target)?;
        let t = export.target_cover.map(|c| c.thickness_m());
        let sigma = export
            .uncertainty
            .covariance()
            .and_then(|c| c.std_dev(LABEL));
        println!(
            "  full {:<16} fitted rms {:.4} px over {n} points{}",
            v.name(),
            (s / n as f64).sqrt(),
            match (v, t, sigma) {
                (Variant::Estimate, Some(t), Some(s)) =>
                    format!(", t = {:.4} ± {:.4} mm", t * 1e3, s * 1e3),
                _ => String::new(),
            }
        );
        full.push(export);
    }
    for (k, v) in variants.iter().enumerate().skip(1) {
        let (rmax, rmed, tmax, tmed) = rig_change(&full[0].cam_se3_rig, &full[k].cam_se3_rig);
        let dfx = full[0]
            .cameras
            .iter()
            .zip(&full[k].cameras)
            .map(|(a, b)| (a.intrinsics.fx - b.intrinsics.fx).abs())
            .fold(0.0, f64::max);
        println!(
            "  change vs none, {:<16} rotation max {rmax:.3} / median {rmed:.3} mrad, translation max {tmax:.3} / median {tmed:.3} mm, max |Δfx| {dfx:.2} px",
            v.name()
        );
    }

    // Held-out folds.
    let mut totals = vec![(0.0, 0usize); variants.len()];
    let mut fold_t = Vec::new();
    for f in 0..folds {
        let train_idx: Vec<usize> = (0..n_views).filter(|i| i % folds != f).collect();
        let held_idx: Vec<usize> = (0..n_views)
            .filter(|i| i % folds == f)
            .filter(|&i| setup.dataset.views[i].obs.cameras.iter().flatten().count() >= 2)
            .collect();
        if held_idx.is_empty() {
            continue;
        }
        let pick = |idx: &[usize]| {
            RigDataset::new(
                idx.iter()
                    .map(|&i| setup.dataset.views[i].clone())
                    .collect(),
                n_cam,
            )
        };
        let (train, held) = (pick(&train_idx)?, pick(&held_idx)?);
        let seed: Vec<Iso3> = held_idx
            .iter()
            .map(|&i| full[0].rig_se3_target[i])
            .collect();
        for (k, v) in variants.iter().enumerate() {
            let export = calibrate(&setup, train.clone(), *v)?;
            if let Variant::Estimate = v {
                let t = export.target_cover.map_or(0.0, |c| c.thickness_m());
                let s = export
                    .uncertainty
                    .covariance()
                    .and_then(|c| c.std_dev(LABEL))
                    .unwrap_or(f64::NAN);
                fold_t.push((t, s));
            }
            let (s, n) = held_out(&export, &held, &seed)?;
            totals[k].0 += s;
            totals[k].1 += n;
        }
    }
    for (k, v) in variants.iter().enumerate() {
        let (s, n) = totals[k];
        println!(
            "  held-out {:<16} rms {:.4} px over {n} points",
            v.name(),
            (s / n as f64).sqrt()
        );
    }
    let ts: Vec<String> = fold_t
        .iter()
        .map(|(t, s)| format!("{:.3}±{:.3}", t * 1e3, s * 1e3))
        .collect();
    println!("  fold thickness (mm): {}", ts.join(", "));
    Ok(())
}
