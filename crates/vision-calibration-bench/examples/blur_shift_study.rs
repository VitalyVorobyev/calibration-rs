//! Study harness for the blur-coupled centre shift (`target.blur_shift`):
//! 5-fold-by-view held-out RMS with and without the term, per camera, on
//! bench registry entries; and at the rig stage of rig hand-eye entries,
//! with and without a given cover, and with the shift held or refined in
//! the rig bundle adjustment.
//!
//! Usage (tier-b; `--root` resolves relative `data_root`s):
//!
//! ```text
//! cargo run --release -p vision-calibration-bench --features tier-b \
//!     --example blur_shift_study -- --registry R --root DIR planar ID...
//! cargo run ... -- --registry R --root DIR rig ID...
//! ```
//!
//! Held-out views are scored with everything calibrated held: each view's
//! pose (a rig's pose) is solved alone, from the full fit's pose as its
//! starting value, and the error of each point is against the model's own
//! prediction (projection, plus `σ·c` with the term).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use vision_calibration_bench::detect::{detect_planar, detect_rig_handeye, detection_cache};
use vision_calibration_bench::manifest::{dataset_spec, resolve_against};
use vision_calibration_bench::registry::{BenchEntry, load_registry};
use vision_calibration_bench::run::detect_scheimpflug_seeded_input;
use vision_calibration_bench::run::tier_b::{
    planar_intrinsics_config, rig_handeye_config, rig_handeye_intrinsics_seed,
};
use vision_calibration_core::{
    BlurShift, CameraFix, CameraModelSpec, CameraParams, CorrespondenceView, DistortionKind, Iso3,
    NoMeta, PlanarDataset, RigDataset, RigView, RigViewObs, SensorKind, SensorParams, TargetCover,
    Uncertainty,
};
use vision_calibration_dataset::TargetCoverSpec;
use vision_calibration_optim::{
    BackendSolveOptions, PlanarIntrinsicsParams, PlanarIntrinsicsSolveOptions, RigExtrinsicsParams,
    RigExtrinsicsSolveOptions, RobotPoseMeta, RobustLoss, optimize_planar_intrinsics,
    optimize_rig_extrinsics,
};
use vision_calibration_pipeline::common::IntrinsicsManualInit;
use vision_calibration_pipeline::common::config::BlurShiftConfig;
use vision_calibration_pipeline::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsExport, PlanarIntrinsicsProblem, step_init,
    step_init_with_seed, step_optimize,
};
use vision_calibration_pipeline::rig_handeye::{
    RigHandeyeConfig, RigHandeyeProblem, step_intrinsics_init_all_with_seed,
    step_intrinsics_optimize_all, step_rig_init, step_rig_optimize,
};
use vision_calibration_pipeline::session::CalibrationSession;

const K_FOLDS: usize = 5;
const SHARP_PX: f64 = 1.5;
const COVER_M: f64 = 0.0015;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut registry = None;
    let mut root = None;
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--registry" => {
                registry = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--root" => {
                root = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => {
                rest.push(args[i].clone());
                i += 1;
            }
        }
    }
    let registry = load_registry(&registry.context("--registry")?)?;
    let root = root.context("--root")?;
    let (cmd, ids) = rest.split_first().context("planar|rig ID...")?;
    for id in ids {
        let mut entry = registry
            .datasets
            .iter()
            .find(|e| &e.id == id)
            .with_context(|| format!("no entry {id}"))?
            .clone();
        entry.data_root = resolve_against(&root, &entry.data_root);
        let out = match cmd.as_str() {
            "planar" => planar(&entry),
            "rig" => rig(&entry),
            other => bail!("unknown command {other}"),
        };
        match out {
            Ok(()) => {}
            Err(e) => println!("{id}: FAILED {e:#}"),
        }
    }
    Ok(())
}

// ─── shared ────────────────────────────────────────────────────────────────

fn blur(obs: &CorrespondenceView, i: usize) -> f64 {
    obs.blur(i).map_or(f64::NAN, |b| b.sigma_px())
}

/// Squared errors, all points and sharp points.
#[derive(Default, Clone, Copy)]
struct Acc {
    sum: f64,
    n: usize,
    sharp_sum: f64,
    sharp_n: usize,
}

impl Acc {
    fn push(&mut self, e: f64, sigma: f64) {
        self.sum += e * e;
        self.n += 1;
        if sigma < SHARP_PX {
            self.sharp_sum += e * e;
            self.sharp_n += 1;
        }
    }
    fn add(&mut self, o: &Acc) {
        self.sum += o.sum;
        self.n += o.n;
        self.sharp_sum += o.sharp_sum;
        self.sharp_n += o.sharp_n;
    }
    fn rms(&self) -> f64 {
        (self.sum / self.n.max(1) as f64).sqrt()
    }
    fn sharp_rms(&self) -> f64 {
        (self.sharp_sum / self.sharp_n.max(1) as f64).sqrt()
    }
}

/// The errors of `obs` seen by `camera` at `pose` through `cover`, the
/// prediction moved by `σ·shift`.
fn score(
    camera: &CameraParams,
    pose: &Iso3,
    obs: &CorrespondenceView,
    shift: Option<BlurShift>,
    cover: Option<&TargetCover>,
    acc: &mut Acc,
) -> Result<()> {
    let model = camera.build()?;
    for (i, (p3, p2)) in obs.points_3d.iter().zip(&obs.points_2d).enumerate() {
        let seen = cover.map_or(*p3, |c| c.exit_point_in_view(pose, p3));
        let Some(uv) = model.project_point(&pose.transform_point(&seen)) else {
            continue;
        };
        let s = blur(obs, i);
        let [du, dv] = shift.map_or([0.0, 0.0], |c| c.shift_px(s));
        acc.push((uv.x + du - p2.x).hypot(uv.y + dv - p2.y), s);
    }
    Ok(())
}

fn sd(u: &Uncertainty, label: &str) -> f64 {
    u.covariance()
        .and_then(|c| c.std_dev(label))
        .unwrap_or(f64::NAN)
}

fn tilt(c: &CameraParams) -> (f64, f64) {
    match c.sensor {
        SensorParams::Scheimpflug { params } => (params.tilt_x, params.tilt_y),
        _ => (0.0, 0.0),
    }
}

/// Fold-jackknife standard deviation of per-fold estimates.
fn jackknife(values: &[f64]) -> f64 {
    let k = values.len() as f64;
    let mean = values.iter().sum::<f64>() / k;
    ((k - 1.0) / k * values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()).sqrt()
}

fn backend() -> BackendSolveOptions {
    BackendSolveOptions {
        max_iters: 100,
        ..Default::default()
    }
}

/// Blur statistics of a set of views: mean, relative spread, sharp share.
fn blur_stats<'a>(views: impl IntoIterator<Item = &'a CorrespondenceView>) -> (f64, f64, f64) {
    let s: Vec<f64> = views
        .into_iter()
        .flat_map(|o| (0..o.len()).map(move |i| blur(o, i)))
        .collect();
    let n = s.len() as f64;
    let mean = s.iter().sum::<f64>() / n;
    let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let sharp = s.iter().filter(|&&x| x < SHARP_PX).count() as f64 / n;
    (mean, var.sqrt() / mean, sharp)
}

// ─── planar ────────────────────────────────────────────────────────────────

struct PlanarCase {
    dataset: PlanarDataset,
    seed: Option<IntrinsicsManualInit>,
    config: PlanarIntrinsicsConfig,
}

fn planar_case(entry: &BenchEntry) -> Result<PlanarCase> {
    if entry.is_scheimpflug_planar() {
        let detected = detect_scheimpflug_seeded_input(entry)?;
        let mut config = PlanarIntrinsicsConfig::default();
        config.camera.model =
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug);
        config.solver.max_iters = 120;
        config.optimize.reprojection_loss = RobustLoss::Huber { scale: 1.0 };
        Ok(PlanarCase {
            dataset: detected.dataset,
            seed: Some(detected.seed),
            config,
        })
    } else {
        let spec = dataset_spec(entry)?;
        let detected = detect_planar(
            &spec,
            &entry.data_root,
            entry.board.as_ref(),
            &detection_cache(),
        )?;
        Ok(PlanarCase {
            dataset: detected.input,
            seed: None,
            config: planar_intrinsics_config(entry),
        })
    }
}

fn fit_planar(case: &PlanarCase, views: &[usize], term: bool) -> Result<PlanarIntrinsicsExport> {
    let data = PlanarDataset::new(
        views
            .iter()
            .map(|&v| case.dataset.views[v].clone())
            .collect(),
    )?;
    let mut config = case.config.clone();
    if term {
        config.target.blur_shift = Some(BlurShiftConfig::new());
    }
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_config(config)?;
    session.set_input(data)?;
    match &case.seed {
        Some(seed) => step_init_with_seed(&mut session, seed.clone(), None)?,
        None => step_init(&mut session, None)?,
    };
    step_optimize(&mut session, None)?;
    Ok(session.export()?)
}

/// Held-out errors of `views` under `fit`, each pose solved with the camera
/// and the shift held, from `start[v]`.
fn planar_held_out(
    case: &PlanarCase,
    fit: &PlanarIntrinsicsExport,
    views: &[usize],
    start: &[Iso3],
    acc: &mut Acc,
) -> Result<()> {
    let data = PlanarDataset::new(
        views
            .iter()
            .map(|&v| case.dataset.views[v].clone())
            .collect(),
    )?;
    let poses = views.iter().map(|&v| start[v]).collect();
    let initial = PlanarIntrinsicsParams::new(fit.camera.clone(), poses)?
        .with_target_cover(fit.target_cover)
        .with_blur_shift(fit.blur_shift);
    let spec = fit.camera.spec().context("camera spec")?;
    let solved = optimize_planar_intrinsics(
        &data,
        &initial,
        PlanarIntrinsicsSolveOptions {
            robust_loss: RobustLoss::Huber { scale: 1.0 },
            fix: CameraFix::all(spec),
            ..Default::default()
        },
        backend(),
    )?;
    for (view, pose) in data.views.iter().zip(&solved.params.cam_se3_target) {
        score(
            &fit.camera,
            pose,
            &view.obs,
            fit.blur_shift,
            fit.target_cover.as_ref(),
            acc,
        )?;
    }
    Ok(())
}

fn planar(entry: &BenchEntry) -> Result<()> {
    let case = planar_case(entry)?;
    let n = case.dataset.views.len();
    let all: Vec<usize> = (0..n).collect();
    let (mean, spread, sharp) = blur_stats(case.dataset.views.iter().map(|v| &v.obs));
    let full0 = fit_planar(&case, &all, false)?;
    let full1 = fit_planar(&case, &all, true)?;
    let c = full1.blur_shift.context("no shift")?;
    let u = &full1.uncertainty;

    let mut acc = [Acc::default(); 2];
    let mut folds = Vec::new();
    for k in 0..K_FOLDS {
        let train: Vec<usize> = all.iter().copied().filter(|v| v % K_FOLDS != k).collect();
        let test: Vec<usize> = all.iter().copied().filter(|v| v % K_FOLDS == k).collect();
        for (t, a) in acc.iter_mut().enumerate() {
            let fit = fit_planar(&case, &train, t == 1)?;
            planar_held_out(&case, &fit, &test, &full1.cam_se3_target, a)?;
            if t == 1 {
                folds.push(fit.blur_shift.context("no fold shift")?);
            }
        }
    }
    let ju = jackknife(&folds.iter().map(BlurShift::u).collect::<Vec<_>>());
    let jv = jackknife(&folds.iter().map(BlurShift::v).collect::<Vec<_>>());

    let (k0, k1) = (full0.camera.intrinsics, full1.camera.intrinsics);
    let (t0, t1) = (tilt(&full0.camera), tilt(&full1.camera));
    let u0 = &full0.uncertainty;
    println!(
        "{id}: views {n}, blur mean {mean:.2} px spread {spread:.3} sharp {sharp:.2} | \
         held-out rms {a0:.4} -> {a1:.4} px, sharp {s0:.4} -> {s1:.4} px | \
         in-sample {i0:.4} -> {i1:.4} | \
         c = ({cu:+.4} ± {su:.4} jk {ju:.4}, {cv:+.4} ± {sv:.4} jk {jv:.4}) | \
         moved cx {dcx:+.2}σ cy {dcy:+.2}σ tx {dtx:+.2}σ ty {dty:+.2}σ \
         (σ cx {scx:.3} px, tx {stx:.4}°)",
        id = entry.id,
        a0 = acc[0].rms(),
        a1 = acc[1].rms(),
        s0 = acc[0].sharp_rms(),
        s1 = acc[1].sharp_rms(),
        i0 = full0.mean_reproj_error,
        i1 = full1.mean_reproj_error,
        cu = c.u(),
        cv = c.v(),
        su = sd(u, "blur_shift.u"),
        sv = sd(u, "blur_shift.v"),
        dcx = (k1.cx - k0.cx) / sd(u0, "cx"),
        dcy = (k1.cy - k0.cy) / sd(u0, "cy"),
        dtx = (t1.0 - t0.0) / sd(u0, "tilt_x"),
        dty = (t1.1 - t0.1) / sd(u0, "tilt_y"),
        scx = sd(u0, "cx"),
        stx = sd(u0, "tilt_x").to_degrees(),
    );
    Ok(())
}

// ─── rig ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    None,
    Cover,
    Term,
    Both,
}

impl Variant {
    fn cover(self) -> bool {
        matches!(self, Variant::Cover | Variant::Both)
    }
    fn term(self) -> bool {
        matches!(self, Variant::Term | Variant::Both)
    }
    fn name(self) -> &'static str {
        match self {
            Variant::None => "none",
            Variant::Cover => "cover",
            Variant::Term => "term",
            Variant::Both => "both",
        }
    }
}

struct RigCase {
    dataset: RigDataset<RobotPoseMeta>,
    config: RigHandeyeConfig,
    seed: vision_calibration_pipeline::common::RigIntrinsicsManualInit,
}

/// One rig-stage fit: the rig BA's cameras, extrinsics, rig poses, cover
/// and shifts; and, with the term, the same BA with the shifts held at the
/// per-camera estimates.
struct RigFit {
    cameras: Vec<CameraParams>,
    cam_se3_rig: Vec<Iso3>,
    rig_se3_target: Vec<Iso3>,
    cover: Option<TargetCover>,
    shifts: Option<Vec<BlurShift>>,
    uncertainty: Uncertainty,
    held: Option<Box<RigFit>>,
}

fn subset(d: &RigDataset<RobotPoseMeta>, views: &[usize]) -> Result<RigDataset<RobotPoseMeta>> {
    Ok(RigDataset::new(
        views.iter().map(|&v| d.views[v].clone()).collect(),
        d.num_cameras,
    )?)
}

fn without_meta(d: &RigDataset<RobotPoseMeta>) -> Result<RigDataset<NoMeta>> {
    Ok(RigDataset::new(
        d.views
            .iter()
            .map(|v| RigView::new(RigViewObs::new(v.obs.cameras.clone()), NoMeta))
            .collect(),
        d.num_cameras,
    )?)
}

fn fit_rig(case: &RigCase, views: &[usize], variant: Variant) -> Result<RigFit> {
    let mut config = case.config.clone();
    if variant.cover() {
        config.target.cover = Some(TargetCoverSpec::given(COVER_M));
    }
    if variant.term() {
        config.target.blur_shift = Some(BlurShiftConfig::new());
    }
    let data = subset(&case.dataset, views)?;
    let mut session = CalibrationSession::<RigHandeyeProblem>::new();
    session.set_config(config.clone())?;
    session.set_input(data.clone())?;
    step_intrinsics_init_all_with_seed(&mut session, case.seed.clone(), None)?;
    let intrinsics = step_intrinsics_optimize_all(&mut session, None)?;
    let init = step_rig_init(&mut session, None)?;
    let ba = step_rig_optimize(&mut session, None)?;
    let cover = variant
        .cover()
        .then(|| TargetCover::new(COVER_M, 1.5))
        .transpose()?;
    // The same rig BA by the problem builder, with each camera's shift
    // refined (for its covariance) and held at its per-camera estimate.
    let direct = |estimate_blur_shift: bool| -> Result<RigFit> {
        let n = data.num_cameras;
        let fix = (0..n)
            .map(|i| config.camera_for(i).fix.clone())
            .collect::<Vec<_>>();
        let initial = RigExtrinsicsParams::new(
            intrinsics.cameras.clone(),
            init.initial_cam_se3_rig.clone(),
            init.initial_rig_se3_target.clone(),
        )
        .with_target_cover(cover)
        .with_blur_shift(intrinsics.blur_shift.clone());
        let est = optimize_rig_extrinsics(
            without_meta(&data)?,
            initial,
            RigExtrinsicsSolveOptions {
                robust_loss: config.rig.reprojection_loss,
                fix,
                fix_extrinsics: (0..n)
                    .map(|i| i == config.rig.reference_camera_idx)
                    .collect(),
                estimate_blur_shift: estimate_blur_shift && variant.term(),
                ..Default::default()
            },
            BackendSolveOptions {
                max_iters: config.solver.max_iters,
                ..Default::default()
            },
        )?;
        Ok(RigFit {
            cameras: est.params.cameras,
            cam_se3_rig: est.params.cam_se3_rig,
            rig_se3_target: est.params.rig_se3_target,
            cover,
            shifts: est.params.blur_shift,
            uncertainty: est.uncertainty,
            held: None,
        })
    };
    let uncertainty = direct(true)?.uncertainty;
    let held = if variant.term() {
        Some(Box::new(direct(false)?))
    } else {
        None
    };
    Ok(RigFit {
        cameras: ba.cameras,
        cam_se3_rig: ba.cam_se3_rig,
        rig_se3_target: ba.rig_se3_target,
        cover,
        shifts: ba.blur_shift,
        uncertainty,
        held,
    })
}

/// Held-out errors per camera of `views` under `fit`: each view's rig pose
/// solved with the cameras, extrinsics, cover and shifts held.
fn rig_held_out(
    case: &RigCase,
    fit: &RigFit,
    views: &[usize],
    start: &[Iso3],
    acc: &mut [Acc],
) -> Result<()> {
    let data = without_meta(&subset(&case.dataset, views)?)?;
    let n = data.num_cameras;
    let spec_fix = fit
        .cameras
        .iter()
        .map(|c| c.spec().map(CameraFix::all).context("spec"))
        .collect::<Result<Vec<_>>>()?;
    let initial = RigExtrinsicsParams::new(
        fit.cameras.clone(),
        fit.cam_se3_rig.clone(),
        views.iter().map(|&v| start[v]).collect(),
    )
    .with_target_cover(fit.cover)
    .with_blur_shift(fit.shifts.clone());
    let solved = optimize_rig_extrinsics(
        data.clone(),
        initial,
        RigExtrinsicsSolveOptions {
            robust_loss: RobustLoss::Huber { scale: 1.0 },
            fix: spec_fix,
            fix_extrinsics: vec![true; n],
            ..Default::default()
        },
        backend(),
    )?;
    for (view, rig_se3_target) in data.views.iter().zip(&solved.params.rig_se3_target) {
        for (cam, obs) in view.obs.cameras.iter().enumerate() {
            let Some(obs) = obs else { continue };
            let pose = fit.cam_se3_rig[cam] * rig_se3_target;
            let shift = fit.shifts.as_ref().map(|s| s[cam]);
            score(
                &fit.cameras[cam],
                &pose,
                obs,
                shift,
                fit.cover.as_ref(),
                &mut acc[cam],
            )?;
        }
    }
    Ok(())
}

fn rig(entry: &BenchEntry) -> Result<()> {
    let spec = dataset_spec(entry)?;
    let detected = detect_rig_handeye(
        &spec,
        &entry.data_root,
        entry.board.as_ref(),
        &detection_cache(),
    )?;
    let case = RigCase {
        dataset: detected.input,
        config: rig_handeye_config(entry),
        seed: rig_handeye_intrinsics_seed(entry, &spec)?,
    };
    let n = case.dataset.views.len();
    let ncam = case.dataset.num_cameras;
    let all: Vec<usize> = (0..n).collect();
    // One set of rig poses to start the held-out solves from.
    let start = fit_rig(&case, &all, Variant::Both)?;
    for cam in 0..ncam {
        let (mean, spread, sharp) = blur_stats(
            case.dataset
                .views
                .iter()
                .filter_map(|v| v.obs.cameras[cam].as_ref()),
        );
        println!(
            "{}: cam{cam} blur mean {mean:.2} px spread {spread:.3} sharp {sharp:.2}",
            entry.id
        );
    }
    for variant in [Variant::None, Variant::Cover, Variant::Term, Variant::Both] {
        let full = fit_rig(&case, &all, variant)?;
        let mut acc = vec![Acc::default(); ncam];
        let mut acc_held = vec![Acc::default(); ncam];
        let mut folds: Vec<Vec<BlurShift>> = Vec::new();
        for k in 0..K_FOLDS {
            let train: Vec<usize> = all.iter().copied().filter(|v| v % K_FOLDS != k).collect();
            let test: Vec<usize> = all.iter().copied().filter(|v| v % K_FOLDS == k).collect();
            let fit = fit_rig(&case, &train, variant)?;
            rig_held_out(&case, &fit, &test, &start.rig_se3_target, &mut acc)?;
            if let Some(held) = &fit.held {
                rig_held_out(&case, held, &test, &start.rig_se3_target, &mut acc_held)?;
            }
            if let Some(s) = fit.shifts {
                folds.push(s);
            }
        }
        let mut pooled = Acc::default();
        for a in &acc {
            pooled.add(a);
        }
        let per_cam: Vec<String> = acc
            .iter()
            .map(|a| format!("{:.4}/{:.4}", a.rms(), a.sharp_rms()))
            .collect();
        println!(
            "{} {:5}: held-out rms {:.4} sharp {:.4} | per cam (all/sharp) {}",
            entry.id,
            variant.name(),
            pooled.rms(),
            pooled.sharp_rms(),
            per_cam.join(" ")
        );
        if full.held.is_some() {
            let mut pooled_held = Acc::default();
            for a in &acc_held {
                pooled_held.add(a);
            }
            println!(
                "{} {:5}: shifts held in the rig BA: held-out rms {:.4} sharp {:.4}",
                entry.id,
                variant.name(),
                pooled_held.rms(),
                pooled_held.sharp_rms()
            );
        }
        if let Some(shifts) = &full.shifts {
            for (cam, c) in shifts.iter().enumerate() {
                let ju = jackknife(&folds.iter().map(|f| f[cam].u()).collect::<Vec<_>>());
                let jv = jackknife(&folds.iter().map(|f| f[cam].v()).collect::<Vec<_>>());
                println!(
                    "{} {:5}: cam{cam} c = ({:+.4} ± {:.4} jk {ju:.4}, {:+.4} ± {:.4} jk {jv:.4})",
                    entry.id,
                    variant.name(),
                    c.u(),
                    sd(&full.uncertainty, &format!("cam{cam}.blur_shift.u")),
                    c.v(),
                    sd(&full.uncertainty, &format!("cam{cam}.blur_shift.v")),
                );
            }
        }
    }
    Ok(())
}
