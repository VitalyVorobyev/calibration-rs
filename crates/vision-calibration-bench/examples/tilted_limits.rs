//! Study harness (scaffolding, deleted at close-out): what limits each stage
//! of a six-camera tilted rig calibration — intrinsics, rig, hand-eye with
//! refined robot poses, laser planes — on private rig hand-eye registry
//! entries whose captures also hold one laser frame per target frame.
//!
//! Subcommands (all write JSON; tables are made from it):
//!
//! - `detect --registry R --out DIR ID...` detects each rig hand-eye entry's
//!   target frames (the dataset runner and the bench detection cache) and
//!   extracts the laser line of each `laser_<i>.png` paired with
//!   `target_<i>.png`, and writes `DIR/<ID>.json` (input + device seed).
//! - `rig --dump F --out O [--weighted]` per-camera intrinsics stage against
//!   the rig stage, in sample and held out (5 folds by image index), the
//!   cross-camera check, and independent per-camera laser-plane fits.
//! - `handeye --dump F --out O [--weighted]` hand-eye with refined and with
//!   rigid robot poses, a sweep of the robot prior, held-out views predicted
//!   through the robot chain, the pose-set geometry, and the joint laser
//!   calibration.
//! - `cross --a F --b F --out O [--weighted]` scores each capture's views
//!   with the other capture's calibration (target pose re-solved).
//! - `layer --dump F --out O --t-mm LIST [--index n] [--weighted]` the
//!   refractive-cover hypothesis: board points displaced to their apparent
//!   position through a flat layer of thickness t (index n, default 1.5) as
//!   seen from each camera's centre, rig re-fitted, in sample and held out.
//! - `synth --dump F --out O --t-mm t --noise px [--index n] [--seed s]`
//!   re-renders a dump from its own rig fit through a layer of thickness t
//!   with Gaussian pixel noise: the no-gain (t = 0) and recovery data for
//!   `layer`.
//!
//! Without `--weighted` the detector's centre covariances are dropped
//! (identical positions, uniform weights).
//!
//! ```text
//! cargo run --release -p vision-calibration-bench --features "tier-b laser" \
//!     --example tilted_limits -- detect --registry R --out DIR ID...
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use vision_calibration::common::config::{CameraConfig, RobotPoseConfig, RobotPosePrior};
use vision_calibration::common::{HandeyeSolution, RigIntrinsicsManualInit};
use vision_calibration::rig_handeye::{
    self as rh, RigHandeyeConfig, RigHandeyeExport, RigHandeyeProblem,
};
use vision_calibration::rig_handeye_laserline::{
    JointManualInit, RigHandeyeLaserlineConfig, RigHandeyeLaserlineInput,
    RigHandeyeLaserlineProblem, run_calibration_with_seed,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration_bench::detect::detection_cache;
use vision_calibration_bench::manifest::{dataset_spec, resolve_against};
use vision_calibration_bench::registry::load_registry;
use vision_calibration_core::{
    CameraFix, CameraModel, CameraModelSpec, CameraParams, CorrespondenceView, DistortionKind,
    Iso3, NoMeta, PlanarDataset, Pt2, Pt3, RigDataset, RigView, RigViewObs, RunControl, SensorKind,
    Uncertainty, View,
};
use vision_calibration_dataset::{
    ImagePattern, LaserExtractionSpec, LaserScanAxis, ProblemKind as SpecProblemKind,
};
use vision_calibration_detect::GrayImageView;
use vision_calibration_optim::{
    BackendSolveOptions, HandeyeMode, PlanarIntrinsicsParams, PlanarIntrinsicsSolveOptions,
    RigExtrinsicsParams, RigExtrinsicsSolveOptions, RobotPoseMeta, RobustLoss,
    optimize_planar_intrinsics_warm_start, optimize_rig_extrinsics,
    optimize_rig_extrinsics_warm_start,
};
use vision_calibration_pipeline::dataset_runner::{
    Detection as DetectionMode, LaserPixelExtractor, build_rig_handeye_laserline_input,
};
use vision_metrology::{
    ColAccess, Edge1DConfig, ImageView, LaserExtractConfig, LaserExtractor, ScanAxis,
};

const K_FOLDS: usize = 5;
const SHARP_PX: f64 = 1.5;
/// Blur-σ bin edges (px) for the residual-by-blur breakdown.
const BLUR_EDGES: [f64; 5] = [1.0, 1.5, 2.0, 2.5, 3.0];

// ───────────────────────────── dump ─────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
struct Dump {
    id: String,
    input: RigHandeyeLaserlineInput,
    seed: RigIntrinsicsManualInit,
    /// Image index (`target_<i>.png`) of each view.
    image_index: Vec<usize>,
    pitch_m: f64,
}

struct VmLaserExtractor;

impl LaserPixelExtractor for VmLaserExtractor {
    fn name(&self) -> &str {
        "vision-metrology-v0.1"
    }

    fn extract(
        &self,
        image: GrayImageView<'_>,
        spec: &LaserExtractionSpec,
    ) -> Result<Vec<[f64; 2]>, Box<dyn std::error::Error + Send + Sync>> {
        let width = image.width() as usize;
        let height = image.height() as usize;
        let view = ImageView::<u8>::from_slice(width, height, width, image.pixels())
            .map_err(|e| format!("image view ({width}x{height}): {e:?}"))?;
        let (axis, scan_len) = match spec.scan_axis {
            LaserScanAxis::Cols => (
                ScanAxis::Cols {
                    access: ColAccess::Gather,
                },
                width,
            ),
            LaserScanAxis::Rows => (ScanAxis::Rows, height),
        };
        let cfg = LaserExtractConfig {
            axis,
            edge_cfg: Edge1DConfig {
                sigma: spec.sigma as f32,
                pos_thresh: spec.pos_thresh as f32,
                neg_thresh: spec.neg_thresh as f32,
                ..Edge1DConfig::default()
            },
            ..LaserExtractConfig::default()
        };
        let mut extractor = LaserExtractor::new(cfg.edge_cfg.sigma);
        Ok(extractor
            .extract_line_u8(&view, 0..scan_len, &cfg, None)
            .points
            .into_iter()
            .map(|p| [f64::from(p.x), f64::from(p.y)])
            .collect())
    }
}

fn image_index(file: &Path) -> usize {
    file.file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default()
        .chars()
        .filter(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap_or(0)
}

fn detect(registry: &Path, out: &Path, ids: &[String]) -> Result<()> {
    use vision_calibration::device_seed::{DeviceSpec, rig_intrinsics_seed};
    let registry = load_registry(registry)?;
    std::fs::create_dir_all(out)?;
    for id in ids {
        let entry = registry
            .find(id)
            .with_context(|| format!("no entry {id}"))?;
        let mut spec = dataset_spec(entry)?;
        spec.topology = SpecProblemKind::RigHandeyeLaserline;
        spec.laser = Some(LaserExtractionSpec::default());
        for cam in &mut spec.cameras {
            let ImagePattern::List { paths } = &cam.images else {
                bail!("{id}: expected an image list");
            };
            let laser = paths
                .iter()
                .map(|p| PathBuf::from(p.to_string_lossy().replacen("target_", "laser_", 1)))
                .collect();
            cam.laser_images = Some(ImagePattern::List { paths: laser });
        }
        let pitch_m = match serde_json::to_value(&spec.target)?.get("pitch_m") {
            Some(v) => v.as_f64().unwrap_or(0.0),
            None => 0.0,
        };
        let t = Instant::now();
        let built = build_rig_handeye_laserline_input(
            &spec,
            &entry.data_root,
            DetectionMode::Cached(&detection_cache()),
            &VmLaserExtractor,
            &RunControl::default(),
        )
        .with_context(|| format!("{id}: build input"))?;
        let device_rel = entry.device_spec.as_ref().context("device_spec")?;
        let device = DeviceSpec::from_path(&resolve_against(&entry.data_root, device_rel))?;
        let cam_ids: Vec<&str> = spec.cameras.iter().map(|c| c.id.as_str()).collect();
        let seed = rig_intrinsics_seed(&device, &cam_ids)?;
        let image_index = built
            .view_paths
            .iter()
            .map(|cams| {
                cams.iter()
                    .flatten()
                    .next()
                    .map(|p| image_index(p))
                    .unwrap_or(usize::MAX)
            })
            .collect();
        let dump = Dump {
            id: id.clone(),
            input: built.input,
            seed,
            image_index,
            pitch_m,
        };
        eprintln!(
            "{id}: {} views of {}, {:.1} s",
            dump.input.num_views(),
            built.total_views,
            t.elapsed().as_secs_f64()
        );
        for c in 0..dump.input.num_cameras {
            let (mut nv, mut nf, mut nl, mut nlv) = (0, 0, 0, 0);
            for v in &dump.input.views {
                if let Some(o) = &v.obs.cameras[c] {
                    nv += 1;
                    nf += o.len();
                }
                if let Some(l) = &v.obs.laser_pixels[c] {
                    nlv += 1;
                    nl += l.len();
                }
            }
            eprintln!("  cam{c}: {nv} views {nf} markers, laser {nlv} views {nl} px");
        }
        std::fs::write(out.join(format!("{id}.json")), serde_json::to_vec(&dump)?)?;
    }
    Ok(())
}

// ───────────────────────────── shared helpers ─────────────────────────────

fn load_dump(path: &Path) -> Result<Dump> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn strip(v: &CorrespondenceView) -> CorrespondenceView {
    let mut out = CorrespondenceView::new(v.points_3d.clone(), v.points_2d.clone())
        .expect("same lengths as a valid view");
    if let Some(b) = v.blurs() {
        out = out.with_blur(b.to_vec()).expect("same lengths");
    }
    out
}

/// The rig hand-eye dataset of `views` (indices into the dump), with or
/// without the detector's covariances.
fn rig_dataset(d: &Dump, views: &[usize], weighted: bool) -> Result<RigDataset<RobotPoseMeta>> {
    let rv = views
        .iter()
        .map(|&v| {
            let view = &d.input.views[v];
            let cams = view
                .obs
                .cameras
                .iter()
                .map(|c| {
                    c.as_ref()
                        .map(|o| if weighted { o.clone() } else { strip(o) })
                })
                .collect();
            RigView::new(RigViewObs::new(cams), view.meta.clone())
        })
        .collect();
    Ok(RigDataset::new(rv, d.input.num_cameras)?)
}

fn config(huber: f64) -> RigHandeyeConfig {
    let mut cfg = RigHandeyeConfig::default();
    let loss = RobustLoss::Huber { scale: huber };
    cfg.intrinsics_optimize.reprojection_loss = loss;
    cfg.rig.reprojection_loss = loss;
    cfg.handeye_optimize.reprojection_loss = loss;
    cfg.handeye_init.handeye_mode = HandeyeMode::EyeInHand;
    cfg.camera = CameraConfig::new(CameraModelSpec::pinhole(
        DistortionKind::BrownConrady5,
        SensorKind::Scheimpflug,
    ));
    cfg.camera.fix = CameraFix::default();
    cfg.camera.fix.sensor = Some(Vec::new());
    cfg.camera.fix.distortion = Some(["k3", "p1", "p2"].iter().map(|s| s.to_string()).collect());
    cfg
}

struct RigRun {
    session: CalibrationSession<RigHandeyeProblem>,
    intr: vision_calibration::common::RigIntrinsicsOptimizeResult,
    rig: vision_calibration::common::RigOptimizeResult,
}

fn run_rig(
    ds: RigDataset<RobotPoseMeta>,
    seed: &RigIntrinsicsManualInit,
    cfg: RigHandeyeConfig,
) -> Result<RigRun> {
    let mut s = CalibrationSession::<RigHandeyeProblem>::new();
    s.set_input(ds)?;
    s.set_config(cfg)?;
    rh::step_intrinsics_init_all_with_seed(&mut s, seed.clone(), None)?;
    let intr = rh::step_intrinsics_optimize_all(&mut s, None)?;
    rh::step_rig_init(&mut s, None)?;
    let rig = rh::step_rig_optimize(&mut s, None)?;
    Ok(RigRun {
        session: s,
        intr,
        rig,
    })
}

fn run_handeye(base: &RigRun, robot: RobotPoseConfig) -> Result<RigHandeyeExport> {
    // The problem type is not `Clone`; the session round-trips through serde.
    let mut s: CalibrationSession<RigHandeyeProblem> =
        serde_json::from_value(serde_json::to_value(&base.session)?)?;
    s.update_config(|c| c.handeye_optimize.robot_poses = robot)?;
    rh::step_handeye_init(&mut s, None)?;
    rh::step_handeye_optimize(&mut s, None)?;
    Ok(s.export()?)
}

fn solve_opts() -> BackendSolveOptions {
    BackendSolveOptions {
        max_iters: 100,
        ..BackendSolveOptions::default()
    }
}

/// The pose of one camera's view, the camera held (Huber 1 px, unweighted).
fn solve_cam_pose(cam: &CameraParams, obs: &CorrespondenceView, init: Iso3) -> Result<Iso3> {
    let spec = cam.spec().context("camera spec")?;
    let dataset = PlanarDataset::new(vec![View::without_meta(strip(obs))])?;
    let params = PlanarIntrinsicsParams::new(cam.clone(), vec![init])?;
    let opts = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::Huber { scale: 1.0 },
        fix: CameraFix::all(spec),
        fix_poses: Vec::new(),
        bounds: None,
    };
    let est = optimize_planar_intrinsics_warm_start(&dataset, &params, opts, solve_opts())?;
    Ok(est.params.cam_se3_target[0])
}

/// The rig pose of one view, cameras and extrinsics held (Huber 1 px,
/// unweighted).
fn solve_rig_pose(
    cams: &[CameraParams],
    cam_se3_rig: &[Iso3],
    obs: &[Option<CorrespondenceView>],
    init: Iso3,
) -> Result<Iso3> {
    let n = cams.len();
    let o: Vec<Option<CorrespondenceView>> = obs.iter().map(|c| c.as_ref().map(strip)).collect();
    let ds = RigDataset::<NoMeta>::new(vec![RigView::new(RigViewObs::new(o), NoMeta)], n)?;
    let params = RigExtrinsicsParams::new(cams.to_vec(), cam_se3_rig.to_vec(), vec![init]);
    let fix = cams
        .iter()
        .map(|c| CameraFix::all(c.spec().expect("camera spec")))
        .collect();
    let opts = RigExtrinsicsSolveOptions {
        robust_loss: RobustLoss::Huber { scale: 1.0 },
        fix,
        fix_extrinsics: vec![true; n],
        fix_rig_poses: Vec::new(),
    };
    let est = optimize_rig_extrinsics_warm_start(ds, params, opts, solve_opts())?;
    Ok(est.params.rig_se3_target[0])
}

fn blur_sigma(obs: &CorrespondenceView, i: usize) -> Option<f64> {
    obs.blur(i).map(|b| {
        let [xx, _, yy] = b.psf_px();
        (0.5 * (xx + yy)).sqrt()
    })
}

fn blur_bin(b: Option<f64>) -> usize {
    match b {
        None => BLUR_EDGES.len() + 1,
        Some(b) => BLUR_EDGES
            .iter()
            .position(|&e| b < e)
            .unwrap_or(BLUR_EDGES.len()),
    }
}

/// Sum of squared errors and count.
#[derive(Default, Clone, Copy, Serialize)]
struct Acc {
    n: usize,
    ss: f64,
    sum: f64,
}

impl Acc {
    fn add(&mut self, e: f64) {
        self.n += 1;
        self.ss += e * e;
        self.sum += e;
    }
    fn merge(&mut self, o: &Acc) {
        self.n += o.n;
        self.ss += o.ss;
        self.sum += o.sum;
    }
}

/// Residuals of one camera's view at `pose`: total, sharp, per blur bin; the
/// mean depth (m) and blur (px) of the projected points.
#[derive(Default, Clone, Serialize)]
struct ViewRes {
    all: Acc,
    sharp: Acc,
    bins: Vec<Acc>,
    depth: f64,
    blur: f64,
    /// Mean signed residual (px), the view's pixel offset.
    mean_dx: f64,
    mean_dy: f64,
}

fn view_res(model: &CameraModel, pose: &Iso3, obs: &CorrespondenceView) -> ViewRes {
    let mut r = ViewRes {
        bins: vec![Acc::default(); BLUR_EDGES.len() + 2],
        ..ViewRes::default()
    };
    let (mut dsum, mut bsum, mut bn) = (0.0, 0.0, 0usize);
    let (mut sx, mut sy) = (0.0, 0.0);
    for (i, (p3, p2)) in obs.points_3d.iter().zip(&obs.points_2d).enumerate() {
        let pc = pose * p3;
        let Some(px) = model.project_point(&pc) else {
            continue;
        };
        let e = (px - p2).norm();
        sx += px.x - p2.x;
        sy += px.y - p2.y;
        let b = blur_sigma(obs, i);
        r.all.add(e);
        if b.is_some_and(|b| b < SHARP_PX) {
            r.sharp.add(e);
        }
        r.bins[blur_bin(b)].add(e);
        dsum += pc.z;
        if let Some(b) = b {
            bsum += b;
            bn += 1;
        }
    }
    let n = r.all.n.max(1) as f64;
    r.depth = dsum / n;
    r.blur = bsum / bn.max(1) as f64;
    r.mean_dx = sx / n;
    r.mean_dy = sy / n;
    r
}

fn rms(a: &Acc) -> f64 {
    (a.ss / a.n.max(1) as f64).sqrt()
}

fn iso_json(t: &Iso3) -> Value {
    let q = t.rotation.coords;
    let v = t.translation.vector;
    json!([q.x, q.y, q.z, q.w, v.x, v.y, v.z])
}

/// `a⁻¹·b` as a rotation vector (mrad) and translation (mm).
fn pose_delta(a: &Iso3, b: &Iso3) -> Value {
    let d = a.inverse() * b;
    let r = d.rotation.scaled_axis() * 1e3;
    let t = d.translation.vector * 1e3;
    json!({"rot_mrad": [r.x, r.y, r.z], "t_mm": [t.x, t.y, t.z]})
}

fn camera_json(c: &CameraParams) -> Value {
    let [k, _, d, s] = c.blocks();
    json!({"projection": k, "distortion": d, "sensor": s, "layout": 2})
}

fn uncertainty_json(u: &Uncertainty) -> Value {
    match u.covariance() {
        None => json!({"available": false, "detail": format!("{u:?}")}),
        Some(cov) => {
            let sig: BTreeMap<String, f64> = cov
                .labels
                .iter()
                .map(|l| (l.clone(), cov.std_dev(l).unwrap_or(f64::NAN)))
                .collect();
            json!({
                "available": true,
                "sigma": sig,
                "labels": cov.labels,
                "covariance": cov.covariance,
                "fixed": cov.fixed,
                "noise": serde_json::to_value(&cov.noise).unwrap_or(Value::Null),
                "view_scatter": cov.view_scatter,
                "dof": cov.dof,
            })
        }
    }
}

fn models(cams: &[CameraParams]) -> Result<Vec<CameraModel>> {
    cams.iter().map(|c| Ok(c.build()?)).collect()
}

fn all_views(d: &Dump) -> Vec<usize> {
    (0..d.input.num_views()).collect()
}

fn fold_of(d: &Dump, v: usize) -> usize {
    d.image_index[v] % K_FOLDS
}

// ───────────────────────────── rig ─────────────────────────────

/// In-sample residuals of a rig run, per (view, cam): A per-camera stage, B
/// rig-stage cameras with each camera's pose re-solved, C rig stage.
fn rig_in_sample(d: &Dump, views: &[usize], run: &RigRun) -> Result<Vec<Value>> {
    let ma = models(&run.intr.cameras)?;
    let mc = models(&run.rig.cameras)?;
    let mut out = Vec::new();
    for (k, &v) in views.iter().enumerate() {
        for c in 0..d.input.num_cameras {
            let Some(obs) = &d.input.views[v].obs.cameras[c] else {
                continue;
            };
            let Some(pa) = run.intr.cam_se3_target[k][c] else {
                continue;
            };
            let pc = run.rig.cam_se3_rig[c] * run.rig.rig_se3_target[k];
            let pb = solve_cam_pose(&run.rig.cameras[c], obs, pc)?;
            let ra = view_res(&ma[c], &pa, obs);
            let rb = view_res(&mc[c], &pb, obs);
            let rc = view_res(&mc[c], &pc, obs);
            out.push(json!({
                "view": v, "image": d.image_index[v], "cam": c,
                "a": ra, "b": rb, "c": rc,
                "pose_b_vs_c": pose_delta(&pb, &pc),
                "pose_a_vs_c": pose_delta(&pa, &pc),
            }));
        }
    }
    Ok(out)
}

/// Held-out residuals per (view, cam): per fold, the rig is fitted to the
/// other folds and each held-out view scored A (per-camera stage camera, its
/// own pose), B (rig camera, own pose), C (rig, one pose for the view).
fn rig_held_out(
    d: &Dump,
    weighted: bool,
    cfg: &RigHandeyeConfig,
    full: &RigRun,
) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for k in 0..K_FOLDS {
        let train: Vec<usize> = all_views(d)
            .into_iter()
            .filter(|&v| fold_of(d, v) != k)
            .collect();
        let test: Vec<usize> = all_views(d)
            .into_iter()
            .filter(|&v| fold_of(d, v) == k)
            .collect();
        let t = Instant::now();
        let run = run_rig(rig_dataset(d, &train, weighted)?, &d.seed, cfg.clone())?;
        eprintln!("  fold {k}: rig fit {:.1} s", t.elapsed().as_secs_f64());
        let ma = models(&run.intr.cameras)?;
        let mc = models(&run.rig.cameras)?;
        for &v in &test {
            let obs = &d.input.views[v].obs.cameras;
            let init = full.rig.rig_se3_target[v];
            let rp = match solve_rig_pose(&run.rig.cameras, &run.rig.cam_se3_rig, obs, init) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("  view {v}: rig pose failed: {e:#}");
                    continue;
                }
            };
            for c in 0..d.input.num_cameras {
                let Some(o) = &obs[c] else { continue };
                let pc = run.rig.cam_se3_rig[c] * rp;
                let pa = solve_cam_pose(&run.intr.cameras[c], o, pc)?;
                let pb = solve_cam_pose(&run.rig.cameras[c], o, pc)?;
                out.push(json!({
                    "fold": k, "view": v, "image": d.image_index[v], "cam": c,
                    "a": view_res(&ma[c], &pa, o),
                    "b": view_res(&mc[c], &pb, o),
                    "c": view_res(&mc[c], &pc, o),
                }));
            }
        }
    }
    Ok(out)
}

/// The rig BA's covariance: the pipeline's rig bundle adjustment re-run from
/// its own solution with the covariance on.
fn rig_covariance(d: &Dump, weighted: bool, run: &RigRun, cfg: &RigHandeyeConfig) -> Result<Value> {
    let full = rig_dataset(d, &all_views(d), weighted)?;
    let views = full
        .views
        .iter()
        .map(|v| RigView::new(v.obs.clone(), NoMeta))
        .collect();
    let ds = RigDataset::<NoMeta>::new(views, full.num_cameras)?;
    let params = RigExtrinsicsParams::new(
        run.rig.cameras.clone(),
        run.rig.cam_se3_rig.clone(),
        run.rig.rig_se3_target.clone(),
    );
    let fix = (0..full.num_cameras)
        .map(|i| cfg.camera_for(i).fix.clone())
        .collect();
    let mut fix_extrinsics = vec![false; full.num_cameras];
    fix_extrinsics[0] = true;
    let opts = RigExtrinsicsSolveOptions {
        robust_loss: cfg.rig.reprojection_loss,
        fix,
        fix_extrinsics,
        fix_rig_poses: Vec::new(),
    };
    let est = optimize_rig_extrinsics(ds, params, opts, solve_opts())?;
    // How far the re-run moved (it should not).
    let moved: Vec<Value> = est
        .params
        .cam_se3_rig
        .iter()
        .zip(&run.rig.cam_se3_rig)
        .map(|(a, b)| pose_delta(b, a))
        .collect();
    Ok(
        json!({"uncertainty": uncertainty_json(&est.uncertainty), "moved": moved,
              "mean_reproj": est.mean_reproj_error}),
    )
}

/// Board point key in micrometres.
fn key(p: &Pt3) -> (i64, i64) {
    ((p.x * 1e6).round() as i64, (p.y * 1e6).round() as i64)
}

/// Cross-camera check of a rig (rig frame, no per-view pose): board points
/// seen by ≥ 2 cameras are triangulated; leave-one-camera-out reprojection
/// into the left-out camera, 3D difference, and triangulated distances
/// against the nominal board distances (by class in pitches).
/// A board point and the cameras that see it, with their pixel.
type Sightings = (Pt3, Vec<(usize, Pt2)>);

fn cross_camera(
    d: &Dump,
    cams: &[CameraParams],
    cam_se3_rig: &[Iso3],
    rig_se3_target: &[Iso3],
) -> Result<Value> {
    use vision_calibration_core::{CalibratedRig, PointCovariance};
    use vision_mvg_free::*;
    let rig = CalibratedRig::new(cams.to_vec(), cam_se3_rig.to_vec(), Uncertainty::default())?;
    let ms = models(cams)?;
    let n_cam = cams.len();
    let pitch = d.pitch_m;
    let mut loo_px: Vec<Acc> = vec![Acc::default(); n_cam];
    let mut diff3d: Vec<Acc> = vec![Acc::default(); n_cam];
    let mut classes: Vec<(Acc, f64)> = vec![(Acc::default(), 0.0); 3];
    let mut pairs_by_cams: BTreeMap<String, usize> = BTreeMap::new();
    let mut n_multi = 0usize;
    // Triangulated points in the board frame: [view, x, y, z, n_cams] (mm).
    let mut board_pts: Vec<[f64; 5]> = Vec::new();
    for (vi, view) in d.input.views.iter().enumerate() {
        let mut pts: BTreeMap<(i64, i64), Sightings> = BTreeMap::new();
        for (c, obs) in view.obs.cameras.iter().enumerate() {
            let Some(obs) = obs else { continue };
            for (p3, p2) in obs.points_3d.iter().zip(&obs.points_2d) {
                pts.entry(key(p3))
                    .or_insert((*p3, Vec::new()))
                    .1
                    .push((c, *p2));
            }
        }
        let multi: Vec<_> = pts.iter().filter(|(_, (_, o))| o.len() >= 2).collect();
        n_multi += multi.len();
        for (_, (_, o)) in &multi {
            let k: Vec<String> = o.iter().map(|(c, _)| c.to_string()).collect();
            *pairs_by_cams.entry(k.join("")).or_default() += 1;
        }
        let tri = |o: &[(usize, Pt2)], skip: Option<usize>| -> Option<Pt3> {
            let obs: Vec<(usize, Pt2)> = o
                .iter()
                .filter(|(c, _)| Some(*c) != skip)
                .copied()
                .collect();
            if obs.len() < 2 {
                return None;
            }
            triangulate_dlt_refine(&rig, &ms, cam_se3_rig, &obs)
        };
        let full: BTreeMap<(i64, i64), Pt3> = multi
            .iter()
            .filter_map(|(k, (_, o))| tri(o, None).map(|p| (**k, p)))
            .collect();
        let target_se3_rig = rig_se3_target[vi].inverse();
        for (k, p) in &full {
            let q = target_se3_rig * p;
            let nom = pts[k].0;
            board_pts.push([
                vi as f64,
                nom.x * 1e3,
                nom.y * 1e3,
                q.z * 1e3,
                pts[k].1.len() as f64,
            ]);
        }
        let keys: Vec<_> = full.keys().copied().collect();
        for (a, ka) in keys.iter().enumerate() {
            for kb in &keys[a + 1..] {
                let nominal = (pts[ka].0 - pts[kb].0).norm();
                let cl = if nominal < 1.2 * pitch {
                    Some(0)
                } else if nominal < 5.0 * pitch {
                    Some(1)
                } else if nominal < 15.0 * pitch {
                    Some(2)
                } else {
                    None
                };
                if let Some(cl) = cl {
                    let e = (full[ka] - full[kb]).norm() - nominal;
                    classes[cl].0.add(e);
                    classes[cl].1 += nominal;
                }
            }
        }
        for c in 0..n_cam {
            for (k, (_, o)) in &multi {
                if o.len() < 3 || !o.iter().any(|(cc, _)| *cc == c) {
                    continue;
                }
                let Some(p) = tri(o, Some(c)) else { continue };
                if let Some(f) = full.get(*k) {
                    diff3d[c].add((f - p).norm());
                }
                let obs = o.iter().find(|(cc, _)| *cc == c).expect("present").1;
                if let Some(px) = ms[c].project_point(&(cam_se3_rig[c] * p)) {
                    loo_px[c].add((px - obs).norm());
                }
            }
        }
    }
    let _ = PointCovariance::isotropic(1.0);
    let cls: Vec<Value> = classes
        .iter()
        .zip(["nearest", "1.2-5 pitch", "5-15 pitch"])
        .map(|((a, nom), l)| {
            json!({"class": l, "n": a.n, "mean_signed_um": a.sum / a.n.max(1) as f64 * 1e6,
                   "rms_um": rms(a) * 1e6, "mean_nominal_mm": nom / a.n.max(1) as f64 * 1e3,
                   "scale_ppm": if *nom > 0.0 { a.sum / nom * 1e6 } else { 0.0 }})
        })
        .collect();
    Ok(json!({
        "points_multi": n_multi,
        "camera_sets": pairs_by_cams,
        "loo_px": loo_px.iter().map(|a| json!({"n": a.n, "rms": rms(a), "mean": a.sum / a.n.max(1) as f64})).collect::<Vec<_>>(),
        "diff3d_um": diff3d.iter().map(|a| json!({"n": a.n, "rms": rms(a) * 1e6})).collect::<Vec<_>>(),
        "distance": cls,
        "board_points": board_pts,
    }))
}

/// Small self-contained triangulation (the study does not depend on
/// `vision-mvg`): linear DLT on normalized rays in the rig frame, then
/// Gauss-Newton on the pixel reprojection error with numeric derivatives.
mod vision_mvg_free {
    use super::*;

    pub fn triangulate_dlt_refine(
        _rig: &vision_calibration_core::CalibratedRig,
        ms: &[CameraModel],
        cam_se3_rig: &[Iso3],
        obs: &[(usize, Pt2)],
    ) -> Option<Pt3> {
        // Midpoint of rays (least squares closest point).
        let mut a = Matrix3::<f64>::zeros();
        let mut b = Vector3::<f64>::zeros();
        for (c, px) in obs {
            let ray = ms[*c].backproject_pixel(px);
            let rig_se3_cam = cam_se3_rig[*c].inverse();
            let o = rig_se3_cam * Pt3::from(ray.origin);
            let dir = (rig_se3_cam.rotation * ray.direction).normalize();
            let m = Matrix3::identity() - dir * dir.transpose();
            a += m;
            b += m * o.coords;
        }
        let mut x = a.try_inverse()? * b;
        // Gauss-Newton on reprojection.
        for _ in 0..10 {
            let mut jtj = Matrix3::<f64>::zeros();
            let mut jtr = Vector3::<f64>::zeros();
            for (c, px) in obs {
                let f = |p: &Vector3<f64>| -> Option<Pt2> {
                    ms[*c].project_point(&(cam_se3_rig[*c] * Pt3::from(*p)))
                };
                let r0 = f(&x)? - px;
                let mut j = nalgebra::Matrix2x3::<f64>::zeros();
                for k in 0..3 {
                    let mut xp = x;
                    let h = 1e-7;
                    xp[k] += h;
                    let r1 = f(&xp)? - px;
                    j.set_column(k, &((r1 - r0) / h));
                }
                jtj += j.transpose() * j;
                jtr += j.transpose() * r0;
            }
            let step = jtj.try_inverse()? * jtr;
            x -= step;
            if step.norm() < 1e-10 {
                break;
            }
        }
        // In front of every camera.
        for (c, _) in obs {
            if (cam_se3_rig[*c] * Pt3::from(x)).z <= 0.0 {
                return None;
            }
        }
        Some(Pt3::from(x))
    }
}

/// Laser points of one camera's view in its camera frame: each laser pixel's
/// ray cut with the target plane at `cam_se3_target`.
fn laser_points(model: &CameraModel, cam_se3_target: &Iso3, pixels: &[Pt2]) -> Vec<Vector3<f64>> {
    let n = cam_se3_target.rotation * Vector3::z();
    let p0 = cam_se3_target.translation.vector;
    pixels
        .iter()
        .filter_map(|px| {
            let ray = model.backproject_pixel(px);
            let den = n.dot(&ray.direction);
            if den.abs() < 1e-12 {
                return None;
            }
            let s = n.dot(&(p0 - ray.origin)) / den;
            (s > 0.0).then(|| ray.origin + ray.direction * s)
        })
        .collect()
}

/// Plane `n·x = d` (d > 0) through `pts`, trimmed at 3 robust σ (3 rounds).
fn fit_plane(pts: &[Vector3<f64>]) -> Option<(Vector3<f64>, f64, f64, usize)> {
    let mut keep: Vec<bool> = vec![true; pts.len()];
    let mut res = None;
    for _ in 0..4 {
        let sel: Vec<&Vector3<f64>> = pts
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(p, _)| p)
            .collect();
        if sel.len() < 10 {
            return None;
        }
        let c = sel.iter().fold(Vector3::zeros(), |a, p| a + **p) / sel.len() as f64;
        let mut m = Matrix3::zeros();
        for p in &sel {
            let q = **p - c;
            m += q * q.transpose();
        }
        let eig = SymmetricEigen::new(m);
        let i = eig.eigenvalues.imin();
        let mut n: Vector3<f64> = eig.eigenvectors.column(i).into();
        let mut d = n.dot(&c);
        if d < 0.0 {
            n = -n;
            d = -d;
        }
        let r: Vec<f64> = pts.iter().map(|p| n.dot(p) - d).collect();
        let mut abs: Vec<f64> = r
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(r, _)| r.abs())
            .collect();
        abs.sort_by(f64::total_cmp);
        let mad = abs[abs.len() / 2] * 1.4826;
        let thr = (3.0 * mad).max(1e-6);
        let ss: f64 = r
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(r, _)| r * r)
            .sum();
        let nk = keep.iter().filter(|k| **k).count();
        res = Some((n, d, (ss / nk as f64).sqrt(), nk));
        keep = r.iter().map(|r| r.abs() < thr).collect();
    }
    res
}

/// Independent per-camera laser plane in the camera frame from per-view
/// target poses; bootstrap over views (200, fixed seed) for its σ.
fn laser_planes(
    d: &Dump,
    cams: &[CameraParams],
    pose: impl Fn(usize, usize) -> Option<Iso3>,
) -> Result<Vec<Value>> {
    let ms = models(cams)?;
    let mut out = Vec::new();
    for c in 0..d.input.num_cameras {
        let mut per_view: Vec<(usize, Vec<Vector3<f64>>)> = Vec::new();
        for (v, view) in d.input.views.iter().enumerate() {
            let (Some(px), Some(p)) = (&view.obs.laser_pixels[c], pose(v, c)) else {
                continue;
            };
            per_view.push((v, laser_points(&ms[c], &p, px)));
        }
        let all: Vec<Vector3<f64>> = per_view.iter().flat_map(|(_, p)| p.clone()).collect();
        let Some((n, dd, prms, nk)) = fit_plane(&all) else {
            out.push(json!({"cam": c, "available": false}));
            continue;
        };
        // Per-view residual RMS against the full plane.
        let pv: Vec<Value> = per_view
            .iter()
            .map(|(v, p)| {
                let r: Vec<f64> = p.iter().map(|x| n.dot(x) - dd).collect();
                let m = r.iter().sum::<f64>() / r.len().max(1) as f64;
                let s = (r.iter().map(|x| x * x).sum::<f64>() / r.len().max(1) as f64).sqrt();
                json!({"view": v, "image": d.image_index[*v], "n": r.len(), "mean_mm": m * 1e3, "rms_mm": s * 1e3,
                       "depth_mm": p.iter().map(|x| x.z).sum::<f64>() / p.len().max(1) as f64 * 1e3})
            })
            .collect();
        let centroid = all.iter().fold(Vector3::zeros(), |a, p| a + p) / all.len() as f64;
        // Bootstrap over views.
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (c as u64);
        let mut boots: Vec<[f64; 4]> = Vec::new();
        for _ in 0..200 {
            let mut pts = Vec::new();
            for _ in 0..per_view.len() {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let i = ((rng >> 33) as usize) % per_view.len();
                pts.extend_from_slice(&per_view[i].1);
            }
            if let Some((nb, db, _, _)) = fit_plane(&pts) {
                let nb = if nb.dot(&n) < 0.0 { -nb } else { nb };
                boots.push([nb.x, nb.y, nb.z, nb.dot(&centroid) - db]);
            }
        }
        out.push(json!({
            "cam": c, "available": true,
            "normal": [n.x, n.y, n.z], "d_mm": dd * 1e3,
            "rms_mm": prms * 1e3, "points": all.len(), "kept": nk, "views": per_view.len(),
            "centroid_mm": [centroid.x * 1e3, centroid.y * 1e3, centroid.z * 1e3],
            "bootstrap": boots,
            "per_view": pv,
        }));
    }
    Ok(out)
}

fn cmd_rig(dump: &Path, out: &Path, weighted: bool) -> Result<()> {
    let d = load_dump(dump)?;
    let cfg = config(1.0);
    let views = all_views(&d);
    let mut result = serde_json::Map::new();
    result.insert("id".into(), json!(d.id));
    result.insert("weighted".into(), json!(weighted));
    result.insert("image_index".into(), json!(d.image_index));
    let mut full_default: Option<RigRun> = None;
    for (name, refine) in [("refine_intrinsics", true), ("fixed_intrinsics", false)] {
        let mut c = cfg.clone();
        c.rig.refine_intrinsics = refine;
        c.rig.refine_sensor = refine;
        let t = Instant::now();
        let run = run_rig(rig_dataset(&d, &views, weighted)?, &d.seed, c)?;
        eprintln!(
            "{name}: rig fit {:.1} s, rig mean {:.4}",
            t.elapsed().as_secs_f64(),
            run.rig.mean_reproj_error
        );
        let ins = rig_in_sample(&d, &views, &run)?;
        result.insert(
            name.into(),
            json!({
                "intr_cameras": run.intr.cameras.iter().map(camera_json).collect::<Vec<_>>(),
                "rig_cameras": run.rig.cameras.iter().map(camera_json).collect::<Vec<_>>(),
                "cam_se3_rig": run.rig.cam_se3_rig.iter().map(iso_json).collect::<Vec<_>>(),
                "rig_se3_target": run.rig.rig_se3_target.iter().map(iso_json).collect::<Vec<_>>(),
                "intr_per_cam_mean": run.intr.per_cam_reproj_errors,
                "rig_per_cam_mean": run.rig.per_cam_reproj_errors,
                "in_sample": ins,
            }),
        );
        if refine {
            full_default = Some(run);
        }
    }
    let full = full_default.expect("default variant ran");
    eprintln!("covariance");
    result.insert("rig_cov".into(), rig_covariance(&d, weighted, &full, &cfg)?);
    eprintln!("cross-camera");
    result.insert(
        "cross_camera".into(),
        cross_camera(
            &d,
            &full.rig.cameras,
            &full.rig.cam_se3_rig,
            &full.rig.rig_se3_target,
        )?,
    );
    eprintln!("laser planes");
    let intr_pose = |v: usize, c: usize| full.intr.cam_se3_target[v][c];
    let rig_pose = |v: usize, c: usize| {
        d.input.views[v].obs.cameras[c]
            .as_ref()
            .map(|_| full.rig.cam_se3_rig[c] * full.rig.rig_se3_target[v])
    };
    result.insert(
        "laser_intr_pose".into(),
        json!(laser_planes(&d, &full.intr.cameras, intr_pose)?),
    );
    result.insert(
        "laser_rig_pose".into(),
        json!(laser_planes(&d, &full.rig.cameras, rig_pose)?),
    );
    eprintln!("held out");
    let mut c = cfg.clone();
    c.rig.refine_intrinsics = true;
    result.insert(
        "held_out".into(),
        json!(rig_held_out(&d, weighted, &c, &full)?),
    );
    std::fs::write(out, serde_json::to_vec_pretty(&Value::Object(result))?)?;
    Ok(())
}

// ───────────────────────────── hand-eye ─────────────────────────────

fn eih(export: &RigHandeyeExport) -> Result<(Iso3, Iso3)> {
    match &export.handeye {
        HandeyeSolution::EyeInHand {
            gripper_se3_rig,
            base_se3_target,
        } => Ok((*gripper_se3_rig, *base_se3_target)),
        _ => bail!("not eye-in-hand"),
    }
}

fn export_summary(export: &RigHandeyeExport) -> Result<Value> {
    let (x, b) = eih(export)?;
    let mut per_cam: Vec<Acc> = vec![Acc::default(); export.cameras.len()];
    for r in &export.diagnostics.per_feature_residuals.target {
        if let Some(e) = r.error_px {
            per_cam[r.camera].add(e);
        }
    }
    let mut pooled = Acc::default();
    per_cam.iter().for_each(|a| pooled.merge(a));
    Ok(json!({
        "gripper_se3_rig": iso_json(&x),
        "base_se3_target": iso_json(&b),
        "cam_se3_rig": export.cam_se3_rig.iter().map(iso_json).collect::<Vec<_>>(),
        "cameras": export.cameras.iter().map(camera_json).collect::<Vec<_>>(),
        "mean_px": export.mean_reproj_error,
        "pooled_rms_px": rms(&pooled),
        "per_cam_rms_px": per_cam.iter().map(rms).collect::<Vec<_>>(),
        "per_cam_mean_px": export.per_cam_reproj_errors,
        "robot": export.robot_refinement.as_ref().map(|r| json!({
            "deltas": r.deltas,
            "rot_sigma_deg": r.sigma.rot_sigma.to_degrees(),
            "trans_sigma_mm": r.sigma.trans_sigma * 1e3,
            "unresolved": format!("{:?}", r.unresolved),
        })),
        "uncertainty": uncertainty_json(&export.uncertainty),
    }))
}

/// Held-out views predicted through the robot chain with the robot pose as
/// given, from a calibration of the other folds.
fn predict_held_out(
    d: &Dump,
    export: &RigHandeyeExport,
    test: &[usize],
    init: &[Iso3],
) -> Result<Vec<Value>> {
    let (x, b) = eih(export)?;
    let ms = models(&export.cameras)?;
    let mut out = Vec::new();
    for &v in test {
        let g = d.input.views[v].meta.base_se3_gripper;
        let pred = (g * x).inverse() * b;
        let obs = &d.input.views[v].obs.cameras;
        let mut per_cam = Vec::new();
        let mut pooled = Acc::default();
        for c in 0..obs.len() {
            let Some(o) = &obs[c] else { continue };
            let r = view_res(&ms[c], &(export.cam_se3_rig[c] * pred), o);
            pooled.merge(&r.all);
            per_cam.push(json!({"cam": c, "res": r}));
        }
        let observed = solve_rig_pose(&export.cameras, &export.cam_se3_rig, obs, init[v]).ok();
        let tool = observed.map(|r| {
            let g_obs = b * r.inverse() * x.inverse();
            pose_delta(&g, &g_obs)
        });
        out.push(
            json!({"view": v, "image": d.image_index[v], "pooled_rms": rms(&pooled),
                        "per_cam": per_cam, "tool_delta": tool}),
        );
    }
    Ok(out)
}

fn pose_geometry(d: &Dump) -> Value {
    let g: Vec<Iso3> = d
        .input
        .views
        .iter()
        .map(|v| v.meta.base_se3_gripper)
        .collect();
    let mut m = Matrix3::<f64>::zeros();
    let mut angles = Vec::new();
    for i in 0..g.len() {
        for j in i + 1..g.len() {
            let r = (g[i].rotation.inverse() * g[j].rotation).scaled_axis();
            m += r * r.transpose();
            angles.push(r.norm().to_degrees());
        }
    }
    let n_pairs = angles.len().max(1) as f64;
    let eig = SymmetricEigen::new(m / n_pairs);
    let c = g
        .iter()
        .fold(Vector3::zeros(), |a, t| a + t.translation.vector)
        / g.len() as f64;
    let mut tc = Matrix3::<f64>::zeros();
    for t in &g {
        let q = t.translation.vector - c;
        tc += q * q.transpose();
    }
    let te = SymmetricEigen::new(tc / g.len() as f64);
    angles.sort_by(f64::total_cmp);
    json!({
        "views": g.len(),
        "relative_rotation_axis_rms_deg": eig.eigenvalues.iter().map(|e| e.max(0.0).sqrt().to_degrees()).collect::<Vec<_>>(),
        "relative_rotation_axes": (0..3).map(|k| { let v = eig.eigenvectors.column(k); json!([v[0], v[1], v[2]]) }).collect::<Vec<_>>(),
        "max_relative_angle_deg": angles.last(),
        "median_relative_angle_deg": angles[angles.len() / 2],
        "translation_sd_mm": te.eigenvalues.iter().map(|e| e.max(0.0).sqrt() * 1e3).collect::<Vec<_>>(),
        "translation_axes": (0..3).map(|k| { let v = te.eigenvectors.column(k); json!([v[0], v[1], v[2]]) }).collect::<Vec<_>>(),
        "poses": g.iter().map(iso_json).collect::<Vec<_>>(),
    })
}

fn cmd_handeye(dump: &Path, out: &Path, weighted: bool, skip_sweep: bool) -> Result<()> {
    let d = load_dump(dump)?;
    let cfg = config(1.0);
    let views = all_views(&d);
    let mut result = serde_json::Map::new();
    result.insert("id".into(), json!(d.id));
    result.insert("weighted".into(), json!(weighted));
    result.insert("geometry".into(), pose_geometry(&d));
    let t = Instant::now();
    let base = run_rig(rig_dataset(&d, &views, weighted)?, &d.seed, cfg.clone())?;
    eprintln!("rig {:.1} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let refined = run_handeye(&base, RobotPoseConfig::default())?;
    eprintln!(
        "hand-eye refined {:.1} s, mean {:.4}",
        t.elapsed().as_secs_f64(),
        refined.mean_reproj_error
    );
    result.insert("refined".into(), export_summary(&refined)?);
    let rigid = run_handeye(&base, RobotPoseConfig::Exact)?;
    eprintln!("hand-eye rigid mean {:.4}", rigid.mean_reproj_error);
    result.insert("rigid".into(), export_summary(&rigid)?);
    // The rig poses of the rig stage as they compare with the refined chain.
    result.insert(
        "rig_stage_rig_se3_target".into(),
        json!(
            base.rig
                .rig_se3_target
                .iter()
                .map(iso_json)
                .collect::<Vec<_>>()
        ),
    );

    if !skip_sweep {
        let mut sweep = Vec::new();
        for rot_deg in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0] {
            for trans_mm in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0] {
                let mut prior = RobotPosePrior::new(f64::to_radians(rot_deg), trans_mm * 1e-3);
                prior.estimate_sigma = false;
                let t = Instant::now();
                match run_handeye(&base, RobotPoseConfig::Refine(prior)) {
                    Ok(e) => {
                        eprintln!("sweep {rot_deg}° {trans_mm} mm: {:.4} px ({:.1} s)", e.mean_reproj_error, t.elapsed().as_secs_f64());
                        let mut s = export_summary(&e)?;
                        if let Some(o) = s.as_object_mut() {
                            o.remove("cameras");
                            if let Some(u) = o.get_mut("uncertainty").and_then(Value::as_object_mut) {
                                u.remove("covariance");
                            }
                        }
                        sweep.push(json!({"rot_deg": rot_deg, "trans_mm": trans_mm, "result": s}));
                    }
                    Err(e) => sweep.push(json!({"rot_deg": rot_deg, "trans_mm": trans_mm, "error": format!("{e:#}")})),
                }
            }
        }
        result.insert("sweep".into(), json!(sweep));
    }

    // Held out: fit on the other folds, predict through the robot chain.
    let mut held = Vec::new();
    for k in 0..K_FOLDS {
        let train: Vec<usize> = views
            .iter()
            .copied()
            .filter(|&v| fold_of(&d, v) != k)
            .collect();
        let test: Vec<usize> = views
            .iter()
            .copied()
            .filter(|&v| fold_of(&d, v) == k)
            .collect();
        let t = Instant::now();
        let r = run_rig(rig_dataset(&d, &train, weighted)?, &d.seed, cfg.clone())?;
        let e_ref = run_handeye(&r, RobotPoseConfig::default())?;
        let e_rig = run_handeye(&r, RobotPoseConfig::Exact)?;
        eprintln!("fold {k}: {:.1} s", t.elapsed().as_secs_f64());
        held.push(json!({
            "fold": k, "train": train, "test": test,
            "refined": {"summary": export_summary(&e_ref)?, "pred": predict_held_out(&d, &e_ref, &test, &base.rig.rig_se3_target)?},
            "rigid": {"summary": export_summary(&e_rig)?, "pred": predict_held_out(&d, &e_rig, &test, &base.rig.rig_se3_target)?},
        }));
    }
    result.insert("held_out".into(), json!(held));

    // Joint laser calibration warm-started from the refined hand-eye.
    let t = Instant::now();
    let joint = (|| -> Result<Value> {
        let mut input = d.input.clone();
        if !weighted {
            for v in &mut input.views {
                for c in v.obs.cameras.iter_mut().flatten() {
                    *c = strip(c);
                }
            }
        }
        let mut config = RigHandeyeLaserlineConfig::default();
        config.handeye = cfg.clone();
        let mut s = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
        s.set_input(input)?;
        s.set_config(config)?;
        let mut seed = JointManualInit::default();
        seed.rig_handeye = Some(refined.clone());
        run_calibration_with_seed(&mut s, seed)?;
        let e = s.export()?;
        Ok(json!({
            "planes_cam": serde_json::to_value(&e.laser_planes_cam)?,
            "planes_rig": serde_json::to_value(&e.laser_planes_rig)?,
            "per_cam_stats": serde_json::to_value(&e.per_cam_stats)?,
            "mean_px": e.mean_reproj_error,
            "gripper_se3_rig": eih_joint(&e.handeye),
            "uncertainty": uncertainty_json(&e.uncertainty),
        }))
    })();
    eprintln!("joint laser {:.1} s", t.elapsed().as_secs_f64());
    result.insert(
        "joint_laser".into(),
        joint.unwrap_or_else(|e| json!({"error": format!("{e:#}")})),
    );
    std::fs::write(out, serde_json::to_vec_pretty(&Value::Object(result))?)?;
    Ok(())
}

fn eih_joint(h: &HandeyeSolution) -> Value {
    match h {
        HandeyeSolution::EyeInHand {
            gripper_se3_rig, ..
        } => iso_json(gripper_se3_rig),
        _ => Value::Null,
    }
}

// ───────────────────────────── cross-target ─────────────────────────────

fn score_with(d: &Dump, run: &RigRun, init: &[Iso3]) -> Result<Vec<Value>> {
    let ma = models(&run.intr.cameras)?;
    let mc = models(&run.rig.cameras)?;
    let mut out = Vec::new();
    for v in all_views(d) {
        let obs = &d.input.views[v].obs.cameras;
        let Ok(rp) = solve_rig_pose(&run.rig.cameras, &run.rig.cam_se3_rig, obs, init[v]) else {
            eprintln!("view {v}: rig pose failed");
            continue;
        };
        for c in 0..obs.len() {
            let Some(o) = &obs[c] else { continue };
            let pc = run.rig.cam_se3_rig[c] * rp;
            let pa = solve_cam_pose(&run.intr.cameras[c], o, pc)?;
            out.push(json!({"view": v, "image": d.image_index[v], "cam": c,
                "a": view_res(&ma[c], &pa, o), "c": view_res(&mc[c], &pc, o)}));
        }
    }
    Ok(out)
}

fn cmd_cross(a: &Path, b: &Path, out: &Path, weighted: bool) -> Result<()> {
    let da = load_dump(a)?;
    let db = load_dump(b)?;
    let cfg = config(1.0);
    let ra = run_rig(
        rig_dataset(&da, &all_views(&da), weighted)?,
        &da.seed,
        cfg.clone(),
    )?;
    let rb = run_rig(
        rig_dataset(&db, &all_views(&db), weighted)?,
        &db.seed,
        cfg.clone(),
    )?;
    // Initial rig poses for the foreign views: the capture's own fit (only a
    // starting point; the pose is re-solved).
    let a_on_b = score_with(&db, &ra, &rb.rig.rig_se3_target)?;
    let b_on_a = score_with(&da, &rb, &ra.rig.rig_se3_target)?;
    let a_on_a = score_with(&da, &ra, &ra.rig.rig_se3_target)?;
    let b_on_b = score_with(&db, &rb, &rb.rig.rig_se3_target)?;
    std::fs::write(
        out,
        serde_json::to_vec_pretty(&json!({
            "a": da.id, "b": db.id, "weighted": weighted,
            "a_on_b": a_on_b, "b_on_a": b_on_a, "a_on_a": a_on_a, "b_on_b": b_on_b,
        }))?,
    )?;
    Ok(())
}

// ───────────────────────────── refractive layer (hypothesis) ─────────────────────────────

/// Where a board point `p` (board frame, on z = 0) appears to a camera at
/// `c` (board frame) through a transparent layer of thickness `t` and index
/// `n` over the pattern, projected back onto z = 0 along the camera ray:
/// `p − t (tan θ − tan θ_r) u`, `u` the in-plane direction towards the camera.
fn apparent(p: &Pt3, c: &Vector3<f64>, t: f64, n: f64) -> Pt3 {
    let d = c - p.coords;
    let r = (d.x * d.x + d.y * d.y).sqrt();
    if r < 1e-12 || t == 0.0 {
        return *p;
    }
    let dz = d.z.abs();
    let tan_t = r / dz;
    let sin_t = r / d.norm();
    let sin_r = sin_t / n;
    let tan_r = sin_r / (1.0 - sin_r * sin_r).sqrt();
    let u = Vector3::new(d.x / r, d.y / r, 0.0);
    Pt3::from(p.coords - u * (t * (tan_t - tan_r)))
}

/// The dump with every camera's board points moved to where they appear
/// through the layer, from camera centres `centre(view, cam)` (board frame).
fn layered(
    d: &Dump,
    t: f64,
    n: f64,
    centre: &dyn Fn(usize, usize) -> Option<Vector3<f64>>,
) -> Dump {
    let mut out = d.clone();
    for (v, view) in out.input.views.iter_mut().enumerate() {
        for (c, obs) in view.obs.cameras.iter_mut().enumerate() {
            let (Some(o), Some(cc)) = (obs.as_mut(), centre(v, c)) else {
                continue;
            };
            let orig = &d.input.views[v].obs.cameras[c]
                .as_ref()
                .expect("same shape")
                .points_3d;
            for (q, p) in o.points_3d.iter_mut().zip(orig) {
                *q = apparent(p, &cc, t, n);
            }
        }
    }
    out
}

fn cmd_layer(dump: &Path, out: &Path, weighted: bool, ts: &[f64], n: f64) -> Result<()> {
    let d = load_dump(dump)?;
    let cfg = config(1.0);
    let views = all_views(&d);
    let mut res = Vec::new();
    for &t_mm in ts {
        let t = t_mm * 1e-3;
        let mut dd = d.clone();
        let mut run = run_rig(rig_dataset(&dd, &views, weighted)?, &d.seed, cfg.clone())?;
        for _ in 0..3 {
            if t == 0.0 {
                break;
            }
            let cs: Vec<Iso3> = run.rig.cam_se3_rig.clone();
            let rt: Vec<Iso3> = run.rig.rig_se3_target.clone();
            let centre = |v: usize, c: usize| Some((cs[c] * rt[v]).inverse().translation.vector);
            dd = layered(&d, t, n, &centre);
            run = run_rig(rig_dataset(&dd, &views, weighted)?, &d.seed, cfg.clone())?;
        }
        let ins = rig_in_sample(&dd, &views, &run)?;
        // Held out with the layer at the full fit's camera centres.
        let mut ho = Vec::new();
        for k in 0..K_FOLDS {
            let train: Vec<usize> = views
                .iter()
                .copied()
                .filter(|&v| fold_of(&dd, v) != k)
                .collect();
            let test: Vec<usize> = views
                .iter()
                .copied()
                .filter(|&v| fold_of(&dd, v) == k)
                .collect();
            let r = run_rig(rig_dataset(&dd, &train, weighted)?, &d.seed, cfg.clone())?;
            let mc = models(&r.rig.cameras)?;
            for &v in &test {
                let obs = &dd.input.views[v].obs.cameras;
                let Ok(rp) = solve_rig_pose(
                    &r.rig.cameras,
                    &r.rig.cam_se3_rig,
                    obs,
                    run.rig.rig_se3_target[v],
                ) else {
                    continue;
                };
                for c in 0..obs.len() {
                    let Some(o) = &obs[c] else { continue };
                    ho.push(json!({"view": v, "cam": c, "c": view_res(&mc[c], &(r.rig.cam_se3_rig[c] * rp), o)}));
                }
            }
        }
        eprintln!("t = {t_mm} mm: rig mean {:.4}", run.rig.mean_reproj_error);
        res.push(json!({
            "t_mm": t_mm, "n": n, "rig_mean": run.rig.mean_reproj_error,
            "intr_per_cam_mean": run.intr.per_cam_reproj_errors,
            "rig_cameras": run.rig.cameras.iter().map(camera_json).collect::<Vec<_>>(),
            "cam_se3_rig": run.rig.cam_se3_rig.iter().map(iso_json).collect::<Vec<_>>(),
            "in_sample": ins, "held_out": ho,
        }));
    }
    std::fs::write(
        out,
        serde_json::to_vec_pretty(&json!({"id": d.id, "weighted": weighted, "runs": res}))?,
    )?;
    Ok(())
}

/// A synthetic copy of a dump: every marker re-rendered from the dump's own
/// rig calibration (unweighted fit) through a layer of thickness `t_mm`
/// (0: none), with isotropic Gaussian pixel noise `noise_px` (fixed seed).
/// Blur and laser data are kept; covariances are dropped.
fn cmd_synth(dump: &Path, out: &Path, t_mm: f64, n: f64, noise_px: f64, seed: u64) -> Result<()> {
    let d = load_dump(dump)?;
    let run = run_rig(
        rig_dataset(&d, &all_views(&d), false)?,
        &d.seed,
        config(1.0),
    )?;
    let ms = models(&run.rig.cameras)?;
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut gauss = move || {
        let mut u = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    };
    let mut out_d = d.clone();
    for (v, view) in out_d.input.views.iter_mut().enumerate() {
        for (c, obs) in view.obs.cameras.iter_mut().enumerate() {
            let Some(o) = obs.as_mut() else { continue };
            let pose = run.rig.cam_se3_rig[c] * run.rig.rig_se3_target[v];
            let centre = pose.inverse().translation.vector;
            let mut p3 = Vec::new();
            let mut p2 = Vec::new();
            let mut blur = Vec::new();
            for (i, p) in o.points_3d.iter().enumerate() {
                let q = apparent(p, &centre, t_mm * 1e-3, n);
                let Some(px) = ms[c].project_point(&(pose * q)) else {
                    continue;
                };
                p3.push(*p);
                p2.push(Pt2::new(
                    px.x + noise_px * gauss(),
                    px.y + noise_px * gauss(),
                ));
                blur.push(o.blur(i));
            }
            let mut nv = CorrespondenceView::new(p3, p2)?;
            if blur.iter().any(Option::is_some) {
                nv = nv.with_blur(blur)?;
            }
            *o = nv;
        }
    }
    out_d.id = format!("{}_synth_t{t_mm}_n{noise_px}", d.id);
    std::fs::write(out, serde_json::to_vec(&out_d)?)?;
    Ok(())
}

// ───────────────────────────── main ─────────────────────────────

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let weighted = args.iter().any(|a| a == "--weighted");
    let req = |n: &str| {
        arg(&args, n)
            .map(PathBuf::from)
            .with_context(|| format!("missing {n}"))
    };
    match args.first().map(String::as_str) {
        Some("detect") => {
            let mut ids = Vec::new();
            let mut i = 1;
            while i < args.len() {
                if args[i].starts_with("--") {
                    i += 2;
                } else {
                    ids.push(args[i].clone());
                    i += 1;
                }
            }
            detect(&req("--registry")?, &req("--out")?, &ids)
        }
        Some("rig") => cmd_rig(&req("--dump")?, &req("--out")?, weighted),
        Some("handeye") => cmd_handeye(
            &req("--dump")?,
            &req("--out")?,
            weighted,
            args.iter().any(|a| a == "--skip-sweep"),
        ),
        Some("layer") => {
            let ts: Vec<f64> = arg(&args, "--t-mm")
                .context("missing --t-mm")?
                .split(',')
                .map(|x| x.parse::<f64>())
                .collect::<Result<_, _>>()?;
            let n = arg(&args, "--index")
                .map(|x| x.parse())
                .transpose()?
                .unwrap_or(1.5);
            cmd_layer(&req("--dump")?, &req("--out")?, weighted, &ts, n)
        }
        Some("synth") => cmd_synth(
            &req("--dump")?,
            &req("--out")?,
            arg(&args, "--t-mm").context("--t-mm")?.parse()?,
            arg(&args, "--index")
                .map(|x| x.parse())
                .transpose()?
                .unwrap_or(1.5),
            arg(&args, "--noise").context("--noise")?.parse()?,
            arg(&args, "--seed")
                .map(|x| x.parse())
                .transpose()?
                .unwrap_or(7),
        ),
        Some("cross") => cmd_cross(&req("--a")?, &req("--b")?, &req("--out")?, weighted),
        _ => bail!("usage: detect|rig|handeye|cross (see the module docs)"),
    }
}
