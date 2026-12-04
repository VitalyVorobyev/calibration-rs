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
//! - `layer --dump F --out O --t-mm LIST [--kind K] [--index n] [--weighted]`
//!   a board-point warp scanned over LIST, rig re-fitted, in sample and held
//!   out, with the held-out residual by incidence angle and per-camera cell
//!   maps. `K` is `layer` (refractive cover of thickness t mm, index n,
//!   default 1.5, seen from each camera's centre), or an alternative with one
//!   parameter: `zoff` (mm), `scale` (ppm), `breath` (ppm per mm of depth),
//!   `sag` (mm at the rim).
//! - `tfit --dump F --out O --mode folds|pairs --t-mm LIST` the layer
//!   thickness per training fold or per camera pair (vertex of the rig RMS).
//! - `apply --dump F --out O --t-mm t` writes a dump whose board points are
//!   seen through the layer (geometry iterated), for `rig`/`handeye`/`laser`.
//! - `laser --dump F --out O [--subset-from F2] [--lift-mm LIST]` laser
//!   planes from the rig fit with the laser on the pattern seen naively, on
//!   the cover's top, under the cover, or on planes lifted by LIST mm;
//!   optionally only on the views where F2 also has laser pixels.
//! - `robot --dump F --other F2 --out O` held-out views through the robot
//!   chain: rigid poses, a linear kinematic model of the corrections fitted on
//!   the training folds, and F2's hand-eye and correction table.
//! - `detect-spec --spec S --base DIR --out O --id ID [--model M]
//!   [--device D]` detects a rig-extrinsics dataset spec into a dump
//!   (identity robot poses, no laser) for the scans above.
//! - `synth --dump F --out O --t-mm t --noise px [--index n] [--seed s]`
//!   re-renders a dump from its own rig fit through a layer of thickness t
//!   with Gaussian pixel noise: the no-gain (t = 0) and recovery data for
//!   `layer`.
//! - `pts --dump F --out O [--weighted]` per-point residuals of the
//!   per-camera stage (obs and projection, depth, blur σ, incidence, board
//!   point), held out (5 folds, view pose solved with the camera held) and in
//!   sample, with each fold's cameras.
//! - `rings --registry R --id ID --dump F --out O` re-detects the entry's
//!   ring images with ringgrid (photometric centres) and writes, per dump
//!   point, the detector's blur-gradient displacement b, σ, the outer
//!   ellipse axes and the confidence.
//! - `sterm --dump F --out O [--model a|b|c] [--cross F2 --map α,β]
//!   [--synth-c LIST --noise px [--seed s]]` a blur-coupled displacement
//!   `d(σ)` added to the projection inside the per-camera fit (variable
//!   projection over the term), full fit and 5 folds with held-out views
//!   (pose re-solved, camera and term held); `--cross` scores F2's views
//!   with this capture's cameras and term, its σ mapped by `α·σ + β`;
//!   `--synth-c` first re-renders the dump from its per-camera fit with the
//!   term `LIST` and Gaussian noise.
//! - `rigterm --dump F --sterm S --out O [--zero]` the rig stage held out,
//!   each fold's observations moved by that fold's term from `sterm`.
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
    optimize_planar_intrinsics, optimize_planar_intrinsics_warm_start, optimize_rig_extrinsics,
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
    /// Camera model: `scheimpflug` (default) or `pinhole`.
    #[serde(default)]
    model: Option<String>,
    /// The refractive layer applied to the board points, `(t m, n)`.
    #[serde(default)]
    layer: Option<(f64, f64)>,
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
            model: None,
            layer: None,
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

/// The study configuration for a dump's camera model.
fn config_for(d: &Dump) -> RigHandeyeConfig {
    let mut cfg = config(1.0);
    if d.model.as_deref() == Some("pinhole") {
        cfg.camera = CameraConfig::new(CameraModelSpec::pinhole(
            DistortionKind::BrownConrady5,
            SensorKind::Identity,
        ));
        cfg.camera.fix = CameraFix::default();
        cfg.camera.fix.distortion = Some(vec!["k3".to_string()]);
    }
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
/// Where the laser is taken to be when a refractive layer `(t, n)` covers
/// the pattern (board frame z = 0 is the pattern).
#[derive(Clone, Copy, Debug)]
enum LaserAt {
    /// The ray met with z = 0, ignoring the layer.
    Naive,
    /// The cover's top surface, z = t on the camera's side.
    Top,
    /// The pattern plane seen through the layer (refraction undone).
    Ink,
    /// A plane `h` metres above the pattern on the camera's side, no
    /// refraction (a scan of where the laser sits).
    Lift(f64),
}

fn laser_points(
    model: &CameraModel,
    cam_se3_target: &Iso3,
    pixels: &[Pt2],
    layer: Option<(f64, f64)>,
    at: LaserAt,
) -> Vec<Vector3<f64>> {
    let n = cam_se3_target.rotation * Vector3::z();
    let inv = cam_se3_target.inverse();
    let centre = inv.translation.vector;
    let side = centre.z.signum();
    let (t, idx) = layer.unwrap_or((0.0, 1.5));
    let lift = match at {
        LaserAt::Top => side * t,
        LaserAt::Lift(h) => side * h,
        _ => 0.0,
    };
    let p0 = cam_se3_target * Pt3::new(0.0, 0.0, lift);
    pixels
        .iter()
        .filter_map(|px| {
            let ray = model.backproject_pixel(px);
            let den = n.dot(&ray.direction);
            if den.abs() < 1e-12 {
                return None;
            }
            let s = n.dot(&(p0.coords - ray.origin)) / den;
            if s <= 0.0 {
                return None;
            }
            let x = ray.origin + ray.direction * s;
            match at {
                LaserAt::Ink if t != 0.0 => {
                    let q = inv * Pt3::from(x);
                    let mut p = q;
                    for _ in 0..3 {
                        let a = apparent(&p, &centre, t, idx);
                        p = Pt3::from(p.coords + (q.coords - a.coords));
                    }
                    Some((cam_se3_target * p).coords)
                }
                _ => Some(x),
            }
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
    laser_planes_at(d, cams, pose, LaserAt::Naive)
}

fn laser_planes_at(
    d: &Dump,
    cams: &[CameraParams],
    pose: impl Fn(usize, usize) -> Option<Iso3>,
    at: LaserAt,
) -> Result<Vec<Value>> {
    let ms = models(cams)?;
    let mut out = Vec::new();
    for c in 0..d.input.num_cameras {
        let mut per_view: Vec<(usize, Vec<Vector3<f64>>)> = Vec::new();
        for (v, view) in d.input.views.iter().enumerate() {
            let (Some(px), Some(p)) = (&view.obs.laser_pixels[c], pose(v, c)) else {
                continue;
            };
            per_view.push((v, laser_points(&ms[c], &p, px, d.layer, at)));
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
    let cfg = config_for(&d);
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
    let cfg = config_for(&d);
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
    let cfg = config_for(&da);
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

/// A one-parameter board-point warp, the model's side of each hypothesis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Warp {
    /// Refractive cover: value = thickness, mm (index `n`).
    Layer,
    /// Board plane offset along its normal: value = mm.
    ZOff,
    /// Board scale error: value = ppm.
    Scale,
    /// Depth-dependent magnification about each camera's axis point
    /// (focus breathing): value = ppm per mm of depth from the mean depth.
    Breath,
    /// Board flatness: a paraboloid sag about the pattern's centre, value =
    /// mm at the pattern's outermost point (board-frame +z).
    Sag,
}

impl Warp {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "layer" => Warp::Layer,
            "zoff" => Warp::ZOff,
            "scale" => Warp::Scale,
            "breath" => Warp::Breath,
            "sag" => Warp::Sag,
            _ => bail!("unknown warp {s}"),
        })
    }
    fn needs_geometry(self) -> bool {
        matches!(self, Warp::Layer | Warp::Breath)
    }
}

/// Per (view, camera) geometry in the board frame from a rig fit: camera
/// centre, the optical axis' intersection with the board, and its depth.
struct Geo {
    centre: Vec<Vec<Vector3<f64>>>,
    axis_pt: Vec<Vec<Vector3<f64>>>,
    depth: Vec<Vec<f64>>,
    mean_depth: f64,
}

fn geometry(run: &RigRun, n_views: usize, n_cams: usize) -> Geo {
    let mut g = Geo {
        centre: vec![vec![Vector3::zeros(); n_cams]; n_views],
        axis_pt: vec![vec![Vector3::zeros(); n_cams]; n_views],
        depth: vec![vec![0.0; n_cams]; n_views],
        mean_depth: 0.0,
    };
    let mut sum = 0.0;
    for v in 0..n_views {
        for c in 0..n_cams {
            let inv = (run.rig.cam_se3_rig[c] * run.rig.rig_se3_target[v]).inverse();
            let o = inv.translation.vector;
            let dir = inv.rotation * Vector3::z();
            let s = if dir.z.abs() > 1e-12 {
                -o.z / dir.z
            } else {
                0.0
            };
            g.centre[v][c] = o;
            g.axis_pt[v][c] = o + dir * s;
            g.depth[v][c] = s.abs();
            sum += s.abs();
        }
    }
    g.mean_depth = sum / (n_views * n_cams).max(1) as f64;
    g
}

fn warp_point(
    kind: Warp,
    val: f64,
    n: f64,
    p: &Pt3,
    g: Option<(&Geo, usize, usize)>,
    sag: (f64, f64, f64),
) -> Pt3 {
    match kind {
        Warp::Sag => {
            let (cx, cy, r2) = sag;
            let q = ((p.x - cx).powi(2) + (p.y - cy).powi(2)) / r2;
            Pt3::new(p.x, p.y, p.z + val * 1e-3 * q)
        }
        Warp::ZOff => Pt3::new(p.x, p.y, p.z + val * 1e-3),
        Warp::Scale => Pt3::from(p.coords * (1.0 + val * 1e-6)),
        Warp::Layer => {
            let (g, v, c) = g.expect("layer needs geometry");
            apparent(p, &g.centre[v][c], val * 1e-3, n)
        }
        Warp::Breath => {
            let (g, v, c) = g.expect("breath needs geometry");
            let a = g.axis_pt[v][c];
            let k = 1.0 + val * 1e-3 * (g.depth[v][c] - g.mean_depth);
            Pt3::from(a + (p.coords - a) * k)
        }
    }
}

fn warped(d: &Dump, kind: Warp, val: f64, n: f64, g: Option<&Geo>) -> Dump {
    let mut out = d.clone();
    // Pattern centre and squared outer radius, for the sag warp.
    let (mut sx, mut sy, mut k) = (0.0_f64, 0.0_f64, 0.0_f64);
    let pts = || {
        d.input
            .views
            .iter()
            .flat_map(|v| v.obs.cameras.iter().flatten())
            .flat_map(|o| o.points_3d.iter())
    };
    for p in pts() {
        sx += p.x;
        sy += p.y;
        k += 1.0;
    }
    let (cx, cy) = (sx / k.max(1.0), sy / k.max(1.0));
    let r2 = pts()
        .map(|p| (p.x - cx).powi(2) + (p.y - cy).powi(2))
        .fold(1e-12, f64::max);
    for (v, view) in out.input.views.iter_mut().enumerate() {
        for (c, obs) in view.obs.cameras.iter_mut().enumerate() {
            let Some(o) = obs.as_mut() else { continue };
            let orig = &d.input.views[v].obs.cameras[c]
                .as_ref()
                .expect("same shape")
                .points_3d;
            for (q, p) in o.points_3d.iter_mut().zip(orig) {
                *q = warp_point(kind, val, n, p, g.map(|g| (g, v, c)), (cx, cy, r2));
            }
        }
    }
    out
}

/// Fit the rig to the warped dump, refreshing the warp's geometry from the
/// fit (`iters` times) when the warp needs it.
fn fit_warped(
    d: &Dump,
    views: &[usize],
    kind: Warp,
    val: f64,
    n: f64,
    weighted: bool,
    iters: usize,
) -> Result<(Dump, RigRun)> {
    let cfg = config_for(d);
    if val == 0.0 {
        let run = run_rig(rig_dataset(d, views, weighted)?, &d.seed, cfg)?;
        return Ok((d.clone(), run));
    }
    if !kind.needs_geometry() {
        let dd = warped(d, kind, val, n, None);
        let run = run_rig(rig_dataset(&dd, views, weighted)?, &d.seed, cfg)?;
        return Ok((dd, run));
    }
    let mut run = run_rig(rig_dataset(d, views, weighted)?, &d.seed, cfg.clone())?;
    let mut dd = d.clone();
    for _ in 0..iters {
        // Geometry is indexed by the run's views; map back to dump views.
        let gv = geometry(&run, views.len(), d.input.num_cameras);
        let mut g = Geo {
            centre: vec![vec![Vector3::zeros(); d.input.num_cameras]; d.input.num_views()],
            axis_pt: vec![vec![Vector3::zeros(); d.input.num_cameras]; d.input.num_views()],
            depth: vec![vec![0.0; d.input.num_cameras]; d.input.num_views()],
            mean_depth: gv.mean_depth,
        };
        for (k, &v) in views.iter().enumerate() {
            g.centre[v] = gv.centre[k].clone();
            g.axis_pt[v] = gv.axis_pt[k].clone();
            g.depth[v] = gv.depth[k].clone();
        }
        dd = warped(d, kind, val, n, Some(&g));
        run = run_rig(rig_dataset(&dd, views, weighted)?, &d.seed, cfg.clone())?;
    }
    Ok((dd, run))
}

/// Pooled C-stage residual (rig, one pose per view) over `views`.
fn c_acc(d: &Dump, views: &[usize], run: &RigRun) -> Result<Acc> {
    let mc = models(&run.rig.cameras)?;
    let mut acc = Acc::default();
    for (k, &v) in views.iter().enumerate() {
        for c in 0..d.input.num_cameras {
            let Some(o) = &d.input.views[v].obs.cameras[c] else {
                continue;
            };
            let pose = run.rig.cam_se3_rig[c] * run.rig.rig_se3_target[k];
            acc.merge(&view_res(&mc[c], &pose, o).all);
        }
    }
    Ok(acc)
}

const ANGLE_BIN_DEG: f64 = 5.0;
const ANGLE_BINS: usize = 14;

/// Board-frame residual of each point (observed ray met with the board
/// plane, minus the model point), split along the in-plane direction towards
/// the camera and across it, binned by incidence angle. Per bin
/// `[n, Σ along, Σ along², Σ across, Σ across²]` in µm.
fn angle_signature(
    model: &CameraModel,
    pose: &Iso3,
    obs: &CorrespondenceView,
    bins: &mut [[f64; 5]],
) {
    let inv = pose.inverse();
    let centre = inv.translation.vector;
    let nrm = pose.rotation * Vector3::z();
    let p0 = pose.translation.vector;
    for (p, px) in obs.points_3d.iter().zip(&obs.points_2d) {
        let ray = model.backproject_pixel(px);
        let den = nrm.dot(&ray.direction);
        if den.abs() < 1e-12 {
            continue;
        }
        let sct = nrm.dot(&(p0 - ray.origin)) / den;
        let q = inv * Pt3::from(ray.origin + ray.direction * sct);
        let dlt = centre - p.coords;
        let rr = (dlt.x * dlt.x + dlt.y * dlt.y).sqrt();
        if rr < 1e-9 {
            continue;
        }
        let u = Vector3::new(dlt.x / rr, dlt.y / rr, 0.0);
        let w = Vector3::new(-u.y, u.x, 0.0);
        let theta = (rr / dlt.z.abs()).atan().to_degrees();
        let b = ((theta / ANGLE_BIN_DEG) as usize).min(ANGLE_BINS - 1);
        let r = (q.coords - p.coords) * 1e6;
        let (a, x) = (r.dot(&u), r.dot(&w));
        let e = &mut bins[b];
        e[0] += 1.0;
        e[1] += a;
        e[2] += a * a;
        e[3] += x;
        e[4] += x * x;
    }
}

const CELLS_X: usize = 6;
const CELLS_Y: usize = 4;

/// Mean residual (projection − observation, px) per image cell, per camera:
/// `[n, Σ du, Σ dv]`, on a 6×4 grid over each camera's observed extent.
fn cell_map(
    d: &Dump,
    views: &[usize],
    cams: &[CameraParams],
    pose: impl Fn(usize, usize) -> Option<Iso3>,
) -> Result<Vec<Vec<[f64; 3]>>> {
    let ms = models(cams)?;
    let n_cam = d.input.num_cameras;
    let mut ext = vec![(1.0f64, 1.0f64); n_cam];
    for view in &d.input.views {
        for (c, o) in view.obs.cameras.iter().enumerate() {
            if let Some(o) = o {
                for q in &o.points_2d {
                    ext[c].0 = ext[c].0.max(q.x);
                    ext[c].1 = ext[c].1.max(q.y);
                }
            }
        }
    }
    let mut out = vec![vec![[0.0; 3]; CELLS_X * CELLS_Y]; n_cam];
    for (k, &v) in views.iter().enumerate() {
        for c in 0..n_cam {
            let (Some(o), Some(ps)) = (&d.input.views[v].obs.cameras[c], pose(k, c)) else {
                continue;
            };
            for (p3, p2) in o.points_3d.iter().zip(&o.points_2d) {
                let Some(px) = ms[c].project_point(&(ps * p3)) else {
                    continue;
                };
                let cx = ((p2.x / ext[c].0 * CELLS_X as f64) as usize).min(CELLS_X - 1);
                let cy = ((p2.y / ext[c].1 * CELLS_Y as f64) as usize).min(CELLS_Y - 1);
                let e = &mut out[c][cy * CELLS_X + cx];
                e[0] += 1.0;
                e[1] += px.x - p2.x;
                e[2] += px.y - p2.y;
            }
        }
    }
    Ok(out)
}

fn cmd_layer(
    dump: &Path,
    out: &Path,
    weighted: bool,
    kind: Warp,
    vals: &[f64],
    n: f64,
) -> Result<()> {
    let d = load_dump(dump)?;
    let views = all_views(&d);
    let n_cam = d.input.num_cameras;
    let mut res = Vec::new();
    for &val in vals {
        let (dd, run) = fit_warped(&d, &views, kind, val, n, weighted, 2)?;
        let ins = rig_in_sample(&dd, &views, &run)?;
        let cells_a = cell_map(&dd, &views, &run.intr.cameras, |k, c| {
            run.intr.cam_se3_target[k][c]
        })?;
        let cells_c = cell_map(&dd, &views, &run.rig.cameras, |k, c| {
            Some(run.rig.cam_se3_rig[c] * run.rig.rig_se3_target[k])
        })?;
        // Held out, with the warp at the full fit's geometry.
        let mut ho = Vec::new();
        let mut sig_c = vec![vec![[0.0; 5]; ANGLE_BINS]; n_cam];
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
            if train.is_empty() || test.is_empty() {
                continue;
            }
            let r = run_rig(rig_dataset(&dd, &train, weighted)?, &d.seed, config_for(&d))?;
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
                    let pose = r.rig.cam_se3_rig[c] * rp;
                    angle_signature(&mc[c], &pose, o, &mut sig_c[c]);
                    ho.push(json!({"view": v, "cam": c, "c": view_res(&mc[c], &pose, o)}));
                }
            }
        }
        eprintln!(
            "{kind:?} = {val}: rig mean {:.4}",
            run.rig.mean_reproj_error
        );
        res.push(json!({
            "kind": format!("{kind:?}"), "t_mm": val, "value": val, "n": n,
            "rig_mean": run.rig.mean_reproj_error,
            "intr_per_cam_mean": run.intr.per_cam_reproj_errors,
            "rig_cameras": run.rig.cameras.iter().map(camera_json).collect::<Vec<_>>(),
            "cam_se3_rig": run.rig.cam_se3_rig.iter().map(iso_json).collect::<Vec<_>>(),
            "in_sample": ins, "held_out": ho,
            "angle_sig_held_out": sig_c, "cells_a": cells_a, "cells_c": cells_c,
        }));
    }
    std::fs::write(
        out,
        serde_json::to_vec_pretty(
            &json!({"id": d.id, "weighted": weighted, "kind": format!("{kind:?}"), "runs": res}),
        )?,
    )?;
    Ok(())
}

/// A dump restricted to cameras `cams` (views no camera of which sees the
/// board dropped).
fn subset_cams(d: &Dump, cams: &[usize]) -> Result<Dump> {
    let mut out = d.clone();
    let mut keep = Vec::new();
    for (v, view) in out.input.views.iter_mut().enumerate() {
        view.obs.cameras = cams
            .iter()
            .map(|&c| d.input.views[v].obs.cameras[c].clone())
            .collect();
        view.obs.laser_pixels = cams
            .iter()
            .map(|&c| d.input.views[v].obs.laser_pixels[c].clone())
            .collect();
        keep.push(view.obs.cameras.iter().any(Option::is_some));
    }
    let mut k = keep.iter();
    out.input
        .views
        .retain(|_| *k.next().expect("one flag per view"));
    let mut k = keep.iter();
    out.image_index
        .retain(|_| *k.next().expect("one flag per view"));
    out.input.num_cameras = cams.len();
    let mut seed = serde_json::to_value(&d.seed)?;
    if let Some(o) = seed.as_object_mut() {
        for (_, v) in o.iter_mut() {
            if let Some(a) = v.as_array()
                && a.len() == d.input.num_cameras
            {
                *v = Value::Array(cams.iter().map(|&c| a[c].clone()).collect());
            }
        }
    }
    out.seed = serde_json::from_value(seed)?;
    Ok(out)
}

/// Parabola vertex through the grid minimum and its neighbours.
fn vertex(xs: &[f64], ys: &[f64]) -> f64 {
    let i = (0..ys.len())
        .min_by(|&a, &b| ys[a].total_cmp(&ys[b]))
        .unwrap_or(0);
    if i == 0 || i + 1 >= ys.len() {
        return xs[i];
    }
    let (x0, x1, x2) = (xs[i - 1], xs[i], xs[i + 1]);
    let (y0, y1, y2) = (ys[i - 1], ys[i], ys[i + 1]);
    let den = (x0 - x1) * (x0 - x2) * (x1 - x2);
    let a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den;
    let b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den;
    if a <= 0.0 { x1 } else { -b / (2.0 * a) }
}

/// The best layer thickness of subsets of the data: per fold (training views
/// only) and per camera pair (all views), each by the in-sample rig RMS.
fn cmd_tfit(dump: &Path, out: &Path, weighted: bool, ts: &[f64], n: f64, mode: &str) -> Result<()> {
    let d = load_dump(dump)?;
    let mut subsets: Vec<(String, Dump, Vec<usize>)> = Vec::new();
    match mode {
        "folds" => {
            for k in 0..K_FOLDS {
                let train: Vec<usize> = all_views(&d)
                    .into_iter()
                    .filter(|&v| fold_of(&d, v) != k)
                    .collect();
                subsets.push((format!("fold{k}"), d.clone(), train));
            }
        }
        "pairs" => {
            for a in 0..d.input.num_cameras {
                for b in a + 1..d.input.num_cameras {
                    let s = subset_cams(&d, &[a, b])?;
                    let v = all_views(&s);
                    subsets.push((format!("{a}{b}"), s, v));
                }
            }
        }
        _ => bail!("mode folds|pairs"),
    }
    let mut res = Vec::new();
    for (name, sd, views) in &subsets {
        let mut ys = Vec::new();
        for &t in ts {
            match fit_warped(sd, views, Warp::Layer, t, n, weighted, 1)
                .and_then(|(dd, run)| c_acc(&dd, views, &run))
            {
                Ok(a) => ys.push(rms(&a)),
                Err(e) => {
                    eprintln!("{name} t={t}: {e:#}");
                    ys.push(f64::NAN);
                }
            }
        }
        let best = if ys.iter().all(|y| y.is_finite()) {
            vertex(ts, &ys)
        } else {
            f64::NAN
        };
        eprintln!("{name}: t* = {best:.3} mm  ({ys:?})");
        res.push(json!({"subset": name, "ts": ts, "rms": ys, "t_best": best}));
    }
    std::fs::write(
        out,
        serde_json::to_vec_pretty(
            &json!({"id": d.id, "mode": mode, "weighted": weighted, "runs": res}),
        )?,
    )?;
    Ok(())
}

/// Write the dump with the layer applied (geometry iterated from the fit).
fn cmd_apply(dump: &Path, out: &Path, t_mm: f64, n: f64) -> Result<()> {
    let d = load_dump(dump)?;
    let views = all_views(&d);
    let (mut dd, run) = fit_warped(&d, &views, Warp::Layer, t_mm, n, false, 3)?;
    eprintln!(
        "applied t = {t_mm} mm: rig mean {:.4}",
        run.rig.mean_reproj_error
    );
    dd.layer = Some((t_mm * 1e-3, n));
    dd.id = format!("{}_layer{t_mm}", d.id);
    std::fs::write(out, serde_json::to_vec(&dd)?)?;
    Ok(())
}

/// A rig dump from a manifest (rig extrinsics topology, no robot poses:
/// identity metadata, no laser), for the layer scans of other devices.
fn detect_spec(
    spec_path: &Path,
    base: &Path,
    out: &Path,
    id: &str,
    model: &str,
    device: Option<PathBuf>,
) -> Result<()> {
    use vision_calibration::device_seed::{DeviceSpec, rig_intrinsics_seed};
    use vision_calibration_pipeline::dataset_runner::build_rig_extrinsics_input;
    let mut spec: vision_calibration_dataset::DatasetSpec =
        serde_json::from_slice(&std::fs::read(spec_path)?)?;
    spec.topology = SpecProblemKind::RigExtrinsics;
    spec.robot_poses = None;
    let t = Instant::now();
    let built = build_rig_extrinsics_input(
        &spec,
        base,
        DetectionMode::Cached(&detection_cache()),
        &RunControl::default(),
    )
    .with_context(|| format!("{id}: build input"))?;
    let n = spec.cameras.len();
    let seed = match device {
        Some(p) => {
            let dev = DeviceSpec::from_path(&p)?;
            let ids: Vec<&str> = spec.cameras.iter().map(|c| c.id.as_str()).collect();
            rig_intrinsics_seed(&dev, &ids)?
        }
        None => RigIntrinsicsManualInit::default(),
    };
    let meta = serde_json::to_value(RobotPoseMeta::new(Iso3::identity()))?;
    let views: Vec<Value> = built
        .input
        .views
        .iter()
        .map(|v| {
            Ok(json!({"obs": {"cameras": serde_json::to_value(&v.obs.cameras)?, "laser_pixels": vec![Value::Null; n]}, "meta": meta.clone()}))
        })
        .collect::<Result<_>>()?;
    let input: RigHandeyeLaserlineInput =
        serde_json::from_value(json!({"views": views, "num_cameras": n}))?;
    let mut idx: Vec<usize> = built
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
    let mut uniq = idx.clone();
    uniq.sort_unstable();
    uniq.dedup();
    if uniq.len() != idx.len() || idx.iter().any(|&i| i > 100_000) {
        idx = (0..idx.len()).collect();
    }
    let tv = serde_json::to_value(&spec.target)?;
    let pitch_m = tv
        .get("pitch_m")
        .or_else(|| tv.get("cell_size_m"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let dump = Dump {
        id: id.to_string(),
        input,
        seed,
        image_index: idx,
        pitch_m,
        model: Some(model.to_string()),
        layer: None,
    };
    eprintln!(
        "{id}: {} views of {}, {:.1} s",
        dump.input.num_views(),
        built.total_views,
        t.elapsed().as_secs_f64()
    );
    for c in 0..n {
        let (mut nv, mut nf) = (0, 0);
        for v in &dump.input.views {
            if let Some(o) = &v.obs.cameras[c] {
                nv += 1;
                nf += o.len();
            }
        }
        eprintln!("  cam{c}: {nv} views {nf} features");
    }
    std::fs::write(out, serde_json::to_vec(&dump)?)?;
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
        config_for(&d),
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

/// Laser planes from the full rig fit, under every laser placement, on all
/// views or only on the views (per camera) where `subset` also has laser
/// pixels (matched by image index).
fn cmd_laser(dump: &Path, out: &Path, subset: Option<PathBuf>, lifts: &[f64]) -> Result<()> {
    let d = load_dump(dump)?;
    let views = all_views(&d);
    let run = run_rig(rig_dataset(&d, &views, false)?, &d.seed, config_for(&d))?;
    let keep: Option<Vec<std::collections::BTreeSet<usize>>> = match subset {
        Some(p) => {
            let s = load_dump(&p)?;
            Some(
                (0..d.input.num_cameras)
                    .map(|c| {
                        s.input
                            .views
                            .iter()
                            .zip(&s.image_index)
                            .filter(|(v, _)| {
                                v.obs.laser_pixels[c]
                                    .as_ref()
                                    .is_some_and(|p| !p.is_empty())
                            })
                            .map(|(_, &i)| i)
                            .collect()
                    })
                    .collect(),
            )
        }
        None => None,
    };
    let pose = |v: usize, c: usize| {
        if let Some(k) = &keep
            && !k[c].contains(&d.image_index[v])
        {
            return None;
        }
        d.input.views[v].obs.cameras[c]
            .as_ref()
            .map(|_| run.rig.cam_se3_rig[c] * run.rig.rig_se3_target[v])
    };
    let mut res = serde_json::Map::new();
    res.insert("id".into(), json!(d.id));
    res.insert("layer".into(), json!(d.layer));
    res.insert("image_index".into(), json!(d.image_index));
    res.insert(
        "cam_se3_rig".into(),
        json!(run.rig.cam_se3_rig.iter().map(iso_json).collect::<Vec<_>>()),
    );
    for (name, at) in [
        ("naive", LaserAt::Naive),
        ("top", LaserAt::Top),
        ("ink", LaserAt::Ink),
    ] {
        if d.layer.is_none() && !matches!(at, LaserAt::Naive) {
            continue;
        }
        res.insert(
            name.into(),
            json!(laser_planes_at(&d, &run.rig.cameras, pose, at)?),
        );
    }
    for &h in lifts {
        res.insert(
            format!("lift_{h}"),
            json!(laser_planes_at(
                &d,
                &run.rig.cameras,
                pose,
                LaserAt::Lift(h * 1e-3)
            )?),
        );
    }
    std::fs::write(out, serde_json::to_vec_pretty(&Value::Object(res))?)?;
    Ok(())
}

/// Least-squares linear map `y ≈ W·f` (rows of `f` are features).
fn lstsq(f: &[Vec<f64>], y: &[[f64; 6]]) -> Option<nalgebra::DMatrix<f64>> {
    let m = f.len();
    let k = f.first()?.len();
    let a = nalgebra::DMatrix::from_fn(m, k, |i, j| f[i][j]);
    let b = nalgebra::DMatrix::from_fn(m, 6, |i, j| y[i][j]);
    let ata = a.transpose() * &a + nalgebra::DMatrix::identity(k, k) * 1e-9;
    let w = ata.cholesky()?.solve(&(a.transpose() * b));
    Some(w)
}

/// Features of a commanded pose: 1, translation (m) and, with `rot`, the
/// rotation vector relative to `ref_rot`.
fn pose_features(g: &Iso3, ref_rot: &nalgebra::UnitQuaternion<f64>, rot: bool) -> Vec<f64> {
    let t = g.translation.vector;
    let mut f = vec![1.0, t.x, t.y, t.z];
    if rot {
        let r = (ref_rot.inverse() * g.rotation).scaled_axis();
        f.extend([r.x, r.y, r.z]);
    }
    f
}

/// Held-out views predicted through the robot chain by: rigid poses; the
/// refined fit with a linear kinematic model of the corrections fitted on
/// the training folds; the refined fit without corrections; and the other
/// capture's hand-eye and correction table with the target placement
/// re-fitted on the training views. Error at the tool (mm, deg) and in px.
fn cmd_robot(dump: &Path, other: &Path, out: &Path) -> Result<()> {
    use vision_calibration_optim::apply_robot_delta;
    let d = load_dump(dump)?;
    let o = load_dump(other)?;
    let cfg = config_for(&d);
    // The other capture's full refined fit: its X and corrections by image.
    let orun = run_rig(
        rig_dataset(&o, &all_views(&o), false)?,
        &o.seed,
        config_for(&o),
    )?;
    let oexp = run_handeye(&orun, RobotPoseConfig::default())?;
    let (ox, _) = eih(&oexp)?;
    let otable: BTreeMap<usize, [f64; 6]> = o
        .image_index
        .iter()
        .copied()
        .zip(
            oexp.robot_refinement
                .as_ref()
                .context("refined")?
                .deltas
                .iter()
                .copied(),
        )
        .collect();
    let views = all_views(&d);
    let full = run_rig(rig_dataset(&d, &views, false)?, &d.seed, cfg.clone())?;
    let ref_rot = d.input.views[0].meta.base_se3_gripper.rotation;
    let mut rows = Vec::new();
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
        let r = run_rig(rig_dataset(&d, &train, false)?, &d.seed, cfg.clone())?;
        let e_ref = run_handeye(&r, RobotPoseConfig::default())?;
        let e_rig = run_handeye(&r, RobotPoseConfig::Exact)?;
        let (xr, br) = eih(&e_ref)?;
        let (xg, bg) = eih(&e_rig)?;
        let dl = &e_ref.robot_refinement.as_ref().context("refined")?.deltas;
        let fit = |rot: bool| {
            let f: Vec<Vec<f64>> = train
                .iter()
                .map(|&v| pose_features(&d.input.views[v].meta.base_se3_gripper, &ref_rot, rot))
                .collect();
            lstsq(&f, dl)
        };
        let (wt, wtr) = (fit(false), fit(true));
        // Other capture's table: B re-fitted on this fold's training views.
        let mut bsum = Vec::new();
        for (kk, &v) in train.iter().enumerate() {
            if let Some(dt) = otable.get(&d.image_index[v]) {
                let g = apply_robot_delta(&d.input.views[v].meta.base_se3_gripper, dt);
                bsum.push(g * ox * r.rig.rig_se3_target[kk]);
            }
        }
        let bo = mean_iso(&bsum);
        let ms = models(&r.rig.cameras)?;
        for &v in &test {
            let g0 = d.input.views[v].meta.base_se3_gripper;
            let obs = &d.input.views[v].obs.cameras;
            let Ok(meas) = solve_rig_pose(
                &r.rig.cameras,
                &r.rig.cam_se3_rig,
                obs,
                full.rig.rig_se3_target[v],
            ) else {
                continue;
            };
            let delta_of = |w: &Option<nalgebra::DMatrix<f64>>, rot: bool| -> Option<[f64; 6]> {
                let w = w.as_ref()?;
                let f = pose_features(&g0, &ref_rot, rot);
                let mut out = [0.0; 6];
                for (j, o) in out.iter_mut().enumerate() {
                    *o = (0..f.len()).map(|i| f[i] * w[(i, j)]).sum();
                }
                Some(out)
            };
            let mut cases: Vec<(&str, Iso3, Iso3, Option<[f64; 6]>)> = vec![
                ("rigid", xg, bg, Some([0.0; 6])),
                ("refined_no_delta", xr, br, Some([0.0; 6])),
                ("kin_t", xr, br, delta_of(&wt, false)),
                ("kin_tr", xr, br, delta_of(&wtr, true)),
            ];
            if let Some(b) = bo {
                cases.push(("other_table", ox, b, otable.get(&d.image_index[v]).copied()));
            }
            for (name, x, b, dlt) in cases {
                let Some(dlt) = dlt else { continue };
                let g = apply_robot_delta(&g0, &dlt);
                let pred = (g * x).inverse() * b;
                let mut acc = Acc::default();
                for c in 0..obs.len() {
                    let Some(oo) = &obs[c] else { continue };
                    acc.merge(&view_res(&ms[c], &(r.rig.cam_se3_rig[c] * pred), oo).all);
                }
                let g_meas = b * meas.inverse() * x.inverse();
                rows.push(json!({"fold": k, "view": v, "image": d.image_index[v], "case": name,
                    "rms_px": rms(&acc), "n": acc.n, "ss": acc.ss, "tool": pose_delta(&g, &g_meas)}));
            }
        }
        eprintln!("fold {k} done");
    }
    std::fs::write(
        out,
        serde_json::to_vec_pretty(&json!({"id": d.id, "other": o.id, "rows": rows}))?,
    )?;
    Ok(())
}

/// Chordal mean of rigid transforms (rotation by SVD projection).
fn mean_iso(ts: &[Iso3]) -> Option<Iso3> {
    if ts.is_empty() {
        return None;
    }
    let mut m = Matrix3::<f64>::zeros();
    let mut t = Vector3::zeros();
    for x in ts {
        m += x.rotation.to_rotation_matrix().into_inner();
        t += x.translation.vector;
    }
    let svd = m.svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let mut r = u * vt;
    if r.determinant() < 0.0 {
        let mut u2 = u;
        u2.column_mut(2).neg_mut();
        r = u2 * vt;
    }
    let rot = nalgebra::UnitQuaternion::from_rotation_matrix(
        &nalgebra::Rotation3::from_matrix_unchecked(r),
    );
    Some(Iso3::from_parts((t / ts.len() as f64).into(), rot))
}

// ───────────────────────────── per-point residuals ─────────────────────────────

/// One camera view's per-point residuals at the per-camera stage: rows of
/// `[cam, view, image, u_obs, v_obs, u_proj, v_proj, depth_m, sigma_px,
/// incidence_deg, board_x_m, board_y_m, point]` with the residual
/// `obs − proj` = (u_obs − u_proj, v_obs − v_proj).
fn point_rows(
    model: &CameraModel,
    pose: &Iso3,
    obs: &CorrespondenceView,
    cam: usize,
    view: usize,
    image: usize,
    rows: &mut Vec<[f64; 13]>,
) {
    let n = pose.rotation * Vector3::z();
    for (i, (p3, p2)) in obs.points_3d.iter().zip(&obs.points_2d).enumerate() {
        let pc = pose * p3;
        let Some(px) = model.project_point(&pc) else {
            continue;
        };
        let cos = (n.dot(&pc.coords) / pc.coords.norm()).abs().min(1.0);
        rows.push([
            cam as f64,
            view as f64,
            image as f64,
            p2.x,
            p2.y,
            px.x,
            px.y,
            pc.z,
            blur_sigma(obs, i).unwrap_or(f64::NAN),
            cos.acos().to_degrees(),
            p3.x,
            p3.y,
            i as f64,
        ]);
    }
}

/// Per-point residuals of the per-camera stage, held out (5 folds: the
/// cameras from the training folds, each held-out view's pose solved with
/// the camera held) and in sample (the full fit), with each fold's cameras.
fn cmd_pts(dump: &Path, out: &Path, weighted: bool) -> Result<()> {
    let d = load_dump(dump)?;
    let cfg = config_for(&d);
    let full = run_rig(
        rig_dataset(&d, &all_views(&d), weighted)?,
        &d.seed,
        cfg.clone(),
    )?;
    let mut in_sample = Vec::new();
    let mf = models(&full.intr.cameras)?;
    for v in all_views(&d) {
        for c in 0..d.input.num_cameras {
            let (Some(o), Some(p)) = (
                &d.input.views[v].obs.cameras[c],
                full.intr.cam_se3_target[v][c],
            ) else {
                continue;
            };
            point_rows(&mf[c], &p, o, c, v, d.image_index[v], &mut in_sample);
        }
    }
    let mut held = Vec::new();
    let mut fold_cams = Vec::new();
    for k in 0..K_FOLDS {
        let train: Vec<usize> = all_views(&d)
            .into_iter()
            .filter(|&v| fold_of(&d, v) != k)
            .collect();
        let run = run_rig(rig_dataset(&d, &train, weighted)?, &d.seed, cfg.clone())?;
        let ma = models(&run.intr.cameras)?;
        fold_cams.push(run.intr.cameras.iter().map(camera_json).collect::<Vec<_>>());
        for v in all_views(&d).into_iter().filter(|&v| fold_of(&d, v) == k) {
            for c in 0..d.input.num_cameras {
                let (Some(o), Some(init)) = (
                    &d.input.views[v].obs.cameras[c],
                    full.intr.cam_se3_target[v][c],
                ) else {
                    continue;
                };
                let Ok(p) = solve_cam_pose(&run.intr.cameras[c], o, init) else {
                    continue;
                };
                point_rows(&ma[c], &p, o, c, v, d.image_index[v], &mut held);
            }
        }
        eprintln!("fold {k} done");
    }
    std::fs::write(
        out,
        serde_json::to_vec(&json!({
            "id": d.id,
            "columns": ["cam", "view", "image", "u_obs", "v_obs", "u_proj", "v_proj", "depth_m", "sigma_px", "incidence_deg", "board_x_m", "board_y_m", "point"],
            "held_out": held,
            "in_sample": in_sample,
            "fold_cameras": fold_cams,
            "full_cameras": full.intr.cameras.iter().map(camera_json).collect::<Vec<_>>(),
        }))?,
    )?;
    Ok(())
}

/// The `ringgrid` layout of a manifest ring-grid target (JSON of the
/// dataset spec's target), mirroring the detector crate's lowering.
fn ring_layout(t: &Value) -> Result<ringgrid::TargetLayout> {
    let f = |k: &str| {
        t.get(k)
            .and_then(Value::as_f64)
            .with_context(|| format!("target.{k}"))
    };
    let mm = |m: f64| (m * 1000.0) as f32;
    let pitch = mm(f("pitch_m")?);
    let rows = f("rows")? as usize;
    let cols = f("long_row_cols")? as usize;
    let outer = mm(f("marker_outer_radius_m")?);
    let inner = mm(f("marker_inner_radius_m")?);
    let rect = t.get("lattice").and_then(Value::as_str) == Some("rect");
    let plain = t.get("coding").is_some_and(|c| c.get("plain").is_some());
    let layout = match (rect, plain) {
        (false, false) => ringgrid::TargetLayout::coded_hex(
            pitch,
            rows,
            cols,
            outer,
            inner,
            mm(f("marker_ring_width_m")?),
        ),
        (true, false) => ringgrid::TargetLayout::coded_rect(
            pitch,
            rows,
            cols,
            outer,
            inner,
            mm(f("marker_ring_width_m")?),
        ),
        (false, true) => ringgrid::TargetLayout::plain_hex(
            pitch,
            rows,
            cols,
            outer,
            inner,
            ringgrid::OriginDots::Auto,
        ),
        (true, true) => ringgrid::TargetLayout::plain_rect(
            pitch,
            rows,
            cols,
            outer,
            inner,
            ringgrid::OriginDots::Auto,
        ),
    };
    layout.map_err(|e| anyhow::anyhow!("ringgrid layout: {e}"))
}

/// Re-detects each view of a ring-grid dump with `ringgrid` (photometric
/// centres, as the dump was made) and writes, for every dump point it finds
/// again at the same pixel, the detector's predicted blur-gradient
/// displacement `b` (px), blur σ and anisotropy, and the outer ellipse.
/// Rows: `[cam, view, point, bx, by, sigma, a1, a2, outer_a, outer_b,
/// confidence]`.
fn cmd_rings(registry: &Path, id: &str, dump: &Path, out: &Path) -> Result<()> {
    let d = load_dump(dump)?;
    let reg = load_registry(registry)?;
    let entry = reg.find(id).with_context(|| format!("no entry {id}"))?;
    let spec = dataset_spec(entry)?;
    let layout = ring_layout(&serde_json::to_value(&spec.target)?)?;
    let by_image: BTreeMap<usize, usize> = d
        .image_index
        .iter()
        .enumerate()
        .map(|(v, &i)| (i, v))
        .collect();
    let mut rows: Vec<[f64; 11]> = Vec::new();
    let (mut found, mut total) = (0usize, 0usize);
    for (c, cam) in spec.cameras.iter().enumerate() {
        let ImagePattern::List { paths } = &cam.images else {
            bail!("expected an image list");
        };
        for path in paths {
            let Some(&v) = by_image.get(&image_index(path)) else {
                continue;
            };
            let Some(o) = &d.input.views[v].obs.cameras[c] else {
                continue;
            };
            let img = image::open(resolve_against(&entry.data_root, path))?;
            let img = match cam.roi_xywh {
                Some([x, y, w, h]) => img.crop_imm(x, y, w, h),
                None => img,
            };
            let luma = img.to_luma8();
            let mut det = ringgrid::Detector::new(layout.clone());
            det.config_mut().circle_refinement = ringgrid::CircleRefinementMethod::Photometric;
            let res = det
                .detect_adaptive(&luma)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            total += o.points_2d.len();
            for m in &res.detected_markers {
                let Some(i) = o.points_2d.iter().position(|p| {
                    (p.x - m.center[0]).abs() < 1e-6 && (p.y - m.center[1]).abs() < 1e-6
                }) else {
                    continue;
                };
                found += 1;
                let b = m.center_systematic_px.unwrap_or([f64::NAN; 2]);
                let (s, a) = m
                    .blur
                    .as_ref()
                    .map_or((f64::NAN, [f64::NAN; 2]), |b| (b.sigma_px, b.anisotropy));
                let (oa, ob) = m
                    .ellipse_outer
                    .as_ref()
                    .map_or((f64::NAN, f64::NAN), |e| (e.a, e.b));
                rows.push([
                    c as f64,
                    v as f64,
                    i as f64,
                    b[0],
                    b[1],
                    s,
                    a[0],
                    a[1],
                    oa,
                    ob,
                    f64::from(m.confidence),
                ]);
            }
        }
        eprintln!("cam {c}: matched {found} of {total}");
    }
    std::fs::write(
        out,
        serde_json::to_vec(&json!({
            "id": d.id, "matched": found, "total": total,
            "columns": ["cam", "view", "point", "bx", "by", "sigma", "a1", "a2", "outer_a", "outer_b", "confidence"],
            "rows": rows,
        }))?,
    )?;
    Ok(())
}

// ───────────────────────────── main ─────────────────────────────

// ───────────────────────────── blur-coupled term ─────────────────────────────

/// Basis of the blur-coupled displacement `d = Σ_j c_j g_j(σ, x, y)` (per
/// image component), `x, y` the model's projection normalized to the tile
/// (`(u − 360)/360`, `(v − 270)/270`): model `a` is `g = [σ]`, model `b` is
/// `g = [σ, σ²]`, model `c` the static terms of degree 2 and 3 (degree 0
/// and 1 are cx, cy, fx, fy and the poses), `σ·P₂(x, y)` and `σ²·P₂(x, y)`.
fn sbasis(model: &str, s: f64, at: Pt2) -> Vec<f64> {
    match model {
        "b" => vec![s, s * s],
        "c" => {
            let (x, y) = ((at.x - 360.0) / 360.0, (at.y - 270.0) / 270.0);
            let p2 = [1.0, x, y, x * x, x * y, y * y];
            let mut g = vec![
                x * x,
                x * y,
                y * y,
                x * x * x,
                x * x * y,
                x * y * y,
                y * y * y,
            ];
            g.extend(p2.iter().map(|q| q * s));
            g.extend(p2.iter().map(|q| q * s * s));
            g
        }
        _ => vec![s],
    }
}

fn snb(model: &str) -> usize {
    sbasis(model, 1.0, Pt2::new(0.0, 0.0)).len()
}

/// The displacement (px) of a feature of blur `s` projected at `at`; `c` is
/// laid out `[c_x(0..nb), c_y(0..nb)]`. No blur, no displacement.
fn sdisp(model: &str, c: &[f64], s: Option<f64>, at: Pt2) -> (f64, f64) {
    let Some(s) = s else { return (0.0, 0.0) };
    let g = sbasis(model, s, at);
    let nb = g.len();
    let dx = g.iter().zip(&c[..nb]).map(|(a, b)| a * b).sum();
    let dy = g.iter().zip(&c[nb..2 * nb]).map(|(a, b)| a * b).sum();
    (dx, dy)
}

/// The view with each observation moved by `−d` (σ mapped by
/// `σ' = map.0·σ + map.1`), so that `obs' − proj = obs − (proj + d)`: the
/// term evaluated with the feature's own blur, at the projection `at` (the
/// model's projection at the previous iterate; only model `c` reads it).
/// Uniform weights, blur kept.
fn shifted(
    o: &CorrespondenceView,
    model: &str,
    c: &[f64],
    map: (f64, f64),
    at: Option<&[Pt2]>,
) -> CorrespondenceView {
    let p2 = o
        .points_2d
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let q = at.map_or(*p, |a| a[i]);
            let s = blur_sigma(o, i).map(|s| map.0 * s + map.1);
            let (dx, dy) = sdisp(model, c, s, q);
            Pt2::new(p.x - dx, p.y - dy)
        })
        .collect();
    let mut out = CorrespondenceView::new(o.points_3d.clone(), p2).expect("same lengths");
    if let Some(b) = o.blurs() {
        out = out.with_blur(b.to_vec()).expect("same lengths");
    }
    out
}

fn inner_opts() -> BackendSolveOptions {
    BackendSolveOptions {
        max_iters: 300,
        sigma_tolerance: 1e-4,
        ..BackendSolveOptions::default()
    }
}

/// The per-camera stage of one camera on `obs` moved by the term `c`
/// (Huber 1 px, uniform weights), warm-started; with the covariance when
/// `cov`. `at`: each view's projections for a position-dependent term.
#[allow(clippy::too_many_arguments)]
fn fit_cam(
    obs: &[&CorrespondenceView],
    cam: &CameraParams,
    poses: &[Iso3],
    fix: &CameraFix,
    model: &str,
    c: &[f64],
    cov: bool,
    at: Option<&[Vec<Pt2>]>,
) -> Result<vision_calibration_optim::PlanarIntrinsicsEstimate> {
    let views = obs
        .iter()
        .enumerate()
        .map(|(k, o)| {
            let a = at.map(|a| a[k].as_slice());
            View::without_meta(shifted(o, model, c, (1.0, 0.0), a))
        })
        .collect();
    let ds = PlanarDataset::new(views)?;
    let params = PlanarIntrinsicsParams::new(cam.clone(), poses.to_vec())?;
    let opts = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::Huber { scale: 1.0 },
        fix: fix.clone(),
        fix_poses: Vec::new(),
        bounds: None,
    };
    Ok(if cov {
        optimize_planar_intrinsics(&ds, &params, opts, inner_opts())?
    } else {
        optimize_planar_intrinsics_warm_start(&ds, &params, opts, inner_opts())?
    })
}

/// The model's projection of every point of each view (the observation
/// where a point does not project).
fn proj_at(
    cam: &CameraParams,
    poses: &[Iso3],
    obs: &[&CorrespondenceView],
) -> Result<Vec<Vec<Pt2>>> {
    let m = cam.build()?;
    Ok(obs
        .iter()
        .zip(poses)
        .map(|(o, pose)| {
            o.points_3d
                .iter()
                .zip(&o.points_2d)
                .map(|(p3, p2)| m.project_point(&(pose * p3)).unwrap_or(*p2))
                .collect()
        })
        .collect())
}

/// Residual vector `obs − (proj + d)`, `d` at the projection (x, y per
/// point; 0 where a point does not project, so the length stays fixed).
fn term_resid(
    cam: &CameraParams,
    poses: &[Iso3],
    obs: &[&CorrespondenceView],
    model: &str,
    c: &[f64],
) -> Result<Vec<f64>> {
    let m = cam.build()?;
    let mut r = Vec::new();
    for (o, pose) in obs.iter().zip(poses) {
        for (i, (p3, p2)) in o.points_3d.iter().zip(&o.points_2d).enumerate() {
            match m.project_point(&(pose * p3)) {
                Some(px) => {
                    let (dx, dy) = sdisp(model, c, blur_sigma(o, i), px);
                    r.push(p2.x - px.x - dx);
                    r.push(p2.y - px.y - dy);
                }
                None => {
                    r.push(0.0);
                    r.push(0.0);
                }
            }
        }
    }
    Ok(r)
}

/// A held-out view's pose with the camera and term held: the term at the
/// model's projection, from the initial pose and then from each solved pose.
fn term_pose(
    cam: &CameraParams,
    o: &CorrespondenceView,
    model: &str,
    c: &[f64],
    map: (f64, f64),
    init: Iso3,
) -> Result<Iso3> {
    let mut pose = init;
    let rounds = if model == "c" { 3 } else { 1 };
    for _ in 0..rounds {
        let at = proj_at(cam, &[pose], &[o])?;
        let at = (model == "c").then_some(at[0].as_slice());
        pose = solve_cam_pose(cam, &shifted(o, model, c, map, at), pose)?;
    }
    Ok(pose)
}

/// Huber (1 px) weight per residual pair, repeated for both components.
fn huber_w(r: &[f64]) -> Vec<f64> {
    r.chunks(2)
        .flat_map(|p| {
            let n = (p[0] * p[0] + p[1] * p[1]).sqrt();
            let w = if n <= 1.0 { 1.0 } else { 1.0 / n };
            [w, w]
        })
        .collect()
}

struct TermFit {
    c: Vec<f64>,
    cov_c: nalgebra::DMatrix<f64>,
    est: vision_calibration_optim::PlanarIntrinsicsEstimate,
    s2: f64,
    iters: usize,
}

/// The term fitted with the camera and poses (variable projection: the
/// per-camera stage re-solved for each `c`, the reduced Jacobian by forward
/// differences, Gauss–Newton with Huber weights). Its covariance is the
/// marginal one, `s²·(J_rᵀ W J_r)⁻¹`, with the camera and poses profiled out.
fn fit_term(
    obs: &[&CorrespondenceView],
    cam: &CameraParams,
    poses: &[Iso3],
    fix: &CameraFix,
    model: &str,
) -> Result<TermFit> {
    let p = 2 * snb(model);
    let h = 0.01;
    let mut c = vec![0.0; p];
    let mut cur = fit_cam(obs, cam, poses, fix, model, &c, false, None)?;
    let mut last_a = nalgebra::DMatrix::<f64>::identity(p, p);
    let mut iters = 0;
    for it in 0..10 {
        iters = it + 1;
        let (cam_k, poses_k) = (&cur.params.camera, &cur.params.cam_se3_target);
        let at = proj_at(cam_k, poses_k, obs)?;
        let r0 = term_resid(cam_k, poses_k, obs, model, &c)?;
        let w = huber_w(&r0);
        let mut jac = nalgebra::DMatrix::<f64>::zeros(r0.len(), p);
        for j in 0..p {
            let mut cj = c.clone();
            cj[j] += h;
            let e = fit_cam(obs, cam_k, poses_k, fix, model, &cj, false, Some(&at))?;
            let rj = term_resid(&e.params.camera, &e.params.cam_se3_target, obs, model, &cj)?;
            for (i, (a, b)) in rj.iter().zip(&r0).enumerate() {
                jac[(i, j)] = (a - b) / h;
            }
        }
        let mut jws = jac.clone();
        for (i, wi) in w.iter().enumerate() {
            jws.row_mut(i).scale_mut(*wi);
        }
        let jwt = jws.transpose();
        let mut a = &jwt * &jac;
        let g = &jwt * nalgebra::DVector::from_vec(r0.clone());
        // A trace of damping: model `c`'s static terms are close to the
        // camera's own.
        for j in 0..p {
            a[(j, j)] *= 1.0 + 1e-9;
        }
        last_a = a.clone();
        let dc = a
            .cholesky()
            .context("reduced normal matrix not positive definite")?
            .solve(&(-g));
        for j in 0..p {
            c[j] += dc[j];
        }
        let next = fit_cam(obs, cam_k, poses_k, fix, model, &c, false, Some(&at))?;
        cur = next;
        if dc.amax() < 1e-5 {
            break;
        }
    }
    let r = term_resid(
        &cur.params.camera,
        &cur.params.cam_se3_target,
        obs,
        model,
        &c,
    )?;
    let w = huber_w(&r);
    let n_par = 8 + 6 * obs.len() + p;
    let s2 = r.iter().zip(&w).map(|(r, w)| w * r * r).sum::<f64>() / (r.len() - n_par) as f64;
    let cov_c = last_a
        .try_inverse()
        .context("reduced normal matrix singular")?
        * s2;
    Ok(TermFit {
        c,
        cov_c,
        est: cur,
        s2,
        iters,
    })
}

/// Per-point rows of a camera's view under a term (`cond` labels it):
/// `[cond, cam, view, image, u_obs, v_obs, u_pred, v_pred, σ, psf_xx,
/// psf_xy, psf_yy, n_x, n_y, n_z, plane_dist_m, depth_m]` with
/// `pred = proj + d(σ')`, `σ' = map(σ)`; `n` the board normal and
/// `plane_dist` its distance in the camera frame.
#[allow(clippy::too_many_arguments)]
fn term_rows(
    m: &CameraModel,
    pose: &Iso3,
    o: &CorrespondenceView,
    cond: usize,
    cam: usize,
    view: usize,
    image: usize,
    model: &str,
    c: &[f64],
    map: (f64, f64),
    rows: &mut Vec<[f64; 17]>,
) {
    let n = pose.rotation * Vector3::z();
    let dist = n.dot(&pose.translation.vector);
    for (i, (p3, p2)) in o.points_3d.iter().zip(&o.points_2d).enumerate() {
        let pc = pose * p3;
        let Some(px) = m.project_point(&pc) else {
            continue;
        };
        let s = blur_sigma(o, i);
        let (dx, dy) = sdisp(model, c, s.map(|s| map.0 * s + map.1), px);
        let psf = o.blur(i).map(|b| b.psf_px()).unwrap_or([f64::NAN; 3]);
        rows.push([
            cond as f64,
            cam as f64,
            view as f64,
            image as f64,
            p2.x,
            p2.y,
            px.x + dx,
            px.y + dy,
            s.unwrap_or(f64::NAN),
            psf[0],
            psf[1],
            psf[2],
            n.x,
            n.y,
            n.z,
            dist,
            pc.z,
        ]);
    }
}

const TERM_COLUMNS: [&str; 17] = [
    "cond",
    "cam",
    "view",
    "image",
    "u_obs",
    "v_obs",
    "u_pred",
    "v_pred",
    "sigma_px",
    "psf_xx",
    "psf_xy",
    "psf_yy",
    "nx",
    "ny",
    "nz",
    "plane_dist_m",
    "depth_m",
];

struct Gauss(u64);

impl Gauss {
    fn next(&mut self) -> f64 {
        let mut u = || {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
}

/// A dump re-rendered from its per-camera fit (each camera and view pose of
/// the per-camera stage), observations at `proj + d(σ; c_true) + noise`,
/// the measured blur of each feature kept.
fn term_synth(
    d: &Dump,
    full: &RigRun,
    model: &str,
    c_true: &[f64],
    noise: f64,
    seed: u64,
) -> Result<Dump> {
    let ms = models(&full.intr.cameras)?;
    let mut g = Gauss(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut out = d.clone();
    for (v, view) in out.input.views.iter_mut().enumerate() {
        for (c, obs) in view.obs.cameras.iter_mut().enumerate() {
            let Some(o) = obs.as_mut() else { continue };
            let Some(pose) = full.intr.cam_se3_target[v][c] else {
                *obs = None;
                continue;
            };
            let mut p3 = Vec::new();
            let mut p2 = Vec::new();
            let mut blur = Vec::new();
            for (i, p) in o.points_3d.iter().enumerate() {
                let Some(px) = ms[c].project_point(&(pose * p)) else {
                    continue;
                };
                let (dx, dy) = sdisp(model, c_true, blur_sigma(o, i), px);
                p3.push(*p);
                p2.push(Pt2::new(
                    px.x + dx + noise * g.next(),
                    px.y + dy + noise * g.next(),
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
    out.id = format!("{}_termsynth", d.id);
    Ok(out)
}

fn fit_json(e: &vision_calibration_optim::PlanarIntrinsicsEstimate) -> Value {
    json!({
        "camera": camera_json(&e.params.camera),
        "uncertainty": uncertainty_json(&e.uncertainty),
        "mean_reproj_error": e.mean_reproj_error,
    })
}

/// The blur-coupled term inside the per-camera fit: per camera, the full
/// fit without and with the term (covariances), the term per training fold
/// with held-out views scored (pose re-solved, camera and term held), and
/// optionally the other capture's views scored with this capture's full
/// cameras and term (`map` puts its σ on this capture's scale).
#[allow(clippy::too_many_arguments)]
fn cmd_sterm(
    dump: &Path,
    out: &Path,
    model: &str,
    cross: Option<(PathBuf, (f64, f64))>,
    synth: Option<(Vec<f64>, f64, u64)>,
) -> Result<()> {
    let mut d = load_dump(dump)?;
    let cfg = config_for(&d);
    let fix = cfg.camera.fix.clone();
    let full = run_rig(
        rig_dataset(&d, &all_views(&d), false)?,
        &d.seed,
        cfg.clone(),
    )?;
    let mut truth = Value::Null;
    if let Some((ct, noise, seed)) = &synth {
        d = term_synth(&d, &full, model, ct, *noise, *seed)?;
        truth = json!({
            "c": ct, "noise_px": noise, "seed": seed,
            "cameras": full.intr.cameras.iter().map(camera_json).collect::<Vec<_>>(),
        });
    }
    let n_cams = d.input.num_cameras;
    let mut rows: Vec<[f64; 17]> = Vec::new();
    let mut per_cam = Vec::new();
    let mut fulls = Vec::new();
    for cam in 0..n_cams {
        let t = Instant::now();
        let vs: Vec<usize> = all_views(&d)
            .into_iter()
            .filter(|&v| {
                d.input.views[v].obs.cameras[cam].is_some()
                    && full.intr.cam_se3_target[v][cam].is_some()
            })
            .collect();
        let get = |v: usize| {
            d.input.views[v].obs.cameras[cam]
                .as_ref()
                .expect("filtered")
        };
        let init = |v: usize| full.intr.cam_se3_target[v][cam].expect("filtered");
        let cam0 = &full.intr.cameras[cam];
        // Full fit, without and with the term.
        let o_all: Vec<&CorrespondenceView> = vs.iter().map(|&v| get(v)).collect();
        let p_all: Vec<Iso3> = vs.iter().map(|&v| init(v)).collect();
        let e0 = fit_cam(
            &o_all,
            cam0,
            &p_all,
            &fix,
            model,
            &vec![0.0; 2 * snb(model)],
            true,
            None,
        )?;
        let tf = fit_term(
            &o_all,
            &e0.params.camera,
            &e0.params.cam_se3_target,
            &fix,
            model,
        )?;
        let ec = fit_cam(
            &o_all,
            &tf.est.params.camera,
            &tf.est.params.cam_se3_target,
            &fix,
            model,
            &tf.c,
            true,
            Some(&proj_at(
                &tf.est.params.camera,
                &tf.est.params.cam_se3_target,
                &o_all,
            )?),
        )?;
        // Folds.
        let mut folds = Vec::new();
        for k in 0..K_FOLDS {
            let train: Vec<usize> = vs
                .iter()
                .copied()
                .filter(|&v| fold_of(&d, v) != k)
                .collect();
            let test: Vec<usize> = vs
                .iter()
                .copied()
                .filter(|&v| fold_of(&d, v) == k)
                .collect();
            let o_tr: Vec<&CorrespondenceView> = train.iter().map(|&v| get(v)).collect();
            let p_tr: Vec<Iso3> = train.iter().map(|&v| init(v)).collect();
            let zero = vec![0.0; 2 * snb(model)];
            let f0 = fit_cam(&o_tr, cam0, &p_tr, &fix, model, &zero, false, None)?;
            let fk = fit_term(
                &o_tr,
                &f0.params.camera,
                &f0.params.cam_se3_target,
                &fix,
                model,
            )?;
            let m0 = f0.params.camera.build()?;
            let mk = fk.est.params.camera.build()?;
            for &v in &test {
                let o = get(v);
                if let Ok(p) = solve_cam_pose(&f0.params.camera, o, init(v)) {
                    term_rows(
                        &m0,
                        &p,
                        o,
                        0,
                        cam,
                        v,
                        d.image_index[v],
                        model,
                        &zero,
                        (1.0, 0.0),
                        &mut rows,
                    );
                }
                let pose = term_pose(&fk.est.params.camera, o, model, &fk.c, (1.0, 0.0), init(v));
                if let Ok(p) = pose {
                    term_rows(
                        &mk,
                        &p,
                        o,
                        1,
                        cam,
                        v,
                        d.image_index[v],
                        model,
                        &fk.c,
                        (1.0, 0.0),
                        &mut rows,
                    );
                }
            }
            folds.push(json!({
                "fold": k, "c": fk.c, "c_sigma": (0..fk.c.len()).map(|j| fk.cov_c[(j, j)].sqrt()).collect::<Vec<_>>(),
                "iters": fk.iters,
                "camera0": camera_json(&f0.params.camera), "camera_term": camera_json(&fk.est.params.camera),
            }));
        }
        eprintln!(
            "cam{cam}: c = {:?} ± {:?} ({:.1} s)",
            tf.c,
            (0..tf.c.len())
                .map(|j| tf.cov_c[(j, j)].sqrt())
                .collect::<Vec<_>>(),
            t.elapsed().as_secs_f64()
        );
        per_cam.push(json!({
            "cam": cam,
            "c": tf.c,
            "c_cov": (0..tf.c.len()).map(|i| (0..tf.c.len()).map(|j| tf.cov_c[(i, j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "s2": tf.s2, "iters": tf.iters,
            "no_term": fit_json(&e0), "term": fit_json(&ec),
            "folds": folds,
        }));
        fulls.push((e0, ec, tf.c.clone()));
    }
    // Cross-capture scoring.
    let mut cross_out = Value::Null;
    if let Some((other, map)) = &cross {
        let d2 = load_dump(other)?;
        let full2 = run_rig(
            rig_dataset(&d2, &all_views(&d2), false)?,
            &d2.seed,
            config_for(&d2),
        )?;
        let mut crows: Vec<[f64; 17]> = Vec::new();
        for (cam, (e0, ec, c)) in fulls.iter().enumerate() {
            let m0 = e0.params.camera.build()?;
            let mc = ec.params.camera.build()?;
            let zero = vec![0.0; c.len()];
            for v in all_views(&d2) {
                let (Some(o), Some(init)) = (
                    &d2.input.views[v].obs.cameras[cam],
                    full2.intr.cam_se3_target[v][cam],
                ) else {
                    continue;
                };
                if let Ok(p) = solve_cam_pose(&e0.params.camera, o, init) {
                    term_rows(
                        &m0,
                        &p,
                        o,
                        10,
                        cam,
                        v,
                        d2.image_index[v],
                        model,
                        &zero,
                        (1.0, 0.0),
                        &mut crows,
                    );
                }
                for (cond, mp) in [(11, (1.0, 0.0)), (12, *map)] {
                    if let Ok(p) = term_pose(&ec.params.camera, o, model, c, mp, init) {
                        term_rows(
                            &mc,
                            &p,
                            o,
                            cond,
                            cam,
                            v,
                            d2.image_index[v],
                            model,
                            c,
                            mp,
                            &mut crows,
                        );
                    }
                }
            }
        }
        cross_out = json!({"other": d2.id, "map": [map.0, map.1], "rows": crows});
    }
    std::fs::write(
        out,
        serde_json::to_vec(&json!({
            "id": d.id, "model": model, "columns": TERM_COLUMNS,
            "cameras": per_cam, "rows": rows, "cross": cross_out, "synth_truth": truth,
        }))?,
    )?;
    Ok(())
}

/// Rig-stage held-out scores with the blur-coupled term fitted per training
/// fold at the per-camera stage (`sterm` output), applied as an observation
/// shift before the rig is fitted; `zero` scores without it.
fn cmd_rigterm(dump: &Path, sterm: &Path, out: &Path, zero: bool) -> Result<()> {
    let d = load_dump(dump)?;
    let s: Value = serde_json::from_slice(&std::fs::read(sterm)?)?;
    let model = s["model"].as_str().unwrap_or("a").to_string();
    if model == "c" {
        bail!("rigterm takes a term that does not depend on position (model a or b)");
    }
    let cfg = config_for(&d);
    let full = run_rig(
        rig_dataset(&d, &all_views(&d), false)?,
        &d.seed,
        cfg.clone(),
    )?;
    let mut out_rows = Vec::new();
    for k in 0..K_FOLDS {
        let cs: Vec<Vec<f64>> = (0..d.input.num_cameras)
            .map(|c| {
                if zero {
                    vec![0.0; 2 * snb(&model)]
                } else {
                    s["cameras"][c]["folds"][k]["c"]
                        .as_array()
                        .map(|a| a.iter().filter_map(Value::as_f64).collect())
                        .unwrap_or_else(|| vec![0.0; 2 * snb(&model)])
                }
            })
            .collect();
        let mut dk = d.clone();
        for view in dk.input.views.iter_mut() {
            for (c, obs) in view.obs.cameras.iter_mut().enumerate() {
                if let Some(o) = obs.as_mut() {
                    *o = shifted(o, &model, &cs[c], (1.0, 0.0), None);
                }
            }
        }
        let train: Vec<usize> = all_views(&dk)
            .into_iter()
            .filter(|&v| fold_of(&dk, v) != k)
            .collect();
        let test: Vec<usize> = all_views(&dk)
            .into_iter()
            .filter(|&v| fold_of(&dk, v) == k)
            .collect();
        let run = run_rig(rig_dataset(&dk, &train, false)?, &dk.seed, cfg.clone())?;
        let ma = models(&run.intr.cameras)?;
        let mc = models(&run.rig.cameras)?;
        for &v in &test {
            let obs = &dk.input.views[v].obs.cameras;
            let rp = match solve_rig_pose(
                &run.rig.cameras,
                &run.rig.cam_se3_rig,
                obs,
                full.rig.rig_se3_target[v],
            ) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("  view {v}: rig pose failed: {e:#}");
                    continue;
                }
            };
            for c in 0..dk.input.num_cameras {
                let Some(o) = &obs[c] else { continue };
                let pc = run.rig.cam_se3_rig[c] * rp;
                let pa = solve_cam_pose(&run.intr.cameras[c], o, pc)?;
                out_rows.push(json!({
                    "fold": k, "view": v, "image": dk.image_index[v], "cam": c,
                    "a": view_res(&ma[c], &pa, o),
                    "c": view_res(&mc[c], &pc, o),
                }));
            }
        }
        eprintln!("fold {k} done");
    }
    std::fs::write(
        out,
        serde_json::to_vec(&json!({"id": d.id, "zero": zero, "rows": out_rows}))?,
    )?;
    Ok(())
}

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
            let kind = Warp::parse(&arg(&args, "--kind").unwrap_or_else(|| "layer".into()))?;
            cmd_layer(&req("--dump")?, &req("--out")?, weighted, kind, &ts, n)
        }
        Some("tfit") => {
            let ts: Vec<f64> = arg(&args, "--t-mm")
                .context("missing --t-mm")?
                .split(',')
                .map(|x| x.parse::<f64>())
                .collect::<Result<_, _>>()?;
            let n = arg(&args, "--index")
                .map(|x| x.parse())
                .transpose()?
                .unwrap_or(1.5);
            cmd_tfit(
                &req("--dump")?,
                &req("--out")?,
                weighted,
                &ts,
                n,
                &arg(&args, "--mode").context("--mode")?,
            )
        }
        Some("apply") => cmd_apply(
            &req("--dump")?,
            &req("--out")?,
            arg(&args, "--t-mm").context("--t-mm")?.parse()?,
            arg(&args, "--index")
                .map(|x| x.parse())
                .transpose()?
                .unwrap_or(1.5),
        ),
        Some("laser") => {
            let lifts: Vec<f64> = match arg(&args, "--lift-mm") {
                Some(l) => l
                    .split(',')
                    .map(|x| x.parse::<f64>())
                    .collect::<Result<_, _>>()?,
                None => Vec::new(),
            };
            cmd_laser(
                &req("--dump")?,
                &req("--out")?,
                arg(&args, "--subset-from").map(PathBuf::from),
                &lifts,
            )
        }
        Some("robot") => cmd_robot(&req("--dump")?, &req("--other")?, &req("--out")?),
        Some("pts") => cmd_pts(&req("--dump")?, &req("--out")?, weighted),
        Some("rings") => cmd_rings(
            &req("--registry")?,
            &arg(&args, "--id").context("--id")?,
            &req("--dump")?,
            &req("--out")?,
        ),
        Some("detect-spec") => detect_spec(
            &req("--spec")?,
            &req("--base")?,
            &req("--out")?,
            &arg(&args, "--id").context("--id")?,
            &arg(&args, "--model").unwrap_or_else(|| "scheimpflug".into()),
            arg(&args, "--device").map(PathBuf::from),
        ),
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
        Some("sterm") => {
            let nums = |n: &str| -> Result<Option<Vec<f64>>> {
                arg(&args, n)
                    .map(|x| {
                        x.split(',')
                            .map(|v| v.parse::<f64>())
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .transpose()
                    .map_err(Into::into)
            };
            let model = arg(&args, "--model").unwrap_or_else(|| "a".into());
            let cross = match arg(&args, "--cross") {
                Some(f) => {
                    let m = nums("--map")?.unwrap_or_else(|| vec![1.0, 0.0]);
                    Some((PathBuf::from(f), (m[0], m[1])))
                }
                None => None,
            };
            let synth = match nums("--synth-c")? {
                Some(c) => Some((
                    c,
                    arg(&args, "--noise").context("--noise")?.parse()?,
                    arg(&args, "--seed")
                        .map(|x| x.parse())
                        .transpose()?
                        .unwrap_or(7),
                )),
                None => None,
            };
            cmd_sterm(&req("--dump")?, &req("--out")?, &model, cross, synth)
        }
        Some("rigterm") => cmd_rigterm(
            &req("--dump")?,
            &req("--sterm")?,
            &req("--out")?,
            args.iter().any(|a| a == "--zero"),
        ),
        _ => bail!("usage: detect|rig|handeye|cross (see the module docs)"),
    }
}
