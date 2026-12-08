//! Per-camera Scheimpflug **intrinsics** calibration on the private
//! `scheimpflug_rig_ringgrid` dataset (a 6-camera Scheimpflug rig captured against a
//! coded **ring-grid** target) from a coarse, user-provided seed — the
//! supported Scheimpflug workflow (ADR 0011).
//!
//! This is the fast per-camera debug loop for the ring-grid target: it detects
//! the ring-grid in every camera tile, then runs a seeded per-camera intrinsics
//! solve. Unlike the puzzleboard `scheimpflug_rig_ref_intrinsics` companion, the
//! `scheimpflug_rig_ringgrid` dataset ships **no `artifacts.json` oracle** (it is a
//! different physical rig), so there is nothing to seed from and no per-camera
//! reference intrinsics to compare against. For quality context only, the
//! puzzleboard `scheimpflug_rig_ref` oracle's per-camera reprojection error is loaded
//! read-only as a baseline column when available.
//!
//! **No accuracy gate.** The dataset's target is an old display pattern with
//! pixel-snapped (aliased) rings and an inexact declared pitch, so its
//! reprojection error measures the target, not the calibration: the 0.5 px
//! acceptance bar applies to anti-aliased targets only. The run fails only when
//! a camera cannot be solved or its error is not finite; the per-camera errors
//! are printed for comparison between versions.
//!
//! Why seeded, not from scratch? On Scheimpflug data (strong radial distortion
//! plus a several-degree mount tilt) Zhang-from-scratch underestimates the focal
//! and settles in a wrong tilt/focal basin (ADR 0011). A coarse focal + tilt
//! seed removes that fragility. The seed comes from the dataset's device spec
//! (`spec.json`, ADR 0011) — lens focal + pixel pitch → `fx = fy`, mount angle
//! → tilt. (Historically the focal was found by an env-var sweep; the spec
//! layer replaced it.)
//!
//! Run:
//! `cargo run --release --manifest-path
//! crates/vision-calibration-examples-private/Cargo.toml --example
//! scheimpflug_rig_ringgrid_intrinsics`
//!
//! Env:
//! - `SCHEIMPFLUG_RIG_RINGGRID_DATA_DIR` (default `privatedata/scheimpflug_rig_ringgrid`). Must
//!   contain a `spec.json` device spec (gitignored, like the rest of
//!   `privatedata/`).
//! - `SCHEIMPFLUG_RIG_RINGGRID_RING_WIDTH_MM` — coded-band width override (default: board
//!   manifest value, else `1.152`). A decode-tuning knob.
//! - `SCHEIMPFLUG_RIG_RINGGRID_MAXITERS` (default `120`).
//! - `SCHEIMPFLUG_RIG_RINGGRID_DETECT_ONLY` — set to `1` to print per-camera detection
//!   density and exit before solving (fast detection probe).
//! - `SCHEIMPFLUG_RIG_PUZZLE_REF_DIR` — puzzleboard oracle dir for the baseline column
//!   (default `privatedata/scheimpflug_rig_ref`; skipped if absent).
//! - `Q4_DISTORTION_SWEEP=1` — after the default run, re-run the same seeded
//!   route once per distortion model (BrownConrady5, Rational8, ThinPrism9,
//!   Division1) and print a per-camera / per-model mean-reprojection table.
//!   Informational only: it never changes the output of the default run nor
//!   the process exit code.

use anyhow::{Context, Result, anyhow};
use std::path::PathBuf;
use std::time::Instant;

use vision_calibration::core::SensorKind;
use vision_calibration::device_seed::{DEVICE_SPEC_FILENAME, DeviceSpec, scheimpflug_seed};
use vision_calibration::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem, step_init_with_seed, step_optimize,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration_core::{
    BrownConrady5, FxFyCxCy, NoMeta, PlanarDataset, ScheimpflugParams, SensorParams, View,
};
use vision_calibration_examples_private::{
    BoardRinggridSpec, detect_ringgrid, load_gray, load_poses, load_ref_artifacts,
    load_ringgrid_board, split_horizontal,
};
use vision_calibration_optim::{DistortionKind, RobustLoss};

const NUM_CAMERAS: usize = 6;
/// Minimum views required to attempt a per-camera solve (matches the default run).
const MIN_VIEWS: usize = 3;

/// Recovered summary for one camera.
struct CamResult {
    intr: FxFyCxCy<f64>,
    dist: BrownConrady5<f64>,
    sensor: ScheimpflugParams,
    mean_reproj: f64,
    markers: usize,
    views: usize,
}

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<()> {
    let data_dir = PathBuf::from(
        std::env::var("SCHEIMPFLUG_RIG_RINGGRID_DATA_DIR")
            .unwrap_or_else(|_| "privatedata/scheimpflug_rig_ringgrid".to_string()),
    );
    let max_iters: usize = std::env::var("SCHEIMPFLUG_RIG_RINGGRID_MAXITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);
    let detect_only = std::env::var("SCHEIMPFLUG_RIG_RINGGRID_DETECT_ONLY").as_deref() == Ok("1");

    let board: BoardRinggridSpec = load_ringgrid_board(&data_dir.join("board_ringgrid.json"))
        .context("load ring-grid board manifest")?;
    let ring_width_mm = env_f64(
        "SCHEIMPFLUG_RIG_RINGGRID_RING_WIDTH_MM",
        board.ring_width_mm(),
    );

    println!("data dir = {}", data_dir.display());
    println!(
        "board: {} rows × {} long-row cols, pitch {:.1} mm, outer/inner {:.1}/{:.1} mm, ring width {:.3} mm",
        board.rows,
        board.long_row_cols,
        board.pitch_mm,
        board.marker_outer_radius_mm,
        board.marker_inner_radius_mm,
        ring_width_mm,
    );
    let poses = load_poses(&data_dir.join("poses.json"))?;
    println!("loaded {} poses", poses.len());

    // ── Detect the ring-grid in every camera tile of every pose ──────────────
    let t_det = Instant::now();
    let mut per_cam_views: Vec<Vec<View<NoMeta>>> = vec![Vec::new(); NUM_CAMERAS];
    let mut det_markers = [0usize; NUM_CAMERAS];
    for (i, pose) in poses.iter().enumerate() {
        let img = load_gray(&data_dir.join(&pose.target_image))
            .with_context(|| format!("pose {i} target"))?;
        let tiles = split_horizontal(&img, NUM_CAMERAS);
        for (c, tile) in tiles.iter().enumerate() {
            if let Ok(v) = detect_ringgrid(tile, &board, ring_width_mm, Default::default()) {
                det_markers[c] += v.points_2d.len();
                per_cam_views[c].push(View::without_meta(v));
            }
        }
    }
    println!("detect: {:.2?}", t_det.elapsed());
    println!("  cam | views | markers | markers/view");
    for c in 0..NUM_CAMERAS {
        let v = per_cam_views[c].len();
        let m = det_markers[c];
        let per = if v > 0 { m as f64 / v as f64 } else { 0.0 };
        println!("  {c:>3} | {v:>5} | {m:>7} | {per:>7.1}");
    }
    if detect_only {
        println!("\nSCHEIMPFLUG_RIG_RINGGRID_DETECT_ONLY=1 → stopping after detection.");
        return Ok(());
    }

    // Device spec (ADR 0011): lens focal + pixel pitch + mount tilt → seed.
    // Loaded only past the detect-only probe, which needs no spec.
    let spec_path = data_dir.join(DEVICE_SPEC_FILENAME);
    let spec = DeviceSpec::from_path(&spec_path)
        .with_context(|| format!("load device spec {}", spec_path.display()))?;
    if spec.cameras.len() != NUM_CAMERAS {
        return Err(anyhow!(
            "device spec has {} cameras, expected {NUM_CAMERAS}",
            spec.cameras.len()
        ));
    }
    {
        let seed0 = scheimpflug_seed(&spec, "cam0")?;
        let k = seed0.intrinsics.expect("spec-derived intrinsics");
        let s = seed0.sensor.expect("spec-derived sensor");
        println!(
            "spec seed (cam0): fx=fy={:.1}, pp=({:.0},{:.0}), tilt_x={:.4} rad, distortion=0",
            k.fx, k.cx, k.cy, s.tilt_x
        );
    }

    // Opt-in per-model sweep re-runs the seeded route on the same detections;
    // the solve loop below consumes `per_cam_views`, so snapshot them first
    // (only when the sweep is enabled — the default path is untouched).
    let sweep_views: Option<Vec<Vec<View<NoMeta>>>> =
        sweep_enabled().then(|| per_cam_views.clone());

    // ── Per-camera seeded intrinsics calibration ─────────────────────────────
    let t0 = Instant::now();
    let mut results: Vec<Option<CamResult>> = Vec::with_capacity(NUM_CAMERAS);
    for (c, views) in per_cam_views.into_iter().enumerate() {
        if views.len() < MIN_VIEWS {
            println!("camera {c}: only {} views — skipping solve", views.len());
            results.push(None);
            continue;
        }
        let num_views = views.len();
        let dataset = PlanarDataset::new(views)
            .with_context(|| format!("camera {c}: build planar dataset"))?;
        let markers = dataset.views.iter().map(|v| v.obs.points_2d.len()).sum();

        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(dataset)?;

        let mut config = PlanarIntrinsicsConfig::default();
        config.camera.model.sensor = SensorKind::Scheimpflug;
        config.solver.max_iters = max_iters;
        // k1,k2 free; k3 + tangential fixed (default radial_only); both
        // Scheimpflug tilts free; robust loss for the detector outlier tail.
        config.optimize.reprojection_loss = RobustLoss::Huber { scale: 1.0 };
        session.set_config(config)?;

        // Spec-derived coarse prior (ADR 0011): fx = fy from lens focal /
        // pixel pitch, principal point at the tile center, nominal mount
        // tilt. Distortion + poses auto (ADR 0011).
        let seed = scheimpflug_seed(&spec, &format!("cam{c}"))
            .with_context(|| format!("camera {c}: derive seed from device spec"))?;
        step_init_with_seed(&mut session, seed, None)
            .with_context(|| format!("camera {c}: seeded init"))?;
        step_optimize(&mut session, None).with_context(|| format!("camera {c}: optimize"))?;

        let out = session.output().expect("output after optimize");
        let intr = out.params.camera.intrinsics;
        let dist = match &out.params.camera.distortion {
            vision_calibration_core::DistortionParams::BrownConrady5 { params } => *params,
            other => {
                return Err(anyhow!(
                    "camera {c}: unexpected distortion params: {other:?}"
                ));
            }
        };
        let sensor = match &out.params.camera.sensor {
            SensorParams::Scheimpflug { params } => *params,
            other => return Err(anyhow!("camera {c}: unexpected sensor params: {other:?}")),
        };
        results.push(Some(CamResult {
            intr,
            dist,
            sensor,
            mean_reproj: out.mean_reproj_error,
            markers,
            views: num_views,
        }));
    }
    println!("calibrate (seeded) total: {:.2?}\n", t0.elapsed());

    // Optional puzzleboard quality baseline (different rig — context only).
    let puzzle_ref_dir = PathBuf::from(
        std::env::var("SCHEIMPFLUG_RIG_PUZZLE_REF_DIR")
            .unwrap_or_else(|_| "privatedata/scheimpflug_rig_ref".to_string()),
    );
    let puzzle_reproj: Option<Vec<f64>> =
        load_ref_artifacts(&puzzle_ref_dir.join("artifacts.json"))
            .ok()
            .map(|a| {
                a.intrinsic
                    .iter()
                    .map(|i| i.reprojection_error_pix)
                    .collect()
            });

    report(&results, puzzle_reproj.as_deref());

    // ── Opt-in distortion-model sweep (informational) ───────────
    if let Some(sweep_views) = &sweep_views {
        run_distortion_sweep(&spec, sweep_views, max_iters);
    }

    // ── Check: all NUM_CAMERAS solved, each with a finite error ──────────────
    // No pixel threshold: the target is aliased (see the module docs).
    let non_finite: Vec<usize> = results
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.as_ref().map(|r| (i, r.mean_reproj)))
        .filter_map(|(i, e)| (!e.is_finite()).then_some(i))
        .collect();
    let skipped: Vec<usize> = results
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.is_none().then_some(i))
        .collect();
    let solved = results.iter().filter(|r| r.is_some()).count();
    if non_finite.is_empty() && skipped.is_empty() {
        println!(
            "\nOK: all {solved} cameras solved (no pixel gate: aliased target, see module docs)."
        );
        Ok(())
    } else if solved == 0 {
        Err(anyhow!(
            "no camera produced enough ring-grid views to solve — tune detection \
             (SCHEIMPFLUG_RIG_RINGGRID_RING_WIDTH_MM) or check the dataset"
        ))
    } else {
        Err(anyhow!(
            "FAIL: {solved} of {NUM_CAMERAS} cameras solved; non-finite error: {non_finite:?}; \
             skipped (not enough views): {skipped:?}. Investigate the device spec's focal / \
             pixel pitch / tilt (spec.json) or the detection density."
        ))
    }
}

/// Whether the opt-in per-distortion-model sweep is requested.
fn sweep_enabled() -> bool {
    std::env::var("Q4_DISTORTION_SWEEP").as_deref() == Ok("1")
}

/// Run the seeded Scheimpflug intrinsics solve for one camera under a given
/// distortion model and return its mean reprojection error (px).
///
/// Mirrors the default run's config exactly — same seed, same fix masks, same
/// robust loss — changing only `camera.model.distortion`. Non-BC5 models produce a
/// different `DistortionParams` variant on output, but the sweep only reads
/// the scalar reprojection metric, so no variant matching is needed.
fn sweep_solve_camera(
    spec: &DeviceSpec,
    cam: usize,
    views: Vec<View<NoMeta>>,
    model: DistortionKind,
    max_iters: usize,
) -> Result<f64> {
    let dataset = PlanarDataset::new(views)?;
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_input(dataset)?;

    let mut config = PlanarIntrinsicsConfig::default();
    config.camera.model.sensor = SensorKind::Scheimpflug;
    config.solver.max_iters = max_iters;
    config.optimize.reprojection_loss = RobustLoss::Huber { scale: 1.0 };
    config.camera.model.distortion = model;
    session.set_config(config)?;

    let seed = scheimpflug_seed(spec, &format!("cam{cam}"))?;
    step_init_with_seed(&mut session, seed, None)?;
    step_optimize(&mut session, None)?;

    let out = session.output().expect("output after optimize");
    Ok(out.mean_reproj_error)
}

/// Median of the finite values (proper even-length average); `None` if empty.
fn median(mut xs: Vec<f64>) -> Option<f64> {
    xs.retain(|v| v.is_finite());
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let n = xs.len();
    Some(if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    })
}

/// Opt-in per-distortion-model sweep (env `Q4_DISTORTION_SWEEP=1`).
///
/// For each model it re-runs the same seeded route per camera and reports the
/// mean reprojection error (the metric the default run prints), plus a per-model median across
/// cameras. Purely informational — it never affects the process exit code.
/// Cameras with too few views are `skip`ped (as in the default run); a solve
/// that errors is `ERR`; a non-finite reprojection is `DIVERGED`.
fn run_distortion_sweep(spec: &DeviceSpec, per_cam_views: &[Vec<View<NoMeta>>], max_iters: usize) {
    let models = [
        DistortionKind::BrownConrady5,
        DistortionKind::Rational8,
        DistortionKind::ThinPrism9,
        DistortionKind::Division1,
    ];
    println!(
        "\n── distortion-model sweep (mean reprojection px; informational) ──"
    );
    print!("  {:<13} |", "model");
    for c in 0..NUM_CAMERAS {
        print!(" {:>8} |", format!("cam{c}"));
    }
    println!(" {:>8}", "median");
    for model in models {
        let results: Vec<Option<Result<f64>>> = per_cam_views
            .iter()
            .enumerate()
            .map(|(c, views)| {
                (views.len() >= MIN_VIEWS)
                    .then(|| sweep_solve_camera(spec, c, views.clone(), model, max_iters))
            })
            .collect();
        print!("  {:<13} |", format!("{model:?}"));
        for cell in &results {
            let s = match cell {
                None => "skip".to_string(),
                Some(Ok(v)) if v.is_finite() => format!("{v:.4}"),
                Some(Ok(_)) => "DIVERGED".to_string(),
                Some(Err(_)) => "ERR".to_string(),
            };
            print!(" {s:>8} |");
        }
        let finite: Vec<f64> = results
            .iter()
            .filter_map(|c| c.as_ref().and_then(|r| r.as_ref().ok()).copied())
            .collect();
        match median(finite) {
            Some(m) => println!(" {m:>8.4}"),
            None => println!(" {:>8}", "n/a"),
        }
    }
}

fn report(results: &[Option<CamResult>], puzzle_reproj: Option<&[f64]>) {
    println!("── Recovered ring-grid intrinsics (coarse seed, no oracle for this rig) ──");
    println!(
        "  cam | views | markers |    fx    |    fy    |   cx   |   cy   |    k1     |    k2     |  tau_x° |  tau_y°"
    );
    for (i, r) in results.iter().enumerate() {
        match r {
            Some(r) => println!(
                "  {i:>3} | {:>5} | {:>7} | {:8.1} | {:8.1} | {:6.1} | {:6.1} | {:+.5} | {:+.5} | {:+.3} | {:+.3}",
                r.views,
                r.markers,
                r.intr.fx,
                r.intr.fy,
                r.intr.cx,
                r.intr.cy,
                r.dist.k1,
                r.dist.k2,
                r.sensor.tilt_x.to_degrees(),
                r.sensor.tilt_y.to_degrees(),
            ),
            None => println!("  {i:>3} |   (skipped — too few views)"),
        }
    }

    println!("\n── Per-camera mean reprojection: ring-grid (this rig) vs puzzleboard baseline ──");
    println!(
        "  (different rig — baseline is the scheimpflug_rig_ref puzzleboard oracle, quality context only)"
    );
    println!("  cam | ringgrid_reproj | puzzle_ref_reproj");
    for (i, r) in results.iter().enumerate() {
        let ours = match r {
            Some(r) => format!("{:15.4}", r.mean_reproj),
            None => format!("{:>15}", "n/a"),
        };
        let base = match puzzle_reproj.and_then(|b| b.get(i)) {
            Some(b) => format!("{b:17.4}"),
            None => format!("{:>17}", "n/a"),
        };
        println!("  {i:>3} | {ours} | {base}");
    }
}
