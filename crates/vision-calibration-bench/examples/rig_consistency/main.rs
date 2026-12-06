//! Rig consistency study: does a multi-camera capture of a planar target show
//! a transparent flat cover over the pattern (each camera sees each feature
//! displaced by refraction toward its own foot point), and is the capture's
//! metric scale the robot's?
//!
//! Subcommands:
//!
//! - `prepare`: detect a rig registry entry, calibrate each camera on its
//!   own, fit the rig without a cover, write the capture JSON (detections,
//!   per-camera and rig fits, robot poses);
//! - `scan`: k-fold held-out scores of a target point model over its value
//!   (`refr` thickness at an index, `offset` of the plane, `scale`), for the
//!   rig or each camera on its own, with the board-frame residual signature;
//! - `synth`: a synthetic copy of a capture from its fitted geometry, with or
//!   without a cover, noise at the capture's measured level.
//!
//! ```text
//! cargo run --release -p vision-calibration-bench --features tier-b \
//!     --example rig_consistency -- prepare --registry R --entry ID --out cap.json
//! cargo run ... -- scan --capture cap.json --mode rig --kind refr \
//!     --values -0.001,0,0.001 --n 1.5 --out scan.json
//! cargo run ... -- synth --capture cap.json --t 0.001 --n 1.5 --out syn.json
//! ```

mod capture;
mod fit;
mod refract;
mod scan;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use vision_calibration_optim::SolverBackend;

use crate::capture::{Capture, prepare};
use crate::fit::{SolveCfg, solve_percam, solve_rig};
use crate::scan::{Family, Mode, board_centroid, make_model, rig_noise, scan, synthesize};

#[derive(Parser)]
#[command(about = "Rig consistency study: a cover over the target, and the metric scale")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
    /// Use the factrs backend instead of tiny-solver.
    #[arg(long, global = true)]
    factrs: bool,
}

#[derive(Subcommand)]
enum Cmd {
    Prepare {
        #[arg(long)]
        registry: PathBuf,
        #[arg(long)]
        entry: String,
        #[arg(long)]
        out: PathBuf,
    },
    Scan {
        #[arg(long)]
        capture: PathBuf,
        #[arg(long, value_enum)]
        mode: Mode,
        /// `refr`, `offset` or `scale`.
        #[arg(long)]
        kind: String,
        /// Comma-separated values (metres for `refr`/`offset`).
        #[arg(long, allow_hyphen_values = true)]
        values: String,
        #[arg(long, default_value_t = 1.5)]
        n: f64,
        /// A fixed bow sag (metres at 50 mm) under a `refr` scan.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        bow: f64,
        #[arg(long, default_value_t = 5)]
        folds: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Refit the rig and every camera on its own over all views under a
    /// model, and write the capture with those fits (for the scale study).
    Refit {
        #[arg(long)]
        capture: PathBuf,
        #[arg(long)]
        kind: String,
        #[arg(long, allow_hyphen_values = true)]
        value: f64,
        #[arg(long, default_value_t = 1.5)]
        n: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        bow: f64,
        #[arg(long)]
        out: PathBuf,
    },
    Synth {
        #[arg(long)]
        capture: PathBuf,
        /// Cover thickness of the truth, metres (0: no cover).
        #[arg(long, allow_hyphen_values = true)]
        t: f64,
        #[arg(long, default_value_t = 1.5)]
        n: f64,
        /// Bow sag of the truth (metres at 50 mm).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        bow: f64,
        /// Noise as a multiple of the capture's measured level.
        #[arg(long, default_value_t = 1.0)]
        noise_scale: f64,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cfg = SolveCfg {
        backend: if args.factrs {
            SolverBackend::Factrs
        } else {
            SolverBackend::TinySolver
        },
        ..SolveCfg::default()
    };
    match args.cmd {
        Cmd::Prepare {
            registry,
            entry,
            out,
        } => {
            let capture = prepare(&registry, &entry, &cfg)?;
            let noise = rig_noise(&capture)?;
            eprintln!("[{entry}] rig noise per camera (px/axis): {noise:.3?}");
            capture.write(&out)?;
        }
        Cmd::Scan {
            capture,
            mode,
            kind,
            values,
            n,
            bow,
            folds,
            out,
        } => {
            let capture = Capture::read(&capture)?;
            let values: Vec<f64> = values
                .split(',')
                .map(|s| s.trim().parse::<f64>())
                .collect::<Result<_, _>>()?;
            let result = scan(
                &capture,
                mode,
                &Family { kind, n, bow },
                &values,
                folds,
                &cfg,
            )?;
            std::fs::write(&out, serde_json::to_string(&result)?)?;
        }
        Cmd::Refit {
            capture,
            kind,
            value,
            n,
            bow,
            out,
        } => {
            let mut capture = Capture::read(&capture)?;
            let model = make_model(&kind, value, n, board_centroid(&capture), bow)?;
            let all: Vec<usize> = (0..capture.views.len()).collect();
            let (rig, sse) = solve_rig(&capture, &all, &capture.rig, model, &cfg)?;
            eprintln!(
                "[{}] rig in-sample rms {:.5} px",
                capture.id,
                (sse.sse / sse.n as f64).sqrt()
            );
            for c in 0..capture.num_cameras() {
                let (camera, poses, _) = solve_percam(
                    &capture,
                    c,
                    &all,
                    &capture.planar_cameras[c],
                    &capture.planar_poses[c],
                    model,
                    &cfg,
                )?;
                capture.planar_cameras[c] = camera;
                capture.planar_poses[c] = poses;
            }
            capture.rig = rig;
            capture.write(&out)?;
        }
        Cmd::Synth {
            capture,
            t,
            n,
            bow,
            noise_scale,
            seed,
            out,
        } => {
            let capture = Capture::read(&capture)?;
            let sigma: Vec<f64> = rig_noise(&capture)?
                .into_iter()
                .map(|s| s * noise_scale)
                .collect();
            eprintln!(
                "[{}] synthetic noise per camera (px/axis): {sigma:.3?}",
                capture.id
            );
            let truth = make_model("refr", t, n, board_centroid(&capture), bow)?;
            synthesize(&capture, truth, &sigma, seed)?.write(&out)?;
        }
    }
    Ok(())
}
