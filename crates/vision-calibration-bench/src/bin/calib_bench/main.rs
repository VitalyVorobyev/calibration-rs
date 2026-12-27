//! Command-line runner for the `calibration-rs` benchmark suite.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::io::Read;
use std::path::{Path, PathBuf};
use vision_calibration::common::config::CameraConfig;
use vision_calibration::core::{CameraFix, CameraModelSpec, DistortionKind, SensorKind};
use vision_calibration::optim::SolverBackend;
use vision_calibration_bench::record::BenchRecord;
use vision_calibration_bench::registry::{
    BenchEntry, BenchHandeyeMode, ChessCornersDetectorSpec, DetectorOverride,
    HandeyeOptimizeOverride, ManualInitSeed, ProblemKind, RigHandeyeOverride,
    SingleCamHandeyeOverride, load_registry,
};
use vision_calibration_bench::solver::record::SolverBenchReport;
use vision_calibration_bench::solver::scenes::{Preset, Problem};
use vision_calibration_pipeline::analysis::{CheckStatus, QualityCheck, ReprojLevel, Verdict};

mod accept;
mod basin;
mod ceres;
mod diagnose;
mod handeye;
mod localizer;
mod report;
mod run;
mod solver;
mod suite;

use accept::{AcceptArgs, cmd_accept};
use basin::{BasinArgs, cmd_basin};
use ceres::{CeresArgs, cmd_ceres};
use diagnose::{DiagnoseArgs, cmd_diagnose};
use report::{ReportArgs, cmd_report};
use run::{RunArgs, cmd_run};
use solver::{SolverArgs, cmd_solver};
use suite::{SuiteArgs, cmd_suite};

/// Calibration benchmarking harness.
///
/// Run calibration pipelines against registered datasets, collect quality
/// metrics, and compare results against frozen golden fixtures.
#[derive(Parser)]
#[command(name = "calib-bench", about, version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run calibration on a registered dataset and emit a BenchRecord.
    Run(RunArgs),
    /// Run the acceptance suite: every registered dataset through the
    /// seeded official route, hard-gated. Exit 0 iff all on-disk datasets
    /// pass; registered-but-absent datasets print `UNAVAILABLE` and skip.
    Accept(AcceptArgs),
    /// Print a summary report from a stored BenchRecord JSON file.
    Report(ReportArgs),
    /// The public regression suite: calibrate every entry from its frozen
    /// observations and check the result against the stored reference.
    Suite(SuiteArgs),
    /// Run deterministic diagnostic sweeps.
    Diagnose(DiagnoseArgs),
    /// Convergence-basin study for the seeded Scheimpflug init:
    /// perturb every registered Scheimpflug planar entry's
    /// device-spec seed over a structured grid and report the gate
    /// pass-rate per cell, per dataset family. Never wired into CI.
    Basin(BasinArgs),
    /// Solver benchmark on synthetic ground-truth scenes: wall time, the
    /// solver-independent objective and parameter errors, per problem type.
    Solver(SolverArgs),
    /// Time the bundle adjustment against Ceres Solver's on the same
    /// problems. Needs CMake and an installed Ceres; run a release build on a
    /// quiet machine.
    Ceres(CeresArgs),
}

/// Parse a solver backend from its serde spelling.
fn parse_backend(s: &str) -> Result<SolverBackend> {
    serde_json::from_value(serde_json::Value::String(s.to_owned()))
        .map_err(|_| anyhow::anyhow!("unknown backend `{s}`; expected `tiny_solver` or `factrs`"))
}

/// The datasets of `run` and `diagnose`: the regression suite's image
/// entries (public) and the registries' entries (private).
#[derive(clap::Args)]
struct DatasetSources {
    /// Registry JSON path(s) of the private datasets. May be repeated.
    /// Defaults to the crate's `registry/private.json` when present.
    #[arg(long)]
    registry: Vec<PathBuf>,
    /// Read the suite entries that `suite fetch` downloads from this cache
    /// (e.g. `target/suite-images`) instead of their manifest's directory.
    #[arg(long)]
    images: Option<PathBuf>,
}

impl DatasetSources {
    /// The registries to read: the given ones, or the default private one.
    #[cfg(feature = "tier-b")]
    fn registries(&self) -> Vec<PathBuf> {
        if self.registry.is_empty() {
            default_registries()
        } else {
            self.registry.clone()
        }
    }

    /// Every dataset, data roots resolved: the suite's image entries named
    /// in `only` (all of them when it is empty), then the registries'
    /// entries. The caller reports ids that match nothing.
    ///
    /// # Errors
    ///
    /// Fails on an unreadable suite or registry and on an id defined twice.
    #[cfg(feature = "tier-b")]
    fn load(&self, only: &[String]) -> Result<Vec<BenchEntry>> {
        let suite =
            vision_calibration_bench::suite::manifest::Suite::load(&workspace_suite_path())?;
        let mut entries = vision_calibration_bench::suite::datasets::bench_entries(
            &suite,
            self.images.as_deref(),
            only,
        )?;
        for path in self.registries() {
            let registry = load_registry(&path)
                .with_context(|| format!("load registry {}", path.display()))?;
            entries.extend(registry.datasets.into_iter().map(resolve_entry_data_root));
        }
        let mut seen = std::collections::BTreeSet::new();
        for entry in &entries {
            anyhow::ensure!(
                seen.insert(entry.id.as_str()),
                "dataset `{}` is defined twice",
                entry.id
            );
        }
        Ok(entries)
    }

    /// The dataset `id`.
    #[cfg(feature = "tier-b")]
    fn find(&self, id: &str) -> Result<BenchEntry> {
        self.load(&[id.to_owned()])?
            .into_iter()
            .find(|e| e.id == id)
            .with_context(|| {
                format!("dataset `{id}` is neither a suite image entry nor in the registries")
            })
    }

    /// Reading datasets needs the detector and image stack.
    #[cfg(not(feature = "tier-b"))]
    fn find(&self, _id: &str) -> Result<BenchEntry> {
        anyhow::bail!("reading a dataset needs --features tier-b")
    }
}

/// The workspace's regression suite manifest.
#[cfg(feature = "tier-b")]
fn workspace_suite_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../regression/suite.toml")
}

/// Cargo features active for this build (best-effort).
#[cfg(feature = "tier-b")]
fn active_features() -> Vec<String> {
    let mut f = Vec::new();
    if cfg!(feature = "tier-a") {
        f.push("tier-a".to_string());
    }
    if cfg!(feature = "tier-b") {
        f.push("tier-b".to_string());
    }
    if cfg!(feature = "laser") {
        f.push("laser".to_string());
    }
    f
}

/// Registries read when `--registry` is not given: the local (gitignored)
/// private one, when it exists.
fn default_registries() -> Vec<PathBuf> {
    let private = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("registry/private.json");
    if private.is_file() {
        vec![private]
    } else {
        Vec::new()
    }
}

fn resolve_entry_data_root(mut entry: BenchEntry) -> BenchEntry {
    if entry.data_root.is_relative() {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        entry.data_root = workspace_root.join(&entry.data_root);
    }
    entry
}

/// Route a dataset to the runner matching its [`ProblemKind`], inject
/// provenance, and print the resulting record.
///
/// `PlanarIntrinsics`, `RigExtrinsics`, and `SingleCamHandeye` are wired;
/// other kinds print a clear "not yet wired" message and return Ok so the CLI
/// stays usable while the remaining runners land.
#[cfg(feature = "tier-b")]
fn run_dataset_record(entry: &BenchEntry) -> Result<BenchRecord> {
    use vision_calibration_bench::run::{
        run_planar_intrinsics, run_rig_extrinsics, run_rig_handeye, run_scheimpflug_intrinsics,
        run_single_cam_handeye,
    };

    // Resolve a relative data_root against the workspace root (derived from
    // `CARGO_MANIFEST_DIR` = `<root>/crates/<crate>`) so the harness works
    // regardless of the caller's CWD.
    let entry = resolve_entry_data_root(entry.clone());

    let mut record = match entry.problem {
        ProblemKind::PlanarIntrinsics if entry.is_scheimpflug_planar() => {
            run_scheimpflug_intrinsics(&entry)?
        }
        ProblemKind::PlanarIntrinsics => run_planar_intrinsics(&entry)?,
        ProblemKind::RigExtrinsics => run_rig_extrinsics(&entry)?,
        ProblemKind::SingleCamHandeye => run_single_cam_handeye(&entry)?,
        ProblemKind::RigHandeye => run_rig_handeye(&entry)?,
        other => {
            anyhow::bail!("problem kind {other:?} is not yet wired into `calib-bench run`");
        }
    };

    // Inject provenance the record type keeps pure (never read inside the run).
    record.ident.git_sha = vision_calibration_bench::record::git_sha();
    record.ident.timestamp_rfc3339 = vision_calibration_bench::record::unix_epoch_secs_string();
    record.ident.config_hash = 0;
    record.ident.features = active_features();

    Ok(record)
}

#[cfg(not(feature = "tier-b"))]
fn run_dataset_record(_entry: &BenchEntry) -> Result<BenchRecord> {
    anyhow::bail!("run requires --features tier-b")
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "-".to_string())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Run(args) => cmd_run(&args)?,
        Command::Accept(args) => cmd_accept(&args)?,
        Command::Report(args) => cmd_report(&args)?,
        Command::Suite(args) => cmd_suite(&args)?,
        Command::Diagnose(args) => cmd_diagnose(&args)?,
        Command::Basin(args) => cmd_basin(&args)?,
        Command::Solver(args) => cmd_solver(&args)?,
        Command::Ceres(args) => cmd_ceres(&args)?,
    }
    Ok(())
}
