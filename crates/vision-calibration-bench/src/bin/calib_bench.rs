//! Command-line runner for the `calibration-rs` benchmark suite.

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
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
}

/// Arguments for the `solver` subcommand.
#[derive(Parser)]
struct SolverArgs {
    #[command(subcommand)]
    command: SolverCommand,
}

/// `solver` subcommands.
#[derive(Subcommand)]
enum SolverCommand {
    /// Run a scene preset and print a Markdown summary.
    Run(SolverRunArgs),
    /// Compare two reports from `solver run` (b against the baseline a).
    Compare(SolverCompareArgs),
}

/// Arguments for `solver run`.
#[derive(Parser)]
struct SolverRunArgs {
    /// Scene preset.
    #[arg(long, value_enum, default_value = "quick")]
    preset: Preset,
    /// Timed repeats per scene (after one warm-up run).
    #[arg(long, default_value_t = vision_calibration_bench::solver::DEFAULT_REPEATS)]
    repeats: usize,
    /// Only run these problem types (repeat or comma-separate), e.g.
    /// `planar_intrinsics,rig_extrinsics`.
    #[arg(long, value_enum, value_delimiter = ',')]
    only: Vec<Problem>,
    /// Write the JSON report here.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Write the Markdown report here (it is always printed to stdout).
    #[arg(long)]
    md: Option<PathBuf>,
    /// Solver backend for every scene: `tiny_solver` or `factrs`.
    #[arg(long, default_value = "tiny_solver", value_parser = parse_backend)]
    backend: SolverBackend,
}

/// Parse a solver backend from its serde spelling.
fn parse_backend(s: &str) -> Result<SolverBackend> {
    serde_json::from_value(serde_json::Value::String(s.to_owned()))
        .map_err(|_| anyhow::anyhow!("unknown backend `{s}`; expected `tiny_solver` or `factrs`"))
}

/// Arguments for `solver compare`.
#[derive(Parser)]
struct SolverCompareArgs {
    /// Baseline report (JSON).
    a: PathBuf,
    /// Report to judge against the baseline (JSON).
    b: PathBuf,
}

/// Arguments for the `run` subcommand.
#[derive(Parser)]
struct RunArgs {
    /// Dataset id to run.
    #[arg(long)]
    dataset: String,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
    /// Optional path to write full per-feature residuals. The default record
    /// printed to stdout stays compact.
    #[arg(long)]
    residuals_out: Option<PathBuf>,
    /// Solver backend for every non-linear stage: `tiny_solver` or `factrs`
    /// (default: the entry's, else tiny-solver).
    #[arg(long, value_parser = parse_backend)]
    backend: Option<SolverBackend>,
}

/// Arguments for the `accept` subcommand.
#[derive(Parser)]
struct AcceptArgs {
    /// Registry JSON path(s). May be repeated. Defaults to the crate's
    /// `registry/private.json`. The public datasets are gated by
    /// `suite check` instead.
    #[arg(long)]
    registry: Vec<PathBuf>,
    /// Only evaluate these dataset ids (repeat or comma-separate).
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Directory of committed regression baselines. Defaults to the
    /// crate's `baselines/`.
    #[arg(long)]
    baselines: Option<PathBuf>,
    /// Freeze new baselines from this run's passing entries (overwrites;
    /// skips the drift comparison — refreezing is the reviewed way to
    /// accept a changed fit).
    #[arg(long)]
    freeze_baselines: bool,
    /// Relative tolerance for regression drift vs the baseline (applied
    /// to overall mean/RMS and every per-camera mean).
    #[arg(long, default_value_t = 0.05)]
    regression_tol: f64,
    /// Solver backend for every entry: `tiny_solver` or `factrs`.
    #[arg(long, value_parser = parse_backend)]
    backend: Option<SolverBackend>,
}

/// Arguments for the `basin` subcommand.
#[derive(Parser)]
struct BasinArgs {
    /// Registry JSON path(s). May be repeated. Defaults to the crate's
    /// `registry/private.json`.
    #[arg(long)]
    registry: Vec<PathBuf>,
    /// Only sweep these Scheimpflug planar dataset ids (repeat or
    /// comma-separate). Defaults to every registered entry.
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Optional path to also write the markdown report to (in addition to
    /// stdout).
    #[arg(long)]
    out: Option<PathBuf>,
}

/// Arguments for the `report` subcommand.
#[derive(Parser)]
struct ReportArgs {
    /// Path to a BenchRecord JSON file produced by `run`.
    record: Option<String>,
}

/// Arguments for the `suite` subcommand.
#[derive(Parser)]
struct SuiteArgs {
    #[command(subcommand)]
    command: SuiteCommand,
    /// The suite manifest.
    #[arg(long, global = true, default_value = "regression/suite.toml")]
    suite: PathBuf,
    /// Only these entry ids (repeat or comma-separate).
    #[arg(long, global = true, value_delimiter = ',')]
    only: Vec<String>,
}

/// `suite` subcommands.
#[derive(Subcommand)]
enum SuiteCommand {
    /// Verify each entry's checksum, calibrate it and compare the result
    /// with its reference. Exits non-zero when any entry fails.
    Check {
        /// Compare only the estimated parameters, each within this many of
        /// the reference's standard deviations, instead of every value
        /// within the entry's tolerance.
        #[arg(long)]
        sigma: Option<f64>,
        /// Solver backend for every stage: `tiny_solver` or `factrs`
        /// (default: the entry's config). Another backend's results differ
        /// in their last digits, so pair it with `--sigma`.
        #[arg(long, value_parser = parse_backend)]
        backend: Option<SolverBackend>,
    },
    /// Calibrate each entry and store the result as its new reference.
    Bless,
    /// Compare other libraries' stored results (`results/<id>/<tool>.json`)
    /// with the references, as a Markdown table: differences in units of
    /// the reference's σ, the two libraries' σ, reprojection error and, for
    /// synthetic entries, the error against the truth.
    Compare,
    /// Write each entry's observations, and refresh `SHA256SUMS`: detection
    /// on the images its dataset manifest names (needs `--features
    /// tier-b`), or a synthetic entry's benchmark scene and its truth.
    Freeze {
        /// Detection cache directory.
        #[arg(long, default_value = "target/suite-detections")]
        cache: PathBuf,
        /// Read each entry's images from its directory in this `suite
        /// fetch` cache, after verifying them, instead of from its dataset
        /// manifest's directory. Freezes the entries `suite fetch`
        /// downloads (those of `--only`, which must all be such entries).
        #[arg(long)]
        images: Option<PathBuf>,
    },
    /// Download each image entry's files from their publisher into
    /// `<images>/<id>/` and verify them against `fetch/<id>.sha256`
    /// (needs `--features tier-b`). Files already there and verified are
    /// kept; entries that need a manual download print their source.
    Fetch {
        /// Image cache directory.
        #[arg(long, default_value = DEFAULT_SUITE_IMAGES)]
        images: PathBuf,
    },
    /// Write the data of the project's performance page: each synthetic
    /// entry against its truth, each real entry's fit, quality verdict and
    /// held-out board measurement, a Monte-Carlo check of the stated σ, and
    /// the calibration time per entry and solver backend. Run it with a
    /// release build on a quiet machine:
    ///
    /// `calib-bench suite pages-perf --out .github/pages/performance/data.json
    /// --images target/suite-images --overlay opencv_stereo:0:left01.jpg,right01.jpg`
    PagesPerf {
        /// The page's `data.json`; overlay images go to `img/` next to it.
        #[arg(long)]
        out: PathBuf,
        /// Timed calibrations per entry and backend; the page shows the
        /// median.
        #[arg(long, default_value_t = 5)]
        repeats: usize,
        /// Monte-Carlo replicates per synthetic entry (0 leaves the
        /// uncertainty section out).
        #[arg(long, default_value_t = 40)]
        replicates: usize,
        /// Solver backends to time; the first produces every other number.
        #[arg(long, value_delimiter = ',', value_parser = parse_backend,
              default_value = "tiny_solver,factrs")]
        backends: Vec<SolverBackend>,
        /// The `suite fetch` image cache the overlay images are read from.
        #[arg(long)]
        images: Option<PathBuf>,
        /// A view drawn over its images: `<entry>:<view>:<file>[,<file>…]`,
        /// one file per camera, from the entry's directory under `--images`.
        /// Only entries whose licence allows redistribution.
        #[arg(long)]
        overlay: Vec<vision_calibration_bench::suite::pages::OverlaySpec>,
    },
}

/// Where `suite fetch` puts the images, relative to the working directory.
const DEFAULT_SUITE_IMAGES: &str = "target/suite-images";

/// Arguments for diagnostic commands.
#[derive(Parser)]
struct DiagnoseArgs {
    #[command(subcommand)]
    command: DiagnoseCommand,
}

/// Diagnostic command variants.
#[derive(Subcommand)]
enum DiagnoseCommand {
    /// Run fixed hand-eye configuration sweeps.
    Handeye(DiagnoseHandeyeArgs),
    /// Diagnose per-camera Scheimpflug intrinsic floors.
    Intrinsics(DiagnoseIntrinsicsArgs),
    /// Decompose what limits reprojection error: smooth-fit scatter and
    /// the calibrated residual's repeatable parts.
    Floor(DiagnoseFloorArgs),
    /// Profile detector and extractor stages without running calibration.
    Stages(DiagnoseStagesArgs),
    /// Compare corner localizers on chess-corner datasets by held-out
    /// views, robot-predicted views, rig consistency and split-half
    /// scatter.
    Localizer(DiagnoseLocalizerArgs),
    /// The localizers on rendered chessboards with truth, over square
    /// size, blur and tilt (supporting evidence for `diagnose localizer`).
    LocalizerSynthetic(DiagnoseLocalizerSyntheticArgs),
    /// Detection time per localizer: uncached detection of each dataset's
    /// first camera.
    LocalizerTiming(DiagnoseLocalizerTimingArgs),
}

/// Arguments for `diagnose localizer-timing`.
#[derive(Parser)]
struct DiagnoseLocalizerTimingArgs {
    /// Dataset ids.
    #[arg(long = "dataset", required = true, num_args = 1.., value_delimiter = ',')]
    dataset_ids: Vec<String>,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
    /// Localizers, as for `diagnose localizer`.
    #[arg(long, value_delimiter = ',')]
    variants: Vec<String>,
    /// Images timed per localizer and round.
    #[arg(long, default_value_t = 8)]
    images: usize,
    /// Interleaved rounds; the lowest round median counts.
    #[arg(long, default_value_t = 2)]
    rounds: usize,
}

/// Arguments for `diagnose localizer-synthetic`.
#[derive(Parser)]
struct DiagnoseLocalizerSyntheticArgs {
    /// Localizers, as for `diagnose localizer`.
    #[arg(long, value_delimiter = ',')]
    variants: Vec<String>,
    /// Directory the rendered images are written to.
    #[arg(long, default_value = "target/localizer-synthetic")]
    dir: PathBuf,
    /// Write the JSON report here.
    #[arg(long)]
    out: Option<PathBuf>,
}

/// Arguments for `diagnose localizer`.
#[derive(Parser)]
struct DiagnoseLocalizerArgs {
    /// Dataset ids (chessboard, ChArUco or PuzzleBoard targets).
    #[arg(long = "dataset", required = true, num_args = 1.., value_delimiter = ',')]
    dataset_ids: Vec<String>,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
    /// Localizers (comma-separated): chess, radon, saddle, saddle:r<N>,
    /// locator, locator:keep. The first is the summaries' reference.
    /// Default: chess, radon, saddle:r2, saddle:r3, saddle:r4, locator,
    /// locator:keep.
    #[arg(long, value_delimiter = ',')]
    variants: Vec<String>,
    /// Folds of the held-out test.
    #[arg(long, default_value_t = 5)]
    folds: usize,
    /// Random split-half pairs.
    #[arg(long, default_value_t = 10)]
    splits: usize,
    /// Seed of the split-half draws.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Skip the comparison on the corners every localizer found.
    #[arg(long)]
    no_common: bool,
    /// Skip the blur pass (one more ChESS detection with blur measured).
    #[arg(long)]
    no_blur: bool,
    /// Write the JSON report here.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Write the Markdown report here (it is always printed to stdout).
    #[arg(long)]
    md: Option<PathBuf>,
}

/// Arguments for `diagnose handeye`.
#[derive(Parser)]
struct DiagnoseHandeyeArgs {
    /// Dataset id to diagnose.
    #[arg(long)]
    dataset: String,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
}

/// Arguments for `diagnose intrinsics`.
#[derive(Parser)]
struct DiagnoseIntrinsicsArgs {
    /// Dataset id to diagnose.
    #[arg(long)]
    dataset: String,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
    /// Optional path to write the full JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

/// Arguments for `diagnose floor`.
#[derive(Parser)]
struct DiagnoseFloorArgs {
    /// Planar-intrinsics dataset ids; cameras observing the same physical
    /// board are analysed together.
    #[arg(long = "dataset", required = true, num_args = 1..)]
    datasets_ids: Vec<String>,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
    /// Optional path to write the JSON report.
    #[arg(long)]
    out: Option<PathBuf>,
}

/// Arguments for `diagnose stages`.
#[derive(Parser)]
struct DiagnoseStagesArgs {
    /// Dataset id to diagnose.
    #[arg(long)]
    dataset: String,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
    /// Limit profiled images per camera.
    #[arg(long)]
    max_images: Option<usize>,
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

/// Outcome of one acceptance entry, for the summary table.
enum AcceptOutcome {
    Pass { worst_mean_px: f64 },
    Fail { reason: String },
    Unavailable,
    NoGate,
}

/// Default committed-baseline directory: `<crate>/baselines`.
fn default_baselines_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("baselines")
}

/// After a gate PASS: freeze a new baseline (`--freeze-baselines`) or
/// compare against the committed one; drift beyond `--regression-tol`
/// converts the outcome into a FAIL. A missing baseline is reported
/// loudly but does not fail (freezing is the explicit, reviewed act).
fn apply_baseline_policy(
    args: &AcceptArgs,
    baselines_dir: &Path,
    entry: &BenchEntry,
    record: &BenchRecord,
    outcome: AcceptOutcome,
) -> AcceptOutcome {
    use vision_calibration_bench::baseline::{
        BaselineFit, compare_to_baseline, load_baseline, save_baseline,
    };
    if args.freeze_baselines {
        let baseline = BaselineFit::new(
            &entry.id,
            &record.ident.git_sha,
            &record.ident.timestamp_rfc3339,
            &record.fit,
        );
        return match save_baseline(baselines_dir, &baseline) {
            Ok(path) => {
                println!("FROZE        {} → {}", entry.id, path.display());
                outcome
            }
            Err(e) => AcceptOutcome::Fail {
                reason: format!("baseline freeze failed: {e:#}"),
            },
        };
    }
    match load_baseline(baselines_dir, &entry.id) {
        Ok(Some(baseline)) => {
            let regressions = compare_to_baseline(&record.fit, &baseline, args.regression_tol);
            if regressions.is_empty() {
                outcome
            } else {
                AcceptOutcome::Fail {
                    reason: format!(
                        "regression vs baseline (frozen at {}): {}",
                        baseline.git_sha,
                        regressions.join("; ")
                    ),
                }
            }
        }
        Ok(None) => {
            println!(
                "NO-BASELINE  {} (pin one with `accept --freeze-baselines`)",
                entry.id
            );
            outcome
        }
        Err(e) => AcceptOutcome::Fail {
            reason: format!("baseline load failed: {e:#}"),
        },
    }
}

fn cmd_accept(args: &AcceptArgs) -> Result<()> {
    let baselines_dir = args.baselines.clone().unwrap_or_else(default_baselines_dir);
    let registries = if args.registry.is_empty() {
        default_registries()
    } else {
        args.registry.clone()
    };
    anyhow::ensure!(
        !registries.is_empty(),
        "no registry: pass --registry (the public datasets are checked by `calib-bench suite check`)"
    );

    let mut entries: Vec<BenchEntry> = Vec::new();
    for path in &registries {
        let registry =
            load_registry(path).with_context(|| format!("load registry {}", path.display()))?;
        println!(
            "registry {}: {} dataset(s)",
            path.display(),
            registry.datasets.len()
        );
        entries.extend(registry.datasets);
    }
    if !args.only.is_empty() {
        let known: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
        for id in &args.only {
            anyhow::ensure!(
                known.contains(&id.as_str()),
                "--only id `{id}` is not a registered dataset (known: {})",
                known.join(", ")
            );
        }
        entries.retain(|e| args.only.iter().any(|id| id == &e.id));
    }
    anyhow::ensure!(!entries.is_empty(), "no datasets selected for acceptance");
    if args.backend.is_some() {
        for entry in &mut entries {
            entry.solver_backend = args.backend;
        }
    }

    let mut outcomes: Vec<(String, AcceptOutcome)> = Vec::new();
    for entry in &entries {
        let resolved = resolve_entry_data_root(entry.clone());
        // Availability first: a registered-but-absent dataset is UNAVAILABLE
        // regardless of whether it carries a gate (never a silent pass).
        if !resolved.data_root.is_dir() {
            println!(
                "UNAVAILABLE  {} ({} not on disk — skipped, not passed)",
                entry.id,
                resolved.data_root.display()
            );
            outcomes.push((entry.id.clone(), AcceptOutcome::Unavailable));
            continue;
        }
        let Some(gate) = entry.accept else {
            println!(
                "NO-GATE      {} (no `accept` gate — not in the acceptance set)",
                entry.id
            );
            outcomes.push((entry.id.clone(), AcceptOutcome::NoGate));
            continue;
        };
        println!("RUNNING      {} (seeded official route)", entry.id);
        let outcome = match run_dataset_record(entry) {
            Ok(record) => {
                let mut outcome = evaluate_accept_gate(&entry.id, &record, gate);
                // Regression baselines: gate first, then drift.
                if matches!(outcome, AcceptOutcome::Pass { .. }) {
                    outcome = apply_baseline_policy(args, &baselines_dir, entry, &record, outcome);
                }
                outcome
            }
            Err(e) => AcceptOutcome::Fail {
                reason: format!("run error: {e:#}"),
            },
        };
        match &outcome {
            AcceptOutcome::Pass { worst_mean_px } => println!(
                "PASS         {} (worst per-cam mean {:.4} px ≤ {} px)",
                entry.id, worst_mean_px, gate.max_per_cam_mean_px
            ),
            AcceptOutcome::Fail { reason } => println!("FAIL         {} — {reason}", entry.id),
            _ => unreachable!(),
        }
        outcomes.push((entry.id.clone(), outcome));
    }

    let failed: Vec<&str> = outcomes
        .iter()
        .filter_map(|(id, o)| matches!(o, AcceptOutcome::Fail { .. }).then_some(id.as_str()))
        .collect();
    let passed = outcomes
        .iter()
        .filter(|(_, o)| matches!(o, AcceptOutcome::Pass { .. }))
        .count();
    let unavailable = outcomes
        .iter()
        .filter(|(_, o)| matches!(o, AcceptOutcome::Unavailable))
        .count();
    let nogate = outcomes
        .iter()
        .filter(|(_, o)| matches!(o, AcceptOutcome::NoGate))
        .count();
    println!(
        "\nacceptance summary: {passed} passed, {} failed, {unavailable} unavailable, {nogate} ungated",
        failed.len()
    );
    anyhow::ensure!(
        failed.is_empty(),
        "acceptance FAILED for: {}",
        failed.join(", ")
    );
    Ok(())
}

/// Load, filter (`--only`), and filesystem-resolve the Scheimpflug planar
/// entries the `basin` subcommand sweeps. Mirrors `cmd_accept`'s registry
/// loading + `--only` handling.
fn load_basin_entries(args: &BasinArgs) -> Result<Vec<BenchEntry>> {
    let registries = if args.registry.is_empty() {
        default_registries()
    } else {
        args.registry.clone()
    };
    anyhow::ensure!(
        !registries.is_empty(),
        "no registry: pass --registry (the public datasets are checked by `calib-bench suite check`)"
    );

    let mut entries: Vec<BenchEntry> = Vec::new();
    for path in &registries {
        let registry =
            load_registry(path).with_context(|| format!("load registry {}", path.display()))?;
        entries.extend(registry.datasets);
    }
    entries.retain(BenchEntry::is_scheimpflug_planar);
    anyhow::ensure!(
        !entries.is_empty(),
        "no Scheimpflug planar datasets registered in {}",
        registries
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );

    if !args.only.is_empty() {
        let known: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
        for id in &args.only {
            anyhow::ensure!(
                known.contains(&id.as_str()),
                "--only id `{id}` is not a registered Scheimpflug planar dataset (known: {})",
                known.join(", ")
            );
        }
        entries.retain(|e| args.only.iter().any(|id| id == &e.id));
    }
    anyhow::ensure!(
        !entries.is_empty(),
        "no Scheimpflug planar datasets selected for the basin study"
    );

    Ok(entries.into_iter().map(resolve_entry_data_root).collect())
}

fn cmd_basin(args: &BasinArgs) -> Result<()> {
    let entries = load_basin_entries(args)?;
    let report = run_basin_study(&entries)?;
    // `report` already ends with a newline (the last `writeln!` in the
    // renderer); `print!` keeps stdout byte-identical to the `--out` file.
    print!("{report}");
    if let Some(path) = &args.out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        std::fs::write(path, &report)
            .with_context(|| format!("write basin report {}", path.display()))?;
    }
    Ok(())
}

#[cfg(feature = "tier-b")]
fn run_basin_study(entries: &[BenchEntry]) -> Result<String> {
    vision_calibration_bench::basin::run_basin_study(entries)
}

#[cfg(not(feature = "tier-b"))]
fn run_basin_study(_entries: &[BenchEntry]) -> Result<String> {
    anyhow::bail!("basin requires --features tier-b")
}

/// Evaluate the hard per-camera gate and the quality report over a produced
/// record. Quality warnings are printed; a failing quality verdict fails the
/// entry.
fn evaluate_accept_gate(
    id: &str,
    record: &BenchRecord,
    gate: vision_calibration_bench::registry::AcceptGate,
) -> AcceptOutcome {
    if record.fit.per_camera.is_empty() {
        return AcceptOutcome::Fail {
            reason: "record has no per-camera fit stats (nothing to gate on)".into(),
        };
    }
    let mut worst = f64::NEG_INFINITY;
    for (i, stats) in record.fit.per_camera.iter().enumerate() {
        if !stats.mean.is_finite() || stats.mean > gate.max_per_cam_mean_px {
            return AcceptOutcome::Fail {
                reason: format!(
                    "camera {i} mean reprojection {} px exceeds gate {} px",
                    stats.mean, gate.max_per_cam_mean_px
                ),
            };
        }
        worst = worst.max(stats.mean);
    }
    let Some(quality) = &record.quality else {
        return AcceptOutcome::Fail {
            reason: "record has no quality report".into(),
        };
    };
    let describe = |check: &QualityCheck| {
        let camera = check
            .camera
            .map(|c| format!(" camera {c}"))
            .unwrap_or_default();
        format!("{:?}{camera}: {}", check.kind, check.message)
    };
    for check in quality
        .checks
        .iter()
        .filter(|c| c.status == CheckStatus::Warn)
    {
        println!("WARN         {id} — {}", describe(check));
    }
    if quality.verdict == Verdict::Fail {
        let failures: Vec<String> = quality
            .checks
            .iter()
            .filter(|c| c.status == CheckStatus::Fail)
            .map(describe)
            .collect();
        return AcceptOutcome::Fail {
            reason: format!("quality report fails: {}", failures.join("; ")),
        };
    }
    AcceptOutcome::Pass {
        worst_mean_px: worst,
    }
}

fn cmd_run(args: &RunArgs) -> Result<()> {
    let mut entry = args.datasets.find(&args.dataset)?;
    if args.backend.is_some() {
        entry.solver_backend = args.backend;
    }
    let record = run_dataset_record(&entry)?;

    if let Some(path) = &args.residuals_out {
        let sidecar = record
            .residual_sidecar
            .as_ref()
            .context("run did not produce a residual sidecar")?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        std::fs::write(path, serde_json::to_string_pretty(sidecar)?)
            .with_context(|| format!("write residual sidecar {}", path.display()))?;
    }

    println!("{}", serde_json::to_string_pretty(&record)?);
    Ok(())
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

fn cmd_report(args: &ReportArgs) -> Result<()> {
    let record = read_record(args.record.as_deref())?;
    println!("{}", render_markdown_report(&record));
    Ok(())
}

fn read_record(path: Option<&str>) -> Result<BenchRecord> {
    let mut text = String::new();
    match path {
        Some(path) => {
            text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        }
        None => {
            std::io::stdin()
                .read_to_string(&mut text)
                .context("read BenchRecord JSON from stdin")?;
        }
    }
    serde_json::from_str(&text).context("parse BenchRecord JSON")
}

fn render_markdown_report(record: &BenchRecord) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Benchmark Report: {}\n\n",
        record.ident.dataset_id
    ));
    out.push_str(&format!(
        "- problem: `{}`\n- converged: `{}`\n- reported mean reprojection: {:.5} px\n",
        record.ident.problem, record.convergence.converged, record.fit.reported_mean_reproj_px
    ));
    out.push_str(&format!(
        "- timing: init={} ms, optimize={} ms, detection={} ms, total={} ms\n",
        record.timing.init_ms,
        record.timing.optimize_ms,
        record.timing.detection_ms,
        record.timing.total_ms
    ));

    if let Some(report) = &record.reproj_report {
        out.push_str("\n## Reprojection Levels\n\n");
        out.push_str("| level | mean | rms | p95 | max | count |\n");
        out.push_str("|---|---:|---:|---:|---:|---:|\n");
        for level in &report.levels {
            out.push_str(&format!(
                "| {:?} | {:.5} | {:.5} | {:.5} | {:.5} | {} |\n",
                level.level,
                level.overall.mean,
                level.overall.rms,
                level.overall.p95,
                level.overall.max,
                level.overall.count
            ));
        }
        if !report.gaps.is_empty() {
            out.push_str("\n## Level Gaps\n\n");
            out.push_str("| from | to | delta px | ratio prev | ratio floor |\n");
            out.push_str("|---|---|---:|---:|---:|\n");
            for gap in &report.gaps {
                out.push_str(&format!(
                    "| {:?} | {:?} | {:.5} | {} | {} |\n",
                    gap.from,
                    gap.to,
                    gap.mean_delta_px,
                    fmt_opt(gap.ratio_to_previous),
                    fmt_opt(gap.ratio_to_intrinsic)
                ));
            }
        }
    }

    if let Some(detection) = &record.detection {
        out.push_str("\n## Detection\n\n");
        out.push_str("| camera | used / total | features | coverage |\n");
        out.push_str("|---|---:|---:|---:|\n");
        for stat in &detection.per_camera {
            out.push_str(&format!(
                "| {} | {} / {} | {} / {} | {:.2}% |\n",
                stat.camera_id,
                stat.images_used,
                stat.images_total,
                stat.features_detected,
                stat.features_expected,
                stat.coverage_pct
            ));
        }
    }

    if let Some(laser) = &record.laser {
        out.push_str("\n## Laser Extraction\n\n");
        out.push_str(&format!(
            "- total points: {}\n- images used: {}\n- extraction: {} ms\n\n",
            laser.total_points, laser.total_images_used, laser.extract_ms
        ));
        out.push_str("| camera | used / total | points | extract ms |\n");
        out.push_str("|---|---:|---:|---:|\n");
        for stat in &laser.per_camera {
            out.push_str(&format!(
                "| {} | {} / {} | {} | {} |\n",
                stat.camera_id,
                stat.images_used,
                stat.images_total,
                stat.points_extracted,
                stat.extract_ms
            ));
        }
    }

    if let Some(robot) = &record.robot_corrections {
        out.push_str("\n## Robot Pose Corrections\n\n");
        out.push_str("| count | mean rot | max rot | mean trans | max trans | prior flag |\n");
        out.push_str("|---:|---:|---:|---:|---:|---|\n");
        let flag = if robot.exceeds_prior {
            "exceeds prior"
        } else {
            "within prior"
        };
        out.push_str(&format!(
            "| {} | {:.3} deg | {:.3} deg | {:.3} mm | {:.3} mm | {} |\n",
            robot.count,
            robot.mean_rot_deg,
            robot.max_rot_deg,
            robot.mean_trans_mm,
            robot.max_trans_mm,
            flag
        ));
    }

    out
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "-".to_string())
}

fn cmd_diagnose(args: &DiagnoseArgs) -> Result<()> {
    match &args.command {
        DiagnoseCommand::Handeye(args) => cmd_diagnose_handeye(args),
        DiagnoseCommand::Intrinsics(args) => cmd_diagnose_intrinsics(args),
        DiagnoseCommand::Floor(args) => cmd_diagnose_floor(args),
        DiagnoseCommand::Stages(args) => cmd_diagnose_stages(args),
        DiagnoseCommand::Localizer(args) => cmd_diagnose_localizer(args),
        DiagnoseCommand::LocalizerSynthetic(args) => cmd_diagnose_localizer_synthetic(args),
        DiagnoseCommand::LocalizerTiming(args) => cmd_diagnose_localizer_timing(args),
    }
}

#[cfg(feature = "tier-b")]
fn cmd_diagnose_localizer(args: &DiagnoseLocalizerArgs) -> Result<()> {
    use vision_calibration_bench::localizer::{self, StudyOptions, eval::EvalOptions};

    let variants = parse_variants(&args.variants)?;
    let opts = StudyOptions {
        variants,
        eval: EvalOptions {
            folds: args.folds,
            splits: args.splits,
            seed: args.seed,
        },
        common: !args.no_common,
        blur: !args.no_blur,
    };
    let mut studies = Vec::new();
    for id in &args.dataset_ids {
        let entry = args.datasets.find(id)?;
        let study =
            localizer::study_entry(&entry, &opts).with_context(|| format!("entry `{id}`"))?;
        studies.push(study);
        // Written after every entry, so a long run keeps what it measured.
        if let Some(path) = &args.out {
            std::fs::write(path, serde_json::to_string_pretty(&studies)?)
                .with_context(|| format!("write {}", path.display()))?;
        }
    }
    let md = localizer::report::markdown(&studies);
    if let Some(path) = &args.md {
        std::fs::write(path, &md).with_context(|| format!("write {}", path.display()))?;
    }
    println!("{md}");
    Ok(())
}

#[cfg(feature = "tier-b")]
fn parse_variants(names: &[String]) -> Result<Vec<vision_calibration_bench::localizer::Variant>> {
    use vision_calibration_bench::localizer::Variant;
    if names.is_empty() {
        return Ok(Variant::default_set());
    }
    names.iter().map(|v| v.parse()).collect()
}

#[cfg(feature = "tier-b")]
fn cmd_diagnose_localizer_synthetic(args: &DiagnoseLocalizerSyntheticArgs) -> Result<()> {
    use vision_calibration_bench::localizer::synth;
    let cells = synth::sweep(&parse_variants(&args.variants)?, &args.dir)?;
    if let Some(path) = &args.out {
        std::fs::write(path, serde_json::to_string_pretty(&cells)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    println!("{}", synth::markdown(&cells));
    Ok(())
}

#[cfg(feature = "tier-b")]
fn cmd_diagnose_localizer_timing(args: &DiagnoseLocalizerTimingArgs) -> Result<()> {
    use vision_calibration_bench::localizer::timing;
    let variants = parse_variants(&args.variants)?;
    println!("| dataset | localizer | images | median ms/image |\n|---|---|---|---|");
    for id in &args.dataset_ids {
        let entry = args.datasets.find(id)?;
        for t in timing::time_entry(&entry, &variants, args.images, args.rounds)? {
            println!(
                "| {} | {} | {} | {:.0} |",
                t.id, t.variant, t.images, t.median_ms
            );
        }
    }
    Ok(())
}

#[cfg(not(feature = "tier-b"))]
fn cmd_diagnose_localizer_timing(_args: &DiagnoseLocalizerTimingArgs) -> Result<()> {
    anyhow::bail!("diagnose localizer-timing requires --features tier-b")
}

#[cfg(not(feature = "tier-b"))]
fn cmd_diagnose_localizer_synthetic(_args: &DiagnoseLocalizerSyntheticArgs) -> Result<()> {
    anyhow::bail!("diagnose localizer-synthetic requires --features tier-b")
}

#[cfg(not(feature = "tier-b"))]
fn cmd_diagnose_localizer(_args: &DiagnoseLocalizerArgs) -> Result<()> {
    anyhow::bail!("diagnose localizer requires --features tier-b")
}

#[cfg(feature = "tier-b")]
fn cmd_diagnose_floor(args: &DiagnoseFloorArgs) -> Result<()> {
    use vision_calibration_bench::floor;

    let mut cameras = Vec::with_capacity(args.datasets_ids.len());
    for id in &args.datasets_ids {
        let entry = args.datasets.find(id)?;
        cameras.push(floor::measure_entry(&entry)?);
    }
    let report = floor::analyze(&cameras)?;
    if let Some(path) = &args.out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    println!("{}", floor::render_table(&report));
    Ok(())
}

#[cfg(not(feature = "tier-b"))]
fn cmd_diagnose_floor(_args: &DiagnoseFloorArgs) -> Result<()> {
    anyhow::bail!("diagnose floor requires --features tier-b")
}

fn cmd_diagnose_intrinsics(args: &DiagnoseIntrinsicsArgs) -> Result<()> {
    let entry = args.datasets.find(&args.dataset)?;
    let report = diagnose_intrinsics(&entry)?;
    if let Some(path) = &args.json_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    println!("{}", render_intrinsics_diagnose_report(&report));
    Ok(())
}

#[cfg(feature = "tier-b")]
fn diagnose_intrinsics(
    entry: &BenchEntry,
) -> Result<vision_calibration_bench::run::tier_b::IntrinsicsDiagnoseReport> {
    vision_calibration_bench::run::tier_b::diagnose_intrinsics(entry)
}

#[cfg(not(feature = "tier-b"))]
fn diagnose_intrinsics(_entry: &BenchEntry) -> Result<serde_json::Value> {
    anyhow::bail!("diagnose intrinsics requires --features tier-b")
}

#[cfg(feature = "tier-b")]
fn render_intrinsics_diagnose_report(
    report: &vision_calibration_bench::run::tier_b::IntrinsicsDiagnoseReport,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Intrinsics Diagnostic: {}\n\n",
        report.dataset_id
    ));
    out.push_str(
        "> Informational: this grades the *from-scratch* multistart floor \
         (experimental). The acceptance gate is the seeded \
         official route: `calib-bench accept`.\n\n",
    );
    out.push_str(&format!(
        "- gate: raw all-corner mean < {:.3} px\n- ChESS threshold: {}\n- pass: `{}`\n\n",
        report.gate_px,
        report
            .chess_threshold_abs
            .map(|v| format!("absolute {v:.1}"))
            .unwrap_or_else(|| "registry/default".to_string()),
        report.pass
    ));
    out.push_str("| camera | size | used | mean | rms | median | p95 | p99 | max | <=0.4 | <=1 | >2 | >5 | fx | fy | cx | cy | k1 | k2 | k3 | p1 | p2 | tau_x | tau_y | seed |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for camera in &report.cameras {
        let case = &camera.gate_case;
        let s = &case.stats;
        let p = &case.params;
        out.push_str(&format!(
            "| {} | {}x{} | {}/{} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {} | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | f{:.0},tx{:.2},ty{:.2} |\n",
            camera.camera_id,
            camera.image_size[0],
            camera.image_size[1],
            camera.images_used,
            camera.images_total,
            s.mean,
            s.rms,
            s.median,
            s.p95,
            s.p99,
            s.max,
            s.count_le_0_4,
            s.count_le_1,
            s.count_gt_2,
            s.count_gt_5,
            p.fx,
            p.fy,
            p.cx,
            p.cy,
            p.k1,
            p.k2,
            p.k3,
            p.p1,
            p.p2,
            p.tau_x,
            p.tau_y,
            case.seed.focal_px,
            case.seed.tau_x,
            case.seed.tau_y
        ));
    }

    let diagnostic_count: usize = report
        .cameras
        .iter()
        .map(|camera| camera.diagnostic_cases.len())
        .sum();
    if diagnostic_count > 0 {
        out.push_str("\n## Diagnostic Variants\n\n");
        out.push_str("| camera | case | mean | p95 | max | cx | cy | k3 | p1 | p2 | tau_x | tau_y | note |\n");
        out.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
        for camera in &report.cameras {
            for case in &camera.diagnostic_cases {
                let s = &case.stats;
                let p = &case.params;
                out.push_str(&format!(
                    "| {} | {} | {:.5} | {:.5} | {:.5} | {:.2} | {:.2} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {} |\n",
                    camera.camera_id,
                    case.case,
                    s.mean,
                    s.p95,
                    s.max,
                    p.cx,
                    p.cy,
                    p.k3,
                    p.p1,
                    p.p2,
                    p.tau_x,
                    p.tau_y,
                    case.note.as_deref().unwrap_or("")
                ));
            }
        }
    }

    out.push_str("\n## Worst Poses\n\n");
    out.push_str("| camera | pose | mean | p95 | max | count |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|\n");
    for camera in &report.cameras {
        if let Some(pose) = camera
            .per_pose
            .iter()
            .max_by(|a, b| a.stats.mean.total_cmp(&b.stats.mean))
        {
            out.push_str(&format!(
                "| {} | {} | {:.5} | {:.5} | {:.5} | {} |\n",
                camera.camera_id,
                pose.pose,
                pose.stats.mean,
                pose.stats.p95,
                pose.stats.max,
                pose.stats.count
            ));
        }
    }
    out
}

#[cfg(not(feature = "tier-b"))]
fn render_intrinsics_diagnose_report(report: &serde_json::Value) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".to_string())
}

fn cmd_diagnose_stages(args: &DiagnoseStagesArgs) -> Result<()> {
    let entry = args.datasets.find(&args.dataset)?;
    let profile = profile_dataset_stages(&entry, args.max_images)?;
    println!("{}", serde_json::to_string_pretty(&profile)?);
    Ok(())
}

#[cfg(feature = "tier-b")]
fn profile_dataset_stages(
    entry: &BenchEntry,
    max_images: Option<usize>,
) -> Result<vision_calibration_bench::run::tier_b::DatasetStageProfile> {
    vision_calibration_bench::run::tier_b::profile_dataset_stages(entry, max_images)
}

#[cfg(not(feature = "tier-b"))]
fn profile_dataset_stages(
    _entry: &BenchEntry,
    _max_images: Option<usize>,
) -> Result<serde_json::Value> {
    anyhow::bail!("diagnose stages requires --features tier-b")
}

fn cmd_diagnose_handeye(args: &DiagnoseHandeyeArgs) -> Result<()> {
    let entry = args.datasets.find(&args.dataset)?;
    anyhow::ensure!(
        matches!(
            entry.problem,
            ProblemKind::SingleCamHandeye | ProblemKind::RigHandeye
        ),
        "diagnose handeye supports single_cam_handeye and rig_handeye datasets"
    );

    let cases = handeye_cases(&entry);
    println!("# Hand-Eye Diagnostic: {}\n", entry.id);
    println!(
        "| case | status | intrinsic mean | hand-eye mean | ratio | robot trans mean/max | robot rot mean/max | note |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---|");
    for (name, case_entry) in cases {
        match run_dataset_record(&case_entry) {
            Ok(record) => {
                let (floor, constrained) = handeye_level_means(&record);
                let robot_trans = record
                    .robot_corrections
                    .as_ref()
                    .map(|r| {
                        let flag = if r.exceeds_prior { " !" } else { "" };
                        format!("{:.3}/{:.3} mm{}", r.mean_trans_mm, r.max_trans_mm, flag)
                    })
                    .unwrap_or_else(|| "-".to_string());
                let robot_rot = record
                    .robot_corrections
                    .as_ref()
                    .map(|r| {
                        let flag = if r.exceeds_prior { " !" } else { "" };
                        format!("{:.3}/{:.3} deg{}", r.mean_rot_deg, r.max_rot_deg, flag)
                    })
                    .unwrap_or_else(|| "-".to_string());
                println!(
                    "| {} | ok | {} | {} | {} | {} | {} |  |",
                    name,
                    fmt_opt(floor),
                    fmt_opt(constrained),
                    fmt_ratio(constrained, floor),
                    robot_trans,
                    robot_rot
                );
            }
            Err(err) => {
                println!(
                    "| {} | fail | - | - | - | - | - | {} |",
                    name,
                    escape_md(&err.to_string())
                );
            }
        }
    }
    Ok(())
}

fn handeye_cases(entry: &BenchEntry) -> Vec<(&'static str, BenchEntry)> {
    let mut cases = Vec::new();
    cases.push(("default", entry.clone()));

    let mut alternate_mode = entry.clone();
    if set_alternate_handeye_mode(&mut alternate_mode) {
        cases.push(("alternate_handeye_mode", alternate_mode));
    }

    let mut no_refine = entry.clone();
    set_robot_ba(&mut no_refine, Some(false), None, None);
    cases.push(("robot_refine_off", no_refine));

    let mut loose = entry.clone();
    set_robot_ba(
        &mut loose,
        Some(true),
        Some(5.0_f64.to_radians()),
        Some(0.010),
    );
    cases.push(("loose_robot_prior", loose));

    let mut final_rig_held = entry.clone();
    if set_final_rig_held(&mut final_rig_held) {
        cases.push(("final_rig_tilt_held", final_rig_held));
    }

    if matches!(entry.problem, ProblemKind::RigHandeye) {
        let mut unseeded = entry.clone();
        unseeded.seed = Some(ManualInitSeed(serde_json::json!({})));
        cases.push(("manual_seed_off", unseeded));

        let mut seeded = entry.clone();
        seeded.seed = Some(scheimpflug_rig_nominal_seed(entry));
        cases.push(("manual_seed_fx2000_centered", seeded));

        for threshold in [20.0_f32, 30.0, 40.0] {
            let mut threshold_case = entry.clone();
            set_chess_threshold(&mut threshold_case, threshold);
            cases.push((threshold_case_name(threshold), threshold_case));
        }

        let mut tangential_fixed = entry.clone();
        set_rig_distortion_and_tilt_masks(&mut tangential_fixed, true, false);
        cases.push(("p1p2_fixed_tau_free", tangential_fixed));

        let mut tangential_free = entry.clone();
        set_rig_distortion_and_tilt_masks(&mut tangential_free, false, false);
        cases.push(("p1p2_free_tau_free", tangential_free));

        let mut tau_fixed = entry.clone();
        set_rig_distortion_and_tilt_masks(&mut tau_fixed, true, true);
        cases.push(("p1p2_fixed_tau_fixed", tau_fixed));
    }

    if entry.robot_poses.is_some() {
        let mut inverse = entry.clone();
        invert_robot_pose_convention(&mut inverse);
        cases.push(("pose_convention_inverted", inverse));

        let mut alternate_inverse = entry.clone();
        if set_alternate_handeye_mode(&mut alternate_inverse) {
            invert_robot_pose_convention(&mut alternate_inverse);
            cases.push(("alternate_mode_inverted_pose", alternate_inverse));
        }
    }

    cases
}

fn threshold_case_name(threshold: f32) -> &'static str {
    match threshold as i32 {
        20 => "chess_abs20",
        30 => "chess_abs30",
        40 => "chess_abs40",
        _ => "chess_abs_custom",
    }
}

fn set_chess_threshold(entry: &mut BenchEntry, threshold: f32) {
    let mut chess = ChessCornersDetectorSpec::default();
    chess.threshold_value = Some(threshold);
    entry
        .detector
        .get_or_insert_with(DetectorOverride::default)
        .chess_corners = Some(chess);
}

fn set_rig_distortion_and_tilt_masks(
    entry: &mut BenchEntry,
    fix_tangential: bool,
    fix_scheimpflug: bool,
) {
    let overrides = entry
        .rig_handeye
        .get_or_insert_with(RigHandeyeOverride::default);
    let names = |n: &[&str]| Some(n.iter().map(|s| s.to_string()).collect());
    let mut camera = CameraConfig::new(CameraModelSpec::pinhole(
        DistortionKind::BrownConrady5,
        SensorKind::Scheimpflug,
    ));
    camera.fix = CameraFix::default();
    camera.fix.distortion = names(if fix_tangential {
        &["k3", "p1", "p2"]
    } else {
        &["k3"]
    });
    camera.fix.sensor = names(if fix_scheimpflug {
        &["tilt_x", "tilt_y"]
    } else {
        &[]
    });
    overrides.camera = Some(camera);
    overrides.refine_sensor = Some(false);
}

fn scheimpflug_rig_nominal_seed(entry: &BenchEntry) -> ManualInitSeed {
    let (cx, cy) = entry
        .cameras
        .first()
        .and_then(|cam| cam.tile)
        .map(|[_x, _y, w, h]| (f64::from(w) * 0.5, f64::from(h) * 0.5))
        .or_else(|| {
            entry
                .cameras
                .first()
                .and_then(|cam| cam.expected_size)
                .map(|[w, h]| (f64::from(w) * 0.5, f64::from(h) * 0.5))
        })
        .unwrap_or((360.0, 270.0));
    let intrinsics: Vec<_> = entry
        .cameras
        .iter()
        .map(|_| serde_json::json!({"fx": 2000.0, "fy": 2000.0, "cx": cx, "cy": cy}))
        .collect();
    let distortion: Vec<_> = entry
        .cameras
        .iter()
        .map(|_| serde_json::json!({"type": "brown_conrady5", "k1": 0.0, "k2": 0.0, "k3": 0.0, "p1": 0.0, "p2": 0.0, "iters": 8}))
        .collect();
    let sensors: Vec<_> = entry
        .cameras
        .iter()
        .map(|_| serde_json::json!({"tilt_x": 0.0, "tilt_y": 0.0}))
        .collect();
    ManualInitSeed(serde_json::json!({
        "per_cam_intrinsics": intrinsics,
        "per_cam_distortion": distortion,
        "per_cam_sensors": sensors,
    }))
}

/// The final rig hand-eye stage holding the extrinsics and the sensor tilts
/// at the rig stage's estimates (the defaults refine both).
fn set_final_rig_held(entry: &mut BenchEntry) -> bool {
    if !matches!(entry.problem, ProblemKind::RigHandeye) {
        return false;
    }
    let overrides = entry
        .rig_handeye
        .get_or_insert_with(RigHandeyeOverride::default);
    let mut ba = overrides.handeye_optimize.clone().unwrap_or_default();
    ba.refine_cam_se3_rig = Some(false);
    ba.refine_sensor = Some(false);
    overrides.handeye_optimize = Some(ba);
    true
}

fn invert_robot_pose_convention(entry: &mut BenchEntry) {
    if let Some(src) = entry.robot_poses.as_mut() {
        src.convention = "gripper_se3_base".to_string();
    }
}

fn set_alternate_handeye_mode(entry: &mut BenchEntry) -> bool {
    match entry.problem {
        ProblemKind::SingleCamHandeye => {
            let overrides = entry
                .single_cam_handeye
                .get_or_insert_with(SingleCamHandeyeOverride::default);
            overrides.handeye_mode = Some(
                match overrides
                    .handeye_mode
                    .unwrap_or(BenchHandeyeMode::EyeInHand)
                {
                    BenchHandeyeMode::EyeInHand => BenchHandeyeMode::EyeToHand,
                    BenchHandeyeMode::EyeToHand => BenchHandeyeMode::EyeInHand,
                },
            );
            true
        }
        ProblemKind::RigHandeye => {
            let overrides = entry
                .rig_handeye
                .get_or_insert_with(RigHandeyeOverride::default);
            overrides.handeye_mode = Some(
                match overrides
                    .handeye_mode
                    .unwrap_or(BenchHandeyeMode::EyeInHand)
                {
                    BenchHandeyeMode::EyeInHand => BenchHandeyeMode::EyeToHand,
                    BenchHandeyeMode::EyeToHand => BenchHandeyeMode::EyeInHand,
                },
            );
            true
        }
        _ => false,
    }
}

fn set_robot_ba(
    entry: &mut BenchEntry,
    refine_robot_poses: Option<bool>,
    robot_rot_sigma: Option<f64>,
    robot_trans_sigma: Option<f64>,
) {
    let ba = HandeyeOptimizeOverride {
        refine_robot_poses,
        refine_cam_se3_rig: None,
        refine_sensor: None,
        robot_rot_sigma,
        robot_trans_sigma,
    };
    match entry.problem {
        ProblemKind::SingleCamHandeye => {
            let overrides = entry
                .single_cam_handeye
                .get_or_insert_with(SingleCamHandeyeOverride::default);
            overrides.handeye_optimize = Some(ba);
        }
        ProblemKind::RigHandeye => {
            let overrides = entry
                .rig_handeye
                .get_or_insert_with(RigHandeyeOverride::default);
            overrides.handeye_optimize = Some(ba);
        }
        _ => {}
    }
}

fn handeye_level_means(record: &BenchRecord) -> (Option<f64>, Option<f64>) {
    let Some(report) = &record.reproj_report else {
        return (None, None);
    };
    let floor = report
        .levels
        .iter()
        .find(|l| l.level == ReprojLevel::Intrinsic)
        .map(|l| l.overall.mean);
    let constrained = report
        .levels
        .iter()
        .rev()
        .find(|l| l.level == ReprojLevel::Handeye)
        .map(|l| l.overall.mean);
    (floor, constrained)
}

fn fmt_ratio(num: Option<f64>, den: Option<f64>) -> String {
    match (num, den) {
        (Some(num), Some(den)) if den > 0.0 => format!("{:.3}", num / den),
        _ => "-".to_string(),
    }
}

fn escape_md(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn cmd_solver(args: &SolverArgs) -> Result<()> {
    use vision_calibration_bench::solver;
    match &args.command {
        SolverCommand::Run(run) => {
            let report = solver::run(run.preset, run.repeats.max(1), &run.only, run.backend);
            let md = solver::render_markdown(&report);
            print!("{md}");
            if let Some(path) = &run.out {
                std::fs::write(path, serde_json::to_string_pretty(&report)?)
                    .with_context(|| format!("writing {}", path.display()))?;
            }
            if let Some(path) = &run.md {
                std::fs::write(path, &md).with_context(|| format!("writing {}", path.display()))?;
            }
        }
        SolverCommand::Compare(cmp) => {
            let load = |p: &Path| -> Result<SolverBenchReport> {
                let text = std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?;
                serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))
            };
            let comparison = solver::compare(&load(&cmp.a)?, &load(&cmp.b)?);
            print!("{}", solver::render_comparison(&comparison));
        }
    }
    Ok(())
}

fn cmd_suite(args: &SuiteArgs) -> Result<()> {
    use vision_calibration_bench::suite::{self, Suite};

    let suite = Suite::load(&args.suite)?;
    let mut entries = suite.select(&args.only)?;
    // Freezing from the fetch cache covers the entries `suite fetch`
    // downloads; one named with `--only` that it cannot download fails.
    if let SuiteCommand::Freeze {
        images: Some(_), ..
    } = &args.command
        && args.only.is_empty()
    {
        entries.retain(|entry| entry.fetch.is_some());
    }
    println!(
        "suite {} ({}): {} entr{}",
        suite.manifest.suite_version,
        args.suite.display(),
        entries.len(),
        if entries.len() == 1 { "y" } else { "ies" }
    );
    match &args.command {
        SuiteCommand::Check { sigma, backend } => {
            let options = suite::CheckOptions {
                gate: match sigma {
                    Some(k) => suite::Gate::Sigma(*k),
                    None => suite::Gate::Exact,
                },
                backend: *backend,
            };
            let mut failed = Vec::new();
            for entry in entries {
                let report = suite::check_entry(&suite, entry, options);
                let verdict = if report.passed() { "PASS" } else { "FAIL" };
                let largest = report
                    .largest_change
                    .as_ref()
                    .map(|c| format!("  largest change {:+.2e}σ ({})", c.z(), c.label))
                    .unwrap_or_default();
                let truth = report
                    .largest_truth_error
                    .as_ref()
                    .map(|c| format!("  truth {:+.2}σ ({})", c.z(), c.label))
                    .unwrap_or_default();
                let measurement = report
                    .largest_measurement_change
                    .as_ref()
                    .map(|c| format!("  measurement {:+.2e}σ ({})", c.z(), c.label))
                    .unwrap_or_default();
                println!(
                    "{verdict} {:<24} {:>7.2} s{largest}{truth}{measurement}",
                    report.id, report.seconds
                );
                for failure in &report.failures {
                    println!("     {failure}");
                }
                if !report.passed() {
                    failed.push(report.id);
                }
            }
            anyhow::ensure!(
                failed.is_empty(),
                "{} suite entr{} failed: {}",
                failed.len(),
                if failed.len() == 1 { "y" } else { "ies" },
                failed.join(", ")
            );
        }
        SuiteCommand::Compare => {
            let mut comparisons = Vec::new();
            for entry in entries {
                comparisons.extend(
                    suite::compare::compare_entry(&suite, entry)
                        .with_context(|| format!("compare {}", entry.id))?,
                );
            }
            print!("{}", suite::compare::render_markdown(&comparisons));
        }
        SuiteCommand::Bless => {
            for entry in entries {
                suite::bless_entry(&suite, entry).with_context(|| format!("bless {}", entry.id))?;
                println!("blessed {}", entry.id);
            }
        }
        SuiteCommand::Fetch { images } => fetch_images(&suite, &entries, images)?,
        SuiteCommand::PagesPerf {
            out,
            repeats,
            replicates,
            backends,
            images,
            overlay,
        } => {
            use vision_calibration_bench::suite::pages::{PageOptions, performance_page};
            let start = std::time::Instant::now();
            let out_dir = out.parent().unwrap_or(Path::new(".")).to_path_buf();
            let options = PageOptions {
                repeats: *repeats,
                backends: backends.clone(),
                replicates: *replicates,
                images: images.clone(),
                overlays: overlay.clone(),
                img_dir: Some((out_dir.join("img"), "./img".into())),
                command: std::env::args()
                    .skip(1)
                    .fold("calib-bench".to_string(), |cmd, arg| cmd + " " + &arg),
            };
            let page = performance_page(&suite, &entries, &options)?;
            let mut text = serde_json::to_string_pretty(&page)?;
            text.push('\n');
            std::fs::create_dir_all(&out_dir)?;
            std::fs::write(out, text).with_context(|| format!("write {}", out.display()))?;
            println!(
                "wrote {} in {:.0} s",
                out.display(),
                start.elapsed().as_secs_f64()
            );
        }
        SuiteCommand::Freeze { cache, images } => {
            for entry in entries {
                let set = if entry.synthetic.is_some() && images.is_none() {
                    suite::freeze_synthetic_entry(&suite, entry)
                } else {
                    freeze_from_images(&suite, &entry.id, cache, images.as_deref())
                }
                .with_context(|| format!("freeze {}", entry.id))?;
                println!(
                    "froze {} ({}, {} camera(s))",
                    entry.id,
                    set.input.problem_name(),
                    set.cameras.len()
                );
            }
        }
    }
    Ok(())
}

/// Freeze an image entry: detection on the images its dataset manifest names.
#[cfg(feature = "tier-b")]
fn freeze_from_images(
    suite: &vision_calibration_bench::suite::Suite,
    id: &str,
    cache: &Path,
    images: Option<&Path>,
) -> Result<vision_calibration_bench::suite::ObservationSet> {
    vision_calibration_bench::suite::freeze::freeze_entry(suite, id, cache, images)
}

#[cfg(not(feature = "tier-b"))]
fn freeze_from_images(
    _suite: &vision_calibration_bench::suite::Suite,
    id: &str,
    _cache: &Path,
    _images: Option<&Path>,
) -> Result<vision_calibration_bench::suite::ObservationSet> {
    anyhow::bail!("freezing {id:?} from its images needs `--features tier-b`")
}

/// `suite fetch`: download every selected entry that can be fetched; the
/// others report why not. Fails after the last entry when any download did.
#[cfg(feature = "tier-b")]
fn fetch_images(
    suite: &vision_calibration_bench::suite::Suite,
    entries: &[&vision_calibration_bench::suite::SuiteEntry],
    images: &Path,
) -> Result<()> {
    use vision_calibration_bench::suite::fetch::{self, FetchOutcome};

    let mut failed = Vec::new();
    for entry in entries {
        let dir = fetch::entry_dir(images, &entry.id);
        match fetch::fetch_entry(suite, entry, images) {
            Ok(FetchOutcome::UpToDate { files }) => println!(
                "up to date  {:<24} {files} files in {}",
                entry.id,
                dir.display()
            ),
            Ok(FetchOutcome::Fetched { files, downloaded }) => println!(
                "fetched     {:<24} {downloaded} of {files} files into {}",
                entry.id,
                dir.display()
            ),
            Ok(FetchOutcome::Manual { source_url }) => println!(
                "manual      {:<24} download by hand from {}",
                entry.id,
                source_url
                    .as_deref()
                    .unwrap_or("its publisher (no source_url)")
            ),
            Ok(FetchOutcome::NoImages) => println!("no images   {}", entry.id),
            Err(err) => {
                println!("FAIL        {:<24} {err:#}", entry.id);
                failed.push(entry.id.as_str());
            }
        }
    }
    anyhow::ensure!(
        failed.is_empty(),
        "fetching {} entr{} failed: {}",
        failed.len(),
        if failed.len() == 1 { "y" } else { "ies" },
        failed.join(", ")
    );
    Ok(())
}

#[cfg(not(feature = "tier-b"))]
fn fetch_images(
    _suite: &vision_calibration_bench::suite::Suite,
    _entries: &[&vision_calibration_bench::suite::SuiteEntry],
    _images: &Path,
) -> Result<()> {
    anyhow::bail!("`suite fetch` needs `--features tier-b`")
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
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_bench::record::{
        BENCH_SCHEMA_VERSION, CompactLevelReport, CompactReprojReport, Convergence, Detection,
        DetectionStat, Fit, Ident, LaserCamStat, LaserMetrics, ReprojLevelGap,
        RobotCorrectionSummary, Timing,
    };
    use vision_calibration_core::{FeatureResidualHistogram, ReprojectionStats};
    use vision_calibration_optim::SolveReport;
    use vision_calibration_pipeline::analysis::LevelStats;

    #[test]
    fn report_renderer_includes_quality_sections() {
        let stats = ReprojectionStats::from_errors(&[0.8, 1.0, 1.2]);
        let level_stats = LevelStats {
            mean: 1.0,
            median: 1.0,
            rms: 1.01,
            p95: 1.19,
            max: 1.2,
            count: 3,
        };
        let record = BenchRecord {
            ident: Ident {
                dataset_id: "ds".to_string(),
                problem: "rig_handeye".to_string(),
                tier: "b".to_string(),
                git_sha: "abc".to_string(),
                timestamp_rfc3339: "0".to_string(),
                config_hash: 0,
                bench_schema_version: BENCH_SCHEMA_VERSION,
                features: vec!["tier-b".to_string()],
            },
            convergence: Convergence {
                init_ok: true,
                converged: true,
                report: SolveReport::new(1.0, 2),
            },
            fit: Fit {
                overall: stats,
                per_camera: vec![stats],
                per_camera_hist: vec![FeatureResidualHistogram::default()],
                reported_mean_reproj_px: 1.2,
                reported_per_cam_px: vec![1.2],
            },
            generalization: None,
            stability: None,
            detection: Some(Detection {
                per_camera: vec![DetectionStat {
                    camera_id: "cam0".to_string(),
                    images_total: 2,
                    images_used: 1,
                    features_detected: 130,
                    features_expected: 260,
                    coverage_pct: 50.0,
                    detect_ms: 7,
                }],
                total_detected: 130,
                total_expected: 260,
            }),
            laser: Some(LaserMetrics {
                per_camera: vec![LaserCamStat {
                    camera_id: "cam0".to_string(),
                    images_total: 2,
                    images_used: 2,
                    points_extracted: 42,
                    extract_ms: 3,
                    plane_residual_m: None,
                    line_residual_px: None,
                    inlier_ratio: None,
                }],
                total_points: 42,
                total_images_used: 2,
                extract_ms: 3,
            }),
            robot_corrections: Some(RobotCorrectionSummary {
                count: 2,
                mean_rot_deg: 0.1,
                max_rot_deg: 0.2,
                mean_trans_mm: 0.4,
                max_trans_mm: 0.8,
                prior_rot_deg: Some(0.5),
                prior_trans_mm: Some(1.0),
                max_rot_prior_ratio: Some(0.4),
                max_trans_prior_ratio: Some(0.8),
                exceeds_prior: false,
            }),
            artifacts: None,
            delta_to_prior: None,
            timing: Timing {
                init_ms: 1,
                optimize_ms: 2,
                total_ms: 10,
                detection_ms: 7,
                stages: None,
            },
            quality: None,
            reproj_report: Some(CompactReprojReport {
                headline_px: 1.2,
                levels: vec![
                    CompactLevelReport {
                        level: ReprojLevel::Intrinsic,
                        overall: level_stats,
                        per_camera: vec![level_stats],
                        per_view: vec![level_stats],
                        residual_count: 3,
                        top_outliers: Vec::new(),
                    },
                    CompactLevelReport {
                        level: ReprojLevel::Handeye,
                        overall: LevelStats {
                            mean: 1.2,
                            ..level_stats
                        },
                        per_camera: vec![level_stats],
                        per_view: vec![level_stats],
                        residual_count: 3,
                        top_outliers: Vec::new(),
                    },
                ],
                gaps: vec![ReprojLevelGap {
                    from: ReprojLevel::Intrinsic,
                    to: ReprojLevel::Handeye,
                    mean_delta_px: 0.2,
                    ratio_to_previous: Some(1.2),
                    ratio_to_intrinsic: Some(1.2),
                }],
            }),
            residual_sidecar: None,
        };

        let md = render_markdown_report(&record);
        assert!(md.contains("# Benchmark Report: ds"));
        assert!(md.contains("## Reprojection Levels"));
        assert!(md.contains("## Level Gaps"));
        assert!(md.contains("## Detection"));
        assert!(md.contains("## Laser Extraction"));
        assert!(md.contains("## Robot Pose Corrections"));
    }
}
