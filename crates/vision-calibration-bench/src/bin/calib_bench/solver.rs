//! The `solver` subcommand: the solver benchmark on synthetic scenes.

use super::*;

/// Arguments for the `solver` subcommand.
#[derive(Parser)]
pub(super) struct SolverArgs {
    #[command(subcommand)]
    command: SolverCommand,
}

/// `solver` subcommands.
#[derive(Subcommand)]
pub(super) enum SolverCommand {
    /// Run a scene preset and print a Markdown summary.
    Run(SolverRunArgs),
    /// Compare two reports from `solver run` (b against the baseline a).
    Compare(SolverCompareArgs),
}

/// Arguments for `solver run`.
#[derive(Parser)]
pub(super) struct SolverRunArgs {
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

/// Arguments for `solver compare`.
#[derive(Parser)]
pub(super) struct SolverCompareArgs {
    /// Baseline report (JSON).
    a: PathBuf,
    /// Report to judge against the baseline (JSON).
    b: PathBuf,
}

pub(super) fn cmd_solver(args: &SolverArgs) -> Result<()> {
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
