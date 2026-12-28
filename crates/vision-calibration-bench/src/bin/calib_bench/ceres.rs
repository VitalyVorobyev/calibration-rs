//! The `ceres` subcommand: the bundle adjustment timed against Ceres Solver.

use super::*;

/// Arguments for the `ceres` subcommand, run from the repository root.
#[derive(Parser)]
pub(super) struct CeresArgs {
    /// The suite manifest.
    #[arg(long, default_value = "regression/suite.toml")]
    suite: PathBuf,
    /// The Ceres program's sources.
    #[arg(long, default_value = "tools/compare/ceres")]
    source: PathBuf,
    /// Where it is built.
    #[arg(long, default_value = "target/ceres")]
    build: PathBuf,
    /// Write the measurement here, as JSON.
    #[arg(long)]
    out: PathBuf,
    /// Also replace the table between this file's `<!-- ceres table -->` and
    /// `<!-- end of ceres table -->`.
    #[arg(long)]
    readme: Option<PathBuf>,
}

pub(super) fn cmd_ceres(args: &CeresArgs) -> Result<()> {
    use vision_calibration_bench::{ceres, suite::Suite};

    let comparison = ceres::run(&Suite::load(&args.suite)?, &args.source, &args.build)?;
    std::fs::write(&args.out, serde_json::to_string_pretty(&comparison)? + "\n")
        .with_context(|| format!("write {}", args.out.display()))?;
    if let Some(path) = &args.readme {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        std::fs::write(path, comparison.replace_table(&text)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    print!("{}", comparison.table());
    Ok(())
}
