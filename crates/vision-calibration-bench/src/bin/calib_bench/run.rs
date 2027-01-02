//! The `run` subcommand: one registered dataset to a BenchRecord.

use super::*;

/// Arguments for the `run` subcommand.
#[derive(Parser)]
pub(super) struct RunArgs {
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
}

pub(super) fn cmd_run(args: &RunArgs) -> Result<()> {
    let entry = args.datasets.find(&args.dataset)?;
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
