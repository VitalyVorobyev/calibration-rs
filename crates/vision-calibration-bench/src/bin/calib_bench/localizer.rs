//! The corner-localizer study's `diagnose` commands.

use super::*;

/// Arguments for `diagnose localizer-timing`.
#[derive(Parser)]
pub(super) struct DiagnoseLocalizerTimingArgs {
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
    count: usize,
    /// Interleaved rounds; the lowest round median counts.
    #[arg(long, default_value_t = 2)]
    rounds: usize,
}

/// Arguments for `diagnose localizer-synthetic`.
#[derive(Parser)]
pub(super) struct DiagnoseLocalizerSyntheticArgs {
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

/// Arguments for `diagnose localizer-report`.
#[derive(Parser)]
pub(super) struct DiagnoseLocalizerReportArgs {
    /// JSON reports of `diagnose localizer` (comma-separated), merged in
    /// this order.
    #[arg(long = "input", required = true, num_args = 1.., value_delimiter = ',')]
    inputs: Vec<PathBuf>,
    /// Write the Markdown report here (it is always printed to stdout).
    #[arg(long)]
    md: Option<PathBuf>,
}

/// Arguments for `diagnose localizer`.
#[derive(Parser)]
pub(super) struct DiagnoseLocalizerArgs {
    /// Dataset ids (chessboard, ChArUco or PuzzleBoard targets).
    #[arg(long = "dataset", required = true, num_args = 1.., value_delimiter = ',')]
    dataset_ids: Vec<String>,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
    /// Localizers (comma-separated): chess, default, radon, saddle,
    /// saddle:rN, locator, locator:keep (`default`: the manifest's own
    /// settings). The first is the summaries' reference.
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

#[cfg(feature = "tier-b")]
pub(super) fn cmd_diagnose_localizer(args: &DiagnoseLocalizerArgs) -> Result<()> {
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

/// Merge study reports and print the note's tables.
#[cfg(feature = "tier-b")]
pub(super) fn cmd_diagnose_localizer_report(args: &DiagnoseLocalizerReportArgs) -> Result<()> {
    use vision_calibration_bench::localizer::{self, EntryStudy};
    let mut studies: Vec<EntryStudy> = Vec::new();
    for path in &args.inputs {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let mut these: Vec<EntryStudy> =
            serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        studies.append(&mut these);
    }
    let md = localizer::report::markdown(&studies);
    if let Some(path) = &args.md {
        std::fs::write(path, &md).with_context(|| format!("write {}", path.display()))?;
    }
    println!("{md}");
    Ok(())
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn cmd_diagnose_localizer_report(_args: &DiagnoseLocalizerReportArgs) -> Result<()> {
    anyhow::bail!("diagnose localizer-report requires --features tier-b")
}

#[cfg(feature = "tier-b")]
pub(super) fn parse_variants(
    names: &[String],
) -> Result<Vec<vision_calibration_bench::localizer::Variant>> {
    use vision_calibration_bench::localizer::Variant;
    if names.is_empty() {
        return Ok(Variant::default_set());
    }
    names.iter().map(|v| v.parse()).collect()
}

#[cfg(feature = "tier-b")]
pub(super) fn cmd_diagnose_localizer_synthetic(
    args: &DiagnoseLocalizerSyntheticArgs,
) -> Result<()> {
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
pub(super) fn cmd_diagnose_localizer_timing(args: &DiagnoseLocalizerTimingArgs) -> Result<()> {
    use vision_calibration_bench::localizer::timing;
    let variants = parse_variants(&args.variants)?;
    println!("| dataset | localizer | images | median ms/image |\n|---|---|---|---|");
    for id in &args.dataset_ids {
        let entry = args.datasets.find(id)?;
        for t in timing::time_entry(&entry, &variants, args.count, args.rounds)? {
            println!(
                "| {} | {} | {} | {:.0} |",
                t.id, t.variant, t.images, t.median_ms
            );
        }
    }
    Ok(())
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn cmd_diagnose_localizer_timing(_args: &DiagnoseLocalizerTimingArgs) -> Result<()> {
    anyhow::bail!("diagnose localizer-timing requires --features tier-b")
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn cmd_diagnose_localizer_synthetic(
    _args: &DiagnoseLocalizerSyntheticArgs,
) -> Result<()> {
    anyhow::bail!("diagnose localizer-synthetic requires --features tier-b")
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn cmd_diagnose_localizer(_args: &DiagnoseLocalizerArgs) -> Result<()> {
    anyhow::bail!("diagnose localizer requires --features tier-b")
}
