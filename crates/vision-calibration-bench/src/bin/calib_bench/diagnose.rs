//! The `diagnose` subcommand and its floor, intrinsics and stage sweeps.

use super::handeye::{DiagnoseHandeyeArgs, cmd_diagnose_handeye};
use super::localizer::{
    DiagnoseLocalizerArgs, DiagnoseLocalizerReportArgs, DiagnoseLocalizerSyntheticArgs,
    DiagnoseLocalizerTimingArgs, cmd_diagnose_localizer, cmd_diagnose_localizer_report,
    cmd_diagnose_localizer_synthetic, cmd_diagnose_localizer_timing,
};
use super::*;

/// Arguments for diagnostic commands.
#[derive(Parser)]
pub(super) struct DiagnoseArgs {
    #[command(subcommand)]
    command: DiagnoseCommand,
}

/// Diagnostic command variants.
#[derive(Subcommand)]
pub(super) enum DiagnoseCommand {
    /// Run fixed hand-eye configuration sweeps.
    Handeye(DiagnoseHandeyeArgs),
    /// Diagnose per-camera Scheimpflug intrinsic floors.
    Intrinsics(DiagnoseIntrinsicsArgs),
    /// Decompose what limits reprojection error: smooth-fit scatter and
    /// the calibrated residual's repeatable parts.
    Floor(DiagnoseFloorArgs),
    /// Profile detector and extractor stages without running calibration.
    Stages(DiagnoseStagesArgs),
    /// Compare corner localizers on chess-corner datasets: noise and
    /// consistency (refit residuals, a rig's epipolar distance and board
    /// lengths), bias (signed means, pixel locking, split-half scatter) and
    /// robot-predicted views.
    Localizer(DiagnoseLocalizerArgs),
    /// Merge `diagnose localizer` JSON reports and print their tables.
    LocalizerReport(DiagnoseLocalizerReportArgs),
    /// The localizers on rendered chessboards with truth, over square
    /// size, blur and tilt (supporting evidence for `diagnose localizer`).
    LocalizerSynthetic(DiagnoseLocalizerSyntheticArgs),
    /// Detection time per localizer: uncached detection of each dataset's
    /// first camera.
    LocalizerTiming(DiagnoseLocalizerTimingArgs),
}

/// Arguments for `diagnose intrinsics`.
#[derive(Parser)]
pub(super) struct DiagnoseIntrinsicsArgs {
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
pub(super) struct DiagnoseFloorArgs {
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
pub(super) struct DiagnoseStagesArgs {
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

pub(super) fn cmd_diagnose(args: &DiagnoseArgs) -> Result<()> {
    match &args.command {
        DiagnoseCommand::Handeye(args) => cmd_diagnose_handeye(args),
        DiagnoseCommand::Intrinsics(args) => cmd_diagnose_intrinsics(args),
        DiagnoseCommand::Floor(args) => cmd_diagnose_floor(args),
        DiagnoseCommand::Stages(args) => cmd_diagnose_stages(args),
        DiagnoseCommand::Localizer(args) => cmd_diagnose_localizer(args),
        DiagnoseCommand::LocalizerReport(args) => cmd_diagnose_localizer_report(args),
        DiagnoseCommand::LocalizerSynthetic(args) => cmd_diagnose_localizer_synthetic(args),
        DiagnoseCommand::LocalizerTiming(args) => cmd_diagnose_localizer_timing(args),
    }
}

#[cfg(feature = "tier-b")]
pub(super) fn cmd_diagnose_floor(args: &DiagnoseFloorArgs) -> Result<()> {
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
pub(super) fn cmd_diagnose_floor(_args: &DiagnoseFloorArgs) -> Result<()> {
    anyhow::bail!("diagnose floor requires --features tier-b")
}

pub(super) fn cmd_diagnose_intrinsics(args: &DiagnoseIntrinsicsArgs) -> Result<()> {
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
pub(super) fn diagnose_intrinsics(
    entry: &BenchEntry,
) -> Result<vision_calibration_bench::run::tier_b::IntrinsicsDiagnoseReport> {
    vision_calibration_bench::run::tier_b::diagnose_intrinsics(entry)
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn diagnose_intrinsics(_entry: &BenchEntry) -> Result<serde_json::Value> {
    anyhow::bail!("diagnose intrinsics requires --features tier-b")
}

#[cfg(feature = "tier-b")]
pub(super) fn render_intrinsics_diagnose_report(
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
pub(super) fn render_intrinsics_diagnose_report(report: &serde_json::Value) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".to_string())
}

pub(super) fn cmd_diagnose_stages(args: &DiagnoseStagesArgs) -> Result<()> {
    let entry = args.datasets.find(&args.dataset)?;
    let profile = profile_dataset_stages(&entry, args.max_images)?;
    println!("{}", serde_json::to_string_pretty(&profile)?);
    Ok(())
}

#[cfg(feature = "tier-b")]
pub(super) fn profile_dataset_stages(
    entry: &BenchEntry,
    max_images: Option<usize>,
) -> Result<vision_calibration_bench::run::tier_b::DatasetStageProfile> {
    vision_calibration_bench::run::tier_b::profile_dataset_stages(entry, max_images)
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn profile_dataset_stages(
    _entry: &BenchEntry,
    _max_images: Option<usize>,
) -> Result<serde_json::Value> {
    anyhow::bail!("diagnose stages requires --features tier-b")
}
