//! The `accept` subcommand: the hard-gated acceptance suite and its baselines.

use super::*;

/// Arguments for the `accept` subcommand.
#[derive(Parser)]
pub(super) struct AcceptArgs {
    /// Registry JSON path(s). May be repeated. Defaults to the crate's
    /// `registry/private.json`. The public datasets are gated by
    /// `suite check` instead.
    #[arg(long)]
    registry: Vec<PathBuf>,
    /// Only evaluate these dataset ids (repeat or comma-separate).
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Directory of the regression baselines, local to this machine. Defaults to the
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

/// Outcome of one acceptance entry, for the summary table.
pub(super) enum AcceptOutcome {
    Pass { worst_mean_px: f64 },
    Fail { reason: String },
    Unavailable,
    NoGate,
}

/// Default baseline directory: `<crate>/baselines`.
pub(super) fn default_baselines_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("baselines")
}

/// After a gate PASS: freeze a new baseline (`--freeze-baselines`) or
/// compare against the committed one; drift beyond `--regression-tol`
/// converts the outcome into a FAIL. A missing baseline is reported
/// loudly but does not fail (freezing is the explicit, reviewed act).
pub(super) fn apply_baseline_policy(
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

pub(super) fn cmd_accept(args: &AcceptArgs) -> Result<()> {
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

/// Evaluate the hard per-camera gate and the quality report over a produced
/// record. Quality warnings are printed; a failing quality verdict fails the
/// entry.
pub(super) fn evaluate_accept_gate(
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
