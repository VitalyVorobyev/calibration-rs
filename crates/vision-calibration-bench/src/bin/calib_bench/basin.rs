//! The `basin` subcommand: the seeded Scheimpflug init's convergence basin.

use super::*;

/// Arguments for the `basin` subcommand.
#[derive(Parser)]
pub(super) struct BasinArgs {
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

/// Load, filter (`--only`), and filesystem-resolve the Scheimpflug planar
/// entries the `basin` subcommand sweeps. Mirrors `cmd_accept`'s registry
/// loading + `--only` handling.
pub(super) fn load_basin_entries(args: &BasinArgs) -> Result<Vec<BenchEntry>> {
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

pub(super) fn cmd_basin(args: &BasinArgs) -> Result<()> {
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
pub(super) fn run_basin_study(entries: &[BenchEntry]) -> Result<String> {
    vision_calibration_bench::basin::run_basin_study(entries)
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn run_basin_study(_entries: &[BenchEntry]) -> Result<String> {
    anyhow::bail!("basin requires --features tier-b")
}
