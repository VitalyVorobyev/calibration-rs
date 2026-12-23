//! The `suite` subcommand: the public regression suite.

use super::*;

/// Arguments for the `suite` subcommand.
#[derive(Parser)]
pub(super) struct SuiteArgs {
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
pub(super) enum SuiteCommand {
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
    ///
    /// It also writes `opencv.json` next to it: the comparison with OpenCV,
    /// read from the stored results (`results/<id>/opencv.json` and
    /// `results/<id>/calibration-rs.json`), which nothing is measured for.
    PagesPerf {
        /// The page's `data.json`; `opencv.json` and the overlay images
        /// (`img/`) go next to it.
        #[arg(long)]
        out: PathBuf,
        /// Write only `opencv.json` and leave the measured data as it is.
        #[arg(long, conflicts_with_all = ["repeats", "replicates", "backends", "images", "overlay", "only"])]
        opencv_only: bool,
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
pub(super) const DEFAULT_SUITE_IMAGES: &str = "target/suite-images";

pub(super) fn cmd_suite(args: &SuiteArgs) -> Result<()> {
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
            opencv_only,
            repeats,
            replicates,
            backends,
            images,
            overlay,
        } => {
            use vision_calibration_bench::suite::pages::{PageOptions, performance_page};
            let start = std::time::Instant::now();
            let out_dir = out.parent().unwrap_or(Path::new(".")).to_path_buf();
            std::fs::create_dir_all(&out_dir)?;
            // The whole suite, whatever `--only` measures: it costs nothing.
            let opencv = suite::opencv_page::opencv_page(&suite)?;
            let opencv_path = out_dir.join("opencv.json");
            std::fs::write(&opencv_path, opencv.to_json()?)
                .with_context(|| format!("write {}", opencv_path.display()))?;
            println!("wrote {}", opencv_path.display());
            if *opencv_only {
                return Ok(());
            }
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
pub(super) fn freeze_from_images(
    suite: &vision_calibration_bench::suite::Suite,
    id: &str,
    cache: &Path,
    images: Option<&Path>,
) -> Result<vision_calibration_bench::suite::ObservationSet> {
    vision_calibration_bench::suite::freeze::freeze_entry(suite, id, cache, images)
}

#[cfg(not(feature = "tier-b"))]
pub(super) fn freeze_from_images(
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
pub(super) fn fetch_images(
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
pub(super) fn fetch_images(
    _suite: &vision_calibration_bench::suite::Suite,
    _entries: &[&vision_calibration_bench::suite::SuiteEntry],
    _images: &Path,
) -> Result<()> {
    anyhow::bail!("`suite fetch` needs `--features tier-b`")
}
