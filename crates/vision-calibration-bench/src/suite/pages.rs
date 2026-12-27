//! The data of the project's performance page, measured on the regression
//! suite.
//!
//! [`performance_page`] runs every selected entry and gathers what the
//! page (`.github/pages/performance/`) shows:
//!
//! - **accuracy** — each synthetic entry's errors against its truth, per
//!   parameter, in its own unit and in units of the result's stated σ;
//! - **real** — each image-derived entry's model, views, reprojection error,
//!   the quality verdict, and for a `measure_board` entry the held-out board
//!   lengths and planarity;
//! - **uncertainty** — a Monte-Carlo check of the stated σ: each synthetic
//!   entry's scene with its pixel noise redrawn (the same geometry), and
//!   the RMS of error over stated σ per parameter group, about 1 when the σ
//!   is honest;
//! - **speed** — the wall-clock of each entry's calibration, median of
//!   several repeats, on each solver backend, and the largest difference of
//!   the two backends' results in units of the stated σ;
//! - **overlays** — the corners and residuals of one view of an entry whose
//!   images may be redistributed, drawn over its image by the page.
//!
//! The page's comparison with OpenCV is separate data, read from stored
//! results: [`super::opencv_page`].
//!
//! Everything but the timings and the machine description is deterministic.
//! The command, run on a quiet machine from the workspace root:
//!
//! ```text
//! cargo run --release -p vision-calibration-bench --bin calib-bench -- \
//!     suite pages-perf --out .github/pages/performance/data.json \
//!     --images target/suite-images --overlay opencv_stereo:0:left01.jpg,right01.jpg
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use vision_calibration_optim::SolverBackend;
use vision_calibration_pipeline::analysis::{QualityThresholds, assess};
use vision_calibration_pipeline::common::calibrated_cameras;

use super::manifest::{parse_checksums, safe_relative_path, sha256_hex};
use super::measure::{BoardMeasurement, measure_board};
use super::significance::ParameterChange;
use super::synthetic::synthesize_noise_draw;
use super::truth::truth_errors;
use super::{Suite, SuiteEntry, load_observations, load_truth, parameter_changes};
use crate::stats::median;

/// Licences whose images the page may show: they allow redistribution.
const REDISTRIBUTABLE: [&str; 3] = [
    "Apache-2.0",
    "CC0-1.0",
    "LicenseRef-US-Government-Public-Domain",
];

/// How the page data is measured.
#[derive(Debug, Clone)]
pub struct PageOptions {
    /// Timed calibrations per entry and backend.
    pub repeats: usize,
    /// The backends timed; the first one also produces every other number.
    pub backends: Vec<SolverBackend>,
    /// Monte-Carlo replicates per synthetic entry; 0 leaves the section out.
    pub replicates: usize,
    /// The `suite fetch` image cache the overlay images are read from.
    pub images: Option<PathBuf>,
    /// The views drawn over their images.
    pub overlays: Vec<OverlaySpec>,
    /// Where the overlay images are copied, and the path the page reads
    /// them from, relative to the page.
    pub img_dir: Option<(PathBuf, String)>,
    /// The command line, for the page's footer.
    pub command: String,
}

/// One view of an entry to draw over its images.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlaySpec {
    /// Entry id.
    pub entry: String,
    /// View index in the observation file.
    pub view: usize,
    /// The view's image file of each camera, in camera order, relative to
    /// the entry's directory in the image cache.
    pub files: Vec<String>,
}

impl std::str::FromStr for OverlaySpec {
    type Err = anyhow::Error;

    /// `<entry>:<view>:<file>[,<file>…]`.
    fn from_str(s: &str) -> Result<Self> {
        let mut parts = s.splitn(3, ':');
        let (Some(entry), Some(view), Some(files)) = (parts.next(), parts.next(), parts.next())
        else {
            bail!("an overlay is `<entry>:<view>:<file>[,<file>…]`, got {s:?}");
        };
        Ok(Self {
            entry: entry.to_string(),
            view: view
                .parse()
                .with_context(|| format!("view index {view:?}"))?,
            files: files.split(',').map(str::to_string).collect(),
        })
    }
}

/// The page's data: `data.json`.
#[derive(Debug, Clone, Serialize)]
pub struct PerformancePage {
    /// Where and how it was measured.
    pub meta: PageMeta,
    /// Synthetic entries against their truth.
    pub accuracy: Vec<AccuracyEntry>,
    /// Entries from real images.
    pub real: Vec<RealEntry>,
    /// Monte-Carlo check of the stated σ; empty when not run.
    pub uncertainty: Vec<McEntry>,
    /// Calibration wall-clock per entry.
    pub speed: Vec<SpeedEntry>,
    /// Views drawn over their images.
    pub overlays: Vec<Overlay>,
}

/// Where and how the page was measured.
#[derive(Debug, Clone, Serialize)]
pub struct PageMeta {
    /// The machine and the code.
    #[serde(flatten)]
    pub machine: MachineMeta,
    /// The suite version.
    pub suite_version: String,
    /// Timed calibrations per entry and backend.
    pub repeats: usize,
    /// Monte-Carlo replicates per synthetic entry.
    pub replicates: usize,
    /// The backends timed.
    pub backends: Vec<String>,
    /// The command that wrote the file.
    pub command: String,
}

/// The machine, the code and the date of a measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineMeta {
    /// calibration-rs version.
    pub version: String,
    /// Short git commit, with `-dirty` when the tree had changes.
    pub git_sha: String,
    /// UTC date, `YYYY-MM-DD`.
    pub generated: String,
    /// CPU model.
    pub cpu: String,
    /// Logical cores.
    pub cores: usize,
    /// Operating system and version.
    pub os: String,
    /// `rustc --version`.
    pub rustc: String,
    /// The 1-minute load average when the run started, where the system
    /// reports one: timings from a busy machine are slower.
    pub load_average: Option<f64>,
}

/// A camera's model and its share of the residuals.
#[derive(Debug, Clone, Serialize)]
pub struct CameraSummary {
    /// Projection, distortion and sensor, e.g. `pinhole + brown_conrady5`.
    pub model: String,
    /// Image `[width, height]`, pixels.
    pub image_size: [u32; 2],
    /// Views the camera has features in.
    pub views: usize,
    /// Its features.
    pub features: usize,
    /// Mean reprojection error, pixels.
    pub mean_reproj_px: f64,
    /// RMS reprojection error, pixels.
    pub rms_reproj_px: f64,
}

/// What every entry's result says about its fit.
#[derive(Debug, Clone, Serialize)]
pub struct FitSummary {
    /// Problem type.
    pub problem: String,
    /// Views with features in any camera.
    pub views: usize,
    /// Features over all cameras and views.
    pub features: usize,
    /// Mean reprojection error, pixels.
    pub mean_reproj_px: f64,
    /// RMS reprojection error, pixels.
    pub rms_reproj_px: f64,
    /// The reprojection noise level σ̂ the result estimates, pixels per
    /// axis.
    pub noise_sigma_px: Option<f64>,
    /// Per camera.
    pub cameras: Vec<CameraSummary>,
}

/// One parameter of a synthetic entry against its truth.
#[derive(Debug, Clone, Serialize)]
pub struct ParameterError {
    /// The covariance label.
    pub label: String,
    /// The unit of `error` and `sigma`: `px`, `mm`, `mrad` or empty.
    pub unit: &'static str,
    /// Estimate minus truth (a pose's right perturbation), in `unit`.
    pub error: f64,
    /// The result's stated σ, in `unit`.
    pub sigma: f64,
    /// `error / sigma`.
    pub z: f64,
    /// Whether the page lists it before the others: a focal length,
    /// principal point, first distortion terms, tilt, plane offset or the
    /// translation of a calibrated pose.
    pub key: bool,
}

/// A synthetic entry against its truth.
#[derive(Debug, Clone, Serialize)]
pub struct AccuracyEntry {
    /// Entry id.
    pub id: String,
    /// Entry description.
    pub description: String,
    /// The result's fit.
    pub fit: FitSummary,
    /// Every parameter the truth names.
    pub parameters: Vec<ParameterError>,
    /// RMS of `z` over the parameters.
    pub rms_z: f64,
    /// Largest `|z|`.
    pub max_abs_z: f64,
}

/// An entry from real images.
#[derive(Debug, Clone, Serialize)]
pub struct RealEntry {
    /// Entry id.
    pub id: String,
    /// Entry description.
    pub description: String,
    /// SPDX licence of the data.
    pub licence: String,
    /// Where the data comes from.
    pub source_url: Option<String>,
    /// The result's fit.
    pub fit: FitSummary,
    /// The quality verdict: `pass`, `warn` or `fail`.
    pub verdict: String,
    /// The checks that warned or failed.
    pub findings: Vec<Finding>,
    /// Checks that passed.
    pub checks_passed: usize,
    /// Checks not applicable.
    pub checks_not_applicable: usize,
    /// The held-out board measurement, for a `measure_board` entry.
    pub measurement: Option<MeasurementSummary>,
}

/// A quality check that warned or failed.
#[derive(Debug, Clone, Serialize)]
pub struct Finding {
    /// Check kind.
    pub kind: String,
    /// Camera, for a per-camera check.
    pub camera: Option<usize>,
    /// `warn` or `fail`.
    pub status: String,
    /// The check's message.
    pub message: String,
}

/// The held-out boards of a `measure_board` entry.
#[derive(Debug, Clone, Serialize)]
pub struct MeasurementSummary {
    /// The unit lengths are given in: `mm`, or `squares` for a board whose
    /// square size is not published.
    pub unit: &'static str,
    /// The square size in `unit`.
    pub square: f64,
    /// Views the measuring calibration used.
    pub calibration_views: usize,
    /// Held-out views measured.
    pub measured_views: usize,
    /// Mean reprojection error of the measuring calibration, pixels.
    pub calibration_mean_reproj_px: f64,
    /// Median over the measured views of the RMS distance of the
    /// triangulated corners to their plane, in `unit`.
    pub plane_rms_median: f64,
    /// Largest of them.
    pub plane_rms_max: f64,
    /// Over all measured views, per length.
    pub lengths: Vec<LengthRow>,
}

/// The measured distances of one length.
#[derive(Debug, Clone, Serialize)]
pub struct LengthRow {
    /// Squares between the corners.
    pub squares: usize,
    /// True length, in the summary's unit.
    pub length: f64,
    /// Corner pairs.
    pub pairs: usize,
    /// Mean of measured minus true length.
    pub mean_error: f64,
    /// RMS of measured minus true length.
    pub rms_error: f64,
    /// RMS error over the true length.
    pub rms_relative: f64,
    /// Mean stated σ.
    pub mean_sigma: f64,
    /// RMS of error over stated σ: about 1 when the σ is honest.
    pub z_rms: f64,
}

/// The Monte-Carlo check of one synthetic entry.
#[derive(Debug, Clone, Serialize)]
pub struct McEntry {
    /// Entry id.
    pub id: String,
    /// Replicates calibrated.
    pub replicates: usize,
    /// Replicates whose scene or calibration failed, left out.
    pub failed: usize,
    /// Per parameter group.
    pub groups: Vec<McGroup>,
}

/// The pooled `error / σ` of one parameter group over the replicates.
#[derive(Debug, Clone, Serialize)]
pub struct McGroup {
    /// Group name.
    pub group: &'static str,
    /// Parameters in the group.
    pub parameters: usize,
    /// Values pooled: parameters times replicates.
    pub values: usize,
    /// RMS of error over stated σ: the empirical σ over the stated one,
    /// about 1 when the stated σ is honest.
    pub rms_z: f64,
    /// Share of the values within 2 stated σ of the truth (0.954 for a
    /// Gaussian error with an honest σ).
    pub within_2_sigma: f64,
}

/// One entry's calibration time.
#[derive(Debug, Clone, Serialize)]
pub struct SpeedEntry {
    /// Entry id.
    pub id: String,
    /// Problem type.
    pub problem: String,
    /// Views.
    pub views: usize,
    /// Features.
    pub features: usize,
    /// Per backend, in the order of the options.
    pub backends: Vec<BackendTiming>,
    /// The largest difference of a parameter between the first and each
    /// other backend, in units of the first one's stated σ.
    pub backend_max_abs_z: Option<f64>,
}

/// The wall-clock of one backend.
#[derive(Debug, Clone, Serialize)]
pub struct BackendTiming {
    /// Backend name.
    pub backend: String,
    /// Median, seconds.
    pub median_s: f64,
    /// Fastest, seconds.
    pub min_s: f64,
    /// Slowest, seconds.
    pub max_s: f64,
}

/// One view drawn over its images.
#[derive(Debug, Clone, Serialize)]
pub struct Overlay {
    /// Entry id.
    pub entry: String,
    /// View index.
    pub view: usize,
    /// SPDX licence of the images.
    pub licence: String,
    /// Attribution of the images.
    pub citation: Option<String>,
    /// Per camera.
    pub cameras: Vec<OverlayCamera>,
}

/// One camera's image of an overlay view.
#[derive(Debug, Clone, Serialize)]
pub struct OverlayCamera {
    /// Image path, relative to the page.
    pub img: String,
    /// Image `[width, height]`, pixels.
    pub image_size: [u32; 2],
    /// Observed corners, pixels, rounded to 1/1000 px.
    pub observed: Vec<[f64; 2]>,
    /// Observed minus projected, pixels, rounded to 1/1000 px.
    pub residual: Vec<[f64; 2]>,
}

/// Measure every entry of `entries` for the performance page.
///
/// # Errors
///
/// Fails when an entry cannot be loaded or calibrated, a measurement
/// fails, or an overlay names an unknown entry, an entry whose licence does
/// not allow redistribution, or an image that is missing or fails its
/// checksum.
pub fn performance_page(
    suite: &Suite,
    entries: &[&SuiteEntry],
    options: &PageOptions,
) -> Result<PerformancePage> {
    ensure!(options.repeats > 0, "repeats must be at least 1");
    let Some(&primary) = options.backends.first() else {
        bail!("at least one backend is needed");
    };
    let meta = page_meta(suite, options);
    let mut page = PerformancePage {
        meta,
        accuracy: Vec::new(),
        real: Vec::new(),
        uncertainty: Vec::new(),
        speed: Vec::new(),
        overlays: Vec::new(),
    };
    let mut exports = BTreeMap::new();
    for entry in entries {
        eprintln!("pages-perf: {}", entry.id);
        let set = load_observations(suite, &entry.id)?;
        let config = entry.config.as_ref();
        let export = set
            .input
            .calibrate(config, Some(primary))
            .with_context(|| format!("calibrate {}", entry.id))?;
        let image_sizes: Vec<[u32; 2]> = set.cameras.iter().map(|c| c.image_size).collect();
        let fit = fit_summary(&export, &image_sizes)?;

        let mut backends = Vec::new();
        let mut backend_max_abs_z: Option<f64> = None;
        for &backend in &options.backends {
            let mut times = Vec::with_capacity(options.repeats);
            let mut last = None;
            for _ in 0..options.repeats {
                let start = Instant::now();
                let result = set.input.calibrate(config, Some(backend))?;
                times.push(start.elapsed().as_secs_f64());
                last = Some(result);
            }
            if backend != primary
                && let Some(other) = last
            {
                let largest = parameter_changes(&export, &other)?
                    .iter()
                    .map(|c| c.z().abs())
                    .fold(0.0, f64::max);
                backend_max_abs_z = Some(backend_max_abs_z.unwrap_or(0.0).max(largest));
            }
            backends.push(timing(backend, &mut times));
        }
        page.speed.push(SpeedEntry {
            id: entry.id.clone(),
            problem: fit.problem.clone(),
            views: fit.views,
            features: fit.features,
            backends,
            backend_max_abs_z,
        });

        if entry.synthetic.is_some() {
            let truth = load_truth(suite, &entry.id)?;
            let parameters: Vec<ParameterError> = truth_errors(&export, &truth)?
                .iter()
                .map(parameter_error)
                .collect();
            let (rms_z, max_abs_z) = z_summary(parameters.iter().map(|p| p.z));
            page.accuracy.push(AccuracyEntry {
                id: entry.id.clone(),
                description: entry.description.clone(),
                fit,
                parameters,
                rms_z,
                max_abs_z,
            });
            if options.replicates > 0 {
                page.uncertainty
                    .push(monte_carlo(entry, options.replicates, primary)?);
            }
        } else {
            let cameras = calibrated_cameras(&export.to_string())?;
            let report = assess(&*cameras, &image_sizes, &QualityThresholds::default())?;
            let mut findings = Vec::new();
            let (mut passed, mut not_applicable) = (0, 0);
            for check in &report.checks {
                match snake(&check.status)?.as_str() {
                    "pass" => passed += 1,
                    "not_applicable" => not_applicable += 1,
                    status => findings.push(Finding {
                        kind: snake(&check.kind)?,
                        camera: check.camera,
                        status: status.to_string(),
                        message: check.message.clone(),
                    }),
                }
            }
            let measurement = match &entry.measure_board {
                Some(spec) => Some(measurement_summary(
                    &measure_board(&set, config, Some(primary), spec)
                        .with_context(|| format!("measure_board {}", entry.id))?,
                    spec.square_size_m,
                )),
                None => None,
            };
            page.real.push(RealEntry {
                id: entry.id.clone(),
                description: entry.description.clone(),
                licence: entry.licence.clone(),
                source_url: entry.source_url.clone(),
                fit,
                verdict: snake(&report.verdict)?,
                findings,
                checks_passed: passed,
                checks_not_applicable: not_applicable,
                measurement,
            });
        }
        exports.insert(entry.id.clone(), export);
    }

    for spec in &options.overlays {
        page.overlays.push(
            overlay(suite, &exports, spec, options)
                .with_context(|| format!("overlay {}:{}", spec.entry, spec.view))?,
        );
    }
    Ok(page)
}

/// A unit enum's serde name, e.g. `not_applicable`.
fn snake(value: &impl Serialize) -> Result<String> {
    match serde_json::to_value(value)? {
        Value::String(s) => Ok(s),
        other => bail!("expected a unit variant, got {other}"),
    }
}

fn timing(backend: SolverBackend, times: &mut [f64]) -> BackendTiming {
    let min_s = times.iter().copied().fold(f64::INFINITY, f64::min);
    let max_s = times.iter().copied().fold(0.0, f64::max);
    BackendTiming {
        backend: snake(&backend).unwrap_or_else(|_| format!("{backend:?}")),
        median_s: median(times).unwrap_or(f64::NAN),
        min_s,
        max_s,
    }
}

/// `(RMS, largest absolute value)` of `z`.
fn z_summary(z: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut n, mut sum_sq, mut max) = (0usize, 0.0, 0.0f64);
    for v in z {
        n += 1;
        sum_sq += v * v;
        max = max.max(v.abs());
    }
    let rms = if n == 0 {
        f64::NAN
    } else {
        (sum_sq / n as f64).sqrt()
    };
    (rms, max)
}

/// The label without its `cam<i>.` prefix.
fn local_label(label: &str) -> &str {
    label
        .strip_prefix("cam")
        .and_then(|rest| rest.split_once('.'))
        .filter(|(index, _)| index.parse::<usize>().is_ok())
        .map_or(label, |(_, local)| local)
}

/// The unit of a label and the factor from the result's unit to it.
pub(super) fn unit_of(label: &str) -> (&'static str, f64) {
    let local = local_label(label);
    let coordinate = local.rsplit('.').next().unwrap_or(local);
    match coordinate {
        "fx" | "fy" | "cx" | "cy" => ("px", 1.0),
        "rx" | "ry" | "rz" | "tilt_x" | "tilt_y" => ("mrad", 1e3),
        "tx" | "ty" | "tz" => ("mm", 1e3),
        "d" if local.starts_with("plane.") => ("mm", 1e3),
        _ => ("", 1.0),
    }
}

/// Whether the page lists the parameter before the others.
fn is_key(label: &str) -> bool {
    let local = local_label(label);
    matches!(
        local,
        "fx" | "fy" | "cx" | "cy" | "k1" | "k2" | "tilt_x" | "tilt_y" | "plane.d"
    ) || ["gripper_se3_cam.t", "gripper_se3_rig.t", "cam_se3_rig.t"]
        .iter()
        .any(|pose| local.starts_with(pose))
}

fn parameter_error(change: &ParameterChange) -> ParameterError {
    let (unit, scale) = unit_of(&change.label);
    ParameterError {
        label: change.label.clone(),
        unit,
        error: change.delta * scale,
        sigma: change.sigma * scale,
        z: change.z(),
        key: is_key(&change.label),
    }
}

/// The group of a parameter for the Monte-Carlo summary.
fn group_of(label: &str) -> &'static str {
    let local = local_label(label);
    let coordinate = local.rsplit('.').next().unwrap_or(local);
    if local.starts_with("plane.") {
        return "laser plane";
    }
    match coordinate {
        "fx" | "fy" | "cx" | "cy" => "focal length, principal point",
        "tilt_x" | "tilt_y" => "sensor tilt",
        "rx" | "ry" | "rz" => "pose rotation",
        "tx" | "ty" | "tz" => "pose translation",
        _ => "distortion",
    }
}

const GROUP_ORDER: [&str; 6] = [
    "focal length, principal point",
    "distortion",
    "sensor tilt",
    "pose rotation",
    "pose translation",
    "laser plane",
];

/// Calibrate `replicates` noise redraws of a synthetic entry's scene (draws
/// `1..=replicates`; draw 0 is the entry's own) and pool
/// each parameter group's `error / σ`.
fn monte_carlo(entry: &SuiteEntry, replicates: usize, backend: SolverBackend) -> Result<McEntry> {
    let scene = entry
        .synthetic
        .as_deref()
        .with_context(|| format!("entry {:?} is not synthetic", entry.id))?;
    let mut pooled: BTreeMap<&'static str, (BTreeSet<String>, Vec<f64>)> = BTreeMap::new();
    let mut failed = 0;
    for draw in 1..=replicates as u64 {
        let outcome = (|| -> Result<Vec<ParameterChange>> {
            let (set, truth) = synthesize_noise_draw(scene, draw)?;
            let export = set.input.calibrate(entry.config.as_ref(), Some(backend))?;
            truth_errors(&export, &truth)
        })();
        match outcome {
            Ok(changes) if !changes.is_empty() => {
                for c in changes {
                    let slot = pooled.entry(group_of(&c.label)).or_default();
                    slot.0.insert(c.label.clone());
                    slot.1.push(c.z());
                }
            }
            _ => failed += 1,
        }
    }
    let groups = GROUP_ORDER
        .iter()
        .filter_map(|group| {
            let (labels, z) = pooled.get(group)?;
            let (rms_z, _) = z_summary(z.iter().copied());
            let within = z.iter().filter(|v| v.abs() <= 2.0).count();
            Some(McGroup {
                group,
                parameters: labels.len(),
                values: z.len(),
                rms_z,
                within_2_sigma: within as f64 / z.len() as f64,
            })
        })
        .collect();
    Ok(McEntry {
        id: entry.id.clone(),
        replicates,
        failed,
        groups,
    })
}

/// One target feature's residual, read from an export.
struct TargetResidual {
    view: usize,
    camera: usize,
    observed: [f64; 2],
    /// `None` when the projection failed.
    projected: Option<[f64; 2]>,
}

/// The per-feature target residuals of an export.
fn target_residuals(export: &Value) -> Vec<TargetResidual> {
    let Some(items) = export
        .pointer("/diagnostics/per_feature_residuals/target")
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let pair = |v: Option<&Value>| -> Option<[f64; 2]> {
        let a = v?.as_array()?;
        Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
    };
    items
        .iter()
        .filter_map(|r| {
            Some(TargetResidual {
                view: usize::try_from(r.get("view")?.as_u64()?).ok()?,
                camera: usize::try_from(r.get("camera")?.as_u64()?).ok()?,
                observed: pair(r.get("observed_px"))?,
                projected: pair(r.get("projected_px")),
            })
        })
        .collect()
}

/// A camera's model as `projection + distortion [+ sensor]`.
fn model_name(camera: &Value) -> String {
    let kind = |slot: &str| {
        camera
            .pointer(&format!("/{slot}/type"))
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string()
    };
    let mut name = format!("{} + {}", kind("projection"), kind("distortion"));
    let sensor = kind("sensor");
    if sensor != "identity" {
        name.push_str(&format!(" + {sensor} sensor"));
    }
    name
}

fn fit_summary(export: &Value, image_sizes: &[[u32; 2]]) -> Result<FitSummary> {
    let problem = export
        .get("kind")
        .and_then(Value::as_str)
        .context("an export has a `kind`")?
        .to_string();
    let models: Vec<String> = match (export.get("cameras"), export.get("camera")) {
        (Some(Value::Array(cams)), _) => cams.iter().map(model_name).collect(),
        (_, Some(cam)) => vec![model_name(cam)],
        _ => bail!("the export has no camera"),
    };
    let residuals = target_residuals(export);
    let errors = |camera: Option<usize>| -> (usize, usize, f64, f64) {
        let mut views = BTreeSet::new();
        let (mut n, mut sum, mut sum_sq) = (0usize, 0.0, 0.0);
        for r in &residuals {
            if camera.is_some_and(|c| c != r.camera) {
                continue;
            }
            views.insert(r.view);
            if let Some(p) = r.projected {
                let e = (r.observed[0] - p[0]).hypot(r.observed[1] - p[1]);
                n += 1;
                sum += e;
                sum_sq += e * e;
            }
        }
        let n_f = n.max(1) as f64;
        (views.len(), n, sum / n_f, (sum_sq / n_f).sqrt())
    };
    let cameras = models
        .into_iter()
        .enumerate()
        .map(|(i, model)| {
            let (views, features, mean, rms) = errors(Some(i));
            CameraSummary {
                model,
                image_size: image_sizes.get(i).copied().unwrap_or([0, 0]),
                views,
                features,
                mean_reproj_px: mean,
                rms_reproj_px: rms,
            }
        })
        .collect();
    let (views, features, mean, rms) = errors(None);
    let noise_sigma_px = export
        .pointer("/uncertainty/noise")
        .and_then(Value::as_array)
        .and_then(|levels| {
            levels
                .iter()
                .find(|l| l.get("kind").and_then(Value::as_str) == Some("reprojection"))
        })
        .and_then(|l| l.get("sigma"))
        .and_then(Value::as_f64);
    Ok(FitSummary {
        problem,
        views,
        features,
        mean_reproj_px: mean,
        rms_reproj_px: rms,
        noise_sigma_px,
        cameras,
    })
}

fn measurement_summary(m: &BoardMeasurement, square_size: f64) -> MeasurementSummary {
    // A board declared with squares of 1 has no published size: its
    // lengths stay in squares. Any other is in metres, shown in mm.
    let (unit, scale) = if square_size == 1.0 {
        ("squares", 1.0)
    } else {
        ("mm", 1e3)
    };
    let mut plane: Vec<f64> = m.views.iter().map(|v| v.plane_rms * scale).collect();
    let plane_rms_max = plane.iter().copied().fold(0.0, f64::max);
    MeasurementSummary {
        unit,
        square: square_size * scale,
        calibration_views: m.calibration.views.len(),
        measured_views: m.views.len(),
        calibration_mean_reproj_px: m.calibration.mean_reproj_error,
        plane_rms_median: median(&mut plane).unwrap_or(f64::NAN),
        plane_rms_max,
        lengths: m
            .lengths
            .iter()
            .map(|l| {
                let length = l.squares as f64 * square_size;
                LengthRow {
                    squares: l.squares,
                    length: length * scale,
                    pairs: l.pairs,
                    mean_error: l.mean_error * scale,
                    rms_error: l.rms_error * scale,
                    rms_relative: l.rms_error / length,
                    mean_sigma: l.mean_sigma * scale,
                    z_rms: l.z_rms,
                }
            })
            .collect(),
    }
}

fn round3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

/// Copy an overlay view's images next to the page, after checking them
/// against the entry's fetch list, and collect its corners and residuals.
fn overlay(
    suite: &Suite,
    exports: &BTreeMap<String, Value>,
    spec: &OverlaySpec,
    options: &PageOptions,
) -> Result<Overlay> {
    let entry = suite
        .manifest
        .entries
        .iter()
        .find(|e| e.id == spec.entry)
        .with_context(|| format!("no suite entry {:?}", spec.entry))?;
    ensure!(
        REDISTRIBUTABLE.contains(&entry.licence.as_str()),
        "entry {:?} is licensed {}, which does not allow showing its images",
        entry.id,
        entry.licence
    );
    let export = exports
        .get(&entry.id)
        .with_context(|| format!("entry {:?} was not measured (see --only)", entry.id))?;
    let (images, (img_dir, img_rel)) = match (&options.images, &options.img_dir) {
        (Some(images), Some(img)) => (images, img),
        _ => bail!("an overlay needs --images and an output directory"),
    };
    let checksums = parse_checksums(
        &std::fs::read_to_string(suite.fetch_list_path(&entry.id))
            .with_context(|| format!("read the fetch list of {:?}", entry.id))?,
    )?;
    let set = load_observations(suite, &entry.id)?;
    ensure!(
        spec.files.len() == set.cameras.len(),
        "{} files for {} cameras",
        spec.files.len(),
        set.cameras.len()
    );
    let residuals = target_residuals(export);
    std::fs::create_dir_all(img_dir)?;
    let mut cameras = Vec::new();
    for (camera, file) in spec.files.iter().enumerate() {
        let rel = safe_relative_path(file)?;
        let expected = checksums
            .get(file.as_str())
            .with_context(|| format!("{file} is not in the fetch list"))?;
        let source = images.join(&entry.id).join(&rel);
        let bytes = std::fs::read(&source).with_context(|| {
            format!(
                "read {} (download it with `calib-bench suite fetch --only {}`)",
                source.display(),
                entry.id
            )
        })?;
        ensure!(
            &sha256_hex(&bytes) == expected,
            "{} does not match its checksum",
            source.display()
        );
        let name = format!(
            "{}_{}",
            entry.id,
            Path::new(file)
                .file_name()
                .and_then(|n| n.to_str())
                .context("an image file name")?
        );
        std::fs::write(img_dir.join(&name), &bytes)?;
        let (mut observed, mut residual) = (Vec::new(), Vec::new());
        for r in &residuals {
            if r.view != spec.view || r.camera != camera {
                continue;
            }
            let Some(p) = r.projected else { continue };
            let o = r.observed;
            observed.push([round3(o[0]), round3(o[1])]);
            residual.push([round3(o[0] - p[0]), round3(o[1] - p[1])]);
        }
        ensure!(
            !observed.is_empty(),
            "camera {camera} has no corners in view {}",
            spec.view
        );
        cameras.push(OverlayCamera {
            img: format!("{img_rel}/{name}"),
            image_size: set.cameras[camera].image_size,
            observed,
            residual,
        });
    }
    Ok(Overlay {
        entry: entry.id.clone(),
        view: spec.view,
        licence: entry.licence.clone(),
        citation: entry.citation.clone(),
        cameras,
    })
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn cpu_model() -> String {
    if let Some(cpu) = command_output("sysctl", &["-n", "machdep.cpu.brand_string"]) {
        return cpu;
    }
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo")
        && let Some(line) = info.lines().find(|l| l.starts_with("model name"))
        && let Some((_, name)) = line.split_once(':')
    {
        return name.trim().to_string();
    }
    std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| std::env::consts::ARCH.to_string())
}

fn os_name() -> String {
    if let Some(version) = command_output("sw_vers", &["-productVersion"]) {
        return format!("macOS {version}");
    }
    command_output("uname", &["-sr"]).unwrap_or_else(|| std::env::consts::OS.to_string())
}

fn load_average() -> Option<f64> {
    if let Ok(text) = std::fs::read_to_string("/proc/loadavg") {
        return text.split_whitespace().next()?.parse().ok();
    }
    // `{ 1.23 4.56 7.89 }` on macOS.
    command_output("sysctl", &["-n", "vm.loadavg"])?
        .trim_matches(|c| c == '{' || c == '}' || c == ' ')
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// `YYYY-MM-DD` of the UTC day `days` after 1970-01-01 (Howard Hinnant's
/// civil-from-days).
fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// This machine, this build and today.
pub(crate) fn machine_meta() -> MachineMeta {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| (d.as_secs() / 86_400) as i64);
    let sha = command_output("git", &["rev-parse", "--short=8", "HEAD"])
        .unwrap_or_else(|| "unknown".into());
    let dirty = command_output("git", &["status", "--porcelain", "--untracked-files=no"]).is_some();
    MachineMeta {
        version: env!("CARGO_PKG_VERSION").to_string(),
        git_sha: if dirty { format!("{sha}-dirty") } else { sha },
        generated: civil_date(days),
        cpu: cpu_model(),
        cores: std::thread::available_parallelism().map_or(1, usize::from),
        os: os_name(),
        rustc: command_output("rustc", &["--version"]).unwrap_or_else(|| "unknown".into()),
        load_average: load_average(),
    }
}

fn page_meta(suite: &Suite, options: &PageOptions) -> PageMeta {
    PageMeta {
        machine: machine_meta(),
        suite_version: suite.manifest.suite_version.clone(),
        repeats: options.repeats,
        replicates: options.replicates,
        backends: options
            .backends
            .iter()
            .map(|b| snake(b).unwrap_or_else(|_| format!("{b:?}")))
            .collect(),
        command: options.command.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_civil_utc_days() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(11_016), "2000-02-29");
        assert_eq!(civil_date(20_787), "2026-11-30");
    }

    #[test]
    fn labels_get_display_units_and_groups() {
        assert_eq!(unit_of("cam1.fx"), ("px", 1.0));
        assert_eq!(unit_of("gripper_se3_cam.rx"), ("mrad", 1e3));
        assert_eq!(unit_of("cam1.cam_se3_rig.tz"), ("mm", 1e3));
        assert_eq!(unit_of("cam0.plane.d"), ("mm", 1e3));
        assert_eq!(unit_of("plane.nx"), ("", 1.0));
        assert_eq!(unit_of("k1"), ("", 1.0));
        assert_eq!(group_of("cam1.k2"), "distortion");
        assert_eq!(group_of("tilt_x"), "sensor tilt");
        assert_eq!(group_of("cam1.plane.d"), "laser plane");
        assert!(is_key("cam1.cam_se3_rig.tx"));
        assert!(!is_key("cam1.cam_se3_rig.rx"));
        assert!(!is_key("p1"));
    }

    #[test]
    fn overlay_specs_parse() {
        let spec: OverlaySpec = "opencv_stereo:0:left01.jpg,right01.jpg".parse().unwrap();
        assert_eq!(spec.entry, "opencv_stereo");
        assert_eq!(spec.view, 0);
        assert_eq!(spec.files, ["left01.jpg", "right01.jpg"]);
        assert!("opencv_stereo:0".parse::<OverlaySpec>().is_err());
        assert!("opencv_stereo:x:a.jpg".parse::<OverlaySpec>().is_err());
    }

    #[test]
    fn replicates_redraw_a_synthetic_scene() {
        let scene = "planar_intrinsics/pinhole/small/n0.1/clean";
        let (own, _) = synthesize_noise_draw(scene, 0).unwrap();
        let (again, _) = synthesize_noise_draw(scene, 1).unwrap();
        let (same, _) = synthesize_noise_draw(scene, 1).unwrap();
        let json = |s: &super::super::ObservationSet| serde_json::to_string(s).unwrap();
        assert_ne!(json(&own), json(&again));
        assert_eq!(json(&again), json(&same));
    }
}
