//! Manifest-driven runs: the dataset sniffer, the manifest loader and the
//! `build_*_input` converters of the dataset runner, plus the bridge that
//! lets a Python object serve as the runner's laser-line extractor.

use std::path::{Path, PathBuf};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;
use serde::Serialize;
use vision_calibration::core::{CameraParams, Pt2};
use vision_calibration::dataset::{
    DatasetSpec, LaserExtractionSpec, LaserScanAxis, samples, sniff_folder as rust_sniff,
    sniff_folder_report as rust_sniff_report,
};
use vision_calibration::dataset_runner::{self as runner, Detection, LaserPixelExtractor};
use vision_calibration::detect::GrayImageView;
use vision_calibration::device_seed::DeviceSeed;

use crate::control::PyRunControl;
use crate::detect::{DetailParts, PyFsDetectionCache, detail_parts};
use crate::errors::{calib_err, fetch_err, run_err, sniff_err};
use crate::parse_payload;
use crate::session::to_py;
use crate::validation::{array_rows, reject_non_finite, value_err};
use vision_calibration::control::RunControl;

fn load_manifest_file(path: &Path) -> PyResult<DatasetSpec> {
    DatasetSpec::from_path(path).map_err(|err| value_err(err.to_string()))
}

/// A manifest path (its directory is the base directory unless `base_dir`
/// says otherwise) or a `DatasetSpec` payload (then `base_dir` is required).
fn resolve_manifest(
    manifest: &Bound<'_, PyAny>,
    base_dir: Option<PathBuf>,
) -> PyResult<(DatasetSpec, PathBuf)> {
    if let Ok(path) = manifest.extract::<PathBuf>() {
        let spec = load_manifest_file(&path)?;
        let base = base_dir.unwrap_or_else(|| match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        });
        return Ok((spec, base));
    }
    reject_non_finite("manifest", manifest)?;
    let spec: DatasetSpec = pythonize::depythonize(manifest)
        .map_err(|err| value_err(format!("invalid manifest: {err}")))?;
    let base = base_dir.ok_or_else(|| {
        value_err("base_dir is required when the manifest is a mapping rather than a file")
    })?;
    Ok((spec, base))
}

/// A Python object with a `name` and an `extract(image, spec)` method, as the
/// runner's laser-line extractor. `extract` receives the (ROI-cropped)
/// grayscale image as a `(H, W)` `uint8` array and the manifest's `laser`
/// section, and returns `(N, 2)` `float64` pixels.
pub(crate) struct PyLaserExtractor {
    name: String,
    object: Py<PyAny>,
}

impl PyLaserExtractor {
    pub(crate) fn new(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        let name: String = object.getattr("name")?.extract()?;
        Ok(Self {
            name,
            object: object.clone().unbind(),
        })
    }

    fn call(
        &self,
        image: GrayImageView<'_>,
        spec: &LaserExtractionSpec,
    ) -> PyResult<Vec<[f64; 2]>> {
        Python::attach(|py| {
            let (w, h) = (image.width() as usize, image.height() as usize);
            let array = PyArray1::from_slice(py, image.pixels()).reshape([h, w])?;
            let spec = to_py(py, spec)?;
            let out = self.object.call_method1(py, "extract", (array, spec))?;
            let points: PyReadonlyArray2<'_, f64> = out.extract(py)?;
            array_rows(
                &points,
                2,
                &format!("the output of laser extractor {:?}", self.name),
            )?;
            let slice = points.as_slice()?;
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(value_err(format!(
                    "the output of laser extractor {:?} contains non-finite coordinates",
                    self.name
                )));
            }
            Ok(slice.as_chunks::<2>().0.to_vec())
        })
    }
}

impl LaserPixelExtractor for PyLaserExtractor {
    fn name(&self) -> &str {
        &self.name
    }

    fn extract(
        &self,
        image: GrayImageView<'_>,
        spec: &LaserExtractionSpec,
    ) -> Result<Vec<[f64; 2]>, Box<dyn std::error::Error + Send + Sync>> {
        self.call(image, spec).map_err(|err| err.to_string().into())
    }
}

/// Run a converter or the whole runner with the GIL released: against the
/// given cache, refreshing it when `force_redetect` is set, or with no cache
/// at all; reporting to `progress` and stopping on Ctrl-C (see
/// [`PyRunControl`]). A failure maps through `map_err`.
fn convert<T: Send, E: Send>(
    py: Python<'_>,
    cache: Option<PyRef<'_, PyFsDetectionCache>>,
    force_redetect: bool,
    progress: Option<Py<PyAny>>,
    build: impl FnOnce(Detection<'_>, &RunControl) -> Result<T, E> + Send,
    map_err: impl FnOnce(E) -> PyErr,
) -> PyResult<T> {
    let control = PyRunControl::new(progress);
    let run = control.control();
    let result = match &cache {
        Some(cache) => {
            let cache = cache.inner();
            let detection = if force_redetect {
                Detection::Refresh(cache)
            } else {
                Detection::Cached(cache)
            };
            py.detach(|| build(detection, run))
        }
        None => py.detach(|| build(Detection::Uncached, run)),
    };
    control.finish(result, map_err)
}

/// Inspect a dataset folder and return a best-effort `DatasetSpec` payload.
#[pyfunction]
pub(crate) fn sniff_folder(py: Python<'_>, root: PathBuf) -> PyResult<Py<PyAny>> {
    let spec = rust_sniff(&root).map_err(|err| sniff_err(py, err))?;
    to_py(py, &spec)
}

/// Inspect a dataset folder and return a `SniffReport` payload: the draft,
/// the other readings of its layout and notes.
#[pyfunction]
pub(crate) fn sniff_folder_report(py: Python<'_>, root: PathBuf) -> PyResult<Py<PyAny>> {
    let report = rust_sniff_report(&root).map_err(|err| sniff_err(py, err))?;
    to_py(py, &report)
}

/// The sample datasets: one dict per sample (`id`, `title`, `description`,
/// `licence`, `citation`, `source_url`).
#[pyfunction]
pub(crate) fn sample_catalogue(py: Python<'_>) -> PyResult<Py<PyAny>> {
    #[derive(Serialize)]
    struct Entry<'a> {
        id: &'a str,
        title: &'a str,
        description: &'a str,
        licence: &'a str,
        citation: &'a str,
        source_url: &'a str,
    }
    let entries: Vec<Entry<'_>> = samples::catalogue()
        .iter()
        .map(|s| Entry {
            id: &s.id,
            title: s.title(),
            description: &s.description,
            licence: &s.licence,
            citation: &s.citation,
            source_url: &s.source_url,
        })
        .collect();
    to_py(py, &entries)
}

/// Download the sample `id` into `cache` (the default cache directory when
/// `None`), verify it and return the path of its manifest.
#[pyfunction]
#[pyo3(signature = (id, cache=None))]
pub(crate) fn fetch_sample(
    py: Python<'_>,
    id: String,
    cache: Option<PathBuf>,
) -> PyResult<PathBuf> {
    let cache = match cache {
        Some(dir) => dir,
        None => samples::default_cache_dir().map_err(fetch_err)?,
    };
    py.detach(|| samples::fetch(&id, &cache)).map_err(fetch_err)
}

/// The directory samples are fetched into when no cache is given.
#[pyfunction]
pub(crate) fn sample_cache_dir() -> PyResult<PathBuf> {
    samples::default_cache_dir().map_err(fetch_err)
}

/// Each camera's image size `[width, height]` in pixels, in camera order.
#[pyfunction]
#[pyo3(signature = (manifest, base_dir=None))]
pub(crate) fn camera_image_sizes(
    py: Python<'_>,
    manifest: &Bound<'_, PyAny>,
    base_dir: Option<PathBuf>,
) -> PyResult<Vec<[u32; 2]>> {
    let (spec, base) = resolve_manifest(manifest, base_dir)?;
    py.detach(|| runner::camera_image_sizes(&spec, &base))
        .map_err(|err| run_err(py, err))
}

/// Every file a run of the manifest reads, sorted: images, laser frames, the
/// robot pose file and the upstream calibration. No file is read.
#[pyfunction]
#[pyo3(signature = (manifest, base_dir=None))]
pub(crate) fn input_files(
    py: Python<'_>,
    manifest: &Bound<'_, PyAny>,
    base_dir: Option<PathBuf>,
) -> PyResult<Vec<PathBuf>> {
    let (spec, base) = resolve_manifest(manifest, base_dir)?;
    py.detach(|| runner::input_files(&spec, &base))
        .map_err(|err| run_err(py, err))
}

/// Run the `vcal` command line on `argv` (the program name first) and
/// return its exit status. Output goes to the process's standard output and
/// error; Ctrl-C stops a run, which returns the interrupt status (130).
#[pyfunction]
pub(crate) fn vcal_main(py: Python<'_>, argv: Vec<std::ffi::OsString>) -> u8 {
    let control = PyRunControl::new(None);
    let status = py.detach(|| vision_calibration_cli::run(argv, control.control()));
    // The interrupt is the exit status here, not an exception.
    let _ = control.finish(Ok::<(), PyErr>(()), |err| err);
    status
}

/// Read a manifest file (TOML or JSON) and return its `DatasetSpec` payload.
#[pyfunction]
pub(crate) fn load_manifest(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
    to_py(py, &load_manifest_file(&path)?)
}

/// The payload of a converter's run result. `laser_paths` is present for the
/// laser converters only.
#[derive(Serialize)]
struct RunOutput<'a, I, P> {
    input: &'a I,
    view_paths: &'a P,
    #[serde(skip_serializing_if = "Option::is_none")]
    laser_paths: Option<&'a P>,
    usable_views: usize,
    total_views: usize,
    rejected: Vec<RejectedOutput<'a>>,
}

/// A detection the runner left out, with its reason in snake case.
#[derive(Serialize)]
struct RejectedOutput<'a> {
    camera: usize,
    path: &'a Path,
    reason: &'static str,
}

fn rejected_output(rejected: &[runner::RejectedDetection]) -> Vec<RejectedOutput<'_>> {
    rejected
        .iter()
        .map(|r| RejectedOutput {
            camera: r.camera,
            path: &r.path,
            reason: reject_reason_name(r.reason),
        })
        .collect()
}

/// The Python name of a `RejectReason`: its Rust variant in snake case.
fn reject_reason_name(reason: runner::RejectReason) -> &'static str {
    match reason {
        runner::RejectReason::TooFewFeatures => "too_few_features",
        runner::RejectReason::PartialChessboard => "partial_chessboard",
        runner::RejectReason::TurnedChessboard => "turned_chessboard",
        runner::RejectReason::AmbiguousChessboardTurn => "ambiguous_chessboard_turn",
        runner::RejectReason::Excluded => "excluded",
        // `RejectReason` is `#[non_exhaustive]`; a reason added upstream
        // shows as "other" until it is named here.
        _ => "other",
    }
}

/// Bind a converter whose run result carries `view_paths` and no laser
/// images.
macro_rules! target_converter {
    ($name:ident) => {
        #[doc = concat!("`dataset_runner::", stringify!($name), "`.")]
        #[pyfunction]
        #[pyo3(signature = (manifest, base_dir=None, cache=None, force_redetect=false, progress=None))]
        pub(crate) fn $name(
            py: Python<'_>,
            manifest: &Bound<'_, PyAny>,
            base_dir: Option<PathBuf>,
            cache: Option<PyRef<'_, PyFsDetectionCache>>,
            force_redetect: bool,
            progress: Option<Py<PyAny>>,
        ) -> PyResult<Py<PyAny>> {
            let (spec, base) = resolve_manifest(manifest, base_dir)?;
            let run = convert(
                py,
                cache,
                force_redetect,
                progress,
                |detection, control| runner::$name(&spec, &base, detection, control),
                |err| run_err(py, err),
            )?;
            to_py(
                py,
                &RunOutput {
                    input: &run.input,
                    view_paths: &run.view_paths,
                    laser_paths: None,
                    usable_views: run.usable_views,
                    total_views: run.total_views,
                    rejected: rejected_output(&run.rejected),
                },
            )
        }
    };
}

/// Bind a laser converter, whose run result also carries `laser_paths`.
macro_rules! laser_converter {
    ($name:ident) => {
        #[doc = concat!("`dataset_runner::", stringify!($name), "`.")]
        #[pyfunction]
        #[pyo3(signature = (manifest, laser_extractor, base_dir=None, cache=None, force_redetect=false, progress=None))]
        #[allow(clippy::too_many_arguments)] // The Python keyword arguments.
        pub(crate) fn $name(
            py: Python<'_>,
            manifest: &Bound<'_, PyAny>,
            laser_extractor: &Bound<'_, PyAny>,
            base_dir: Option<PathBuf>,
            cache: Option<PyRef<'_, PyFsDetectionCache>>,
            force_redetect: bool,
            progress: Option<Py<PyAny>>,
        ) -> PyResult<Py<PyAny>> {
            let (spec, base) = resolve_manifest(manifest, base_dir)?;
            let extractor = PyLaserExtractor::new(laser_extractor)?;
            let run = convert(
                py,
                cache,
                force_redetect,
                progress,
                |detection, control| runner::$name(&spec, &base, detection, &extractor, control),
                |err| run_err(py, err),
            )?;
            to_py(
                py,
                &RunOutput {
                    input: &run.input,
                    view_paths: &run.view_paths,
                    laser_paths: Some(&run.laser_paths),
                    usable_views: run.usable_views,
                    total_views: run.total_views,
                    rejected: rejected_output(&run.rejected),
                },
            )
        }
    };
}

/// The result of `calibrate_dataset`: the export (which names its problem in
/// `kind`) and what detection kept.
#[derive(Serialize)]
struct DatasetOutput<'a> {
    export: &'a runner::CalibrationExport,
    image_sizes: &'a [[u32; 2]],
    usable_views: usize,
    total_views: usize,
    rejected: Vec<RejectedOutput<'a>>,
    first_pass: Option<&'a runner::FirstPass>,
}

/// Map a `CalibrateDatasetError`: a runner error as `RunError`, a config
/// for another topology or a missing laser extractor as `ValueError`, a
/// calibration error as `calib_err` does.
fn dataset_err(py: Python<'_>, err: runner::CalibrateDatasetError) -> PyErr {
    use runner::CalibrateDatasetError as E;
    match err {
        E::Run(err) => run_err(py, err),
        E::Calibration(err) => calib_err("calibration failed", err),
        // `Cancelled` is normally replaced by the exception the progress
        // callable raised or the Ctrl-C that cancelled the token.
        E::Cancelled => PyKeyboardInterrupt::new_err("cancelled"),
        other => value_err(other.to_string()),
    }
}

/// `dataset_runner::DatasetRun`: the manifest's topology picks the converter
/// and the problem; `config` is that problem's config payload, tagged as
/// `config_topology` when the caller knows it (a mismatch with the manifest
/// is an error) and otherwise taken for the manifest's own; a `seed` payload
/// (a `DeviceSeed`) starts the run from it.
#[pyfunction]
#[pyo3(signature = (manifest, config=None, config_topology=None, base_dir=None, cache=None, force_redetect=false, laser_extractor=None, progress=None, seed=None))]
#[allow(clippy::too_many_arguments)] // The Python keyword arguments.
pub(crate) fn calibrate_dataset(
    py: Python<'_>,
    manifest: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyAny>>,
    config_topology: Option<String>,
    base_dir: Option<PathBuf>,
    cache: Option<PyRef<'_, PyFsDetectionCache>>,
    force_redetect: bool,
    laser_extractor: Option<&Bound<'_, PyAny>>,
    progress: Option<Py<PyAny>>,
    seed: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let (spec, base) = resolve_manifest(manifest, base_dir)?;
    let seed: Option<DeviceSeed> = seed
        .filter(|seed| !seed.is_none())
        .map(|seed| parse_payload(seed, "seed"))
        .transpose()?;
    let config = match config {
        Some(config) if !config.is_none() => {
            reject_non_finite("config", config)?;
            let topology = match config_topology {
                Some(name) => name,
                None => serde_json::to_value(spec.topology)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .ok_or_else(|| value_err("the manifest's topology has no name"))?,
            };
            let payload: serde_json::Value = parse_payload(config, "config")?;
            let tagged = serde_json::json!({ "topology": topology, "config": payload });
            let config: runner::CalibrationConfig = serde_json::from_value(tagged)
                .map_err(|err| value_err(format!("invalid config: {err}")))?;
            Some(config)
        }
        _ => None,
    };
    let extractor = laser_extractor
        .filter(|object| !object.is_none())
        .map(PyLaserExtractor::new)
        .transpose()?;
    let control = PyRunControl::new(progress);
    let run_control = control.control();
    let cache = cache.as_ref().map(|cache| cache.inner());
    let result = py.detach(|| {
        let mut run = runner::DatasetRun::new(spec, base).control(run_control);
        if let Some(cache) = cache {
            run = run.cache(cache);
        }
        if force_redetect {
            run = run.force_redetect();
        }
        if let Some(config) = config {
            run = run.config(config);
        }
        if let Some(seed) = &seed {
            run = run.seed(seed);
        }
        if let Some(extractor) = &extractor {
            run = run.laser_extractor(extractor);
        }
        run.calibrate()
    });
    let run = control.finish(result, |err| dataset_err(py, err))?;
    to_py(
        py,
        &DatasetOutput {
            export: &run.export,
            image_sizes: &run.image_sizes,
            usable_views: run.usable_views,
            total_views: run.total_views,
            rejected: rejected_output(&run.rejected),
            first_pass: run.first_pass.as_ref(),
        },
    )
}

/// `CalibrationConfig::patched`: the default config of `topology` with the
/// `ConfigPatch` `patch` (a mapping of the config's fields) applied and
/// checked; returns the config payload.
#[pyfunction]
pub(crate) fn patched_config(
    py: Python<'_>,
    topology: String,
    patch: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let topology: vision_calibration::dataset::ProblemKind =
        serde_json::from_value(serde_json::Value::String(topology.clone()))
            .map_err(|_| value_err(format!("unknown topology {topology:?}")))?;
    reject_non_finite("patch", patch)?;
    let patch: runner::ConfigPatch = parse_payload(patch, "patch")?;
    let config = runner::CalibrationConfig::patched(topology, &patch)
        .map_err(|err| value_err(format!("invalid config patch: {err}")))?;
    let tagged = serde_json::to_value(&config)
        .map_err(|err| value_err(format!("config serialization failed: {err}")))?;
    to_py(py, &tagged["config"])
}

/// `dataset_runner::detection_detail`: the detail of a run's detection of
/// camera `camera`'s image `image`, through the run's cache; with a `lens`
/// (a `CameraParams` payload), `detection_detail_through`.
#[pyfunction]
#[pyo3(signature = (manifest, camera, image, base_dir=None, cache=None, force_redetect=false, lens=None))]
#[allow(clippy::too_many_arguments)] // The Python keyword arguments.
pub(crate) fn detection_detail<'py>(
    py: Python<'py>,
    manifest: &Bound<'py, PyAny>,
    camera: usize,
    image: PathBuf,
    base_dir: Option<PathBuf>,
    cache: Option<PyRef<'py, PyFsDetectionCache>>,
    force_redetect: bool,
    lens: Option<&Bound<'py, PyAny>>,
) -> PyResult<DetailParts<'py>> {
    let (spec, base) = resolve_manifest(manifest, base_dir)?;
    let lens: Option<CameraParams> = lens.map(|l| parse_payload(l, "lens")).transpose()?;
    let detail = convert(
        py,
        cache,
        force_redetect,
        None,
        |detection, _| match &lens {
            None => runner::detection_detail(&spec, &base, camera, &image, detection),
            Some(lens) => {
                runner::detection_detail_through(&spec, &base, camera, &image, detection, lens)
            }
        },
        |err| run_err(py, err),
    )?;
    detail_parts(py, &detail)
}

/// `dataset_runner::cached_detection`: what `cache` holds for camera
/// `camera`'s image `image`, `{"feature_count", "detail_outcome"}`, or
/// `None` when a run would detect it; with a `lens`,
/// `cached_detection_through`.
#[pyfunction]
#[pyo3(signature = (manifest, camera, image, cache, base_dir=None, lens=None))]
pub(crate) fn cached_detection(
    py: Python<'_>,
    manifest: &Bound<'_, PyAny>,
    camera: usize,
    image: PathBuf,
    cache: PyRef<'_, PyFsDetectionCache>,
    base_dir: Option<PathBuf>,
    lens: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    #[derive(serde::Serialize)]
    struct Cached {
        feature_count: usize,
        detail_outcome: Option<vision_calibration::detect::DetectionOutcome>,
    }
    let (spec, base) = resolve_manifest(manifest, base_dir)?;
    let store = cache.inner().clone();
    let lens: Option<CameraParams> = lens.map(|l| parse_payload(l, "lens")).transpose()?;
    let cached = py
        .detach(|| match &lens {
            None => runner::cached_detection(&spec, &base, camera, &image, &store),
            Some(lens) => {
                runner::cached_detection_through(&spec, &base, camera, &image, &store, lens)
            }
        })
        .map_err(|err| run_err(py, err))?;
    to_py(
        py,
        &cached.map(|c| Cached {
            feature_count: c.feature_count,
            detail_outcome: c.detail_outcome,
        }),
    )
}

/// `dataset_runner::correct_pattern_shift` on `(N, 2)` points and a `(H, W)`
/// `uint8` target image.
#[pyfunction]
pub(crate) fn correct_pattern_shift<'py>(
    py: Python<'py>,
    laser_pixels: PyReadonlyArray2<'py, f64>,
    target_image: PyReadonlyArray2<'py, u8>,
    scan_axis: &Bound<'py, PyAny>,
    line_sigma_px: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let count = array_rows(&laser_pixels, 2, "laser_pixels")?;
    let axis: LaserScanAxis = parse_payload(scan_axis, "scan_axis")?;
    let shape = target_image.shape();
    let width = u32::try_from(shape[1]).map_err(|_| value_err("target_image is too wide"))?;
    let height = u32::try_from(shape[0]).map_err(|_| value_err("target_image is too tall"))?;
    let gray = GrayImageView::new(width, height, target_image.as_slice()?)
        .map_err(|e| value_err(e.to_string()))?;
    let points: Vec<Pt2> = laser_pixels
        .as_slice()?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| Pt2::new(p[0], p[1]))
        .collect();
    let corrected = runner::correct_pattern_shift(&points, gray, axis, line_sigma_px)
        .map_err(|e| value_err(e.to_string()))?;
    let flat: Vec<f64> = corrected.iter().flat_map(|p| [p.x, p.y]).collect();
    PyArray1::from_vec(py, flat).reshape([count, 2])
}

target_converter!(build_planar_input);
target_converter!(build_single_cam_handeye_input);
target_converter!(build_rig_extrinsics_input);
target_converter!(build_rig_handeye_input);
laser_converter!(build_laserline_device_input);
laser_converter!(build_rig_laserline_device_input);
laser_converter!(build_rig_handeye_laserline_input);

/// Register the dataset functions on the extension module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sniff_folder, m)?)?;
    m.add_function(wrap_pyfunction!(sniff_folder_report, m)?)?;
    m.add_function(wrap_pyfunction!(load_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(camera_image_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(input_files, m)?)?;
    m.add_function(wrap_pyfunction!(detection_detail, m)?)?;
    m.add_function(wrap_pyfunction!(cached_detection, m)?)?;
    m.add_function(wrap_pyfunction!(correct_pattern_shift, m)?)?;
    m.add_function(wrap_pyfunction!(vcal_main, m)?)?;
    m.add_function(wrap_pyfunction!(sample_catalogue, m)?)?;
    m.add_function(wrap_pyfunction!(fetch_sample, m)?)?;
    m.add_function(wrap_pyfunction!(sample_cache_dir, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(patched_config, m)?)?;
    m.add_function(wrap_pyfunction!(build_planar_input, m)?)?;
    m.add_function(wrap_pyfunction!(build_single_cam_handeye_input, m)?)?;
    m.add_function(wrap_pyfunction!(build_rig_extrinsics_input, m)?)?;
    m.add_function(wrap_pyfunction!(build_rig_handeye_input, m)?)?;
    m.add_function(wrap_pyfunction!(build_laserline_device_input, m)?)?;
    m.add_function(wrap_pyfunction!(build_rig_laserline_device_input, m)?)?;
    m.add_function(wrap_pyfunction!(build_rig_handeye_laserline_input, m)?)?;
    Ok(())
}
