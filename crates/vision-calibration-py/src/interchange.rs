//! Calibrations as OpenCV, ROS and Kalibr files.

use pyo3::prelude::*;
use pythonize::pythonize;
use serde::Serialize;
use vision_calibration::interchange::{
    InterchangeError, InterchangeExportOptions, InterchangeFile, InterchangeFormat,
    InterchangeImportOptions, export_calibration, export_run, import_seed,
};

use crate::validation::value_err;
use crate::{parse_cameras, parse_payload, runtime_err};

fn interchange_err(err: InterchangeError) -> PyErr {
    value_err(err.to_string())
}

fn payload(py: Python<'_>, value: &impl Serialize) -> PyResult<Py<PyAny>> {
    let output = pythonize(py, value)
        .map_err(|err| runtime_err(format!("failed to convert the files to Python: {err}")))?;
    Ok(output.unbind())
}

/// The cameras of a calibration export in the format of another tool: the
/// `InterchangeFiles` payload.
///
/// Raises
/// ------
/// ValueError
///     If the format cannot hold a camera exactly, an id cannot name a file
///     or repeats, or the ids or sizes are not one per camera.
/// TypeError
///     If `export` is not a calibration export or `format` not a format.
#[pyfunction]
fn interchange_export_calibration(
    py: Python<'_>,
    export: &Bound<'_, PyAny>,
    camera_ids: Vec<String>,
    image_sizes: &Bound<'_, PyAny>,
    format: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let image_sizes: Vec<[u32; 2]> = parse_payload(image_sizes, "image_sizes")?;
    let format: InterchangeFormat = parse_payload(format, "format")?;
    let export = parse_cameras(export, "export")?;
    let files = export_calibration(
        export.as_ref(),
        &camera_ids,
        &image_sizes,
        format,
        &InterchangeExportOptions::new(),
    )
    .map_err(interchange_err)?;
    payload(py, &files)
}

/// The cameras of a project's run in the format of another tool: the
/// `InterchangeFiles` payload.
///
/// Raises
/// ------
/// ValueError
///     If the path is not a run, its record does not name its cameras or
///     their image sizes, or the format cannot hold a camera exactly.
/// TypeError
///     If `format` is not a format.
#[pyfunction]
fn interchange_export_run(
    py: Python<'_>,
    run: std::path::PathBuf,
    format: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let format: InterchangeFormat = parse_payload(format, "format")?;
    let files = py
        .detach(|| export_run(&run, format, &InterchangeExportOptions::new()))
        .map_err(interchange_err)?;
    payload(py, &files)
}

/// The seed of the cameras in another tool's files: the `ImportedSeed`
/// payload. `files` are `InterchangeFile` payloads, `options` an
/// `InterchangeImportOptions` one.
///
/// Raises
/// ------
/// ValueError
///     If a file does not state a camera this library has, or leaves open
///     what `options` do not state.
/// TypeError
///     If an argument does not have its payload's shape.
#[pyfunction]
fn interchange_import_seed(
    py: Python<'_>,
    files: &Bound<'_, PyAny>,
    format: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let files: Vec<InterchangeFile> = parse_payload(files, "files")?;
    let format: InterchangeFormat = parse_payload(format, "format")?;
    let options: InterchangeImportOptions = parse_payload(options, "options")?;
    let import = import_seed(&files, format, &options).map_err(interchange_err)?;
    payload(py, &import)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(interchange_export_calibration, m)?)?;
    m.add_function(wrap_pyfunction!(interchange_export_run, m)?)?;
    m.add_function(wrap_pyfunction!(interchange_import_seed, m)?)?;
    Ok(())
}
