//! JavaScript bindings of `vision-calibration`, for a browser or Node.
//!
//! ```text
//! wasm-pack build crates/vision-calibration-wasm --target web --profile wasm
//! ```
//!
//! Values cross as the JSON the library reads and writes everywhere else: the
//! dataset manifest's `target` and `detector` sections, a workflow's input and
//! config, its export. An error of the library is thrown as a JavaScript
//! `Error` with the library's message.
//!
//! The feature `detect`, on by default, holds `detectTarget`. The npm package
//! `@vitavision/calibration` is built without it.

use vision_calibration::interchange::{InterchangeExportOptions, export_calibration};
use vision_calibration::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsExport, PlanarIntrinsicsProblem, run_calibration,
};
use vision_calibration::session::CalibrationSession;
use wasm_bindgen::prelude::*;

/// The types of the JSON, generated from the library's JSON Schemas by
/// `bun run generate:wasm-types` in `apps/studio`.
#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = include_str!("types.d.ts");

/// The version of the library.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

/// Detects a calibration target in an 8-bit grayscale image: `width * height`
/// bytes, row by row. `target_json` and the optional `detector_json` are the
/// sections of these names of a dataset manifest. Returns the JSON array of
/// the features, each with its pixel `image_xy` and its point on the target
/// `world_xyz` in metres; an image without the target gives an empty array.
#[cfg(feature = "detect")]
#[wasm_bindgen(js_name = detectTarget)]
pub fn detect_target(
    gray_pixels: &[u8],
    width: u32,
    height: u32,
    target_json: &str,
    detector_json: Option<String>,
) -> Result<String, JsError> {
    use vision_calibration::{dataset_runner, detect::GrayImageView};

    let image = GrayImageView::new(width, height, gray_pixels)?;
    let target = serde_json::from_str(target_json)?;
    let detector = detector_json
        .map(|json| serde_json::from_str(&json))
        .transpose()?;
    let features = dataset_runner::detect_target(image, &target, detector.as_ref())?;
    Ok(serde_json::to_string(&features)?)
}

/// The JSON of the default `PlanarIntrinsicsConfig`, whose solver backend is
/// this build's. A config is read whole, so change what you need in this one.
#[wasm_bindgen(js_name = defaultPlanarIntrinsicsConfig)]
pub fn default_planar_intrinsics_config() -> Result<String, JsError> {
    Ok(serde_json::to_string(&PlanarIntrinsicsConfig::default())?)
}

/// Calibrates one camera from views of a planar target. `dataset_json` is a
/// `PlanarIntrinsicsInput` and the optional `config_json` a
/// `PlanarIntrinsicsConfig` (the library's defaults without it). Returns the
/// JSON of the `PlanarIntrinsicsExport`: the camera, the pose of the target in
/// each view, the reprojection error and the covariance of the parameters.
#[wasm_bindgen(js_name = calibratePlanarIntrinsics)]
pub fn calibrate_planar_intrinsics(
    dataset_json: &str,
    config_json: Option<String>,
) -> Result<String, JsError> {
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    if let Some(json) = config_json {
        session.set_config(serde_json::from_str(&json)?)?;
    }
    session.set_input(serde_json::from_str(dataset_json)?)?;
    run_calibration(&mut session)?;
    Ok(serde_json::to_string(&session.export()?)?)
}

/// Writes the camera of a `PlanarIntrinsicsExport` as a file of another tool:
/// `format` is `"opencv"` (`FileStorage` YAML), `"ros"` (`camera_info`) or
/// `"kalibr"` (`camchain.yaml`). `camera_id` names the camera and its file,
/// `width` and `height` are the size of its images in pixels; the export holds
/// neither. Returns the JSON of the `InterchangeFiles`: the file's name and
/// text, and what of the calibration the format does not hold. A camera the
/// format cannot hold exactly is an error.
#[wasm_bindgen(js_name = exportCalibration)]
pub fn export_planar_calibration(
    export_json: &str,
    #[wasm_bindgen(unchecked_param_type = r#""opencv" | "ros" | "kalibr""#)] format: &str,
    camera_id: String,
    width: u32,
    height: u32,
) -> Result<String, JsError> {
    let export: PlanarIntrinsicsExport = serde_json::from_str(export_json)?;
    let files = export_calibration(
        &export,
        &[camera_id],
        &[[width, height]],
        serde_json::from_value(format.into())?,
        &InterchangeExportOptions::new(),
    )?;
    Ok(serde_json::to_string(&files)?)
}
