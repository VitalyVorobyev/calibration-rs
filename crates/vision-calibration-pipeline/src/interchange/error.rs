//! [`InterchangeError`]: why a calibration could not be written or read.

use std::path::PathBuf;

use vision_calibration_core::{CameraModelSpec, DistortionKind, Real};

use super::InterchangeFormat;
use crate::device_seed::DeviceSeedError;

/// Why a calibration could not be written to, or read from, another tool's
/// file.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum InterchangeError {
    /// The cameras do not make a set: ids or image sizes that are not one
    /// per camera, a repeated id, a value that is not finite, files of
    /// which only some state a pose, or no file at all.
    #[error(transparent)]
    Seed(#[from] DeviceSeedError),

    /// A camera has a coefficient, not zero, that the format cannot hold.
    /// Without it the file would describe another camera, so none is
    /// written.
    #[error(
        "camera `{camera}`: {format} has no place for its {coefficient} = {value:e}{}",
        remedy(*model, coefficient)
    )]
    NoSlot {
        /// The camera id.
        camera: String,
        /// The format.
        format: InterchangeFormat,
        /// The camera's model.
        model: CameraModelSpec,
        /// The coefficient, by its name in the model (`k3`, `tilt_x`).
        coefficient: String,
        /// Its value.
        value: Real,
    },

    /// A camera has a part no coefficient of the format describes: a
    /// general sensor homography.
    #[error("camera `{camera}`: {format} cannot describe its {part}")]
    NoModel {
        /// The camera id.
        camera: String,
        /// The format.
        format: InterchangeFormat,
        /// The part of the camera model.
        part: String,
    },

    /// A camera id cannot name a file.
    #[error("the camera id {id:?} cannot name a file: {reason}")]
    CameraId {
        /// The id.
        id: String,
        /// Why it cannot.
        reason: String,
    },

    /// The run to export is not one, or its record or export cannot be
    /// read.
    #[error("the run {}: {message}", path.display())]
    Run {
        /// The run.
        path: PathBuf,
        /// Why it cannot be exported.
        message: String,
    },

    /// A file could not be read.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// The failure.
        #[source]
        source: std::io::Error,
    },

    /// A file is not the YAML a calibration file is: a syntax error, an
    /// alias, a key given twice, a second document.
    #[error("{file}, line {line}: {message}")]
    Yaml {
        /// The file's name.
        file: String,
        /// The line, from 1.
        line: usize,
        /// What is wrong.
        message: String,
    },

    /// A file lacks a key the format needs.
    #[error("{file}: no key `{key}` (found: {})", found.join(", "))]
    MissingKey {
        /// The file's name.
        file: String,
        /// The key, as a dotted path (`cam0.intrinsics`).
        key: String,
        /// The keys the file has in its place.
        found: Vec<String>,
    },

    /// A key holds a value a camera cannot have, or this library has no
    /// parameter for (a skew).
    #[error("{file}: `{key}` {message}")]
    InvalidValue {
        /// The file's name.
        file: String,
        /// The key, as a dotted path.
        key: String,
        /// What is wrong with it.
        message: String,
    },

    /// A file states a camera or distortion model this library does not
    /// have.
    #[error("{file}: the {key} `{model}` is not supported (supported: {supported})")]
    UnsupportedModel {
        /// The file's name.
        file: String,
        /// The key that names the model, as a dotted path.
        key: String,
        /// The model it names.
        model: String,
        /// The models that are read.
        supported: String,
    },

    /// The file's four coefficients are a pinhole camera's `k1 k2 p1 p2` or
    /// a fisheye camera's `k1 k2 k3 k4`, and it does not say which.
    #[error(
        "{file}: four distortion coefficients and no `fisheye_model` fit a pinhole and a fisheye \
         camera; state the projection"
    )]
    AmbiguousProjection {
        /// The file's name.
        file: String,
    },

    /// The file states a translation and not its unit: `stereoCalibrate`
    /// uses the unit the board was given in.
    #[error("{file}: the unit of `T` is not stated; state the translation unit")]
    TranslationUnitMissing {
        /// The file's name.
        file: String,
    },

    /// The file does not state the camera's image size, and the options do
    /// not either.
    #[error("{file}: no image size for camera `{camera}`; state the image sizes")]
    ImageSizeMissing {
        /// The file's name.
        file: String,
        /// The camera id.
        camera: String,
    },

    /// The options state something else than the file does.
    #[error("{file}: the file states the {what} {stated} and the options {given}")]
    Contradiction {
        /// The file's name.
        file: String,
        /// What they differ on: the image size, the projection, the
        /// translation unit.
        what: String,
        /// What the file states.
        stated: String,
        /// What the options state.
        given: String,
    },

    /// The options give a list that is not one entry per camera.
    #[error("{given} {what} were given for {cameras} cameras")]
    OptionCount {
        /// The list: the camera ids or the image sizes.
        what: String,
        /// Its length.
        given: usize,
        /// The number of cameras in the files.
        cameras: usize,
    },

    /// A Kalibr camera chain is one file.
    #[error("a Kalibr camera chain is one file; {given} were given")]
    OneFile {
        /// The number of files given.
        given: usize,
    },

    /// The file's camera matrix is zero: how ROS writes a camera that was
    /// never calibrated.
    #[error("{file}: the camera matrix is zero: the camera is not calibrated")]
    Uncalibrated {
        /// The file's name.
        file: String,
    },
}

/// What to do about a coefficient without a place, for the message.
fn remedy(model: CameraModelSpec, coefficient: &str) -> &'static str {
    match (model.distortion, coefficient) {
        // The one term of the default model Kalibr lacks.
        (DistortionKind::BrownConrady5, "k3") => {
            "; calibrate with it held at zero (camera.fix.distortion: [\"k3\"])"
        }
        (_, "tilt_x" | "tilt_y") => "; the format has no tilted sensor",
        _ => "; calibrate with a camera model the format has",
    }
}
