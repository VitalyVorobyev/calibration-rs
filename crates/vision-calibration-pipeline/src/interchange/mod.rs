//! Calibrations as the files of other tools: OpenCV's `FileStorage` YAML,
//! ROS `camera_info` and Kalibr's `camchain.yaml`.
//!
//! [`export_calibration`] writes a calibration export's cameras and
//! [`export_run`] a project run's; [`import_seed`] reads files of the same
//! formats as a [`DeviceSeed`], the starting point of a calibration. All
//! three work on text ([`InterchangeFile`]); where the files go is the
//! caller's.
//!
//! The rule of an export is that **the file's camera is exactly ours, or
//! there is no file**. A camera is written when every coefficient the format
//! has no place for is zero, and is otherwise an
//! [`InterchangeError::NoSlot`] naming the coefficient; no model is refitted
//! to a simpler one. What a format does not hold beside the cameras (the
//! uncertainty, a laser plane, a hand-eye) is listed in
//! [`InterchangeFiles::omitted`].
//!
//! | Camera | OpenCV | ROS | Kalibr |
//! |---|---|---|---|
//! | pinhole, Brown-Conrady | 5 coefficients | `plumb_bob` | `radtan`, `k3` must be 0 |
//! | pinhole, rational | 8 coefficients | `rational_polynomial` | no |
//! | pinhole, thin prism | 12 coefficients | no | no |
//! | pinhole, tilted sensor | 14 coefficients | no | no |
//! | fisheye (equidistant, Kannala-Brandt) | `fisheye_model: 1` | `equidistant` | `equidistant` |
//!
//! # Example
//!
//! ```
//! use vision_calibration_pipeline::interchange::{
//!     InterchangeFile, InterchangeFormat, InterchangeImportOptions, import_seed,
//! };
//!
//! let file = InterchangeFile::new(
//!     "left.yaml",
//!     "image_width: 640
//! image_height: 480
//! camera_name: left
//! camera_matrix: {rows: 3, cols: 3, data: [533.5, 0, 341.9, 0, 533.6, 233.8, 0, 0, 1]}
//! distortion_model: plumb_bob
//! distortion_coefficients: {rows: 1, cols: 5, data: [-0.29, 0.10, 0.001, -0.0002, 0]}
//! ",
//! );
//! let import = import_seed(
//!     &[file],
//!     InterchangeFormat::RosCameraInfo,
//!     &InterchangeImportOptions::new(),
//! )?;
//! assert_eq!(import.seed.cameras[0].id, "left");
//! assert!(import.omitted.is_empty());
//! # Ok::<(), vision_calibration_pipeline::interchange::InterchangeError>(())
//! ```

use std::path::Path;

use nalgebra::{Matrix3, Translation3, Vector3};
use serde::{Deserialize, Serialize};
use vision_calibration_core::{CameraParams, Iso3, ProjectionKind, Uncertainty};

use crate::common::CalibratedCameras;
use crate::dataset_runner::unit_quaternion_of_matrix;
use crate::device_seed::{DeviceSeed, DeviceSeedError, SeedCamera, SeedLens};
use crate::project::recorded_calibration;

mod error;
mod kalibr;
mod model;
mod opencv;
mod ros;
mod yaml;

pub use error::InterchangeError;

/// The comment every file carries: no σ is written under an invented key.
const UNCERTAINTY_NOTE: &str =
    "The parameters' uncertainty is not in this file but in the calibration's own export.";

/// A file format of another tool.
///
/// It is always named, never detected: an OpenCV and a ROS file have the
/// keys `camera_matrix` and `distortion_coefficients` in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub enum InterchangeFormat {
    /// OpenCV's `cv::FileStorage` YAML with the keys of its calibration
    /// tutorial: `<id>.yml` per camera. In JSON: `"opencv"`.
    #[serde(rename = "opencv")]
    OpencvYaml,
    /// ROS `camera_info`, as `camera_calibration_parsers` reads it:
    /// `<id>.yaml` per camera, without the poses of a rig. In JSON:
    /// `"ros"`.
    #[serde(rename = "ros")]
    RosCameraInfo,
    /// Kalibr's camera chain: one `camchain.yaml`. In JSON: `"kalibr"`.
    #[serde(rename = "kalibr")]
    KalibrCamchain,
}

impl InterchangeFormat {
    /// Every format.
    pub const ALL: [InterchangeFormat; 3] = [
        InterchangeFormat::OpencvYaml,
        InterchangeFormat::RosCameraInfo,
        InterchangeFormat::KalibrCamchain,
    ];
}

impl std::fmt::Display for InterchangeFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::OpencvYaml => "OpenCV YAML",
            Self::RosCameraInfo => "ROS camera_info",
            Self::KalibrCamchain => "Kalibr camchain",
        })
    }
}

/// A file by its name and its text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct InterchangeFile {
    /// The file's name, without a folder.
    pub file_name: String,
    /// Its text.
    pub text: String,
}

impl InterchangeFile {
    /// The file `file_name` holding `text`.
    pub fn new(file_name: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            file_name: file_name.into(),
            text: text.into(),
        }
    }

    /// Reads the file at `path`, whose text is UTF-8.
    ///
    /// # Errors
    ///
    /// [`InterchangeError::Io`].
    pub fn read(path: impl AsRef<Path>) -> Result<Self, InterchangeError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| InterchangeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let file_name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Self { file_name, text })
    }
}

/// A calibration written in another tool's format: the files, and what they
/// do not hold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct InterchangeFiles {
    /// The files, in camera order.
    pub files: Vec<InterchangeFile>,
    /// What the calibration has and the format does not hold:
    /// `<camera>.cam_se3_rig`, `<camera>.laser_plane`,
    /// `<camera>.blur_shift`, `handeye`, `target_cover`, `uncertainty`. The
    /// cameras in the files do not depend on any of it.
    pub omitted: Vec<String>,
}

/// The starting point read from another tool's files, and what of the files
/// it does not hold.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct ImportedSeed {
    /// The cameras, whole, and their mounts; the first camera's frame is
    /// the rig frame.
    pub seed: DeviceSeed,
    /// The keys of the files that were not read, as `<camera>.<key>`, and a
    /// ROS rectification that is not the monocular form.
    pub omitted: Vec<String>,
}

/// The options of an export. It has none yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct InterchangeExportOptions {}

impl InterchangeExportOptions {
    /// The default options.
    pub fn new() -> Self {
        Self::default()
    }
}

/// The options of an import: what a file can leave open. One that a file
/// states too must agree with it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct InterchangeImportOptions {
    /// The cameras' ids, in camera order: the ids of the dataset the seed
    /// is for. Without it an id is the file's name without its extension
    /// (OpenCV), its `camera_name` (ROS) or `cam0`, `cam1`, … (Kalibr).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_ids: Option<Vec<String>>,
    /// The cameras' image sizes, `[width, height]` in pixels, in camera
    /// order. Needed when a file does not state its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_sizes: Option<Vec<[u32; 2]>>,
    /// The projection of the cameras. Needed for an OpenCV file with four
    /// distortion coefficients and no `fisheye_model`: they are `k1 k2 p1
    /// p2` of a pinhole camera or `k1 k2 k3 k4` of a fisheye one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projection: Option<ProjectionKind>,
    /// The unit of the translations. Needed for an OpenCV file with a `T`
    /// and no `translation_unit`: `stereoCalibrate` uses the unit the board
    /// was given in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translation_unit: Option<TranslationUnit>,
}

impl InterchangeImportOptions {
    /// The default options: everything as the files state it.
    pub fn new() -> Self {
        Self::default()
    }

    /// These options with the cameras' ids.
    #[must_use]
    pub fn with_camera_ids(mut self, camera_ids: Vec<String>) -> Self {
        self.camera_ids = Some(camera_ids);
        self
    }

    /// These options with the cameras' image sizes.
    #[must_use]
    pub fn with_image_sizes(mut self, image_sizes: Vec<[u32; 2]>) -> Self {
        self.image_sizes = Some(image_sizes);
        self
    }

    /// These options with the cameras' projection.
    #[must_use]
    pub fn with_projection(mut self, projection: ProjectionKind) -> Self {
        self.projection = Some(projection);
        self
    }

    /// These options with the unit of the translations.
    #[must_use]
    pub fn with_translation_unit(mut self, unit: TranslationUnit) -> Self {
        self.translation_unit = Some(unit);
        self
    }
}

/// The unit of a translation in a file. In JSON its symbol: `"m"`, `"cm"`
/// or `"mm"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub enum TranslationUnit {
    /// Metres.
    #[serde(rename = "m")]
    Metre,
    /// Centimetres.
    #[serde(rename = "cm")]
    Centimetre,
    /// Millimetres.
    #[serde(rename = "mm")]
    Millimetre,
}

impl TranslationUnit {
    const ALL: [TranslationUnit; 3] = [Self::Metre, Self::Centimetre, Self::Millimetre];

    fn symbol(self) -> &'static str {
        match self {
            Self::Metre => "m",
            Self::Centimetre => "cm",
            Self::Millimetre => "mm",
        }
    }

    fn from_symbol(symbol: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|unit| unit.symbol() == symbol)
    }

    fn in_metres(self, t: Vector3<f64>) -> Vector3<f64> {
        match self {
            Self::Metre => t,
            Self::Centimetre => t / 100.0,
            Self::Millimetre => t / 1000.0,
        }
    }
}

/// A camera to write.
struct Camera<'a> {
    id: &'a str,
    image_size: [u32; 2],
    params: &'a CameraParams,
    /// Its pose in the first camera's frame (`T_Ci_C0`); `None` for the
    /// first camera and for a camera alone.
    cam_se3_first: Option<Iso3>,
}

impl Camera<'_> {
    fn unknown_projection(
        &self,
        format: InterchangeFormat,
        projection: ProjectionKind,
    ) -> InterchangeError {
        InterchangeError::NoModel {
            camera: self.id.to_string(),
            format,
            part: format!("{projection:?} projection"),
        }
    }
}

/// A camera as a file states it.
struct ReadCamera {
    /// The file, for errors.
    file: String,
    id: String,
    image_size: Option<[u32; 2]>,
    params: CameraParams,
    /// Its pose in the first camera's frame, when the file states one.
    cam_se3_first: Option<Iso3>,
    /// The keys not read.
    unread: Vec<String>,
}

/// The cameras of a calibration export in the format of another tool.
///
/// `camera_ids` and `image_sizes` (`[width, height]`, pixels) are one per
/// camera in the export's camera order, as for
/// [`DeviceSeed::from_calibration`]: an export holds neither. The ids name
/// the files. Equal inputs give equal bytes: no date and no version is
/// written.
///
/// - **OpenCV**: `<id>.yml` per camera with `image_width`, `image_height`,
///   `fisheye_model`, `camera_matrix` and `distortion_coefficients`. In a
///   rig each camera after the first also has `reference_camera` (the first
///   camera's id), `R` and `T` with `x_i = R·x_ref + T` as
///   `stereoCalibrate` returns them, and `translation_unit: "m"`.
/// - **ROS**: `<id>.yaml` per camera in the monocular form, the
///   rectification the identity and the projection matrix `[K | 0]`. The
///   poses of a rig are left out.
/// - **Kalibr**: one `camchain.yaml` with `cam0`, `cam1`, … in camera order,
///   the ids in comments, and `T_cn_cnm1` in metres.
///
/// In a rig the first camera's frame is the file's rig frame. When the
/// calibration's is another one, `<first camera>.cam_se3_rig` is in
/// [`omitted`](InterchangeFiles::omitted).
///
/// # Errors
///
/// [`InterchangeError::NoSlot`] or [`InterchangeError::NoModel`] for a
/// camera the format cannot hold exactly; [`InterchangeError::CameraId`]
/// for an id that cannot name a file; [`InterchangeError::Seed`] when the
/// ids or sizes are not one per camera, an id repeats or a value is not
/// finite.
pub fn export_calibration<E: CalibratedCameras + ?Sized>(
    export: &E,
    camera_ids: &[String],
    image_sizes: &[[u32; 2]],
    format: InterchangeFormat,
    options: &InterchangeExportOptions,
) -> Result<InterchangeFiles, InterchangeError> {
    let InterchangeExportOptions {} = options;
    // The seed of the export is the same cameras with their ids, checked.
    let seed =
        DeviceSeed::from_calibration(export, camera_ids, image_sizes).map_err(|e| match e {
            DeviceSeedError::UnseedableSensor { camera } => InterchangeError::NoModel {
                camera,
                format,
                part: "sensor homography".into(),
            },
            other => InterchangeError::Seed(other),
        })?;
    check_file_names(camera_ids)?;

    let first_se3_rig = seed.cameras[0].cam_se3_rig;
    // The first camera's own frame, kept exact when it is the rig's.
    let moved = first_se3_rig.filter(|pose| *pose != Iso3::identity());
    let cameras: Vec<Camera<'_>> =
        seed.cameras
            .iter()
            .enumerate()
            .filter_map(|(index, camera)| {
                // `from_calibration` makes no other lens.
                let SeedLens::Calibrated { camera: params } = &camera.lens else {
                    return None;
                };
                Some(Camera {
                    id: &camera.id,
                    image_size: camera.image_size,
                    params,
                    cam_se3_first: camera.cam_se3_rig.filter(|_| index > 0).map(
                        |pose| match &moved {
                            Some(first_se3_rig) => pose * first_se3_rig.inverse(),
                            None => pose,
                        },
                    ),
                })
            })
            .collect();

    let files = match format {
        InterchangeFormat::OpencvYaml => cameras
            .iter()
            .map(|camera| opencv::write(camera, cameras[0].id))
            .collect::<Result<_, _>>()?,
        InterchangeFormat::RosCameraInfo => {
            cameras.iter().map(ros::write).collect::<Result<_, _>>()?
        }
        InterchangeFormat::KalibrCamchain => vec![kalibr::write(&cameras)?],
    };

    let (cover, blur_shifts) = export.target_terms();
    let mut omitted = Vec::new();
    for (index, camera) in seed.cameras.iter().enumerate() {
        let mount_left_out = match format {
            InterchangeFormat::RosCameraInfo => camera.cam_se3_rig.is_some(),
            _ => index == 0 && moved.is_some(),
        };
        for (left_out, what) in [
            (mount_left_out, "cam_se3_rig"),
            (camera.laser_plane.is_some(), "laser_plane"),
            (blur_shifts.get(index).is_some(), "blur_shift"),
        ] {
            if left_out {
                omitted.push(format!("{}.{what}", camera.id));
            }
        }
    }
    for (left_out, what) in [
        (seed.handeye.is_some(), "handeye"),
        (cover.is_some(), "target_cover"),
        (
            matches!(export.parameter_uncertainty(), Uncertainty::Available(_)),
            "uncertainty",
        ),
    ] {
        if left_out {
            omitted.push(what.to_string());
        }
    }
    Ok(InterchangeFiles { files, omitted })
}

/// [`export_calibration`] of a project's run, the cameras' ids and image
/// sizes read from its record. `run` is the run's folder or the
/// `export.json` in it.
///
/// # Errors
///
/// [`InterchangeError::Run`] when `run` is not a run, or its record does not
/// name its cameras (as for [`DeviceSeed::from_run`]); those of
/// [`export_calibration`].
pub fn export_run(
    run: impl AsRef<Path>,
    format: InterchangeFormat,
    options: &InterchangeExportOptions,
) -> Result<InterchangeFiles, InterchangeError> {
    let recorded = recorded_calibration(run.as_ref())
        .map_err(|(path, message)| InterchangeError::Run { path, message })?;
    export_calibration(
        recorded.export.as_ref(),
        &recorded.camera_ids,
        &recorded.image_sizes,
        format,
        options,
    )
}

/// The seed of the cameras in `files`: a starting point for a calibration,
/// not a calibration. It holds no uncertainty and nothing of the capture.
///
/// OpenCV and ROS files are one per camera, in camera order, and a Kalibr
/// chain is one file. The first camera's frame is the seed's rig frame; a
/// seed of cameras without poses (every ROS one) has no mounts. The keys
/// that were not read are in [`omitted`](ImportedSeed::omitted).
///
/// The model of a camera follows from its file. OpenCV's 4 or 5
/// coefficients are Brown-Conrady ones; for 8, 12 or 14 the length does not
/// name the model, so the coefficients that are not zero do: `k4` to `k6`
/// the rational model, `s1` to `s4` the thin-prism one, a tilt a
/// Scheimpflug sensor. A seeded calibration must be configured with that
/// model; [`DeviceSeed::nominal`] is the way to another.
///
/// # Errors
///
/// [`InterchangeError::Yaml`], [`InterchangeError::MissingKey`],
/// [`InterchangeError::InvalidValue`] (a skew and a matrix that is not a
/// rotation within `1e-3` included), [`InterchangeError::UnsupportedModel`]
/// and [`InterchangeError::Uncalibrated`] for what a file holds;
/// [`InterchangeError::AmbiguousProjection`],
/// [`InterchangeError::TranslationUnitMissing`] and
/// [`InterchangeError::ImageSizeMissing`] for what it leaves open and
/// `options` do not state; [`InterchangeError::Contradiction`] when both
/// state it and differ; [`InterchangeError::OptionCount`] and
/// [`InterchangeError::OneFile`] for lists of the wrong length;
/// [`InterchangeError::Seed`] when the cameras do not make a seed (no file,
/// a repeated id, poses in some files only).
pub fn import_seed(
    files: &[InterchangeFile],
    format: InterchangeFormat,
    options: &InterchangeImportOptions,
) -> Result<ImportedSeed, InterchangeError> {
    let Some(first) = files.first() else {
        return Err(DeviceSeedError::NoCameras.into());
    };
    let (cameras, mut omitted_of_file) = match format {
        InterchangeFormat::OpencvYaml => {
            let stem = file_stem(&first.file_name);
            let given = options.camera_ids.iter().flatten().next();
            let first: Vec<&str> = std::iter::once(stem.as_str())
                .chain(given.map(String::as_str).filter(|id| *id != stem))
                .collect();
            let cameras = files
                .iter()
                .enumerate()
                .map(|(index, file)| opencv::read(file, index, files.len(), &first, options))
                .collect::<Result<Vec<_>, _>>()?;
            (cameras, Vec::new())
        }
        InterchangeFormat::RosCameraInfo => {
            let cameras = files
                .iter()
                .map(|file| ros::read(file, options))
                .collect::<Result<Vec<_>, _>>()?;
            (cameras, Vec::new())
        }
        InterchangeFormat::KalibrCamchain => {
            if files.len() != 1 {
                return Err(InterchangeError::OneFile { given: files.len() });
            }
            kalibr::read(first, options)?
        }
    };

    let count = cameras.len();
    let ids = per_camera(options.camera_ids.as_deref(), "camera ids", count)?;
    let sizes = per_camera(options.image_sizes.as_deref(), "image sizes", count)?;
    let posed = cameras.iter().any(|c| c.cam_se3_first.is_some());
    let mut omitted = Vec::new();
    let mut seed_cameras = Vec::with_capacity(count);
    for (index, camera) in cameras.into_iter().enumerate() {
        let id = ids.map_or(camera.id, |ids| ids[index].clone());
        let image_size = match (camera.image_size, sizes.map(|sizes| sizes[index])) {
            (Some(stated), Some(given)) if stated != given => {
                let size = |[w, h]: [u32; 2]| format!("{w}x{h}");
                return Err(contradiction(
                    &camera.file,
                    &format!("image size of camera `{id}`"),
                    &size(stated),
                    &size(given),
                ));
            }
            (Some(size), _) | (None, Some(size)) => size,
            (None, None) => {
                return Err(InterchangeError::ImageSizeMissing {
                    file: camera.file,
                    camera: id,
                });
            }
        };
        omitted.extend(camera.unread.iter().map(|key| format!("{id}.{key}")));
        let mut seed = SeedCamera::new(
            id,
            image_size,
            SeedLens::Calibrated {
                camera: camera.params,
            },
        );
        seed.cam_se3_rig = if index == 0 && posed {
            Some(Iso3::identity())
        } else {
            camera.cam_se3_first
        };
        seed_cameras.push(seed);
    }
    omitted.append(&mut omitted_of_file);
    let mut seed = DeviceSeed::new(seed_cameras);
    let names: Vec<&str> = files.iter().map(|f| f.file_name.as_str()).collect();
    seed.description = Some(format!("imported from {format}: {}", names.join(", ")));
    seed.validate()?;
    Ok(ImportedSeed { seed, omitted })
}

/// `given`, checked to be one entry per camera.
fn per_camera<'a, T>(
    given: Option<&'a [T]>,
    what: &str,
    cameras: usize,
) -> Result<Option<&'a [T]>, InterchangeError> {
    match given {
        Some(list) if list.len() != cameras => Err(InterchangeError::OptionCount {
            what: what.to_string(),
            given: list.len(),
            cameras,
        }),
        given => Ok(given),
    }
}

/// The projection the options state, when any, is the one the file states.
fn check_projection(
    file: &str,
    stated: Option<ProjectionKind>,
    options: &InterchangeImportOptions,
) -> Result<(), InterchangeError> {
    match (stated, options.projection) {
        (Some(stated), Some(given)) if stated != given => Err(contradiction(
            file,
            "projection",
            &format!("{stated:?}").to_lowercase(),
            &format!("{given:?}").to_lowercase(),
        )),
        _ => Ok(()),
    }
}

fn contradiction(file: &str, what: &str, stated: &str, given: &str) -> InterchangeError {
    InterchangeError::Contradiction {
        file: file.to_string(),
        what: what.to_string(),
        stated: stated.to_string(),
        given: given.to_string(),
    }
}

/// The rigid transform of a file's rotation matrix, held to the tolerance of
/// robot pose files, and its translation in metres.
fn iso_from_file(r: &Matrix3<f64>, t: Vector3<f64>) -> Result<Iso3, String> {
    let rotation =
        unit_quaternion_of_matrix(r).map_err(|e| format!("does not hold a rotation ({e})"))?;
    Ok(Iso3::from_parts(Translation3::from(t), rotation))
}

/// The file name without its extension.
fn file_stem(file_name: &str) -> String {
    Path::new(file_name)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Every id names a file, on every platform, and no two the same one.
fn check_file_names(ids: &[String]) -> Result<(), InterchangeError> {
    let mut seen = std::collections::BTreeSet::new();
    for id in ids {
        let reason = if id.is_empty() {
            Some("it is empty")
        } else if id
            .chars()
            .any(|c| c.is_control() || "/\\:*?\"<>|\u{2028}\u{2029}\u{feff}".contains(c))
        {
            Some("it has a character a file name cannot have")
        } else if id.starts_with(['.', ' ']) || id.ends_with(['.', ' ']) {
            Some("it starts or ends with a point or a space")
        } else if is_windows_device(id) {
            Some("Windows reserves the name")
        } else if !seen.insert(id.to_lowercase()) {
            Some("another camera's differs from it only in case")
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(InterchangeError::CameraId {
                id: id.clone(),
                reason: reason.to_string(),
            });
        }
    }
    Ok(())
}

/// `CON`, `nul.left`, `COM1`: names Windows keeps for devices, whatever
/// follows a point.
fn is_windows_device(id: &str) -> bool {
    let stem = id.split('.').next().unwrap_or(id).to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|device| {
            stem.strip_prefix(device)
                .is_some_and(|n| matches!(n.as_bytes(), [b'1'..=b'9']))
        })
}
