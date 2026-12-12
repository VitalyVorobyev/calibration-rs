//! From a manifest to an export: [`DatasetRun`] picks the converter and the
//! problem type by the manifest's topology.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use vision_calibration_core::{
    CameraParams, FrameKind, FrameRef, ImageManifest, Iso3, LaserPlane, PixelRect, Progress,
    RunControl, Uncertainty, data_relative_path,
};
use vision_calibration_dataset::{DatasetSpec, ManifestError, ProblemKind};
use vision_calibration_detect::{DetectionCache, FsDetectionCache};

use super::convert_options::ConvertOptions;
use super::distortion_aware::{FirstPass, distortion_aware, second_pass_lenses};
use super::handeye::build_single_cam_handeye_input_with;
use super::laser::{
    build_laserline_device_input_with, build_rig_handeye_laserline_input_with,
    build_rig_laserline_device_input_with,
};
use super::planar::build_planar_input_with;
use super::rig::{build_rig_extrinsics_input_with, build_rig_handeye_input_with};
use super::seed::OrderedSeed;
use super::{
    Detection, HandeyeRunResult, LaserPixelExtractor, LaserlineRunResult, PlanarRunResult,
    RejectedDetection, RigHandeyeLaserlineRunResult, RigLaserlineRunResult, RigRunResult, RunError,
    camera_image_sizes, require_pose_pairing,
};
use crate::Error;
use crate::analysis::QualityThresholds;
use crate::common::{CalibratedCameras, ExportDiagnostics};
use crate::device_seed::{DeviceSeed, DeviceSeedError};
use crate::laserline_device::{
    LaserlineDeviceConfig, LaserlineDeviceExport, LaserlineDeviceProblem,
};
use crate::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsExport, PlanarIntrinsicsProblem,
};
use crate::rig_extrinsics::{RigExtrinsicsConfig, RigExtrinsicsExport, RigExtrinsicsProblem};
use crate::rig_handeye::{RigHandeyeConfig, RigHandeyeExport, RigHandeyeProblem, RigHandeyeSeed};
use crate::rig_handeye_laserline::{
    JointManualInit, RigHandeyeLaserlineConfig, RigHandeyeLaserlineExport,
    RigHandeyeLaserlineProblem,
};
use crate::rig_laserline_device::{
    RigLaserlineDeviceConfig, RigLaserlineDeviceExport, RigLaserlineDeviceProblem,
};
use crate::session::{CalibrationSession, ProblemType};
use crate::single_cam_handeye::{
    SingleCamHandeyeConfig, SingleCamHandeyeExport, SingleCamHandeyeProblem,
};

/// The configuration of one calibration, tagged by the manifest topology it
/// applies to.
///
/// In JSON the variant is the `topology` field and the problem's config is
/// the `config` field:
/// `{"topology": "planar_intrinsics", "config": {...}}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "topology", content = "config", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CalibrationConfig {
    /// For a `planar_intrinsics` manifest.
    PlanarIntrinsics(PlanarIntrinsicsConfig),
    /// For a `single_cam_handeye` manifest.
    SingleCamHandeye(SingleCamHandeyeConfig),
    /// For a `laserline_device` manifest.
    LaserlineDevice(LaserlineDeviceConfig),
    /// For a `rig_extrinsics` manifest.
    RigExtrinsics(RigExtrinsicsConfig),
    /// For a `rig_handeye` manifest.
    RigHandeye(RigHandeyeConfig),
    /// For a `rig_laserline_device` manifest.
    RigLaserlineDevice(RigLaserlineDeviceConfig),
    /// For a `rig_handeye_laserline` manifest.
    RigHandeyeLaserline(RigHandeyeLaserlineConfig),
}

impl CalibrationConfig {
    /// Check the configuration on its own, as its problem's `set_config`
    /// does; [`DatasetRun::calibrate`] runs it before any detection.
    pub(super) fn validate(&self) -> Result<(), Error> {
        match self {
            Self::PlanarIntrinsics(c) => PlanarIntrinsicsProblem::validate_config(c),
            Self::SingleCamHandeye(c) => SingleCamHandeyeProblem::validate_config(c),
            Self::LaserlineDevice(c) => LaserlineDeviceProblem::validate_config(c),
            Self::RigExtrinsics(c) => RigExtrinsicsProblem::validate_config(c),
            Self::RigHandeye(c) => RigHandeyeProblem::validate_config(c),
            Self::RigLaserlineDevice(c) => RigLaserlineDeviceProblem::validate_config(c),
            Self::RigHandeyeLaserline(c) => RigHandeyeLaserlineProblem::validate_config(c),
        }
    }

    /// The default configuration of the problem type that `topology`
    /// selects.
    ///
    /// # Panics
    ///
    /// When `topology` has no problem type in this version: a topology that
    /// a newer `vision-calibration-dataset` added. Every topology of the
    /// dataset crate this crate was built against has one. A run without a
    /// config ([`DatasetRun::calibrate`]) returns
    /// [`RunError::UnsupportedTopology`] instead, and [`Self::patched`]
    /// [`Error::InvalidInput`].
    pub fn default_for(topology: ProblemKind) -> Self {
        Self::try_default_for(topology)
            .unwrap_or_else(|| panic!("{topology:?} has no problem type in this version"))
    }

    /// [`Self::default_for`], `None` for a topology with no problem type
    /// in this version.
    pub(crate) fn try_default_for(topology: ProblemKind) -> Option<Self> {
        Some(match topology {
            ProblemKind::PlanarIntrinsics => Self::PlanarIntrinsics(Default::default()),
            ProblemKind::SingleCamHandeye => Self::SingleCamHandeye(Default::default()),
            ProblemKind::LaserlineDevice => Self::LaserlineDevice(Default::default()),
            ProblemKind::RigExtrinsics => Self::RigExtrinsics(Default::default()),
            ProblemKind::RigHandeye => Self::RigHandeye(Default::default()),
            ProblemKind::RigLaserlineDevice => Self::RigLaserlineDevice(Default::default()),
            ProblemKind::RigHandeyeLaserline => Self::RigHandeyeLaserline(Default::default()),
            _ => return None,
        })
    }

    /// This configuration with the manifest's target cover: the config's
    /// own cover when it has one, else the manifest's. A config and a
    /// manifest that declare different covers are an error, not a guess.
    /// A topology whose config has no cover leaves the manifest's to the
    /// manifest validation, which rejects it.
    fn with_manifest_cover(mut self, spec: &DatasetSpec) -> Result<Self, Error> {
        let Some(manifest) = spec.target_cover else {
            return Ok(self);
        };
        let target = match &mut self {
            Self::PlanarIntrinsics(c) => &mut c.target,
            Self::LaserlineDevice(c) => &mut c.target,
            Self::RigExtrinsics(c) => &mut c.target,
            Self::RigHandeye(c) => &mut c.target,
            Self::RigHandeyeLaserline(c) => &mut c.handeye.target,
            _ => return Ok(self),
        };
        match target.cover {
            None => target.cover = Some(manifest),
            Some(own) if own != manifest => {
                return Err(Error::invalid_input(format!(
                    "target.cover: the config's cover ({own:?}) differs from the manifest's \
                     target_cover ({manifest:?}); declare it in one place"
                )));
            }
            Some(_) => {}
        }
        Ok(self)
    }

    /// The manifest topology this configuration applies to.
    pub fn topology(&self) -> ProblemKind {
        match self {
            Self::PlanarIntrinsics(_) => ProblemKind::PlanarIntrinsics,
            Self::SingleCamHandeye(_) => ProblemKind::SingleCamHandeye,
            Self::LaserlineDevice(_) => ProblemKind::LaserlineDevice,
            Self::RigExtrinsics(_) => ProblemKind::RigExtrinsics,
            Self::RigHandeye(_) => ProblemKind::RigHandeye,
            Self::RigLaserlineDevice(_) => ProblemKind::RigLaserlineDevice,
            Self::RigHandeyeLaserline(_) => ProblemKind::RigHandeyeLaserline,
        }
    }
}

/// The export of one calibration, whichever problem type produced it.
///
/// It serializes as the problem's own export, whose `kind` field names the
/// problem type.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum CalibrationExport {
    /// A planar intrinsics calibration.
    PlanarIntrinsics(PlanarIntrinsicsExport),
    /// A single-camera hand-eye calibration.
    SingleCamHandeye(SingleCamHandeyeExport),
    /// A laserline device calibration.
    LaserlineDevice(LaserlineDeviceExport),
    /// A rig extrinsics calibration.
    RigExtrinsics(RigExtrinsicsExport),
    /// A rig hand-eye calibration.
    RigHandeye(RigHandeyeExport),
    /// A rig laserline device calibration.
    RigLaserlineDevice(RigLaserlineDeviceExport),
    /// A joint rig hand-eye and laser-plane calibration.
    RigHandeyeLaserline(RigHandeyeLaserlineExport),
}

impl CalibrationExport {
    fn cameras(&self) -> &dyn CalibratedCameras {
        match self {
            Self::PlanarIntrinsics(e) => e,
            Self::SingleCamHandeye(e) => e,
            Self::LaserlineDevice(e) => e,
            Self::RigExtrinsics(e) => e,
            Self::RigHandeye(e) => e,
            Self::RigLaserlineDevice(e) => e,
            Self::RigHandeyeLaserline(e) => e,
        }
    }

    /// The export's diagnostics, to change before it is written: for
    /// instance its image manifest's root, restated with
    /// [`ImageManifest::rebased`] for the folder the export goes to.
    pub fn diagnostics_mut(&mut self) -> &mut ExportDiagnostics {
        match self {
            Self::PlanarIntrinsics(e) => &mut e.diagnostics,
            Self::SingleCamHandeye(e) => &mut e.diagnostics,
            Self::LaserlineDevice(e) => &mut e.diagnostics,
            Self::RigExtrinsics(e) => &mut e.diagnostics,
            Self::RigHandeye(e) => &mut e.diagnostics,
            Self::RigLaserlineDevice(e) => &mut e.diagnostics,
            Self::RigHandeyeLaserline(e) => &mut e.diagnostics,
        }
    }

    /// The problem type that produced this export.
    pub fn kind(&self) -> ProblemKind {
        match self {
            Self::PlanarIntrinsics(_) => ProblemKind::PlanarIntrinsics,
            Self::SingleCamHandeye(_) => ProblemKind::SingleCamHandeye,
            Self::LaserlineDevice(_) => ProblemKind::LaserlineDevice,
            Self::RigExtrinsics(_) => ProblemKind::RigExtrinsics,
            Self::RigHandeye(_) => ProblemKind::RigHandeye,
            Self::RigLaserlineDevice(_) => ProblemKind::RigLaserlineDevice,
            Self::RigHandeyeLaserline(_) => ProblemKind::RigHandeyeLaserline,
        }
    }
}

impl crate::common::sealed::Sealed for CalibrationExport {}

/// Every problem's export reports its cameras, so [`assess`](crate::analysis::assess)
/// and the other analyses take a `CalibrationExport` directly.
impl CalibratedCameras for CalibrationExport {
    fn kind(&self) -> ProblemKind {
        CalibrationExport::kind(self)
    }

    fn camera_params(&self) -> Vec<CameraParams> {
        self.cameras().camera_params()
    }

    fn cam_se3_rig(&self) -> Vec<Iso3> {
        self.cameras().cam_se3_rig()
    }

    fn laser_planes_cam(&self) -> Vec<LaserPlane> {
        self.cameras().laser_planes_cam()
    }

    fn handeye(&self) -> Option<vision_calibration_core::Handeye> {
        self.cameras().handeye()
    }

    fn parameter_uncertainty(&self) -> &Uncertainty {
        self.cameras().parameter_uncertainty()
    }

    fn diagnostics(&self) -> &ExportDiagnostics {
        self.cameras().diagnostics()
    }
}

/// The result of [`DatasetRun::calibrate`]: the export and what detection
/// kept.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DatasetCalibration {
    /// The calibration's export.
    pub export: CalibrationExport,
    /// Each camera's image size in pixels, `[width, height]`, in camera
    /// order ([`camera_image_sizes`](super::camera_image_sizes)): the
    /// `image_sizes` that [`assess`](crate::analysis::assess) takes.
    pub image_sizes: Vec<[u32; 2]>,
    /// Views that entered the calibration.
    pub usable_views: usize,
    /// Views the manifest's images formed before screening.
    pub total_views: usize,
    /// Detections left out, each with its camera, image and reason.
    pub rejected: Vec<RejectedDetection>,
    /// The first calibration of a distortion-aware run
    /// (`detector.ringgrid.distortion_aware`) and which cameras the second
    /// pass re-detected through it; `None` for any other run.
    pub first_pass: Option<FirstPass>,
}

/// Why a [`DatasetRun`] failed.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CalibrateDatasetError {
    /// The manifest file cannot be read or is not a manifest
    /// ([`DatasetRun::from_manifest`]).
    #[error(transparent)]
    Manifest(ManifestError),
    /// The manifest is invalid, or detection or pairing failed, before any
    /// solve. [`RunError::AskUser`] is the case where the manifest leaves a
    /// choice open.
    #[error(transparent)]
    Run(RunError),
    /// The configuration is for a different topology than the manifest's.
    #[error("the config is for a {config:?} dataset but the manifest's topology is {manifest:?}")]
    ConfigTopologyMismatch {
        /// The manifest's topology.
        manifest: ProblemKind,
        /// The topology the configuration applies to.
        config: ProblemKind,
    },
    /// A laser topology was given no laser-line extractor.
    #[error("a {topology:?} manifest needs a laser-line extractor")]
    LaserExtractorRequired {
        /// The manifest's topology.
        topology: ProblemKind,
    },
    /// The configuration is invalid, the problem rejected the detected
    /// input, or the calibration itself failed.
    #[error(transparent)]
    Calibration(Error),
    /// The run control's token was cancelled, during detection or the
    /// calibration.
    #[error("cancelled")]
    Cancelled,
    /// The run's [`seed`](DatasetRun::seed) does not fit the dataset or
    /// the config; raised before any image is read.
    #[error(transparent)]
    Seed(DeviceSeedError),
}

impl CalibrateDatasetError {
    /// The manifest field the error is about, as a dotted path:
    /// [`RunError::field`] of a [`Run`](Self::Run) error,
    /// [`ManifestError::field`] of a [`Manifest`](Self::Manifest) one,
    /// `None` for the others, which are about the configuration, the
    /// extractor, the seed or the solve.
    pub fn field(&self) -> Option<String> {
        match self {
            Self::Manifest(e) => e.field(),
            Self::Run(e) => e.field(),
            Self::ConfigTopologyMismatch { .. }
            | Self::LaserExtractorRequired { .. }
            | Self::Calibration(_)
            | Self::Seed(_)
            | Self::Cancelled => None,
        }
    }
}

impl From<RunError> for CalibrateDatasetError {
    fn from(err: RunError) -> Self {
        match err {
            RunError::Cancelled => Self::Cancelled,
            other => Self::Run(other),
        }
    }
}

impl From<ManifestError> for CalibrateDatasetError {
    fn from(err: ManifestError) -> Self {
        Self::Manifest(err)
    }
}

impl From<DeviceSeedError> for CalibrateDatasetError {
    fn from(err: DeviceSeedError) -> Self {
        Self::Seed(err)
    }
}

impl From<Error> for CalibrateDatasetError {
    fn from(err: Error) -> Self {
        match err {
            Error::Cancelled => Self::Cancelled,
            other => Self::Calibration(other),
        }
    }
}

/// Calibrates the dataset a manifest describes, end to end.
///
/// Built from a manifest file ([`from_manifest`](Self::from_manifest)) or
/// a [`DatasetSpec`] already in memory ([`new`](Self::new)), set up with
/// the optional settings below, and run by
/// [`calibrate`](Self::calibrate). The manifest's `topology` selects the
/// converter (detection, pairing and screening) and the problem type; the
/// problem's `run_calibration` runs every step and the session's export is
/// returned in a [`DatasetCalibration`].
///
/// Every setting is optional:
///
/// | Setting | Without it |
/// |---|---|
/// | [`config`](Self::config) | the topology's default configuration |
/// | [`cache`](Self::cache) / [`cache_dir`](Self::cache_dir) | every image is detected, nothing is stored |
/// | [`force_redetect`](Self::force_redetect) | cached detections are reused |
/// | [`seed`](Self::seed) | the closed-form initializations |
/// | [`laser_extractor`](Self::laser_extractor) | a laser topology is refused |
/// | [`control`](Self::control) | no progress reports, no cancellation |
/// | [`base_dir`](Self::base_dir) | the manifest's folder ([`from_manifest`](Self::from_manifest)) |
///
/// The export's `diagnostics.image_manifest` names the image of each kept
/// `(view, camera)` slot, and of each laser frame, in the input's view
/// order: the identity of every view the calibration used. Its root is
/// `.`, standing for the base directory, and each frame's path is relative
/// to it (absolute for an image outside it). An export written to another
/// folder restates the root for it with [`ImageManifest::rebased`] through
/// [`CalibrationExport::diagnostics_mut`].
///
/// # Example
///
/// ```no_run
/// use vision_calibration_pipeline::dataset_runner::DatasetRun;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let run = DatasetRun::from_manifest("my_dataset/dataset.toml")?
///     .cache_dir(".detections")
///     .calibrate()?;
/// println!("{} of {} views used", run.usable_views, run.total_views);
/// println!("{}", serde_json::to_string_pretty(&run.export)?);
/// # Ok(())
/// # }
/// ```
#[must_use = "a DatasetRun does nothing until `calibrate` is called"]
pub struct DatasetRun<'a> {
    spec: DatasetSpec,
    base_dir: PathBuf,
    config: Option<CalibrationConfig>,
    cache: RunCache<'a>,
    force_redetect: bool,
    seed: Option<&'a DeviceSeed>,
    laser_extractor: Option<&'a dyn LaserPixelExtractor>,
    control: Option<&'a RunControl>,
}

/// Where a [`DatasetRun`] keeps its detections.
enum RunCache<'a> {
    /// No cache: every image is detected.
    None,
    /// The caller's cache.
    Borrowed(&'a dyn DetectionCache),
    /// A filesystem cache the run opens under this folder, resolved
    /// against the base directory.
    Dir(PathBuf),
}

impl std::fmt::Debug for DatasetRun<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cache: &dyn std::fmt::Debug = match &self.cache {
            RunCache::None => &"none",
            RunCache::Borrowed(_) => &"borrowed",
            RunCache::Dir(dir) => dir,
        };
        f.debug_struct("DatasetRun")
            .field("spec", &self.spec)
            .field("base_dir", &self.base_dir)
            .field("config", &self.config)
            .field("cache", cache)
            .field("force_redetect", &self.force_redetect)
            .field("seed", &self.seed)
            .field(
                "laser_extractor",
                &self.laser_extractor.map(LaserPixelExtractor::name),
            )
            .field("control", &self.control)
            .finish()
    }
}

impl<'a> DatasetRun<'a> {
    /// A run of the manifest file at `path`: TOML for a `.toml` extension,
    /// JSON otherwise. The manifest's relative paths resolve against the
    /// folder that holds it (`.` for a bare file name); [`base_dir`](Self::base_dir)
    /// changes that.
    ///
    /// # Errors
    ///
    /// [`CalibrateDatasetError::Manifest`] when the file cannot be read or
    /// is not a manifest ([`DatasetSpec::from_path`]).
    pub fn from_manifest(path: impl AsRef<Path>) -> Result<Self, CalibrateDatasetError> {
        let path = path.as_ref();
        let spec = DatasetSpec::from_path(path)?;
        let base_dir = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Ok(Self::new(spec, base_dir))
    }

    /// A run of `spec`, a manifest already in memory, whose relative paths
    /// resolve against `base_dir`, usually the folder that holds the
    /// dataset.
    pub fn new(spec: DatasetSpec, base_dir: impl Into<PathBuf>) -> Self {
        Self {
            spec,
            base_dir: base_dir.into(),
            config: None,
            cache: RunCache::None,
            force_redetect: false,
            seed: None,
            laser_extractor: None,
            control: None,
        }
    }

    /// The folder the manifest's relative paths resolve against, in place
    /// of the one given at construction.
    pub fn base_dir(mut self, base_dir: impl Into<PathBuf>) -> Self {
        self.base_dir = base_dir.into();
        self
    }

    /// The problem's configuration, in place of the topology's default
    /// ([`CalibrationConfig::default_for`]). It must be for the manifest's
    /// topology: [`calibrate`](Self::calibrate) refuses another, and an
    /// invalid one, before any image is read.
    pub fn config(mut self, config: CalibrationConfig) -> Self {
        self.config = Some(config);
        self
    }

    /// Keep detections in `cache`: an image the cache has seen with the same
    /// detector and config is not detected again, the others are detected
    /// and stored. Replaces a [`cache_dir`](Self::cache_dir).
    pub fn cache(mut self, cache: &'a dyn DetectionCache) -> Self {
        self.cache = RunCache::Borrowed(cache);
        self
    }

    /// Keep detections in a [`FsDetectionCache`] under `dir`, as
    /// [`cache`](Self::cache) does. A relative `dir` resolves against the
    /// base directory, like the manifest's own paths, so
    /// `.cache_dir(".detections")` keeps them beside the dataset. Replaces
    /// a [`cache`](Self::cache).
    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache = RunCache::Dir(dir.into());
        self
    }

    /// Detect every image again and overwrite its cache entry: for a
    /// detector change the cache key does not capture. Without a cache,
    /// every image is detected anyway.
    pub fn force_redetect(mut self) -> Self {
        self.force_redetect = true;
        self
    }

    /// Start each initialization of the workflow from `seed`: a previous
    /// calibration of the device, or of one of its type, or its datasheet
    /// ([`DeviceSeed::from_calibration`], [`DeviceSeed::from_spec`]).
    ///
    /// The seed is an initial value: the calibration estimates everything
    /// it would estimate unseeded, from the seeded values instead of the
    /// closed-form ones. What the seed holds is used where the workflow
    /// initializes it:
    ///
    /// | Topology | Seeded |
    /// |---|---|
    /// | `planar_intrinsics` | the lens |
    /// | `single_cam_handeye` | the lens, the hand-eye |
    /// | `laserline_device` | the lens, the laser plane |
    /// | `rig_extrinsics` | every lens, the mounts |
    /// | `rig_handeye` | every lens, the mounts, the hand-eye |
    /// | `rig_laserline_device` | the laser planes (the input's upstream calibration gives the cameras and the rig) |
    /// | `rig_handeye_laserline` | every lens, the mounts, the hand-eye, the laser planes |
    ///
    /// A lens is the intrinsics, the distortion and the sensor tilt of a
    /// calibrated lens, or the intrinsics and the tilt of a nominal one (the
    /// distortion then starts at zero). The mounts and the hand-eye are
    /// re-expressed in the frame of the config's reference camera, whatever
    /// the seed's rig frame.
    ///
    /// Two seeded values change how the calibration proceeds, as their
    /// seeded steps document: a seeded tilt of a Scheimpflug camera in
    /// planar intrinsics or single-camera hand-eye runs the intrinsics
    /// refinement bounded around the seed, and a
    /// laserline device holds a Scheimpflug camera's tilt at the seed unless
    /// `camera.fix.sensor` lists the tilts to estimate.
    ///
    /// A seed that does not fit fails [`calibrate`](Self::calibrate) with
    /// [`CalibrateDatasetError::Seed`] before any image is read: a seed
    /// that does not validate; cameras that are not the manifest's
    /// ([`DeviceSeedError::CameraIdsDiffer`]: a seed for some of a device's
    /// cameras is made with [`DeviceSeed::select`]); a calibrated lens of
    /// another model than the config's, projection included
    /// ([`DeviceSeedError::ModelMismatch`]: [`DeviceSeed::nominal`] keeps
    /// only the intrinsics and the tilt) or a nominal tilt for an untilted
    /// model ([`DeviceSeedError::TiltForUntiltedModel`]); a hand-eye of the
    /// other mode ([`DeviceSeedError::HandeyeModeMismatch`]); lenses or
    /// laser planes seeded for some cameras and not others
    /// ([`DeviceSeedError::PartialField`]); a seed of which nothing applies
    /// ([`DeviceSeedError::NothingToSeed`]). A camera whose seed is for
    /// another image size ([`DeviceSeedError::ImageSizeMismatch`]) fails
    /// once the images' headers are read, before any detection.
    pub fn seed(mut self, seed: &'a DeviceSeed) -> Self {
        self.seed = Some(seed);
        self
    }

    /// The laser-line extractor, required by the laser topologies
    /// (`laserline_device`, `rig_laserline_device`,
    /// `rig_handeye_laserline`) and unused by the others.
    pub fn laser_extractor(mut self, extractor: &'a dyn LaserPixelExtractor) -> Self {
        self.laser_extractor = Some(extractor);
        self
    }

    /// Report and stop the run through `control`: it reports each image
    /// read ([`Progress::Detection`], [`Progress::LaserExtraction`]), each
    /// calibration step ([`Progress::Step`]) and each solver iteration
    /// ([`Progress::Iteration`]), and is polled at each of them. Without
    /// one, the run reports nothing and never stops early. A
    /// distortion-aware run (`detector.ringgrid.distortion_aware`) reports
    /// the step `distortion_aware_second_pass` before its second detection,
    /// whose image count starts again from 1.
    ///
    /// [`Progress::Detection`]: vision_calibration_core::Progress::Detection
    /// [`Progress::LaserExtraction`]: vision_calibration_core::Progress::LaserExtraction
    /// [`Progress::Step`]: vision_calibration_core::Progress::Step
    /// [`Progress::Iteration`]: vision_calibration_core::Progress::Iteration
    pub fn control(mut self, control: &'a RunControl) -> Self {
        self.control = Some(control);
        self
    }

    /// Detect, pair and screen the dataset's images, and calibrate.
    ///
    /// # Errors
    ///
    /// - [`CalibrateDatasetError::ConfigTopologyMismatch`],
    ///   [`CalibrateDatasetError::LaserExtractorRequired`], an invalid
    ///   config ([`CalibrateDatasetError::Calibration`]), a choice the
    ///   manifest leaves open ([`RunError::AskUser`]) and
    ///   [`CalibrateDatasetError::Seed`] before any image is read.
    /// - [`CalibrateDatasetError::Run`]: an invalid manifest, a camera whose
    ///   images differ in size ([`RunError::ImageSizeMismatch`]), or
    ///   detection and pairing failures.
    /// - [`CalibrateDatasetError::Calibration`] from the session.
    /// - [`CalibrateDatasetError::Cancelled`] once the control's token is
    ///   cancelled.
    pub fn calibrate(self) -> Result<DatasetCalibration, CalibrateDatasetError> {
        let Self {
            spec,
            base_dir,
            config,
            cache,
            force_redetect,
            seed,
            laser_extractor,
            control,
        } = self;
        let fs_cache;
        let cache: Option<&dyn DetectionCache> = match &cache {
            RunCache::None => None,
            RunCache::Borrowed(cache) => Some(*cache),
            RunCache::Dir(dir) => {
                fs_cache = FsDetectionCache::new(base_dir.join(dir));
                Some(&fs_cache)
            }
        };
        let detection = match cache {
            Some(cache) if force_redetect => Detection::Refresh(cache),
            Some(cache) => Detection::Cached(cache),
            None => Detection::Uncached,
        };
        let no_control = RunControl::default();
        calibrate_dataset_with(
            &spec,
            &base_dir,
            config,
            detection,
            laser_extractor,
            control.unwrap_or(&no_control),
            &ConvertOptions::default(),
            seed,
            &QualityThresholds::default(),
        )
    }
}

/// [`DatasetRun::calibrate`], leaving out of the input what `options`
/// names (a project's exclusions); with no exclusions it is exactly the
/// builder's run. `quality` holds the checks a distortion-aware run's
/// first calibration must pass for a camera to be re-detected through it
/// (the builder's run uses the defaults).
#[allow(clippy::too_many_arguments)] // The builder's settings and the crate-internal exclusions.
pub(crate) fn calibrate_dataset_with(
    spec: &DatasetSpec,
    base_dir: &Path,
    config: Option<CalibrationConfig>,
    detection: Detection<'_>,
    laser_extractor: Option<&dyn LaserPixelExtractor>,
    control: &RunControl,
    options: &ConvertOptions,
    seed: Option<&DeviceSeed>,
    quality: &QualityThresholds,
) -> Result<DatasetCalibration, CalibrateDatasetError> {
    let topology = spec.topology;
    let config = match config {
        Some(config) => config,
        None => CalibrationConfig::try_default_for(topology).ok_or(CalibrateDatasetError::Run(
            RunError::UnsupportedTopology { topology },
        ))?,
    };
    if config.topology() != topology {
        return Err(CalibrateDatasetError::ConfigTopologyMismatch {
            manifest: topology,
            config: config.topology(),
        });
    }
    let config = config.with_manifest_cover(spec)?;
    // An invalid config fails here, before any image is read.
    config.validate()?;
    let laser =
        || laser_extractor.ok_or(CalibrateDatasetError::LaserExtractorRequired { topology });
    let needs_laser = matches!(
        config,
        CalibrationConfig::LaserlineDevice(_)
            | CalibrationConfig::RigLaserlineDevice(_)
            | CalibrationConfig::RigHandeyeLaserline(_)
    );
    if needs_laser {
        laser()?;
    }
    // An open choice in the manifest is asked before any image is read.
    vision_calibration_dataset::validate(spec).map_err(RunError::from)?;
    require_pose_pairing(spec)?;
    // A seed whose cameras are not the manifest's fails here, before any
    // image is read.
    let seed = seed.map(|seed| OrderedSeed::new(seed, spec)).transpose()?;

    // With `detector.ringgrid.distortion_aware`, the run calibrates once,
    // re-detects each camera's images through its calibrated lens and
    // calibrates again; the second calibration is the result. A camera
    // whose first calibration is not trusted keeps its plain detections
    // (`second_pass_lenses`), and the record says so.
    let first = calibrate_once(
        spec,
        base_dir,
        config.clone(),
        detection,
        laser_extractor,
        control,
        options,
        &seed,
    )?;
    if !distortion_aware(spec) {
        return Ok(first);
    }
    let (lens, first_pass) = second_pass_lenses(&first.export, &first.image_sizes, quality)?;
    if lens.iter().all(Option::is_none) {
        // Nothing to re-detect: the second calibration would be the first.
        return Ok(DatasetCalibration {
            first_pass: Some(first_pass),
            ..first
        });
    }
    // The second pass's masks record into the same log, from scratch: a
    // project's unmatched exclusions are the second detection's.
    options.restart_match_log();
    // The second pass's detection and steps report from the start again;
    // this step names it.
    control.report(Progress::step(SECOND_PASS_STEP));
    let second = calibrate_once(
        spec,
        base_dir,
        config,
        detection,
        laser_extractor,
        control,
        &options.through(lens),
        &seed,
    )?;
    Ok(DatasetCalibration {
        first_pass: Some(first_pass),
        ..second
    })
}

/// The [`Progress::Step`] a distortion-aware run reports before its second
/// detection and calibration.
const SECOND_PASS_STEP: &str = "distortion_aware_second_pass";

/// One detection and calibration of [`calibrate_dataset_with`], its
/// detections through the lens models `options` carries, if any.
#[allow(clippy::too_many_arguments)] // The run's settings, resolved once by the caller.
fn calibrate_once(
    spec: &DatasetSpec,
    base_dir: &Path,
    config: CalibrationConfig,
    detection: Detection<'_>,
    laser_extractor: Option<&dyn LaserPixelExtractor>,
    control: &RunControl,
    options: &ConvertOptions,
    seed: &Option<OrderedSeed<'_>>,
) -> Result<DatasetCalibration, CalibrateDatasetError> {
    let topology = spec.topology;
    let laser =
        || laser_extractor.ok_or(CalibrateDatasetError::LaserExtractorRequired { topology });
    // Each arm resolves the seed for its problem (a seed that does not fit
    // the config fails before any image is read), reads the image sizes,
    // builds its problem's input from the manifest, runs every step and
    // wraps the export. The caller checked `config.topology()` against the
    // manifest's, so each arm sees the config variant of its own topology.
    macro_rules! calibrate {
        ($config:ident, $variant:ident, $resolve:expr, $run:expr, $build:expr) => {{
            let resolved = match seed {
                Some(seed) => Some($resolve(seed, &$config)?),
                None => None,
            };
            // A camera whose images differ in size, or whose seed is for
            // images of another size, fails here, before any detection.
            let image_sizes = camera_image_sizes(spec, base_dir)?;
            if let Some(seed) = seed {
                seed.check_image_sizes(&image_sizes)?;
            }
            let run = $build?;
            let image_manifest = run.image_manifest(spec, base_dir);
            let mut export = solve(
                run.input,
                $config,
                |session| $run(session, resolved),
                control,
            )?;
            export.diagnostics.image_manifest = Some(image_manifest);
            Ok(DatasetCalibration {
                export: CalibrationExport::$variant(export),
                image_sizes,
                usable_views: run.usable_views,
                total_views: run.total_views,
                rejected: run.rejected,
                first_pass: None,
            })
        }};
    }
    match config {
        CalibrationConfig::PlanarIntrinsics(c) => calibrate!(
            c,
            PlanarIntrinsics,
            OrderedSeed::planar,
            crate::planar_intrinsics::run_seeded,
            build_planar_input_with(spec, base_dir, detection, control, options)
        ),
        CalibrationConfig::SingleCamHandeye(c) => calibrate!(
            c,
            SingleCamHandeye,
            OrderedSeed::single_cam_handeye,
            crate::single_cam_handeye::run_seeded,
            build_single_cam_handeye_input_with(spec, base_dir, detection, control, options)
        ),
        CalibrationConfig::LaserlineDevice(c) => calibrate!(
            c,
            LaserlineDevice,
            OrderedSeed::laserline_device,
            crate::laserline_device::run_seeded,
            build_laserline_device_input_with(
                spec,
                base_dir,
                detection,
                laser()?,
                control,
                options
            )
        ),
        CalibrationConfig::RigExtrinsics(c) => calibrate!(
            c,
            RigExtrinsics,
            OrderedSeed::rig_extrinsics,
            crate::rig_extrinsics::run_seeded,
            build_rig_extrinsics_input_with(spec, base_dir, detection, control, options)
        ),
        CalibrationConfig::RigHandeye(c) => calibrate!(
            c,
            RigHandeye,
            OrderedSeed::rig_handeye,
            crate::rig_handeye::run_seeded,
            build_rig_handeye_input_with(spec, base_dir, detection, control, options)
        ),
        CalibrationConfig::RigLaserlineDevice(c) => calibrate!(
            c,
            RigLaserlineDevice,
            OrderedSeed::rig_laserline_device,
            crate::rig_laserline_device::run_seeded,
            build_rig_laserline_device_input_with(
                spec,
                base_dir,
                detection,
                laser()?,
                control,
                options
            )
        ),
        CalibrationConfig::RigHandeyeLaserline(c) => calibrate!(
            c,
            RigHandeyeLaserline,
            OrderedSeed::rig_handeye_laserline,
            run_joint_seeded,
            build_rig_handeye_laserline_input_with(
                spec,
                base_dir,
                detection,
                laser()?,
                control,
                options
            )
        ),
    }
}

/// A converter's run result as the export's image manifest: one frame per
/// kept `(view, camera)` slot, in the input's view order, and one laser
/// frame per slot with laser pixels. The root is `.`, the dataset folder
/// `base_dir`; each path is relative to it ([`data_relative_path`]).
pub(super) trait RunFrames {
    fn image_manifest(&self, spec: &DatasetSpec, base_dir: &Path) -> ImageManifest;
}

/// Frames of a one-camera run: the kept views' target images, then the
/// laser images aligned with them.
fn one_camera_manifest(
    spec: &DatasetSpec,
    base_dir: &Path,
    view_paths: &[PathBuf],
    laser_paths: &[PathBuf],
) -> ImageManifest {
    let roi = spec.cameras.first().and_then(|c| c.roi_xywh);
    let target = view_paths
        .iter()
        .enumerate()
        .map(|(view, path)| frame(base_dir, view, 0, path, roi, FrameKind::Target));
    let laser = laser_paths
        .iter()
        .enumerate()
        .map(|(view, path)| frame(base_dir, view, 0, path, roi, FrameKind::Laser));
    ImageManifest::new(".", target.chain(laser).collect())
}

/// Frames of a rig run, `paths[view][camera]`: the target slots, then the
/// laser slots.
fn rig_manifest(
    spec: &DatasetSpec,
    base_dir: &Path,
    view_paths: &[Vec<Option<PathBuf>>],
    laser_paths: &[Vec<Option<PathBuf>>],
) -> ImageManifest {
    let slots = |paths: &'_ [Vec<Option<PathBuf>>], kind: FrameKind| {
        paths
            .iter()
            .enumerate()
            .flat_map(move |(view, cameras)| {
                cameras
                    .iter()
                    .enumerate()
                    .filter_map(move |(camera, path)| {
                        let roi = spec.cameras.get(camera).and_then(|c| c.roi_xywh);
                        path.as_ref()
                            .map(|path| frame(base_dir, view, camera, path, roi, kind))
                    })
            })
            .collect::<Vec<_>>()
    };
    let mut frames = slots(view_paths, FrameKind::Target);
    frames.extend(slots(laser_paths, FrameKind::Laser));
    ImageManifest::new(".", frames)
}

fn frame(
    base_dir: &Path,
    view: usize,
    camera: usize,
    path: &Path,
    roi: Option<[u32; 4]>,
    kind: FrameKind,
) -> FrameRef {
    let mut frame = FrameRef::new(view, camera, data_relative_path(base_dir, path));
    frame.roi = roi.map(|[x, y, w, h]| PixelRect::new(x, y, w, h));
    frame.kind = kind;
    frame
}

impl RunFrames for PlanarRunResult {
    fn image_manifest(&self, spec: &DatasetSpec, base_dir: &Path) -> ImageManifest {
        one_camera_manifest(spec, base_dir, &self.view_paths, &[])
    }
}

impl RunFrames for HandeyeRunResult {
    fn image_manifest(&self, spec: &DatasetSpec, base_dir: &Path) -> ImageManifest {
        one_camera_manifest(spec, base_dir, &self.view_paths, &[])
    }
}

impl RunFrames for LaserlineRunResult {
    fn image_manifest(&self, spec: &DatasetSpec, base_dir: &Path) -> ImageManifest {
        one_camera_manifest(spec, base_dir, &self.view_paths, &self.laser_paths)
    }
}

impl<Meta> RunFrames for RigRunResult<Meta> {
    fn image_manifest(&self, spec: &DatasetSpec, base_dir: &Path) -> ImageManifest {
        rig_manifest(spec, base_dir, &self.view_paths, &[])
    }
}

impl RunFrames for RigLaserlineRunResult {
    fn image_manifest(&self, spec: &DatasetSpec, base_dir: &Path) -> ImageManifest {
        rig_manifest(spec, base_dir, &self.view_paths, &self.laser_paths)
    }
}

impl RunFrames for RigHandeyeLaserlineRunResult {
    fn image_manifest(&self, spec: &DatasetSpec, base_dir: &Path) -> ImageManifest {
        rig_manifest(spec, base_dir, &self.view_paths, &self.laser_paths)
    }
}

/// The joint rig hand-eye laserline run of the dataset path: its warm
/// start and its planes from the resolved seed, or unseeded.
pub(super) fn run_joint_seeded(
    session: &mut CalibrationSession<RigHandeyeLaserlineProblem>,
    seed: Option<(JointManualInit, RigHandeyeSeed)>,
) -> Result<(), Error> {
    match seed {
        Some((manual, rig)) => crate::rig_handeye_laserline::run_seeded(session, manual, Some(rig)),
        None => crate::rig_handeye_laserline::run_seeded(session, JointManualInit::default(), None),
    }
}

pub(super) fn solve<P: ProblemType>(
    input: P::Input,
    config: P::Config,
    run: impl FnOnce(&mut CalibrationSession<P>) -> Result<(), Error>,
    control: &RunControl,
) -> Result<P::Export, Error> {
    let mut session = CalibrationSession::<P>::new();
    session.set_input(input)?;
    session.set_config(config)?;
    session.set_control(control.clone());
    run(&mut session)?;
    session.export()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [ProblemKind; 7] = [
        ProblemKind::PlanarIntrinsics,
        ProblemKind::SingleCamHandeye,
        ProblemKind::LaserlineDevice,
        ProblemKind::RigExtrinsics,
        ProblemKind::RigHandeye,
        ProblemKind::RigLaserlineDevice,
        ProblemKind::RigHandeyeLaserline,
    ];

    #[test]
    fn default_config_matches_its_topology_and_round_trips() {
        for topology in ALL {
            let config = CalibrationConfig::default_for(topology);
            assert_eq!(config.topology(), topology);
            let json = serde_json::to_value(&config).unwrap();
            assert_eq!(json["topology"], serde_json::to_value(topology).unwrap());
            let back: CalibrationConfig = serde_json::from_value(json).unwrap();
            assert_eq!(back.topology(), topology);
        }
    }

    fn rig_manifest(topology: &str, cover: serde_json::Value) -> DatasetSpec {
        serde_json::from_value(serde_json::json!({
            "version": 1,
            "topology": topology,
            "cameras": [
                { "id": "cam0", "images": { "kind": "glob", "pattern": "missing/a*.png" } },
                { "id": "cam1", "images": { "kind": "glob", "pattern": "missing/b*.png" } },
            ],
            "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.02 },
            "target_cover": cover,
            "pose_pairing": { "kind": "by_index" },
        }))
        .unwrap()
    }

    /// A manifest's target cover reaches a config without one; a config
    /// that declares another cover is refused, before any image is read.
    #[test]
    fn the_manifest_cover_reaches_the_config_and_a_conflict_is_refused() {
        use vision_calibration_dataset::TargetCoverSpec;
        let cover = serde_json::json!({ "thickness": { "kind": "estimate", "initial_m": 0.0 } });
        let spec = rig_manifest("rig_extrinsics", cover);
        assert_eq!(spec.target_cover, Some(TargetCoverSpec::estimated(0.0)));
        let config = CalibrationConfig::default_for(ProblemKind::RigExtrinsics)
            .with_manifest_cover(&spec)
            .unwrap();
        let CalibrationConfig::RigExtrinsics(c) = &config else {
            unreachable!()
        };
        assert_eq!(c.target.cover, Some(TargetCoverSpec::estimated(0.0)));
        // The laser topologies: a laserline device's `target`, the joint
        // laser calibration's hand-eye stage's.
        let config = CalibrationConfig::default_for(ProblemKind::RigHandeyeLaserline)
            .with_manifest_cover(&spec)
            .unwrap();
        let CalibrationConfig::RigHandeyeLaserline(c) = &config else {
            unreachable!()
        };
        assert_eq!(
            c.handeye.target.cover,
            Some(TargetCoverSpec::estimated(0.0))
        );
        let mut stated = spec.clone();
        stated.target_cover = Some(TargetCoverSpec::stated(0.0015));
        let config = CalibrationConfig::default_for(ProblemKind::LaserlineDevice)
            .with_manifest_cover(&stated)
            .unwrap();
        let CalibrationConfig::LaserlineDevice(c) = &config else {
            unreachable!()
        };
        assert_eq!(c.target.cover, Some(TargetCoverSpec::stated(0.0015)));

        let mut own = crate::rig_extrinsics::RigExtrinsicsConfig::default();
        own.target.cover = Some(TargetCoverSpec::stated(0.0015));
        let err = DatasetRun::new(spec, ".")
            .config(CalibrationConfig::RigExtrinsics(own))
            .calibrate()
            .unwrap_err();
        assert!(
            err.to_string().contains("differs from the manifest"),
            "{err}"
        );
    }

    /// A cover on a topology that does not model one, or an estimated
    /// thickness on a single camera, is refused before any image is read.
    #[test]
    fn a_cover_where_it_is_not_modelled_is_refused() {
        let cover = serde_json::json!({ "thickness": { "kind": "stated", "thickness_m": 0.001 } });
        let mut spec = rig_manifest("rig_laserline_device", cover);
        spec.upstream_calibration = Some("missing.json".into());
        let err = vision_calibration_dataset::validate(&spec).unwrap_err();
        assert!(err.to_string().contains("target_cover"), "{err}");

        let estimate = serde_json::json!({ "thickness": { "kind": "estimate", "initial_m": 0.0 } });
        let planar: DatasetSpec = serde_json::from_value(serde_json::json!({
            "version": 1,
            "topology": "planar_intrinsics",
            "cameras": [{ "id": "cam0", "images": { "kind": "glob", "pattern": "missing/*.png" } }],
            "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.02 },
            "target_cover": estimate,
        }))
        .unwrap();
        let err = DatasetRun::new(planar, ".").calibrate().unwrap_err();
        assert!(err.to_string().contains("cannot estimate"), "{err}");
    }

    #[test]
    fn config_for_another_topology_fails_before_reading_images() {
        let spec: DatasetSpec = serde_json::from_value(serde_json::json!({
            "version": 1,
            "topology": "planar_intrinsics",
            "cameras": [{ "id": "cam0", "images": { "kind": "glob", "pattern": "missing/*.png" } }],
            "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.02 },
        }))
        .unwrap();
        let err = DatasetRun::new(spec, ".")
            .config(CalibrationConfig::default_for(ProblemKind::RigExtrinsics))
            .calibrate()
            .unwrap_err();
        assert!(matches!(
            err,
            CalibrateDatasetError::ConfigTopologyMismatch {
                manifest: ProblemKind::PlanarIntrinsics,
                config: ProblemKind::RigExtrinsics,
            }
        ));
    }

    /// An invalid config is refused before any image is read: the glob
    /// matches nothing, so reaching detection would be an `EmptyImageMatch`.
    #[test]
    fn an_invalid_config_fails_before_reading_images() {
        let spec: DatasetSpec = serde_json::from_value(serde_json::json!({
            "version": 1,
            "topology": "planar_intrinsics",
            "cameras": [{ "id": "cam0", "images": { "kind": "glob", "pattern": "missing/*.png" } }],
            "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.02 },
        }))
        .unwrap();
        let mut config = PlanarIntrinsicsConfig::default();
        config.solver.max_iters = 0;
        let err = DatasetRun::new(spec, ".")
            .config(CalibrationConfig::PlanarIntrinsics(config))
            .calibrate()
            .unwrap_err();
        assert!(
            matches!(
                err,
                CalibrateDatasetError::Calibration(Error::InvalidInput { .. })
            ),
            "{err:?}"
        );
    }

    /// An open choice in the manifest is asked before any image is read: the
    /// glob matches nothing, so reading images would fail first.
    #[test]
    fn an_open_pose_pairing_is_asked_before_reading_images() {
        let spec: DatasetSpec = serde_json::from_value(serde_json::json!({
            "version": 1,
            "topology": "single_cam_handeye",
            "cameras": [{ "id": "cam0", "images": { "kind": "glob", "pattern": "missing/*.png" } }],
            "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.02 },
            "robot_poses": { "path": "poses.txt", "format": "rowmajor4x4" },
            "pose_convention": {
                "transform": "t_base_tcp",
                "rotation_format": "matrix4x4_row_major",
                "translation_units": "m"
            },
        }))
        .unwrap();
        let err = DatasetRun::new(spec, ".").calibrate().unwrap_err();
        assert!(
            matches!(
                err,
                CalibrateDatasetError::Run(RunError::AskUser { ref field, .. }) if field == "pose_pairing"
            ),
            "{err:?}"
        );
    }

    #[test]
    fn laser_topology_without_extractor_is_a_typed_error() {
        let spec: DatasetSpec = serde_json::from_value(serde_json::json!({
            "version": 1,
            "topology": "laserline_device",
            "cameras": [{
                "id": "cam0",
                "images": { "kind": "glob", "pattern": "missing/*.png" },
                "laser_images": { "kind": "glob", "pattern": "missing/laser_*.png" },
            }],
            "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.02 },
        }))
        .unwrap();
        let err = DatasetRun::new(spec, ".").calibrate().unwrap_err();
        assert!(matches!(
            err,
            CalibrateDatasetError::LaserExtractorRequired {
                topology: ProblemKind::LaserlineDevice
            }
        ));
    }

    /// A planar dataset of eight synthetic views of a 8 × 6 board under
    /// `dir/img`: each image a distinct blank PNG whose detection the cache
    /// holds, the board's corners projected by an ideal camera. Image 3's
    /// detection holds three corners, so the run leaves it out.
    fn planar_dataset(
        dir: &Path,
        cache: &vision_calibration_detect::FsDetectionCache,
    ) -> DatasetSpec {
        use vision_calibration_core::synthetic::{planar, poses};
        use vision_calibration_core::{BrownConrady5, FxFyCxCy, make_pinhole_camera};
        use vision_calibration_detect::{
            CacheKey, CachedFeatures, ChessboardConfig, DetectionCache, DetectorConfig, Feature,
        };

        let camera = make_pinhole_camera(
            FxFyCxCy {
                fx: 800.0,
                fy: 800.0,
                cx: 320.0,
                cy: 240.0,
            },
            BrownConrady5::default(),
        );
        let board = planar::grid_points(8, 6, 0.03);
        let specs = poses::seeded_board_pose_specs(8, 0.3, 7);
        let poses = poses::centered_board_poses(&specs, (0.105, 0.075), 0.6);
        let views = planar::project_views_all(&camera, &board, &poses).unwrap();
        let config = DetectorConfig::Chessboard(ChessboardConfig::new(6, 8, 0.03));
        std::fs::create_dir_all(dir.join("img")).unwrap();
        let mut paths = Vec::new();
        for (i, view) in views.iter().enumerate() {
            let rel = format!("img/view{i:02}.png");
            let mut image = image::GrayImage::new(640, 480);
            image.put_pixel(i as u32, 0, image::Luma([255]));
            image.save(dir.join(&rel)).unwrap();
            let bytes = std::fs::read(dir.join(&rel)).unwrap();
            let mut features: Vec<Feature> = view
                .points_3d
                .iter()
                .zip(&view.points_2d)
                .map(|(p, q)| Feature::new([q.x, q.y], [p.x, p.y, p.z]))
                .collect();
            if i == 3 {
                features.truncate(3);
            }
            let key = CacheKey::for_detection(&bytes, &config, None);
            cache.put(&key, &CachedFeatures::new(features)).unwrap();
            paths.push(rel);
        }
        serde_json::from_value(serde_json::json!({
            "version": 1,
            "topology": "planar_intrinsics",
            "cameras": [{ "id": "cam0", "images": { "kind": "list", "paths": paths } }],
            "target": { "kind": "chessboard", "rows": 6, "cols": 8, "square_size_m": 0.03 },
        }))
        .unwrap()
    }

    /// The export names the image of every view it used, relative to the
    /// dataset folder, in the input's view order: the views' identity.
    #[test]
    fn the_export_records_each_kept_view_s_image() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = vision_calibration_detect::FsDetectionCache::new(tmp.path().join("cache"));
        let spec = planar_dataset(tmp.path(), &cache);
        let run = DatasetRun::new(spec, tmp.path())
            .cache(&cache)
            .calibrate()
            .unwrap();
        assert_eq!((run.usable_views, run.total_views), (7, 8));
        let manifest = run
            .export
            .diagnostics()
            .image_manifest
            .clone()
            .expect("the runner fills the image manifest");
        assert_eq!(manifest.root, Path::new("."));
        let frames: Vec<(usize, usize, PathBuf)> = manifest
            .frames
            .iter()
            .map(|f| (f.view, f.camera, f.path.clone()))
            .collect();
        let expected: Vec<(usize, usize, PathBuf)> = [0, 1, 2, 4, 5, 6, 7]
            .iter()
            .enumerate()
            .map(|(view, i)| (view, 0, PathBuf::from(format!("img/view{i:02}.png"))))
            .collect();
        assert_eq!(frames, expected);
        // Every residual's view has its frame.
        for r in &run.export.diagnostics().per_feature_residuals.target {
            assert!(manifest.frame(r.view, r.camera).is_some());
        }

        // Rebased to an output folder inside the dataset, it still finds them.
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let rebased = manifest.rebased(tmp.path(), &out, tmp.path());
        assert_eq!(rebased.root, Path::new(".."));
        assert!(
            out.join(&rebased.root)
                .join(&rebased.frames[0].path)
                .is_file()
        );
    }

    /// A project's exclusions, resolved, reach the calibration: an excluded
    /// image leaves the export exactly as a rejected detection does, and a
    /// feature exclusion drops its point from the view.
    #[test]
    fn exclusions_reach_the_calibration() {
        use crate::dataset_runner::RejectReason;
        use crate::project::{Exclusions, FeatureExclusion, ImageExclusion};

        let tmp = tempfile::tempdir().unwrap();
        let cache = vision_calibration_detect::FsDetectionCache::new(tmp.path().join("cache"));
        let spec = planar_dataset(tmp.path(), &cache);
        let run = |exclusions: &Exclusions| {
            let options = exclusions.resolve(&spec, tmp.path()).unwrap();
            calibrate_dataset_with(
                &spec,
                tmp.path(),
                None,
                Detection::Cached(&cache),
                None,
                &RunControl::default(),
                &options,
                None,
                &QualityThresholds::default(),
            )
            .unwrap()
        };
        let plain = run(&Exclusions::default());

        // Image 3's detection is under the feature floor; excluding it
        // instead changes the reason and nothing else.
        let mut exclusions = Exclusions::default();
        exclusions
            .images
            .push(ImageExclusion::new("cam0", "img/view03.png"));
        let excluded = run(&exclusions);
        assert_eq!(
            serde_json::to_string(&excluded.export).unwrap(),
            serde_json::to_string(&plain.export).unwrap()
        );
        assert_eq!(plain.rejected[0].reason, RejectReason::TooFewFeatures);
        assert_eq!(excluded.rejected[0].reason, RejectReason::Excluded);
        assert_eq!(excluded.rejected[0].path, plain.rejected[0].path);

        let residuals = |run: &DatasetCalibration| {
            run.export
                .diagnostics()
                .per_feature_residuals
                .target
                .iter()
                .filter(|r| r.view == 0)
                .map(|r| r.target_xyz_m)
                .collect::<Vec<_>>()
        };
        let first = residuals(&plain)[0];
        exclusions
            .features
            .push(FeatureExclusion::new("cam0", "img/view00.png", vec![first]));
        let masked = run(&exclusions);
        let kept = residuals(&masked);
        assert_eq!(kept.len(), residuals(&plain).len() - 1);
        assert!(!kept.contains(&first));
    }

    /// The builder runs exactly the runner's call: the export is the same,
    /// byte for byte, whether the run is built from a spec in memory, from
    /// the manifest file, or with the cache opened from its folder.
    #[test]
    fn the_builder_runs_the_runner_s_call() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = vision_calibration_detect::FsDetectionCache::new(tmp.path().join("cache"));
        let spec = planar_dataset(tmp.path(), &cache);
        let direct = calibrate_dataset_with(
            &spec,
            tmp.path(),
            None,
            Detection::Cached(&cache),
            None,
            &RunControl::default(),
            &ConvertOptions::default(),
            None,
            &QualityThresholds::default(),
        )
        .unwrap();
        let json = |run: &DatasetCalibration| serde_json::to_string(&run.export).unwrap();

        let built = DatasetRun::new(spec.clone(), tmp.path())
            .cache(&cache)
            .calibrate()
            .unwrap();
        assert_eq!(json(&built), json(&direct));
        assert_eq!(built.image_sizes, direct.image_sizes);
        assert_eq!(
            (built.usable_views, built.total_views),
            (direct.usable_views, direct.total_views)
        );
        assert_eq!(built.rejected.len(), direct.rejected.len());

        // From the manifest file, by its absolute path: the test's working
        // directory is not the dataset's, so the images and the cache are
        // found only through the manifest's folder.
        let manifest = tmp.path().join("dataset.json");
        std::fs::write(&manifest, serde_json::to_string(&spec).unwrap()).unwrap();
        assert_ne!(std::env::current_dir().unwrap(), tmp.path());
        let from_file = DatasetRun::from_manifest(&manifest)
            .unwrap()
            .cache_dir("cache")
            .calibrate()
            .unwrap();
        assert_eq!(json(&from_file), json(&direct));
    }

    /// `force_redetect` maps to a refreshed cache: the fixture's blank
    /// images, detected again, hold no board.
    #[test]
    fn force_redetect_detects_every_image_again() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = vision_calibration_detect::FsDetectionCache::new(tmp.path().join("cache"));
        let spec = planar_dataset(tmp.path(), &cache);
        let err = DatasetRun::new(spec, tmp.path())
            .cache(&cache)
            .force_redetect()
            .calibrate()
            .unwrap_err();
        assert!(matches!(err, CalibrateDatasetError::Run(_)), "{err:?}");
    }

    #[test]
    fn a_missing_manifest_is_a_manifest_error() {
        let tmp = tempfile::tempdir().unwrap();
        let err = DatasetRun::from_manifest(tmp.path().join("dataset.toml")).unwrap_err();
        assert!(
            matches!(
                err,
                CalibrateDatasetError::Manifest(ManifestError::Io { .. })
            ),
            "{err:?}"
        );
        assert_eq!(err.field(), None);
    }

    #[test]
    fn calibration_export_handeye_forwards_variant() {
        use nalgebra::{Translation3, UnitQuaternion};
        use vision_calibration_core::{
            BrownConrady5, CameraParams, DistortionParams, FxFyCxCy, Iso3, ProjectionParams,
            SensorParams, Uncertainty,
        };
        use vision_calibration_optim::HandeyeMode;

        use crate::common::{CalibratedCameras, ExportDiagnostics, ProblemKind, VersionedExport};
        use crate::single_cam_handeye::{SingleCamHandeyeExport, SingleCamHandeyeSolution};

        let camera = CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 {
                params: BrownConrady5::default(),
            },
            SensorParams::Identity,
            FxFyCxCy {
                fx: 800.0,
                fy: 800.0,
                cx: 320.0,
                cy: 240.0,
            },
        );
        let he = Iso3::from_parts(
            Translation3::new(0.1, -0.2, 0.3),
            UnitQuaternion::identity(),
        );
        let export = CalibrationExport::SingleCamHandeye(SingleCamHandeyeExport {
            kind: ProblemKind::SingleCamHandeye,
            schema_version: SingleCamHandeyeExport::SCHEMA_VERSION,
            camera,
            handeye: SingleCamHandeyeSolution::new(HandeyeMode::EyeInHand, he, Iso3::identity()),
            cam_se3_target: Vec::new(),
            robot_refinement: None,
            mean_reproj_error: 0.1,
            per_cam_reproj_errors: vec![0.1],
            diagnostics: ExportDiagnostics::default(),
            uncertainty: Uncertainty::default(),
        });
        assert!(export.handeye().is_some());
        assert_eq!(export.camera_params().len(), 1);
    }
}
