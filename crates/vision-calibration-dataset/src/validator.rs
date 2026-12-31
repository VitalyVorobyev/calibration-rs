//! Manifest validation. Catches structural errors that would
//! otherwise surface as a fail-fast `AskUser` event downstream.

use crate::spec::{
    ChessCornersDetectorSpec, CornerRefinerSpec, CornerStrategySpec, DATASET_SPEC_VERSION,
    DatasetSpec, DetectorSpec, ImageNoiseSpec, ImagePattern, ProblemKind, RinggridCenterSpec,
    RinggridCodingSpec, RinggridDetectorSpec, RobotPoseFormat, RobotPoseSource, RotationFormat,
    TargetSpec,
};
use std::ops::RangeInclusive;

use thiserror::Error;

/// Squares per side of the PuzzleBoard master pattern a board is cut from
/// (`calib-targets`' `MASTER_ROWS` and `MASTER_COLS`; the detector refuses a
/// board past it too).
const PUZZLEBOARD_MASTER_SQUARES: u32 = 501;

/// Validation failure modes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ValidationError {
    /// The manifest declares a format version this build does not read.
    #[error("unsupported manifest version {got} (supported: {supported})")]
    UnsupportedVersion {
        /// Version found in the manifest.
        got: u32,
        /// The version this build reads.
        supported: u32,
    },

    /// The manifest still has unresolved fields. The
    /// runner refuses to dispatch until they are filled in.
    #[error("manifest has unresolved fields: {0:?}")]
    Unresolved(Vec<String>),

    /// A topology requires robot poses but `robot_poses` is `None`.
    #[error("topology {topology:?} requires robot_poses but none was given")]
    MissingRobotPoses {
        /// The offending topology.
        topology: ProblemKind,
    },

    /// The number of cameras declared doesn't match what the topology
    /// expects — either too few (single-cam topology with extras) or
    /// too many (rig topology with insufficient cameras for stereo).
    #[error("topology {topology:?} expects {expected_min}..={expected_max} camera(s), got {got}")]
    WrongCameraCount {
        /// The offending topology.
        topology: ProblemKind,
        /// How many cameras were declared.
        got: usize,
        /// Inclusive minimum count for the topology.
        expected_min: usize,
        /// Inclusive maximum count (`usize::MAX` for unbounded rigs).
        expected_max: usize,
    },

    /// `pose_convention` is missing while `robot_poses` is set.
    #[error("robot_poses is set but pose_convention is missing")]
    MissingPoseConvention,

    /// Two cameras share the same id, breaking pairing assumptions.
    #[error("duplicate camera id {0:?}")]
    DuplicateCameraId(String),

    /// A glob pattern is empty or a path list is empty.
    #[error("camera {0:?} has no images")]
    EmptyImagePattern(String),

    /// The pose-column rotation list has the wrong length for the
    /// declared rotation format.
    #[error("rotation columns: format {format:?} expects {expected} columns, got {got}")]
    BadRotationColumnCount {
        /// The declared rotation format.
        format: RotationFormat,
        /// How many rotation columns the user supplied.
        got: usize,
        /// How many were expected.
        expected: usize,
    },

    /// A tabular pose format (csv / json / jsonl) needs a `columns`
    /// mapping to find the pose fields, but none was given.
    #[error("pose format {format:?} requires a columns mapping but none was given")]
    MissingPoseColumns {
        /// The declared pose-file format.
        format: RobotPoseFormat,
    },

    /// The headerless matrix formats (`rowmajor4x4`, `counted4x4`) have a
    /// fixed layout; a `columns` mapping or a non-matrix rotation format
    /// would be silently ignored, so both are rejected up front.
    #[error("matrix pose file {problem}")]
    BadMatrixPoseConfig {
        /// What is inconsistent (human-readable).
        problem: String,
    },

    /// An ROI rectangle has zero width or height.
    #[error("camera {camera_id:?} has degenerate ROI {roi:?}")]
    DegenerateRoi {
        /// The offending camera id.
        camera_id: String,
        /// The ROI as declared in the manifest (`[x, y, w, h]`).
        roi: [u32; 4],
    },

    /// A laser-only manifest field is set on a topology that does not
    /// use it. An ignored field is a fail-fast event —
    /// the user almost certainly selected the wrong topology.
    #[error("topology {topology:?} does not use {field}")]
    FieldUnusedByTopology {
        /// The offending topology.
        topology: ProblemKind,
        /// Dotted path of the unused field (e.g. `"cameras[cam0].laser_images"`).
        field: String,
    },

    /// A laser topology camera is missing its laser-frame source.
    #[error("camera {0:?} needs laser_images for a laser topology")]
    MissingLaserImages(String),

    /// A camera's `laser_images` glob pattern or path list is empty.
    #[error("camera {0:?} has an empty laser_images pattern")]
    EmptyLaserImagePattern(String),

    /// `RigLaserlineDevice` needs a frozen upstream rig hand-eye export.
    #[error(
        "topology {topology:?} requires upstream_calibration \
         (path to a frozen rig hand-eye export JSON) but none was given"
    )]
    MissingUpstreamCalibration {
        /// The offending topology.
        topology: ProblemKind,
    },

    /// Laser extraction parameters are out of range.
    #[error("laser extraction: {0}")]
    BadLaserExtraction(String),

    /// Detector override parameters are out of range.
    #[error("detector override: {0}")]
    BadDetectorOverride(String),

    /// Target geometry or dictionary configuration is invalid.
    #[error("invalid target: {0}")]
    BadTarget(String),
}

impl ValidationError {
    /// The manifest field the error is about, as a dotted path: `target`,
    /// `robot_poses.columns.rotation`, `cameras[cam0].images`. A camera is
    /// named by its id, as [`FieldUnusedByTopology`](Self::FieldUnusedByTopology)
    /// names it; [`DuplicateCameraId`](Self::DuplicateCameraId) names the
    /// `id` of every camera that has it.
    ///
    /// A check of a section's values names the section (`target`,
    /// `detector`, `laser`, `robot_poses`), and the message says which of
    /// its values is wrong. [`Unresolved`](Self::Unresolved) names the first
    /// of its fields; the variant holds them all.
    pub fn field(&self) -> Option<String> {
        let camera = |id: &str, field: &str| Some(format!("cameras[{id}].{field}"));
        match self {
            Self::UnsupportedVersion { .. } => Some("version".into()),
            Self::Unresolved(fields) => fields.first().cloned(),
            Self::MissingRobotPoses { .. } | Self::BadMatrixPoseConfig { .. } => {
                Some("robot_poses".into())
            }
            Self::WrongCameraCount { .. } => Some("cameras".into()),
            Self::MissingPoseConvention => Some("pose_convention".into()),
            Self::DuplicateCameraId(id) => camera(id, "id"),
            Self::EmptyImagePattern(id) => camera(id, "images"),
            Self::BadRotationColumnCount { .. } => Some("robot_poses.columns.rotation".into()),
            Self::MissingPoseColumns { .. } => Some("robot_poses.columns".into()),
            Self::DegenerateRoi { camera_id, .. } => camera(camera_id, "roi_xywh"),
            Self::FieldUnusedByTopology { field, .. } => Some(field.clone()),
            Self::MissingLaserImages(id) | Self::EmptyLaserImagePattern(id) => {
                camera(id, "laser_images")
            }
            Self::MissingUpstreamCalibration { .. } => Some("upstream_calibration".into()),
            Self::BadLaserExtraction(_) => Some("laser".into()),
            Self::BadDetectorOverride(_) => Some("detector".into()),
            Self::BadTarget(_) => Some("target".into()),
        }
    }
}

/// Validate the structural invariants of a manifest. Does not touch
/// the filesystem (e.g. doesn't expand globs). Callers
/// should reject the manifest as soon as any error fires.
pub fn validate(spec: &DatasetSpec) -> Result<(), ValidationError> {
    if spec.version != DATASET_SPEC_VERSION {
        return Err(ValidationError::UnsupportedVersion {
            got: spec.version,
            supported: DATASET_SPEC_VERSION,
        });
    }
    if !spec.unresolved.is_empty() {
        return Err(ValidationError::Unresolved(spec.unresolved.clone()));
    }
    validate_target_cover(spec)?;

    let needs_robot = topology_needs_robot(spec.topology);
    if needs_robot && spec.robot_poses.is_none() {
        return Err(ValidationError::MissingRobotPoses {
            topology: spec.topology,
        });
    }
    if !needs_robot && spec.robot_poses.is_some() {
        return Err(ValidationError::FieldUnusedByTopology {
            topology: spec.topology,
            field: "robot_poses".into(),
        });
    }
    if !needs_robot && spec.pose_convention.is_some() {
        return Err(ValidationError::FieldUnusedByTopology {
            topology: spec.topology,
            field: "pose_convention".into(),
        });
    }

    let (min_cams, max_cams) = topology_camera_range(spec.topology);
    let got = spec.cameras.len();
    if got < min_cams || got > max_cams {
        return Err(ValidationError::WrongCameraCount {
            topology: spec.topology,
            got,
            expected_min: min_cams,
            expected_max: max_cams,
        });
    }

    if spec.robot_poses.is_some() && spec.pose_convention.is_none() {
        return Err(ValidationError::MissingPoseConvention);
    }

    let mut seen_ids = std::collections::HashSet::new();
    for cam in &spec.cameras {
        if !seen_ids.insert(cam.id.clone()) {
            return Err(ValidationError::DuplicateCameraId(cam.id.clone()));
        }
        match &cam.images {
            ImagePattern::Glob { pattern } if pattern.is_empty() => {
                return Err(ValidationError::EmptyImagePattern(cam.id.clone()));
            }
            ImagePattern::List { paths } if paths.is_empty() => {
                return Err(ValidationError::EmptyImagePattern(cam.id.clone()));
            }
            _ => {}
        }
        if let Some(roi) = cam.roi_xywh
            && (roi[2] == 0 || roi[3] == 0)
        {
            return Err(ValidationError::DegenerateRoi {
                camera_id: cam.id.clone(),
                roi,
            });
        }
    }

    validate_target(&spec.target)?;

    validate_detector_override(spec)?;

    validate_laser_fields(spec)?;

    if let Some(robot) = &spec.robot_poses {
        validate_pose_columns(
            robot,
            spec.pose_convention.as_ref().map(|c| c.rotation_format),
        )?;
    }

    Ok(())
}

/// The checks of [`validate`] that make a manifest's robot pose file
/// readable: a `pose_convention` beside `robot_poses`, and a column mapping
/// that fits the file's format. `Ok` when the manifest declares no robot
/// poses.
///
/// Workspace-internal: the dataset runner lists a manifest's pose rows with
/// it while other fields of the manifest are still invalid.
#[doc(hidden)]
pub fn validate_robot_pose_source(spec: &DatasetSpec) -> Result<(), ValidationError> {
    let Some(robot) = &spec.robot_poses else {
        return Ok(());
    };
    let Some(convention) = &spec.pose_convention else {
        return Err(ValidationError::MissingPoseConvention);
    };
    validate_pose_columns(robot, Some(convention.rotation_format))
}

/// A target cover only on the topologies that model it (a stated thickness
/// only where one camera's views cannot determine it), with valid values,
/// and on a laser topology with the surface its laser line scatters at
/// (no default). A rig laserline device takes its cover from the upstream
/// calibration, so its manifest declares none.
fn validate_target_cover(spec: &DatasetSpec) -> Result<(), ValidationError> {
    let Some(cover) = &spec.target_cover else {
        return Ok(());
    };
    match spec.topology {
        ProblemKind::RigExtrinsics | ProblemKind::RigHandeye | ProblemKind::RigHandeyeLaserline => {
        }
        ProblemKind::PlanarIntrinsics
        | ProblemKind::SingleCamHandeye
        | ProblemKind::LaserlineDevice => {
            if cover.is_estimated() {
                return Err(ValidationError::BadTarget(format!(
                    "target_cover.thickness: {:?} cannot estimate a cover's thickness (one \
                     camera's views do not determine it); state it (`kind: stated`)",
                    spec.topology
                )));
            }
        }
        topology => {
            return Err(ValidationError::FieldUnusedByTopology {
                topology,
                field: "target_cover".into(),
            });
        }
    }
    if matches!(
        spec.topology,
        ProblemKind::LaserlineDevice | ProblemKind::RigHandeyeLaserline
    ) && cover.laser_scatter.is_none()
    {
        return Err(ValidationError::BadTarget(format!(
            "target_cover.laser_scatter: {:?} needs where the laser line scatters on the \
             cover (`cover_top` or `pattern`); there is no default",
            spec.topology
        )));
    }
    cover
        .check()
        .map_err(|reason| ValidationError::BadTarget(format!("target_cover.{reason}")))
}

fn validate_target(target: &TargetSpec) -> Result<(), ValidationError> {
    match target {
        TargetSpec::Chessboard {
            rows,
            cols,
            square_size_m,
            ..
        } => {
            if *rows < 2 || *cols < 2 {
                return Err(ValidationError::BadTarget(format!(
                    "chessboard requires rows >= 2 and cols >= 2, got {rows}x{cols}"
                )));
            }
            if !square_size_m.is_finite() || *square_size_m <= 0.0 {
                return Err(ValidationError::BadTarget(format!(
                    "chessboard square_size_m must be finite and > 0, got {square_size_m}"
                )));
            }
        }
        TargetSpec::Charuco {
            rows,
            cols,
            square_size_m,
            marker_size_m,
            dictionary,
        } => {
            if *rows < 2 || *cols < 2 {
                return Err(ValidationError::BadTarget(format!(
                    "charuco requires rows >= 2 and cols >= 2, got {rows}x{cols}"
                )));
            }
            if !square_size_m.is_finite() || *square_size_m <= 0.0 {
                return Err(ValidationError::BadTarget(format!(
                    "charuco square_size_m must be finite and > 0, got {square_size_m}"
                )));
            }
            if !marker_size_m.is_finite()
                || *marker_size_m <= 0.0
                || *marker_size_m > *square_size_m
            {
                return Err(ValidationError::BadTarget(format!(
                    "charuco marker_size_m ({marker_size_m}) must be finite and in (0, square_size_m = {square_size_m}]"
                )));
            }
            if dictionary.trim().is_empty() {
                return Err(ValidationError::BadTarget(
                    "charuco dictionary must not be empty".into(),
                ));
            }
        }
        TargetSpec::Puzzleboard {
            layout,
            cell_size_m,
            origin_row,
            origin_col,
            ..
        } => {
            let trimmed = layout.trim();
            let body = trimmed.strip_prefix("puzzle_").unwrap_or(trimmed);
            let (r_str, c_str) = body.split_once(['x', 'X']).ok_or_else(|| {
                ValidationError::BadTarget(format!(
                    "puzzleboard layout {layout:?} must be \"<rows>x<cols>\""
                ))
            })?;
            let rows: u32 = r_str.parse().map_err(|_| {
                ValidationError::BadTarget(format!(
                    "puzzleboard layout {layout:?} has non-numeric rows"
                ))
            })?;
            let cols: u32 = c_str.parse().map_err(|_| {
                ValidationError::BadTarget(format!(
                    "puzzleboard layout {layout:?} has non-numeric cols"
                ))
            })?;
            if rows < 2 || cols < 2 {
                return Err(ValidationError::BadTarget(format!(
                    "puzzleboard layout {layout:?} requires at least 2x2 cells"
                )));
            }
            // The board is a rectangle of the master pattern.
            if u64::from(*origin_row) + u64::from(rows) > u64::from(PUZZLEBOARD_MASTER_SQUARES)
                || u64::from(*origin_col) + u64::from(cols) > u64::from(PUZZLEBOARD_MASTER_SQUARES)
            {
                return Err(ValidationError::BadTarget(format!(
                    "puzzleboard layout {layout:?} at origin_row = {origin_row}, origin_col = \
                     {origin_col} runs past the {PUZZLEBOARD_MASTER_SQUARES} × \
                     {PUZZLEBOARD_MASTER_SQUARES}-square master pattern"
                )));
            }
            if !cell_size_m.is_finite() || *cell_size_m <= 0.0 {
                return Err(ValidationError::BadTarget(format!(
                    "puzzleboard cell_size_m must be finite and > 0, got {cell_size_m}"
                )));
            }
        }
        TargetSpec::Ringgrid {
            pitch_m,
            rows,
            long_row_cols,
            marker_outer_radius_m,
            marker_inner_radius_m,
            marker_ring_width_m,
            coding,
            ..
        } => {
            if *rows == 0 || *long_row_cols == 0 {
                return Err(ValidationError::BadTarget(format!(
                    "ringgrid requires rows >= 1 and long_row_cols >= 1, got {rows}x{long_row_cols}"
                )));
            }
            if !pitch_m.is_finite() || *pitch_m <= 0.0 {
                return Err(ValidationError::BadTarget(format!(
                    "ringgrid pitch_m must be finite and > 0, got {pitch_m}"
                )));
            }
            if !marker_inner_radius_m.is_finite() || *marker_inner_radius_m <= 0.0 {
                return Err(ValidationError::BadTarget(format!(
                    "ringgrid marker_inner_radius_m must be finite and > 0, got {marker_inner_radius_m}"
                )));
            }
            if !marker_outer_radius_m.is_finite()
                || *marker_outer_radius_m <= *marker_inner_radius_m
            {
                return Err(ValidationError::BadTarget(format!(
                    "ringgrid marker_outer_radius_m ({marker_outer_radius_m}) must be finite and > marker_inner_radius_m ({marker_inner_radius_m})"
                )));
            }
            if !marker_ring_width_m.is_finite() || *marker_ring_width_m < 0.0 {
                return Err(ValidationError::BadTarget(format!(
                    "ringgrid marker_ring_width_m must be finite and >= 0, got {marker_ring_width_m}"
                )));
            }
            match coding {
                RinggridCodingSpec::Coded if *marker_ring_width_m <= 0.0 => {
                    return Err(ValidationError::BadTarget(
                        "coded ringgrid requires marker_ring_width_m > 0".into(),
                    ));
                }
                RinggridCodingSpec::Plain { origin_dots: false } => {
                    return Err(ValidationError::BadTarget(
                        "plain ringgrid without origin_dots is not supported".into(),
                    ));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[allow(deprecated, reason = "a deprecated corner option is still validated")]
fn validate_detector_override(spec: &DatasetSpec) -> Result<(), ValidationError> {
    let Some(detector) = &spec.detector else {
        return Ok(());
    };
    if let Some(chess) = &detector.chess_corners
        && let Some(cov) = &chess.covariance
        && let ImageNoiseSpec::Stated(sigma) = cov.image_noise
        && !(sigma.is_finite() && sigma >= 0.0)
    {
        return Err(ValidationError::BadDetectorOverride(format!(
            "chess_corners.covariance.image_noise.stated must be finite and >= 0 \
             (gray levels), got {sigma}"
        )));
    }
    if let Some(chess) = &detector.chess_corners
        && let Some(value) = chess.threshold_value
    {
        if !(value.is_finite() && value > 0.0) {
            return Err(ValidationError::BadDetectorOverride(format!(
                "chess_corners.threshold_value must be finite and positive, got {value}"
            )));
        }
        if chess.strategy == Some(CornerStrategySpec::Radon) && value > 1.0 {
            return Err(ValidationError::BadDetectorOverride(format!(
                "chess_corners.threshold_value is a fraction of the maximum response \
                 under the radon strategy and must be at most 1, got {value}"
            )));
        }
    }
    if let Some(chess) = &detector.chess_corners
        && let Some(strength) = chess.min_corner_strength
        && !(strength.is_finite() && strength >= 0.0)
    {
        return Err(ValidationError::BadDetectorOverride(format!(
            "chess_corners.min_corner_strength must be finite and >= 0, got {strength}"
        )));
    }
    if let Some(chess) = &detector.chess_corners
        && let Some(refiner) = &chess.refiner
    {
        validate_refiner(refiner, chess.strategy)?;
    }
    if let Some(chess) = &detector.chess_corners {
        validate_upscale(chess, &spec.target)?;
    }
    validate_family_settings(&spec.target, detector)
}

/// The corner refiner's ranges, and the strategy it needs.
#[allow(deprecated, reason = "a deprecated corner option is still validated")]
fn validate_refiner(
    refiner: &CornerRefinerSpec,
    strategy: Option<CornerStrategySpec>,
) -> Result<(), ValidationError> {
    let bad = |message: String| Err(ValidationError::BadDetectorOverride(message));
    match refiner {
        CornerRefinerSpec::SaddlePoint(saddle) => {
            if let Some(radius) = saddle.radius
                && !SADDLE_POINT_RADIUS.contains(&radius)
            {
                return bad(format!(
                    "chess_corners.refiner.saddle_point.radius must be in {}..={} (pixels), \
                     got {radius}",
                    SADDLE_POINT_RADIUS.start(),
                    SADDLE_POINT_RADIUS.end()
                ));
            }
            if let Some(v) = saddle.max_offset
                && !SADDLE_POINT_MAX_OFFSET.contains(&v)
            {
                return bad(format!(
                    "chess_corners.refiner.saddle_point.max_offset must be in [{}, {}] \
                     (pixels), got {v}",
                    SADDLE_POINT_MAX_OFFSET.start(),
                    SADDLE_POINT_MAX_OFFSET.end()
                ));
            }
            for (name, value) in [
                ("det_margin", saddle.det_margin),
                ("min_abs_det", saddle.min_abs_det),
            ] {
                if let Some(v) = value
                    && !(v.is_finite() && v >= 0.0)
                {
                    return bad(format!(
                        "chess_corners.refiner.saddle_point.{name} must be finite and >= 0, \
                         got {v}"
                    ));
                }
            }
        }
        CornerRefinerSpec::CenterOfMass(_) => {
            if strategy == Some(CornerStrategySpec::Radon) {
                return bad(
                    "chess_corners.refiner.center_of_mass is the chess strategy's localizer; \
                     under strategy = \"radon\" leave the refiner out"
                        .to_string(),
                );
            }
        }
        CornerRefinerSpec::RadonLocator(radon) => {
            if strategy == Some(CornerStrategySpec::Radon) {
                return bad(
                    "chess_corners.refiner.radon_locator locates the corners the chess strategy \
                     finds; under strategy = \"radon\" the corners are Radon's already"
                        .to_string(),
                );
            }
            if let Some(d) = radon.max_distance_px
                && !RADON_LOCATOR_MAX_DISTANCE_PX.contains(&d)
            {
                return bad(format!(
                    "chess_corners.refiner.radon_locator.max_distance_px must be in [{}, {}] \
                     (pixels), got {d}",
                    RADON_LOCATOR_MAX_DISTANCE_PX.start(),
                    RADON_LOCATOR_MAX_DISTANCE_PX.end()
                ));
            }
            if let Some(t) = radon.threshold_value
                && !(t.is_finite() && t > 0.0 && t <= 1.0)
            {
                return bad(format!(
                    "chess_corners.refiner.radon_locator.threshold_value must be in (0, 1], \
                     got {t}"
                ));
            }
        }
    }
    Ok(())
}

/// `chess_corners.upscale_2x`: a ChArUco setting, under the ChESS strategy
/// and without a corner covariance. `false` changes nothing and is accepted,
/// except for a PuzzleBoard, whose detector upscales in any case.
#[allow(deprecated, reason = "a deprecated corner option is still validated")]
fn validate_upscale(
    chess: &ChessCornersDetectorSpec,
    target: &TargetSpec,
) -> Result<(), ValidationError> {
    let bad = |message: &str| {
        Err(ValidationError::BadDetectorOverride(format!(
            "chess_corners.upscale_2x {message}"
        )))
    };
    match (chess.upscale_2x, target) {
        (Some(_), TargetSpec::Puzzleboard { .. }) => bad(
            "applies to the charuco target, not puzzleboard: its detector already finds the \
             chess strategy's corners on the image upscaled 2x",
        ),
        (None | Some(false), _) => Ok(()),
        (Some(true), TargetSpec::Chessboard { .. }) => bad(
            "applies to the charuco target, not chessboard: its detector finds the corners on \
             the image as given",
        ),
        (Some(true), TargetSpec::Ringgrid { .. }) => {
            bad("applies to the charuco target, not ringgrid")
        }
        (Some(true), TargetSpec::Charuco { .. }) => {
            if chess.strategy == Some(CornerStrategySpec::Radon) {
                return bad(
                    "needs the chess strategy: the radon strategy supersamples the image 2x \
                     itself",
                );
            }
            if chess.covariance.is_some() {
                return bad(
                    "cannot be combined with chess_corners.covariance: neighbouring pixels of \
                     the upscaled image share their noise, which the covariance does not model",
                );
            }
            Ok(())
        }
    }
}

/// The saddle-point refiner's radius range, pixels: the detector's
/// (`SaddlePointRefiner::RADIUS_RANGE`; the two crates do not depend on each
/// other, and the runner's tests pin the copy).
pub(crate) const SADDLE_POINT_RADIUS: RangeInclusive<u32> = 1..=16;
/// The saddle-point refiner's `max_offset` range, pixels.
pub(crate) const SADDLE_POINT_MAX_OFFSET: RangeInclusive<f32> = 0.0..=16.5;
/// The Radon locator's `max_distance_px` range, pixels.
pub(crate) const RADON_LOCATOR_MAX_DISTANCE_PX: RangeInclusive<f32> = 0.05..=4.0;

/// The per-family detector settings: each within its range, and none that
/// would change anything set for a target family that does not read it (an
/// ignored setting is a fail-fast event). An all-default group is accepted
/// for any target, as `chess_corners` is.
fn validate_family_settings(
    target: &TargetSpec,
    detector: &DetectorSpec,
) -> Result<(), ValidationError> {
    let family = match target {
        TargetSpec::Chessboard { .. } => "chessboard",
        TargetSpec::Charuco { .. } => "charuco",
        TargetSpec::Puzzleboard { .. } => "puzzleboard",
        TargetSpec::Ringgrid { .. } => "ringgrid",
    };
    if let Some(ringgrid) = &detector.ringgrid {
        if let Some(c) = ringgrid.min_confidence
            && !(c.is_finite() && (0.0..=1.0).contains(&c))
        {
            return Err(ValidationError::BadDetectorOverride(format!(
                "ringgrid.min_confidence must be finite and in [0, 1], got {c}"
            )));
        }
        if ringgrid.covariance.is_some()
            && ringgrid.center_method.unwrap_or_default() != RinggridCenterSpec::Photometric
        {
            return Err(ValidationError::BadDetectorOverride(
                "ringgrid.covariance needs ringgrid.center_method = \"photometric\": \
                 ellipse centres carry no covariance"
                    .to_string(),
            ));
        }
        if family != "ringgrid" && *ringgrid != RinggridDetectorSpec::default() {
            return Err(ValidationError::BadDetectorOverride(format!(
                "ringgrid applies to the ringgrid target, not {family}"
            )));
        }
    }
    if detector.measure_blur == Some(true) && !matches!(family, "chessboard" | "puzzleboard") {
        return Err(ValidationError::BadDetectorOverride(format!(
            "measure_blur applies to the chessboard and puzzleboard targets, not {family}"
        )));
    }
    Ok(())
}

/// Laser-field rules: laser topologies require laser
/// sources everywhere; non-laser topologies must not carry any of the
/// laser-only fields (an ignored field is a fail-fast event).
fn validate_laser_fields(spec: &DatasetSpec) -> Result<(), ValidationError> {
    let uses_laser = matches!(
        spec.topology,
        ProblemKind::LaserlineDevice
            | ProblemKind::RigLaserlineDevice
            | ProblemKind::RigHandeyeLaserline
    );

    if !uses_laser {
        if spec.laser.is_some() {
            return Err(ValidationError::FieldUnusedByTopology {
                topology: spec.topology,
                field: "laser".into(),
            });
        }
        if spec.upstream_calibration.is_some() {
            return Err(ValidationError::FieldUnusedByTopology {
                topology: spec.topology,
                field: "upstream_calibration".into(),
            });
        }
        if let Some(cam) = spec.cameras.iter().find(|c| c.laser_images.is_some()) {
            return Err(ValidationError::FieldUnusedByTopology {
                topology: spec.topology,
                field: format!("cameras[{}].laser_images", cam.id),
            });
        }
        return Ok(());
    }

    // Every camera in a laser topology needs a laser source — a rig
    // camera with no laser views would leave its plane unconstrained.
    for cam in &spec.cameras {
        match &cam.laser_images {
            None => return Err(ValidationError::MissingLaserImages(cam.id.clone())),
            Some(ImagePattern::Glob { pattern }) if pattern.is_empty() => {
                return Err(ValidationError::EmptyLaserImagePattern(cam.id.clone()));
            }
            Some(ImagePattern::List { paths }) if paths.is_empty() => {
                return Err(ValidationError::EmptyLaserImagePattern(cam.id.clone()));
            }
            Some(_) => {}
        }
    }

    if let Some(laser) = &spec.laser {
        if !(laser.sigma.is_finite() && laser.sigma > 0.0) {
            return Err(ValidationError::BadLaserExtraction(format!(
                "sigma must be finite and positive, got {}",
                laser.sigma
            )));
        }
        if !(laser.pos_thresh.is_finite() && laser.pos_thresh > 0.0)
            || !(laser.neg_thresh.is_finite() && laser.neg_thresh > 0.0)
        {
            return Err(ValidationError::BadLaserExtraction(format!(
                "edge thresholds must be finite and positive, got pos={} neg={}",
                laser.pos_thresh, laser.neg_thresh
            )));
        }
        // `min_points == 0` makes the runner's `pixels.len() <
        // min_points` drop-bar vacuously false, so an empty extraction
        // counts as a usable view (rig path even increments
        // `per_camera_usable`) and the laser plane is left
        // unconstrained — a misleading "success". Require at least the
        // two points a line needs.
        if laser.min_points < 2 {
            return Err(ValidationError::BadLaserExtraction(format!(
                "min_points must be at least 2, got {}",
                laser.min_points
            )));
        }
        if let Some(margin) = laser.target_margin_m
            && !(margin.is_finite() && margin >= 0.0)
        {
            return Err(ValidationError::BadLaserExtraction(format!(
                "target_margin_m must be finite and at least 0, got {margin}"
            )));
        }
        if let Some(sigma) = laser.line_sigma_px {
            check_line_sigma_px(sigma)?;
        }
    }

    match spec.topology {
        ProblemKind::RigLaserlineDevice if spec.upstream_calibration.is_none() => {
            Err(ValidationError::MissingUpstreamCalibration {
                topology: spec.topology,
            })
        }
        ProblemKind::LaserlineDevice | ProblemKind::RigHandeyeLaserline
            if spec.upstream_calibration.is_some() =>
        {
            // These topologies calibrate their own upstream geometry — an
            // upstream export here means the wrong topology.
            Err(ValidationError::FieldUnusedByTopology {
                topology: spec.topology,
                field: "upstream_calibration".into(),
            })
        }
        _ => Ok(()),
    }
}

/// Whether `sigma` is a laser line's width as `[laser] line_sigma_px` takes
/// it: shared with the runner's correction, which is also called without a
/// manifest.
pub fn check_line_sigma_px(sigma: f64) -> Result<(), ValidationError> {
    if sigma > 0.0 && sigma <= 5.0 {
        Ok(())
    } else {
        Err(ValidationError::BadLaserExtraction(format!(
            "line_sigma_px must be above 0 and at most 5 pixels, got {sigma}"
        )))
    }
}

fn topology_needs_robot(t: ProblemKind) -> bool {
    matches!(
        t,
        ProblemKind::SingleCamHandeye
            | ProblemKind::RigHandeye
            | ProblemKind::RigLaserlineDevice
            | ProblemKind::RigHandeyeLaserline
    )
}

fn topology_camera_range(t: ProblemKind) -> (usize, usize) {
    match t {
        // Single-camera topologies must have exactly one camera; an
        // extra camera in the manifest is almost always a user mistake
        // (wrong topology selected, leftover entry from a copy-paste).
        ProblemKind::PlanarIntrinsics
        | ProblemKind::SingleCamHandeye
        | ProblemKind::LaserlineDevice => (1, 1),
        // Rig topologies need at least two cameras; the upper bound is
        // unconstrained.
        ProblemKind::RigExtrinsics | ProblemKind::RigHandeye | ProblemKind::RigLaserlineDevice => {
            (2, usize::MAX)
        }
        // The joint laser hand-eye also takes one camera carrying its laser
        // (a triangulation head on a robot).
        ProblemKind::RigHandeyeLaserline => (1, usize::MAX),
    }
}

fn validate_pose_columns(
    robot: &RobotPoseSource,
    format: Option<RotationFormat>,
) -> Result<(), ValidationError> {
    let Some(format) = format else {
        // Caller has already produced a `MissingPoseConvention` error
        // if `pose_convention` is `None` while `robot_poses` is set.
        return Ok(());
    };

    let matrix_layout = match robot.format {
        RobotPoseFormat::Rowmajor4x4 => Some("rowmajor4x4 (16 values per line)"),
        RobotPoseFormat::Counted4x4 => Some("counted4x4 (a count, then 4x4 matrices)"),
        RobotPoseFormat::Csv | RobotPoseFormat::Json | RobotPoseFormat::Jsonl => None,
    };
    if let Some(layout) = matrix_layout {
        if robot.columns.is_some() {
            return Err(ValidationError::BadMatrixPoseConfig {
                problem: format!("{layout} is headerless; remove the columns mapping"),
            });
        }
        if robot.matrix_field.is_some() {
            return Err(ValidationError::BadMatrixPoseConfig {
                problem: format!("{layout} is headerless; remove matrix_field"),
            });
        }
        if format != RotationFormat::Matrix4x4RowMajor {
            return Err(ValidationError::BadMatrixPoseConfig {
                problem: format!(
                    "{layout} requires pose_convention.rotation_format = matrix4x4_row_major, \
                     got {format:?}"
                ),
            });
        }
        return Ok(());
    }

    if let Some(field) = &robot.matrix_field {
        if robot.format == RobotPoseFormat::Csv {
            return Err(ValidationError::BadMatrixPoseConfig {
                problem: format!(
                    "matrix_field {field:?} requires a json or jsonl pose file \
                     (CSV rows cannot hold a nested matrix)"
                ),
            });
        }
        if robot.columns.is_some() {
            return Err(ValidationError::BadMatrixPoseConfig {
                problem: format!(
                    "matrix_field {field:?} and a columns mapping are mutually exclusive"
                ),
            });
        }
        if format != RotationFormat::Matrix4x4RowMajor {
            return Err(ValidationError::BadMatrixPoseConfig {
                problem: format!(
                    "matrix_field {field:?} requires pose_convention.rotation_format = \
                     matrix4x4_row_major, got {format:?}"
                ),
            });
        }
        return Ok(());
    }

    let Some(columns) = &robot.columns else {
        return Err(ValidationError::MissingPoseColumns {
            format: robot.format,
        });
    };
    let expected = expected_rotation_columns(format);
    let got = columns.rotation.len();
    if got != expected {
        return Err(ValidationError::BadRotationColumnCount {
            format,
            got,
            expected,
        });
    }
    Ok(())
}

fn expected_rotation_columns(format: RotationFormat) -> usize {
    match format {
        RotationFormat::QuatXyzw | RotationFormat::QuatWxyz => 4,
        RotationFormat::EulerXyzDeg
        | RotationFormat::EulerXyzRad
        | RotationFormat::EulerZyxDeg
        | RotationFormat::EulerZyxRad
        | RotationFormat::AxisAngleRad => 3,
        RotationFormat::Matrix4x4RowMajor => 16,
    }
}

#[cfg(test)]
mod tests {
    #![allow(deprecated, reason = "the deprecated corner options stay tested")]

    use super::*;
    use crate::spec::{
        CameraSource, ChessCornersDetectorSpec, CornerCovarianceSpec, DatasetSpec, DetectorSpec,
        ImageNoiseSpec, ImagePattern, PoseColumnMap, PoseConvention, ProblemKind,
        RinggridCovarianceSpec, RobotPoseFormat, RobotPoseSource, RotationFormat, TargetSpec,
        TransformConvention, TranslationUnits,
    };

    fn planar_chessboard_minimal() -> DatasetSpec {
        DatasetSpec {
            version: 1,
            cameras: vec![CameraSource {
                id: "cam0".into(),
                images: ImagePattern::Glob {
                    pattern: "cam0/*.png".into(),
                },
                roi_xywh: None,
                laser_images: None,
            }],
            target: TargetSpec::Chessboard {
                rows: 9,
                cols: 6,
                square_size_m: 0.025,
            },
            target_cover: None,
            detector: None,
            robot_poses: None,
            laser: None,
            upstream_calibration: None,
            topology: ProblemKind::PlanarIntrinsics,
            pose_pairing: None,
            pose_convention: None,
            unresolved: vec![],
            description: None,
        }
    }

    #[test]
    fn minimal_planar_chessboard_validates() {
        let spec = planar_chessboard_minimal();
        validate(&spec).unwrap();
    }

    #[test]
    fn unknown_manifest_version_is_rejected() {
        let mut spec = planar_chessboard_minimal();
        spec.version = DATASET_SPEC_VERSION + 1;
        assert_eq!(
            validate(&spec).unwrap_err(),
            ValidationError::UnsupportedVersion {
                got: DATASET_SPEC_VERSION + 1,
                supported: DATASET_SPEC_VERSION
            }
        );
    }

    #[test]
    fn manifest_without_version_does_not_parse() {
        let json = serde_json::to_value(planar_chessboard_minimal()).unwrap();
        let mut obj = json.as_object().unwrap().clone();
        obj.remove("version");
        assert!(serde_json::from_value::<DatasetSpec>(obj.into()).is_err());
    }

    #[test]
    fn unresolved_fields_block_validation() {
        let mut spec = planar_chessboard_minimal();
        spec.unresolved.push("pose_convention.transform".into());
        let err = validate(&spec).unwrap_err();
        match err {
            ValidationError::Unresolved(fields) => {
                assert_eq!(fields, vec!["pose_convention.transform".to_string()]);
            }
            other => panic!("expected Unresolved, got {other:?}"),
        }
    }

    #[test]
    fn rig_handeye_requires_robot_poses() {
        let mut spec = planar_chessboard_minimal();
        spec.topology = ProblemKind::RigHandeye;
        spec.cameras.push(CameraSource {
            id: "cam1".into(),
            images: ImagePattern::Glob {
                pattern: "cam1/*.png".into(),
            },
            roi_xywh: None,
            laser_images: None,
        });
        let err = validate(&spec).unwrap_err();
        assert!(matches!(err, ValidationError::MissingRobotPoses { .. }));
    }

    #[test]
    fn planar_topology_rejects_extra_camera() {
        let mut spec = planar_chessboard_minimal();
        spec.cameras.push(CameraSource {
            id: "cam1".into(),
            images: ImagePattern::Glob {
                pattern: "cam1/*.png".into(),
            },
            roi_xywh: None,
            laser_images: None,
        });
        let err = validate(&spec).unwrap_err();
        assert!(matches!(
            err,
            ValidationError::WrongCameraCount {
                expected_min: 1,
                expected_max: 1,
                got: 2,
                ..
            }
        ));
    }

    #[test]
    fn duplicate_camera_id_rejected() {
        let mut spec = planar_chessboard_minimal();
        spec.topology = ProblemKind::RigExtrinsics;
        spec.cameras.push(CameraSource {
            id: "cam0".into(),
            images: ImagePattern::Glob {
                pattern: "cam_dup/*.png".into(),
            },
            roi_xywh: None,
            laser_images: None,
        });
        let err = validate(&spec).unwrap_err();
        assert!(matches!(err, ValidationError::DuplicateCameraId(_)));
    }

    #[test]
    fn rotation_column_count_must_match_format() {
        let robot = RobotPoseSource {
            path: "poses.csv".into(),
            format: RobotPoseFormat::Csv,
            columns: Some(PoseColumnMap {
                pose_id: None,
                tx: "x".into(),
                ty: "y".into(),
                tz: "z".into(),
                // QuatXyzw needs 4 columns; supply 3 to trigger.
                rotation: vec!["rx".into(), "ry".into(), "rz".into()],
            }),
            matrix_field: None,
        };
        let convention = PoseConvention {
            transform: TransformConvention::TBaseTcp,
            rotation_format: RotationFormat::QuatXyzw,
            translation_units: TranslationUnits::M,
        };
        let mut spec = planar_chessboard_minimal();
        spec.topology = ProblemKind::SingleCamHandeye;
        spec.robot_poses = Some(robot);
        spec.pose_convention = Some(convention);
        let err = validate(&spec).unwrap_err();
        assert!(matches!(
            err,
            ValidationError::BadRotationColumnCount {
                expected: 4,
                got: 3,
                ..
            }
        ));
    }

    fn handeye_spec_with(robot: RobotPoseSource, rotation_format: RotationFormat) -> DatasetSpec {
        let mut spec = planar_chessboard_minimal();
        spec.topology = ProblemKind::SingleCamHandeye;
        spec.robot_poses = Some(robot);
        spec.pose_convention = Some(PoseConvention {
            transform: TransformConvention::TBaseTcp,
            rotation_format,
            translation_units: TranslationUnits::M,
        });
        spec
    }

    #[test]
    fn tabular_format_requires_columns() {
        let robot = RobotPoseSource {
            path: "poses.csv".into(),
            format: RobotPoseFormat::Csv,
            columns: None,
            matrix_field: None,
        };
        let err = validate(&handeye_spec_with(robot, RotationFormat::QuatXyzw)).unwrap_err();
        assert!(matches!(
            err,
            ValidationError::MissingPoseColumns {
                format: RobotPoseFormat::Csv
            }
        ));
    }

    #[test]
    fn rowmajor4x4_validates_without_columns() {
        let robot = RobotPoseSource {
            path: "RobotPosesVec.txt".into(),
            format: RobotPoseFormat::Rowmajor4x4,
            columns: None,
            matrix_field: None,
        };
        validate(&handeye_spec_with(robot, RotationFormat::Matrix4x4RowMajor)).unwrap();
    }

    #[test]
    fn counted4x4_validates_and_requires_matrix_rotation() {
        let robot = RobotPoseSource {
            path: "robot_cali.txt".into(),
            format: RobotPoseFormat::Counted4x4,
            columns: None,
            matrix_field: None,
        };
        validate(&handeye_spec_with(
            robot.clone(),
            RotationFormat::Matrix4x4RowMajor,
        ))
        .unwrap();
        let err = validate(&handeye_spec_with(robot, RotationFormat::QuatXyzw)).unwrap_err();
        match err {
            ValidationError::BadMatrixPoseConfig { problem } => {
                assert!(problem.contains("counted4x4"), "got: {problem}");
            }
            other => panic!("expected BadMatrixPoseConfig, got {other:?}"),
        }
    }

    #[test]
    fn rowmajor4x4_rejects_columns_mapping() {
        let robot = RobotPoseSource {
            path: "RobotPosesVec.txt".into(),
            format: RobotPoseFormat::Rowmajor4x4,
            columns: Some(PoseColumnMap {
                pose_id: None,
                tx: "x".into(),
                ty: "y".into(),
                tz: "z".into(),
                rotation: vec![],
            }),
            matrix_field: None,
        };
        let err =
            validate(&handeye_spec_with(robot, RotationFormat::Matrix4x4RowMajor)).unwrap_err();
        match err {
            ValidationError::BadMatrixPoseConfig { problem } => {
                assert!(problem.contains("columns"), "got: {problem}");
            }
            other => panic!("expected BadMatrixPoseConfig, got {other:?}"),
        }
    }

    #[test]
    fn rowmajor4x4_rejects_non_matrix_rotation_format() {
        let robot = RobotPoseSource {
            path: "RobotPosesVec.txt".into(),
            format: RobotPoseFormat::Rowmajor4x4,
            columns: None,
            matrix_field: None,
        };
        let err = validate(&handeye_spec_with(robot, RotationFormat::QuatXyzw)).unwrap_err();
        match err {
            ValidationError::BadMatrixPoseConfig { problem } => {
                assert!(
                    problem.contains("matrix4x4_row_major"),
                    "error must name the required format, got: {problem}"
                );
            }
            other => panic!("expected BadMatrixPoseConfig, got {other:?}"),
        }
    }

    #[test]
    fn degenerate_roi_rejected() {
        let mut spec = planar_chessboard_minimal();
        spec.cameras[0].roi_xywh = Some([0, 0, 0, 480]);
        let err = validate(&spec).unwrap_err();
        assert!(matches!(err, ValidationError::DegenerateRoi { .. }));
    }

    #[test]
    fn detector_chess_threshold_roundtrips() {
        let mut spec = planar_chessboard_minimal();
        spec.detector = Some(DetectorSpec {
            chess_corners: Some(ChessCornersDetectorSpec {
                threshold_value: Some(30.0),
                ..ChessCornersDetectorSpec::default()
            }),
            ..DetectorSpec::default()
        });
        validate(&spec).unwrap();

        let s = serde_json::to_string(&spec).unwrap();
        assert!(s.contains("chess_corners"));
        let back: DatasetSpec = serde_json::from_str(&s).unwrap();
        let chess = back.detector.unwrap().chess_corners.unwrap();
        assert_eq!(chess.threshold_value, Some(30.0));
    }

    #[test]
    fn detector_chess_threshold_mode_is_rejected() {
        // `threshold_mode` is rejected: chess-corners has no threshold mode, only
        // a single absolute `f32`. A manifest carrying the key must fail loudly
        // rather than silently ignore it.
        let err = serde_json::from_str::<ChessCornersDetectorSpec>(
            r#"{"threshold_mode":"relative","threshold_value":0.25}"#,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("threshold_mode"),
            "expected the stale key to be named, got: {err}"
        );
    }

    #[test]
    fn detector_covariance_roundtrips_in_json_and_toml() {
        let json = r#"{"covariance":{"image_noise":{"stated":2.0}}}"#;
        let spec: ChessCornersDetectorSpec = serde_json::from_str(json).unwrap();
        assert_eq!(
            spec.covariance,
            Some(CornerCovarianceSpec {
                image_noise: ImageNoiseSpec::Stated(2.0)
            })
        );
        assert_eq!(serde_json::to_string(&spec).unwrap(), json);

        // `image_noise` defaults to `estimate`; an absent section is off.
        let est: ChessCornersDetectorSpec = serde_json::from_str(r#"{"covariance":{}}"#).unwrap();
        assert_eq!(
            est.covariance.unwrap().image_noise,
            ImageNoiseSpec::Estimate
        );
        let est2: ChessCornersDetectorSpec =
            serde_json::from_str(r#"{"covariance":{"image_noise":"estimate"}}"#).unwrap();
        assert_eq!(est2, est);
        assert_eq!(
            serde_json::from_str::<ChessCornersDetectorSpec>("{}")
                .unwrap()
                .covariance,
            None
        );
        assert_eq!(
            serde_json::to_string(&ChessCornersDetectorSpec::default()).unwrap(),
            "{}"
        );

        let toml_spec: ChessCornersDetectorSpec =
            toml::from_str("[covariance]\nimage_noise = { stated = 2.0 }\n").unwrap();
        assert_eq!(toml_spec.covariance, spec.covariance);
    }

    #[test]
    fn detector_covariance_rejects_unknown_keys_and_bad_sigma() {
        assert!(
            serde_json::from_str::<ChessCornersDetectorSpec>(
                r#"{"covariance":{"image_noise":"estimate","sigma":1.0}}"#
            )
            .is_err()
        );
        let with = |noise: ImageNoiseSpec| {
            let mut spec = planar_chessboard_minimal();
            spec.detector = Some(DetectorSpec {
                chess_corners: Some(ChessCornersDetectorSpec {
                    covariance: Some(CornerCovarianceSpec { image_noise: noise }),
                    ..ChessCornersDetectorSpec::default()
                }),
                ..DetectorSpec::default()
            });
            spec
        };
        validate(&with(ImageNoiseSpec::Stated(0.0))).unwrap();
        validate(&with(ImageNoiseSpec::Estimate)).unwrap();
        for bad in [-1.0, f32::NAN, f32::INFINITY] {
            let err = validate(&with(ImageNoiseSpec::Stated(bad))).unwrap_err();
            assert!(matches!(err, ValidationError::BadDetectorOverride(_)));
        }
    }

    #[test]
    fn detector_chess_threshold_must_be_positive() {
        let mut spec = planar_chessboard_minimal();
        spec.detector = Some(DetectorSpec {
            chess_corners: Some(ChessCornersDetectorSpec {
                threshold_value: Some(0.0),
                ..ChessCornersDetectorSpec::default()
            }),
            ..DetectorSpec::default()
        });
        let err = validate(&spec).unwrap_err();
        assert!(matches!(err, ValidationError::BadDetectorOverride(_)));
    }

    #[test]
    fn detector_radon_threshold_is_a_fraction() {
        let with = |threshold: f32| {
            let mut spec = planar_chessboard_minimal();
            spec.detector = Some(DetectorSpec {
                chess_corners: Some(ChessCornersDetectorSpec {
                    strategy: Some(CornerStrategySpec::Radon),
                    threshold_value: Some(threshold),
                    ..ChessCornersDetectorSpec::default()
                }),
                ..DetectorSpec::default()
            });
            spec
        };
        validate(&with(0.2)).unwrap();
        let err = validate(&with(15.0)).unwrap_err();
        assert!(matches!(err, ValidationError::BadDetectorOverride(_)));
    }

    #[test]
    fn json_roundtrip_minimal() {
        let spec = planar_chessboard_minimal();
        let s = serde_json::to_string(&spec).unwrap();
        let back: DatasetSpec = serde_json::from_str(&s).unwrap();
        assert_eq!(back.cameras.len(), 1);
        assert!(back.unresolved.is_empty());
    }

    // ── Laser fields (ADR 0016) ─────────────────────────────────────────

    /// Minimal valid single-camera laserline manifest.
    fn laserline_minimal() -> DatasetSpec {
        let mut spec = planar_chessboard_minimal();
        spec.topology = ProblemKind::LaserlineDevice;
        spec.cameras[0].laser_images = Some(ImagePattern::Glob {
            pattern: "cam0/laser_*.png".into(),
        });
        spec
    }

    /// Minimal valid rig laserline manifest (2 cameras, rowmajor poses).
    fn rig_laserline_minimal() -> DatasetSpec {
        let mut spec = laserline_minimal();
        spec.topology = ProblemKind::RigLaserlineDevice;
        spec.cameras.push(CameraSource {
            id: "cam1".into(),
            images: ImagePattern::Glob {
                pattern: "cam1/*.png".into(),
            },
            roi_xywh: None,
            laser_images: Some(ImagePattern::Glob {
                pattern: "cam1/laser_*.png".into(),
            }),
        });
        spec.robot_poses = Some(RobotPoseSource {
            path: "poses.txt".into(),
            format: RobotPoseFormat::Rowmajor4x4,
            columns: None,
            matrix_field: None,
        });
        spec.pose_convention = Some(PoseConvention {
            transform: TransformConvention::TBaseTcp,
            rotation_format: RotationFormat::Matrix4x4RowMajor,
            translation_units: TranslationUnits::M,
        });
        spec.upstream_calibration = Some("rig_handeye_export.json".into());
        spec
    }

    fn rig_handeye_laserline_minimal() -> DatasetSpec {
        let mut spec = rig_laserline_minimal();
        spec.topology = ProblemKind::RigHandeyeLaserline;
        spec.upstream_calibration = None;
        spec
    }

    /// The laser topologies take a target cover where they model it: a
    /// laserline device a stated thickness only, the joint rig hand-eye
    /// laser calibration an estimated one too, both with the surface the
    /// line scatters at; a rig laserline device takes its cover from the
    /// upstream calibration and refuses one here.
    #[test]
    fn laser_topologies_take_the_cover_they_model() {
        let top = crate::LaserScatter::CoverTop;
        let stated = crate::TargetCoverSpec::stated(0.0015).with_laser_scatter(top);
        let estimated = crate::TargetCoverSpec::estimated(0.0).with_laser_scatter(top);

        let mut spec = laserline_minimal();
        spec.target_cover = Some(stated);
        validate(&spec).unwrap();
        spec.target_cover = Some(estimated);
        let err = validate(&spec).unwrap_err();
        assert!(err.to_string().contains("cannot estimate"), "{err}");

        let mut spec = rig_handeye_laserline_minimal();
        spec.target_cover = Some(estimated);
        validate(&spec).unwrap();
        // Where the line scatters has no default.
        spec.target_cover = Some(crate::TargetCoverSpec::estimated(0.0));
        let err = validate(&spec).unwrap_err();
        assert!(err.to_string().contains("laser_scatter"), "{err}");
        let mut spec = laserline_minimal();
        spec.target_cover = Some(crate::TargetCoverSpec::stated(0.0015));
        assert!(validate(&spec).is_err());
        // A non-laser topology ignores it.
        let mut spec = planar_chessboard_minimal();
        spec.target_cover = Some(stated);
        validate(&spec).unwrap();

        let mut spec = rig_laserline_minimal();
        spec.target_cover = Some(stated);
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::FieldUnusedByTopology { .. }
        ));
    }

    #[test]
    fn laserline_manifests_validate() {
        validate(&laserline_minimal()).unwrap();
        validate(&rig_laserline_minimal()).unwrap();
        validate(&rig_handeye_laserline_minimal()).unwrap();
    }

    #[test]
    fn the_joint_laser_hand_eye_takes_one_camera() {
        // One camera carrying its laser, on a robot: a triangulation head.
        let mut head = rig_handeye_laserline_minimal();
        head.cameras.truncate(1);
        validate(&head).unwrap();
        // The rig laser device still needs a rig.
        let mut rig = rig_laserline_minimal();
        rig.cameras.truncate(1);
        assert!(matches!(
            validate(&rig).unwrap_err(),
            ValidationError::WrongCameraCount {
                expected_min: 2,
                got: 1,
                ..
            }
        ));
    }

    #[test]
    fn laser_fields_rejected_on_non_laser_topology() {
        let mut spec = planar_chessboard_minimal();
        spec.laser = Some(crate::spec::LaserExtractionSpec::default());
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::FieldUnusedByTopology { .. }
        ));

        let mut spec = planar_chessboard_minimal();
        spec.upstream_calibration = Some("export.json".into());
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::FieldUnusedByTopology { .. }
        ));

        let mut spec = planar_chessboard_minimal();
        spec.cameras[0].laser_images = Some(ImagePattern::Glob {
            pattern: "laser_*.png".into(),
        });
        match validate(&spec).unwrap_err() {
            ValidationError::FieldUnusedByTopology { field, .. } => {
                assert_eq!(field, "cameras[cam0].laser_images");
            }
            other => panic!("expected FieldUnusedByTopology, got {other:?}"),
        }
    }

    #[test]
    fn laser_topology_requires_laser_images_on_every_camera() {
        let mut spec = laserline_minimal();
        spec.cameras[0].laser_images = None;
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::MissingLaserImages(_)
        ));

        let mut spec = rig_laserline_minimal();
        spec.cameras[1].laser_images = None;
        match validate(&spec).unwrap_err() {
            ValidationError::MissingLaserImages(id) => assert_eq!(id, "cam1"),
            other => panic!("expected MissingLaserImages, got {other:?}"),
        }
    }

    #[test]
    fn rig_laserline_requires_upstream_and_robot_poses() {
        let mut spec = rig_laserline_minimal();
        spec.upstream_calibration = None;
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::MissingUpstreamCalibration { .. }
        ));

        let mut spec = rig_laserline_minimal();
        spec.robot_poses = None;
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::MissingRobotPoses { .. }
        ));
    }

    #[test]
    fn single_cam_laserline_rejects_upstream() {
        let mut spec = laserline_minimal();
        spec.upstream_calibration = Some("export.json".into());
        match validate(&spec).unwrap_err() {
            ValidationError::FieldUnusedByTopology { field, .. } => {
                assert_eq!(field, "upstream_calibration");
            }
            other => panic!("expected FieldUnusedByTopology, got {other:?}"),
        }
    }

    #[test]
    fn rig_handeye_laserline_rejects_upstream_but_requires_robot() {
        let mut spec = rig_handeye_laserline_minimal();
        spec.upstream_calibration = Some("export.json".into());
        match validate(&spec).unwrap_err() {
            ValidationError::FieldUnusedByTopology { field, .. } => {
                assert_eq!(field, "upstream_calibration");
            }
            other => panic!("expected FieldUnusedByTopology, got {other:?}"),
        }

        let mut spec = rig_handeye_laserline_minimal();
        spec.robot_poses = None;
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::MissingRobotPoses { .. }
        ));
    }

    #[test]
    fn bad_laser_extraction_params_rejected() {
        let mut spec = laserline_minimal();
        spec.laser = Some(crate::spec::LaserExtractionSpec {
            sigma: 0.0,
            ..Default::default()
        });
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::BadLaserExtraction(_)
        ));
    }

    #[test]
    fn zero_min_points_rejected() {
        // A zero (or one) drop-bar would let empty extractions pass as
        // usable views, leaving the laser plane unconstrained.
        for min_points in [0, 1] {
            let mut spec = laserline_minimal();
            spec.laser = Some(crate::spec::LaserExtractionSpec {
                min_points,
                ..Default::default()
            });
            assert!(
                matches!(
                    validate(&spec).unwrap_err(),
                    ValidationError::BadLaserExtraction(_)
                ),
                "min_points={min_points} should be rejected"
            );
        }
    }

    #[test]
    fn a_target_margin_is_a_length() {
        for (margin, accepted) in [
            (0.0, true),
            (0.003, true),
            (-0.001, false),
            (f64::NAN, false),
        ] {
            let mut spec = laserline_minimal();
            spec.laser = Some(crate::spec::LaserExtractionSpec {
                target_margin_m: Some(margin),
                ..Default::default()
            });
            assert_eq!(
                validate(&spec).is_ok(),
                accepted,
                "target_margin_m={margin}"
            );
        }
        let absent = serde_json::to_string(&crate::spec::LaserExtractionSpec::default()).unwrap();
        assert!(!absent.contains("target_margin_m"));
    }

    #[test]
    fn a_line_width_is_a_few_pixels() {
        for (sigma, accepted) in [
            (0.8, true),
            (5.0, true),
            (5.1, false),
            (0.0, false),
            (-1.0, false),
            (f64::NAN, false),
            (f64::INFINITY, false),
        ] {
            let mut spec = laserline_minimal();
            let mut laser = crate::spec::LaserExtractionSpec::new();
            laser.line_sigma_px = Some(sigma);
            spec.laser = Some(laser);
            match validate(&spec) {
                Ok(()) => assert!(accepted, "line_sigma_px={sigma}"),
                Err(e) => {
                    assert!(!accepted, "line_sigma_px={sigma}");
                    assert!(matches!(e, ValidationError::BadLaserExtraction(_)), "{e}");
                }
            }
        }
    }

    #[test]
    fn a_line_width_round_trips_and_is_absent_by_default() {
        let mut laser = crate::spec::LaserExtractionSpec::new();
        let absent = serde_json::to_string(&laser).unwrap();
        assert!(!absent.contains("line_sigma_px"));
        laser.line_sigma_px = Some(0.8);
        let text = serde_json::to_string(&laser).unwrap();
        let back: crate::spec::LaserExtractionSpec = serde_json::from_str(&text).unwrap();
        assert_eq!(back, laser);
    }

    #[test]
    fn empty_laser_pattern_rejected() {
        let mut spec = laserline_minimal();
        spec.cameras[0].laser_images = Some(ImagePattern::List { paths: vec![] });
        assert!(matches!(
            validate(&spec).unwrap_err(),
            ValidationError::EmptyLaserImagePattern(_)
        ));
    }

    // ── matrix_field (ADR 0016) ─────────────────────────────────────────

    fn matrix_field_robot() -> RobotPoseSource {
        RobotPoseSource {
            path: "poses.json".into(),
            format: RobotPoseFormat::Json,
            columns: None,
            matrix_field: Some("tcp2base".into()),
        }
    }

    #[test]
    fn matrix_field_json_validates() {
        validate(&handeye_spec_with(
            matrix_field_robot(),
            RotationFormat::Matrix4x4RowMajor,
        ))
        .unwrap();
    }

    #[test]
    fn matrix_field_rejects_csv_and_columns_and_non_matrix_rotation() {
        let mut robot = matrix_field_robot();
        robot.format = RobotPoseFormat::Csv;
        assert!(matches!(
            validate(&handeye_spec_with(robot, RotationFormat::Matrix4x4RowMajor)).unwrap_err(),
            ValidationError::BadMatrixPoseConfig { .. }
        ));

        let mut robot = matrix_field_robot();
        robot.columns = Some(PoseColumnMap {
            pose_id: None,
            tx: "x".into(),
            ty: "y".into(),
            tz: "z".into(),
            rotation: vec![],
        });
        assert!(matches!(
            validate(&handeye_spec_with(robot, RotationFormat::Matrix4x4RowMajor)).unwrap_err(),
            ValidationError::BadMatrixPoseConfig { .. }
        ));

        assert!(matches!(
            validate(&handeye_spec_with(
                matrix_field_robot(),
                RotationFormat::QuatXyzw
            ))
            .unwrap_err(),
            ValidationError::BadMatrixPoseConfig { .. }
        ));
    }

    #[test]
    fn laser_spec_json_roundtrip_with_defaults() {
        // An omitted `[laser]` table and an explicit default must
        // deserialize identically; partial tables fill from defaults.
        let spec = rig_laserline_minimal();
        let s = serde_json::to_string(&spec).unwrap();
        assert!(!s.contains("\"laser\":"), "None laser stays off the wire");
        let partial: crate::spec::LaserExtractionSpec =
            serde_json::from_str(r#"{"min_points": 120}"#).unwrap();
        assert_eq!(partial.min_points, 120);
        assert_eq!(partial.sigma, 1.2);
    }

    #[test]
    fn bad_targets_nan_overrides_and_unused_robot_poses_are_rejected() {
        let mut small_board = planar_chessboard_minimal();
        small_board.target = TargetSpec::chessboard(1, 6, 0.025);
        assert!(matches!(
            validate(&small_board).unwrap_err(),
            ValidationError::BadTarget(_)
        ));

        let mut bad_charuco = planar_chessboard_minimal();
        bad_charuco.target = TargetSpec::charuco(6, 6, 0.02, 0.03, "DICT_4X4_50");
        assert!(matches!(
            validate(&bad_charuco).unwrap_err(),
            ValidationError::BadTarget(_)
        ));

        let mut bad_puzzle = planar_chessboard_minimal();
        bad_puzzle.target = TargetSpec::puzzleboard("not_a_grid", 0.01);
        assert!(matches!(
            validate(&bad_puzzle).unwrap_err(),
            ValidationError::BadTarget(_)
        ));

        let mut bad_ring = planar_chessboard_minimal();
        bad_ring.target = TargetSpec::ringgrid(0.01, 5, 5, 0.002, 0.003, 0.001);
        assert!(matches!(
            validate(&bad_ring).unwrap_err(),
            ValidationError::BadTarget(_)
        ));

        let mut unused_robot = planar_chessboard_minimal();
        unused_robot.robot_poses = Some(RobotPoseSource {
            path: "poses.txt".into(),
            format: RobotPoseFormat::Rowmajor4x4,
            columns: None,
            matrix_field: None,
        });
        assert!(matches!(
            validate(&unused_robot).unwrap_err(),
            ValidationError::FieldUnusedByTopology { ref field, .. } if field == "robot_poses"
        ));

        let mut nan_thresh = planar_chessboard_minimal();
        nan_thresh.detector = Some(DetectorSpec {
            chess_corners: Some(ChessCornersDetectorSpec {
                threshold_value: Some(f32::NAN),
                min_corner_strength: None,
                strategy: None,
                covariance: None,
                refiner: None,
                upscale_2x: None,
            }),
            ..DetectorSpec::default()
        });
        assert!(matches!(
            validate(&nan_thresh).unwrap_err(),
            ValidationError::BadDetectorOverride(_)
        ));

        let mut nan_laser = laserline_minimal();
        nan_laser.laser = Some(crate::spec::LaserExtractionSpec {
            sigma: f64::NAN,
            ..Default::default()
        });
        assert!(matches!(
            validate(&nan_laser).unwrap_err(),
            ValidationError::BadLaserExtraction(_)
        ));
    }

    /// Every variant and the field it names; `field` matches exhaustively,
    /// so a new variant does not build until it has its decision there.
    #[test]
    fn every_variant_names_its_field() {
        use ValidationError as E;
        let table: Vec<(ValidationError, Option<&str>)> = vec![
            (
                E::UnsupportedVersion {
                    got: 9,
                    supported: 1,
                },
                Some("version"),
            ),
            (
                E::Unresolved(vec!["target".into(), "pose_convention".into()]),
                Some("target"),
            ),
            (E::Unresolved(vec![]), None),
            (
                E::MissingRobotPoses {
                    topology: ProblemKind::RigHandeye,
                },
                Some("robot_poses"),
            ),
            (
                E::WrongCameraCount {
                    topology: ProblemKind::PlanarIntrinsics,
                    got: 2,
                    expected_min: 1,
                    expected_max: 1,
                },
                Some("cameras"),
            ),
            (E::MissingPoseConvention, Some("pose_convention")),
            (
                E::DuplicateCameraId("cam0".into()),
                Some("cameras[cam0].id"),
            ),
            (
                E::EmptyImagePattern("cam1".into()),
                Some("cameras[cam1].images"),
            ),
            (
                E::BadRotationColumnCount {
                    format: RotationFormat::QuatXyzw,
                    got: 3,
                    expected: 4,
                },
                Some("robot_poses.columns.rotation"),
            ),
            (
                E::MissingPoseColumns {
                    format: RobotPoseFormat::Csv,
                },
                Some("robot_poses.columns"),
            ),
            (
                E::BadMatrixPoseConfig {
                    problem: "x".into(),
                },
                Some("robot_poses"),
            ),
            (
                E::DegenerateRoi {
                    camera_id: "cam0".into(),
                    roi: [0, 0, 0, 1],
                },
                Some("cameras[cam0].roi_xywh"),
            ),
            (
                E::FieldUnusedByTopology {
                    topology: ProblemKind::PlanarIntrinsics,
                    field: "cameras[cam0].laser_images".into(),
                },
                Some("cameras[cam0].laser_images"),
            ),
            (
                E::MissingLaserImages("cam0".into()),
                Some("cameras[cam0].laser_images"),
            ),
            (
                E::EmptyLaserImagePattern("cam0".into()),
                Some("cameras[cam0].laser_images"),
            ),
            (
                E::MissingUpstreamCalibration {
                    topology: ProblemKind::RigLaserlineDevice,
                },
                Some("upstream_calibration"),
            ),
            (E::BadLaserExtraction("x".into()), Some("laser")),
            (E::BadDetectorOverride("x".into()), Some("detector")),
            (E::BadTarget("x".into()), Some("target")),
        ];
        for (error, expected) in table {
            assert_eq!(error.field().as_deref(), expected, "{error:?}");
        }
        // The validator's own errors name the field they are raised for.
        let mut spec = planar_chessboard_minimal();
        spec.cameras[0].roi_xywh = Some([0, 0, 0, 480]);
        assert_eq!(
            validate(&spec).unwrap_err().field().as_deref(),
            Some("cameras[cam0].roi_xywh")
        );
    }

    /// The per-family detector settings: in range, and refused for a target
    /// family that does not read them unless they change nothing.
    #[test]
    fn family_detector_settings_apply_to_their_family() {
        let ringgrid = TargetSpec::ringgrid(0.02, 5, 5, 0.006, 0.003, 0.001);
        let with = |target: &TargetSpec, detector: DetectorSpec| {
            let mut spec = planar_chessboard_minimal();
            spec.target = target.clone();
            spec.detector = Some(detector);
            validate(&spec)
        };
        let mut floor = RinggridDetectorSpec::new();
        floor.min_confidence = Some(0.17);
        let rings = DetectorSpec {
            ringgrid: Some(floor),
            ..DetectorSpec::default()
        };
        with(&ringgrid, rings).unwrap();
        let err = with(&planar_chessboard_minimal().target, rings).unwrap_err();
        assert!(err.to_string().contains("ringgrid applies to"), "{err}");
        // An all-default group changes nothing and is accepted anywhere.
        let empty = DetectorSpec {
            ringgrid: Some(RinggridDetectorSpec::new()),
            measure_blur: Some(false),
            ..DetectorSpec::default()
        };
        with(&planar_chessboard_minimal().target, empty).unwrap();

        for bad in [-0.1, 1.5, f64::NAN] {
            let mut floor = RinggridDetectorSpec::new();
            floor.min_confidence = Some(bad);
            let detector = DetectorSpec {
                ringgrid: Some(floor),
                ..DetectorSpec::default()
            };
            let err = with(&ringgrid, detector).unwrap_err();
            assert!(err.to_string().contains("ringgrid.min_confidence"), "{err}");
            assert_eq!(err.field().as_deref(), Some("detector"));
        }

        // The covariance needs photometric centres, and only a ring grid
        // reads it.
        let mut weighted = RinggridDetectorSpec::new();
        weighted.covariance = Some(RinggridCovarianceSpec::new());
        let ellipse = DetectorSpec {
            ringgrid: Some(weighted),
            ..DetectorSpec::default()
        };
        let err = with(&ringgrid, ellipse).unwrap_err();
        assert!(err.to_string().contains("ringgrid.covariance"), "{err}");
        assert!(err.to_string().contains("photometric"), "{err}");
        weighted.center_method = Some(RinggridCenterSpec::Photometric);
        let photometric = DetectorSpec {
            ringgrid: Some(weighted),
            ..DetectorSpec::default()
        };
        with(&ringgrid, photometric).unwrap();
        let err = with(&planar_chessboard_minimal().target, photometric).unwrap_err();
        assert!(err.to_string().contains("ringgrid applies to"), "{err}");

        let blur = DetectorSpec {
            measure_blur: Some(true),
            ..DetectorSpec::default()
        };
        with(&planar_chessboard_minimal().target, blur).unwrap();
        with(&TargetSpec::puzzleboard("puzzle_12x12", 0.012), blur).unwrap();
        for target in [
            ringgrid,
            TargetSpec::charuco(5, 7, 0.03, 0.02, "DICT_4X4_50"),
        ] {
            let err = with(&target, blur).unwrap_err();
            assert!(err.to_string().contains("measure_blur applies to"), "{err}");
        }
    }

    /// A PuzzleBoard is a rectangle of the 501 × 501 master pattern: an
    /// origin that keeps it inside validates, one past it does not, and the
    /// origin round-trips through the manifest, left out at the master's.
    #[test]
    fn a_puzzleboard_origin_is_validated_and_round_trips() {
        let mut spec = planar_chessboard_minimal();
        for (origin, ok) in [
            ((0, 0), true),
            ((489, 489), true),
            ((490, 0), false),
            ((0, 490), false),
        ] {
            spec.target =
                TargetSpec::puzzleboard_with_origin("puzzle_12x12", 0.012, origin.0, origin.1);
            assert_eq!(validate(&spec).is_ok(), ok, "{origin:?}");
        }
        let json = |t: &TargetSpec| serde_json::to_value(t).unwrap();
        assert!(
            json(&TargetSpec::puzzleboard("puzzle_12x12", 0.012))
                .get("origin_row")
                .is_none()
        );
        let cut = TargetSpec::puzzleboard_with_origin("puzzle_12x12", 0.012, 3, 5);
        let value = json(&cut);
        assert_eq!(value["origin_row"], 3);
        assert_eq!(value["origin_col"], 5);
        let back: TargetSpec = serde_json::from_value(value).unwrap();
        assert!(matches!(
            back,
            TargetSpec::Puzzleboard {
                origin_row: 3,
                origin_col: 5,
                ..
            }
        ));
    }

    /// The upscaled corner finder is a ChArUco setting under the ChESS
    /// strategy, without a covariance; it round-trips, and is left out of
    /// the JSON when absent.
    #[test]
    fn the_upscaled_corner_finder_is_validated_and_round_trips() {
        let with = |target: TargetSpec, json: &str| {
            let mut spec = planar_chessboard_minimal();
            spec.target = target;
            spec.detector = Some(serde_json::from_str(json).unwrap());
            validate(&spec)
        };
        let charuco = || TargetSpec::charuco(8, 8, 0.020, 0.015, "DICT_4X4_50");
        let chessboard = || TargetSpec::chessboard(9, 6, 0.025);
        let puzzleboard = || TargetSpec::puzzleboard("puzzle_12x12", 0.012);
        let on = r#"{"chess_corners":{"upscale_2x":true}}"#;
        let off = r#"{"chess_corners":{"upscale_2x":false}}"#;
        with(charuco(), on).unwrap();
        with(charuco(), off).unwrap();
        with(chessboard(), off).unwrap();
        with(
            charuco(),
            r#"{"chess_corners":{"upscale_2x":true,"refiner":{"radon_locator":{}}}}"#,
        )
        .unwrap();
        for (target, json, why) in [
            (chessboard(), on, "not chessboard"),
            (puzzleboard(), on, "not puzzleboard"),
            // The detector upscales in any case: `false` cannot be honoured.
            (puzzleboard(), off, "not puzzleboard"),
            (
                charuco(),
                r#"{"chess_corners":{"upscale_2x":true,"strategy":"radon"}}"#,
                "needs the chess strategy",
            ),
            (
                charuco(),
                r#"{"chess_corners":{"upscale_2x":true,"covariance":{}}}"#,
                "chess_corners.covariance",
            ),
        ] {
            let err = with(target, json).unwrap_err();
            assert!(
                matches!(err, ValidationError::BadDetectorOverride(_)),
                "{err}"
            );
            assert!(err.to_string().contains(why), "{err}");
        }

        let json = r#"{"upscale_2x":true}"#;
        let spec: ChessCornersDetectorSpec = serde_json::from_str(json).unwrap();
        assert_eq!(spec.upscale_2x, Some(true));
        assert_eq!(serde_json::to_string(&spec).unwrap(), json);
        assert_eq!(
            serde_json::to_string(&ChessCornersDetectorSpec::default()).unwrap(),
            "{}"
        );
    }

    /// Each refiner's ranges are checked, and the Radon locator needs the
    /// ChESS strategy.
    #[test]
    fn corner_refiners_are_validated() {
        use crate::spec::{
            CornerRefinerSpec, RadonLocatorSpec, SaddlePointRefinerSpec, UnmatchedCornerSpec,
        };
        let with = |json: &str| {
            let mut spec = planar_chessboard_minimal();
            spec.detector = Some(serde_json::from_str(json).unwrap());
            validate(&spec)
        };
        for ok in [
            r#"{"chess_corners":{"refiner":{"saddle_point":{}}}}"#,
            r#"{"chess_corners":{"strategy":"radon","refiner":{"saddle_point":{"radius":3}}}}"#,
            r#"{"chess_corners":{"refiner":{"saddle_point":{"radius":1,"max_offset":0.0}}}}"#,
            r#"{"chess_corners":{"refiner":{"saddle_point":{"radius":16,"max_offset":16.5}}}}"#,
            r#"{"chess_corners":{"refiner":{"saddle_point":{"det_margin":0.0,"min_abs_det":0.0}}}}"#,
            r#"{"chess_corners":{"refiner":{"radon_locator":{"max_distance_px":0.05}}}}"#,
            r#"{"chess_corners":{"refiner":{"radon_locator":{"max_distance_px":4.0,"threshold_value":1.0}}}}"#,
            r#"{"chess_corners":{"refiner":{"radon_locator":{"on_unmatched":"keep_chess"}}}}"#,
        ] {
            with(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        for bad in [
            r#"{"chess_corners":{"refiner":{"saddle_point":{"radius":0}}}}"#,
            r#"{"chess_corners":{"refiner":{"saddle_point":{"radius":17}}}}"#,
            r#"{"chess_corners":{"refiner":{"saddle_point":{"max_offset":-1.0}}}}"#,
            r#"{"chess_corners":{"refiner":{"saddle_point":{"max_offset":16.6}}}}"#,
            r#"{"chess_corners":{"refiner":{"saddle_point":{"det_margin":-1.0}}}}"#,
            r#"{"chess_corners":{"refiner":{"radon_locator":{"max_distance_px":0.04}}}}"#,
            r#"{"chess_corners":{"refiner":{"radon_locator":{"max_distance_px":4.5}}}}"#,
            r#"{"chess_corners":{"refiner":{"radon_locator":{"threshold_value":0.0}}}}"#,
            r#"{"chess_corners":{"refiner":{"radon_locator":{"threshold_value":2.0}}}}"#,
            r#"{"chess_corners":{"strategy":"radon","refiner":{"radon_locator":{}}}}"#,
        ] {
            assert!(
                matches!(with(bad), Err(ValidationError::BadDetectorOverride(_))),
                "{bad}"
            );
        }
        let spec: ChessCornersDetectorSpec =
            serde_json::from_str(r#"{"refiner":{"radon_locator":{"on_unmatched":"drop"}}}"#)
                .unwrap();
        let mut drop = RadonLocatorSpec::new();
        drop.on_unmatched = Some(UnmatchedCornerSpec::Drop);
        assert_eq!(spec.refiner, Some(CornerRefinerSpec::RadonLocator(drop)));
        assert_eq!(
            serde_json::to_string(&ChessCornersDetectorSpec {
                refiner: Some(CornerRefinerSpec::SaddlePoint(SaddlePointRefinerSpec::new())),
                ..ChessCornersDetectorSpec::default()
            })
            .unwrap(),
            r#"{"refiner":{"saddle_point":{}}}"#
        );
        // The old spellings are refused.
        for old in [
            r#"{"refiner":{"radon":{}}}"#,
            r#"{"refiner":{"radon_locator":{"threshold":0.1}}}"#,
        ] {
            assert!(
                serde_json::from_str::<ChessCornersDetectorSpec>(old).is_err(),
                "{old}"
            );
        }
    }

    /// A refiner spelled as a bare string is refused with the table
    /// spelling, in JSON and in TOML; an unknown key inside the table keeps
    /// its own error.
    #[test]
    fn a_bare_refiner_names_the_table_spelling() {
        use crate::spec::SaddlePointRefinerSpec;
        for name in ["saddle_point", "radon_locator"] {
            let json = format!(r#"{{"refiner":"{name}"}}"#);
            let err = serde_json::from_str::<ChessCornersDetectorSpec>(&json)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(&format!("refiner = {{ {name} = {{}} }}")),
                "{err}"
            );
            let err = toml::from_str::<ChessCornersDetectorSpec>(&format!("refiner = \"{name}\""))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(&format!("refiner = {{ {name} = {{}} }}")),
                "{err}"
            );
        }
        let err = serde_json::from_str::<ChessCornersDetectorSpec>(r#"{"refiner":"saddle"}"#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown refiner \"saddle\""), "{err}");
        let err =
            toml::from_str::<ChessCornersDetectorSpec>("refiner = { saddle_point = { r = 1 } }")
                .unwrap_err()
                .to_string();
        assert!(err.contains("unknown field `r`"), "{err}");
        let ok: ChessCornersDetectorSpec =
            toml::from_str("refiner = { saddle_point = { radius = 3 } }").unwrap();
        assert!(matches!(
            ok.refiner,
            Some(CornerRefinerSpec::SaddlePoint(SaddlePointRefinerSpec {
                radius: Some(3),
                ..
            }))
        ));
    }
}
