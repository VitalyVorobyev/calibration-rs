//! On-disk manifest types.
//!
//! All types here derive `Serialize + Deserialize` (always) and
//! `JsonSchema` (under the `schemars` feature). The TOML/JSON wire
//! format is the public contract; the corresponding Rust types may
//! grow new variants/fields pre-1.0 but additions must remain
//! backwards-compatible at the serde layer.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[cfg(feature = "schemars")]
use schemars::JsonSchema;

// ─────────────────────────────────────────────────────────────────────────────
// Top-level manifest
// ─────────────────────────────────────────────────────────────────────────────

/// Top-level dataset manifest. Authoritative description of where
/// the user's calibration data lives and how to interpret it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct DatasetSpec {
    /// Manifest format version; must be [`DATASET_SPEC_VERSION`] (`1`).
    /// Required: a manifest without it, or with another value, is rejected.
    pub version: u32,

    /// Per-camera image sources. Length must match the topology's
    /// expected camera count (a single-camera topology requires exactly
    /// one entry, a rig topology at least two, `rig_handeye_laserline` at
    /// least one).
    pub cameras: Vec<CameraSource>,

    /// Calibration-target specification. Tagged enum on `kind`.
    pub target: TargetSpec,

    /// A transparent plane-parallel cover over the target's pattern (the
    /// front glass of a display showing it, a protective plate), which
    /// refracts every camera's view of the pattern; a laser line lies on its
    /// top surface or on the pattern under it, as its `laser_scatter` says.
    /// Accepted by the `rig_extrinsics`, `rig_handeye` and
    /// `rig_handeye_laserline` topologies, and by `planar_intrinsics`,
    /// `single_cam_handeye` and `laserline_device` with a stated thickness;
    /// rejected elsewhere (a
    /// `rig_laserline_device` takes the cover from its upstream
    /// calibration). The laser topologies also need its `laser_scatter`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCoverSpec>,

    /// Detector-stage overrides shared by target families. Defaults
    /// preserve the detector's built-in behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector: Option<DetectorSpec>,

    /// Robot-pose source for hand-eye topologies. `None` for
    /// pure-intrinsics calibrations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub robot_poses: Option<RobotPoseSource>,

    /// Laser-line extraction parameters for the laser topologies.
    /// `None` means defaults — extraction tuning has safe
    /// defaults and is not a fail-fast ambiguity. Rejected on
    /// non-laser topologies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser: Option<LaserExtractionSpec>,

    /// Path to a frozen upstream `RigHandeyeExport` JSON, relative to
    /// the manifest directory unless absolute. Required for
    /// `ProblemKind::RigLaserlineDevice`, rejected elsewhere. Joint hand-eye
    /// laserline calibration computes its own hand-eye warm start and does not
    /// use this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_calibration: Option<PathBuf>,

    /// Calibration topology — selects which problem type the runner
    /// will dispatch to.
    pub topology: ProblemKind,

    /// How per-camera images are paired across views (and optionally
    /// with robot poses). `None` is permitted only where pairing is
    /// irrelevant: a single camera without robot poses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_pairing: Option<PosePairing>,

    /// Frame conventions for robot poses. **No defaults** — every
    /// component is required when `robot_poses` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_convention: Option<PoseConvention>,

    /// Field paths the manifest generator could not determine.
    /// Validated to be empty before the runner accepts the manifest.
    /// Populated as e.g. `["pose_convention.transform"]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty", rename = "_unresolved")]
    pub unresolved: Vec<String>,

    /// Free-form human-readable description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl DatasetSpec {
    /// A manifest of the current format version for `cameras` observing
    /// `target`, calibrated as `topology`. Every optional section (detector
    /// overrides, robot poses, laser extraction, upstream calibration, pose
    /// pairing and convention, description) is absent; set the fields to add
    /// them.
    pub fn new(cameras: Vec<CameraSource>, target: TargetSpec, topology: ProblemKind) -> Self {
        Self {
            version: DATASET_SPEC_VERSION,
            cameras,
            target,
            target_cover: None,
            detector: None,
            robot_poses: None,
            laser: None,
            upstream_calibration: None,
            topology,
            pose_pairing: None,
            pose_convention: None,
            unresolved: Vec::new(),
            description: None,
        }
    }
}

/// The manifest format version this library reads and writes.
pub const DATASET_SPEC_VERSION: u32 = 1;

// ─────────────────────────────────────────────────────────────────────────────
// Target cover
// ─────────────────────────────────────────────────────────────────────────────

/// A transparent plane-parallel cover over a planar target: its thickness,
/// stated or estimated, and its refractive index.
///
/// A camera sees each feature through the cover, displaced by refraction
/// toward its own foot point on the target. Only the part of the
/// displacement that changes with the viewing angle is observable: its
/// constant part, the apparent rise `t·(1 − 1/n)` at normal incidence, is
/// the same as moving the target along its normal, which the target pose
/// takes up. So the thickness is estimable only where one target pose is
/// seen from several directions (two or more cameras in one view), and the
/// index is given, not estimated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TargetCoverSpec {
    /// The cover's thickness: stated (held fixed) or estimated from an
    /// initial value.
    pub thickness: CoverThickness,
    /// Refractive index of the cover (≥ 1). Default 1.5, a typical glass or
    /// acrylic. Not estimated: fits of the same data at 1.33 and 2.0 differ
    /// by under 0.001 px, so a datasheet value serves; a wrong index changes
    /// the fitted thickness (by up to about 16 % over that range), not the
    /// calibration.
    #[serde(default = "default_refractive_index")]
    pub refractive_index: f64,
    /// Where a laser line projected on the target scatters: a property of
    /// the cover's surface, with no default. The laser workflows require it
    /// with a cover and refuse to guess; the other workflows ignore it. A
    /// matte or anti-glare top scatters the line on the cover
    /// (`cover_top`); a clear cover lets it through to the pattern
    /// (`pattern`). The wrong choice moves the fitted laser planes by a
    /// few tenths of the cover's thickness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_scatter: Option<LaserScatter>,
}

/// Where a laser line projected on a covered target scatters, and so where
/// the laser workflows put its points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LaserScatter {
    /// On the cover's top surface (a matte or anti-glare top): the line's
    /// points lie on the plane the cover's thickness above the pattern, on
    /// the camera's side, and the cameras see them directly, without
    /// refraction.
    CoverTop,
    /// On the pattern under the cover (a clear cover over a diffuse
    /// pattern, such as the pigment of an e-ink display): the laser's sheet
    /// refracts entering the cover, scatters on the pattern, and the
    /// cameras see the line through the cover, refracted again. The laser
    /// workflows then need where each laser's fan starts (its apex, in
    /// their own configuration), because a fan does not stay a plane
    /// inside the cover.
    Pattern,
}

/// Serde default of a cover's refractive index.
fn default_refractive_index() -> f64 {
    1.5
}

impl TargetCoverSpec {
    /// A cover of known thickness (metres), held fixed, of index 1.5.
    pub fn stated(thickness_m: f64) -> Self {
        Self {
            thickness: CoverThickness::Stated { thickness_m },
            refractive_index: default_refractive_index(),
            laser_scatter: None,
        }
    }

    /// A cover whose thickness is estimated from `initial_m` (metres), of
    /// index 1.5.
    pub fn estimated(initial_m: f64) -> Self {
        Self {
            thickness: CoverThickness::Estimate { initial_m },
            refractive_index: default_refractive_index(),
            laser_scatter: None,
        }
    }

    /// This cover with refractive index `refractive_index`.
    pub fn with_refractive_index(mut self, refractive_index: f64) -> Self {
        self.refractive_index = refractive_index;
        self
    }

    /// This cover with a laser line scattering at `laser_scatter`.
    pub fn with_laser_scatter(mut self, laser_scatter: LaserScatter) -> Self {
        self.laser_scatter = Some(laser_scatter);
        self
    }

    /// The thickness the calibration starts from: the stated one, or the
    /// initial value of an estimated one (metres).
    pub fn initial_thickness_m(&self) -> f64 {
        match self.thickness {
            CoverThickness::Stated { thickness_m } => thickness_m,
            CoverThickness::Estimate { initial_m } => initial_m,
        }
    }

    /// Whether the thickness is estimated.
    pub fn is_estimated(&self) -> bool {
        matches!(self.thickness, CoverThickness::Estimate { .. })
    }

    /// Check the values: a stated thickness finite and non-negative, an
    /// initial value finite, the index finite and at least 1.
    ///
    /// Workspace-internal: the manifest validator and the pipeline's config
    /// validation call it and report its reason as their own errors.
    ///
    /// # Errors
    ///
    /// The reason, naming the field.
    #[doc(hidden)]
    pub fn check(&self) -> Result<(), String> {
        match self.thickness {
            CoverThickness::Stated { thickness_m }
                if !(thickness_m.is_finite() && thickness_m >= 0.0) =>
            {
                return Err(format!(
                    "thickness.thickness_m must be finite and non-negative, got {thickness_m}"
                ));
            }
            CoverThickness::Estimate { initial_m } if !initial_m.is_finite() => {
                return Err(format!(
                    "thickness.initial_m must be finite, got {initial_m}"
                ));
            }
            _ => {}
        }
        if !(self.refractive_index.is_finite() && self.refractive_index >= 1.0) {
            return Err(format!(
                "refractive_index must be finite and at least 1, got {}",
                self.refractive_index
            ));
        }
        Ok(())
    }
}

/// How a cover's thickness enters the calibration:
/// `{"kind": "stated", "thickness_m": …}` or
/// `{"kind": "estimate", "initial_m": …}`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum CoverThickness {
    /// A known thickness in metres (≥ 0), held fixed.
    #[non_exhaustive]
    Stated {
        /// The thickness in metres.
        thickness_m: f64,
    },
    /// Estimated, starting from `initial_m` metres; 0 is a fine start.
    /// The result carries the estimate and its standard deviation.
    #[non_exhaustive]
    Estimate {
        /// The value the solve starts from, in metres.
        initial_m: f64,
    },
}

// ─────────────────────────────────────────────────────────────────────────────
// Camera source
// ─────────────────────────────────────────────────────────────────────────────

/// Per-camera image source.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CameraSource {
    /// Stable camera identifier (e.g. `"cam0"`). Used as a key in
    /// pose pairings and downstream exports.
    pub id: String,

    /// Glob pattern (e.g. `"cam0/*.png"`) or explicit list of image
    /// paths, relative to the manifest's directory unless absolute.
    pub images: ImagePattern,

    /// Optional rectangular ROI in source-image pixels — `[x, y, w, h]`.
    /// When set, only the cropped region is fed to the detector and
    /// stored in the export's image manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roi_xywh: Option<[u32; 4]>,

    /// Laser-frame image source for the laser topologies.
    /// One laser image per view, captured by the same sensor with the
    /// line projector on; `roi_xywh` applies to laser frames too.
    /// Laser images pair with target views through `pose_pairing`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_images: Option<ImagePattern>,
}

impl CameraSource {
    /// Camera `id` with target images `images`, no region of interest and no
    /// laser images.
    pub fn new(id: impl Into<String>, images: ImagePattern) -> Self {
        Self {
            id: id.into(),
            images,
            roi_xywh: None,
            laser_images: None,
        }
    }
}

/// How image paths for a camera are listed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum ImagePattern {
    /// Single shell-glob pattern, evaluated relative to the manifest
    /// directory. Example: `"cam0/*.png"`.
    Glob {
        /// The glob pattern.
        pattern: String,
    },
    /// Explicit ordered list of paths.
    List {
        /// Paths relative to the manifest directory unless absolute.
        paths: Vec<PathBuf>,
    },
}

// ─────────────────────────────────────────────────────────────────────────────
// Laser extraction
// ─────────────────────────────────────────────────────────────────────────────

/// Laser-line extraction parameters. Consumed by the
/// runner's injected `LaserPixelExtractor`; hashed (canonical JSON)
/// into the detection-cache key so edits re-extract. The runner itself
/// applies `min_points`, `target_margin_m` and `line_sigma_px`, and the last
/// two are not part of the key.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct LaserExtractionSpec {
    /// Scan direction. `cols` walks image columns (one point per
    /// column; for laser lines running mostly left-to-right), `rows`
    /// walks image rows.
    pub scan_axis: LaserScanAxis,
    /// Gaussian derivative sigma in pixels for the edge detector.
    pub sigma: f64,
    /// Positive-edge response threshold.
    pub pos_thresh: f64,
    /// Negative-edge response threshold.
    pub neg_thresh: f64,
    /// Minimum extracted points for a usable laser view. Views below
    /// the bar are dropped (single camera) or become gap slots (rig).
    /// Must be at least 2 (a line needs two points); 0/1 would let an
    /// empty extraction pass as usable and leave the plane
    /// unconstrained.
    #[cfg_attr(feature = "schemars", schemars(range(min = 2)))]
    pub min_points: u32,
    /// How far outside the pattern a laser point may lie, in metres;
    /// points farther out are left out of the calibration. For a target whose
    /// surroundings are not in its plane, such as the frame of a display: the
    /// margin is then the flat border around the pattern, less a millimetre or
    /// two. The pattern is the rectangle that holds every feature detected in
    /// the run. A point is placed on the target by the features the same
    /// camera saw in the same view, to about a millimetre, so a laser image
    /// whose camera did not detect the target in that view is left out too.
    /// Finite and at least 0. Absent (the default) keeps every point.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_margin_m: Option<f64>,
    /// The width of the laser line in the image: the Gaussian σ of its
    /// profile along the scan direction, in pixels, on a plain white part of
    /// the target. With it each laser point is corrected for the pattern it
    /// lies on: where the brightness of the target changes across the line,
    /// the line's measured centre is pulled toward the brighter side by about
    /// `line_sigma_px² · d ln(brightness)/dy`, which the target image of the
    /// same view gives. Measure it: it belongs to one extractor and one focus
    /// of the laser, so there is no default value. It needs a target image of
    /// every laser image, of the same camera, view and size, exposed so that
    /// its white is not saturated, with nothing moved between the two. The
    /// target image is read also where the target was not found in it or its
    /// detection was rejected. One that was excluded from the calibration is
    /// not read, and its laser image is then an error. A correction to first
    /// order; it adds no term to the uncertainty. Applied after `target_margin_m`. Finite, above 0 and at most 5. Absent
    /// (the default) corrects nothing.
    #[cfg_attr(
        feature = "schemars",
        schemars(range(max = 5.0), extend("exclusiveMinimum" = 0.0))
    )]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_sigma_px: Option<f64>,
}

impl Default for LaserExtractionSpec {
    fn default() -> Self {
        Self {
            scan_axis: LaserScanAxis::Cols,
            sigma: 1.2,
            pos_thresh: 4.0,
            neg_thresh: 4.0,
            min_points: 20,
            target_margin_m: None,
            line_sigma_px: None,
        }
    }
}

impl LaserExtractionSpec {
    /// Construct default laser-line extraction settings.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Laser scan direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum LaserScanAxis {
    /// One detection per image column.
    Cols,
    /// One detection per image row.
    Rows,
}

// ─────────────────────────────────────────────────────────────────────────────
// Target specification
// ─────────────────────────────────────────────────────────────────────────────

/// Calibration-target metadata: the board's geometry, tagged on `kind`.
/// How its features are detected is [`DetectorSpec`].
///
/// An unknown key is an error; a detection setting written here
/// (`center_method`, `min_confidence`, `measure_blur`) is one, with a
/// message naming its place under `detector`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(
    rename_all = "snake_case",
    tag = "kind",
    deny_unknown_fields,
    try_from = "crate::moved::TargetSpecWire"
)]
// The schema is the target's own; the wire type only adds the moved keys.
#[cfg_attr(feature = "schemars", schemars(!try_from))]
#[non_exhaustive]
pub enum TargetSpec {
    /// Standard checkerboard. Counts are interior corners
    /// (i.e. `9x6` ⇒ a 10×7 black-and-white square grid).
    ///
    /// A plain chessboard has no markers: each view is labelled from the
    /// detection's own top-left corner. Where views share one target frame
    /// (single-camera hand-eye and every rig topology) the runner therefore
    /// keeps a view only when its corners reach every edge of the board.
    /// In a rig, each camera's labels are turned to agree with the other
    /// cameras of the view, so a board seen turned is kept. Where the target
    /// is fixed through the views (hand-eye), the board must appear the same
    /// way up in every image of camera 0 (`cols` across and `rows` down);
    /// a board seen turned by 90° is dropped, and one seen upside down, or a
    /// square board seen turned by 90°, cannot be told apart. Use a ChArUco
    /// or PuzzleBoard target to calibrate a shared frame from partial views.
    #[non_exhaustive]
    Chessboard {
        /// Number of interior corners down the board (the image's rows
        /// axis when the board is seen as declared).
        rows: u32,
        /// Number of interior corners across the board (the image's
        /// columns axis when the board is seen as declared).
        cols: u32,
        /// Edge length of one square in metres.
        square_size_m: f64,
    },
    /// ChArUco board. Marker IDs and dictionary live here so detection
    /// is fully deterministic from the manifest.
    #[non_exhaustive]
    Charuco {
        /// Number of squares along the rows axis (full grid, not
        /// interior corners).
        rows: u32,
        /// Number of squares along the cols axis.
        cols: u32,
        /// Edge length of one square in metres.
        square_size_m: f64,
        /// Edge length of an embedded marker in metres.
        marker_size_m: f64,
        /// ArUco dictionary identifier (e.g. `"DICT_4X4_50"`). The
        /// detector validates this against the supported set.
        dictionary: String,
    },
    /// Puzzleboard target: a self-identifying chessboard. The layout name
    /// carries the board's dimensions, and the origin its place on the
    /// master pattern, so the manifest fully determines detection.
    #[non_exhaustive]
    Puzzleboard {
        /// Board dimensions as `puzzle_<rows>x<cols>` (e.g.
        /// `"puzzle_12x12"`; the `puzzle_` prefix is optional).
        layout: String,
        /// Edge length of one cell in metres.
        cell_size_m: f64,
        /// The row of the 501 × 501-square master pattern the board's top
        /// row of squares is cut from. Omitted keeps 0, the master's top
        /// row; `origin_row` plus the layout's rows must not exceed 501.
        ///
        /// A board printed from elsewhere on the master pattern decodes to
        /// its own place there and is found only with that place declared.
        /// Its target points are in the board's own frame whatever the
        /// origin: the top-left outer corner of the board is the origin of
        /// the target frame.
        #[serde(default, skip_serializing_if = "is_zero_u32")]
        origin_row: u32,
        /// The column of the master pattern the board's left column of
        /// squares is cut from. Omitted keeps 0, the master's left column;
        /// `origin_col` plus the layout's cols must not exceed 501.
        #[serde(default, skip_serializing_if = "is_zero_u32")]
        origin_col: u32,
    },
    /// Ring-grid target (the `ringgrid` crate): ring markers on a hexagonal
    /// or rectangular lattice, either coded (self-identifying) or plain with
    /// a triad of origin dots. Its geometry mirrors the `ringgrid` target
    /// layout, so the manifest fully determines detection.
    #[non_exhaustive]
    Ringgrid {
        /// Lattice pitch in metres: `pitch_mm` of the `ringgrid` target file. On
        /// a rectangular lattice it is the centre-to-centre distance of adjacent
        /// markers, along rows and columns. **On a hexagonal lattice it is not**:
        /// adjacent markers are `√3 · pitch_m` apart, and rows `1.5 · pitch_m`, so
        /// a distance measured between neighbouring centres is divided by `√3`.
        /// The spacing in place of the pitch would scale the board, and the
        /// calibration, by `√3`.
        pitch_m: f64,
        /// Number of marker rows.
        rows: u32,
        /// Number of columns: on a hexagonal lattice, of the longest
        /// (even-indexed) rows, the shorter rows being derived by the
        /// layout; on a rectangular lattice, of every row.
        long_row_cols: u32,
        /// Outer ring radius in metres (`outer_radius_mm` of the target file).
        /// For plain markers, the outer edge of the ink. For coded markers, the
        /// centre line of the outer ring's stroke: the ink reaches half of
        /// `marker_ring_width_m` further, so the drawn outer diameter is
        /// `2 · marker_outer_radius_m + marker_ring_width_m`.
        marker_outer_radius_m: f64,
        /// Inner ring radius in metres (`inner_radius_mm`): the inner edge of the
        /// ink for plain markers, the centre line of the inner ring's stroke for
        /// coded ones.
        marker_inner_radius_m: f64,
        /// Width of each ring band in metres. Coded markers need it, greater
        /// than zero; plain markers ignore it, so it may be left out for
        /// them.
        #[serde(default)]
        marker_ring_width_m: f64,
        /// The marker lattice. Omitted keeps `"hex"`.
        #[serde(default, skip_serializing_if = "RinggridLatticeSpec::is_default")]
        lattice: RinggridLatticeSpec,
        /// How the markers are told apart. Omitted keeps `"coded"`.
        #[serde(default, skip_serializing_if = "RinggridCodingSpec::is_default")]
        coding: RinggridCodingSpec,
    },
}

impl TargetSpec {
    /// A chessboard of `rows × cols` interior corners and `square_size_m`
    /// squares.
    pub fn chessboard(rows: u32, cols: u32, square_size_m: f64) -> Self {
        Self::Chessboard {
            rows,
            cols,
            square_size_m,
        }
    }

    /// A `rows × cols`-square ChArUco board with `square_size_m` squares and
    /// `marker_size_m` markers from `dictionary`.
    pub fn charuco(
        rows: u32,
        cols: u32,
        square_size_m: f64,
        marker_size_m: f64,
        dictionary: impl Into<String>,
    ) -> Self {
        Self::Charuco {
            rows,
            cols,
            square_size_m,
            marker_size_m,
            dictionary: dictionary.into(),
        }
    }

    /// A PuzzleBoard of the named `layout` (`puzzle_<rows>x<cols>`) with
    /// `cell_size_m` cells, cut from the master pattern's origin.
    pub fn puzzleboard(layout: impl Into<String>, cell_size_m: f64) -> Self {
        Self::puzzleboard_with_origin(layout, cell_size_m, 0, 0)
    }

    /// A PuzzleBoard of the named `layout` (`puzzle_<rows>x<cols>`) with
    /// `cell_size_m` cells, cut from the master pattern at row `origin_row`
    /// and column `origin_col` (see the variant's fields).
    pub fn puzzleboard_with_origin(
        layout: impl Into<String>,
        cell_size_m: f64,
        origin_row: u32,
        origin_col: u32,
    ) -> Self {
        Self::Puzzleboard {
            layout: layout.into(),
            cell_size_m,
            origin_row,
            origin_col,
        }
    }

    /// A coded ring grid on a hexagonal lattice of `rows` rows,
    /// `long_row_cols` markers in the long rows and lattice pitch `pitch_m`
    /// (adjacent markers are `√3 · pitch_m` apart), with markers of the
    /// given outer and inner radii and ring width (metres).
    pub fn ringgrid(
        pitch_m: f64,
        rows: u32,
        long_row_cols: u32,
        marker_outer_radius_m: f64,
        marker_inner_radius_m: f64,
        marker_ring_width_m: f64,
    ) -> Self {
        Self::Ringgrid {
            pitch_m,
            rows,
            long_row_cols,
            marker_outer_radius_m,
            marker_inner_radius_m,
            marker_ring_width_m,
            lattice: RinggridLatticeSpec::default(),
            coding: RinggridCodingSpec::default(),
        }
    }

    /// A coded ring grid on a rectangular lattice of `rows × cols` markers at
    /// `pitch_m` spacing, with markers of the given outer and inner radii and
    /// ring width (metres).
    pub fn ringgrid_rect(
        pitch_m: f64,
        rows: u32,
        cols: u32,
        marker_outer_radius_m: f64,
        marker_inner_radius_m: f64,
        marker_ring_width_m: f64,
    ) -> Self {
        Self::Ringgrid {
            pitch_m,
            rows,
            long_row_cols: cols,
            marker_outer_radius_m,
            marker_inner_radius_m,
            marker_ring_width_m,
            lattice: RinggridLatticeSpec::Rect,
            coding: RinggridCodingSpec::default(),
        }
    }

    /// A plain ring grid with origin dots on `lattice`: `rows` rows of `cols`
    /// markers (on a hexagonal lattice, `cols` in the long rows) at lattice
    /// pitch `pitch_m` (on a hexagonal lattice, adjacent markers are
    /// `√3 · pitch_m` apart), with rings of the given outer and inner radii
    /// (metres).
    pub fn ringgrid_plain(
        lattice: RinggridLatticeSpec,
        pitch_m: f64,
        rows: u32,
        cols: u32,
        marker_outer_radius_m: f64,
        marker_inner_radius_m: f64,
    ) -> Self {
        Self::Ringgrid {
            pitch_m,
            rows,
            long_row_cols: cols,
            marker_outer_radius_m,
            marker_inner_radius_m,
            marker_ring_width_m: 0.0,
            lattice,
            coding: RinggridCodingSpec::Plain { origin_dots: true },
        }
    }
}

/// The ring-grid marker lattice: the manifest's own copy of the detector's
/// lattice, which has the same JSON spelling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RinggridLatticeSpec {
    /// A hexagonal lattice: rows alternate between `long_row_cols` markers
    /// and one fewer, offset by half a step. Adjacent markers are
    /// `√3 · pitch_m` apart. The default.
    #[default]
    Hex,
    /// A rectangular lattice of `rows × long_row_cols` markers, `pitch_m`
    /// apart along both axes.
    Rect,
}

impl RinggridLatticeSpec {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// How ring-grid markers are told apart: the manifest's own copy of the
/// detector's coding, which has the same JSON spelling.
///
/// In JSON: `"coded"`, or `{"plain": {"origin_dots": true}}`; in TOML,
/// `coding = { plain = { origin_dots = true } }`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RinggridCodingSpec {
    /// Every marker carries a 16-sector code between its two rings and
    /// identifies its own board position, so any partial view is labelled.
    /// The default.
    #[default]
    Coded,
    /// Plain rings without a code; the board frame comes from the origin
    /// dots.
    Plain {
        /// The board carries the triad of filled origin dots that the
        /// target generator places near its centre. Defaults to `true`.
        ///
        /// A view is labelled in the board frame whenever all three dots are
        /// in it among detected markers, however small a part of the board
        /// it shows; a view without them, or with only one or two, yields no
        /// features. `false`, a plain board without dots, is not supported:
        /// its views have no board coordinates, and a manifest that sets it
        /// is rejected before detection.
        #[serde(default = "origin_dots_default")]
        origin_dots: bool,
    },
}

fn origin_dots_default() -> bool {
    true
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

impl RinggridCodingSpec {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// The ring-grid centre estimator: the manifest's own copy of the detector's
/// centre method, which has the same JSON spelling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RinggridCenterSpec {
    /// The projective centre recovered from the fitted inner and outer
    /// ellipses. Fast and accurate on sharp images; the default.
    #[default]
    Ellipse,
    /// A per-marker photometric fit of the blurred marker pattern. Use it
    /// on blurred or low-contrast images; it costs about 2.5x the detection
    /// time, and markers it cannot refine are dropped.
    Photometric,
}

// ─────────────────────────────────────────────────────────────────────────────
// Detector overrides
// ─────────────────────────────────────────────────────────────────────────────

/// Target-detector settings: how the target's features are found, where
/// [`TargetSpec`] is what the target is. These options affect feature
/// detection only; the runner hashes the detector they make into the
/// detection-cache key, so a setting keeps its cached detections wherever
/// the manifest spells it.
///
/// A setting for another target family than the manifest's is an error when
/// it would change anything (an all-default group is accepted for any
/// target).
///
/// The manifest declares its own detector types (this one,
/// [`ChessCornersDetectorSpec`], [`CornerStrategySpec`],
/// [`CornerRefinerSpec`], [`SaddlePointRefinerSpec`], [`RadonLocatorSpec`],
/// [`UnmatchedCornerSpec`], [`CornerCovarianceSpec`], [`ImageNoiseSpec`],
/// [`RinggridDetectorSpec`], [`RinggridCenterSpec`],
/// [`RinggridCovarianceSpec`]) instead of reusing the
/// detector crate's: the manifest crate and the detector crate do not depend
/// on each other, so a manifest is read and validated without the detectors.
/// The runner maps each to its detector counterpart, which has the same JSON
/// spelling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct DetectorSpec {
    /// ChESS corner extractor options shared by the chessboard-like
    /// detectors (plain chessboard, ChArUco and PuzzleBoard; a PuzzleBoard
    /// refuses `covariance`, and `upscale_2x` is for ChArUco only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chess_corners: Option<ChessCornersDetectorSpec>,

    /// Ring-grid detector options, for the `ringgrid` target. `None` keeps
    /// the detector's defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ringgrid: Option<RinggridDetectorSpec>,

    /// Measure the blur at each corner, for the `chessboard` and
    /// `puzzleboard` targets: the covariance `Σ` (px², image axes,
    /// including the pixel aperture) of the Gaussian kernel that best blurs
    /// the printed pattern around the corner into the image, with the
    /// covariance of that estimate, carried into each observation. A corner
    /// the estimate declines has none. Corner positions are the same with or
    /// without it.
    ///
    /// `None` (the default) is off: the measurement costs a few
    /// milliseconds per corner, single-threaded (a 476-corner board adds
    /// about 1–2 s per image), and a calibration does not need it. `true`
    /// for another target is an error: the ChArUco detector does not
    /// measure blur, and a ring grid with photometric centres
    /// (`ringgrid.center_method = "photometric"`) reports each marker's blur
    /// without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure_blur: Option<bool>,

    /// Minimum detected features for a view (or a camera's slot in a rig
    /// view) to be kept, in every topology. `None` keeps the runner default
    /// (4, the homography minimum). Raise it for detectors whose sparse
    /// detections are unreliable — e.g. ring-grid decodes with < 8 markers
    /// are noisy enough to poison a solve. A plain chessboard needs no
    /// floor to stay consistent: where views share one target frame the
    /// runner already keeps only views that span the whole board.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_features_per_view: Option<usize>,
}

impl DetectorSpec {
    /// Construct empty detector overrides (built-in detector defaults).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Ring-grid detector overrides (see [`DetectorSpec::ringgrid`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct RinggridDetectorSpec {
    /// How each marker's centre is estimated. `None` keeps `"ellipse"`, the
    /// projective centre of the fitted ellipses: fast, and accurate on sharp
    /// images. `"photometric"` fits the blurred marker pattern instead, for
    /// blurred or low-contrast images, at about 2.5x the detection time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center_method: Option<RinggridCenterSpec>,

    /// Floor on the detector's per-marker confidence, dimensionless in
    /// `[0, 1]`. `None` keeps the detector's floor of 0.03, which drops only
    /// markers too weak to fit. The confidence is a product of factors in
    /// `[0, 1]`. With ellipse centres one of them is the edge sharpness
    /// `1 / (1 + (w / 3 px)²)`, so a floor `c` keeps only markers whose outer
    /// edge width `w` is at most `3 · √(1/c − 1)` px (0.17: 6.6 px); with
    /// photometric centres it is the centre's precision `1 / (1 + σ /
    /// 0.03 px)`, `σ` its predicted error, so the floor keeps markers with
    /// `σ` at most `0.03 · (1/c − 1)` px (0.17: 0.15 px).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_confidence: Option<f64>,

    /// Weight each marker by its centre's error covariance. Absent (the
    /// default) = off: every marker counts alike.
    ///
    /// When present, each marker carries the photometric fit's total centre
    /// error covariance (px²): the fit's statistical covariance, with a
    /// floor for sharp markers, plus the systematic displacement a blur
    /// gradient across the marker predicts. A calibration whitens each
    /// residual by it, so blurred markers count less, and its report gives
    /// the unit-weight scale factor σ̂₀ instead of an RMS in pixels; a
    /// robust loss's scale is then in units of each marker's own σ.
    ///
    /// Requires `center_method = "photometric"` (ellipse centres carry no
    /// covariance); a manifest that sets it with ellipse centres is an
    /// error. It changes neither the markers nor their positions: only
    /// markers the photometric fit refined are features, and each has a
    /// covariance (a marker the fit declined, whose edge-based centre is
    /// biased under blur, is left out with or without it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<RinggridCovarianceSpec>,

    /// Detect the rings a second time through the lens model of a first
    /// calibration. Absent (the default) = off: one detection, without a
    /// lens model.
    ///
    /// Without a lens model the detector models each marker through the
    /// board homography and a per-marker affine map, which cannot bend with
    /// a strong lens distortion across the marker: on a lens with `k1`
    /// about −0.4, a centre is pulled towards the principal point by a few
    /// hundredths of a pixel at 18 px outer radius in the image and by up
    /// to a tenth at 40 px. A calibration absorbs that pull at a small
    /// reprojection error while its focal length, distortion and poses
    /// move.
    ///
    /// When present, a run calibrates once, re-detects every camera's
    /// images through its calibrated camera, and calibrates again from those
    /// detections, with the same configuration and seed; the result is the
    /// second calibration's, and the result records the first. Ellipse
    /// centres are then fitted in the camera's undistorted frame;
    /// photometric centres are still fitted in the image, through the best
    /// projective map of the marker's undistorted neighbourhood, which
    /// removes most of the pull but not all. The gain is shown on synthetic
    /// views only; on real captures it is not yet shown. A camera whose
    /// first calibration fails the run's quality checks, or whose lens
    /// cannot map its whole image one to one, keeps its plain detections;
    /// when the second calibration fails, the first is the result and the
    /// record says why. It costs a second detection (one plain and four
    /// through the lens per image) and a second calibration: about four
    /// times the run time of a single pass on six synthetic views of one
    /// camera without a detection cache. The step belongs to
    /// the run (`DatasetRun`, `vcal`, the Python dataset runner, a project
    /// run); the input converters (`build_*_input`) and `detect_target`
    /// refuse it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distortion_aware: Option<RinggridDistortionAwareSpec>,
}

/// The second, distortion-aware detection pass; see
/// [`RinggridDetectorSpec::distortion_aware`].
///
/// In JSON / TOML: `{}`. It has no options yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct RinggridDistortionAwareSpec {}

impl RinggridDistortionAwareSpec {
    /// Re-detect the rings through the first calibration's lens model.
    pub fn new() -> Self {
        Self {}
    }
}

/// Per-marker covariance options; see [`RinggridDetectorSpec::covariance`].
/// The manifest's copy of the detector's ring-centre covariance option (see
/// [`DetectorSpec`]).
///
/// In JSON / TOML: `{}`. It has no options yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct RinggridCovarianceSpec {}

impl RinggridCovarianceSpec {
    /// Weight each marker by its centre's error covariance.
    pub fn new() -> Self {
        Self {}
    }
}

impl RinggridDetectorSpec {
    /// Construct empty ring-grid detector overrides (built-in detector
    /// defaults).
    pub fn new() -> Self {
        Self::default()
    }
}

/// The corner detector a chessboard-like detector runs. The manifest's copy
/// of the detector's corner strategy (see [`DetectorSpec`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CornerStrategySpec {
    /// The ChESS response. Fast; the default.
    #[default]
    Chess,
    /// Deprecated: removed in the next major release, as the corner detector
    /// underneath removes its Radon detector. The whole-image Radon response.
    /// Several times slower than ChESS. On sharp, finely sampled boards (e.g.
    /// rendered ones) it is less biased at a corner's sub-pixel position than
    /// ChESS's centre of mass, but more than the saddle point.
    ///
    /// Use the ChESS strategy with the saddle point instead. That is the
    /// default for a chessboard and a PuzzleBoard; for a ChArUco board set
    /// `refiner = { saddle_point = {} }`, and `upscale_2x = true` when its
    /// squares are about 35 px or smaller. One case has no equal
    /// replacement: on plain ChArUco boards with squares of about 10 to
    /// 16 px in slightly blurred images, Radon finds more corners. There,
    /// take images with more pixels per square or with better focus.
    #[deprecated(
        since = "1.10.0",
        note = "use `Chess` with `CornerRefinerSpec::SaddlePoint`, and `upscale_2x` for a ChArUco \
                board with squares of about 35 px and less"
    )]
    Radon,
}

/// ChESS corner extractor overrides. The manifest's copy of the detector's
/// ChESS options (see [`DetectorSpec`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct ChessCornersDetectorSpec {
    /// Corner detector. `None` keeps ChESS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy: Option<CornerStrategySpec>,

    /// Acceptance threshold on the corner response. `None` keeps the
    /// strategy's default.
    ///
    /// Under ChESS it is an absolute floor on the raw response: a corner is
    /// kept when its response exceeds it. Under Radon it is a fraction in
    /// `(0, 1]` of the frame's maximum response. The response is that of the
    /// image the corner finder runs on: for a PuzzleBoard under ChESS, and
    /// with `upscale_2x`, the image upscaled 2×.
    ///
    /// A sibling `threshold_mode` key is rejected by `deny_unknown_fields`:
    /// the corner detector has no threshold mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold_value: Option<f32>,

    /// Minimum corner strength for a detected corner to enter the grid
    /// builder. `None` keeps the detector default (`33.0`). The floor is on
    /// the strategy's response scale, of the image the corner finder runs on
    /// (for a PuzzleBoard under ChESS, and with `upscale_2x`, the image
    /// upscaled 2×); under Radon the default never binds.
    ///
    /// The default drops weakly-firing corners, which is the right trade
    /// whenever corners are plentiful. Set `0.0` to disable it on small or
    /// soft image tiles, where the floor can remove a third of the board and
    /// the resulting sparse view conditions worse than the weak corners did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_corner_strength: Option<f32>,

    /// Deprecated: removed in the next major release, as the corner detector
    /// underneath removes its corner covariance. Leave it out: every corner
    /// then counts alike, and the calibration estimates the noise from its
    /// residuals. [`RinggridDetectorSpec::covariance`] and the covariances
    /// observations carry (`cov_px`) stay.
    ///
    /// Attach the detector's per-corner position covariance to every
    /// observation. Absent (the default) = off.
    ///
    /// The covariance is the image noise propagated through the corner
    /// localizer, plus the localizer's systematic-error model. When present,
    /// a calibration weights each corner by it (whitened residuals) and its
    /// report gives the unit-weight scale factor σ̂₀ instead of an RMS in
    /// pixels.
    ///
    /// Off by default, and not recommended for calibration. On real
    /// chessboard and ChArUco images, weighting by it did not improve the
    /// accuracy on held-out views and made it slightly worse on some
    /// cameras; its stated uncertainty was no closer to the real scatter.
    /// It even ranks corners in the wrong order: corners with a larger
    /// reported covariance agree better with the calibrated geometry. Use it
    /// as a report, not as a weight.
    ///
    /// Supported by the `chessboard` and `charuco` targets only: the
    /// PuzzleBoard detector reports no corner covariance (under the ChESS
    /// strategy it finds its corners on an upscaled image, for which none
    /// is reported), and a ring grid states its markers' through
    /// [`RinggridDetectorSpec::covariance`]. A manifest that sets it for
    /// another target is an error.
    #[deprecated(
        since = "1.10.0",
        note = "leave it out: every corner then counts alike, and the calibration estimates the \
                noise from its residuals"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<CornerCovarianceSpec>,

    /// How each corner the strategy finds is placed to sub-pixel accuracy.
    /// `None` (the default) is, for a chessboard or a PuzzleBoard under the
    /// ChESS strategy, the saddle point at its default tuning; otherwise the strategy's own
    /// localizer (ChESS's centre of mass, Radon's peak fit).
    ///
    /// `{ saddle_point = {} }` fits a quadratic surface to the image around
    /// each corner (with either strategy); `{ center_of_mass = {} }` is
    /// ChESS's own centre of mass, with no refiner (with the ChESS strategy
    /// only); `{ radon_locator = {} }` (deprecated) is ChESS located by
    /// Radon: ChESS finds the corners and each moves to the nearest corner
    /// of a whole-image Radon detection (with the ChESS strategy only). See
    /// [`CornerRefinerSpec`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refiner: Option<CornerRefinerSpec>,

    /// Find a ChArUco board's corners on a copy of the image upscaled 2×
    /// (bilinear). Absent or `false` (the default) finds them on the image
    /// as given.
    ///
    /// Set it for boards with small squares (about 35 px and less), where
    /// the detector can otherwise lose part of the board or all of it. On
    /// larger or softer squares it can lose corners instead, and it costs
    /// time.
    ///
    /// Positions and the refiner's pixel quantities stay in pixels of the
    /// image as given; `threshold_value` and `min_corner_strength` act on
    /// the copy's responses.
    ///
    /// For the `charuco` target under the ChESS strategy only. An error for
    /// a chessboard, for a PuzzleBoard (whose ChESS corner finder always
    /// runs on such a copy, so `false` is an error there too), under the
    /// Radon strategy (which supersamples the image 2× itself), and
    /// together with `covariance` (neighbouring pixels of the copy share
    /// their noise, which the covariance does not model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale_2x: Option<bool>,
}

/// How a corner is placed to sub-pixel accuracy. The manifest's copy of the
/// detector's corner refiner (see [`DetectorSpec`]).
///
/// In JSON: `{"saddle_point": {}}`, `{"radon_locator": {}}` or
/// `{"center_of_mass": {}}`, each with its optional parameters inside; in
/// TOML, `refiner = { saddle_point = {} }`. A
/// bare `refiner = "saddle_point"` is refused with an error that names that
/// spelling.
///
/// Pixel quantities are in pixels of the input image for every target,
/// also where ChESS runs on the image upscaled 2× (a PuzzleBoard, and a
/// ChArUco board with `upscale_2x`): the detector scales them itself.
///
/// Measured on rendered boards with exact ground truth, both place corners
/// closer to the truth than ChESS's own localizer, the saddle point most of
/// all on a plain chessboard; rendered images do not show which is better
/// on a real camera's.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CornerRefinerSpec {
    /// The saddle-point image refiner of the corner detector: a quadratic
    /// surface fitted to the image patch around each corner, re-centred
    /// until the fitted saddle sits at the patch centre. Works with either
    /// strategy, and never removes a corner: under ChESS a corner it rejects
    /// or does not converge on keeps its centre-of-mass position (and that
    /// localizer's covariance); under Radon it keeps its peak-fit position.
    /// ChArUco re-detection runs it too. Marker edges and dots next to a
    /// corner can disturb the fit.
    SaddlePoint(SaddlePointRefinerSpec),
    /// Deprecated: removed in the next major release with
    /// [`CornerStrategySpec::Radon`], which says what to use instead.
    ///
    /// ChESS located by Radon: ChESS finds the corners (its absolute
    /// response floor and strengths, on which `min_corner_strength` is
    /// tuned, decide which), and each is moved to the nearest corner of a
    /// whole-image Radon detection within `max_distance_px`; a Radon corner
    /// places one corner only (the nearest). A corner left without one is
    /// dropped and reported in the detection detail, unless `on_unmatched =
    /// "keep_chess"`. Radon's sub-pixel positions without Radon's
    /// frame-relative floor, which lets marker edges and dots of ChArUco and
    /// PuzzleBoard targets into the corners. Needs the ChESS strategy; costs
    /// a Radon detection of the whole image besides the ChESS one.
    #[deprecated(
        since = "1.10.0",
        note = "use `SaddlePoint`, and `upscale_2x` for a ChArUco board with squares of about \
                35 px and less"
    )]
    RadonLocator(RadonLocatorSpec),
    /// ChESS's own localizer, the centre of mass of its response, with no
    /// image refiner: a ChArUco detector's default, and the chessboard's and
    /// PuzzleBoard's before the saddle point became theirs. Needs the ChESS
    /// strategy.
    CenterOfMass(CenterOfMassRefinerSpec),
}

/// [`CornerRefinerSpec::CenterOfMass`]'s settings: none today
/// (`{ center_of_mass = {} }`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CenterOfMassRefinerSpec {}

impl CenterOfMassRefinerSpec {
    /// ChESS's centre of mass.
    pub fn new() -> Self {
        Self::default()
    }
}

impl<'de> Deserialize<'de> for CornerRefinerSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// The derived, externally tagged spelling.
        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum Tagged {
            SaddlePoint(SaddlePointRefinerSpec),
            RadonLocator(RadonLocatorSpec),
            CenterOfMass(CenterOfMassRefinerSpec),
        }
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = CornerRefinerSpec;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(
                    "a corner refiner: { saddle_point = {} }, { radon_locator = {} } or \
                     { center_of_mass = {} }",
                )
            }
            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Self::Value, E> {
                Err(E::custom(match name {
                    "saddle_point" | "radon_locator" | "center_of_mass" => format!(
                        "refiner \"{name}\" takes its parameters in a table: write \
                         refiner = {{ {name} = {{}} }} (JSON: {{\"{name}\": {{}}}})"
                    ),
                    _ => format!(
                        "unknown refiner \"{name}\": expected refiner = {{ saddle_point = {{}} }}, \
                         refiner = {{ radon_locator = {{}} }} or refiner = {{ center_of_mass = {{}} }}"
                    ),
                }))
            }
            #[allow(deprecated, reason = "a deprecated refiner is still read")]
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                Ok(
                    match Tagged::deserialize(serde::de::value::MapAccessDeserializer::new(map))? {
                        Tagged::SaddlePoint(s) => CornerRefinerSpec::SaddlePoint(s),
                        Tagged::RadonLocator(r) => CornerRefinerSpec::RadonLocator(r),
                        Tagged::CenterOfMass(c) => CornerRefinerSpec::CenterOfMass(c),
                    },
                )
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

/// The saddle-point refiner's tuning: see [`CornerRefinerSpec::SaddlePoint`].
/// Each field left out keeps the detector's default (stated on each field).
/// The determinant thresholds are on the quadratic fitted to the 8-bit gray
/// levels, whose Hessian is in gray levels per pixel².
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct SaddlePointRefinerSpec {
    /// Half-size of the fitted patch in pixels, in `1..=16` (the patch is
    /// `(2·radius + 1)²`). `None` keeps 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = 16)))]
    pub radius: Option<u32>,
    /// Deprecated: a constant, `1e-3`, from the next major release on. Leave
    /// it out.
    ///
    /// Margin on the fitted Hessian's determinant (finite, `>= 0`): a saddle
    /// needs `det(H) < −det_margin`. `None` keeps `1e-3`.
    #[deprecated(
        since = "1.10.0",
        note = "leave it out: a constant (0.001) from the next major release on"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub det_margin: Option<f32>,
    /// Deprecated: a constant, 1.5, from the next major release on. Leave it
    /// out.
    ///
    /// Largest move from the detector's position to the fitted saddle, in
    /// pixels, in `[0, 16.5]` (and in effect at most `radius + 0.5`). `None`
    /// keeps 1.5.
    #[deprecated(
        since = "1.10.0",
        note = "leave it out: a constant (1.5) from the next major release on"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 16.5)))]
    pub max_offset: Option<f32>,
    /// Deprecated: a constant, `1e-4`, from the next major release on. Leave
    /// it out.
    ///
    /// Smallest `|det(H)|` of an accepted fit (finite, `>= 0`). `None`
    /// keeps `1e-4`.
    #[deprecated(
        since = "1.10.0",
        note = "leave it out: a constant (0.0001) from the next major release on"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub min_abs_det: Option<f32>,
}

impl SaddlePointRefinerSpec {
    /// The saddle-point refiner with the detector's default tuning.
    pub fn new() -> Self {
        Self::default()
    }
}

/// What the Radon locator does with a ChESS corner no Radon corner is left
/// for: see [`RadonLocatorSpec::on_unmatched`]. Deprecated with
/// [`CornerRefinerSpec::RadonLocator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum UnmatchedCornerSpec {
    /// Drop it, and report it in the detection detail. The default, and it
    /// stays the default: every corner is then placed by one localizer, so
    /// the corners share one bias model.
    #[default]
    Drop,
    /// Keep it at its ChESS position (and ChESS's covariance): no corner is
    /// lost, at the cost of two localizers' biases in one corner cloud.
    KeepChess,
}

/// The Radon locator's settings: see [`CornerRefinerSpec::RadonLocator`],
/// with which they are deprecated.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct RadonLocatorSpec {
    /// How far the Radon corner may lie from the ChESS corner it locates,
    /// in pixels of the input image, in `[0.05, 4.0]`. `None` keeps 1.0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.05, max = 4.0)))]
    pub max_distance_px: Option<f32>,
    /// The Radon detection's response floor, a fraction in `(0, 1]` of the
    /// frame's strongest Radon response. `None` keeps 0.05, low enough to
    /// keep the corners of a dimly lit part of the board.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub threshold_value: Option<f32>,
    /// What happens to a ChESS corner left without a Radon corner: `"drop"`
    /// (the default) or `"keep_chess"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_unmatched: Option<UnmatchedCornerSpec>,
}

impl RadonLocatorSpec {
    /// The Radon locator with its default distance, floor and policy.
    pub fn new() -> Self {
        Self::default()
    }
}

impl ChessCornersDetectorSpec {
    /// Construct empty ChESS detector overrides (built-in detector defaults).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Per-corner covariance options; see [`ChessCornersDetectorSpec::covariance`],
/// with which they are deprecated.
/// The manifest's copy of the detector's covariance options (see
/// [`DetectorSpec`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CornerCovarianceSpec {
    /// The image noise that the propagated covariance is expressed in.
    /// Defaults to `estimate`: the noise is estimated from each image, which
    /// is unreliable on JPEG or demosaiced images; give `stated` for those.
    #[serde(default)]
    pub image_noise: ImageNoiseSpec,
}

impl CornerCovarianceSpec {
    /// Corner covariances expressed in the image noise `image_noise`.
    pub fn new(image_noise: ImageNoiseSpec) -> Self {
        Self { image_noise }
    }
}

/// The pixel-noise level behind a corner covariance: estimated from the
/// image, or stated by the user. The manifest's copy of the detector's
/// image-noise option (see [`DetectorSpec`]). Deprecated with
/// [`ChessCornersDetectorSpec::covariance`].
///
/// In JSON / TOML: `"estimate"` or `{ stated = 2.0 }`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageNoiseSpec {
    /// Estimate the noise from each image. Unreliable on JPEG or demosaiced
    /// images, where a corner then reports no covariance and the run fails.
    #[default]
    Estimate,
    /// The standard deviation of the image's pixel noise, in gray levels of
    /// the 8-bit image (finite and `>= 0`), e.g. the standard deviation of
    /// the difference of two frames of a static scene divided by `√2`.
    Stated(f32),
}

// ─────────────────────────────────────────────────────────────────────────────
// Robot poses
// ─────────────────────────────────────────────────────────────────────────────

/// Where and how robot poses are stored on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct RobotPoseSource {
    /// Path to the pose file, relative to the manifest directory
    /// unless absolute.
    pub path: PathBuf,
    /// File-format selector.
    pub format: RobotPoseFormat,
    /// Column / field mapping from the user's file to the canonical
    /// fields the converter consumes. Required for the tabular formats
    /// (`csv` / `json` / `jsonl`) unless `matrix_field` is set; must be
    /// absent for `rowmajor4x4` and `counted4x4`, whose matrix layout is
    /// fixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub columns: Option<PoseColumnMap>,
    /// For `json` / `jsonl` files whose rows store the whole pose as a
    /// single nested 4×4 (or flat-16) array field, names that field
    /// (e.g. `"tcp2base"`). Mutually exclusive with `columns`; requires
    /// `pose_convention.rotation_format = matrix4x4_row_major`.
    /// Translation comes from the matrix's fourth column, scaled by
    /// `translation_units`. No `pose_id` ⇒ `by_index` pairing only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix_field: Option<String>,
}

impl RobotPoseSource {
    /// Robot poses read from `path` in `format`, with the format's default
    /// column map and matrix field.
    pub fn new(path: impl Into<PathBuf>, format: RobotPoseFormat) -> Self {
        Self {
            path: path.into(),
            format,
            columns: None,
            matrix_field: None,
        }
    }
}

/// Robot-pose file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RobotPoseFormat {
    /// Comma-separated values with a header row.
    Csv,
    /// JSON array of objects.
    Json,
    /// JSONL (one JSON object per line).
    Jsonl,
    /// Headerless text: each non-empty line is 16 whitespace-separated
    /// floats forming a row-major 4×4 homogeneous transform (KUKA-style
    /// exports). Requires `pose_convention.rotation_format =
    /// "matrix4x4_row_major"` and no `columns` mapping.
    Rowmajor4x4,
    /// Headerless text: the matrix count, then that many row-major 4×4
    /// homogeneous transforms as whitespace-separated floats on any number
    /// of lines (the layout of the robot-world hand-eye datasets of Tabb
    /// and Ahmad Yousef). Same requirements as `rowmajor4x4`.
    Counted4x4,
}

/// Mapping from user-defined column / field names to the canonical
/// pose fields. All seven of `tx, ty, tz, qx, qy, qz, qw` are required
/// when `rotation_format` is a quaternion; the runner rejects partial
/// mappings as a fail-fast event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PoseColumnMap {
    /// Optional view-id column (string or integer). When absent, the
    /// pose row index is used as the implicit pose id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_id: Option<String>,
    /// Translation x column.
    pub tx: String,
    /// Translation y column.
    pub ty: String,
    /// Translation z column.
    pub tz: String,
    /// Rotation columns. Length and meaning depend on the
    /// `pose_convention.rotation_format`.
    pub rotation: Vec<String>,
}

impl PoseColumnMap {
    /// Translation columns `tx`, `ty`, `tz` and the `rotation` columns, with
    /// no pose-id column.
    pub fn new(
        tx: impl Into<String>,
        ty: impl Into<String>,
        tz: impl Into<String>,
        rotation: Vec<String>,
    ) -> Self {
        Self {
            pose_id: None,
            tx: tx.into(),
            ty: ty.into(),
            tz: tz.into(),
            rotation,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Problem kind
// ─────────────────────────────────────────────────────────────────────────────

/// The calibration problem a dataset is for, and the kind of an export.
///
/// One value per problem type, serialized as its snake_case name
/// (`"planar_intrinsics"`, …). A manifest names it in its `topology` field,
/// which selects the problem a run dispatches to; every export carries it in
/// its `kind` field, so a consumer narrows on one value instead of probing
/// which fields are present. The tag is required on deserialize.
///
/// A problem kind describes the data (how many cameras, robot poses, laser
/// images), not the camera model: a tilted (Scheimpflug) single camera is a
/// `planar_intrinsics` dataset whose calibration config names the sensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProblemKind {
    /// Single camera, planar target — `PlanarIntrinsicsProblem` (any camera
    /// model, including a tilted sensor).
    PlanarIntrinsics,
    /// Single camera mounted on a robot — `SingleCamHandeyeProblem`.
    SingleCamHandeye,
    /// Camera + laser plane — `LaserlineDeviceProblem`.
    LaserlineDevice,
    /// Multi-camera rig, target only — `RigExtrinsicsProblem`.
    RigExtrinsics,
    /// Multi-camera rig + robot — `RigHandeyeProblem`.
    RigHandeye,
    /// Multi-camera rig + robot + laser planes — joint hand-eye/laser BA.
    RigHandeyeLaserline,
    /// Multi-camera rig + laser planes — `RigLaserlineDeviceProblem`.
    RigLaserlineDevice,
}

// ─────────────────────────────────────────────────────────────────────────────
// Pose pairing
// ─────────────────────────────────────────────────────────────────────────────

/// How per-camera image lists align across views and (optionally)
/// align with robot poses.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum PosePairing {
    /// All cameras have the same number of images, paired by index
    /// (`image[i]` from cam0 ↔ `image[i]` from cam1 ↔ `pose[i]`).
    ByIndex,
    /// A regex applied to filenames extracts a shared "view token"
    /// (e.g. timestamp or pose id). All cameras and the pose file
    /// must produce the same set of tokens.
    SharedFilenameToken {
        /// Regex with at least one named capture group.
        regex: String,
        /// Name of the capture group whose value identifies the view.
        group: String,
    },
}

// ─────────────────────────────────────────────────────────────────────────────
// Pose conventions
// ─────────────────────────────────────────────────────────────────────────────

/// Frame conventions for the robot pose stream.
///
/// All three components are required (no defaults). Each is a closed
/// enum so the runtime supports a finite, validated set of conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PoseConvention {
    /// Which transform the pose row encodes.
    pub transform: TransformConvention,
    /// How rotation is parameterised in the file.
    pub rotation_format: RotationFormat,
    /// Translation units in the file.
    pub translation_units: TranslationUnits,
}

impl PoseConvention {
    /// A pose convention from its transform direction, rotation format and
    /// translation units.
    pub fn new(
        transform: TransformConvention,
        rotation_format: RotationFormat,
        translation_units: TranslationUnits,
    ) -> Self {
        Self {
            transform,
            rotation_format,
            translation_units,
        }
    }
}

/// Which transform a pose row encodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TransformConvention {
    /// `T_base_tcp` — gripper pose in the robot base frame (KUKA, UR
    /// default).
    TBaseTcp,
    /// `T_tcp_base` — base pose in the gripper frame (some ABB exports).
    TTcpBase,
    /// `T_world_tcp` — gripper pose in a fixed world frame (less
    /// common; some lab-frame setups).
    TWorldTcp,
    /// `T_tcp_world` — world pose in the gripper frame.
    TTcpWorld,
}

/// Rotation parameterisation in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RotationFormat {
    /// Hamilton quaternion as `[qx, qy, qz, qw]`.
    QuatXyzw,
    /// Hamilton quaternion as `[qw, qx, qy, qz]`.
    QuatWxyz,
    /// Intrinsic XYZ Euler angles in degrees.
    EulerXyzDeg,
    /// Intrinsic XYZ Euler angles in radians.
    EulerXyzRad,
    /// Intrinsic ZYX Euler angles in degrees.
    EulerZyxDeg,
    /// Intrinsic ZYX Euler angles in radians.
    EulerZyxRad,
    /// Axis-angle vector (length encodes magnitude, radians).
    AxisAngleRad,
    /// Row-major 4×4 homogeneous matrix flattened across 16 columns.
    Matrix4x4RowMajor,
}

/// Translation units in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TranslationUnits {
    /// Metres (SI, preferred).
    M,
    /// Millimetres (some ABB / Fanuc exports).
    Mm,
}

#[cfg(test)]
mod tests {
    use super::*;

    const RINGGRID: &str = r#"{"kind":"ringgrid","pitch_m":0.02,"rows":5,"long_row_cols":5,
        "marker_outer_radius_m":0.006,"marker_inner_radius_m":0.003,"marker_ring_width_m":0.001"#;

    /// `detector.ringgrid.covariance`: absent is `None` and not written;
    /// `{}` (an empty TOML table) turns it on and round-trips; an unknown
    /// option inside it is refused.
    #[test]
    fn ringgrid_covariance_is_an_optional_empty_group() {
        let off: RinggridDetectorSpec =
            serde_json::from_str(r#"{"center_method":"photometric"}"#).unwrap();
        assert_eq!(off.covariance, None);
        assert!(!serde_json::to_string(&off).unwrap().contains("covariance"));

        let json = r#"{"center_method":"photometric","covariance":{}}"#;
        let on: RinggridDetectorSpec = serde_json::from_str(json).unwrap();
        assert_eq!(on.covariance, Some(RinggridCovarianceSpec::new()));
        assert_eq!(serde_json::to_string(&on).unwrap(), json);
        let toml_on: RinggridDetectorSpec = toml::from_str(
            r#"
            center_method = "photometric"
            covariance = {}
            "#,
        )
        .unwrap();
        assert_eq!(toml_on, on);
        assert!(
            serde_json::from_str::<RinggridDetectorSpec>(r#"{"covariance":{"floor":1}}"#).is_err()
        );
    }

    /// The detection settings under `detector`: absent reads as `None` and
    /// is not written back; set, they round-trip in JSON and TOML.
    #[test]
    fn detector_settings_default_and_roundtrip() {
        let plain: DetectorSpec = serde_json::from_str("{}").unwrap();
        assert_eq!(plain, DetectorSpec::new());
        assert_eq!(serde_json::to_string(&plain).unwrap(), "{}");

        let json = r#"{"ringgrid":{"center_method":"photometric","min_confidence":0.17},"measure_blur":true}"#;
        let spec: DetectorSpec = serde_json::from_str(json).unwrap();
        let ringgrid = spec.ringgrid.unwrap();
        assert_eq!(
            ringgrid.center_method,
            Some(RinggridCenterSpec::Photometric)
        );
        assert_eq!(ringgrid.min_confidence, Some(0.17));
        assert_eq!(spec.measure_blur, Some(true));
        let back: DetectorSpec =
            serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
        assert_eq!(back, spec);

        let toml_spec: DetectorSpec = toml::from_str(
            r#"
            measure_blur = true
            [ringgrid]
            center_method = "photometric"
            min_confidence = 0.17
            "#,
        )
        .unwrap();
        assert_eq!(toml_spec, spec);

        // The groups deny unknown keys, like the rest of `detector`.
        assert!(serde_json::from_str::<DetectorSpec>(r#"{"ringgrid":{"bogus":1}}"#).is_err());
        assert_eq!(
            serde_json::to_string(&RinggridDetectorSpec::new()).unwrap(),
            "{}"
        );
    }

    /// `detector.ringgrid.distortion_aware`: absent is `None` and not
    /// written; `{}` (or an empty TOML table) turns it on; an unknown option
    /// is refused.
    #[test]
    fn ringgrid_distortion_aware_is_an_optional_empty_group() {
        let off: RinggridDetectorSpec = serde_json::from_str("{}").unwrap();
        assert_eq!(off.distortion_aware, None);
        assert_eq!(serde_json::to_string(&off).unwrap(), "{}");
        let on: RinggridDetectorSpec = serde_json::from_str(r#"{"distortion_aware":{}}"#).unwrap();
        assert_eq!(
            on.distortion_aware,
            Some(RinggridDistortionAwareSpec::new())
        );
        assert_eq!(
            serde_json::to_string(&on).unwrap(),
            r#"{"distortion_aware":{}}"#
        );
        let toml_on: RinggridDetectorSpec = toml::from_str("[distortion_aware]\n").unwrap();
        assert_eq!(toml_on, on);
        assert!(
            serde_json::from_str::<RinggridDetectorSpec>(r#"{"distortion_aware":{"passes":2}}"#)
                .is_err()
        );
    }

    #[test]
    fn ringgrid_without_lattice_or_coding_is_the_coded_hex_board() {
        let old: serde_json::Value = serde_json::from_str(&format!("{RINGGRID}}}")).unwrap();
        let spec: TargetSpec = serde_json::from_value(old.clone()).unwrap();
        let TargetSpec::Ringgrid {
            lattice, coding, ..
        } = &spec
        else {
            panic!("ringgrid target");
        };
        assert_eq!(*lattice, RinggridLatticeSpec::Hex);
        assert_eq!(*coding, RinggridCodingSpec::Coded);
        // Written back with exactly the keys it was read with.
        assert_eq!(serde_json::to_value(&spec).unwrap(), old);
        let built = TargetSpec::ringgrid(0.02, 5, 5, 0.006, 0.003, 0.001);
        assert_eq!(serde_json::to_value(&built).unwrap(), old);
    }

    #[test]
    fn plain_rect_ringgrid_roundtrips() {
        let json = r#"{"kind":"ringgrid","pitch_m":0.002,"rows":58,"long_row_cols":58,
            "marker_outer_radius_m":0.0008,"marker_inner_radius_m":0.0004,
            "lattice":"rect","coding":{"plain":{"origin_dots":true}}}"#;
        let spec: TargetSpec = serde_json::from_str(json).unwrap();
        let TargetSpec::Ringgrid {
            lattice,
            coding,
            marker_ring_width_m,
            ..
        } = &spec
        else {
            panic!("ringgrid target");
        };
        assert_eq!(*lattice, RinggridLatticeSpec::Rect);
        assert_eq!(*coding, RinggridCodingSpec::Plain { origin_dots: true });
        assert_eq!(*marker_ring_width_m, 0.0, "plain boards may leave it out");

        let built =
            TargetSpec::ringgrid_plain(RinggridLatticeSpec::Rect, 0.002, 58, 58, 0.0008, 0.0004);
        assert_eq!(
            serde_json::to_value(&built).unwrap(),
            serde_json::to_value(&spec).unwrap()
        );
        let text = serde_json::to_string(&spec).unwrap();
        let back: TargetSpec = serde_json::from_str(&text).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), text);

        // The dots default to on.
        let coding: RinggridCodingSpec = serde_json::from_str(r#"{"plain":{}}"#).unwrap();
        assert_eq!(coding, RinggridCodingSpec::Plain { origin_dots: true });

        // The same board in a TOML manifest.
        let toml_spec: TargetSpec = toml::from_str(
            r#"
            kind = "ringgrid"
            pitch_m = 0.002
            rows = 58
            long_row_cols = 58
            marker_outer_radius_m = 0.0008
            marker_inner_radius_m = 0.0004
            lattice = "rect"
            coding = { plain = { origin_dots = true } }
            "#,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&toml_spec).unwrap(),
            serde_json::to_value(&spec).unwrap()
        );
    }

    #[test]
    fn coded_rect_ringgrid_roundtrips() {
        let spec = TargetSpec::ringgrid_rect(0.014, 20, 20, 0.0048, 0.0032, 0.001152);
        let json = serde_json::to_string(&spec).unwrap();
        assert!(json.contains(r#""lattice":"rect""#), "{json}");
        assert!(
            !json.contains("coding"),
            "the coded default is omitted: {json}"
        );
        let back: TargetSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), json);
    }
}
