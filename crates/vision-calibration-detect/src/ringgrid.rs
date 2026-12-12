//! Ring-grid detector wrapping the `ringgrid` crate.
//!
//! A ring grid is a hexagonal or rectangular lattice of ring markers
//! ([`RinggridLattice`]). Coded markers are self-identifying: each decoded
//! marker carries a unique codebook id whose board position is known from the
//! layout, so a single partial view yields globally consistent
//! correspondences. Plain markers carry no identity; a plain board is anchored
//! by a triad of filled origin dots printed near its centre
//! ([`RinggridCoding`]). The detector returns one [`Feature`] per marker that
//! maps to a board position, with metric target coordinates in the board's
//! own frame.
//!
//! Detection runs in adaptive-scale mode (`Detector::detect_adaptive`): the
//! marker pixel size is unknown for an arbitrary dataset image, and adaptive
//! mode auto-selects scale tiers rather than relying on a hand-tuned prior.

use ringgrid::{
    BlurEstimate, BoardFrame, CenterSource, CircleRefinementMethod, DetectedMarker,
    Detector as RinggridDetectorImpl, Ellipse, MarkerScalePrior, OriginDots, TargetLayout,
};
use serde::{Deserialize, Serialize};

#[cfg(feature = "schemars")]
use schemars::JsonSchema;

use crate::detail::{
    DetectionDetail, EllipseDetail, PointRejection, RejectedPoint, RingCenter, RingDetail,
    RinggridDetail, TargetDetail,
};
use crate::{DetectError, Feature, FeatureBlur, PixelMapper};

/// How a ring marker's centre is estimated; see [`RinggridConfig::center_method`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RinggridCenterMethod {
    /// The projective centre recovered from the marker's fitted inner and
    /// outer ellipses. Fast, and accurate on sharp images; the default.
    #[default]
    Ellipse,
    /// A per-marker photometric fit: the marker's pixels are explained by the
    /// printed ring and code pattern, seen through the board homography and
    /// blurred by a fitted Gaussian PSF, over an affine background. It removes
    /// the blur- and code-dependent bias of edge-based centres, so use it on
    /// blurred or low-contrast images. It costs roughly 2.5x the detection
    /// time. Only markers the fit refined are returned (a marker that fell
    /// back to its ellipse centre is less accurate than its neighbours and is
    /// dropped). The default stays `Ellipse` until the benefit on real
    /// calibration data is established.
    Photometric,
}

impl RinggridCenterMethod {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// The lattice the ring markers sit on; see [`RinggridConfig::lattice`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RinggridLattice {
    /// A hexagonal lattice: rows alternate between `long_row_cols` markers
    /// and one fewer, offset by half a step. The default.
    #[default]
    Hex,
    /// A rectangular lattice of `rows × long_row_cols` markers, `pitch_m`
    /// apart along both axes.
    Rect,
}

impl RinggridLattice {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// How the ring markers are told apart; see [`RinggridConfig::coding`].
///
/// In JSON: `"coded"`, or `{"plain": {"origin_dots": true}}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RinggridCoding {
    /// Every marker carries a 16-sector code between its two rings, so each
    /// detected marker identifies its own board position and any partial
    /// view is labelled in the board frame. The default.
    #[default]
    Coded,
    /// Plain rings without a code. The markers do not identify themselves:
    /// the board frame comes from the origin dots.
    Plain {
        /// The board carries a triad of filled origin dots, placed by the
        /// target generator in the lattice gaps near the board centre.
        /// Defaults to `true`.
        ///
        /// The detector places a view on the board through the dots: it tries
        /// each placement of the visible markers that puts the dot triad
        /// among them, and keeps the one that puts the dots on dark ink when
        /// it clearly beats every other. A view is therefore labelled in the
        /// board frame whenever all three dots are in it among detected
        /// markers, however small a part of the board it shows. A view
        /// without the dots, or with only one or two of them, yields no
        /// features rather than a guessed position.
        ///
        /// `false` (a plain board without dots) is not supported: such a
        /// board is labelled only up to the lattice symmetry, so its views
        /// carry no board coordinates. A config that sets it is rejected
        /// before detection.
        #[serde(default = "origin_dots_default")]
        origin_dots: bool,
    },
}

fn origin_dots_default() -> bool {
    true
}

impl RinggridCoding {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Report each photometric ring centre's error covariance as
/// [`Feature::cov_px`], so that a calibration weights each marker by it; see
/// [`RinggridConfig::covariance`].
///
/// In JSON: `{}`. It has no options; it is a struct so that options can be
/// added without changing its spelling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct RinggridCovariance {}

impl RinggridCovariance {
    /// Report the photometric centres' error covariance.
    pub fn new() -> Self {
        Self {}
    }
}

/// Ring-grid detector configuration. Mirrors the geometry of the ringgrid
/// variant in `vision_calibration_dataset::TargetSpec` so the dispatcher can
/// translate one to the other directly.
///
/// The board is a [`lattice`](Self::lattice) of ring markers, either coded or
/// plain with origin dots ([`coding`](Self::coding)). The defaults describe a
/// hexagonal lattice of coded rings, so a config that leaves both out keeps
/// its meaning and its detection-cache key.
///
/// Detection reports a feature for a marker only when the view's placement
/// on the board is corroborated (by agreeing decoded codes, or by the origin
/// dots); a view without one yields no features rather than guessed
/// positions. A marker is reported only with a perspective-corrected centre
/// (or, with [`RinggridCenterMethod::Photometric`], a photometric one) and a
/// confidence of at least 0.03, the `ringgrid` detector's default floor on
/// its centre-accuracy score, unless [`min_confidence`](Self::min_confidence)
/// raises it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct RinggridConfig {
    /// Center-to-center spacing between adjacent markers in metres. On a
    /// rectangular lattice it is both the row and the column step.
    pub pitch_m: f64,
    /// Number of marker rows.
    pub rows: u32,
    /// Number of columns: on a hexagonal lattice, of the longest
    /// (even-indexed) rows; on a rectangular lattice, of every row.
    pub long_row_cols: u32,
    /// Outer ring radius in metres.
    pub marker_outer_radius_m: f64,
    /// Inner ring radius in metres.
    pub marker_inner_radius_m: f64,
    /// Width of each ring band in metres. Coded markers need it, greater
    /// than zero; plain markers ignore it, so it may be left out (`0`) for
    /// them.
    #[serde(default)]
    pub marker_ring_width_m: f64,
    /// Centre estimator. Defaults to [`RinggridCenterMethod::Ellipse`]; an
    /// omitted key keeps it, and the default is left out when serializing so
    /// existing detection-cache entries stay valid.
    #[serde(default, skip_serializing_if = "RinggridCenterMethod::is_default")]
    pub center_method: RinggridCenterMethod,
    /// Marker lattice. Defaults to [`RinggridLattice::Hex`]; the default is
    /// left out when serializing, like `center_method`'s.
    #[serde(default, skip_serializing_if = "RinggridLattice::is_default")]
    pub lattice: RinggridLattice,
    /// Marker coding. Defaults to [`RinggridCoding::Coded`]; the default is
    /// left out when serializing, like `center_method`'s.
    #[serde(default, skip_serializing_if = "RinggridCoding::is_default")]
    pub coding: RinggridCoding,
    /// Floor on the detector's confidence of a reported marker, in `[0, 1]`.
    /// `None` (the default) keeps the detector's own floor of 0.03; an
    /// omitted key keeps it, and `None` is left out when serializing, so
    /// existing configs keep their meaning and detection-cache key.
    ///
    /// The confidence is a product of factors in `[0, 1]`: the decode and
    /// outer-fit quality and the distance to the image border, times a
    /// centre factor that depends on the centre method. For an ellipse
    /// centre it is the rim coverage, the inner-edge agreement and the edge
    /// sharpness `1 / (1 + (w / 3 px)²)`, `w` the width of the marker's outer
    /// edge; for a photometric centre, its precision `1 / (1 + σ / 0.03 px)`,
    /// `σ = √(tr Σ / 2)` from its total error covariance `Σ` (the one
    /// [`covariance`](Self::covariance) reports). Each factor is at most 1,
    /// so a floor `c` bounds every one of them: a kept ellipse centre's
    /// outer edge is at most `3 · √(1/c − 1)` px wide (0.17: 6.6 px), a kept
    /// photometric centre's `σ` at most `0.03 · (1/c − 1)` px (0.17:
    /// 0.15 px). The confidence ranks how far a centre can be trusted.
    ///
    /// The floor trades markers for centre accuracy; a marker below it is
    /// not reported (it still helps the detector label the board). A value
    /// that is not finite or lies outside `[0, 1]` is rejected before
    /// detection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_confidence: Option<f64>,
    /// Report each marker's centre error covariance as
    /// [`Feature::cov_px`], so that a calibration weights each marker by it
    /// (whitened residuals; its report gives σ̂₀ instead of an RMS in
    /// pixels). `None` (the default) reports none, and the calibration
    /// weighs every marker alike; it is left out when serializing, so
    /// existing configs keep their meaning and detection-cache key.
    ///
    /// The covariance is the photometric fit's total centre error, in px²:
    /// its statistical covariance (from the fit's residuals, with a floor
    /// for sharp markers) plus `b bᵀ`, with `b` the systematic displacement
    /// a blur gradient across the marker predicts (an uncertainty, not a
    /// correction: the centres are not moved). It grows with the marker's
    /// blur and with the blur gradient, so blurred markers count less.
    ///
    /// Requires [`RinggridCenterMethod::Photometric`]: ellipse centres
    /// carry no covariance, and a config that sets this with them is
    /// rejected before detection. Only photometric centres are returned
    /// with that method, and each carries a covariance, so the weighting
    /// changes no feature's position and drops none. Unlike the corner
    /// covariance (`ChessCornersConfig::covariance`), where an image with a
    /// corner that has none fails, a marker the photometric fit did not
    /// refine (a fall-back to its edge centre, biased under blur) is never
    /// a feature here, so it is excluded rather than failing its image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<RinggridCovariance>,
}

impl RinggridConfig {
    /// A coded ring grid on a hexagonal lattice of `rows` rows,
    /// `long_row_cols` markers in the long rows and `pitch_m` spacing, with
    /// markers of the given outer and inner radii and ring width (metres),
    /// and the default centre estimator. Set [`lattice`](Self::lattice) and
    /// [`coding`](Self::coding) for the other boards.
    pub fn new(
        pitch_m: f64,
        rows: u32,
        long_row_cols: u32,
        marker_outer_radius_m: f64,
        marker_inner_radius_m: f64,
        marker_ring_width_m: f64,
    ) -> Self {
        Self {
            pitch_m,
            rows,
            long_row_cols,
            marker_outer_radius_m,
            marker_inner_radius_m,
            marker_ring_width_m,
            center_method: RinggridCenterMethod::default(),
            lattice: RinggridLattice::default(),
            coding: RinggridCoding::default(),
            min_confidence: None,
            covariance: None,
        }
    }

    /// Whether this config asks for the centres' covariance, checked: it
    /// needs photometric centres.
    fn wants_covariance(&self) -> Result<bool, DetectError> {
        match (self.covariance, self.center_method) {
            (None, _) => Ok(false),
            (Some(_), RinggridCenterMethod::Photometric) => Ok(true),
            (Some(_), method) => Err(DetectError::InvalidConfig(format!(
                "ringgrid covariance needs photometric centres (center_method = \"photometric\"), \
                 got {method:?}: ellipse centres carry no covariance"
            ))),
        }
    }

    /// The detector's confidence floor this config sets, checked: `None`
    /// for the detector's default.
    fn confidence_floor(&self) -> Result<Option<f32>, DetectError> {
        match self.min_confidence {
            None => Ok(None),
            Some(c) if c.is_finite() && (0.0..=1.0).contains(&c) => Ok(Some(c as f32)),
            Some(c) => Err(DetectError::InvalidConfig(format!(
                "ringgrid min_confidence must be finite and in [0, 1], got {c}"
            ))),
        }
    }

    /// Build the `ringgrid` target layout this config describes. The
    /// `ringgrid` API works in millimetres, so metric fields are scaled
    /// here; geometry validation (radii ordering, marker-vs-pitch fit, room
    /// for the origin dots) is delegated to the `TargetLayout` constructors,
    /// which derive a geometry-based board name. A plain board without
    /// origin dots is rejected here, before any detection.
    fn board_layout(&self) -> Result<TargetLayout, DetectError> {
        let mm = |m: f64| (m * 1000.0) as f32;
        let pitch = mm(self.pitch_m);
        let (rows, cols) = (self.rows as usize, self.long_row_cols as usize);
        let outer = mm(self.marker_outer_radius_m);
        let inner = mm(self.marker_inner_radius_m);
        let ring_width = mm(self.marker_ring_width_m);
        let layout = match (self.lattice, self.coding) {
            (RinggridLattice::Hex, RinggridCoding::Coded) => {
                TargetLayout::coded_hex(pitch, rows, cols, outer, inner, ring_width)
            }
            (RinggridLattice::Rect, RinggridCoding::Coded) => {
                TargetLayout::coded_rect(pitch, rows, cols, outer, inner, ring_width)
            }
            (RinggridLattice::Hex, RinggridCoding::Plain { origin_dots: true }) => {
                TargetLayout::plain_hex(pitch, rows, cols, outer, inner, OriginDots::Auto)
            }
            (RinggridLattice::Rect, RinggridCoding::Plain { origin_dots: true }) => {
                TargetLayout::plain_rect(pitch, rows, cols, outer, inner, OriginDots::Auto)
            }
            (_, RinggridCoding::Plain { origin_dots: false }) => {
                return Err(DetectError::InvalidConfig(
                    "a plain ring grid without origin dots is not supported: its views carry \
                     no board coordinates"
                        .to_string(),
                ));
            }
        };
        layout.map_err(|e| DetectError::InvalidConfig(format!("invalid ringgrid board: {e}")))
    }
}

/// Detect the ring grid `cfg` describes in `luma`.
pub(crate) fn detect(
    cfg: &RinggridConfig,
    luma: &image::GrayImage,
) -> Result<Vec<Feature>, DetectError> {
    detect_detailed(cfg, luma).map(|detail| detail.features)
}

/// [`detect`], with the detection's detail.
pub(crate) fn detect_detailed(
    cfg: &RinggridConfig,
    luma: &image::GrayImage,
) -> Result<DetectionDetail, DetectError> {
    let (detector, dots_mm, wants_covariance) = configured_detector(cfg, None)?;
    let result = detector.detect_adaptive(luma).map_err(backend_error)?;
    Ok(collect(cfg, &result, &dots_mm, wants_covariance, None))
}

/// [`detect_detailed`] through `mapper`'s lens model.
///
/// `ringgrid`'s distortion-aware detection runs at one marker-scale prior:
/// a first, plain adaptive detection (ellipse centres, no lens model)
/// measures the markers' outer diameters in the image, and the mapped
/// detection searches that range widened by a quarter each way (the
/// undistorted markers are larger than the distorted ones towards the
/// image edge under barrel distortion, smaller under pincushion). An image
/// without a marker in the first detection has none.
pub(crate) fn detect_detailed_with_mapper(
    cfg: &RinggridConfig,
    luma: &image::GrayImage,
    mapper: &dyn PixelMapper,
) -> Result<DetectionDetail, DetectError> {
    // Validate the config before any detection.
    let (_, dots_mm, wants_covariance) = configured_detector(cfg, None)?;
    let probe = RinggridDetectorImpl::new(cfg.board_layout()?)
        .detect_adaptive(luma)
        .map_err(backend_error)?;
    let priors = mapped_scale_priors(&probe, luma, cfg)?;
    if priors.is_empty() {
        // No marker to measure the scale from: nothing a lens model adds.
        return detect_detailed(cfg, luma);
    }
    let mut results = Vec::with_capacity(priors.len());
    for prior in priors {
        let (detector, _, _) = configured_detector(cfg, Some(prior))?;
        results.push(
            detector
                .detect_with_mapper(luma, &Mapped(mapper))
                .map_err(backend_error)?,
        );
    }
    Ok(collect(
        cfg,
        &merged(results),
        &dots_mm,
        wants_covariance,
        Some(mapper),
    ))
}

/// How much wider than the first detection's range of outer diameters the
/// mapped detection searches, each way.
const SCALE_MARGIN: f32 = 1.25;

/// The marker-scale priors the mapped detection runs at.
///
/// `ringgrid` runs a mapped detection at one scale prior: its seeding pass
/// is a single-scale pass, which on a board seen at a wide range of marker
/// sizes finds fewer markers than the adaptive (multi-scale) detection.
/// The mapped detection therefore runs at the outer diameters the first
/// (adaptive) detection measured, widened by [`SCALE_MARGIN`], and at
/// `ringgrid`'s two-tier bracket around their median; [`merged`] joins
/// them. Empty without a measured marker.
fn mapped_scale_priors(
    probe: &ringgrid::DetectionResult,
    luma: &image::GrayImage,
    cfg: &RinggridConfig,
) -> Result<Vec<MarkerScalePrior>, DetectError> {
    let mut diameters: Vec<f32> = probe
        .detected_markers
        .iter()
        .filter_map(|m| m.ellipse_outer.as_ref())
        .flat_map(|e| [2.0 * e.a, 2.0 * e.b])
        .filter(|d| d.is_finite() && *d > 0.0)
        .map(|d| d as f32)
        .collect();
    if diameters.is_empty() {
        return Ok(Vec::new());
    }
    diameters.sort_by(f32::total_cmp);
    let (lo, hi) = (diameters[0], diameters[diameters.len() - 1]);
    let median = diameters[diameters.len() / 2];
    let mut priors = vec![MarkerScalePrior::new(lo / SCALE_MARGIN, hi * SCALE_MARGIN)];
    priors.extend(
        RinggridDetectorImpl::new(cfg.board_layout()?)
            .adaptive_tiers(luma, Some(median))
            .tiers()
            .iter()
            .map(|tier| tier.prior),
    );
    Ok(priors)
}

/// One result of the mapped detections at several scale priors: the one
/// that placed the most markers on the board, with the board-placed
/// markers only the others found (matched by board position) added.
fn merged(results: Vec<ringgrid::DetectionResult>) -> ringgrid::DetectionResult {
    let placed = |r: &ringgrid::DetectionResult| {
        r.detected_markers
            .iter()
            .filter(|m| m.board_xy_mm.is_some())
            .count()
    };
    let mut results = results;
    // The first of the most-placed results: the order is the priors'.
    let best = (0..results.len())
        .rev()
        .max_by_key(|&i| placed(&results[i]))
        .expect("at least one prior");
    let mut base = results.swap_remove(best);
    let mut seen: Vec<[f64; 2]> = base
        .detected_markers
        .iter()
        .filter_map(|m| m.board_xy_mm)
        .collect();
    for other in results {
        for marker in other.detected_markers {
            if let Some(xy) = marker.board_xy_mm
                && !seen.contains(&xy)
            {
                seen.push(xy);
                base.detected_markers.push(marker);
            }
        }
    }
    base
}

/// `ringgrid`'s view of a [`PixelMapper`].
struct Mapped<'a>(&'a dyn PixelMapper);

impl ringgrid::PixelMapper for Mapped<'_> {
    fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
        self.0.image_to_working(image_xy)
    }

    fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
        self.0.working_to_image(working_xy)
    }
}

fn backend_error(e: ringgrid::DetectError) -> DetectError {
    // No `ringgrid::DetectError` means "no board in this frame" — an empty
    // frame yields `Ok` with zero markers. `IncompleteBoard` can only fire
    // under `require_complete_board`, which this wrapper never sets. An
    // error is a real failure and must not be flattened into an empty
    // feature list, which would surface much later as an unexplained
    // initialisation failure.
    DetectError::Backend {
        detector: "ringgrid",
        message: e.to_string(),
    }
}

/// The `ringgrid` detector `cfg` describes, at the marker-scale `prior`
/// when given (else the detector's default), with where the board prints
/// its origin dots (none on a coded board; for the overlay) and whether
/// the config asks for the centres' covariance. The config is checked
/// before any detection.
fn configured_detector(
    cfg: &RinggridConfig,
    prior: Option<MarkerScalePrior>,
) -> Result<(RinggridDetectorImpl, Vec<[f32; 2]>, bool), DetectError> {
    let board = cfg.board_layout()?;
    let floor = cfg.confidence_floor()?;
    let wants_covariance = cfg.wants_covariance()?;
    let dots_mm: Vec<[f32; 2]> = board.fiducial_dots_mm().to_vec();
    let mut detector = match prior {
        Some(prior) => RinggridDetectorImpl::with_marker_scale(board, prior),
        None => RinggridDetectorImpl::new(board),
    };
    if cfg.center_method == RinggridCenterMethod::Photometric {
        detector.config_mut().circle_refinement = CircleRefinementMethod::Photometric;
    }
    if let Some(floor) = floor {
        detector.config_mut().min_confidence = floor;
    }
    Ok((detector, dots_mm, wants_covariance))
}

/// The features and detail of a `ringgrid` result. With a `mapper`, the
/// result's homography and ellipses are in its working frame: the origin
/// dots are mapped back to the image, and the ellipses are left out.
fn collect(
    cfg: &RinggridConfig,
    result: &ringgrid::DetectionResult,
    dots_mm: &[[f32; 2]],
    wants_covariance: bool,
    mapper: Option<&dyn PixelMapper>,
) -> DetectionDetail {
    // A marker contributes a correspondence only when it maps to a known
    // board position (`board_xy_mm`), which `ringgrid` sets only for a view
    // whose board placement is corroborated: a coded view through its
    // decoded ids, a plain one through its origin dots. Markers of an
    // unanchored view, and off-board ones, carry none and are dropped. With
    // photometric centres, only markers whose centre the fit produced are
    // kept; each carries its blur and, on request, its centre's total error
    // covariance (the fit always states one for its centres: a marker
    // without is treated as unrefined). `center` is always raw image pixels.
    // `board_xy_mm` is in millimetres → convert to metres.
    let mut features = Vec::new();
    let mut rings = Vec::new();
    let mut rejected = Vec::new();
    for marker in &result.detected_markers {
        let world_xyz = marker
            .board_xy_mm
            .map(|xy_mm| [xy_mm[0] * 1.0e-3, xy_mm[1] * 1.0e-3, 0.0]);
        let confidence = f64::from(marker.confidence);
        let cov_px = marker
            .center_error_cov()
            .map(|[[xx, xy], [_, yy]]| [xx, xy, yy]);
        let reason = if cfg.center_method == RinggridCenterMethod::Photometric
            && (marker.center_source != CenterSource::Photometric
                || (wants_covariance && cov_px.is_none()))
        {
            Some(PointRejection::UncorrectedCenter { confidence })
        } else if world_xyz.is_none() {
            Some(PointRejection::Unanchored { confidence })
        } else {
            None
        };
        let id = marker.id.and_then(|id| u32::try_from(id).ok());
        match (reason, world_xyz) {
            (None, Some(world_xyz)) => {
                let feature = Feature::new(marker.center, world_xyz)
                    .with_blur(marker.blur.as_ref().and_then(feature_blur))
                    .with_cov_px(cov_px.filter(|_| wants_covariance));
                features.push(feature);
                let mut ring = ring_detail(marker);
                if mapper.is_some() {
                    (ring.outer, ring.inner) = (None, None);
                }
                rings.push(ring);
            }
            (reason, _) => rejected.push(RejectedPoint {
                image_xy: marker.center,
                reason: reason.unwrap_or(PointRejection::Unanchored { confidence }),
                world_xyz,
                grid: marker.grid_coord,
                id,
            }),
        }
    }
    let anchored = result.board_frame == Some(BoardFrame::Absolute);
    let origin_dots_px = match (anchored, result.homography) {
        (true, Some(h)) => dots_mm
            .iter()
            .filter_map(|&[x, y]| apply_homography(&h, [f64::from(x), f64::from(y)]))
            .filter_map(|p| match mapper {
                Some(mapper) => mapper.working_to_image(p),
                None => Some(p),
            })
            .collect(),
        _ => Vec::new(),
    };
    let board_complete = result.board_complete;
    let not_found = result
        .detected_markers
        .is_empty()
        .then(|| "no ring marker was detected in the image".to_string());
    DetectionDetail::finish(features, rings, rejected, not_found, |rings| {
        TargetDetail::Ringgrid(RinggridDetail {
            rings,
            origin_dots_px,
            anchored,
            board_complete,
        })
    })
}

/// A marker's measured blur as a [`FeatureBlur`]: the PSF covariance
/// `Σ = σ² [[1 + a, b], [b, 1 − a]]` of the fit's edge width `σ` (px,
/// including the pixel's area integration, as [`FeatureBlur::psf_px`]
/// states it) and anisotropy `[a, b]`, and the covariance of `(xx, xy, yy)`
/// propagated to first order from that of `(σ, a, b)`, `J C Jᵀ`. `None` for
/// an estimate the calibration would not accept.
fn feature_blur(blur: &BlurEstimate) -> Option<FeatureBlur> {
    psf_blur(blur.sigma_px, blur.anisotropy, blur.cov)
}

/// [`feature_blur`] of the edge width `s`, anisotropy `[a, b]` and their
/// covariance `c`.
fn psf_blur(s: f64, [a, b]: [f64; 2], c: [[f64; 3]; 3]) -> Option<FeatureBlur> {
    let s2 = s * s;
    let psf_px = [s2 * (1.0 + a), s2 * b, s2 * (1.0 - a)];
    // ∂(xx, xy, yy) / ∂(σ, a, b).
    let j = [
        [2.0 * s * (1.0 + a), s2, 0.0],
        [2.0 * s * b, 0.0, s2],
        [2.0 * s * (1.0 - a), -s2, 0.0],
    ];
    let mut cov = [[0.0; 3]; 3];
    for (r, row) in cov.iter_mut().enumerate() {
        for (k, out) in row.iter_mut().enumerate() {
            *out = (0..3)
                .map(|m| (0..3).map(|n| j[r][m] * c[m][n] * j[k][n]).sum::<f64>())
                .sum();
        }
    }
    let feature = FeatureBlur::new(psf_px, cov);
    feature.is_valid().then_some(feature)
}

/// The overlay entry of a kept marker.
fn ring_detail(marker: &DetectedMarker) -> RingDetail {
    let ellipse = |e: &Ellipse| EllipseDetail {
        center_px: [e.cx, e.cy],
        semi_axes_px: [e.a, e.b],
        angle_rad: e.angle,
    };
    RingDetail {
        id: marker.id.and_then(|id| u32::try_from(id).ok()),
        grid: marker.grid_coord,
        confidence: f64::from(marker.confidence),
        outer: marker.ellipse_outer.as_ref().map(ellipse),
        inner: marker.ellipse_inner.as_ref().map(ellipse),
        center: match marker.center_source {
            CenterSource::ProjectiveCenter => RingCenter::Projective,
            CenterSource::Photometric => RingCenter::Photometric,
            // `OuterEllipse`, and any estimator a later `ringgrid` adds: the
            // pinned release has exactly these three.
            _ => RingCenter::OuterEllipse,
        },
        center_cov_px: marker.center_cov.map(|[[xx, xy], [_, yy]]| [xx, xy, yy]),
    }
}

/// The image of board point `p` (mm) under the row-major board-to-image
/// homography `h`; `None` at the line at infinity.
fn apply_homography(h: &[[f64; 3]; 3], [x, y]: [f64; 2]) -> Option<[f64; 2]> {
    let w = h[2][0] * x + h[2][1] * y + h[2][2];
    (w.abs() > f64::EPSILON).then(|| {
        [
            (h[0][0] * x + h[0][1] * y + h[0][2]) / w,
            (h[1][0] * x + h[1][1] * y + h[1][2]) / w,
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Detect with a JSON config, as a manifest would spell it.
    fn run(image: &image::DynamicImage, config: &Value) -> Result<Vec<Feature>, DetectError> {
        let cfg: RinggridConfig = serde_json::from_value(config.clone())
            .map_err(|e| DetectError::InvalidConfig(e.to_string()))?;
        detect(&cfg, &image.to_luma8())
    }
    use ringgrid::TargetRenderOptions;
    use serde_json::json;

    const PITCH_M: f64 = 0.020;
    const ROWS: u32 = 5;
    const LONG_ROW_COLS: u32 = 5;
    const OUTER_M: f64 = 0.006;
    const INNER_M: f64 = 0.003;
    const RING_WIDTH_M: f64 = 0.001;

    fn board_config() -> Value {
        json!({
            "pitch_m": PITCH_M,
            "rows": ROWS,
            "long_row_cols": LONG_ROW_COLS,
            "marker_outer_radius_m": OUTER_M,
            "marker_inner_radius_m": INNER_M,
            "marker_ring_width_m": RING_WIDTH_M,
        })
    }

    /// Render a synthetic frontal ring-grid via the `ringgrid` printable
    /// pipeline and wrap it as a `DynamicImage`.
    fn synthetic_board_image() -> image::DynamicImage {
        let cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        let board = cfg.board_layout().unwrap();
        let gray = board
            .render_target_png(&TargetRenderOptions::default())
            .expect("render ring-grid PNG");
        image::DynamicImage::ImageLuma8(gray)
    }

    /// Pin the geometry the config lowers to, independently of detection.
    ///
    /// The render→detect round-trip below uses one layout for both halves, so
    /// it cannot catch a layout that is wrong but self-consistent — a swapped
    /// `rows`/`long_row_cols`, or a metres value passed where millimetres were
    /// expected, would survive it. These assertions are against values derived
    /// from the config by hand.
    #[test]
    fn config_lowers_to_the_declared_board_geometry() {
        let cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        let board = cfg.board_layout().unwrap();

        // A 5-row hex board whose long rows hold 5 markers alternates
        // 5/4/5/4/5 = 23 cells. Swapping rows and long_row_cols would still
        // give 23 here, so also check the extent below.
        assert_eq!(board.n_cells(), 23);

        assert!(
            (board.pitch_mm() - 20.0).abs() < 1e-4,
            "pitch is millimetres"
        );
        assert!((board.ring().outer_radius_mm - 6.0).abs() < 1e-4);
        assert!((board.ring().inner_radius_mm - 3.0).abs() < 1e-4);
        assert!(board.is_coded(), "ring markers must be self-identifying");
        assert!(board.fiducials().is_none(), "coded boards carry no dots");

        // Extent distinguishes a 5-row/5-long-col board from its transpose.
        // In this axial layout the nearest-neighbour distance along a row is
        // `pitch * sqrt(3)` (`min_center_spacing_mm`) and the row step is
        // `1.5 * pitch`; five rows and five long-row columns give four gaps
        // on each axis.
        let (xs, ys): (Vec<f32>, Vec<f32>) = board
            .cells()
            .iter()
            .map(|c| (c.xy_mm[0], c.xy_mm[1]))
            .unzip();
        let span = |v: &[f32]| {
            v.iter().cloned().fold(f32::MIN, f32::max) - v.iter().cloned().fold(f32::MAX, f32::min)
        };
        let expected_x = 4.0 * board.min_center_spacing_mm();
        assert!(
            (span(&xs) - expected_x).abs() < 1e-3,
            "x span should be 4 nearest-neighbour steps ({expected_x}), got {}",
            span(&xs)
        );
        let expected_y = 4.0 * 1.5 * 20.0;
        assert!(
            (span(&ys) - expected_y).abs() < 1e-3,
            "y span should be 4 row steps ({expected_y}), got {}",
            span(&ys)
        );
    }

    #[test]
    fn detects_synthetic_board() {
        let img = synthetic_board_image();
        let features = run(&img, &board_config()).unwrap();
        // A conservative floor: a 5×5 hex board carries ~23 markers, but
        // adaptive-scale detection on a small synthetic render is not
        // guaranteed to decode every one; ≥4 is enough to confirm the
        // wrapping decodes + maps markers to metric board coordinates.
        assert!(
            features.len() >= 4,
            "expected >= 4 decoded markers on a clean frontal board, got {}",
            features.len()
        );
        // Board coordinates are metric (board span ~0.1 m for this config);
        // a sub-metre bound guards the mm→m conversion — an unconverted
        // result would land in the tens-of-metres range.
        for f in &features {
            assert_eq!(f.world_xyz[2], 0.0, "target is planar");
            assert!(
                f.world_xyz[0].abs() < 1.0 && f.world_xyz[1].abs() < 1.0,
                "mapped marker {:?} is not in plausible metric range (mm→m bug?)",
                f.world_xyz
            );
        }
    }

    #[test]
    fn invalid_board_geometry_rejected() {
        // Inner radius >= outer radius is an impossible board; the wrapped
        // `TargetLayout::new` must reject it before any detection.
        let mut cfg = board_config();
        cfg["marker_inner_radius_m"] = json!(OUTER_M);
        let img = image::DynamicImage::new_luma8(64, 64);
        let err = run(&img, &cfg).unwrap_err();
        assert!(
            format!("{err}").contains("invalid ringgrid board"),
            "got: {err}"
        );
    }

    #[test]
    fn blank_image_returns_no_features() {
        let img = image::DynamicImage::new_luma8(64, 64);
        let features = run(&img, &board_config()).unwrap();
        assert!(features.is_empty(), "blank image should yield no features");
    }

    #[test]
    fn config_json_roundtrip() {
        let cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        assert_eq!(cfg.center_method, RinggridCenterMethod::Ellipse);
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(
            !json.contains("center_method"),
            "default is omitted: {json}"
        );
        let back: RinggridConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, back);

        let mut photometric = board_config();
        photometric["center_method"] = json!("photometric");
        let cfg: RinggridConfig = serde_json::from_value(photometric).unwrap();
        assert_eq!(cfg.center_method, RinggridCenterMethod::Photometric);
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains(r#""center_method":"photometric""#), "{json}");
        let back: RinggridConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, back);
    }

    /// The photometric centre method keeps only photometric markers and is
    /// at least as accurate as the default on a blurred render.
    #[test]
    fn photometric_centres_match_or_beat_the_default() {
        // The photometric fit models a blurred marker and declines an
        // unblurred render, so blur the render the way a defocused lens would.
        let img = image::DynamicImage::ImageLuma8(image::imageops::blur(
            &synthetic_board_image().to_luma8(),
            2.0,
        ));
        let base = run(&img, &board_config()).unwrap();
        let mut cfg = board_config();
        cfg["center_method"] = json!("photometric");
        let photo = run(&img, &cfg).unwrap();
        assert!(photo.len() >= 4, "photometric found {}", photo.len());
        assert!(photo.iter().all(|f| f.cov_px.is_none()));

        // The render is frontal at a uniform scale: every marker centre is an
        // affine image of its board position, so the fit residual of that
        // affine map measures localisation error without ground truth.
        let (rb, rp) = (affine_fit(&base).1, affine_fit(&photo).1);
        // On this render the ellipse centres scatter ~0.5 px and the
        // photometric ones ~0.015 px; the bound is loose on purpose.
        assert!(rp < 0.5 * rb, "photometric {rp} px vs default {rb} px");
    }

    /// The least-squares affine map `image = A · [X, Y, 1]` from the
    /// features' board positions (metres) to their image centres, and its RMS
    /// residual in pixels.
    fn affine_fit(fs: &[Feature]) -> ([[f64; 3]; 2], f64) {
        // Least squares of u = c . [X, Y, 1] by the normal equations,
        // solved with Cramer's rule.
        let det = |m: [[f64; 3]; 3]| {
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        };
        let mut ata = [[0.0; 3]; 3];
        let mut atb = [[0.0; 3]; 2];
        for f in fs {
            let a = [f.world_xyz[0], f.world_xyz[1], 1.0];
            for i in 0..3 {
                for j in 0..3 {
                    ata[i][j] += a[i] * a[j];
                }
                atb[0][i] += a[i] * f.image_xy[0];
                atb[1][i] += a[i] * f.image_xy[1];
            }
        }
        let d = det(ata);
        let solve = |b: [f64; 3]| -> [f64; 3] {
            let mut c = [0.0; 3];
            for k in 0..3 {
                let mut m = ata;
                for r in 0..3 {
                    m[r][k] = b[r];
                }
                c[k] = det(m) / d;
            }
            c
        };
        let c = [solve(atb[0]), solve(atb[1])];
        let mut sum = 0.0;
        for f in fs {
            let a = [f.world_xyz[0], f.world_xyz[1], 1.0];
            for (axis, ck) in c.iter().enumerate() {
                let pred: f64 = (0..3).map(|i| ck[i] * a[i]).sum();
                sum += (pred - f.image_xy[axis]).powi(2);
            }
        }
        (c, (sum / fs.len() as f64).sqrt())
    }

    /// A confidence floor drops the low-confidence markers: on a blurred
    /// render, a floor at the median confidence drops about half the
    /// markers, every marker well below it among them, and leaves the kept
    /// centres where they were.
    #[test]
    fn a_confidence_floor_drops_low_confidence_markers() {
        let mut cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        cfg.center_method = RinggridCenterMethod::Photometric;
        let img = render(&cfg, 100.0, 1.5).0;

        // The detector's own confidences, without a floor of ours.
        let mut detector = RinggridDetectorImpl::new(cfg.board_layout().unwrap());
        detector.config_mut().circle_refinement = CircleRefinementMethod::Photometric;
        let confidence: Vec<([i64; 3], f64)> = detector
            .detect_adaptive(&img)
            .unwrap()
            .detected_markers
            .iter()
            .filter(|m| m.center_source == CenterSource::Photometric)
            .filter_map(|m| {
                let b = m.board_xy_mm?;
                let c = [(b[0] * 1e3).round() as i64, (b[1] * 1e3).round() as i64, 0];
                Some((c, f64::from(m.confidence)))
            })
            .collect();
        let mut sorted: Vec<f64> = confidence.iter().map(|c| c.1).collect();
        sorted.sort_by(f64::total_cmp);
        let floor = sorted[sorted.len() / 2];
        let cell = |f: &Feature| f.world_xyz.map(|v| (v * 1e6).round() as i64);

        let all = detect(&cfg, &img).unwrap();
        cfg.min_confidence = Some(floor);
        let kept = detect(&cfg, &img).unwrap();
        // The detector applies the floor to its result after a refit of the
        // board homography, so a marker within a few hundredths of the floor
        // can fall on either side; the bounds leave room for that.
        // Completion refits the cells of markers below the floor, which
        // changes the markers behind the image's photometric print radii and
        // so moves every kept centre by a few thousandths of a pixel.
        assert!(
            kept.len() < all.len() && 2 * kept.len() <= all.len() + 4,
            "{} of {}",
            kept.len(),
            all.len()
        );
        for (c, conf) in &confidence {
            if *conf < floor - 0.05 {
                assert!(kept.iter().all(|f| cell(f) != *c), "{c:?} at {conf} kept");
            }
        }
        for f in &kept {
            let same = all
                .iter()
                .find(|g| cell(g) == cell(f))
                .expect("kept without the floor");
            let shift = (same.image_xy[0] - f.image_xy[0]).hypot(same.image_xy[1] - f.image_xy[1]);
            assert!(shift < 1e-2, "the floor moved a centre by {shift} px");
        }

        // Out-of-range floors are refused before detection.
        for bad in [-0.1, 1.5, f64::NAN] {
            cfg.min_confidence = Some(bad);
            let err = detect(&cfg, &image::GrayImage::new(8, 8)).unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
    }

    // ── Covariance and blur ──────────────────────────────────────────────────

    /// The PSF covariance and its covariance from `(σ, a, b)`: the matrix
    /// `σ² [[1 + a, b], [b, 1 − a]]`, whose `√(tr Σ / 2)` is `σ`, and the
    /// propagated covariance against central differences of the map.
    #[test]
    fn blur_maps_to_the_psf_covariance() {
        let (s, ab) = (1.7, [0.2, -0.1]);
        let c = [[4e-4, 1e-5, -2e-5], [1e-5, 9e-4, 3e-5], [-2e-5, 3e-5, 8e-4]];
        let blur = psf_blur(s, ab, c).expect("a valid blur");
        let [xx, xy, yy] = blur.psf_px;
        assert!((xx - s * s * 1.2).abs() < 1e-12 && (yy - s * s * 0.8).abs() < 1e-12);
        assert!((xy + s * s * 0.1).abs() < 1e-12);
        assert!(((0.5 * (xx + yy)).sqrt() - s).abs() < 1e-12);

        // J by central differences, then J C Jᵀ.
        let map = |p: [f64; 3]| {
            let s2 = p[0] * p[0];
            [s2 * (1.0 + p[1]), s2 * p[2], s2 * (1.0 - p[1])]
        };
        let p0 = [s, ab[0], ab[1]];
        let h = 1e-6;
        let mut j = [[0.0; 3]; 3];
        for col in 0..3 {
            let (mut hi, mut lo) = (p0, p0);
            hi[col] += h;
            lo[col] -= h;
            let (fh, fl) = (map(hi), map(lo));
            for row in 0..3 {
                j[row][col] = (fh[row] - fl[row]) / (2.0 * h);
            }
        }
        for r in 0..3 {
            for k in 0..3 {
                let want: f64 = (0..3)
                    .map(|m| (0..3).map(|n| j[r][m] * c[m][n] * j[k][n]).sum::<f64>())
                    .sum();
                assert!(
                    (blur.cov[r][k] - want).abs() < 1e-9 * want.abs().max(1e-6),
                    "cov[{r}][{k}] = {} vs {want}",
                    blur.cov[r][k]
                );
            }
        }
        // A degenerate PSF is not reported.
        assert!(psf_blur(0.0, ab, c).is_none());
        assert!(psf_blur(f64::NAN, ab, c).is_none());
    }

    /// With photometric centres every feature carries its measured blur;
    /// asking for the covariance adds each centre's covariance and changes
    /// no feature: the same markers at the same pixels.
    #[test]
    fn photometric_features_carry_blur_and_the_requested_covariance() {
        let mut cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        cfg.center_method = RinggridCenterMethod::Photometric;
        let blur_px = 1.5;
        let img = render(&cfg, DPI, blur_px).0;
        let plain = detect(&cfg, &img).unwrap();
        assert!(plain.len() >= 15, "{} markers", plain.len());
        for f in &plain {
            assert_eq!(f.cov_px, None, "no covariance unless asked");
            let blur = f.blur.expect("a photometric centre carries its blur");
            let [xx, _, yy] = blur.psf_px;
            let sigma = (0.5 * (xx + yy)).sqrt();
            // The render's Gaussian blur plus the pixel's area integration.
            let want = (blur_px * blur_px + 1.0 / 12.0).sqrt();
            assert!(
                (sigma / f64::from(want) - 1.0).abs() < 0.2,
                "blur σ {sigma} px vs {want} px"
            );
        }

        cfg.covariance = Some(RinggridCovariance::new());
        let weighted = detect(&cfg, &img).unwrap();
        assert_eq!(weighted.len(), plain.len());
        for (w, p) in weighted.iter().zip(&plain) {
            assert_eq!(
                (w.image_xy, w.world_xyz, w.blur),
                (p.image_xy, p.world_xyz, p.blur)
            );
            let [xx, xy, yy] = w.cov_px.expect("the requested covariance");
            assert!(xx > 0.0 && yy > 0.0 && xx * yy > xy * xy, "{:?}", w.cov_px);
            // A centre's σ is a small fraction of a pixel on this render.
            assert!(xx.max(yy).sqrt() < 0.5, "{:?}", w.cov_px);
        }
        // The detail agrees, and states the statistical part, at most the total.
        let detail = detect_detailed(&cfg, &img).unwrap();
        assert_eq!(detail.features, weighted);
        let TargetDetail::Ringgrid(rings) = &detail.target else {
            unreachable!()
        };
        for (ring, f) in rings.rings.iter().zip(&weighted) {
            let [sxx, _, syy] = ring.center_cov_px.expect("photometric");
            let [txx, _, tyy] = f.cov_px.unwrap();
            assert!(sxx + syy <= txx + tyy + 1e-12);
        }
    }

    /// The covariance needs photometric centres: with ellipse centres the
    /// config is refused before detection.
    #[test]
    fn covariance_with_ellipse_centres_is_rejected_before_detection() {
        let mut cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        cfg.covariance = Some(RinggridCovariance::new());
        let err = detect(&cfg, &image::GrayImage::new(8, 8)).unwrap_err();
        assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        assert!(format!("{err}").contains("photometric"), "{err}");
    }

    // ── The other lattice × coding combinations ─────────────────────────────

    /// A frontal render of the board `cfg` describes at `dpi`, blurred by a
    /// Gaussian of `blur_px` (0 = sharp), with its scale in pixels per metre.
    fn render(cfg: &RinggridConfig, dpi: f32, blur_px: f32) -> (image::GrayImage, f64) {
        let options = TargetRenderOptions {
            png_dpi: dpi,
            ..TargetRenderOptions::default()
        };
        let gray = cfg
            .board_layout()
            .unwrap()
            .render_target_png(&options)
            .expect("render ring-grid PNG");
        let gray = if blur_px > 0.0 {
            image::imageops::blur(&gray, blur_px)
        } else {
            gray
        };
        (gray, f64::from(dpi) / 0.0254)
    }

    /// Where the render of `cfg` (`width_px` wide, `px_per_m`) puts the board
    /// point `xy_m`, in the pixels of a window cropped at `crop`. The render
    /// centres the board's marker extent on a square page and samples pixel
    /// `i` at `i` (not `i + 0.5`), so this is exact up to the page's rounding
    /// to whole pixels.
    fn rendered_px(
        cfg: &RinggridConfig,
        width_px: u32,
        px_per_m: f64,
        crop: [u32; 2],
        xy_m: [f64; 2],
    ) -> [f64; 2] {
        let (min, max) = cfg.board_layout().unwrap().marker_bounds_mm().unwrap();
        std::array::from_fn(|axis| {
            let centre_m = 0.5e-3 * f64::from(min[axis] + max[axis]);
            0.5 * f64::from(width_px) + (xy_m[axis] - centre_m) * px_per_m - f64::from(crop[axis])
        })
    }

    /// Check `features`, detected on the render of `cfg` (`width_px` wide,
    /// `px_per_m`, cropped at `crop`), against the board: there are at least
    /// `min_features`, every target point is a distinct cell of the layout,
    /// every centre is within a quarter pitch of where the render drew that
    /// cell (a view labelled up to a lattice symmetry, or shifted by a cell,
    /// is off by a pitch), and the centres scatter about the drawn ones by
    /// less than `rms_px`.
    fn assert_board_frame(
        cfg: &RinggridConfig,
        features: &[Feature],
        (width_px, px_per_m, crop): (u32, f64, [u32; 2]),
        min_features: usize,
        rms_px: f64,
    ) {
        assert!(
            features.len() >= min_features,
            "expected >= {min_features} markers, got {}",
            features.len()
        );
        let layout = cfg.board_layout().unwrap();
        let mut cells = std::collections::BTreeSet::new();
        let (mut worst, mut sum_sq): (f64, f64) = (0.0, 0.0);
        for f in features {
            assert_eq!(f.world_xyz[2], 0.0, "target is planar");
            let cell = layout
                .cells()
                .iter()
                .position(|c| {
                    (f64::from(c.xy_mm[0]) - f.world_xyz[0] * 1e3).abs() < 1e-3
                        && (f64::from(c.xy_mm[1]) - f.world_xyz[1] * 1e3).abs() < 1e-3
                })
                .unwrap_or_else(|| panic!("{:?} is not a cell of the board", f.world_xyz));
            assert!(cells.insert(cell), "cell {cell} reported twice");
            let want = rendered_px(
                cfg,
                width_px,
                px_per_m,
                crop,
                [f.world_xyz[0], f.world_xyz[1]],
            );
            let err = (f.image_xy[0] - want[0]).hypot(f.image_xy[1] - want[1]);
            worst = worst.max(err);
            sum_sq += err * err;
        }
        let quarter_pitch_px = 0.25 * cfg.pitch_m * px_per_m;
        assert!(
            worst < quarter_pitch_px,
            "a centre is {worst} px from its rendered position: mislabelled"
        );
        let rms = (sum_sq / features.len() as f64).sqrt();
        assert!(
            rms < rms_px,
            "centres scatter {rms} px about the drawn ones"
        );
    }

    fn config_with(
        lattice: RinggridLattice,
        coding: RinggridCoding,
        (pitch_m, rows, cols): (f64, u32, u32),
        (outer_m, inner_m): (f64, f64),
    ) -> RinggridConfig {
        let mut cfg = RinggridConfig::new(pitch_m, rows, cols, outer_m, inner_m, RING_WIDTH_M);
        cfg.lattice = lattice;
        cfg.coding = coding;
        cfg
    }

    const DOTS: RinggridCoding = RinggridCoding::Plain { origin_dots: true };
    const MARKER: (f64, f64) = (OUTER_M, INNER_M);
    /// The renders below are at 100 dpi with a 1 px blur: markers ~47 px
    /// across, the size range adaptive detection is tuned for, and edges as
    /// soft as a focused lens leaves them.
    const DPI: f32 = 100.0;
    /// Bound on the RMS distance of the centres from the drawn ones. Ellipse
    /// centres on these renders scatter ~0.5 px (see
    /// `photometric_centres_match_or_beat_the_default`), with the odd marker
    /// ~2 px off; the distance also includes the ~0.2 px every centre is
    /// shifted by the page's rounding to whole pixels.
    const RMS_PX: f64 = 0.75;

    /// The blur of the renders the photometric tests detect on, px: the fit
    /// declines markers much sharper than this (it models a blurred
    /// marker).
    const PHOTOMETRIC_BLUR_PX: f32 = 2.0;

    /// Detect on the standard render of `cfg` and check it against the board.
    fn detect_and_check(cfg: &RinggridConfig, min_features: usize) {
        let (img, px_per_m) = render(cfg, DPI, 1.0);
        let features = detect(cfg, &img).unwrap();
        let frame = (img.width(), px_per_m, [0, 0]);
        assert_board_frame(cfg, &features, frame, min_features, RMS_PX);
    }

    #[test]
    fn coded_hex_centres_match_the_board() {
        let cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        detect_and_check(&cfg, 21);
    }

    #[test]
    fn coded_rect_centres_match_the_board() {
        let geometry = (PITCH_M, 4, 5);
        let cfg = config_with(
            RinggridLattice::Rect,
            RinggridCoding::Coded,
            geometry,
            MARKER,
        );
        let layout = cfg.board_layout().unwrap();
        assert_eq!(layout.n_cells(), 20, "4 rows of 5 columns");
        assert!(layout.is_coded());
        detect_and_check(&cfg, 18);
    }

    #[test]
    fn plain_rect_with_origin_dots_centres_match_the_board() {
        let cfg = config_with(RinggridLattice::Rect, DOTS, (PITCH_M, 6, 7), MARKER);
        let layout = cfg.board_layout().unwrap();
        assert_eq!(layout.n_cells(), 42, "6 rows of 7 columns");
        assert!(!layout.is_coded());
        assert_eq!(layout.fiducial_dots_mm().len(), 3, "an origin-dot triad");
        detect_and_check(&cfg, 40);
    }

    #[test]
    fn plain_hex_with_origin_dots_centres_match_the_board() {
        let cfg = config_with(RinggridLattice::Hex, DOTS, (PITCH_M, 5, 5), MARKER);
        let layout = cfg.board_layout().unwrap();
        assert_eq!(layout.n_cells(), 23);
        assert!(!layout.is_coded());
        assert_eq!(layout.fiducial_dots_mm().len(), 3, "an origin-dot triad");
        detect_and_check(&cfg, 21);
    }

    /// A frontal 300 dpi render of a `rows × cols` plain rect board at 2 mm
    /// pitch with 0.8 / 0.4 mm rings (~19 px per marker), and the window of
    /// `w × h` pitches whose `(0.4, 0.6)` point is the origin dots' centroid:
    /// the dots in view, off its centre. Returns the config, the window, and
    /// its frame for [`assert_board_frame`].
    fn plain_rect_window(
        (rows, cols): (u32, u32),
        (w, h): (f64, f64),
    ) -> (RinggridConfig, image::GrayImage, (u32, f64, [u32; 2])) {
        let cfg = config_with(
            RinggridLattice::Rect,
            DOTS,
            (0.002, rows, cols),
            (0.0008, 0.0004),
        );
        let (full, px_per_m) = render(&cfg, 300.0, 0.0);
        let layout = cfg.board_layout().unwrap();
        let dots = layout.fiducial_dots_mm();
        let dots_m: [f64; 2] = std::array::from_fn(|axis| {
            dots.iter().map(|d| f64::from(d[axis])).sum::<f64>() / 3.0 * 1e-3
        });
        let dots_px = rendered_px(&cfg, full.width(), px_per_m, [0, 0], dots_m);
        let (w, h) = (w * cfg.pitch_m * px_per_m, h * cfg.pitch_m * px_per_m);
        let crop = [(dots_px[0] - 0.4 * w) as u32, (dots_px[1] - 0.6 * h) as u32];
        let window = image::imageops::crop_imm(&full, crop[0], crop[1], w as u32, h as u32);
        (cfg, window.to_image(), (full.width(), px_per_m, crop))
    }

    /// Only a window around the origin dots is in view: the view is still
    /// labelled in the board frame.
    #[test]
    fn plain_rect_partial_view_keeps_absolute_board_coordinates() {
        let (cfg, window, frame) = plain_rect_window((18, 16), (13.0, 11.0));
        let features = detect(&cfg, &window).unwrap();
        // 13 × 11 pitches hold 12 × 10 whole markers or more, of 288.
        assert_board_frame(&cfg, &features, frame, 100, RMS_PX);
        assert!(features.len() < 160, "a partial view: {}", features.len());
    }

    /// A view is anchored by the origin dots, not by how much of the board
    /// it shows: a 14 × 11 window around the dots of a 58 × 58 board (3364
    /// markers) is labelled in the board frame.
    #[test]
    fn plain_rect_small_window_of_a_large_board_gets_absolute_coordinates() {
        let (cfg, window, frame) = plain_rect_window((58, 58), (14.0, 11.0));
        let features = detect(&cfg, &window).unwrap();
        // 14 × 11 pitches hold 13 × 10 whole markers or more.
        assert_board_frame(&cfg, &features, frame, 100, RMS_PX);
        assert!(features.len() < 180, "a partial view: {}", features.len());
    }

    /// Without the origin dots in view a plain board has no board frame: the
    /// view yields no features rather than mislabelled ones.
    #[test]
    fn plain_rect_view_without_the_origin_dots_yields_nothing() {
        let cfg = config_with(
            RinggridLattice::Rect,
            DOTS,
            (0.002, 18, 16),
            (0.0008, 0.0004),
        );
        let (full, px_per_m) = render(&cfg, 300.0, 0.0);
        let side = (6.0 * cfg.pitch_m * px_per_m) as u32;
        let corner = image::imageops::crop_imm(&full, 0, 0, side, side);
        assert!(detect(&cfg, &corner.to_image()).unwrap().is_empty());
    }

    /// Photometric centres work on plain markers: every returned marker was
    /// refined, labelled in the board frame, and closer to its drawn centre
    /// than the ellipse centres are.
    #[test]
    fn plain_board_with_photometric_centres() {
        let mut cfg = config_with(RinggridLattice::Rect, DOTS, (PITCH_M, 6, 7), MARKER);
        // The photometric fit models a blurred marker; see
        // `photometric_centres_match_or_beat_the_default`.
        let (img, px_per_m) = render(&cfg, DPI, PHOTOMETRIC_BLUR_PX);
        let base = detect(&cfg, &img).unwrap();
        cfg.center_method = RinggridCenterMethod::Photometric;
        let photo = detect(&cfg, &img).unwrap();
        // Of the 42 markers, the render's left and right columns touch the
        // image border, where most fall below the detector's confidence
        // floor, and the fit declines a few more.
        let frame = (img.width(), px_per_m, [0, 0]);
        assert_board_frame(&cfg, &photo, frame, 27, RMS_PX);
        let (rb, rp) = (affine_fit(&base).1, affine_fit(&photo).1);
        assert!(rp < 0.5 * rb, "photometric {rp} px vs default {rb} px");
    }

    // ── Detail ───────────────────────────────────────────────────────────────

    /// On every lattice × coding × centre method: the detail's features are
    /// `detect`'s, one ring per feature with its label, the origin dots of a
    /// plain board where the render drew them, and a JSON round trip.
    #[test]
    fn detail_matches_detect_on_every_variant() {
        let variants = [
            (RinggridLattice::Hex, RinggridCoding::Coded, (PITCH_M, 5, 5)),
            (
                RinggridLattice::Rect,
                RinggridCoding::Coded,
                (PITCH_M, 4, 5),
            ),
            (RinggridLattice::Hex, DOTS, (PITCH_M, 5, 5)),
            (RinggridLattice::Rect, DOTS, (PITCH_M, 6, 7)),
        ];
        for (lattice, coding, geometry) in variants {
            for method in [
                RinggridCenterMethod::Ellipse,
                RinggridCenterMethod::Photometric,
            ] {
                let mut cfg = config_with(lattice, coding, geometry, MARKER);
                cfg.center_method = method;
                let blur = if method == RinggridCenterMethod::Photometric {
                    PHOTOMETRIC_BLUR_PX
                } else {
                    1.0
                };
                let (img, px_per_m) = render(&cfg, DPI, blur);
                let detail = detect_detailed(&cfg, &img).unwrap();
                let label = format!("{lattice:?} {coding:?} {method:?}");
                assert_eq!(detail.features, detect(&cfg, &img).unwrap(), "{label}");
                assert_eq!(detail.outcome, crate::DetectionOutcome::Detected, "{label}");
                let TargetDetail::Ringgrid(rings) = &detail.target else {
                    panic!("{label}: a ring-grid detail");
                };
                assert_eq!(rings.rings.len(), detail.features.len(), "{label}");
                assert!(rings.anchored, "{label}");
                let coded = coding == RinggridCoding::Coded;
                for ring in &rings.rings {
                    assert_eq!(ring.id.is_some(), coded, "{label}");
                    assert!(ring.grid.is_some() && ring.outer.is_some(), "{label}");
                    assert!((0.0..=1.0).contains(&ring.confidence), "{label}");
                    if method == RinggridCenterMethod::Photometric {
                        assert_eq!(ring.center, RingCenter::Photometric, "{label}");
                        assert!(ring.center_cov_px.is_some(), "{label}");
                    } else {
                        assert_eq!(ring.center, RingCenter::Projective, "{label}");
                    }
                }
                // Photometric fall-backs are rejected with their reason; with
                // ellipse centres nothing is.
                for r in &detail.rejected {
                    assert!(
                        method == RinggridCenterMethod::Photometric
                            && matches!(r.reason, PointRejection::UncorrectedCenter { .. }),
                        "{label}: {r:?}"
                    );
                }
                let layout = cfg.board_layout().unwrap();
                assert_eq!(
                    rings.origin_dots_px.len(),
                    layout.fiducial_dots_mm().len(),
                    "{label}"
                );
                for (dot_px, dot_mm) in rings.origin_dots_px.iter().zip(layout.fiducial_dots_mm()) {
                    let xy_m = [f64::from(dot_mm[0]) * 1e-3, f64::from(dot_mm[1]) * 1e-3];
                    let want = rendered_px(&cfg, img.width(), px_per_m, [0, 0], xy_m);
                    let err = (dot_px[0] - want[0]).hypot(dot_px[1] - want[1]);
                    assert!(err < 1.0, "{label}: an origin dot {err} px off");
                }
                let json = serde_json::to_string(&detail).unwrap();
                assert_eq!(
                    serde_json::from_str::<DetectionDetail>(&json).unwrap(),
                    detail
                );
            }
        }
    }

    /// A plain view without its origin dots: markers found, none placed on
    /// the board, each listed as unanchored.
    #[test]
    fn an_unanchored_view_is_filtered_with_its_markers_listed() {
        let cfg = config_with(
            RinggridLattice::Rect,
            DOTS,
            (0.002, 18, 16),
            (0.0008, 0.0004),
        );
        let (full, px_per_m) = render(&cfg, 300.0, 0.0);
        let side = (6.0 * cfg.pitch_m * px_per_m) as u32;
        let corner = image::imageops::crop_imm(&full, 0, 0, side, side).to_image();
        let detail = detect_detailed(&cfg, &corner).unwrap();
        assert!(detail.features.is_empty());
        assert_eq!(detail.outcome, crate::DetectionOutcome::Filtered);
        assert!(!detail.rejected.is_empty());
        for r in &detail.rejected {
            assert!(
                matches!(r.reason, PointRejection::Unanchored { .. }),
                "{r:?}"
            );
            assert_eq!(r.world_xyz, None);
        }
        let TargetDetail::Ringgrid(rings) = &detail.target else {
            unreachable!()
        };
        assert!(!rings.anchored && rings.origin_dots_px.is_empty());
    }

    #[test]
    fn a_blank_image_is_not_found() {
        let cfg: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        let detail = detect_detailed(&cfg, &image::GrayImage::new(64, 64)).unwrap();
        assert!(
            matches!(detail.outcome, crate::DetectionOutcome::NotFound { .. }),
            "{:?}",
            detail.outcome
        );
    }

    #[test]
    fn plain_board_without_origin_dots_is_rejected_before_detection() {
        let no_dots = RinggridCoding::Plain { origin_dots: false };
        let cfg = config_with(RinggridLattice::Rect, no_dots, (PITCH_M, 6, 7), MARKER);
        let err = detect(&cfg, &image::GrayImage::new(64, 64)).unwrap_err();
        assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        assert!(format!("{err}").contains("without origin dots"), "{err}");
    }

    /// Plain markers have no code band, so their ring width is neither
    /// needed nor checked.
    #[test]
    fn plain_board_ignores_the_ring_width() {
        let mut cfg = config_with(RinggridLattice::Hex, DOTS, (PITCH_M, 5, 5), MARKER);
        cfg.marker_ring_width_m = 0.0;
        assert!(cfg.board_layout().is_ok());
        cfg.coding = RinggridCoding::Coded;
        assert!(cfg.board_layout().is_err(), "a coded board needs it");
    }

    #[test]
    fn lattice_and_coding_json() {
        // A config without the keys is the coded hex board, and writes none.
        let old: RinggridConfig = serde_json::from_value(board_config()).unwrap();
        assert_eq!(old.lattice, RinggridLattice::Hex);
        assert_eq!(old.coding, RinggridCoding::Coded);
        assert_eq!(serde_json::to_value(old).unwrap(), board_config());

        let plain = json!({
            "pitch_m": 0.002,
            "rows": 58,
            "long_row_cols": 58,
            "marker_outer_radius_m": 0.0008,
            "marker_inner_radius_m": 0.0004,
            "lattice": "rect",
            "coding": {"plain": {"origin_dots": true}},
        });
        let cfg: RinggridConfig = serde_json::from_value(plain).unwrap();
        assert_eq!(cfg.lattice, RinggridLattice::Rect);
        assert_eq!(cfg.coding, DOTS);
        assert_eq!(cfg.marker_ring_width_m, 0.0, "plain boards may omit it");
        let back: RinggridConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(cfg, back);

        // The dots default to on; the defaults are spelled "coded" and "hex".
        let coding: RinggridCoding = serde_json::from_value(json!({"plain": {}})).unwrap();
        assert_eq!(coding, DOTS);
        let coding: RinggridCoding = serde_json::from_value(json!("coded")).unwrap();
        assert_eq!(coding, RinggridCoding::Coded);
        let lattice: RinggridLattice = serde_json::from_value(json!("hex")).unwrap();
        assert_eq!(lattice, RinggridLattice::Hex);
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn center_method_changes_the_cache_key() {
        let base = RinggridConfig {
            pitch_m: 0.02,
            rows: 5,
            long_row_cols: 5,
            marker_outer_radius_m: 0.006,
            marker_inner_radius_m: 0.003,
            marker_ring_width_m: 0.001,
            center_method: RinggridCenterMethod::Ellipse,
            lattice: RinggridLattice::Hex,
            coding: RinggridCoding::Coded,
            min_confidence: None,
            covariance: None,
        };
        let photometric = RinggridConfig {
            center_method: RinggridCenterMethod::Photometric,
            ..base
        };
        assert_ne!(key(base), key(photometric));
    }

    fn base() -> RinggridConfig {
        RinggridConfig::new(0.02, 5, 5, 0.006, 0.003, 0.001)
    }

    fn key(c: RinggridConfig) -> crate::CacheKey {
        crate::CacheKey::for_detection(b"img", &crate::DetectorConfig::Ringgrid(c), None)
    }

    /// The key hashes the config's JSON. A coded hex board writes exactly
    /// the keys it always had, so its cached detections stay valid.
    #[test]
    fn coded_hex_cache_key_is_unchanged() {
        assert_eq!(
            serde_json::to_string(&crate::DetectorConfig::Ringgrid(base())).unwrap(),
            r#"{"detector":"ringgrid","pitch_m":0.02,"rows":5,"long_row_cols":5,"marker_outer_radius_m":0.006,"marker_inner_radius_m":0.003,"marker_ring_width_m":0.001}"#
        );
    }

    /// Leaving the floor out keeps the config's JSON, and so its cache key;
    /// setting it changes the key and round-trips.
    #[test]
    fn min_confidence_is_optional_in_json_and_the_cache_key() {
        let json = serde_json::to_string(&base()).unwrap();
        assert!(!json.contains("min_confidence"), "{json}");
        let floored = RinggridConfig {
            min_confidence: Some(0.17),
            ..base()
        };
        assert_ne!(key(base()), key(floored));
        let back: RinggridConfig =
            serde_json::from_str(&serde_json::to_string(&floored).unwrap()).unwrap();
        assert_eq!(back, floored);
    }

    /// Leaving the covariance out keeps the config's JSON, and so its cache
    /// key; asking for it writes `"covariance":{}`, changes the key and
    /// round-trips.
    #[test]
    fn covariance_is_optional_in_json_and_the_cache_key() {
        let photometric = RinggridConfig {
            center_method: RinggridCenterMethod::Photometric,
            ..base()
        };
        let json = serde_json::to_string(&photometric).unwrap();
        assert!(!json.contains("covariance"), "{json}");
        let weighted = RinggridConfig {
            covariance: Some(RinggridCovariance::new()),
            ..photometric
        };
        let json = serde_json::to_string(&weighted).unwrap();
        assert!(json.contains(r#""covariance":{}"#), "{json}");
        assert_ne!(key(photometric), key(weighted));
        let back: RinggridConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, weighted);
        // An unknown option inside it is refused.
        let bad = json.replace(r#""covariance":{}"#, r#""covariance":{"floor":1}"#);
        assert!(serde_json::from_str::<RinggridConfig>(&bad).is_err());
    }

    #[test]
    fn lattice_and_coding_change_the_cache_key() {
        let rect = RinggridConfig {
            lattice: RinggridLattice::Rect,
            ..base()
        };
        let plain = RinggridConfig {
            coding: RinggridCoding::Plain { origin_dots: true },
            ..base()
        };
        let plain_rect = RinggridConfig {
            coding: plain.coding,
            ..rect
        };
        let keys = [key(base()), key(rect), key(plain), key(plain_rect)];
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
