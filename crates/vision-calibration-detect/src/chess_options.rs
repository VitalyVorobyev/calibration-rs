//! Shared ChESS corner-stage options for chessboard-like detectors.
//!
//! The corner detector's `strategy` (ChESS or Radon), the `refiner` that
//! places each corner it finds, and two thresholds at two different stages
//! of the same pipeline:
//!
//! 1. `threshold_value` gates the **corner detector** — which response peaks
//!    become corners at all.
//! 2. `min_corner_strength` gates the **grid builder** — which of those
//!    corners are strong enough to be trusted as lattice nodes.
//!
//! All of them default to `calib-targets`' tuned values and only need
//! overriding for inputs at the edges of what those values were tuned for.

use calib_targets::chessboard::ChessboardParams;
use calib_targets::core::{DetectorConfig, PositionCovariance};
use calib_targets::detect::{ImageRefiner, default_chess_config};
#[allow(deprecated, reason = "a deprecated corner option still runs")]
use calib_targets::detect::{NoiseLevel, Uncertainty};
use chess_corners::{DetectionStrategy, OnRefinerReject, SaddlePointConfig};
use std::ops::RangeInclusive;

use serde::{Deserialize, Serialize};

use crate::DetectError;

#[cfg(feature = "schemars")]
use schemars::JsonSchema;

/// The `chess-corners` corner detector a chessboard-like detector runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CornerStrategy {
    /// The ChESS response ([`default_chess_config`]). Fast; the default.
    #[default]
    Chess,
    /// Deprecated: removed in the next major release, as `chess-corners`
    /// removes its Radon detector. The whole-image Radon response
    /// (`DetectorConfig::radon`). Several times slower than ChESS. On sharp,
    /// finely sampled boards (e.g. rendered ones) it is less biased at a
    /// corner's sub-pixel position than ChESS's centre of mass, but more
    /// than the saddle point.
    ///
    /// Use the ChESS strategy with the saddle point instead. That is the
    /// default for a chessboard and a PuzzleBoard; for a ChArUco board set
    /// [`CornerRefiner::SaddlePoint`], and
    /// [`upscale_2x`](ChessCornersConfig::upscale_2x) when its squares are
    /// about 35 px or smaller. One case has no equal replacement: on plain
    /// ChArUco boards with squares of about 10 to 16 px in slightly blurred
    /// images, Radon finds more corners. There, take images with more pixels
    /// per square or with better focus.
    #[deprecated(
        since = "1.10.0",
        note = "use `Chess` with `CornerRefiner::SaddlePoint`, and `upscale_2x` for a ChArUco \
                board with squares of about 35 px and less"
    )]
    Radon,
}

/// ChESS corner extractor overrides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct ChessCornersConfig {
    /// Corner detector. `None` keeps ChESS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy: Option<CornerStrategy>,

    /// Acceptance threshold on the corner response. `None` keeps the
    /// strategy's default.
    ///
    /// Its meaning depends on the strategy, as in `chess-corners`:
    /// - ChESS: an absolute floor on the raw response; a corner is kept when
    ///   its response exceeds it. The default is [`default_chess_config`]'s
    ///   noise-floor cutoff (`15.0`).
    /// - Radon: a fraction in `(0, 1]` of the frame's maximum response,
    ///   because the Radon score has no portable absolute scale. The default
    ///   is `chess-corners`' (`0.28`).
    ///
    /// The response is that of the image the corner finder runs on: the
    /// PuzzleBoard detector, and a ChArUco detector with
    /// [`upscale_2x`](Self::upscale_2x), run ChESS on the image upscaled
    /// 2×, whose responses are not those of the input image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold_value: Option<f32>,

    /// Minimum corner strength for a detected corner to enter the grid
    /// builder. `None` keeps the detector default (`33.0`).
    ///
    /// The floor is on the strategy's response scale, of the image the
    /// corner finder runs on (for PuzzleBoard under ChESS, and with
    /// [`upscale_2x`](Self::upscale_2x), the image upscaled 2×). Radon's
    /// scores are orders of magnitude larger than ChESS's, so the default
    /// never binds under Radon.
    ///
    /// The default drops weakly-firing corners — defocused board edges and
    /// marker-bit saddles fire at ≈15–30 against a sharp board's ≈90+ — which
    /// are grid-consistent but low-confidence, and pollute the fit. That is
    /// the right trade whenever corners are plentiful.
    ///
    /// Set `0.0` to disable the filter when they are not. On small or soft
    /// image tiles the floor can remove a third of the board, and the
    /// resulting sparse, unevenly-covered view conditions far worse than the
    /// weak corners did — the loss shows up as a diverged camera, not as a
    /// slightly worse residual.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_corner_strength: Option<f32>,

    /// Deprecated: removed in the next major release, as `chess-corners`
    /// removes its corner covariance. Leave it out; see
    /// [`CornerCovariance`] for the reason.
    ///
    /// Report a position covariance for every corner
    /// ([`Feature::cov_px`](crate::Feature::cov_px)). `None` (the default)
    /// reports none and leaves detection untouched. Honoured by the
    /// chessboard and ChArUco detectors.
    #[deprecated(
        since = "1.10.0",
        note = "leave it out: every corner then counts alike, and a calibration estimates the \
                noise from its residuals"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<CornerCovariance>,

    /// How each corner the strategy finds is placed to sub-pixel accuracy.
    /// `None` (the default) is, for a chessboard or a PuzzleBoard under the
    /// ChESS strategy,
    /// the saddle point at its default tuning
    /// ([`CornerRefiner::SaddlePoint`]); otherwise the strategy's own
    /// localizer: ChESS's centre of mass of its response, Radon's peak fit
    /// of its response. [`CornerRefiner::CenterOfMass`] names ChESS's own
    /// localizer explicitly. Honoured by the chessboard, ChArUco and
    /// PuzzleBoard detectors; see [`CornerRefiner`] for the choices and how
    /// they combine with the strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refiner: Option<CornerRefiner>,

    /// Find the corners of a ChArUco board on a copy of the image upscaled
    /// 2× (bilinear). `false` (the default) finds them on the image as
    /// given.
    ///
    /// For boards with small squares (about 35 px and less): there the
    /// corner response of neighbouring corners and marker edges runs
    /// together at the image's own resolution, and the grid builder can lose
    /// part of the board or all of it. On larger or softer squares it can lose
    /// corners instead, and it costs time (the copy has four times the
    /// pixels).
    ///
    /// Only the corner finder sees the copy: markers are read, and the
    /// detector's own re-detection of corners it rejects runs, on the image
    /// as given. Corner positions, and the pixel quantities of
    /// [`refiner`](Self::refiner), stay in pixels of the image as given; the
    /// response thresholds act on the copy's responses.
    ///
    /// ChArUco detector and ChESS strategy only. An error for a chessboard,
    /// for a PuzzleBoard (whose ChESS corner finder always runs on such a
    /// copy), under the Radon strategy (which supersamples the image 2×
    /// itself), and together with [`covariance`](Self::covariance):
    /// neighbouring pixels of the copy share their noise, which the
    /// covariance does not model.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub upscale_2x: bool,
}

impl ChessCornersConfig {
    /// Construct empty ChESS overrides (built-in detector defaults).
    pub fn new() -> Self {
        Self::default()
    }
}

/// How the corners a strategy finds are placed to sub-pixel accuracy
/// ([`ChessCornersConfig::refiner`]).
///
/// In JSON: `{"saddle_point": {}}`, `{"radon_locator": {}}` or
/// `{"center_of_mass": {}}`, each with its optional parameters inside (the
/// spelling of `chess-corners`' own image refiner). A bare `"saddle_point"`
/// is refused with an error that names the `{"saddle_point": {}}` spelling.
///
/// Every pixel quantity is in pixels of the input image, also where a
/// detector runs its corner finder on an upscaled copy (PuzzleBoard under
/// ChESS, ChArUco with [`ChessCornersConfig::upscale_2x`]), which scales
/// them itself.
///
/// Measured on rendered boards with exact ground truth, both are more
/// accurate than ChESS's own localizer, the saddle point most of all on a
/// plain chessboard. Rendered images are not evidence about a real camera's:
/// measure on your own images before relying on either.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CornerRefiner {
    /// `chess-corners`' saddle-point image refiner: a quadratic surface
    /// fitted to the image patch around each corner, re-centred until the
    /// fitted saddle sits at the patch centre. It works with either
    /// strategy, and it never removes a corner the strategy alone reports:
    /// under ChESS a corner it rejects or does not converge on keeps its
    /// centre-of-mass position (and, with `covariance`, that localizer's
    /// covariance); under Radon it keeps its peak-fit position. A corner it
    /// refines carries the saddle fit's covariance.
    ///
    /// On ChArUco boards the detector's own re-detection of corners it
    /// rejects runs the same refiner. Marker edges and dots next to a corner
    /// can disturb the fit, which can misplace a few corners of a turned
    /// ChArUco board.
    SaddlePoint(SaddlePointRefiner),
    /// Deprecated: removed in the next major release with
    /// [`CornerStrategy::Radon`], which says what to use instead.
    ///
    /// ChESS located by Radon: the ChESS strategy finds the corners, with
    /// its absolute response floor and strengths (which the grid builders'
    /// [`min_corner_strength`](ChessCornersConfig::min_corner_strength) is
    /// tuned on), and each is then moved to the nearest corner of a
    /// whole-image Radon detection within
    /// [`max_distance_px`](RadonLocator::max_distance_px). A Radon corner
    /// places one corner only, the nearest of those it is nearest to. What
    /// happens to a corner left without one is
    /// [`on_unmatched`](RadonLocator::on_unmatched): by default it is
    /// dropped, and reported in the detection detail. A located corner keeps
    /// the ChESS corner's grid directions and strength, and takes the Radon
    /// corner's position (and its covariance, with `covariance`).
    ///
    /// This gives Radon's sub-pixel positions without Radon's frame-relative
    /// response floor, which on ChArUco and PuzzleBoard targets lets marker
    /// edges and dots into the corner cloud and can lose the board. The
    /// strategy must be ChESS (a Radon strategy's corners are already
    /// Radon's). It costs a Radon detection of the whole image on top of the
    /// ChESS one: several times the corner stage's time. The corners a
    /// ChArUco detector re-detects itself keep ChESS's position.
    #[deprecated(
        since = "1.10.0",
        note = "use `SaddlePoint`, and `upscale_2x` for a ChArUco board with squares of about \
                35 px and less"
    )]
    RadonLocator(RadonLocator),
    /// ChESS's own localizer, the centre of mass of its response, with no
    /// image refiner: what a ChArUco detector does without a refiner, and
    /// what the chessboard and PuzzleBoard detectors did by default before
    /// the saddle point. The strategy must be ChESS.
    CenterOfMass(CenterOfMassRefiner),
}

/// [`CornerRefiner::CenterOfMass`]'s settings: none today
/// (`{"center_of_mass": {}}`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CenterOfMassRefiner {}

impl CenterOfMassRefiner {
    /// ChESS's centre of mass.
    pub fn new() -> Self {
        Self::default()
    }
}

impl<'de> Deserialize<'de> for CornerRefiner {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// The derived, externally tagged spelling.
        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum Tagged {
            SaddlePoint(SaddlePointRefiner),
            RadonLocator(RadonLocator),
            CenterOfMass(CenterOfMassRefiner),
        }
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = CornerRefiner;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(
                    r#"a corner refiner: {"saddle_point": {}}, {"radon_locator": {}} or {"center_of_mass": {}}"#,
                )
            }
            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Self::Value, E> {
                Err(E::custom(bare_refiner_message(name)))
            }
            #[allow(deprecated, reason = "a deprecated refiner is still read")]
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                Ok(
                    match Tagged::deserialize(serde::de::value::MapAccessDeserializer::new(map))? {
                        Tagged::SaddlePoint(s) => CornerRefiner::SaddlePoint(s),
                        Tagged::RadonLocator(r) => CornerRefiner::RadonLocator(r),
                        Tagged::CenterOfMass(c) => CornerRefiner::CenterOfMass(c),
                    },
                )
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

/// The error for a refiner spelled as a bare string.
fn bare_refiner_message(name: &str) -> String {
    match name {
        "saddle_point" | "radon_locator" | "center_of_mass" => format!(
            "refiner \"{name}\" takes its parameters in a table: write \
             {{\"{name}\": {{}}}} (TOML: refiner = {{ {name} = {{}} }})"
        ),
        _ => format!(
            "unknown refiner \"{name}\": expected {{\"saddle_point\": {{}}}}, \
             {{\"radon_locator\": {{}}}} or {{\"center_of_mass\": {{}}}} \
             (TOML: refiner = {{ saddle_point = {{}} }})"
        ),
    }
}

/// The saddle-point refiner's tuning ([`CornerRefiner::SaddlePoint`]), the
/// fields of `chess-corners`' `SaddlePointConfig`. Every field left out
/// keeps this crate's default (stated on each field, and the same as
/// `chess-corners`' today); the defaults suit most images.
///
/// The determinant thresholds are on the quadratic fitted to the 8-bit
/// gray levels, whose Hessian is in gray levels per pixel².
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct SaddlePointRefiner {
    /// Half-size of the fitted image patch, in pixels (the patch is
    /// `(2·radius + 1)²`); in `1..=16`. `None` keeps 2 (a 5×5 patch). On
    /// cells of about 4 px the default patch spans the neighbouring
    /// corners.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = 16)))]
    pub radius: Option<u32>,
    /// Deprecated: a constant, `1e-3`, from the next major release on. Leave
    /// it out.
    ///
    /// Margin on the determinant of the fitted quadratic's Hessian
    /// (finite and `>= 0`): a saddle is confirmed only when
    /// `det(H) < −det_margin`. `None` keeps `1e-3`. Raise it to demand a
    /// sharper saddle.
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
    /// pixels, in `[0, 16.5]` (and in effect at most `radius + 0.5`). A
    /// refinement that moves farther is rejected. `None` keeps 1.5.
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
    /// Smallest `|det(H)|` (finite and `>= 0`): a patch whose fitted surface
    /// is flatter is rejected. `None` keeps `1e-4`.
    #[deprecated(
        since = "1.10.0",
        note = "leave it out: a constant (0.0001) from the next major release on"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub min_abs_det: Option<f32>,
}

impl SaddlePointRefiner {
    /// [`radius`](Self::radius)'s default, pixels.
    pub const DEFAULT_RADIUS: u32 = 2;
    /// [`radius`](Self::radius)'s range, pixels.
    pub const RADIUS_RANGE: RangeInclusive<u32> = 1..=16;
    /// [`det_margin`](Self::det_margin)'s default.
    #[deprecated(since = "1.10.0", note = "removed with `det_margin`")]
    pub const DEFAULT_DET_MARGIN: f32 = 1e-3;
    /// [`max_offset`](Self::max_offset)'s default, pixels.
    #[deprecated(since = "1.10.0", note = "removed with `max_offset`")]
    pub const DEFAULT_MAX_OFFSET: f32 = 1.5;
    /// [`max_offset`](Self::max_offset)'s range, pixels: up to the largest
    /// radius plus half a pixel, the farthest a fit can move.
    #[deprecated(since = "1.10.0", note = "removed with `max_offset`")]
    pub const MAX_OFFSET_RANGE: RangeInclusive<f32> = 0.0..=16.5;
    /// [`min_abs_det`](Self::min_abs_det)'s default.
    #[deprecated(since = "1.10.0", note = "removed with `min_abs_det`")]
    pub const DEFAULT_MIN_ABS_DET: f32 = 1e-4;

    /// The saddle-point refiner with the default tuning.
    pub fn new() -> Self {
        Self::default()
    }
}

/// What the Radon locator does with a ChESS corner no Radon corner is left
/// for ([`RadonLocator::on_unmatched`]). Deprecated with
/// [`CornerRefiner::RadonLocator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum UnmatchedCorner {
    /// Drop it, and report it in the detection detail. The default, and it
    /// stays the default: every corner is then placed by one localizer, so
    /// the corners share one bias model.
    #[default]
    Drop,
    /// Keep it at its ChESS position (with ChESS's covariance, with
    /// `covariance`): no corner is lost, at the cost of two localizers'
    /// biases in one corner cloud.
    KeepChess,
}

/// The Radon locator's settings ([`CornerRefiner::RadonLocator`], with which
/// they are deprecated).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct RadonLocator {
    /// How far a Radon corner may lie from the ChESS corner it locates, in
    /// pixels of the input image, in `[0.05, 4.0]`. `None` keeps 1.0:
    /// ChESS's and Radon's positions of one corner differ by a few tenths
    /// of a pixel, and neighbouring corners lie a cell apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.05, max = 4.0)))]
    pub max_distance_px: Option<f32>,
    /// The Radon detection's response floor, a fraction in `(0, 1]` of the
    /// frame's strongest Radon response (as the Radon strategy's
    /// `threshold_value`). `None` keeps 0.05: Radon only locates corners
    /// ChESS found, and its own default floor (0.28) drops the corners of a
    /// dimly lit part of the board, which ChESS's absolute floor keeps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub threshold_value: Option<f32>,
    /// What happens to a ChESS corner left without a Radon corner. `None`
    /// keeps [`UnmatchedCorner::Drop`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_unmatched: Option<UnmatchedCorner>,
}

impl RadonLocator {
    /// [`max_distance_px`](Self::max_distance_px)'s default, pixels.
    pub const DEFAULT_MAX_DISTANCE_PX: f32 = 1.0;
    /// [`max_distance_px`](Self::max_distance_px)'s range, pixels.
    pub const MAX_DISTANCE_PX_RANGE: RangeInclusive<f32> = 0.05..=4.0;
    /// [`threshold_value`](Self::threshold_value)'s default.
    pub const DEFAULT_THRESHOLD_VALUE: f32 = 0.05;

    /// The Radon locator with its default distance, floor and policy.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Per-corner covariance options; see [`ChessCornersConfig::covariance`],
/// with which they are deprecated: removed in the next major release, as
/// `chess-corners` removes its corner covariance. On real images it does not
/// tell accurate corners from inaccurate ones. Leave it out: every corner
/// then counts alike, and a calibration estimates the noise from its
/// residuals. [`Feature::cov_px`](crate::Feature::cov_px) and the ring-grid
/// centre covariance stay.
///
/// The covariance is the image noise propagated through the corner
/// localizer plus the localizer's systematic-error model.
///
/// **A report, not a recommended weight.** Observations that carry it are
/// whitened by it, but on real chessboard and ChArUco images weighting a
/// calibration by it did not improve accuracy on held-out views, and on some
/// cameras it made it worse. Corners with a larger reported covariance even
/// tend to agree *better* with the calibrated geometry: the covariance ranks
/// real corners in the wrong order
/// ([chess-corners-rs issue 136](https://github.com/vitalyvorobyev/chess-corners-rs/issues/136)).
/// Leave it off for calibration. The ring-grid centre covariance is a
/// different estimate and is not affected.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CornerCovariance {
    /// The image noise the propagated covariance is expressed in. Defaults
    /// to [`ImageNoise::Estimate`].
    #[serde(default)]
    pub image_noise: ImageNoise,
}

impl CornerCovariance {
    /// Corner covariances expressed in the image noise `image_noise`.
    pub fn new(image_noise: ImageNoise) -> Self {
        Self { image_noise }
    }
}

/// The pixel-noise level behind a corner covariance. Deprecated with
/// [`CornerCovariance`].
///
/// In JSON: `"estimate"` or `{"stated": 2.0}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(extend("deprecated" = true)))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageNoise {
    /// Estimate the noise from each image. Unreliable on JPEG or demosaiced
    /// images, where a corner then reports no covariance.
    #[default]
    Estimate,
    /// The standard deviation of the image's pixel noise, in gray levels of
    /// the 8-bit image; finite and `>= 0`.
    Stated(f32),
}

/// A detector's corner stage with the default refiner: under the ChESS
/// strategy an absent refiner is the saddle point at its default tuning
/// (for the chessboard and PuzzleBoard detectors).
pub(crate) fn with_default_refiner(
    override_cfg: Option<ChessCornersConfig>,
) -> Option<ChessCornersConfig> {
    let mut cfg = override_cfg.unwrap_or_default();
    if cfg.refiner.is_none() && matches!(cfg.strategy, None | Some(CornerStrategy::Chess)) {
        cfg.refiner = Some(CornerRefiner::SaddlePoint(SaddlePointRefiner::new()));
    }
    Some(cfg)
}

/// The ChESS corner detector without a refiner: `calib-targets`' tuning, each
/// corner at the centre of mass of its response.
pub(crate) fn chess_config() -> DetectorConfig {
    at_center_of_mass(default_chess_config())
}

/// `config` without an image refiner, and with the centre of mass for the
/// corners that a refiner set later rejects. Stated here because a ChArUco
/// board's default localizer, and what a rejected corner does, are this
/// crate's: a `calib-targets` release that changes its own must not move
/// them.
fn at_center_of_mass(config: DetectorConfig) -> DetectorConfig {
    config
        .without_refiner()
        .with_chess(|chess| chess.on_refiner_reject = OnRefinerReject::KeepCenterOfMass)
}

/// Lower the corner-detector half of the override.
///
/// # Errors
///
/// [`DetectError::InvalidConfig`] for a setting out of its range, or one the
/// strategy does not take, before any detection.
#[allow(deprecated, reason = "a deprecated corner option still runs")]
pub(crate) fn chess_config_for_override(
    override_cfg: Option<ChessCornersConfig>,
) -> Result<DetectorConfig, DetectError> {
    let strategy = override_cfg.and_then(|cfg| cfg.strategy);
    let mut config = match strategy {
        None | Some(CornerStrategy::Chess) => chess_config(),
        Some(CornerStrategy::Radon) => radon_config(),
    };
    if let Some(threshold) = override_cfg.and_then(|cfg| cfg.threshold_value) {
        if !(threshold.is_finite() && threshold > 0.0) {
            return Err(DetectError::InvalidConfig(format!(
                "chess_corners.threshold_value must be finite and positive, got {threshold}"
            )));
        }
        if strategy == Some(CornerStrategy::Radon) && threshold > 1.0 {
            return Err(DetectError::InvalidConfig(format!(
                "chess_corners.threshold_value must be in (0, 1] under the radon strategy, \
                 got {threshold}"
            )));
        }
        config = config.with_threshold(threshold);
    }
    if let Some(strength) = override_cfg.and_then(|cfg| cfg.min_corner_strength)
        && !(strength.is_finite() && strength >= 0.0)
    {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.min_corner_strength must be finite and >= 0, got {strength}"
        )));
    }
    if let Some(covariance) = override_cfg.and_then(|cfg| cfg.covariance) {
        let noise = match covariance.image_noise {
            ImageNoise::Estimate => NoiseLevel::Estimate,
            ImageNoise::Stated(sigma) if sigma.is_finite() && sigma >= 0.0 => {
                NoiseLevel::Known(sigma)
            }
            ImageNoise::Stated(sigma) => {
                return Err(DetectError::InvalidConfig(format!(
                    "chess_corners.covariance.image_noise.stated must be finite and >= 0 \
                     (gray levels), got {sigma}"
                )));
            }
        };
        config.uncertainty = Uncertainty::Propagated { noise };
    }
    match override_cfg.and_then(|cfg| cfg.refiner) {
        None => {}
        Some(CornerRefiner::CenterOfMass(_)) => {
            if matches!(config.strategy, DetectionStrategy::Radon(_)) {
                return Err(DetectError::InvalidConfig(
                    "chess_corners.refiner.center_of_mass is the chess strategy's localizer; \
                     under strategy = \"radon\" leave the refiner out"
                        .to_string(),
                ));
            }
        }
        Some(CornerRefiner::SaddlePoint(saddle)) => {
            config = config.with_refiner(ImageRefiner::SaddlePoint(saddle_point_config(saddle)?));
        }
        Some(CornerRefiner::RadonLocator(radon)) => {
            // Checked here, so that every detector refuses it the same way;
            // the locator itself is `corner_pass`'s.
            radon_locator_settings(radon)?;
            if matches!(config.strategy, DetectionStrategy::Radon(_)) {
                return Err(DetectError::InvalidConfig(
                    "chess_corners.refiner.radon_locator locates the corners the chess strategy \
                     finds; under strategy = \"radon\" the corners are Radon's already"
                        .to_string(),
                ));
            }
        }
    }
    Ok(config)
}

/// `chess-corners`' saddle-point tuning for `refiner`, every field left out
/// at this crate's default.
#[allow(deprecated, reason = "a deprecated corner option still runs")]
fn saddle_point_config(refiner: SaddlePointRefiner) -> Result<SaddlePointConfig, DetectError> {
    let radius = refiner.radius.unwrap_or(SaddlePointRefiner::DEFAULT_RADIUS);
    if !SaddlePointRefiner::RADIUS_RANGE.contains(&radius) {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.saddle_point.radius must be in {}..={} (pixels), got {radius}",
            SaddlePointRefiner::RADIUS_RANGE.start(),
            SaddlePointRefiner::RADIUS_RANGE.end(),
        )));
    }
    let non_negative = |name: &str, value: Option<f32>, default: f32| match value {
        None => Ok(default),
        Some(v) if v.is_finite() && v >= 0.0 => Ok(v),
        Some(v) => Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.saddle_point.{name} must be finite and >= 0, got {v}"
        ))),
    };
    let max_offset = refiner
        .max_offset
        .unwrap_or(SaddlePointRefiner::DEFAULT_MAX_OFFSET);
    if !SaddlePointRefiner::MAX_OFFSET_RANGE.contains(&max_offset) {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.saddle_point.max_offset must be in [{}, {}] (pixels), \
             got {max_offset}",
            SaddlePointRefiner::MAX_OFFSET_RANGE.start(),
            SaddlePointRefiner::MAX_OFFSET_RANGE.end(),
        )));
    }
    let mut config = SaddlePointConfig::default();
    // In range, so the conversion cannot fail.
    config.radius = i32::try_from(radius).unwrap_or(i32::MAX);
    config.max_offset = max_offset;
    config.det_margin = non_negative(
        "det_margin",
        refiner.det_margin,
        SaddlePointRefiner::DEFAULT_DET_MARGIN,
    )?;
    config.min_abs_det = non_negative(
        "min_abs_det",
        refiner.min_abs_det,
        SaddlePointRefiner::DEFAULT_MIN_ABS_DET,
    )?;
    Ok(config)
}

/// `chess-corners`' whole-image Radon detector, each corner at the peak fit
/// of its response. Its preset places the corners with a saddle-point fit
/// since `chess-corners` 2.2; here that is
/// [`CornerRefiner::SaddlePoint`]'s to ask for.
#[allow(deprecated, reason = "a deprecated corner option still runs")]
pub(crate) fn radon_config() -> DetectorConfig {
    DetectorConfig::radon().without_refiner()
}

/// `config`'s saddle-point refiner rescaled for a corner finder that runs on
/// the image upscaled `factor` times, so that its pixel quantities stay in
/// pixels of the input image: the radius and the largest offset grow by
/// `factor`, and the determinant thresholds, on a Hessian in gray levels per
/// pixel², shrink by `factor⁴`. Any other refiner is left alone.
#[allow(deprecated, reason = "a deprecated corner option still runs")]
pub(crate) fn saddle_point_for_upscale(config: &mut DetectorConfig, factor: u32) {
    if let Some(ImageRefiner::SaddlePoint(saddle)) = &mut config.refiner {
        let f = factor as f32;
        saddle.radius = saddle.radius.saturating_mul(factor as i32);
        saddle.max_offset *= f;
        let f4 = f * f * f * f;
        saddle.det_margin /= f4;
        saddle.min_abs_det /= f4;
    }
}

/// Refuse [`ChessCornersConfig::upscale_2x`] for a detector that does not
/// take it: `why` names the target and the reason.
pub(crate) fn refuse_upscale(
    override_cfg: Option<ChessCornersConfig>,
    why: &str,
) -> Result<(), DetectError> {
    if override_cfg.is_some_and(|cfg| cfg.upscale_2x) {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.upscale_2x applies to a charuco board, not to {why}"
        )));
    }
    Ok(())
}

/// The Radon locator's `(max_distance_px, threshold_value, on_unmatched)`,
/// defaults filled in.
pub(crate) fn radon_locator_settings(
    locator: RadonLocator,
) -> Result<(f32, f32, UnmatchedCorner), DetectError> {
    let distance = locator
        .max_distance_px
        .unwrap_or(RadonLocator::DEFAULT_MAX_DISTANCE_PX);
    if !RadonLocator::MAX_DISTANCE_PX_RANGE.contains(&distance) {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.radon_locator.max_distance_px must be in [{}, {}] (pixels), \
             got {distance}",
            RadonLocator::MAX_DISTANCE_PX_RANGE.start(),
            RadonLocator::MAX_DISTANCE_PX_RANGE.end(),
        )));
    }
    let threshold = locator
        .threshold_value
        .unwrap_or(RadonLocator::DEFAULT_THRESHOLD_VALUE);
    if !(threshold.is_finite() && threshold > 0.0 && threshold <= 1.0) {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.radon_locator.threshold_value must be in (0, 1], \
             got {threshold}"
        )));
    }
    Ok((
        distance,
        threshold,
        locator.on_unmatched.unwrap_or_default(),
    ))
}

/// A corner's covariance as [`Feature::cov_px`](crate::Feature::cov_px):
/// `[xx, xy, yy]` in px², in the frame of the corner's position.
pub(crate) fn cov_px(c: PositionCovariance) -> [f64; 3] {
    [f64::from(c.xx), f64::from(c.xy), f64::from(c.yy)]
}

/// Lower the grid-builder half of the override, in place.
///
/// Takes `ChessboardParams` because that is where the floor lives for both
/// detectors that honour it — plain chessboard uses it directly, and ChArUco
/// reaches it through `CharucoParams::chessboard`.
pub(crate) fn apply_board_override(
    override_cfg: Option<ChessCornersConfig>,
    params: &mut ChessboardParams,
) -> Result<(), DetectError> {
    if let Some(strength) = override_cfg.and_then(|cfg| cfg.min_corner_strength) {
        if !(strength.is_finite() && strength >= 0.0) {
            return Err(DetectError::InvalidConfig(format!(
                "chess_corners.min_corner_strength must be finite and >= 0, got {strength}"
            )));
        }
        params.min_corner_strength = strength;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(deprecated, reason = "the deprecated corner options stay tested")]

    use super::*;

    fn lower(cfg: Option<ChessCornersConfig>) -> DetectorConfig {
        chess_config_for_override(cfg).unwrap()
    }

    #[test]
    fn threshold_override_applies() {
        let config = lower(Some(ChessCornersConfig {
            threshold_value: Some(30.0),
            ..ChessCornersConfig::default()
        }));
        assert_eq!(config.threshold, 30.0);
    }

    #[test]
    fn radon_strategy_selects_the_radon_detector() {
        let radon = lower(Some(ChessCornersConfig {
            strategy: Some(CornerStrategy::Radon),
            ..ChessCornersConfig::default()
        }));
        assert_eq!(radon, radon_config());
        assert!(matches!(radon.strategy, DetectionStrategy::Radon(_)));
        assert_eq!(radon.refiner, None, "Radon's own peak fit");

        // The threshold is still the caller's, read on Radon's relative scale.
        let tuned = lower(Some(ChessCornersConfig {
            strategy: Some(CornerStrategy::Radon),
            threshold_value: Some(0.1),
            ..ChessCornersConfig::default()
        }));
        assert_eq!(tuned, radon_config().with_threshold(0.1));

        let chess = lower(Some(ChessCornersConfig {
            strategy: Some(CornerStrategy::Chess),
            ..ChessCornersConfig::default()
        }));
        assert_eq!(chess, chess_config());
    }

    #[test]
    fn strategy_serializes_snake_case() {
        let cfg: ChessCornersConfig = serde_json::from_str(r#"{"strategy": "radon"}"#).unwrap();
        assert_eq!(cfg.strategy, Some(CornerStrategy::Radon));
        assert_eq!(
            serde_json::to_string(&cfg).unwrap(),
            r#"{"strategy":"radon"}"#
        );
    }

    #[test]
    fn min_corner_strength_override_applies() {
        let mut params = ChessboardParams::default();
        apply_board_override(
            Some(ChessCornersConfig {
                min_corner_strength: Some(0.0),
                ..ChessCornersConfig::default()
            }),
            &mut params,
        )
        .unwrap();
        assert_eq!(params.min_corner_strength, 0.0);
    }

    #[test]
    fn absent_override_keeps_detector_defaults() {
        assert_eq!(lower(None).threshold, default_chess_config().threshold);
        assert_eq!(
            lower(Some(ChessCornersConfig::default())).threshold,
            default_chess_config().threshold
        );

        let default_strength = ChessboardParams::default().min_corner_strength;
        for cfg in [None, Some(ChessCornersConfig::default())] {
            let mut params = ChessboardParams::default();
            apply_board_override(cfg, &mut params).unwrap();
            assert_eq!(params.min_corner_strength, default_strength);
        }
    }

    #[test]
    fn invalid_threshold_and_strength_overrides_are_rejected() {
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let err = chess_config_for_override(Some(ChessCornersConfig {
                threshold_value: Some(bad),
                ..ChessCornersConfig::default()
            }))
            .unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
        let radon_over = chess_config_for_override(Some(ChessCornersConfig {
            strategy: Some(CornerStrategy::Radon),
            threshold_value: Some(1.5),
            ..ChessCornersConfig::default()
        }))
        .unwrap_err();
        assert!(matches!(radon_over, DetectError::InvalidConfig(_)));

        let mut params = ChessboardParams::default();
        for bad in [-0.1, f32::NAN, f32::INFINITY] {
            let err = apply_board_override(
                Some(ChessCornersConfig {
                    min_corner_strength: Some(bad),
                    ..ChessCornersConfig::default()
                }),
                &mut params,
            )
            .unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
    }

    /// A corner the saddle point rejects or does not converge on keeps its
    /// centre-of-mass position: stated on the lowered config, so an
    /// upstream default cannot change it. Without a refiner the config is
    /// the default one.
    #[test]
    fn a_saddle_point_rejection_keeps_the_centre_of_mass() {
        let saddle = lower(Some(ChessCornersConfig {
            refiner: Some(CornerRefiner::SaddlePoint(SaddlePointRefiner::new())),
            ..ChessCornersConfig::default()
        }));
        let DetectionStrategy::Chess(chess) = saddle.strategy else {
            panic!("{:?}", saddle.strategy);
        };
        assert_eq!(chess.on_refiner_reject, OnRefinerReject::KeepCenterOfMass);
        let Some(ImageRefiner::SaddlePoint(sp)) = saddle.refiner else {
            panic!("{:?}", saddle.refiner);
        };
        assert_eq!(
            (sp.radius, sp.det_margin, sp.max_offset, sp.min_abs_det),
            (2, 1e-3, 1.5, 1e-4)
        );
        // Under Radon there is no centre of mass: a corner keeps its peak fit.
        let radon = lower(Some(ChessCornersConfig {
            strategy: Some(CornerStrategy::Radon),
            refiner: Some(CornerRefiner::SaddlePoint(SaddlePointRefiner::new())),
            ..ChessCornersConfig::default()
        }));
        assert!(matches!(radon.strategy, DetectionStrategy::Radon(_)));
        assert_eq!(lower(None), chess_config());
    }

    /// ChESS without a refiner is the centre of mass also when
    /// `calib-targets`' default sets a refiner that drops corners.
    #[test]
    fn chess_places_corners_at_the_centre_of_mass_whatever_the_upstream_default() {
        let upstream = default_chess_config()
            .with_refiner(ImageRefiner::SaddlePoint(SaddlePointConfig::default()))
            .with_chess(|chess| chess.on_refiner_reject = OnRefinerReject::Drop);
        assert_eq!(at_center_of_mass(upstream), chess_config());
        let config = chess_config();
        assert_eq!(config.refiner, None);
        let DetectionStrategy::Chess(chess) = config.strategy else {
            panic!("{:?}", config.strategy);
        };
        assert_eq!(chess.on_refiner_reject, OnRefinerReject::KeepCenterOfMass);
    }

    /// The defaults are this crate's own, whatever `chess-corners`' are.
    #[test]
    fn saddle_point_defaults_are_ours() {
        assert_eq!(SaddlePointRefiner::DEFAULT_RADIUS, 2);
        assert_eq!(SaddlePointRefiner::DEFAULT_DET_MARGIN, 1e-3);
        assert_eq!(SaddlePointRefiner::DEFAULT_MAX_OFFSET, 1.5);
        assert_eq!(SaddlePointRefiner::DEFAULT_MIN_ABS_DET, 1e-4);
        assert_eq!(RadonLocator::DEFAULT_MAX_DISTANCE_PX, 1.0);
        assert_eq!(RadonLocator::DEFAULT_THRESHOLD_VALUE, 0.05);
    }

    #[test]
    fn upscale_rescales_only_the_saddle_point() {
        let mut config = chess_config();
        saddle_point_for_upscale(&mut config, 2);
        assert_eq!(config, chess_config());
        let mut config = lower(Some(ChessCornersConfig {
            refiner: Some(CornerRefiner::SaddlePoint(SaddlePointRefiner::new())),
            ..ChessCornersConfig::default()
        }));
        saddle_point_for_upscale(&mut config, 2);
        let Some(ImageRefiner::SaddlePoint(sp)) = config.refiner else {
            panic!("{:?}", config.refiner);
        };
        assert_eq!(
            (sp.radius, sp.det_margin, sp.max_offset, sp.min_abs_det),
            (4, 1e-3 / 16.0, 3.0, 1e-4 / 16.0)
        );
    }

    fn with_noise(noise: ImageNoise) -> Option<ChessCornersConfig> {
        Some(ChessCornersConfig {
            covariance: Some(CornerCovariance { image_noise: noise }),
            ..ChessCornersConfig::default()
        })
    }

    #[test]
    fn covariance_maps_to_propagated_uncertainty() {
        assert_eq!(lower(None).uncertainty, Uncertainty::Off);
        assert_eq!(
            lower(Some(ChessCornersConfig::default())).uncertainty,
            Uncertainty::Off
        );
        assert_eq!(
            lower(with_noise(ImageNoise::Estimate)).uncertainty,
            Uncertainty::Propagated {
                noise: NoiseLevel::Estimate
            }
        );
        assert_eq!(
            lower(with_noise(ImageNoise::Stated(2.0))).uncertainty,
            Uncertainty::Propagated {
                noise: NoiseLevel::Known(2.0)
            }
        );
        // The corner detector itself is untouched.
        let mut expected = chess_config();
        expected.uncertainty = Uncertainty::Propagated {
            noise: NoiseLevel::Known(2.0),
        };
        assert_eq!(lower(with_noise(ImageNoise::Stated(2.0))), expected);
    }

    #[test]
    fn invalid_stated_noise_is_rejected() {
        for bad in [-1.0, f32::NAN, f32::INFINITY] {
            let err = chess_config_for_override(with_noise(ImageNoise::Stated(bad))).unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
        assert!(chess_config_for_override(with_noise(ImageNoise::Stated(0.0))).is_ok());
    }

    #[test]
    fn covariance_config_json_roundtrip() {
        for (json, noise) in [
            (
                r#"{"covariance":{"image_noise":"estimate"}}"#,
                ImageNoise::Estimate,
            ),
            (
                r#"{"covariance":{"image_noise":{"stated":2.0}}}"#,
                ImageNoise::Stated(2.0),
            ),
        ] {
            let cfg: ChessCornersConfig = serde_json::from_str(json).unwrap();
            assert_eq!(cfg.covariance.unwrap().image_noise, noise);
            assert_eq!(serde_json::to_string(&cfg).unwrap(), json);
        }
        let default: ChessCornersConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(default.covariance, None);
        let omitted: ChessCornersConfig = serde_json::from_str(r#"{"covariance":{}}"#).unwrap();
        assert_eq!(
            omitted.covariance.unwrap().image_noise,
            ImageNoise::Estimate
        );
    }
}
