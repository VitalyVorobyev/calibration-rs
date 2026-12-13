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
use calib_targets::detect::{ImageRefiner, NoiseLevel, Uncertainty, default_chess_config};
use chess_corners::{DetectionStrategy, SaddlePointConfig};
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
    /// The whole-image Radon response (`DetectorConfig::radon`). Several
    /// times slower than ChESS, and less biased at a corner's sub-pixel
    /// position on sharp, finely sampled boards (e.g. rendered ones).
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold_value: Option<f32>,

    /// Minimum corner strength for a detected corner to enter the grid
    /// builder. `None` keeps the detector default (`33.0`).
    ///
    /// The floor is on the strategy's response scale. Radon's scores are
    /// orders of magnitude larger than ChESS's, so the default never binds
    /// under Radon.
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

    /// Report a position covariance for every corner
    /// ([`Feature::cov_px`](crate::Feature::cov_px)). `None` (the default)
    /// reports none and leaves detection untouched. Honoured by the
    /// chessboard and ChArUco detectors.
    ///
    /// The covariance is a report, not a recommended weight; see
    /// [`CornerCovariance`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<CornerCovariance>,

    /// How each corner the strategy finds is placed to sub-pixel accuracy.
    /// `None` (the default) keeps the strategy's own localizer: ChESS's
    /// centre of mass of its response, Radon's peak fit of its response.
    /// Honoured by the chessboard, ChArUco and PuzzleBoard detectors; see
    /// [`CornerRefiner`] for the choices and how they combine with the
    /// strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refiner: Option<CornerRefiner>,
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
/// In JSON: `{"saddle_point": {}}` or `{"radon": {}}`, each with its optional
/// parameters inside (the spelling of `chess-corners`' own image refiner).
///
/// Measured on rendered boards with exact ground truth, both are more
/// accurate than ChESS's own localizer, the saddle point most of all on a
/// plain chessboard. Rendered images are not evidence about a real camera's:
/// measure on your own images before relying on either.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CornerRefiner {
    /// `chess-corners`' saddle-point image refiner: a quadratic surface
    /// fitted to the image patch around each corner, re-centred until the
    /// fitted saddle sits at the patch centre. It works with either
    /// strategy. Under ChESS it replaces the centre of mass and a corner it
    /// rejects is dropped; under Radon it starts from the peak fit, and a
    /// corner it does not refine keeps its peak-fit position. With
    /// `covariance`, a corner carries the saddle fit's covariance, and one
    /// it did not refine to convergence carries none.
    ///
    /// On ChArUco boards the detector's own re-detection of corners it
    /// rejects runs the same refiner. Marker edges and dots next to a corner
    /// can disturb the fit, which can lose or misplace a few corners of a
    /// turned ChArUco board.
    SaddlePoint(SaddlePointRefiner),
    /// ChESS located by Radon: the ChESS strategy finds the corners, with
    /// its absolute response floor and strengths (which the grid builders'
    /// [`min_corner_strength`](ChessCornersConfig::min_corner_strength) is
    /// tuned on), and each is then moved to the nearest corner of a
    /// whole-image Radon detection within
    /// [`max_distance_px`](RadonRefiner::max_distance_px); a corner without
    /// one is dropped, and a Radon corner nearest to several places only the
    /// nearest of them. It keeps the ChESS corner's grid directions and
    /// strength, and takes the Radon corner's position (and its covariance,
    /// with `covariance`).
    ///
    /// This gives Radon's sub-pixel positions without Radon's frame-relative
    /// response floor, which on ChArUco and PuzzleBoard targets lets marker
    /// edges and dots into the corner cloud and can lose the board. The
    /// strategy must be ChESS (a Radon strategy's corners are already
    /// Radon's). It costs a Radon detection of the whole image on top of the
    /// ChESS one: several times the corner stage's time. The corners a
    /// ChArUco detector re-detects itself keep ChESS's position.
    Radon(RadonRefiner),
}

/// The saddle-point refiner's tuning ([`CornerRefiner::SaddlePoint`]), the
/// fields of `chess-corners`' `SaddlePointConfig`. Every field left out
/// keeps `chess-corners`' default; the defaults suit most images.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct SaddlePointRefiner {
    /// Half-size of the fitted image patch, in pixels (the patch is
    /// `(2·radius + 1)²`); at least 1. `None` keeps 2 (a 5×5 patch). On
    /// cells of about 4 px the default patch spans the neighbouring
    /// corners.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<u32>,
    /// Margin on the determinant of the fitted quadratic's Hessian
    /// (dimensionless, finite and `>= 0`): a saddle is confirmed only when
    /// `det(H) < −det_margin`. `None` keeps `1e-3`. Raise it to demand a
    /// sharper saddle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub det_margin: Option<f32>,
    /// Largest move from the detector's position to the fitted saddle, in
    /// pixels (finite and `>= 0`; also capped at `radius + 0.5`). A
    /// refinement that moves farther is rejected. `None` keeps 1.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_offset: Option<f32>,
    /// Smallest `|det(H)|` (dimensionless, finite and `>= 0`): a patch whose
    /// fitted surface is flatter is rejected. `None` keeps `1e-4`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_abs_det: Option<f32>,
}

impl SaddlePointRefiner {
    /// The saddle-point refiner with `chess-corners`' default tuning.
    pub fn new() -> Self {
        Self::default()
    }
}

/// The Radon locator's settings ([`CornerRefiner::Radon`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct RadonRefiner {
    /// How far a Radon corner may lie from the ChESS corner it locates, in
    /// pixels (finite and `> 0`). `None` keeps 1.0: ChESS's and Radon's
    /// positions of one corner differ by a few tenths of a pixel, and
    /// neighbouring corners lie a cell apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance_px: Option<f32>,
    /// The Radon detection's response floor, a fraction in `(0, 1]` of the
    /// frame's strongest response. `None` keeps 0.05: Radon only locates
    /// corners ChESS found, and its own default floor (0.28) drops the
    /// corners of a dimly lit part of the board, which ChESS's absolute
    /// floor keeps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f32>,
}

impl RadonRefiner {
    /// The Radon locator with its default distance and floor.
    pub fn new() -> Self {
        Self::default()
    }
}

/// [`RadonRefiner::max_distance_px`]'s default, pixels.
pub(crate) const RADON_LOCATE_MAX_DISTANCE_PX: f32 = 1.0;

/// [`RadonRefiner::threshold`]'s default.
pub(crate) const RADON_LOCATE_THRESHOLD: f32 = 0.05;

/// Per-corner covariance options; see [`ChessCornersConfig::covariance`].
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

/// The pixel-noise level behind a corner covariance.
///
/// In JSON: `"estimate"` or `{"stated": 2.0}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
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

/// Lower the corner-detector half of the override.
///
/// # Errors
///
/// [`DetectError::InvalidConfig`] for a stated image noise that is not finite
/// or is negative, before any detection.
pub(crate) fn chess_config_for_override(
    override_cfg: Option<ChessCornersConfig>,
) -> Result<DetectorConfig, DetectError> {
    let strategy = override_cfg.and_then(|cfg| cfg.strategy);
    let mut config = match strategy {
        None | Some(CornerStrategy::Chess) => default_chess_config(),
        Some(CornerStrategy::Radon) => DetectorConfig::radon(),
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
        Some(CornerRefiner::SaddlePoint(saddle)) => {
            config = config.with_refiner(ImageRefiner::SaddlePoint(saddle_point_config(saddle)?));
        }
        Some(CornerRefiner::Radon(radon)) => {
            // Checked here, so that every detector refuses it the same way;
            // the locator itself is `corner_pass`'s.
            radon_locator_settings(radon)?;
            if matches!(config.strategy, DetectionStrategy::Radon(_)) {
                return Err(DetectError::InvalidConfig(
                    "chess_corners.refiner.radon locates the corners the chess strategy finds; \
                     under strategy = \"radon\" the corners are Radon's already"
                        .to_string(),
                ));
            }
        }
    }
    Ok(config)
}

/// `chess-corners`' saddle-point tuning for `refiner`.
fn saddle_point_config(refiner: SaddlePointRefiner) -> Result<SaddlePointConfig, DetectError> {
    let mut config = SaddlePointConfig::default();
    if let Some(radius) = refiner.radius {
        config.radius = i32::try_from(radius)
            .ok()
            .filter(|r| *r >= 1)
            .ok_or_else(|| {
                DetectError::InvalidConfig(format!(
                    "chess_corners.refiner.saddle_point.radius must be in 1..={}, got {radius}",
                    i32::MAX
                ))
            })?;
    }
    let non_negative = |name: &str, value: Option<f32>, default: f32| match value {
        None => Ok(default),
        Some(v) if v.is_finite() && v >= 0.0 => Ok(v),
        Some(v) => Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.saddle_point.{name} must be finite and >= 0, got {v}"
        ))),
    };
    config.det_margin = non_negative("det_margin", refiner.det_margin, config.det_margin)?;
    config.max_offset = non_negative("max_offset", refiner.max_offset, config.max_offset)?;
    config.min_abs_det = non_negative("min_abs_det", refiner.min_abs_det, config.min_abs_det)?;
    Ok(config)
}

/// The Radon locator's `(max_distance_px, threshold)`, defaults filled in.
pub(crate) fn radon_locator_settings(refiner: RadonRefiner) -> Result<(f32, f32), DetectError> {
    let distance = refiner
        .max_distance_px
        .unwrap_or(RADON_LOCATE_MAX_DISTANCE_PX);
    if !(distance.is_finite() && distance > 0.0) {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.radon.max_distance_px must be finite and > 0, got {distance}"
        )));
    }
    let threshold = refiner.threshold.unwrap_or(RADON_LOCATE_THRESHOLD);
    if !(threshold.is_finite() && threshold > 0.0 && threshold <= 1.0) {
        return Err(DetectError::InvalidConfig(format!(
            "chess_corners.refiner.radon.threshold must be in (0, 1], got {threshold}"
        )));
    }
    Ok((distance, threshold))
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
        assert_eq!(radon, DetectorConfig::radon());

        // The threshold is still the caller's, read on Radon's relative scale.
        let tuned = lower(Some(ChessCornersConfig {
            strategy: Some(CornerStrategy::Radon),
            threshold_value: Some(0.1),
            ..ChessCornersConfig::default()
        }));
        assert_eq!(tuned, DetectorConfig::radon().with_threshold(0.1));

        let chess = lower(Some(ChessCornersConfig {
            strategy: Some(CornerStrategy::Chess),
            ..ChessCornersConfig::default()
        }));
        assert_eq!(chess, default_chess_config());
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
        let mut expected = default_chess_config();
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
