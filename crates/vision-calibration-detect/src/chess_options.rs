//! Shared ChESS corner-stage options for chessboard-like detectors.
//!
//! The `refiner` that places each corner the ChESS detector finds, and two
//! thresholds at two different stages of the same pipeline:
//!
//! 1. `threshold_value` gates the **corner detector** — which response peaks
//!    become corners at all.
//! 2. `min_corner_strength` gates the **grid builder** — which of those
//!    corners are strong enough to be trusted as lattice nodes.
//!
//! All of them default to `calib-targets`' tuned values and only need
//! overriding for inputs at the edges of what those values were tuned for.

use calib_targets::chessboard::ChessboardParams;
use calib_targets::detect::{
    DetectorConfig, OnReject, SaddlePoint, SearchScale, default_chess_config,
};
use std::ops::RangeInclusive;

use serde::{Deserialize, Serialize};

use crate::DetectError;

#[cfg(feature = "schemars")]
use schemars::JsonSchema;

/// ChESS corner extractor overrides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct ChessCornersConfig {
    /// Acceptance threshold on the corner response: an absolute floor on the
    /// raw ChESS response; a corner is kept when its response exceeds it.
    /// `None` keeps [`default_chess_config`]'s noise-floor cutoff (`15.0`).
    ///
    /// The response is that of the image the corner finder runs on: the
    /// PuzzleBoard detector, and a ChArUco detector with
    /// [`upscale_2x`](Self::upscale_2x), search the image upscaled 2×, whose
    /// responses are not those of the input image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold_value: Option<f32>,

    /// Minimum corner strength for a detected corner to enter the grid
    /// builder. `None` keeps the detector default (`33.0`).
    ///
    /// The floor is on the response of the image the corner finder runs on
    /// (for PuzzleBoard, and with [`upscale_2x`](Self::upscale_2x), the image
    /// upscaled 2×).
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

    /// How each corner is placed to sub-pixel accuracy. `None` (the default)
    /// is the saddle point at its default radius
    /// ([`CornerRefiner::SaddlePoint`]); with [`upscale_2x`](Self::upscale_2x)
    /// it is the centre of mass ([`CornerRefiner::CenterOfMass`]), because on
    /// small squares the saddle point's patch can reach the markers.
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
    /// Only the corner finder sees the copy: markers are read, the saddle
    /// point is fitted, and the detector's own re-detection of corners it
    /// rejects runs, on the image as given. Corner positions stay in pixels of
    /// the image as given; the response thresholds act on the copy's
    /// responses.
    ///
    /// It also changes the default [`refiner`](Self::refiner) to the centre of
    /// mass. The saddle point is more accurate where the white gap between a
    /// corner and the nearest marker is wide enough for its
    /// [`radius`](SaddlePointRefiner::radius).
    ///
    /// ChArUco detector only. An error for a chessboard, and for a
    /// PuzzleBoard, whose corner finder always runs on such a copy.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub upscale_2x: bool,
}

impl ChessCornersConfig {
    /// Construct empty ChESS overrides (built-in detector defaults).
    pub fn new() -> Self {
        Self::default()
    }

    /// [`refiner`](Self::refiner), or its default.
    fn refiner_or_default(&self) -> CornerRefiner {
        self.refiner.unwrap_or(if self.upscale_2x {
            CornerRefiner::CenterOfMass(CenterOfMassRefiner::new())
        } else {
            CornerRefiner::SaddlePoint(SaddlePointRefiner::new())
        })
    }
}

/// How the corners are placed to sub-pixel accuracy
/// ([`ChessCornersConfig::refiner`]).
///
/// In JSON: `{"saddle_point": {}}` or `{"center_of_mass": {}}`, each with its
/// optional parameters inside. A bare `"saddle_point"` is refused with an
/// error that names the `{"saddle_point": {}}` spelling.
///
/// Measured on rendered boards with exact ground truth, the saddle point is
/// more accurate than the centre of mass, most of all on a plain chessboard,
/// unless its patch reaches a marker ([`SaddlePointRefiner::radius`]).
/// Rendered images are not evidence about a real camera's: measure on your
/// own images before relying on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CornerRefiner {
    /// `chess-corners`' saddle-point image refiner: a quadratic surface
    /// fitted to the image patch around each corner, re-centred until the
    /// fitted saddle sits at the patch centre. It fits the image as given,
    /// also where the corner finder runs on an upscaled copy. It never removes
    /// a corner: one that it rejects or does not converge on keeps its
    /// centre-of-mass position.
    ///
    /// On ChArUco boards the detector's own re-detection of corners it
    /// rejects runs the same refiner. Marker edges and dots next to a corner
    /// can disturb the fit, which can misplace a few corners of a turned
    /// ChArUco board.
    SaddlePoint(SaddlePointRefiner),
    /// ChESS's own localizer, the centre of mass of its response, with no
    /// image refiner.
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
            CenterOfMass(CenterOfMassRefiner),
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum Name {
            SaddlePoint,
            CenterOfMass,
        }
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = CornerRefiner;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(r#"a corner refiner: {"saddle_point": {}} or {"center_of_mass": {}}"#)
            }
            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Self::Value, E> {
                Err(E::custom(bare_refiner_message(name)))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let tagged = serde::de::value::MapAccessDeserializer::new(&mut map);
                let refiner = match Tagged::deserialize(tagged)? {
                    Tagged::SaddlePoint(s) => CornerRefiner::SaddlePoint(s),
                    Tagged::CenterOfMass(c) => CornerRefiner::CenterOfMass(c),
                };
                // The enum reads one entry; an unknown second name keeps
                // serde's error.
                match map.next_key::<Name>()? {
                    None => Ok(refiner),
                    Some(_) => Err(serde::de::Error::custom(
                        "a corner detector takes one refiner, not two",
                    )),
                }
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

/// The error for a refiner spelled as a bare string.
fn bare_refiner_message(name: &str) -> String {
    match name {
        "saddle_point" | "center_of_mass" => format!(
            "refiner \"{name}\" takes its parameters in a table: write \
             {{\"{name}\": {{}}}} (TOML: refiner = {{ {name} = {{}} }})"
        ),
        _ => format!(
            "unknown refiner \"{name}\": expected {{\"saddle_point\": {{}}}} or \
             {{\"center_of_mass\": {{}}}} \
             (TOML: refiner = {{ saddle_point = {{}} }})"
        ),
    }
}

/// The saddle-point refiner's settings ([`CornerRefiner::SaddlePoint`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct SaddlePointRefiner {
    /// Half-size of the fitted image patch, in pixels (the patch is
    /// `(2·radius + 1)²`); in `1..=16`. `None` keeps 2 (a 5×5 patch).
    ///
    /// On a ChArUco board the patch must stay clear of the markers: 2 needs a
    /// white gap of at least about 3 px between a corner and the nearest
    /// marker, `(1 − marker / square) / 2` of a square's side in the image,
    /// taken where a tilted board is shortened the most. In a narrower gap 1
    /// is more accurate on sharp images, but not on noisy or low-contrast
    /// ones. On a PuzzleBoard set 1 for sharp squares below about 10 px.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = 16)))]
    pub radius: Option<u32>,
}

impl SaddlePointRefiner {
    /// [`radius`](Self::radius)'s default, pixels.
    pub const DEFAULT_RADIUS: u32 = 2;
    /// [`radius`](Self::radius)'s range, pixels.
    pub const RADIUS_RANGE: RangeInclusive<u32> = 1..=16;

    /// The saddle-point refiner with the default radius.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Lower the corner-detector half of the override.
///
/// # Errors
///
/// [`DetectError::InvalidConfig`] for a setting out of its range, before any
/// detection.
pub(crate) fn corner_config(
    override_cfg: Option<ChessCornersConfig>,
) -> Result<DetectorConfig, DetectError> {
    let cfg = override_cfg.unwrap_or_default();
    let mut config = default_chess_config().without_refiner();
    if let Some(threshold) = cfg.threshold_value {
        if !(threshold.is_finite() && threshold > 0.0) {
            return Err(DetectError::InvalidConfig(format!(
                "chess_corners.threshold_value must be finite and positive, got {threshold}"
            )));
        }
        config = config.with_threshold(threshold);
    }
    if let CornerRefiner::SaddlePoint(saddle) = cfg.refiner_or_default() {
        let radius = saddle.radius.unwrap_or(SaddlePointRefiner::DEFAULT_RADIUS);
        if !SaddlePointRefiner::RADIUS_RANGE.contains(&radius) {
            return Err(DetectError::InvalidConfig(format!(
                "chess_corners.refiner.saddle_point.radius must be in {}..={} (pixels), got {radius}",
                SaddlePointRefiner::RADIUS_RANGE.start(),
                SaddlePointRefiner::RADIUS_RANGE.end(),
            )));
        }
        // In range, so the cast cannot wrap.
        config = config.with_refiner(
            SaddlePoint::new(radius as i32).with_on_reject(OnReject::KeepCenterOfMass),
        );
    }
    if cfg.upscale_2x {
        config = config.with_scale(SearchScale::Double);
    }
    Ok(config)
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

/// `img` moved `shift` pixels left and up by bilinear resampling: pixel
/// `(x, y)` reads `img` at `(x + shift[0], y + shift[1])`, edge pixels
/// repeated. A rendered board's corners, on pixel boundaries, then lie
/// between them, where localizers differ.
#[cfg(test)]
pub(crate) fn subpixel_shifted(img: &image::GrayImage, shift: [f32; 2]) -> image::GrayImage {
    let (w, h) = img.dimensions();
    let at = |x: i64, y: i64| {
        let x = x.clamp(0, i64::from(w) - 1) as u32;
        let y = y.clamp(0, i64::from(h) - 1) as u32;
        f32::from(img.get_pixel(x, y).0[0])
    };
    image::GrayImage::from_fn(w, h, |x, y| {
        let (fx, fy) = (x as f32 + shift[0], y as f32 + shift[1]);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx;
        let bottom = at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx;
        image::Luma([(top * (1.0 - ty) + bottom * ty).round() as u8])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calib_targets::detect::ImageRefiner;

    fn lower(cfg: ChessCornersConfig) -> DetectorConfig {
        corner_config(Some(cfg)).unwrap()
    }

    fn saddle(radius: Option<u32>) -> ChessCornersConfig {
        ChessCornersConfig {
            refiner: Some(CornerRefiner::SaddlePoint(SaddlePointRefiner { radius })),
            ..ChessCornersConfig::default()
        }
    }

    #[test]
    fn min_corner_strength_override_applies() {
        let mut params = ChessboardParams::default();
        let default_strength = params.min_corner_strength;
        for cfg in [None, Some(ChessCornersConfig::default())] {
            apply_board_override(cfg, &mut params).unwrap();
            assert_eq!(params.min_corner_strength, default_strength);
        }
        let with = |strength| {
            Some(ChessCornersConfig {
                min_corner_strength: Some(strength),
                ..ChessCornersConfig::default()
            })
        };
        apply_board_override(with(0.0), &mut params).unwrap();
        assert_eq!(params.min_corner_strength, 0.0);
        for bad in [-0.1, f32::NAN, f32::INFINITY] {
            let err = apply_board_override(with(bad), &mut params).unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
    }

    #[test]
    fn a_threshold_is_lowered_and_checked() {
        let with = |threshold| ChessCornersConfig {
            threshold_value: Some(threshold),
            ..ChessCornersConfig::default()
        };
        assert_eq!(lower(with(30.0)).threshold, 30.0);
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let err = corner_config(Some(with(bad))).unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
    }

    /// The saddle point is the default, the centre of mass with `upscale_2x`,
    /// and a corner that the saddle point rejects stays at the centre of mass:
    /// stated on the lowered config, so an upstream default cannot change them.
    #[test]
    fn the_refiner_is_lowered_and_checked() {
        let com = lower(ChessCornersConfig {
            refiner: Some(CornerRefiner::CenterOfMass(CenterOfMassRefiner::new())),
            ..ChessCornersConfig::default()
        });
        assert_eq!(com, default_chess_config().without_refiner());
        for default in [None, Some(ChessCornersConfig::default())] {
            assert_eq!(corner_config(default).unwrap(), lower(saddle(Some(2))));
        }
        let upscaled = ChessCornersConfig {
            upscale_2x: true,
            ..ChessCornersConfig::default()
        };
        assert_eq!(lower(upscaled).refiner, None);
        for (radius, lowered) in [(None, 2), (Some(1), 1), (Some(16), 16)] {
            let Some(ImageRefiner::SaddlePoint(saddle)) = lower(saddle(radius)).refiner else {
                panic!("a saddle point");
            };
            assert_eq!(saddle.radius, lowered);
            assert_eq!(saddle.on_reject, OnReject::KeepCenterOfMass);
        }
        for bad in [0, 17, u32::MAX] {
            let err = corner_config(Some(saddle(Some(bad)))).unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
    }

    #[test]
    fn refiner_json_spelling() {
        for (json, refiner) in [
            (
                r#"{"refiner":{"saddle_point":{}}}"#,
                CornerRefiner::SaddlePoint(SaddlePointRefiner::new()),
            ),
            (
                r#"{"refiner":{"saddle_point":{"radius":3}}}"#,
                CornerRefiner::SaddlePoint(SaddlePointRefiner { radius: Some(3) }),
            ),
            (
                r#"{"refiner":{"center_of_mass":{}}}"#,
                CornerRefiner::CenterOfMass(CenterOfMassRefiner::new()),
            ),
        ] {
            let cfg: ChessCornersConfig = serde_json::from_str(json).unwrap();
            assert_eq!(cfg.refiner, Some(refiner));
            assert_eq!(serde_json::to_string(&cfg).unwrap(), json);
        }
        let error = |json: &str| {
            serde_json::from_str::<ChessCornersConfig>(json)
                .unwrap_err()
                .to_string()
        };
        error(r#"{"refiner":{"saddle_point":{"r":1}}}"#);
        // A bare name is refused with the table spelling.
        for name in ["saddle_point", "center_of_mass"] {
            let err = error(&format!(r#"{{"refiner":"{name}"}}"#));
            assert!(err.contains(&format!(r#"{{"{name}": {{}}}}"#)), "{err}");
        }
        let err = error(r#"{"refiner":"saddle"}"#);
        assert!(err.contains("unknown refiner"), "{err}");
    }

    /// A second refiner is an error, whether or not its name is known and
    /// whichever comes first.
    #[test]
    fn two_refiners_are_an_error() {
        let error = |first: &str, second: &str| {
            let json = format!(r#"{{"refiner":{{"{first}":{{}},"{second}":{{}}}}}}"#);
            serde_json::from_str::<ChessCornersConfig>(&json)
                .expect_err(&json)
                .to_string()
        };
        for (a, b, message) in [
            ("center_of_mass", "saddle_point", "one refiner"),
            ("center_of_mass", "radon_locator", "`radon_locator`"),
            ("saddle_point", "typo", "`typo`"),
        ] {
            for err in [error(a, b), error(b, a)] {
                assert!(err.contains(message), "{a}, {b}: {err}");
            }
        }
    }
}
