//! Calibration-target feature detectors plus a content-addressed
//! detection cache.
//!
//! A [`DetectorConfig`] names a target and its geometry (one variant per
//! detector: chessboard, ChArUco, PuzzleBoard, coded ring grid) and detects
//! it in an 8-bit grayscale [`GrayImageView`]:
//!
//! ```
//! use vision_calibration_detect::{ChessboardConfig, DetectorConfig, GrayImageView};
//!
//! // A 10×8-square chessboard of 24 px squares on a white margin: 9×7
//! // interior corners.
//! let (width, height, square) = (300_u32, 252_u32, 24_u32);
//! let pixels: Vec<u8> = (0..width * height)
//!     .map(|i| {
//!         let (x, y) = ((i % width) as i64 - 30, (i / width) as i64 - 30);
//!         let inside = (0..240).contains(&x) && (0..192).contains(&y);
//!         let dark = inside && (x / square as i64 + y / square as i64) % 2 == 0;
//!         if dark { 20 } else { 235 }
//!     })
//!     .collect();
//!
//! let config = DetectorConfig::Chessboard(ChessboardConfig::new(7, 9, 0.03));
//! let features = config.detect(GrayImageView::new(width, height, &pixels)?)?;
//! assert_eq!(features.len(), 63);
//! # Ok::<(), vision_calibration_detect::DetectError>(())
//! ```
//!
//! Each [`Feature`] pairs a pixel with its point on the target, in metres.
//! [`DetectorConfig::detect_detailed`] returns the same features with what an
//! overlay needs to judge them ([`DetectionDetail`]).
//! Cached features are keyed on the image content, the detector and its
//! configuration ([`CacheKey::for_detection`]), so re-running with the same
//! images and parameters is a filesystem read, and changing a parameter
//! recomputes only that detector's entries.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod cache;
mod decoder;
mod detail;
mod error;
mod feature;
mod pixel_mapper;

#[cfg(feature = "charuco")]
mod charuco;
#[cfg(any(feature = "charuco", feature = "chessboard", feature = "puzzleboard"))]
mod chess_options;
#[cfg(feature = "chessboard")]
mod chessboard;
#[cfg(any(feature = "chessboard", feature = "puzzleboard"))]
mod corner_blur;
#[cfg(feature = "puzzleboard")]
mod puzzleboard;
#[cfg(feature = "ringgrid")]
mod ringgrid;

pub use cache::{CacheError, CacheKey, CachedFeatures, DetectionCache, FsDetectionCache};
pub use detail::{
    CharucoDetail, ChessboardDetail, CornerDetail, CornerQuality, DetectionDetail,
    DetectionOutcome, EdgeBitDetail, EllipseDetail, MarkerDetail, PointRejection,
    PuzzleboardDecode, PuzzleboardDetail, RejectedMarker, RejectedPoint, RingCenter, RingDetail,
    RinggridDetail, TargetDetail,
};
pub use error::DetectError;
pub use feature::{Feature, FeatureBlur, reject_ambiguous_detection};
#[doc(hidden)]
pub use pixel_mapper::PixelMapper;

#[cfg(feature = "charuco")]
pub use charuco::{CharucoConfig, validate_charuco_layout, validate_dictionary};
#[cfg(any(feature = "charuco", feature = "chessboard", feature = "puzzleboard"))]
pub use chess_options::{
    CenterOfMassRefiner, ChessCornersConfig, CornerRefiner, SaddlePointRefiner,
};
#[cfg(feature = "chessboard")]
pub use chessboard::ChessboardConfig;
#[cfg(feature = "puzzleboard")]
pub use puzzleboard::PuzzleboardConfig;
#[cfg(feature = "ringgrid")]
pub use ringgrid::{
    RinggridCenterMethod, RinggridCoding, RinggridConfig, RinggridCovariance, RinggridLattice,
};

mod image_view;

pub use image_view::GrayImageView;

/// The wrapped detection crates, as `"<crate> <version>"` pairs joined by
/// `" / "`. Each must name the version the workspace lockfile resolves (a
/// test checks it), since even a patch release of a detection crate can move
/// corners. `calib-targets` stands for its whole family: the test also checks
/// that every `calib-targets-*` crate resolves to the same version, because
/// the detection logic lives in those sub-crates and updating the facade
/// alone does not move them.
pub(crate) mod backend {
    #[cfg(any(feature = "chessboard", feature = "charuco", feature = "puzzleboard"))]
    pub const CALIB_TARGETS: &str = "calib-targets 0.20.0 / chess-corners 3.0.0";
    #[cfg(feature = "ringgrid")]
    pub const RINGGRID: &str = "ringgrid 0.20.4";
}

/// A calibration target and the detector that finds it. The set is closed:
/// one variant per built-in detector, each carrying its typed config.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(tag = "detector", rename_all = "snake_case")]
#[non_exhaustive]
pub enum DetectorConfig {
    /// A plain chessboard (`chess-corners` + `calib-targets`).
    #[cfg(feature = "chessboard")]
    Chessboard(ChessboardConfig),
    /// A ChArUco board (`calib-targets`).
    #[cfg(feature = "charuco")]
    Charuco(CharucoConfig),
    /// A PuzzleBoard (`calib-targets`).
    #[cfg(feature = "puzzleboard")]
    Puzzleboard(PuzzleboardConfig),
    /// A ring grid (`ringgrid`): coded or plain, on a hex or rect lattice.
    #[cfg(feature = "ringgrid")]
    Ringgrid(RinggridConfig),
}

impl DetectorConfig {
    /// Stable, lowercase detector name (`"chessboard"`, `"charuco"`, …).
    pub fn name(&self) -> &'static str {
        match self {
            #[cfg(feature = "chessboard")]
            Self::Chessboard(_) => "chessboard",
            #[cfg(feature = "charuco")]
            Self::Charuco(_) => "charuco",
            #[cfg(feature = "puzzleboard")]
            Self::Puzzleboard(_) => "puzzleboard",
            #[cfg(feature = "ringgrid")]
            Self::Ringgrid(_) => "ringgrid",
        }
    }

    /// Detect the target in `image`. A frame without the target yields an
    /// empty list, not an error.
    ///
    /// # Errors
    ///
    /// [`DetectError::InvalidConfig`] for an impossible board,
    /// [`DetectError::Backend`] when the wrapped detector fails for another
    /// reason than a missing target.
    pub fn detect(&self, image: GrayImageView<'_>) -> Result<Vec<Feature>, DetectError> {
        let luma = image.to_gray_image();
        match self {
            #[cfg(feature = "chessboard")]
            Self::Chessboard(cfg) => chessboard::detect(cfg, &luma),
            #[cfg(feature = "charuco")]
            Self::Charuco(cfg) => charuco::detect(cfg, &luma),
            #[cfg(feature = "puzzleboard")]
            Self::Puzzleboard(cfg) => puzzleboard::detect(cfg, &luma),
            #[cfg(feature = "ringgrid")]
            Self::Ringgrid(cfg) => ringgrid::detect(cfg, &luma),
        }
    }

    /// [`detect`](Self::detect), with what an overlay needs to judge the
    /// detection: the target-specific detail of each feature, the point
    /// candidates left out with their reasons, and the image's outcome
    /// ([`DetectionDetail`]). `detail.features` equals `self.detect(image)?`
    /// bit for bit.
    ///
    /// # Errors
    ///
    /// As [`detect`](Self::detect).
    pub fn detect_detailed(
        &self,
        image: GrayImageView<'_>,
    ) -> Result<DetectionDetail, DetectError> {
        let luma = image.to_gray_image();
        match self {
            #[cfg(feature = "chessboard")]
            Self::Chessboard(cfg) => chessboard::detect_detailed(cfg, &luma),
            #[cfg(feature = "charuco")]
            Self::Charuco(cfg) => charuco::detect_detailed(cfg, &luma),
            #[cfg(feature = "puzzleboard")]
            Self::Puzzleboard(cfg) => puzzleboard::detect_detailed(cfg, &luma),
            #[cfg(feature = "ringgrid")]
            Self::Ringgrid(cfg) => ringgrid::detect_detailed(cfg, &luma),
        }
    }

    /// [`detect`](Self::detect) through a lens model: the detector works in
    /// `mapper`'s undistorted frame and reports each feature in image
    /// pixels. Only the ring-grid detector takes a mapper.
    ///
    /// A workspace internal of the distortion-aware dataset run
    /// (`detector.ringgrid.distortion_aware`), outside the semver promise:
    /// the run is the supported entry point.
    ///
    /// # Errors
    ///
    /// As [`detect`](Self::detect), and [`DetectError::InvalidConfig`] for a
    /// detector that takes no mapper.
    #[doc(hidden)]
    pub fn detect_with_mapper(
        &self,
        image: GrayImageView<'_>,
        mapper: &dyn PixelMapper,
    ) -> Result<Vec<Feature>, DetectError> {
        self.detect_detailed_with_mapper(image, mapper)
            .map(|detail| detail.features)
    }

    /// [`detect_with_mapper`](Self::detect_with_mapper), with the detail of
    /// [`detect_detailed`](Self::detect_detailed). A ring's fitted ellipses
    /// are in the mapper's frame, not the image's, so the detail leaves them
    /// out; its centre, covariance and the origin dots are in image pixels.
    /// A workspace internal, as `detect_with_mapper`.
    ///
    /// # Errors
    ///
    /// As [`detect_with_mapper`](Self::detect_with_mapper).
    #[doc(hidden)]
    pub fn detect_detailed_with_mapper(
        &self,
        image: GrayImageView<'_>,
        mapper: &dyn PixelMapper,
    ) -> Result<DetectionDetail, DetectError> {
        match self {
            #[cfg(feature = "ringgrid")]
            Self::Ringgrid(cfg) => {
                ringgrid::detect_detailed_with_mapper(cfg, &image.to_gray_image(), mapper)
            }
            // The calib-targets detectors; unreachable when only the ring
            // grid is enabled.
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (image, mapper);
                Err(DetectError::InvalidConfig(format!(
                    "the {} detector takes no lens mapper; only the ring grid does",
                    self.name()
                )))
            }
        }
    }

    /// Whether the config asks for each feature's pixel covariance
    /// (`RinggridConfig::covariance`). Only the ring-grid detector has one.
    pub fn requests_covariance(&self) -> bool {
        match self {
            #[cfg(feature = "ringgrid")]
            Self::Ringgrid(cfg) => cfg.covariance.is_some(),
            // Reached by the variants of the other detector features;
            // unreachable when only these are enabled.
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// The detection crate this detector wraps, with its version. The cache
    /// key carries it, so upgrading that crate recomputes cached detections.
    pub(crate) fn backend(&self) -> &'static str {
        match self {
            #[cfg(feature = "ringgrid")]
            Self::Ringgrid(_) => backend::RINGGRID,
            // The calib-targets detectors.
            #[cfg(any(feature = "chessboard", feature = "charuco", feature = "puzzleboard"))]
            _ => backend::CALIB_TARGETS,
        }
    }

    /// Revision of this detector's output, folded into its cache key: bumped
    /// when this crate changes the features returned for the same image and
    /// config between releases, so stale cache entries are not served.
    pub(crate) fn output_revision(&self) -> Option<u32> {
        match self {
            // Labels are bounded by `cols` across and `rows` down; an absent
            // refiner places corners with the saddle point.
            #[cfg(feature = "chessboard")]
            Self::Chessboard(_) => Some(3),
            // Corner re-detection runs with the `chess_corners` override. Only
            // without `upscale_2x` did an absent refiner become the saddle
            // point.
            #[cfg(feature = "charuco")]
            Self::Charuco(cfg) => {
                let corners = cfg.chess_corners.unwrap_or_default();
                let moved = corners.refiner.is_none() && !corners.upscale_2x;
                Some(if moved { 2 } else { 1 })
            }
            // Corners come from the corner detector's upscale stage, in the
            // image's own pixels (they were a quarter pixel right and down);
            // an absent refiner places them with the saddle point.
            #[cfg(feature = "puzzleboard")]
            Self::Puzzleboard(_) => Some(2),
            // Photometric centres carry their measured blur, and the
            // covariance on request.
            #[cfg(feature = "ringgrid")]
            Self::Ringgrid(_) => Some(1),
            // No detector feature enabled: an enum without variants.
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(all(
    test,
    feature = "chessboard",
    feature = "charuco",
    feature = "puzzleboard",
    feature = "ringgrid"
))]
mod tests {
    use super::*;

    /// A corner setting the detector cannot run with is an error for every
    /// board that takes one, not an image without the board.
    #[test]
    fn an_invalid_corner_setting_is_an_error_for_every_board() {
        let refiner = CornerRefiner::SaddlePoint(SaddlePointRefiner { radius: Some(0) });
        let invalid = [
            ChessCornersConfig {
                threshold_value: Some(-1.0),
                ..ChessCornersConfig::new()
            },
            ChessCornersConfig {
                min_corner_strength: Some(f32::NAN),
                ..ChessCornersConfig::new()
            },
            ChessCornersConfig {
                refiner: Some(refiner),
                ..ChessCornersConfig::new()
            },
        ];
        let pixels = vec![127; 64 * 64];
        let image = GrayImageView::new(64, 64, &pixels).unwrap();
        for corners in invalid.map(Some) {
            let mut chessboard = ChessboardConfig::new(6, 8, 0.03);
            chessboard.chess_corners = corners;
            let mut charuco = CharucoConfig::new(7, 9, 0.03, 0.02, "DICT_4X4_50");
            charuco.chess_corners = corners;
            let mut puzzleboard = PuzzleboardConfig::new(7, 9, 0.03);
            puzzleboard.chess_corners = corners;
            for config in [
                DetectorConfig::Chessboard(chessboard),
                DetectorConfig::Charuco(charuco),
                DetectorConfig::Puzzleboard(puzzleboard),
            ] {
                let plain = config.detect(image).map(|_| ());
                let detailed = config.detect_detailed(image).map(|_| ());
                for found in [plain, detailed] {
                    assert!(
                        matches!(found, Err(DetectError::InvalidConfig(_))),
                        "{}: {corners:?}: {found:?}",
                        config.name()
                    );
                }
            }
        }
    }

    /// An image too small for a target, down to one without pixels, is an
    /// image without the target.
    #[test]
    fn a_tiny_image_has_no_target() {
        let configs = [
            DetectorConfig::Chessboard(ChessboardConfig::new(6, 8, 0.03)),
            DetectorConfig::Charuco(CharucoConfig::new(7, 9, 0.03, 0.02, "DICT_4X4_50")),
            DetectorConfig::Puzzleboard(PuzzleboardConfig::new(7, 9, 0.03)),
            DetectorConfig::Ringgrid(RinggridConfig::new(0.03, 7, 9, 0.01, 0.006, 0.002)),
        ];
        let sides = [0, 1, 2, 5, 9, 10, 11, 12, 24, 48];
        for (width, height) in sides.iter().flat_map(|&w| sides.map(|h| (w, h))) {
            let pixels = vec![127; (width * height) as usize];
            let image = GrayImageView::new(width, height, &pixels).unwrap();
            for config in &configs {
                let found = config.detect(image);
                assert!(
                    matches!(&found, Ok(f) if f.is_empty()),
                    "{} in {width}x{height}: {found:?}",
                    config.name()
                );
            }
        }
    }
}
