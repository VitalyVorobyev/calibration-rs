//! The corner pass of the chessboard-like detectors: the corner cloud a
//! board is labelled from, as [`ChessCornersConfig`] describes it.
//!
//! One `chess-corners` detection finds and places the corners, unless the
//! override asks for ChESS located by Radon ([`CornerRefiner::Radon`]): then
//! a second, whole-image Radon detection places the corners the first one
//! found. `chess-corners` has no such stage of its own; it lives here.

use std::collections::HashMap;

use calib_targets::chessboard::{self, ChessCorner};
use calib_targets::core::{DetectorConfig, GrayImageView};

use crate::DetectError;
use crate::chess_options::{
    ChessCornersConfig, CornerRefiner, chess_config_for_override, radon_locator_settings,
};

/// What a corner pass runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CornerPass {
    /// The corner detector: it finds the corners, and places them unless
    /// `locator` is set.
    pub finder: DetectorConfig,
    /// The Radon detection that places the finder's corners.
    pub locator: Option<RadonLocator>,
}

/// The Radon detection of [`CornerRefiner::Radon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RadonLocator {
    /// The Radon detector, with the finder's uncertainty setting.
    pub config: DetectorConfig,
    /// How far a Radon corner may lie from the corner it places, pixels.
    pub max_distance_px: f32,
}

/// A frame's corner cloud, with the image noise σ its covariances were
/// computed with (`None` when they carry none).
#[derive(Debug, Clone)]
pub(crate) struct Corners {
    /// The corners, in the finder's order.
    pub corners: Vec<ChessCorner>,
    /// The noise σ, gray levels.
    pub noise_sigma: Option<f32>,
}

impl CornerPass {
    /// Lower the override.
    ///
    /// # Errors
    ///
    /// As [`chess_config_for_override`].
    pub(crate) fn new(override_cfg: Option<ChessCornersConfig>) -> Result<Self, DetectError> {
        let finder = chess_config_for_override(override_cfg)?;
        let locator = match override_cfg.and_then(|cfg| cfg.refiner) {
            Some(CornerRefiner::Radon(radon)) => {
                let (max_distance_px, threshold) = radon_locator_settings(radon)?;
                let mut config = DetectorConfig::radon().with_threshold(threshold);
                config.uncertainty = finder.uncertainty;
                Some(RadonLocator {
                    config,
                    max_distance_px,
                })
            }
            _ => None,
        };
        Ok(Self { finder, locator })
    }

    /// The corner cloud of `image`.
    pub(crate) fn detect(&self, image: &GrayImageView<'_>) -> Corners {
        let frame = chessboard::detect_corner_frame(image, &self.finder);
        let Some(locator) = &self.locator else {
            return Corners {
                corners: frame.corners,
                noise_sigma: frame.noise_sigma,
            };
        };
        let radon = chessboard::detect_corner_frame(image, &locator.config);
        Corners {
            corners: locate(&frame.corners, &radon.corners, locator.max_distance_px),
            // The covariances are the Radon corners'.
            noise_sigma: radon.noise_sigma,
        }
    }
}

/// Each corner of `found` at the position (and with the covariance) of the
/// nearest corner of `radon` within `max_distance` pixels, keeping its own
/// grid directions and strength; one with none is dropped. In `found`'s
/// order; among equally near Radon corners the first in `radon`'s order. A
/// Radon corner places one corner only: when it is the nearest of several,
/// the nearest of them keeps it (the first on a tie) and the others are
/// dropped, so no two corners share a position.
pub(crate) fn locate(
    found: &[ChessCorner],
    radon: &[ChessCorner],
    max_distance: f32,
) -> Vec<ChessCorner> {
    // Buckets of `max_distance` pixels: a corner's candidates lie in its own
    // bucket and the eight around it. Each bucket lists its corners in
    // `radon`'s order.
    let bucket = |x: f32, y: f32| {
        (
            (x / max_distance).floor() as i64,
            (y / max_distance).floor() as i64,
        )
    };
    let mut buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, r) in radon.iter().enumerate() {
        buckets
            .entry(bucket(r.position.x, r.position.y))
            .or_default()
            .push(i);
    }
    let nearest: Vec<Option<(f32, usize)>> = found
        .iter()
        .map(|c| {
            let (bx, by) = bucket(c.position.x, c.position.y);
            let mut best: Option<(f32, usize)> = None;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(list) = buckets.get(&(bx + dx, by + dy)) else {
                        continue;
                    };
                    for &i in list {
                        let d = (radon[i].position - c.position).norm();
                        let better = match best {
                            None => true,
                            Some((bd, bi)) => d < bd || (d == bd && i < bi),
                        };
                        if d <= max_distance && better {
                            best = Some((d, i));
                        }
                    }
                }
            }
            best
        })
        .collect();
    // The corner each Radon corner places: the nearest that chose it, the
    // first on a tie (`found` is scanned in order, so a later corner wins
    // only when strictly nearer).
    let mut owner: HashMap<usize, (f32, usize)> = HashMap::new();
    for (k, choice) in nearest.iter().enumerate() {
        if let Some((d, i)) = *choice {
            owner
                .entry(i)
                .and_modify(|o| {
                    if d < o.0 {
                        *o = (d, k);
                    }
                })
                .or_insert((d, k));
        }
    }
    found
        .iter()
        .zip(&nearest)
        .enumerate()
        .filter_map(|(k, (c, choice))| {
            let (_, i) = (*choice)?;
            (owner[&i].1 == k).then(|| {
                let r = &radon[i];
                ChessCorner::new(r.position, c.axes, c.strength)
                    .with_position_covariance(r.position_covariance)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess_options::{RadonRefiner, SaddlePointRefiner};
    use calib_targets::detect::{ImageRefiner, default_chess_config};
    use chess_corners::DetectionStrategy;

    fn corner(x: f32, y: f32, strength: f32) -> ChessCorner {
        let mut c = ChessCorner::default();
        c.position.x = x;
        c.position.y = y;
        c.strength = strength;
        c
    }

    fn xy(c: &ChessCorner) -> [f32; 2] {
        [c.position.x, c.position.y]
    }

    #[test]
    fn locate_moves_to_the_nearest_radon_corner_and_drops_the_unconfirmed() {
        let found = [
            corner(10.0, 10.0, 50.0),
            corner(20.0, 20.0, 60.0),
            corner(30.0, 30.0, 70.0),
        ];
        let radon = [
            corner(10.4, 10.0, 1.0e6),
            corner(10.2, 10.1, 2.0e6),
            // Too far from (20, 20).
            corner(21.5, 20.0, 1.0e6),
            // Across a bucket boundary from (30, 30).
            corner(29.6, 29.7, 1.0e6),
        ];
        let located = locate(&found, &radon, 1.0);
        assert_eq!(located.len(), 2);
        assert_eq!(xy(&located[0]), [10.2, 10.1]);
        assert_eq!(located[0].strength, 50.0, "the ChESS strength stays");
        assert_eq!(xy(&located[1]), [29.6, 29.7]);
        assert_eq!(located[1].strength, 70.0);
    }

    #[test]
    fn equally_near_radon_corners_resolve_to_the_first() {
        let found = [corner(5.0, 5.0, 1.0)];
        let radon = [corner(5.5, 5.0, 1.0), corner(4.5, 5.0, 1.0)];
        assert_eq!(xy(&locate(&found, &radon, 1.0)[0]), [5.5, 5.0]);
    }

    #[test]
    fn a_radon_corner_places_one_corner_only() {
        // Both corners choose the one Radon corner; the nearer keeps it.
        let found = [corner(5.0, 5.0, 1.0), corner(5.6, 5.0, 2.0)];
        let radon = [corner(5.5, 5.0, 1.0)];
        let located = locate(&found, &radon, 1.0);
        assert_eq!(located.len(), 1);
        assert_eq!(located[0].strength, 2.0);
        // On a tie the first keeps it.
        let found = [corner(5.0, 5.0, 1.0), corner(6.0, 5.0, 2.0)];
        let located = locate(&found, &radon, 1.0);
        assert_eq!(located.len(), 1);
        assert_eq!(located[0].strength, 1.0);
    }

    #[test]
    fn the_pass_lowers_each_refiner() {
        let plain = CornerPass::new(None).unwrap();
        assert_eq!(plain.finder, default_chess_config());
        assert_eq!(plain.locator, None);

        let saddle = CornerPass::new(Some(ChessCornersConfig {
            refiner: Some(CornerRefiner::SaddlePoint(SaddlePointRefiner {
                radius: Some(3),
                ..SaddlePointRefiner::default()
            })),
            ..ChessCornersConfig::default()
        }))
        .unwrap();
        assert_eq!(saddle.locator, None);
        let Some(ImageRefiner::SaddlePoint(sp)) = saddle.finder.refiner else {
            panic!("{:?}", saddle.finder.refiner);
        };
        assert_eq!(sp.radius, 3);
        assert_eq!(
            sp.max_offset,
            chess_corners::SaddlePointConfig::default().max_offset
        );

        let radon = CornerPass::new(Some(ChessCornersConfig {
            refiner: Some(CornerRefiner::Radon(RadonRefiner::default())),
            ..ChessCornersConfig::default()
        }))
        .unwrap();
        assert_eq!(radon.finder, default_chess_config());
        let locator = radon.locator.expect("a Radon locator");
        assert!(matches!(
            locator.config.strategy,
            DetectionStrategy::Radon(_)
        ));
        assert_eq!(locator.config.threshold, 0.05);
        assert_eq!(locator.max_distance_px, 1.0);
    }

    #[test]
    fn invalid_refiners_are_rejected() {
        let bad = [
            CornerRefiner::SaddlePoint(SaddlePointRefiner {
                radius: Some(0),
                ..SaddlePointRefiner::default()
            }),
            CornerRefiner::SaddlePoint(SaddlePointRefiner {
                max_offset: Some(f32::NAN),
                ..SaddlePointRefiner::default()
            }),
            CornerRefiner::SaddlePoint(SaddlePointRefiner {
                det_margin: Some(-1.0),
                ..SaddlePointRefiner::default()
            }),
            CornerRefiner::Radon(RadonRefiner {
                max_distance_px: Some(0.0),
                ..RadonRefiner::default()
            }),
            CornerRefiner::Radon(RadonRefiner {
                threshold: Some(1.5),
                ..RadonRefiner::default()
            }),
        ];
        for refiner in bad {
            let err = CornerPass::new(Some(ChessCornersConfig {
                refiner: Some(refiner),
                ..ChessCornersConfig::default()
            }))
            .unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
        // Radon cannot locate Radon's own corners.
        let err = CornerPass::new(Some(ChessCornersConfig {
            strategy: Some(crate::CornerStrategy::Radon),
            refiner: Some(CornerRefiner::Radon(RadonRefiner::default())),
            ..ChessCornersConfig::default()
        }))
        .unwrap_err();
        assert!(err.to_string().contains("refiner.radon"), "{err}");
    }

    #[test]
    fn refiner_json_spelling() {
        for (json, refiner) in [
            (
                r#"{"refiner":{"saddle_point":{}}}"#,
                CornerRefiner::SaddlePoint(SaddlePointRefiner::default()),
            ),
            (
                r#"{"refiner":{"saddle_point":{"radius":3,"max_offset":1.0}}}"#,
                CornerRefiner::SaddlePoint(SaddlePointRefiner {
                    radius: Some(3),
                    max_offset: Some(1.0),
                    ..SaddlePointRefiner::default()
                }),
            ),
            (
                r#"{"refiner":{"radon":{"max_distance_px":1.5}}}"#,
                CornerRefiner::Radon(RadonRefiner {
                    max_distance_px: Some(1.5),
                    ..RadonRefiner::default()
                }),
            ),
        ] {
            let cfg: ChessCornersConfig = serde_json::from_str(json).unwrap();
            assert_eq!(cfg.refiner, Some(refiner));
            assert_eq!(serde_json::to_string(&cfg).unwrap(), json);
        }
        assert!(
            serde_json::from_str::<ChessCornersConfig>(r#"{"refiner":{"saddle_point":{"r":1}}}"#)
                .is_err(),
            "an unknown key is refused"
        );
        assert!(serde_json::from_str::<ChessCornersConfig>(r#"{"refiner":"saddle"}"#).is_err());
    }
}
