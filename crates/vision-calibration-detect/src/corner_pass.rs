//! The corner pass of the chessboard-like detectors: the corner cloud a
//! board is labelled from, as [`ChessCornersConfig`] describes it.
//!
//! One `chess-corners` detection finds and places the corners, unless the
//! override asks for ChESS located by Radon ([`CornerRefiner::RadonLocator`]):
//! then a second, whole-image Radon detection places the corners the first
//! one found. `chess-corners` has no such stage of its own; it lives here.

use std::collections::HashMap;

use calib_targets::chessboard::{self, ChessCorner, CornerFrame};
use calib_targets::core::{DetectorConfig, GrayImageView};

use crate::DetectError;
use crate::chess_options::{
    ChessCornersConfig, CornerRefiner, UnmatchedCorner, chess_config_for_override, radon_config,
    radon_locator_settings, saddle_point_for_upscale,
};
use crate::detail::{PointRejection, RejectedPoint};

/// The narrowest image with a corner response: the ChESS ring samples 5 px
/// to each side of a pixel.
const MIN_SIDE_PX: usize = 11;

/// What a corner pass runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CornerPass {
    /// The corner detector: it finds the corners, and places them unless
    /// `locator` is set.
    pub finder: DetectorConfig,
    /// Whether the finder runs on the image upscaled twice ([`upscale_2x`]).
    /// Its settings then count that copy's pixels, the corners stay the
    /// image's. `chess-corners`' own upscale stage does not serve here: its
    /// refiner fits the image as given, on fewer samples.
    pub upscale_2x: bool,
    /// The Radon detection that places the finder's corners.
    pub locator: Option<RadonPass>,
}

/// The Radon detection of [`CornerRefiner::RadonLocator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RadonPass {
    /// The Radon detector, with the finder's uncertainty setting.
    pub config: DetectorConfig,
    /// How far a Radon corner may lie from the corner it places, pixels.
    pub max_distance_px: f32,
    /// What happens to a corner left without a Radon corner.
    pub on_unmatched: UnmatchedCorner,
}

/// A frame's corner cloud, with the image noise σ its covariances were
/// computed with (`None` when they carry none).
#[derive(Debug, Clone)]
pub(crate) struct Corners {
    /// The corners, in the finder's order.
    pub corners: Vec<ChessCorner>,
    /// The noise σ, gray levels.
    pub noise_sigma: Option<f32>,
    /// The corners the Radon locator dropped, at their ChESS position, in
    /// the finder's order.
    pub unlocated: Vec<ChessCorner>,
}

impl Corners {
    /// The dropped corners as the detection detail reports them.
    pub(crate) fn unlocated_rejections(&self) -> Vec<RejectedPoint> {
        self.unlocated
            .iter()
            .map(|c| RejectedPoint {
                image_xy: [f64::from(c.position.x), f64::from(c.position.y)],
                reason: PointRejection::Unlocated {
                    strength: f64::from(c.strength),
                },
                world_xyz: None,
                grid: None,
                id: None,
            })
            .collect()
    }
}

impl CornerPass {
    /// Lower the override.
    ///
    /// # Errors
    ///
    /// As [`chess_config_for_override`].
    #[allow(deprecated, reason = "a deprecated corner option still runs")]
    pub(crate) fn new(override_cfg: Option<ChessCornersConfig>) -> Result<Self, DetectError> {
        let finder = chess_config_for_override(override_cfg)?;
        let locator = match override_cfg.and_then(|cfg| cfg.refiner) {
            Some(CornerRefiner::RadonLocator(radon)) => {
                let (max_distance_px, threshold, on_unmatched) = radon_locator_settings(radon)?;
                let mut config = radon_config().with_threshold(threshold);
                config.uncertainty = finder.uncertainty;
                Some(RadonPass {
                    config,
                    max_distance_px,
                    on_unmatched,
                })
            }
            _ => None,
        };
        Ok(Self {
            finder,
            upscale_2x: false,
            locator,
        })
    }

    /// The same pass with its finder on the image upscaled twice, its pixel
    /// quantities rescaled so that they stay the input image's. For a ChESS
    /// finder; Radon supersamples the image itself.
    pub(crate) fn upscaled(mut self) -> Self {
        self.upscale_2x = true;
        saddle_point_for_upscale(&mut self.finder, 2);
        self
    }

    /// The corner cloud of `image`: empty when a side of it is under
    /// [`MIN_SIDE_PX`].
    pub(crate) fn detect(&self, image: &GrayImageView<'_>) -> Corners {
        if image.width.min(image.height) < MIN_SIDE_PX {
            return Corners {
                corners: Vec::new(),
                noise_sigma: None,
                unlocated: Vec::new(),
            };
        }
        let frame = self.find(image);
        let Some(locator) = &self.locator else {
            return Corners {
                corners: frame.corners,
                noise_sigma: frame.noise_sigma,
                unlocated: Vec::new(),
            };
        };
        let radon = chessboard::detect_corner_frame(image, &locator.config);
        let located = locate(&frame.corners, &radon.corners, locator.max_distance_px);
        let (corners, unlocated) = match locator.on_unmatched {
            UnmatchedCorner::KeepChess => (located.all, Vec::new()),
            UnmatchedCorner::Drop => (located.located, located.unlocated),
        };
        Corners {
            corners,
            // The located corners' covariances are the Radon detection's;
            // both detections estimate σ from the same image.
            noise_sigma: radon.noise_sigma.or(frame.noise_sigma),
            unlocated,
        }
    }

    /// The finder's corners, in `image`'s pixels.
    fn find(&self, image: &GrayImageView<'_>) -> CornerFrame {
        if !self.upscale_2x {
            return chessboard::detect_corner_frame(image, &self.finder);
        }
        let copy = GrayImageView {
            data: &upscale_2x(image),
            width: 2 * image.width,
            height: 2 * image.height,
        };
        let mut frame = chessboard::detect_corner_frame(&copy, &self.finder);
        for corner in &mut frame.corners {
            // Pixel centres at integers: the copy's `u` is `(u + 0.5) / 2 -
            // 0.5` of the image. Directions and the response are kept.
            corner.position.x = 0.5 * corner.position.x - 0.25;
            corner.position.y = 0.5 * corner.position.y - 0.25;
        }
        frame
    }
}

/// `image` upscaled twice in each direction, bilinearly with half-pixel
/// centres (OpenCV's `INTER_LINEAR`), edge pixels repeated: each pixel of
/// the copy lies a quarter pixel from its nearest pixel of the image in both
/// directions, so the weights are 9, 3, 3 and 1 sixteenths.
fn upscale_2x(image: &GrayImageView<'_>) -> Vec<u8> {
    let (w, h) = (image.width, image.height);
    // The nearest and the second nearest pixel of the image along one axis.
    let neighbours = |i: usize, n: usize| {
        let near = i / 2;
        let far = if i % 2 == 0 {
            near.saturating_sub(1)
        } else {
            (near + 1).min(n - 1)
        };
        (near, far)
    };
    let columns: Vec<_> = (0..2 * w).map(|x| neighbours(x, w)).collect();
    let mut out = Vec::with_capacity(4 * w * h);
    for y in 0..2 * h {
        let (near, far) = neighbours(y, h);
        let row = |r: usize| &image.data[r * w..(r + 1) * w];
        let (near, far) = (row(near), row(far));
        out.extend(columns.iter().map(|&(x, x_far)| {
            let at = |row: &[u8], x: usize| u32::from(row[x]);
            let sum = 9 * at(near, x) + 3 * (at(near, x_far) + at(far, x)) + at(far, x_far);
            // At most 255, as the weights sum to 16.
            ((sum + 8) >> 4) as u8
        }));
    }
    out
}

/// [`locate`]'s result, each list in `found`'s order.
#[derive(Debug, Clone, Default)]
pub(crate) struct Located {
    /// The corners a Radon corner placed.
    pub located: Vec<ChessCorner>,
    /// The others, as they were found.
    pub unlocated: Vec<ChessCorner>,
    /// Every corner: the placed ones placed, the others as found.
    pub all: Vec<ChessCorner>,
}

/// Each corner of `found` at the position (and with the covariance) of the
/// nearest corner of `radon` within `max_distance` pixels, keeping its own
/// grid directions and strength. Among equally near Radon corners the first
/// in `radon`'s order. A Radon corner places one corner only: when it is the
/// nearest of several, the nearest of them keeps it (the first on a tie) and
/// the others stay unlocated, so no two located corners share a position.
pub(crate) fn locate(found: &[ChessCorner], radon: &[ChessCorner], max_distance: f32) -> Located {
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
    let mut out = Located::default();
    for (k, (c, choice)) in found.iter().zip(&nearest).enumerate() {
        match *choice {
            Some((_, i)) if owner[&i].1 == k => {
                let mut placed = *c;
                placed.position = radon[i].position;
                placed.position_covariance = radon[i].position_covariance;
                out.located.push(placed);
                out.all.push(placed);
            }
            _ => {
                out.unlocated.push(*c);
                out.all.push(*c);
            }
        }
    }
    out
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
    #![allow(deprecated, reason = "the deprecated corner options stay tested")]

    use super::*;
    use crate::chess_options::{RadonLocator, SaddlePointRefiner, chess_config};
    use calib_targets::core::PositionCovariance;
    use calib_targets::detect::ImageRefiner;
    use chess_corners::DetectionStrategy;

    /// Each pixel of the copy is 9, 3, 3 and 1 sixteenths of the pixels
    /// around it, the edge pixels repeated, halves rounded up.
    #[test]
    fn upscale_2x_interpolates_between_pixel_centres() {
        let image = GrayImageView {
            data: &[0, 16, 160, 255],
            width: 2,
            height: 2,
        };
        #[rustfmt::skip]
        let expected = [
            0, 4, 12, 16,
            40, 49, 67, 76, // 48.94, 66.81 and 75.75
            120, 139, 176, 195,
            160, 184, 231, 255,
        ];
        assert_eq!(upscale_2x(&image), expected);
        let pixel = GrayImageView {
            data: &[7],
            width: 1,
            height: 1,
        };
        assert_eq!(upscale_2x(&pixel), [7; 4]);
    }

    /// The upscaled pass reports the same corners as the plain one, in the
    /// image's pixels: no shift by the copy's quarter pixel.
    #[test]
    fn the_upscaled_pass_reports_the_corners_in_the_images_pixels() {
        let board = image::GrayImage::from_fn(160, 120, |x, y| {
            image::Luma([if (x / 20 + y / 20) % 2 == 0 { 40 } else { 210 }])
        });
        let image = subpixel_shifted(&board, [0.3, 0.6]);
        let view = GrayImageView {
            data: image.as_raw(),
            width: 160,
            height: 120,
        };
        let refiner = Some(CornerRefiner::SaddlePoint(SaddlePointRefiner::new()));
        let pass = CornerPass::new(Some(ChessCornersConfig {
            refiner,
            ..ChessCornersConfig::default()
        }))
        .unwrap()
        .upscaled();
        let corners = pass.detect(&view).corners;
        assert_eq!(corners.len(), 7 * 5);
        for c in &corners {
            // Cell borders lie at 20 k - 0.5 before the shift.
            for (x, shift) in [(c.position.x, 0.3), (c.position.y, 0.6)] {
                let truth = ((x + 0.5 + shift) / 20.0).round() * 20.0 - 0.5 - shift;
                assert!((x - truth).abs() < 0.05, "{x} against {truth}");
            }
        }
    }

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
    fn locate_moves_to_the_nearest_radon_corner_and_sets_aside_the_unconfirmed() {
        let mut first = corner(10.0, 10.0, 50.0);
        first.axes[0].angle = 0.25;
        let found = [first, corner(20.0, 20.0, 60.0), corner(30.0, 30.0, 70.0)];
        let mut nearest = corner(10.2, 10.1, 2.0e6);
        nearest.position_covariance = Some(PositionCovariance::new(0.01, 0.0, 0.02));
        let radon = [
            corner(10.4, 10.0, 1.0e6),
            nearest,
            // Too far from (20, 20).
            corner(21.5, 20.0, 1.0e6),
            // Across a bucket boundary from (30, 30).
            corner(29.6, 29.7, 1.0e6),
        ];
        let out = locate(&found, &radon, 1.0);
        assert_eq!(out.located.len(), 2);
        assert_eq!(xy(&out.located[0]), [10.2, 10.1]);
        assert_eq!(out.located[0].strength, 50.0, "the ChESS strength stays");
        assert_eq!(out.located[0].axes, first.axes, "the ChESS axes stay");
        assert_eq!(
            out.located[0].position_covariance,
            Some(PositionCovariance::new(0.01, 0.0, 0.02)),
            "the Radon covariance is taken"
        );
        assert_eq!(xy(&out.located[1]), [29.6, 29.7]);
        assert_eq!(out.located[1].strength, 70.0);
        assert_eq!(out.unlocated, vec![found[1]]);
        assert_eq!(
            out.all.iter().map(xy).collect::<Vec<_>>(),
            vec![[10.2, 10.1], [20.0, 20.0], [29.6, 29.7]],
            "every corner in the finder's order"
        );
    }

    #[test]
    fn equally_near_radon_corners_resolve_to_the_first() {
        let found = [corner(5.0, 5.0, 1.0)];
        let radon = [corner(5.5, 5.0, 1.0), corner(4.5, 5.0, 1.0)];
        assert_eq!(xy(&locate(&found, &radon, 1.0).located[0]), [5.5, 5.0]);
    }

    #[test]
    fn a_radon_corner_places_one_corner_only() {
        // Both corners choose the one Radon corner; the nearer keeps it.
        let found = [corner(5.0, 5.0, 1.0), corner(5.6, 5.0, 2.0)];
        let radon = [corner(5.5, 5.0, 1.0)];
        let out = locate(&found, &radon, 1.0);
        assert_eq!(out.located.len(), 1);
        assert_eq!(out.located[0].strength, 2.0);
        assert_eq!(out.unlocated, vec![found[0]]);
        // On a tie the first keeps it.
        let found = [corner(5.0, 5.0, 1.0), corner(6.0, 5.0, 2.0)];
        let out = locate(&found, &radon, 1.0);
        assert_eq!(out.located.len(), 1);
        assert_eq!(out.located[0].strength, 1.0);
        assert_eq!(out.unlocated, vec![found[1]]);
    }

    #[test]
    fn unlocated_corners_become_rejections_at_their_chess_position() {
        let corners = Corners {
            corners: Vec::new(),
            noise_sigma: None,
            unlocated: vec![corner(3.5, 4.25, 42.0)],
        };
        let rejected = corners.unlocated_rejections();
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].image_xy, [3.5, 4.25]);
        assert_eq!(
            rejected[0].reason,
            PointRejection::Unlocated { strength: 42.0 }
        );
        assert_eq!(
            serde_json::to_value(&rejected[0].reason).unwrap(),
            serde_json::json!({"kind": "unlocated", "strength": 42.0})
        );
    }

    #[test]
    fn the_pass_lowers_each_refiner() {
        let plain = CornerPass::new(None).unwrap();
        assert_eq!(plain.finder, chess_config());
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
        assert_eq!(sp.max_offset, SaddlePointRefiner::DEFAULT_MAX_OFFSET);
        assert_eq!(sp.det_margin, SaddlePointRefiner::DEFAULT_DET_MARGIN);
        assert_eq!(sp.min_abs_det, SaddlePointRefiner::DEFAULT_MIN_ABS_DET);

        let radon = CornerPass::new(Some(ChessCornersConfig {
            refiner: Some(CornerRefiner::RadonLocator(RadonLocator::default())),
            ..ChessCornersConfig::default()
        }))
        .unwrap();
        assert_eq!(radon.finder, chess_config());
        let locator = radon.locator.expect("a Radon locator");
        assert!(matches!(
            locator.config.strategy,
            DetectionStrategy::Radon(_)
        ));
        assert_eq!(locator.config.refiner, None, "Radon's own peak fit");
        assert_eq!(locator.config.threshold, 0.05);
        assert_eq!(locator.max_distance_px, 1.0);
        assert_eq!(locator.on_unmatched, UnmatchedCorner::Drop);
    }

    #[test]
    fn invalid_refiners_are_rejected() {
        let saddle = |f: fn(&mut SaddlePointRefiner)| {
            let mut s = SaddlePointRefiner::default();
            f(&mut s);
            CornerRefiner::SaddlePoint(s)
        };
        let radon = |f: fn(&mut RadonLocator)| {
            let mut r = RadonLocator::default();
            f(&mut r);
            CornerRefiner::RadonLocator(r)
        };
        let bad = [
            saddle(|s| s.radius = Some(0)),
            saddle(|s| s.radius = Some(17)),
            saddle(|s| s.radius = Some(u32::MAX)),
            saddle(|s| s.max_offset = Some(f32::NAN)),
            saddle(|s| s.max_offset = Some(-0.1)),
            saddle(|s| s.max_offset = Some(16.6)),
            saddle(|s| s.det_margin = Some(-1.0)),
            saddle(|s| s.det_margin = Some(f32::INFINITY)),
            saddle(|s| s.min_abs_det = Some(f32::NAN)),
            radon(|r| r.max_distance_px = Some(0.0)),
            radon(|r| r.max_distance_px = Some(0.049)),
            radon(|r| r.max_distance_px = Some(4.01)),
            radon(|r| r.max_distance_px = Some(f32::NAN)),
            radon(|r| r.threshold_value = Some(0.0)),
            radon(|r| r.threshold_value = Some(1.5)),
        ];
        for refiner in bad {
            let err = CornerPass::new(Some(ChessCornersConfig {
                refiner: Some(refiner),
                ..ChessCornersConfig::default()
            }))
            .unwrap_err();
            assert!(matches!(err, DetectError::InvalidConfig(_)), "{err}");
        }
        let good = [
            saddle(|s| s.radius = Some(1)),
            saddle(|s| {
                s.radius = Some(16);
                s.max_offset = Some(16.5);
            }),
            saddle(|s| {
                s.max_offset = Some(0.0);
                s.det_margin = Some(0.0);
                s.min_abs_det = Some(0.0);
            }),
            radon(|r| r.max_distance_px = Some(0.05)),
            radon(|r| {
                r.max_distance_px = Some(4.0);
                r.threshold_value = Some(1.0);
            }),
        ];
        for refiner in good {
            CornerPass::new(Some(ChessCornersConfig {
                refiner: Some(refiner),
                ..ChessCornersConfig::default()
            }))
            .unwrap_or_else(|e| panic!("{refiner:?}: {e}"));
        }
        // Radon cannot locate Radon's own corners.
        let err = CornerPass::new(Some(ChessCornersConfig {
            strategy: Some(crate::CornerStrategy::Radon),
            refiner: Some(CornerRefiner::RadonLocator(RadonLocator::default())),
            ..ChessCornersConfig::default()
        }))
        .unwrap_err();
        assert!(err.to_string().contains("refiner.radon_locator"), "{err}");
    }

    /// Every validated refiner detects without a panic, at the extremes of
    /// its ranges, on an image smaller than the largest patch.
    #[test]
    fn the_range_extremes_detect_without_a_panic() {
        let mut img = image::GrayImage::new(24, 24);
        for (x, y, p) in img.enumerate_pixels_mut() {
            p.0 = [if (x / 6 + y / 6) % 2 == 0 { 30 } else { 220 }];
        }
        let view = calib_targets::detect::gray_view(&img);
        for (radius, max_offset, det) in [(1, 0.0, 0.0), (16, 16.5, 0.0), (16, 0.0, 1e30)] {
            for strategy in [None, Some(crate::CornerStrategy::Radon)] {
                let pass = CornerPass::new(Some(ChessCornersConfig {
                    strategy,
                    refiner: Some(CornerRefiner::SaddlePoint(SaddlePointRefiner {
                        radius: Some(radius),
                        max_offset: Some(max_offset),
                        det_margin: Some(det),
                        min_abs_det: Some(det),
                    })),
                    ..ChessCornersConfig::default()
                }))
                .unwrap();
                pass.detect(&view);
            }
        }
        for max_distance_px in [0.05, 4.0] {
            for on_unmatched in [UnmatchedCorner::Drop, UnmatchedCorner::KeepChess] {
                let pass = CornerPass::new(Some(ChessCornersConfig {
                    refiner: Some(CornerRefiner::RadonLocator(RadonLocator {
                        max_distance_px: Some(max_distance_px),
                        threshold_value: Some(1.0),
                        on_unmatched: Some(on_unmatched),
                    })),
                    ..ChessCornersConfig::default()
                }))
                .unwrap();
                pass.detect(&view);
            }
        }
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
                r#"{"refiner":{"radon_locator":{"max_distance_px":1.5,"threshold_value":0.1,"on_unmatched":"keep_chess"}}}"#,
                CornerRefiner::RadonLocator(RadonLocator {
                    max_distance_px: Some(1.5),
                    threshold_value: Some(0.1),
                    on_unmatched: Some(UnmatchedCorner::KeepChess),
                }),
            ),
        ] {
            let cfg: ChessCornersConfig = serde_json::from_str(json).unwrap();
            assert_eq!(cfg.refiner, Some(refiner));
            assert_eq!(serde_json::to_string(&cfg).unwrap(), json);
        }
        for refused in [
            r#"{"refiner":{"saddle_point":{"r":1}}}"#,
            r#"{"refiner":{"radon":{}}}"#,
            r#"{"refiner":{"radon_locator":{"threshold":0.1}}}"#,
            r#"{"refiner":{"radon_locator":{"on_unmatched":"keep"}}}"#,
        ] {
            assert!(
                serde_json::from_str::<ChessCornersConfig>(refused).is_err(),
                "{refused}"
            );
        }
        // A bare name is refused with the table spelling.
        for name in ["saddle_point", "radon_locator"] {
            let err =
                serde_json::from_str::<ChessCornersConfig>(&format!(r#"{{"refiner":"{name}"}}"#))
                    .unwrap_err()
                    .to_string();
            assert!(err.contains(&format!(r#"{{"{name}": {{}}}}"#)), "{err}");
        }
        let err = serde_json::from_str::<ChessCornersConfig>(r#"{"refiner":"saddle"}"#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown refiner"), "{err}");
    }
}
