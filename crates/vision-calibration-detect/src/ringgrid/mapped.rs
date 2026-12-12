//! The ring-grid detection through a lens model
//! ([`DetectorConfig::detect_with_mapper`](crate::DetectorConfig::detect_with_mapper)).

use ringgrid::{Detector as RinggridDetectorImpl, MarkerScalePrior};

use super::{RinggridConfig, backend_error, collect, configured_detector};
use crate::detail::DetectionDetail;
use crate::{DetectError, PixelMapper};

/// [`detect_detailed`] through `mapper`'s lens model.
///
/// `ringgrid` runs a mapped detection at one marker-scale prior, seeded by
/// a single-scale pass in image pixels, and fits the markers in the working
/// frame. A first, plain detection (the one [`detect_detailed`] makes)
/// measures the markers; the mapped detection then runs at the scale
/// priors [`mapped_scale_priors`] derives from them, and [`merged`] joins
/// the results. An image without a marker in the first detection has the
/// first detection's (empty) result.
pub(crate) fn detect_detailed_with_mapper(
    cfg: &RinggridConfig,
    luma: &image::GrayImage,
    mapper: &dyn PixelMapper,
) -> Result<DetectionDetail, DetectError> {
    let (detector, dots_mm, wants_covariance) = configured_detector(cfg, None)?;
    let probe = detector.detect_adaptive(luma).map_err(backend_error)?;
    let priors = mapped_scale_priors(&probe, mapper, luma, cfg)?;
    if priors.is_empty() {
        // No marker to measure the scale from: the plain detection is the
        // result (it found no marker either).
        return Ok(collect(cfg, &probe, &dots_mm, wants_covariance, None));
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

/// How much wider than a measured range of outer diameters a mapped
/// detection searches, each way.
const SCALE_MARGIN: f64 = 1.25;

/// The outer diameters, px, of the markers `probe` measured: in the image,
/// and in `mapper`'s working frame (each ellipse's axis end points mapped;
/// undoing a barrel distortion enlarges the markers away from the centre).
fn measured_diameters(
    probe: &ringgrid::DetectionResult,
    mapper: &dyn PixelMapper,
) -> (Vec<f64>, Vec<f64>) {
    let mut image = Vec::new();
    let mut working = Vec::new();
    for e in probe
        .detected_markers
        .iter()
        .filter_map(|m| m.ellipse_outer.as_ref())
    {
        let (sin, cos) = e.angle.sin_cos();
        for (half, (dx, dy)) in [(e.a, (cos, sin)), (e.b, (-sin, cos))] {
            if !(half.is_finite() && half > 0.0) {
                continue;
            }
            image.push(2.0 * half);
            let end =
                |s: f64| mapper.image_to_working([e.cx + s * half * dx, e.cy + s * half * dy]);
            if let (Some(p), Some(q)) = (end(1.0), end(-1.0)) {
                let d = (p[0] - q[0]).hypot(p[1] - q[1]);
                if d.is_finite() && d > 0.0 {
                    working.push(d);
                }
            }
        }
    }
    (image, working)
}

/// The marker-scale priors the mapped detection runs at.
///
/// One prior serves both of `ringgrid`'s mapped stages: its seeding pass
/// detects in image pixels, its fits run in the working frame. The priors
/// are the measured range of outer diameters in the image and in the
/// working frame, each widened by [`SCALE_MARGIN`], and `ringgrid`'s
/// two-tier bracket around the image median: a single prior on a board
/// seen at a wide range of marker sizes seeds fewer markers than the
/// adaptive detection finds. Empty without a measured marker.
fn mapped_scale_priors(
    probe: &ringgrid::DetectionResult,
    mapper: &dyn PixelMapper,
    luma: &image::GrayImage,
    cfg: &RinggridConfig,
) -> Result<Vec<MarkerScalePrior>, DetectError> {
    let (mut image, mut working) = measured_diameters(probe, mapper);
    if image.is_empty() {
        return Ok(Vec::new());
    }
    image.sort_by(f64::total_cmp);
    working.sort_by(f64::total_cmp);
    let widened = |d: &[f64]| {
        MarkerScalePrior::new(
            (d[0] / SCALE_MARGIN) as f32,
            (d[d.len() - 1] * SCALE_MARGIN) as f32,
        )
    };
    let mut priors = vec![widened(&image)];
    if !working.is_empty() {
        priors.push(widened(&working));
    }
    let median = image[image.len() / 2] as f32;
    priors.extend(
        RinggridDetectorImpl::new(cfg.board_layout()?)
            .adaptive_tiers(luma, Some(median))
            .tiers()
            .iter()
            .map(|tier| tier.prior),
    );
    Ok(priors)
}

/// The largest distance, px in the homography's frame (the working frame
/// of a mapped detection), between a marker added in [`merged`] and where
/// the base result's homography puts its board position.
const MERGE_MODEL_TOL_PX: f64 = 3.0;

/// The fewest board-placed markers a base result must have for [`merged`]
/// to add to it: below this its homography and its marker spacing do not
/// check a candidate.
const MERGE_MIN_BASE_MARKERS: usize = 4;

/// The revision of the mapped detection's algorithm, folded into the
/// cache key of every detection through a lens
/// ([`CacheKey::for_mapped_detection`](crate::CacheKey::for_mapped_detection)),
/// so a cache filled by an earlier revision is not served. Bump it with
/// any change to what a mapped detection returns for the same image and
/// lens: the scale priors ([`mapped_scale_priors`], [`SCALE_MARGIN`]), the
/// merge rules ([`merged`], [`MERGE_MODEL_TOL_PX`],
/// [`MERGE_MIN_BASE_MARKERS`]), or the order the priors run in.
pub(crate) const MAPPED_REVISION: u32 = 1;

/// One result of the mapped detections at several scale priors, given in
/// the priors' order: the first of those that placed the most markers on
/// the board, with board-placed markers only the others found added, first
/// come first served per board position, in the priors' order.
///
/// A marker is added only where the base can check it: the base has a
/// homography in the working frame and at least
/// [`MERGE_MIN_BASE_MARKERS`] placed markers, and the marker has its
/// working-frame centre; otherwise the base is returned unchanged. It is
/// added when its board position is new, its image centre is more than
/// half the base's marker spacing from every base marker (a run anchored a
/// lattice step off, or a misdecoded marker, names a new board position at
/// a marker the base already has), and its working centre is within
/// [`MERGE_MODEL_TOL_PX`] of the base homography's prediction.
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
    // `remove` keeps the others in the priors' order.
    let mut base = results.remove(best);
    let homography = match (base.homography, base.homography_frame) {
        (Some(h), ringgrid::DetectionFrame::Working) => h,
        _ => return base,
    };
    let mut placed_markers: Vec<([f64; 2], [f64; 2])> = base
        .detected_markers
        .iter()
        .filter_map(|m| m.board_xy_mm.map(|xy| (xy, m.center)))
        .collect();
    if placed_markers.len() < MERGE_MIN_BASE_MARKERS {
        return base;
    }
    let half_spacing = 0.5 * marker_spacing(&placed_markers);
    for other in results {
        for marker in other.detected_markers {
            let (Some(xy), Some(working)) = (marker.board_xy_mm, marker.center_mapped) else {
                continue;
            };
            let new_position = placed_markers.iter().all(|(b, _)| *b != xy);
            let clear = placed_markers.iter().all(|(_, c)| {
                (c[0] - marker.center[0]).hypot(c[1] - marker.center[1]) > half_spacing
            });
            let on_model = project(&homography, xy).is_some_and(|p| {
                (p[0] - working[0]).hypot(p[1] - working[1]) <= MERGE_MODEL_TOL_PX
            });
            if new_position && clear && on_model {
                placed_markers.push((xy, marker.center));
                base.detected_markers.push(marker);
            }
        }
    }
    base
}

/// The median distance, image px, from each of `markers`' centres to its
/// nearest neighbour; 0 with fewer than two ([`merged`] asks for
/// [`MERGE_MIN_BASE_MARKERS`]).
fn marker_spacing(markers: &[([f64; 2], [f64; 2])]) -> f64 {
    let mut nearest: Vec<f64> = markers
        .iter()
        .enumerate()
        .filter_map(|(i, (_, a))| {
            markers
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, (_, b))| (a[0] - b[0]).hypot(a[1] - b[1]))
                .min_by(f64::total_cmp)
        })
        .collect();
    if nearest.is_empty() {
        return 0.0;
    }
    nearest.sort_by(f64::total_cmp);
    nearest[nearest.len() / 2]
}

/// `h` applied to `xy`; `None` at infinity.
fn project(h: &[[f64; 3]; 3], [x, y]: [f64; 2]) -> Option<[f64; 2]> {
    let w = h[2][0] * x + h[2][1] * y + h[2][2];
    (w.abs() > f64::EPSILON).then(|| {
        [
            (h[0][0] * x + h[0][1] * y + h[0][2]) / w,
            (h[1][0] * x + h[1][1] * y + h[1][2]) / w,
        ]
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use ringgrid::{DetectedMarker, DetectionResult, Ellipse};

    /// A marker at board position `xy` (mm), image centre `c`, working
    /// centre `w`.
    fn marker(xy: [f64; 2], c: [f64; 2], w: Option<[f64; 2]>) -> DetectedMarker {
        let mut m = DetectedMarker::default();
        m.board_xy_mm = Some(xy);
        m.center = c;
        m.center_mapped = w;
        m
    }

    /// A result of markers on a 20 mm grid seen at 2 px/mm (40 px pitch),
    /// working frame = image frame, homography board mm → working px.
    fn grid(cells: &[(i32, i32)]) -> DetectionResult {
        let mut r = DetectionResult::default();
        r.homography = Some([[2.0, 0.0, 100.0], [0.0, 2.0, 50.0], [0.0, 0.0, 1.0]]);
        r.homography_frame = ringgrid::DetectionFrame::Working;
        for &(i, j) in cells {
            let xy = [20.0 * f64::from(i), 20.0 * f64::from(j)];
            let px = [100.0 + 2.0 * xy[0], 50.0 + 2.0 * xy[1]];
            r.detected_markers.push(marker(xy, px, Some(px)));
        }
        r
    }

    #[test]
    fn merge_keeps_the_most_placed_result_and_adds_consistent_markers() {
        let base = grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        let other = grid(&[(0, 0), (2, 1)]);
        let out = merged(vec![other, base]);
        let mut xy: Vec<[f64; 2]> = out
            .detected_markers
            .iter()
            .filter_map(|m| m.board_xy_mm)
            .collect();
        xy.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(xy.len(), 6, "{xy:?}");
        assert!(xy.contains(&[40.0, 20.0]));
    }

    /// A run anchored one lattice step off names a new board position at a
    /// marker the base already has: dropped by the spacing check alone (its
    /// working centre is where the base homography puts that position).
    #[test]
    fn merge_drops_a_marker_on_top_of_a_base_marker() {
        let base = grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        let mut other = DetectionResult::default();
        // Board (3, 0) claimed at the image position of base's (2, 0).
        other
            .detected_markers
            .push(marker([60.0, 0.0], [180.0, 50.0], Some([220.0, 50.0])));
        let out = merged(vec![base, other]);
        assert_eq!(out.detected_markers.len(), 5);
        // At its own image position it is added.
        let base = grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        let mut other = DetectionResult::default();
        other
            .detected_markers
            .push(marker([60.0, 0.0], [220.0, 50.0], Some([220.0, 50.0])));
        assert_eq!(merged(vec![base, other]).detected_markers.len(), 6);
    }

    /// Without a homography the base cannot check a candidate: nothing is
    /// merged.
    #[test]
    fn merge_without_a_base_homography_adds_nothing() {
        let mut base = grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        base.homography = None;
        let other = grid(&[(2, 1)]);
        assert_eq!(merged(vec![base, other]).detected_markers.len(), 5);
    }

    /// Below `MERGE_MIN_BASE_MARKERS` placed markers the spacing is not
    /// measured: nothing is merged.
    #[test]
    fn merge_onto_a_sparse_base_adds_nothing() {
        let base = grid(&[(0, 0), (1, 0), (2, 0)]);
        let other = grid(&[(2, 1)]);
        assert_eq!(merged(vec![base, other]).detected_markers.len(), 3);
    }

    /// A candidate without its working-frame centre cannot be checked
    /// against the base homography: not merged.
    #[test]
    fn merge_drops_a_candidate_without_a_mapped_centre() {
        let base = grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        let mut other = DetectionResult::default();
        other
            .detected_markers
            .push(marker([40.0, 20.0], [180.0, 90.0], None));
        assert_eq!(merged(vec![base, other]).detected_markers.len(), 5);
    }

    /// Merging is first come per board position in the priors' order, and
    /// the same inputs give the same output: of two later results that
    /// both place board (2, 1), within the tolerance, the earlier one's
    /// marker is kept, wherever the base sits among them.
    #[test]
    fn merge_is_first_come_in_the_priors_order() {
        let base = || grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        let at = |w: [f64; 2]| {
            let mut r = DetectionResult::default();
            r.detected_markers.push(marker([40.0, 20.0], w, Some(w)));
            r
        };
        let (a, b) = ([181.0, 90.0], [179.0, 91.0]);
        let added = |out: &DetectionResult| out.detected_markers.last().unwrap().center;
        // The base first: the others keep their order after it.
        let out = merged(vec![base(), at(a), at(b)]);
        assert_eq!(out.detected_markers.len(), 6);
        assert_eq!(added(&out), a);
        let again = merged(vec![base(), at(a), at(b)]);
        assert_eq!(added(&again), a);
        assert_eq!(
            merged(vec![base(), at(b), at(a)])
                .detected_markers
                .last()
                .unwrap()
                .center,
            b
        );
        // The base in the middle: the earlier prior's marker still wins.
        assert_eq!(added(&merged(vec![at(b), base(), at(a)])), b);
    }

    /// A misdecoded marker off the base's homography: dropped by the model
    /// check, though its image position is free.
    #[test]
    fn merge_drops_a_marker_off_the_base_model() {
        let base = grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        let mut other = DetectionResult::default();
        // Board (2, 1) predicts working (180, 90); found at (190, 92).
        other
            .detected_markers
            .push(marker([40.0, 20.0], [190.0, 92.0], Some([190.0, 92.0])));
        let out = merged(vec![base, other]);
        assert_eq!(out.detected_markers.len(), 5);
        // Within the tolerance it is added.
        let base = grid(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]);
        let mut other = DetectionResult::default();
        other
            .detected_markers
            .push(marker([40.0, 20.0], [181.0, 91.0], Some([181.0, 91.0])));
        assert_eq!(merged(vec![base, other]).detected_markers.len(), 6);
    }

    /// A lens that doubles distances from (100, 100) in the working frame.
    struct Doubling;
    impl PixelMapper for Doubling {
        fn image_to_working(&self, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
            Some([100.0 + 2.0 * (x - 100.0), 100.0 + 2.0 * (y - 100.0)])
        }
        fn working_to_image(&self, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
            Some([100.0 + 0.5 * (x - 100.0), 100.0 + 0.5 * (y - 100.0)])
        }
    }

    /// The priors cover the measured diameters in the image and, through
    /// the lens, in the working frame; none without a measured marker.
    #[test]
    fn scale_priors_cover_both_frames() {
        let cfg = RinggridConfig::new(0.02, 5, 5, 0.006, 0.003, 0.001);
        let luma = image::GrayImage::new(64, 64);
        let mut probe = DetectionResult::default();
        assert!(
            mapped_scale_priors(&probe, &Doubling, &luma, &cfg)
                .unwrap()
                .is_empty()
        );
        for (a, b) in [(10.0, 8.0), (20.0, 18.0)] {
            let mut m = DetectedMarker::default();
            m.ellipse_outer = Some(Ellipse {
                cx: 100.0,
                cy: 100.0,
                a,
                b,
                angle: 0.3,
            });
            probe.detected_markers.push(m);
        }
        let priors = mapped_scale_priors(&probe, &Doubling, &luma, &cfg).unwrap();
        let (lo, hi) = (
            |p: &MarkerScalePrior| p.diameter_min_px,
            |p: &MarkerScalePrior| p.diameter_max_px,
        );
        // Image: diameters 16..40, widened by 1.25.
        assert!((lo(&priors[0]) - 12.8).abs() < 1e-3 && (hi(&priors[0]) - 50.0).abs() < 1e-3);
        // Working: doubled.
        assert!((lo(&priors[1]) - 25.6).abs() < 1e-3 && (hi(&priors[1]) - 100.0).abs() < 1e-3);
        assert!(priors.len() >= 3);
    }
}
