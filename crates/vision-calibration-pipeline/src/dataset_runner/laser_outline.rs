//! Keeps laser points on the target: `[laser] target_margin_m`.
//!
//! A laser line may run on past the pattern onto what is not in its plane:
//! the frame of a display, the table behind a board. Those points would
//! enter the fit of the laser plane as if they lay on the target.
//!
//! Where a pixel lies on the target comes from the view's own features: a
//! homography from pixels to the target plane. So it needs no calibration,
//! and works alike for every laser workflow. The homography leaves lens
//! distortion out, which costs about a millimetre with the lenses measured so
//! far; the margin is meant to be larger than that error.

use vision_calibration_core::{CorrespondenceView, Pt2, Real};
use vision_geometry::homography::dlt_homography;

/// The rectangle, along the axes of the target frame, that holds every
/// feature detected in the run, widened by the margin.
pub(super) struct TargetOutline {
    min: Pt2,
    max: Pt2,
}

impl TargetOutline {
    /// The outline of all features of `views`; `None` when there are none.
    pub(super) fn new<'a>(
        views: impl IntoIterator<Item = &'a CorrespondenceView>,
        margin_m: Real,
    ) -> Option<Self> {
        let mut points = views
            .into_iter()
            .flat_map(|view| &view.points_3d)
            .map(|p| Pt2::new(p.x, p.y));
        let first = points.next()?;
        let (min, max) = points.fold((first, first), |(min, max), p| (min.inf(&p), max.sup(&p)));
        Some(Self {
            min: min.map(|c| c - margin_m),
            max: max.map(|c| c + margin_m),
        })
    }

    /// The `pixels` that lie on the target, in their order, placed by the
    /// features `view` holds of the same camera and pose. None when those do
    /// not determine the target's plane in the image.
    pub(super) fn keep(&self, view: &CorrespondenceView, pixels: &[Pt2]) -> Vec<Pt2> {
        let plane: Vec<Pt2> = view.points_3d.iter().map(|p| Pt2::new(p.x, p.y)).collect();
        let Ok(plane_from_image) = dlt_homography(&view.points_2d, &plane) else {
            return Vec::new();
        };
        // The sign of the homogeneous scale on the target's side of the
        // horizon; a pixel beyond the horizon does not see the plane.
        let scale = |p: &Pt2| (plane_from_image * p.to_homogeneous()).z;
        let side = scale(&view.points_2d[0]).signum();
        pixels
            .iter()
            .filter(|pixel| {
                let on_plane = plane_from_image * pixel.to_homogeneous();
                let (x, y) = (on_plane.x / on_plane.z, on_plane.y / on_plane.z);
                on_plane.z * side > 0.0
                    && (self.min.x..=self.max.x).contains(&x)
                    && (self.min.y..=self.max.y).contains(&y)
            })
            .copied()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::Pt3;

    /// A 0.1 m × 0.06 m board seen at an angle, and the pixel of a board point.
    fn board() -> (CorrespondenceView, impl Fn(Real, Real) -> Pt2) {
        let project = |x: Real, y: Real| {
            let depth = 0.5 + 0.6 * x + 0.2 * y;
            Pt2::new(320.0 + 900.0 * x / depth, 240.0 + 900.0 * y / depth)
        };
        let points: Vec<Pt3> = (0..6)
            .flat_map(|i| (0..4).map(move |j| Pt3::new(0.02 * i as Real, 0.02 * j as Real, 0.0)))
            .collect();
        let pixels = points.iter().map(|p| project(p.x, p.y)).collect();
        (CorrespondenceView::new(points, pixels).unwrap(), project)
    }

    #[test]
    fn points_past_the_margin_are_left_out() {
        let (view, project) = board();
        let outline = TargetOutline::new([&view], 0.005).unwrap();
        // Along a line that leaves the board at x = 0 and x = 0.1.
        let at = [-0.02, -0.006, -0.004, 0.0, 0.05, 0.1, 0.104, 0.106, 0.15];
        let pixels: Vec<Pt2> = at.iter().map(|x| project(*x, 0.03)).collect();
        assert_eq!(outline.keep(&view, &pixels), pixels[2..7]);
        // Across the other axis: the board ends at y = 0.06.
        let beside = [project(0.05, 0.064), project(0.05, 0.066)];
        assert_eq!(outline.keep(&view, &beside), beside[..1]);
    }

    #[test]
    fn the_outline_spans_every_view() {
        let (view, project) = board();
        let half: Vec<usize> = (0..view.points_3d.len())
            .filter(|i| view.points_3d[*i].x < 0.05)
            .collect();
        let part = CorrespondenceView::new(
            half.iter().map(|i| view.points_3d[*i]).collect(),
            half.iter().map(|i| view.points_2d[*i]).collect(),
        )
        .unwrap();
        // This camera sees the left half; another one saw the rest.
        let pixels = [project(0.09, 0.03)];
        let alone = TargetOutline::new([&part], 0.005).unwrap();
        assert!(alone.keep(&part, &pixels).is_empty());
        let both = TargetOutline::new([&part, &view], 0.005).unwrap();
        assert_eq!(both.keep(&part, &pixels), pixels);
    }

    #[test]
    fn a_pixel_beyond_the_horizon_is_not_on_the_target() {
        let (view, project) = board();
        let outline = TargetOutline::new([&view], 10.0).unwrap();
        // Behind the camera the projection's formula still gives a pixel.
        let behind = project(-0.9, 0.0);
        assert!(outline.keep(&view, &[behind]).is_empty());
    }

    #[test]
    fn features_on_one_line_place_nothing() {
        let points: Vec<Pt3> = (0..5)
            .map(|i| Pt3::new(0.01 * i as Real, 0.0, 0.0))
            .collect();
        let pixels: Vec<Pt2> = (0..5).map(|i| Pt2::new(10.0 * i as Real, 5.0)).collect();
        let view = CorrespondenceView::new(points, pixels.clone()).unwrap();
        let outline = TargetOutline::new([&view], 0.005).unwrap();
        assert!(outline.keep(&view, &pixels).is_empty());
    }

    #[test]
    fn no_features_give_no_outline() {
        assert!(TargetOutline::new(std::iter::empty(), 0.005).is_none());
    }
}
