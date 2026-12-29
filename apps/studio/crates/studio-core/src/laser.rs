//! The app's laser-line extractor: [`line_finder`](crate::line_finder) behind
//! the library's [`LaserPixelExtractor`] (ADR 0016).
//!
//! The published crates carry no extractor, so the pipeline's laser
//! converters take an injected one.

use vision_calibration::dataset::{LaserExtractionSpec, LaserScanAxis};
use vision_calibration::dataset_runner::{CalibrationConfig, LaserPixelExtractor};
use vision_calibration::detect::GrayImageView;

use crate::line_finder::{Image, LaserSide, Point, Scan, Settings, find};

/// Extracts the laser's line from the images of a flat target.
///
/// Of the manifest's `[laser]` settings it reads `scan_axis`. The edge
/// settings (`sigma`, `pos_thresh`, `neg_thresh`) are for an extractor with
/// fixed gray-level thresholds; this one measures the image's own noise.
#[derive(Debug, Clone, Copy)]
pub struct LineExtractor {
    side: LaserSide,
}

impl LineExtractor {
    /// The extractor for a run of `config`. Its lasers' positions, where the
    /// configuration states them, say on which side of the line a second one
    /// from a cover's top can lie.
    pub fn for_run(config: &CalibrationConfig, axis: LaserScanAxis) -> Self {
        let apexes: &[[f64; 3]] = match config {
            CalibrationConfig::RigLaserlineDevice(c) => &c.laser_apexes_cam,
            CalibrationConfig::RigHandeyeLaserline(c) => &c.laserline.laser_apexes_cam,
            CalibrationConfig::LaserlineDevice(c) => c.laser_apex.as_slice(),
            _ => &[],
        };
        Self {
            side: side_of(apexes, axis),
        }
    }
}

/// The side all of the `apexes` (camera frames) lie on across a line scanned
/// along `axis`. The extractor is not told which camera an image is from, so
/// lasers on different sides leave it unknown.
fn side_of(apexes: &[[f64; 3]], axis: LaserScanAxis) -> LaserSide {
    let across = match axis {
        LaserScanAxis::Cols => 1,
        LaserScanAxis::Rows => 0,
    };
    let all = |on: fn(f64) -> bool| !apexes.is_empty() && apexes.iter().all(|a| on(a[across]));
    if all(|v| v < 0.0) {
        LaserSide::Smaller
    } else if all(|v| v > 0.0) {
        LaserSide::Larger
    } else {
        LaserSide::Unknown
    }
}

impl LaserPixelExtractor for LineExtractor {
    fn name(&self) -> &str {
        // Part of the detection-cache key (`laser:<name>`): change the
        // version whenever the finder finds other points.
        match self.side {
            LaserSide::Smaller => "studio-line-v1-smaller",
            LaserSide::Larger => "studio-line-v1-larger",
            LaserSide::Unknown => "studio-line-v1",
        }
    }

    fn extract(
        &self,
        image: GrayImageView<'_>,
        spec: &LaserExtractionSpec,
    ) -> Result<Vec<[f64; 2]>, Box<dyn std::error::Error + Send + Sync>> {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let image = Image::new(width, height, image.pixels())
            .ok_or_else(|| format!("the image is not {width}x{height} bytes"))?;
        let scan = match spec.scan_axis {
            LaserScanAxis::Cols => Scan::Columns,
            LaserScanAxis::Rows => Scan::Rows,
        };
        Ok(find(image, &Settings::new(scan, self.side))
            .iter()
            .filter(|p| p.is_line())
            .map(|p: &Point| [p.x, p.y])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: LineExtractor = LineExtractor {
        side: LaserSide::Unknown,
    };

    #[test]
    fn the_lasers_positions_give_the_side_only_when_they_agree() {
        let (above, below) = ([0.0, -0.03, 0.01], [0.001, 0.03, 0.01]);
        let cols = LaserScanAxis::Cols;
        assert_eq!(side_of(&[above, above], cols), LaserSide::Smaller);
        assert_eq!(side_of(&[below], cols), LaserSide::Larger);
        assert_eq!(side_of(&[above, below], cols), LaserSide::Unknown);
        assert_eq!(side_of(&[], cols), LaserSide::Unknown);
        assert_eq!(side_of(&[below], LaserScanAxis::Rows), LaserSide::Larger);
        assert_eq!(side_of(&[above], LaserScanAxis::Rows), LaserSide::Unknown);
    }

    #[test]
    fn extracts_a_synthetic_stripe() {
        // Bright 3-px stripe, slightly slanted as on a flat target.
        let mut img = image::GrayImage::new(80, 48);
        for x in 5..75 {
            let y = 20 + x as i32 / 20;
            for dy in -1..=1 {
                img.put_pixel(x, (y + dy) as u32, image::Luma([220]));
            }
        }
        let dynamic = GrayImageView::new(img.width(), img.height(), img.as_raw()).unwrap();
        let points = PLAIN
            .extract(dynamic, &LaserExtractionSpec::default())
            .unwrap();
        assert!(points.len() >= 20, "got {} points", points.len());
        // One point per column at most, near the stripe centre.
        for p in &points {
            assert!((p[1] - 19.5 - p[0] / 20.0).abs() < 1.0, "outlier at {p:?}");
        }
    }

    /// A dimly lit chessboard with no laser on it: the thin slivers of its
    /// squares must not pass for a stripe, which would feed the plane fit
    /// points that are not on the plane.
    #[test]
    fn a_visible_target_without_a_stripe_is_not_a_laser() {
        let (width, height) = (720, 540);
        let (sin, cos) = 0.12f64.sin_cos();
        let img = image::GrayImage::from_fn(width, height, |x, y| {
            let (x, y) = (f64::from(x), f64::from(y));
            let u = ((cos * x + sin * y) / 45.0).floor() as i64;
            let v = ((cos * y - sin * x) / 45.0).floor() as i64;
            image::Luma([if (u + v) % 2 == 0 { 40 } else { 9 }])
        });
        let view = GrayImageView::new(width, height, img.as_raw()).unwrap();
        let points = PLAIN
            .extract(view, &LaserExtractionSpec::default())
            .unwrap();
        assert!(points.len() < 36, "{} of 720 columns", points.len());
    }

    #[test]
    fn rows_axis_scans_vertical_stripes() {
        // Bright vertical stripe → one detection per row.
        let mut img = image::GrayImage::new(48, 80);
        for y in 5..75 {
            for dx in -1i32..=1 {
                img.put_pixel((24 + dx) as u32, y, image::Luma([220]));
            }
        }
        let dynamic = GrayImageView::new(img.width(), img.height(), img.as_raw()).unwrap();
        let mut spec = LaserExtractionSpec::default();
        spec.scan_axis = LaserScanAxis::Rows;
        let points = PLAIN.extract(dynamic, &spec).unwrap();
        assert!(points.len() >= 20, "got {} points", points.len());
        for p in &points {
            assert!((p[0] - 24.0).abs() < 4.0, "outlier at {p:?}");
        }
    }
}
