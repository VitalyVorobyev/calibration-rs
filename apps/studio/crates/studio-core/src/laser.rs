//! `vision-metrology`-backed laser-line extraction (ADR 0016).
//!
//! The pipeline's laser converters take an injected
//! [`LaserPixelExtractor`], so the published crates carry no extractor.
//! The app's implementation lives here.

use vision_calibration::dataset::{LaserExtractionSpec, LaserScanAxis};
use vision_calibration::dataset_runner::LaserPixelExtractor;
use vision_calibration::detect::GrayImageView;
use vision_metrology::{
    Edge1DConfig, ImageView,
    laser::{ColAccess, LaserExtractConfig, LaserExtractTuning, LaserExtractor, ScanAxis},
};

/// Subpixel DoG-edge laser-line extractor wrapping
/// `vision_metrology::laser::LaserExtractor`.
pub struct VmLaserExtractor;

impl LaserPixelExtractor for VmLaserExtractor {
    fn name(&self) -> &str {
        // Part of the detection-cache key (`laser:<name>`); bump when
        // the wrapped extractor changes behaviour. vision-metrology 0.4.2
        // extracts what 0.1 did, so the cached lines stay valid.
        "vision-metrology-v0.1"
    }

    fn extract(
        &self,
        image: GrayImageView<'_>,
        spec: &LaserExtractionSpec,
    ) -> Result<Vec<[f64; 2]>, Box<dyn std::error::Error + Send + Sync>> {
        let width = image.width() as usize;
        let height = image.height() as usize;
        let view = ImageView::<u8>::from_slice(width, height, width, image.pixels()).map_err(
            |e| -> Box<dyn std::error::Error + Send + Sync> {
                format!("image view ({width}x{height}): {e:?}").into()
            },
        )?;

        let (axis, scan_len) = match spec.scan_axis {
            LaserScanAxis::Cols => (
                ScanAxis::Cols {
                    access: ColAccess::Gather,
                },
                width,
            ),
            LaserScanAxis::Rows => (ScanAxis::Rows, height),
        };
        let cfg = LaserExtractConfig {
            axis,
            tuning: LaserExtractTuning {
                edge_cfg: Edge1DConfig {
                    sigma: spec.sigma as f32,
                    pos_thresh: spec.pos_thresh as f32,
                    neg_thresh: spec.neg_thresh as f32,
                    ..Edge1DConfig::default()
                },
                ..LaserExtractTuning::default()
            },
            ..LaserExtractConfig::default()
        };
        let line = LaserExtractor::new().extract_line(view, 0..scan_len, &cfg, None)?;

        Ok(line
            .points
            .into_iter()
            .map(|p| [p.x as f64, p.y as f64])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_a_synthetic_stripe() {
        // Bright 3-px horizontal stripe across a dark image.
        let mut img = image::GrayImage::new(80, 48);
        for x in 5..75 {
            let y = 20 + (x as i32 - 40).abs() / 16;
            for dy in -1..=1 {
                img.put_pixel(x, (y + dy) as u32, image::Luma([220]));
            }
        }
        let dynamic = GrayImageView::new(img.width(), img.height(), img.as_raw()).unwrap();
        let points = VmLaserExtractor
            .extract(dynamic, &LaserExtractionSpec::default())
            .unwrap();
        assert!(points.len() >= 20, "got {} points", points.len());
        // One point per column at most, near the stripe centre.
        for p in &points {
            assert!((p[1] - 21.0).abs() < 4.0, "outlier at {p:?}");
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
        let points = VmLaserExtractor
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
        let points = VmLaserExtractor.extract(dynamic, &spec).unwrap();
        assert!(points.len() >= 20, "got {} points", points.len());
        for p in &points {
            assert!((p[0] - 24.0).abs() < 4.0, "outlier at {p:?}");
        }
    }
}
