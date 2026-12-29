//! Corrects laser points for the pattern they lie on: `[laser]
//! line_sigma_px`.
//!
//! A line of Gaussian profile with standard deviation `s` along the scan
//! direction `y`, on a surface of reflectance `R`, is seen as
//! `exp(-(y - c)²/2s²)·R(y)`. Where `ln R` has the slope `g` across the line,
//! that is a Gaussian about `c + s²·g`: the measured centre moves toward the
//! brighter side. The target image of the same view shows `R` at the same
//! pixels, up to an illumination that varies slowly, so it gives `g`.
//!
//! The rule is of first order: it takes `ln R` as straight across the line.
//! At an edge as sharp as the line it is not, so some of the shift stays.

use std::path::Path;

use vision_calibration_core::{Pt2, Real};
use vision_calibration_dataset::{CameraSource, LaserScanAxis, check_line_sigma_px};
use vision_calibration_detect::GrayImageView;

use super::{RunError, decode_gray};
use crate::Error;

/// Reach of the smoothing kernel along the scan direction: four times its
/// standard deviation of 1 pixel. The smoothing keeps the image's noise out
/// of the slope and is about as wide as the line itself.
const SMOOTHING_REACH: isize = 4;

/// Gray levels added before the logarithm, so that the noise of a dark
/// pixel does not pass for a slope.
const DARK_OFFSET: Real = 3.0;

/// The slope is averaged over this many scan lines on each side of the
/// point's own: a laser line runs across them, and their noise averages out.
const SCAN_LINES_BESIDE: isize = 7;

/// Laser points corrected for the brightness of the pattern under the line.
///
/// Where the target's brightness changes across the laser line, the line's
/// measured centre is pulled toward the brighter side, by about the square of
/// the line's width times the slope of the logarithm of the brightness. This
/// moves each point of `laser_pixels` back along the scan direction by that
/// much; the count and the order stay.
///
/// The dataset runner does this for every laser point of a calibration when
/// the manifest's `[laser]` section states `line_sigma_px`. Points measured
/// with such a calibration need the same correction, by this function.
///
/// - `target_image` is the image of the same camera and the same pose without
///   the laser, in the frame of `laser_pixels` (cropped alike). Nothing may
///   have moved between the two images, and its white must not be saturated:
///   a clipped image has lost its slopes.
/// - `scan_axis` is the axis the points were extracted along:
///   [`LaserScanAxis::Cols`] has one point per image column and corrects `y`,
///   [`LaserScanAxis::Rows`] one per row and corrects `x`.
/// - `line_sigma_px` is the Gaussian standard deviation of the line's profile
///   along the scan direction, on plain white, in pixels: above 0 and at most
///   5. It belongs to one extractor and one focus of the laser.
///
/// The slope is taken from the image smoothed along the scan direction with a
/// Gaussian of 1 pixel, as the derivative of `ln(brightness + 3)`, averaged
/// over the scan lines within 7 pixels and interpolated at the point. The
/// correction is of first order and removes most of the shift, not all of
/// it; it states no uncertainty of its own.
///
/// # Errors
///
/// [`Error::InvalidInput`] when `line_sigma_px` is out of its range, or a
/// point is not finite or lies outside the image.
///
/// # Example
///
/// ```
/// use vision_calibration_core::Pt2;
/// use vision_calibration_dataset::LaserScanAxis;
/// use vision_calibration_detect::GrayImageView;
/// use vision_calibration_pipeline::dataset_runner::correct_pattern_shift;
///
/// // A target that is dark above row 20 and bright below it.
/// let pixels: Vec<u8> = (0..40 * 40).map(|i| if i / 40 < 20 { 40 } else { 200 }).collect();
/// let target = GrayImageView::new(40, 40, &pixels)?;
/// let measured = [Pt2::new(10.0, 19.8), Pt2::new(11.0, 30.0)];
/// let corrected = correct_pattern_shift(&measured, target, LaserScanAxis::Cols, 0.84)?;
/// assert!(corrected[0].y < measured[0].y); // was pulled toward the bright side
/// assert_eq!(corrected[1], measured[1]); // on plain white nothing moves
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn correct_pattern_shift(
    laser_pixels: &[Pt2],
    target_image: GrayImageView<'_>,
    scan_axis: LaserScanAxis,
    line_sigma_px: Real,
) -> Result<Vec<Pt2>, Error> {
    check_line_sigma_px(line_sigma_px).map_err(|e| Error::invalid_input(e.to_string()))?;
    let slopes = LogSlope::new(target_image, scan_axis);
    let variance = line_sigma_px * line_sigma_px;
    laser_pixels
        .iter()
        .map(|p| {
            let (along, across) = match scan_axis {
                LaserScanAxis::Cols => (p.y, p.x),
                LaserScanAxis::Rows => (p.x, p.y),
            };
            // A pixel's area reaches half a pixel past its centre.
            let inside = |at: Real, len: isize| at >= -0.5 && at <= len as Real - 0.5;
            if !(inside(along, slopes.along_len) && inside(across, slopes.across_len)) {
                return Err(Error::invalid_input(format!(
                    "laser point ({}, {}) is outside the {}x{} target image",
                    p.x,
                    p.y,
                    target_image.width(),
                    target_image.height()
                )));
            }
            let shift = variance * slopes.at(along, across);
            Ok(match scan_axis {
                LaserScanAxis::Cols => Pt2::new(p.x, p.y - shift),
                LaserScanAxis::Rows => Pt2::new(p.x - shift, p.y),
            })
        })
        .collect()
}

/// [`correct_pattern_shift`] of one laser frame's points by the target image
/// of the same view, both cropped to the camera's region of interest.
pub(super) fn correct_frame(
    laser_pixels: &[Pt2],
    camera: &CameraSource,
    target_path: &Path,
    laser_path: &Path,
    scan_axis: LaserScanAxis,
    line_sigma_px: Real,
) -> Result<Vec<Pt2>, RunError> {
    let target_size = image_size(target_path)?;
    let laser_size = image_size(laser_path)?;
    if laser_size != target_size {
        return Err(RunError::ImageSizeMismatch {
            camera_id: camera.id.clone(),
            first: target_path.to_path_buf(),
            first_size: target_size,
            path: laser_path.to_path_buf(),
            size: laser_size,
        });
    }
    let target = decode_gray(&std::fs::read(target_path)?, target_path, camera.roi_xywh)?;
    let view = GrayImageView::new(target.width(), target.height(), target.as_raw())
        .expect("an image buffer holds width × height bytes");
    correct_pattern_shift(laser_pixels, view, scan_axis, line_sigma_px).map_err(|e| {
        // The manifest's width is validated: a point outside the image is
        // left, and that is the extractor's.
        RunError::LaserExtraction {
            path: laser_path.to_path_buf(),
            source: Box::new(e),
        }
    })
}

/// The `[width, height]` in an image file's header.
fn image_size(path: &Path) -> Result<[u32; 2], RunError> {
    let (width, height) = image::ImageReader::open(path)?
        .with_guessed_format()?
        .into_dimensions()
        .map_err(|e| RunError::Decode {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
    Ok([width, height])
}

/// The slope of an image's log brightness along the scan direction, computed
/// where it is asked for: a line's points touch a thin band of the image.
struct LogSlope<'a> {
    pixels: &'a [u8],
    /// Pixels between neighbours along and across the scan direction.
    along_step: isize,
    across_step: isize,
    along_len: isize,
    across_len: isize,
    /// The smoothing kernel, from its centre outward.
    kernel: [Real; SMOOTHING_REACH as usize + 1],
}

impl<'a> LogSlope<'a> {
    fn new(image: GrayImageView<'a>, scan_axis: LaserScanAxis) -> Self {
        let (width, height) = (image.width() as isize, image.height() as isize);
        let (along_step, across_step, along_len, across_len) = match scan_axis {
            LaserScanAxis::Cols => (width, 1, height, width),
            LaserScanAxis::Rows => (1, width, width, height),
        };
        let mut kernel = std::array::from_fn(|i| (-0.5 * (i * i) as Real).exp());
        let sum = 2.0 * kernel.iter().sum::<Real>() - kernel[0];
        kernel.iter_mut().for_each(|w| *w /= sum);
        Self {
            pixels: image.pixels(),
            along_step,
            across_step,
            along_len,
            across_len,
            kernel,
        }
    }

    /// The slope per pixel at a position inside the image.
    fn at(&self, along: Real, across: Real) -> Real {
        let last = self.along_len - 1;
        let along = along.clamp(0.0, last as Real);
        let row = along.floor() as isize;
        let part = along - row as Real;
        let centre = across.clamp(0.0, (self.across_len - 1) as Real).round() as isize;
        let sum: Real = (-SCAN_LINES_BESIDE..=SCAN_LINES_BESIDE)
            .map(|beside| {
                // The scan lines at the image's border repeat past it.
                let line = (centre + beside).clamp(0, self.across_len - 1);
                let log: [Real; 4] = std::array::from_fn(|i| {
                    self.log_brightness((row - 1 + i as isize).clamp(0, last), line)
                });
                // The difference of the two neighbours; at the border, of the
                // pixel and its one neighbour.
                let slope = |at: isize, before: Real, after: Real| {
                    let span = (at + 1).min(last) - (at - 1).max(0);
                    (after - before) / span.max(1) as Real
                };
                let here = slope(row, log[0], log[2]);
                let next = slope(row + 1, log[1], log[3]);
                here + part * (next - here)
            })
            .sum();
        sum / (2 * SCAN_LINES_BESIDE + 1) as Real
    }

    /// `ln(G + 3)`, `G` the image smoothed along the scan direction, at a
    /// pixel of the image.
    fn log_brightness(&self, along: isize, across: isize) -> Real {
        let pixel = |at: isize| {
            // Mirrored at the border, the border pixel repeated.
            let at = at.rem_euclid(2 * self.along_len);
            let at = at.min(2 * self.along_len - 1 - at);
            Real::from(self.pixels[(at * self.along_step + across * self.across_step) as usize])
        };
        let beside: Real = (1..=SMOOTHING_REACH)
            .map(|d| self.kernel[d as usize] * (pixel(along - d) + pixel(along + d)))
            .sum();
        (self.kernel[0] * pixel(along) + beside + DARK_OFFSET).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 200;
    const HEIGHT: usize = 60;
    /// The line's width and the lens's blur, pixels.
    const LINE: Real = 0.84;
    const LENS: Real = 0.7;

    /// The step from 0 to 1 at `edge`, blurred by a Gaussian of `LENS`: the
    /// logistic curve that lies within 0.01 of it.
    fn blurred_step(at: Real, edge: Real) -> Real {
        1.0 / (1.0 + (-1.702 * (at - edge) / LENS).exp())
    }

    /// The reflectance, 0.2 to 1, of bars along the line that drift across it
    /// by a pixel every 16 scan lines, each 6 pixels wide.
    fn bars(along: Real, across: Real) -> Real {
        let drift = across / 16.0;
        let bars: Real = (-4..12)
            .map(|k| {
                let edge = 12.0 * Real::from(k) + drift;
                blurred_step(along, edge) - blurred_step(along, edge + 6.0)
            })
            .sum();
        0.2 + 0.8 * bars
    }

    /// An image given along and across the scan direction, row-major with the
    /// scan direction down the columns (`Cols`) or along the rows (`Rows`).
    fn image(axis: LaserScanAxis, value: impl Fn(Real, Real) -> Real) -> (usize, usize, Vec<u8>) {
        let (width, height) = match axis {
            LaserScanAxis::Cols => (WIDTH, HEIGHT),
            LaserScanAxis::Rows => (HEIGHT, WIDTH),
        };
        let pixels = (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as Real, (i / width) as Real);
                let gray = match axis {
                    LaserScanAxis::Cols => value(y, x),
                    LaserScanAxis::Rows => value(x, y),
                };
                gray.round() as u8
            })
            .collect();
        (width, height, pixels)
    }

    /// The true centre of the slanted laser line in scan line `across`.
    fn centre(across: Real) -> Real {
        25.0 + 0.03 * across
    }

    /// Per scan line, the centroid of the line's image within 4 pixels.
    fn measured(axis: LaserScanAxis, reflectance: impl Fn(Real, Real) -> Real) -> Vec<Pt2> {
        (0..WIDTH)
            .map(|across| {
                let across = across as Real;
                let c = centre(across);
                let from = c.round() as i32;
                let (mut sum, mut moment) = (0.0, 0.0);
                for at in (from - 4)..=(from + 4) {
                    let at = Real::from(at);
                    let light = (240.0
                        * (-0.5 * ((at - c) / LINE).powi(2)).exp()
                        * reflectance(at, across))
                    .round();
                    sum += light;
                    moment += light * at;
                }
                on_axis(axis, moment / sum, across)
            })
            .collect()
    }

    fn on_axis(axis: LaserScanAxis, along: Real, across: Real) -> Pt2 {
        match axis {
            LaserScanAxis::Cols => Pt2::new(across, along),
            LaserScanAxis::Rows => Pt2::new(along, across),
        }
    }

    fn rms_error(axis: LaserScanAxis, points: &[Pt2]) -> Real {
        let sum: Real = points
            .iter()
            .enumerate()
            .map(|(across, p)| {
                let truth = on_axis(axis, centre(across as Real), across as Real);
                (p - truth).norm_squared()
            })
            .sum();
        (sum / points.len() as Real).sqrt()
    }

    #[test]
    fn the_shift_by_a_pattern_is_mostly_removed() {
        for axis in [LaserScanAxis::Cols, LaserScanAxis::Rows] {
            let (width, height, pixels) = image(axis, |y, x| 220.0 * bars(y, x));
            let target = GrayImageView::new(width as u32, height as u32, &pixels).unwrap();
            let points = measured(axis, bars);
            let corrected = correct_pattern_shift(&points, target, axis, LINE).unwrap();
            assert_eq!(corrected.len(), points.len());
            for (before, after) in points.iter().zip(&corrected) {
                // Same order; nothing moves across the scan direction.
                match axis {
                    LaserScanAxis::Cols => assert_eq!(before.x, after.x),
                    LaserScanAxis::Rows => assert_eq!(before.y, after.y),
                }
            }
            let (before, after) = (rms_error(axis, &points), rms_error(axis, &corrected));
            println!(
                "{axis:?}: {before:.4} -> {after:.4} px, {:.2}x",
                before / after
            );
            assert!(
                before > 0.1,
                "{axis:?}: the pattern moves the line, {before}"
            );
            assert!(after < 0.4 * before, "{axis:?}: {before} -> {after}");
        }
    }

    #[test]
    fn a_line_on_plain_white_stays() {
        for axis in [LaserScanAxis::Cols, LaserScanAxis::Rows] {
            let (width, height, pixels) = image(axis, |_, _| 220.0);
            let target = GrayImageView::new(width as u32, height as u32, &pixels).unwrap();
            let points = measured(axis, |_, _| 1.0);
            let corrected = correct_pattern_shift(&points, target, axis, LINE).unwrap();
            for (before, after) in points.iter().zip(&corrected) {
                assert!((after - before).norm() < 1e-12);
            }
        }
    }

    /// The slope as the definition reads, on whole images: every pixel's log
    /// brightness, its difference along the columns, the mean over the
    /// columns, then the interpolation.
    #[test]
    fn the_slope_near_a_point_is_that_of_the_whole_image() {
        let (width, height) = (23usize, 17usize);
        let pixels: Vec<u8> = (0..width * height)
            .map(|i| (i * i * 31 % 251) as u8)
            .collect();
        let kernel: Vec<Real> = (-4..=4).map(|d| (-0.5 * Real::from(d * d)).exp()).collect();
        let weight: Real = kernel.iter().sum();
        let log = |row: usize, col: usize| -> Real {
            let smooth: Real = (0..9)
                .map(|i| {
                    let mut at = row as i32 + i - 4;
                    if at < 0 {
                        at = -at - 1;
                    } else if at >= height as i32 {
                        at = 2 * height as i32 - 1 - at;
                    }
                    kernel[i as usize] * Real::from(pixels[at as usize * width + col])
                })
                .sum();
            (smooth / weight + 3.0).ln()
        };
        let slope = |row: usize, col: usize| match row {
            0 => log(1, col) - log(0, col),
            r if r == height - 1 => log(r, col) - log(r - 1, col),
            r => 0.5 * (log(r + 1, col) - log(r - 1, col)),
        };
        let mean = |row: usize, col: usize| -> Real {
            let at = |i: i32| (col as i32 + i).clamp(0, width as i32 - 1) as usize;
            (-7..=7).map(|i| slope(row, at(i))).sum::<Real>() / 15.0
        };
        let target = GrayImageView::new(width as u32, height as u32, &pixels).unwrap();
        for (x, y) in [
            (11.0, 8.3),
            (0.0, 0.0),
            (22.0, 0.4),
            (3.0, 15.7),
            (20.0, 16.0),
        ] {
            let row = (y as usize).min(height - 2);
            let part = y - row as Real;
            let expected = mean(row, x as usize) * (1.0 - part) + mean(row + 1, x as usize) * part;
            let moved = correct_pattern_shift(&[Pt2::new(x, y)], target, LaserScanAxis::Cols, 1.0)
                .unwrap()[0];
            assert!((y - moved.y - expected).abs() < 1e-12, "at ({x}, {y})");
        }
    }

    #[test]
    fn points_at_the_border_are_corrected_and_points_outside_refused() {
        let (width, height, pixels) = image(LaserScanAxis::Cols, |y, _| 20.0 + 3.0 * y);
        let target = GrayImageView::new(width as u32, height as u32, &pixels).unwrap();
        let (right, bottom) = (width as Real - 0.5, height as Real - 0.5);
        let correct = |p| correct_pattern_shift(&[p], target, LaserScanAxis::Cols, LINE);
        for (x, y) in [(-0.5, -0.5), (right, bottom), (0.0, 0.0), (10.0, bottom)] {
            // Brighter downwards everywhere: the point moves up.
            let moved = correct(Pt2::new(x, y)).unwrap()[0];
            assert!(moved.y < y && moved.y > y - 0.2, "({x}, {y}) -> {moved}");
        }
        for (x, y) in [
            (-0.6, 5.0),
            (right + 0.1, 5.0),
            (5.0, -0.6),
            (5.0, bottom + 0.1),
            (Real::NAN, 5.0),
            (5.0, Real::INFINITY),
        ] {
            let err = correct(Pt2::new(x, y)).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        }
        // An image one pixel high has no slope along its columns.
        let row = GrayImageView::new(3, 1, &[10, 200, 30]).unwrap();
        let point = [Pt2::new(1.0, 0.2)];
        let same = correct_pattern_shift(&point, row, LaserScanAxis::Cols, LINE).unwrap();
        assert_eq!(same, point);
    }

    #[test]
    fn a_width_out_of_range_is_refused() {
        let target = GrayImageView::new(1, 1, &[100]).unwrap();
        for sigma in [0.0, -1.0, 5.1, Real::NAN] {
            let err = correct_pattern_shift(&[], target, LaserScanAxis::Cols, sigma).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        }
        assert!(correct_pattern_shift(&[], target, LaserScanAxis::Cols, 5.0).is_ok());
    }
}
