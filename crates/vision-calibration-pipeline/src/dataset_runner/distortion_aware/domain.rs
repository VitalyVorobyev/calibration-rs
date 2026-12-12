//! Whether a first calibration's lens model maps the whole image one to
//! one: the domain checks of [`second_pass_lenses`](super::second_pass_lenses).

use vision_calibration_detect::PixelMapper;

use crate::dataset_runner::lens::CameraLens;

/// The image's corners and edge midpoints (`[width, height]`), the centre
/// last.
fn border_points([w, h]: [f64; 2]) -> impl Iterator<Item = [f64; 2]> {
    let (xs, ys) = ([0.0, 0.5 * w, w - 1.0], [0.0, 0.5 * h, h - 1.0]);
    ys.into_iter()
        .flat_map(move |y| xs.into_iter().map(move |x| [x, y]))
}

fn size_of(size: Option<&[u32; 2]>) -> Option<[f64; 2]> {
    size.map(|s| [f64::from(s[0]), f64::from(s[1])])
}

/// The first of an image's corners and edge midpoints `lens` cannot map
/// there and back (`size` is `[width, height]`); `None` when it maps them
/// all, or without a size.
pub(super) fn unmapped_pixel(lens: &CameraLens, size: Option<&[u32; 2]>) -> Option<[f64; 2]> {
    border_points(size_of(size)?).find(|&pixel| {
        lens.image_to_working(pixel)
            .and_then(|w| lens.working_to_image(w))
            .is_none_or(|back| (back[0] - pixel[0]).hypot(back[1] - pixel[1]) > 1e-3)
    })
}

/// Samples per unit of a half-line of [`folded_pixel`]'s scan: for a
/// 1280 × 960 image a step of about 3 px along the half-diagonal.
const FOLD_SAMPLES: u32 = 256;

/// How far past an image border point [`folded_pixel`] scans, in units of
/// the principal point's distance to it, when the map has not yet left
/// the image.
const FOLD_REACH: u32 = 4;

/// The central-difference step of the Jacobian, working px.
const JACOBIAN_STEP_PX: f64 = 1e-2;

/// Where `lens` folds inside the image (`size` is `[width, height]`): the
/// image pixel of the first working point found at which the forward lens
/// map's Jacobian determinant no longer has its sign at the principal
/// point; `None` when none is found, or without a size.
///
/// A fold is where two image points share an undistorted point; the
/// corner and edge round trips of [`unmapped_pixel`] cannot see one that
/// a strong higher-order coefficient puts between them (the inverse
/// converges to one of the preimages, and maps back). For a radial
/// distortion the determinant is `(r_d / r) · dr_d/dr`, so its sign is the
/// sign of `dr_d/dr`; it is the same test for every model, tangential
/// terms and a tilted sensor included.
///
/// The scan follows the half-lines from the principal point through the
/// working points of the image's corners and edge midpoints, every
/// `1 / FOLD_SAMPLES` of the distance, until the map leaves the image
/// (at most [`FOLD_REACH`] times the distance). A fold confined between
/// those eight half-lines, or narrower than a step, is not seen.
pub(super) fn folded_pixel(lens: &CameraLens, size: Option<&[u32; 2]>) -> Option<[f64; 2]> {
    let [w, h] = size_of(size)?;
    let inside = |[x, y]: [f64; 2]| x >= 0.0 && y >= 0.0 && x <= w - 1.0 && y <= h - 1.0;
    let c = lens.principal_point();
    let Some(at_centre) = jacobian_det(lens, c) else {
        return Some([0.5 * w, 0.5 * h]);
    };
    for border in border_points([w, h]) {
        // An unmappable border point is `unmapped_pixel`'s to report.
        let Some(end) = lens.image_to_working(border) else {
            continue;
        };
        let d = [end[0] - c[0], end[1] - c[1]];
        if d[0].hypot(d[1]) < 1.0 {
            continue;
        }
        for i in 1..=FOLD_SAMPLES * FOLD_REACH {
            let t = f64::from(i) / f64::from(FOLD_SAMPLES);
            let p = [c[0] + t * d[0], c[1] + t * d[1]];
            let Some(pixel) = lens.forward(p) else {
                // Within the image's reach the map must project.
                if t <= 1.0 {
                    return Some(border);
                }
                break;
            };
            if !inside(pixel) && t >= 1.0 {
                break;
            }
            if jacobian_det(lens, p).is_none_or(|det| det * at_centre <= 0.0) {
                return Some(pixel);
            }
        }
    }
    None
}

/// The determinant of the forward lens map's Jacobian at the working
/// point `p`, by central differences; `None` where the map does not
/// project.
fn jacobian_det(lens: &CameraLens, [x, y]: [f64; 2]) -> Option<f64> {
    let h = JACOBIAN_STEP_PX;
    let (xp, xm) = (lens.forward([x + h, y])?, lens.forward([x - h, y])?);
    let (yp, ym) = (lens.forward([x, y + h])?, lens.forward([x, y - h])?);
    let dx = [(xp[0] - xm[0]) / (2.0 * h), (xp[1] - xm[1]) / (2.0 * h)];
    let dy = [(yp[0] - ym[0]) / (2.0 * h), (yp[1] - ym[1]) / (2.0 * h)];
    let det = dx[0] * dy[1] - dy[0] * dx[1];
    det.is_finite().then_some(det)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::{
        BrownConrady5, CameraParams, DistortionParams, FxFyCxCy, ProjectionParams, SensorParams,
    };

    fn camera([k1, k2, k3]: [f64; 3], f: f64) -> CameraParams {
        CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 {
                params: BrownConrady5 {
                    k1,
                    k2,
                    k3,
                    p1: 0.0,
                    p2: 0.0,
                    iters: 20,
                },
            },
            SensorParams::Identity,
            FxFyCxCy {
                fx: f,
                fy: f,
                cx: 320.0,
                cy: 240.0,
            },
        )
    }

    fn lens(k: [f64; 3], f: f64) -> CameraLens {
        CameraLens::new(&camera(k, f)).unwrap()
    }

    const SIZE: [u32; 2] = [640, 480];

    /// A lens that maps its image is accepted; one whose fold (k1 = −0.38,
    /// r ≈ 0.94) lies inside the image is not, and the corner is named.
    #[test]
    fn a_lens_must_map_the_whole_image() {
        let mild = lens([-0.1, 0.0, 0.0], 500.0);
        assert_eq!(unmapped_pixel(&mild, Some(&SIZE)), None);
        assert_eq!(folded_pixel(&mild, Some(&SIZE)), None);
        // At f = 300 the corner is at r ≈ 1.33 normalized, past the fold.
        let wide = lens([-0.38, 0.0, 0.0], 300.0);
        assert_eq!(unmapped_pixel(&wide, Some(&SIZE)), Some([0.0, 0.0]));
    }

    /// An overfit `k3` whose radial map turns back between r = 0.60 and
    /// r = 0.65 and rises again, so the corners (r ≈ 0.72) have a single
    /// preimage beyond the fold: every border point round-trips, and only
    /// the scan sees the fold, a few pixels inside the corners.
    #[test]
    fn an_overfit_lens_that_folds_inside_the_corners_is_found() {
        // dr_d/dr = 1 + 3 k1 s + 5 k2 s² + 7 k3 s³ (s = r²) has its roots
        // at s = 0.36, 0.4225 and −0.2.
        let k = [-0.0482, -3.8297, 4.6962];
        let folded = lens(k, 925.8);
        assert_eq!(unmapped_pixel(&folded, Some(&SIZE)), None);
        let pixel = folded_pixel(&folded, Some(&SIZE)).expect("a fold");
        let r = (pixel[0] - 320.0).hypot(pixel[1] - 240.0);
        // The fold's image radius: r_d ≈ 0.4226–0.4232 at f = 925.8.
        assert!((385.0..400.0).contains(&r), "{pixel:?}, r = {r}");
        // Without the overfit terms the same camera maps its image.
        assert_eq!(
            folded_pixel(&lens([-0.0482, 0.0, 0.0], 925.8), Some(&SIZE)),
            None
        );
    }

    /// Tangential terms and a tilted sensor: no fold over a mild lens.
    #[test]
    fn a_tilted_mild_lens_does_not_fold() {
        let mut params = camera([-0.25, 0.05, 0.0], 500.0);
        if let DistortionParams::BrownConrady5 { params: d } = &mut params.distortion {
            d.p1 = 1e-3;
            d.p2 = -5e-4;
        }
        params.sensor = SensorParams::Scheimpflug {
            params: vision_calibration_core::ScheimpflugParams {
                tilt_x: 0.05,
                tilt_y: -0.03,
            },
        };
        let lens = CameraLens::new(&params).unwrap();
        assert_eq!(folded_pixel(&lens, Some(&SIZE)), None);
    }
}
