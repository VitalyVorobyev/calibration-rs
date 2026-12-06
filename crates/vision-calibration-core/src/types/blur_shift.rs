//! A feature-centre bias that grows with the feature's blur.
//!
//! A detector that localizes a blurred feature (a ring's photometric centre,
//! a corner) can place it off the true image of the target point by an
//! amount that grows with the blur, in a direction set by the optics rather
//! than by the feature: a tilted (Scheimpflug) sensor makes the blur
//! asymmetric across the image, and the centre estimate follows it. The
//! observation model with this bias is
//!
//! ```text
//! u_obs = π(θ; T·P) + σ · c + noise
//! ```
//!
//! with `π` the camera's projection, `σ` the feature's measured blur width
//! ([`PointBlur::sigma_px`](crate::PointBlur::sigma_px), px) and `c = (u, v)`
//! the shift per pixel of blur, one per camera. `c` belongs to the pairing
//! of a camera with a target and a detector (it changes with the feature's
//! size), not to the camera model.
//!
//! # Gauge
//!
//! `σ̄·c`, the shift at the mean blur, is a principal-point shift: only the
//! deviations `σ − σ̄` separate `c` from `(cx, cy)`. With every feature
//! equally blurred `c` is not observable: an estimate needs the blur widths
//! of a camera's features to vary by at least 5 % of their mean.

use serde::{Deserialize, Serialize};

use crate::{CorrespondenceView, Error, PointCovariance, TargetFeatureResidual};

/// The shift of a feature's observed centre per pixel of its blur width:
/// a feature of blur width `σ` px is observed `σ·(u, v)` px from the
/// projection of its target point.
///
/// Dimensionless (pixels of shift per pixel of blur). Finite by
/// construction.
///
/// # Example
///
/// ```
/// use vision_calibration_core::BlurShift;
///
/// let shift = BlurShift::new(0.01, -0.12).unwrap();
/// assert_eq!(shift.shift_px(2.0), [0.02, -0.24]);
/// assert!(BlurShift::new(f64::NAN, 0.0).is_err());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(try_from = "BlurShiftRaw")]
#[non_exhaustive]
pub struct BlurShift {
    /// Shift along the image `u` axis per pixel of blur width.
    u: f64,
    /// Shift along the image `v` axis per pixel of blur width.
    v: f64,
}

/// The wire form of [`BlurShift`], validated on conversion; it also
/// describes its JSON Schema.
#[derive(Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(rename = "BlurShift"))]
struct BlurShiftRaw {
    /// Shift along the image `u` axis per pixel of blur width.
    u: f64,
    /// Shift along the image `v` axis per pixel of blur width.
    v: f64,
}

impl TryFrom<BlurShiftRaw> for BlurShift {
    type Error = Error;

    fn try_from(raw: BlurShiftRaw) -> Result<Self, Self::Error> {
        Self::new(raw.u, raw.v)
    }
}

impl BlurShift {
    /// No shift.
    pub const ZERO: Self = Self { u: 0.0, v: 0.0 };

    /// The shift `(u, v)` per pixel of blur width.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] unless both components are finite.
    pub fn new(u: f64, v: f64) -> Result<Self, Error> {
        if !(u.is_finite() && v.is_finite()) {
            return Err(Error::invalid_input(format!(
                "a blur shift must be finite, got ({u}, {v})"
            )));
        }
        Ok(Self { u, v })
    }

    /// Shift along the image `u` axis per pixel of blur width.
    pub fn u(&self) -> f64 {
        self.u
    }

    /// Shift along the image `v` axis per pixel of blur width.
    pub fn v(&self) -> f64 {
        self.v
    }

    /// The shift of a feature of blur width `sigma_px`, `[du, dv]` px.
    pub fn shift_px(&self, sigma_px: f64) -> [f64; 2] {
        [self.u * sigma_px, self.v * sigma_px]
    }
}

/// The least relative spread of the blur widths, `std(σ)/mean(σ)` over a
/// camera's features, at which a blur shift is estimated.
///
/// With a relative spread `r`, the blur regressor `σ` and a constant (the
/// principal point) correlate at `1/√(1 + r²)`, and the shift's variance is
/// inflated by `1 + 1/r²` over a regressor with no constant part. At 0.05
/// the correlation is 0.9988 and the inflation 401: below it the shift is a
/// principal-point shift for any practical purpose.
#[doc(hidden)]
pub const MIN_BLUR_SPREAD: f64 = 0.05;

/// How a camera's features are blurred: the count of points with and
/// without a blur, and the mean and relative spread of the blur widths.
#[derive(Debug, Clone, Copy, PartialEq)]
#[doc(hidden)]
pub struct BlurSpread {
    /// Points that carry a blur.
    pub with_blur: usize,
    /// Points that carry none.
    pub without_blur: usize,
    /// Mean blur width `σ̄`, px (0 without a blurred point).
    pub mean_px: f64,
    /// `std(σ)/σ̄` (0 without a blurred point).
    pub relative: f64,
}

impl BlurSpread {
    /// The spread of the blur widths over `views`.
    pub fn of<'a>(views: impl IntoIterator<Item = &'a CorrespondenceView>) -> Self {
        let (mut n, mut missing) = (0usize, 0usize);
        let (mut sum, mut sum_sq) = (0.0, 0.0);
        for obs in views {
            for i in 0..obs.len() {
                match obs.blur(i) {
                    Some(blur) => {
                        let s = blur.sigma_px();
                        n += 1;
                        sum += s;
                        sum_sq += s * s;
                    }
                    None => missing += 1,
                }
            }
        }
        if n == 0 {
            return Self {
                with_blur: 0,
                without_blur: missing,
                mean_px: 0.0,
                relative: 0.0,
            };
        }
        let mean = sum / n as f64;
        let var = (sum_sq / n as f64 - mean * mean).max(0.0);
        Self {
            with_blur: n,
            without_blur: missing,
            mean_px: mean,
            relative: if mean > 0.0 { var.sqrt() / mean } else { 0.0 },
        }
    }
}

/// The blur width of every point of `obs`, px; `None` when a point has
/// none.
#[doc(hidden)]
pub fn blur_sigmas(obs: &CorrespondenceView) -> Option<Vec<f64>> {
    (0..obs.len())
        .map(|i| obs.blur(i).map(|b| b.sigma_px()))
        .collect()
}

/// `obs` with every observation moved by `−σ·c`, so that its residuals
/// against a projection are those of the observation against the
/// projection plus the shift; a point without a blur is left in place.
#[doc(hidden)]
pub fn blur_shifted_view(obs: &CorrespondenceView, shift: &BlurShift) -> CorrespondenceView {
    let mut out = obs.clone();
    for (i, p) in out.points_2d.iter_mut().enumerate() {
        if let Some(blur) = obs.blur(i) {
            let [du, dv] = shift.shift_px(blur.sigma_px());
            p.x -= du;
            p.y -= dv;
        }
    }
    out
}

/// A target residual record with the model's prediction moved by the
/// blur shift of its feature (blur width `sigma_px`): the projection plus
/// `σ·c`, the error against the observation recomputed (whitened by `cov`
/// when the feature states one).
#[doc(hidden)]
pub fn blur_shifted_residual(
    record: &mut TargetFeatureResidual,
    shift: &BlurShift,
    sigma_px: f64,
    cov: Option<PointCovariance>,
) {
    let Some(p) = record.projected_px.as_mut() else {
        return;
    };
    let [du, dv] = shift.shift_px(sigma_px);
    p[0] += du;
    p[1] += dv;
    let e = [record.observed_px[0] - p[0], record.observed_px[1] - p[1]];
    record.error_px = Some((e[0] * e[0] + e[1] * e[1]).sqrt());
    record.error_whitened = cov.map(|c| c.whitened_norm(e));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PointBlur, Pt2, Pt3};

    fn view(sigmas: &[Option<f64>]) -> CorrespondenceView {
        let n = sigmas.len();
        let p3 = (0..n).map(|i| Pt3::new(i as f64, 0.0, 0.0)).collect();
        let p2 = (0..n).map(|i| Pt2::new(i as f64, 10.0)).collect();
        let blur = sigmas
            .iter()
            .map(|s| s.map(|s| PointBlur::new([s * s, 0.0, s * s], [[0.0; 3]; 3]).unwrap()))
            .collect();
        CorrespondenceView::new(p3, p2)
            .unwrap()
            .with_blur(blur)
            .unwrap()
    }

    #[test]
    fn json_round_trip_and_validation() {
        let shift = BlurShift::new(0.25, -0.5).unwrap();
        let json = serde_json::to_string(&shift).unwrap();
        assert_eq!(json, r#"{"u":0.25,"v":-0.5}"#);
        let back: BlurShift = serde_json::from_str(&json).unwrap();
        assert_eq!(back, shift);
        assert!(serde_json::from_str::<BlurShift>(r#"{"u":0.1}"#).is_err());
        assert!(BlurShift::new(f64::INFINITY, 0.0).is_err());
    }

    #[test]
    fn unknown_keys_are_accepted() {
        // A later version of an export may add a field; this reader keeps
        // reading it.
        let shift: BlurShift = serde_json::from_str(r#"{"u":0.1,"v":0.2,"w":0}"#).unwrap();
        assert_eq!(shift, BlurShift::new(0.1, 0.2).unwrap());
    }

    #[test]
    fn spread_counts_missing_and_relative_width() {
        let spread = BlurSpread::of([&view(&[Some(1.0), Some(3.0), None])]);
        assert_eq!((spread.with_blur, spread.without_blur), (2, 1));
        assert!((spread.mean_px - 2.0).abs() < 1e-12);
        assert!((spread.relative - 0.5).abs() < 1e-12);
        let flat = BlurSpread::of([&view(&[Some(1.5); 4])]);
        assert!(flat.relative < 1e-9);
        assert_eq!(BlurSpread::of([&view(&[None, None])]).with_blur, 0);
    }

    #[test]
    fn shifted_view_and_residual_agree() {
        let obs = view(&[Some(2.0), None]);
        let shift = BlurShift::new(0.1, -0.2).unwrap();
        let moved = blur_shifted_view(&obs, &shift);
        assert!((moved.points_2d[0].x - (0.0 - 0.2)).abs() < 1e-12);
        assert!((moved.points_2d[0].y - (10.0 + 0.4)).abs() < 1e-12);
        assert_eq!(moved.points_2d[1], obs.points_2d[1]);
        assert_eq!(blur_sigmas(&obs), None);
        assert_eq!(blur_sigmas(&view(&[Some(1.0)])), Some(vec![1.0]));

        let mut record = TargetFeatureResidual {
            observed_px: [1.0, 1.0],
            projected_px: Some([0.0, 0.0]),
            error_px: Some(2f64.sqrt()),
            ..TargetFeatureResidual::default()
        };
        blur_shifted_residual(&mut record, &BlurShift::new(0.5, 0.5).unwrap(), 2.0, None);
        assert_eq!(record.projected_px, Some([1.0, 1.0]));
        assert_eq!(record.error_px, Some(0.0));
    }
}
