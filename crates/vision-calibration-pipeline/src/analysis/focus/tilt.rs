//! The sensor tilt the plane of sharp focus implies.
//!
//! # Model
//!
//! A paraxial thick lens of focal length `F` and pupil magnification `m_p`
//! (exit over entrance pupil diameter) images the sensor plane onto the
//! plane of sharp focus. With the entrance pupil at the projection centre
//! and the lens axis along the camera's `z` axis, a sensor whose slope to
//! the lens plane is `g = (g_x, g_y)` (`tan` of its tilt about each axis)
//! focuses on the plane `π·X = 1` with
//!
//! ```text
//! (π_x, π_y) = −g / v0,      π_z = m_p·(1/F − 1/v0),
//! ```
//!
//! where `v0` is the distance from the projection centre to the
//! sensor that the camera's pixel scale and the pixel pitch give: the pixel
//! pitch times the camera's pixel scale (px per unit of normalized
//! coordinate) at the image of the axis, along the hinge about which the
//! sensor is tilted. The image-side chief rays leave the exit pupil with
//! their object-side slopes divided by `m_p`, so the tilt a calibrated
//! camera model carries is the sensor's slope over `m_p`: its sensor normal
//! is
//!
//! ```text
//! n ∝ (g_x/m_p, g_y/m_p, 1) = (−c·π_x, −c·π_y, 1),      c = v0/m_p.
//! ```
//!
//! For a tilt about one sensor axis both relations are exact; for a tilt
//! about an oblique axis with `m_p ≠ 1` the Scheimpflug camera model itself
//! is approximate (the chief rays' slopes scale by `1/m_p` across the hinge
//! only), and so is the tilt here.
//!
//! The direction of the tilt needs no datum; its size needs `c`, so the
//! pixel pitch and the pupil magnification, which the images do not
//! determine. `π` carries the target's metric scale: a target `λ` times its
//! stated size reads as a `c` `λ` times too small.
//!
//! The pupil lies in the plane `z = 0` of the camera frame. Where a
//! calibration's frame is rotated against the lens by a small angle `δ`
//! (the freedom a tilted camera has without distortion), the camera's tilt
//! moves by `δ` and this one by `c·π_z·δ` (a few per cent of it): the focus
//! tilt is the tilt to the lens's own axis.

use nalgebra::{Matrix2, Matrix3, SMatrix, Vector2, Vector3};
use serde::{Deserialize, Serialize};

use vision_calibration_core::Real;

use crate::Error;

/// The sensor and lens data that turn the plane of sharp focus into a
/// sensor tilt (see [`FocusFit::sensor_tilt`](super::FocusFit::sensor_tilt)).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct FocusLens {
    /// The sensor's pixel pitch, metres (finite, positive): the datasheet
    /// value, 6.9e-6 for a 6.9 µm pixel. Square pixels are assumed.
    pub pixel_pitch_m: Real,
    /// The lens's pupil magnification `m_p`, the exit pupil's diameter over
    /// the entrance pupil's (finite, positive; 1 for a thin lens). The
    /// tilt's size is inversely proportional to it.
    pub pupil_magnification: Real,
    /// The standard deviation of `m_p` (finite, non-negative), carried into
    /// the tilt's covariance. Defaults to 0: `m_p` taken as exact.
    #[serde(default)]
    pub pupil_magnification_sigma: Real,
}

impl FocusLens {
    /// Lens data from the pixel pitch (metres) and the pupil magnification,
    /// taken as exact (see [`Self::with_pupil_magnification_sigma`]).
    pub fn new(pixel_pitch_m: Real, pupil_magnification: Real) -> Self {
        Self {
            pixel_pitch_m,
            pupil_magnification,
            pupil_magnification_sigma: 0.0,
        }
    }

    /// This lens with the standard deviation `sigma` of its pupil
    /// magnification (finite, non-negative), carried into the tilt's
    /// covariance.
    pub fn with_pupil_magnification_sigma(mut self, sigma: Real) -> Self {
        self.pupil_magnification_sigma = sigma;
        self
    }

    pub(super) fn validate(&self) -> Result<(), Error> {
        let positive = |v: Real| v.is_finite() && v > 0.0;
        if !positive(self.pixel_pitch_m) {
            return Err(Error::invalid_input(format!(
                "the pixel pitch must be finite and positive, got {}",
                self.pixel_pitch_m
            )));
        }
        if !positive(self.pupil_magnification) {
            return Err(Error::invalid_input(format!(
                "the pupil magnification must be finite and positive, got {}",
                self.pupil_magnification
            )));
        }
        let s = self.pupil_magnification_sigma;
        if !(s.is_finite() && s >= 0.0) {
            return Err(Error::invalid_input(format!(
                "the pupil magnification's standard deviation must be finite and non-negative, \
                 got {s}"
            )));
        }
        Ok(())
    }
}

/// The sensor tilt the plane of sharp focus implies, or why there is none.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum FocusTilt {
    /// The tilt, with its covariance.
    Estimated(FocusTiltEstimate),
    /// No view crosses the plane of sharp focus
    /// ([`FocusDiagnostic::NotCrossed`](super::FocusDiagnostic::NotCrossed)):
    /// the plane's position along the sensor normal rests on the views'
    /// common blur level, and the tilt's size moves with it.
    NotCrossed,
}

/// A sensor tilt implied by the plane of sharp focus.
///
/// `tilt_x`, `tilt_y` are the Scheimpflug sensor's angles as the camera
/// model takes them (whatever the calibrated camera's sensor), with sensor
/// normal `n ∝ (−c·π_x, −c·π_y, 1)`, `c = v0/m_p`: `v0` the pixel pitch
/// times the camera's pixel scale along the tilt's hinge at the axis, `m_p`
/// the pupil magnification. It is the tilt to the lens's axis as the focus
/// sees it; comparing it with a calibrated tilt checks that the calibrated
/// frame's axis is the lens's.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct FocusTiltEstimate {
    /// The tilt about the sensor's `x` axis, radians.
    pub tilt_x: Real,
    /// The tilt about the sensor's `y` axis, radians.
    pub tilt_y: Real,
    /// Covariance of `(tilt_x, tilt_y)`, rad²: the plane's (stated or view
    /// jackknife, as the field carrying it says) and the pupil
    /// magnification's, propagated to first order. Conditional on the
    /// calibration, the pixel pitch and the target's metric scale.
    pub covariance: [[Real; 2]; 2],
}

/// The camera's distortion-free pixel scale per unit of normalized
/// coordinate at the image of the axis, along the unit direction `h`
/// (normalized coordinates), for the distortion-free pixel map `m`.
fn axis_scale(m: &Matrix3<Real>, h: &Vector2<Real>) -> Real {
    let p = m * Vector3::z();
    let (u, v) = (p.x / p.z, p.y / p.z);
    let jac = Matrix2::new(
        m[(0, 0)] - u * m[(2, 0)],
        m[(0, 1)] - u * m[(2, 1)],
        m[(1, 0)] - v * m[(2, 0)],
        m[(1, 1)] - v * m[(2, 1)],
    ) / p.z;
    (jac * h).norm()
}

/// The tilt implied by the plane `pi` (camera frame, 1/m) with the
/// covariance `cov_pi` of its coefficients, for the distortion-free pixel
/// map `pixel_map` (`K·H`) and `lens`.
///
/// The hinge's pixel scale is held at its value: it changes with the
/// plane's direction only by the pixel map's anisotropy (`fy/fx − 1`) times
/// that direction's change, a second-order term.
pub(super) fn sensor_tilt(
    pixel_map: &Matrix3<Real>,
    pi: &Vector3<Real>,
    cov_pi: &Matrix3<Real>,
    lens: &FocusLens,
) -> FocusTiltEstimate {
    let across = pi.x.hypot(pi.y);
    // The hinge is perpendicular to the plane's slope; for an untilted
    // plane any direction gives the same (zero) tilt.
    let hinge = if across > 0.0 {
        Vector2::new(pi.y / across, -pi.x / across)
    } else {
        Vector2::x()
    };
    let v0 = lens.pixel_pitch_m * axis_scale(pixel_map, &hinge);
    let mp = lens.pupil_magnification;
    let c = v0 / mp;
    let (a, b) = (c * pi.x, c * pi.y);
    // n = (−a, −b, 1)/N; tilt_x = atan2(−n_y, n_z) = atan(b),
    // tilt_y = asin(n_x) = asin(−a/N).
    let nn = (1.0 + a * a + b * b).sqrt();
    let tilt_x = b.atan();
    let tilt_y = (-a / nn).asin();
    let q = (1.0 + b * b).sqrt();
    // ∂(tilt_x, tilt_y)/∂(a, b).
    let d_ab = Matrix2::new(0.0, 1.0 / (q * q), -q / (nn * nn), a * b / (nn * nn * q));
    // (a, b) = c·(π_x, π_y): ∂/∂π = c·[I 0], ∂/∂m_p = −(a, b)/m_p.
    let mut d_pi = SMatrix::<Real, 2, 3>::zeros();
    d_pi.fixed_view_mut::<2, 2>(0, 0).copy_from(&(d_ab * c));
    let d_mp = d_ab * Vector2::new(-a / mp, -b / mp);
    let sm = lens.pupil_magnification_sigma;
    let cov = d_pi * cov_pi * d_pi.transpose() + d_mp * d_mp.transpose() * (sm * sm);
    FocusTiltEstimate {
        tilt_x,
        tilt_y,
        covariance: [[cov[(0, 0)], cov[(0, 1)]], [cov[(1, 0)], cov[(1, 1)]]],
    }
}
