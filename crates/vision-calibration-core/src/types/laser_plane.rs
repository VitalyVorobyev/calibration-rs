//! A laser plane in a camera frame.
//!
//! A laser plane is parameterized as (n̂, d) where n̂ is a unit normal vector
//! and d is the signed distance from the camera origin. It may carry a
//! [`LaserBend`]: how far the laser's light sheet leaves the plane, with a
//! finer correction over the fan, the [`LaserShape`].

use crate::{Error, Iso3, Pt3};
use nalgebra::{RealField, Unit, Vector3};
use serde::{Deserialize, Serialize};

/// The bend of a laser's light sheet: how it leaves the plane it is given
/// with.
///
/// A line laser projects a cone rather than a plane when its beam does not
/// meet the line optics at a right angle. With the plane `n̂ · p + d = 0`,
/// the foot `a` on it of the laser's apex (the point its fan of rays spreads
/// from) and `q = p − a`, a point of the sheet satisfies
///
/// ```text
/// n̂ · p + d = κ (|q| − g · q)
/// ```
///
/// a circular cone with its tip at `a`. `κ`, the bend, is in radians: the
/// angle between the sheet's rays and the plane at a right angle to the
/// cone's axis, to first order. At `κ = 0` the sheet is the plane.
///
/// `g`, dimensionless, is a vector in the plane that says which plane the
/// bend is given with. The term `κ g · q` is linear in `q`, so another `g` tilts the plane
/// and leaves the sheet where it is. The calibration takes the
/// least-squares gradient of `|q|` over its laser points, which makes the
/// plane the one closest to the sheet there: a reader that knows only the
/// plane is then as close to the sheet as a plane can be. `g` is a choice
/// of coordinates and not a measured value, so it has no uncertainty.
///
/// A bend may carry a [`LaserShape`], a finer correction over the fan, whose
/// term is added to the right side.
///
/// Every value is finite, and `κ` is below
/// [`MAX_BEND_RAD`](Self::MAX_BEND_RAD) in size.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(try_from = "LaserBendRaw")]
#[non_exhaustive]
pub struct LaserBend {
    /// The laser's apex in the plane's frame, metres. Only its foot on the
    /// plane matters.
    apex: [f64; 3],
    /// The gradient `g` of `|q|` that the plane carries, a vector in the
    /// plane, dimensionless.
    gradient: [f64; 3],
    /// The bend `κ`, radians, positive where the sheet leaves the plane to
    /// the side its normal points to.
    bend_rad: f64,
    /// The shape of the sheet beyond its bend, when one was estimated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shape: Option<LaserShape>,
}

/// The wire form of [`LaserBend`], validated on conversion; it also
/// describes its JSON Schema.
#[derive(Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(rename = "LaserBend"))]
struct LaserBendRaw {
    /// The laser's apex in the plane's frame, metres. Only its foot on the
    /// plane matters.
    apex: [f64; 3],
    /// The gradient `g` of `|q|` that the plane carries, a vector in the
    /// plane, dimensionless.
    gradient: [f64; 3],
    /// The bend `κ`, radians, positive where the sheet leaves the plane to
    /// the side its normal points to.
    bend_rad: f64,
    /// The shape of the sheet beyond its bend, when one was estimated.
    shape: Option<LaserShape>,
}

impl TryFrom<LaserBendRaw> for LaserBend {
    type Error = Error;

    fn try_from(raw: LaserBendRaw) -> Result<Self, Self::Error> {
        let bend = Self::new(raw.apex, raw.gradient, raw.bend_rad)?;
        Ok(match raw.shape {
            Some(shape) => bend.with_shape(shape),
            None => bend,
        })
    }
}

impl LaserBend {
    /// The size a bend stays below, radians. At 0.2 (11°) a fan 40° wide
    /// leaves its plane by about 1 % of the distance from the laser: that is
    /// no longer a laser plane with a defect.
    pub const MAX_BEND_RAD: f64 = 0.2;

    /// The bend `bend_rad` of a sheet from the apex `apex` (metres, in the
    /// plane's frame), about the plane that carries `gradient`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a value that is not finite, or a bend of
    /// [`MAX_BEND_RAD`](Self::MAX_BEND_RAD) or more.
    pub fn new(apex: [f64; 3], gradient: [f64; 3], bend_rad: f64) -> Result<Self, Error> {
        if !(apex.iter().chain(&gradient).all(|v| v.is_finite()) && bend_rad.is_finite()) {
            return Err(Error::invalid_input(format!(
                "a laser's bend must be finite, got apex {apex:?}, gradient {gradient:?} and \
                 bend {bend_rad}"
            )));
        }
        if bend_rad.abs() >= Self::MAX_BEND_RAD {
            return Err(Error::invalid_input(format!(
                "a laser's bend must be below {} rad in size, got {bend_rad}",
                Self::MAX_BEND_RAD
            )));
        }
        Ok(Self {
            apex,
            gradient,
            bend_rad,
            shape: None,
        })
    }

    /// The same bend with the shape `shape` of its sheet.
    pub fn with_shape(mut self, shape: LaserShape) -> Self {
        self.shape = Some(shape);
        self
    }

    /// The bend alone, without the shape of its sheet.
    pub fn without_shape(mut self) -> Self {
        self.shape = None;
        self
    }

    /// The shape of the sheet beyond its bend; `None` when none was
    /// estimated.
    pub fn shape(&self) -> Option<&LaserShape> {
        self.shape.as_ref()
    }

    /// The laser's apex in the plane's frame, metres.
    pub fn apex(&self) -> [f64; 3] {
        self.apex
    }

    /// The gradient of the distance from the apex that the plane carries,
    /// dimensionless.
    pub fn gradient(&self) -> [f64; 3] {
        self.gradient
    }

    /// The bend, radians.
    pub fn bend_rad(&self) -> f64 {
        self.bend_rad
    }
}

/// The shape of a laser's light sheet beyond its [`LaserBend`]: a smooth
/// correction over the fan the laser lines covered.
///
/// With `q` as in [`LaserBend`] and `φ` its angle in the plane from the
/// fan's `middle` (positive from it toward `n̂ × middle`), the sheet's
/// equation gains
///
/// ```text
/// n̂ · p + d = κ (|q| − g · q) + |q| Σ cₖ Pₖ(t),   k = 3 … 6
/// t = φ / half_angle, held at −1 and 1 beyond the fan
/// ```
///
/// with the Legendre polynomials `Pₖ` and a rounded hold: where `|φ|` is 95
/// to 105 % of the half angle, `|t| = 1 − 5 (1.05 − |φ| / half_angle)²`, so
/// the sheet has no kink at the fan's ends. Their first two orders are the
/// plane's own and the next is the bend's, so the sum starts at the third.
/// The coefficients `cₖ` are in radians: at a coefficient of 0.1 mrad a
/// sheet 0.2 m from the laser leaves the bent one by up to 20 µm.
///
/// Beyond the fan the correction keeps the value of the fan's end: lines
/// say nothing of the sheet there, and a polynomial grows without bound.
///
/// The correction belongs to the camera as much as to the laser. An error
/// of the line's row that depends only on the image column, from the lens
/// or the extraction, draws the same shape: use it with the camera and the
/// line extraction it was fitted with.
///
/// Every value is finite, `middle` has unit length, `half_angle` is above 0
/// and below 90°, and each coefficient is below
/// [`MAX_COEFFICIENT_RAD`](Self::MAX_COEFFICIENT_RAD) in size.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(try_from = "LaserShapeRaw")]
#[non_exhaustive]
pub struct LaserShape {
    /// The middle of the fan the laser lines covered: a unit vector in the
    /// plane, from the apex's foot.
    middle: [f64; 3],
    /// Half the angle of that fan, radians.
    half_angle_rad: f64,
    /// The coefficients of the Legendre polynomials of order 3, 4, 5 and 6,
    /// radians, positive where the sheet leaves the plane to the side its
    /// normal points to.
    coefficients_rad: [f64; 4],
}

/// The wire form of [`LaserShape`], validated on conversion; it also
/// describes its JSON Schema.
#[derive(Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(rename = "LaserShape"))]
struct LaserShapeRaw {
    /// The middle of the fan the laser lines covered: a unit vector in the
    /// plane, from the apex's foot.
    middle: [f64; 3],
    /// Half the angle of that fan, radians.
    half_angle_rad: f64,
    /// The coefficients of the Legendre polynomials of order 3, 4, 5 and 6,
    /// radians, positive where the sheet leaves the plane to the side its
    /// normal points to.
    coefficients_rad: [f64; 4],
}

impl TryFrom<LaserShapeRaw> for LaserShape {
    type Error = Error;

    fn try_from(raw: LaserShapeRaw) -> Result<Self, Self::Error> {
        Self::new(raw.middle, raw.half_angle_rad, raw.coefficients_rad)
    }
}

impl LaserShape {
    /// The size a coefficient stays below, radians: at 0.01 a sheet 0.2 m
    /// from the laser is 2 mm off its bent plane, which is no longer a
    /// correction of one.
    pub const MAX_COEFFICIENT_RAD: f64 = 0.01;

    /// The shape with the coefficients `coefficients_rad` (radians, of the
    /// orders 3 to 6) over the fan of half the angle `half_angle_rad`
    /// (radians) about the unit vector `middle` in the plane.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a value that is not finite, a `middle`
    /// that is not of unit length (within `1e-9`), a half angle outside
    /// `(0, π/2)`, or a coefficient of
    /// [`MAX_COEFFICIENT_RAD`](Self::MAX_COEFFICIENT_RAD) or more.
    pub fn new(
        middle: [f64; 3],
        half_angle_rad: f64,
        coefficients_rad: [f64; 4],
    ) -> Result<Self, Error> {
        let length = Vector3::from(middle).norm();
        if !length.is_finite() || (length - 1.0).abs() > UNIT_NORMAL_TOLERANCE {
            return Err(Error::invalid_input(format!(
                "the middle of a laser's fan must be a finite vector of unit length, got \
                 {middle:?}"
            )));
        }
        // NaN fails this and the next.
        if !(half_angle_rad > 0.0 && half_angle_rad < std::f64::consts::FRAC_PI_2) {
            return Err(Error::invalid_input(format!(
                "half the angle of a laser's fan must be above 0 and below π/2, got \
                 {half_angle_rad}"
            )));
        }
        if !coefficients_rad
            .iter()
            .all(|c| c.abs() < Self::MAX_COEFFICIENT_RAD)
        {
            return Err(Error::invalid_input(format!(
                "the coefficients of a laser sheet's shape must be finite and below {} rad in \
                 size, got {coefficients_rad:?}",
                Self::MAX_COEFFICIENT_RAD
            )));
        }
        Ok(Self {
            middle,
            half_angle_rad,
            coefficients_rad,
        })
    }

    /// The middle of the fan the laser lines covered, a unit vector in the
    /// plane.
    pub fn middle(&self) -> [f64; 3] {
        self.middle
    }

    /// Half the angle of that fan, radians.
    pub fn half_angle_rad(&self) -> f64 {
        self.half_angle_rad
    }

    /// The coefficients of the orders 3 to 6, radians.
    pub fn coefficients_rad(&self) -> [f64; 4] {
        self.coefficients_rad
    }
}

/// Half the width of the rounding at the ends of a [`LaserShape`]'s fan, of
/// its half angle.
///
/// With a hard hold the sheet has a kink where a line ends. While the camera
/// is estimated too, points cross it from one step to the next and one solve
/// in twenty of a single simulated camera stopped short of its minimum; with a
/// rounding of 2, 5 or 10 % none did.
const END_WIDTH: f64 = 0.05;

/// `t` of the point `q` (from the apex's foot) in the fan about `middle` on
/// the plane of normal `normal`: `φ / half_angle`, held at −1 and 1 beyond
/// the fan ([`LaserShape`]). Workspace-internal.
#[doc(hidden)]
#[inline]
pub fn laser_fan_position<T: RealField>(
    q: &Vector3<T>,
    normal: &Vector3<T>,
    middle: &[f64; 3],
    half_angle_rad: f64,
) -> T {
    let constant = |c: f64| T::from_f64(c).unwrap();
    let middle = Vector3::from(middle.map(constant));
    let (x, y) = (middle.dot(q), normal.cross(&middle).dot(q));
    let r = (x.clone() * x.clone() + y.clone() * y.clone()).sqrt();
    // The half-angle form of atan2(y, x): one branch over the whole circle.
    let angle = (y / (r + x)).atan() * constant(2.0);
    let t = angle / constant(half_angle_rad);
    let size = t.clone().abs();
    let left = constant(1.0 + END_WIDTH) - size.clone();
    if size <= constant(1.0 - END_WIDTH) {
        t
    } else if left <= T::zero() {
        T::one().copysign(t)
    } else {
        (T::one() - left.clone() * left / constant(4.0 * END_WIDTH)).copysign(t)
    }
}

/// The slope of [`laser_fan_position`] by `φ / half_angle` where it is `t`.
fn laser_fan_slope(t: f64) -> f64 {
    ((1.0 - t.abs()) / END_WIDTH).clamp(0.0, 1.0).sqrt()
}

/// The Legendre polynomials of order 3 to 6 at `t` ([`LaserShape`]).
/// Workspace-internal.
#[doc(hidden)]
#[inline]
pub fn laser_shape_basis<T: RealField>(t: &T) -> [T; 4] {
    let c = |c: f64| T::from_f64(c).unwrap();
    let t2 = t.clone() * t.clone();
    [
        (t2.clone() * c(2.5) - c(1.5)) * t.clone(),
        (t2.clone() * c(4.375) - c(3.75)) * t2.clone() + c(0.375),
        ((t2.clone() * c(7.875) - c(8.75)) * t2.clone() + c(1.875)) * t.clone(),
        ((t2.clone() * c(14.4375) - c(19.6875)) * t2.clone() + c(6.5625)) * t2 - c(0.3125),
    ]
}

/// The derivatives of [`laser_shape_basis`] by `t`.
fn laser_shape_slopes(t: f64) -> [f64; 4] {
    let t2 = t * t;
    [
        7.5 * t2 - 1.5,
        (17.5 * t2 - 7.5) * t,
        (39.375 * t2 - 26.25) * t2 + 1.875,
        ((86.625 * t2 - 78.75) * t2 + 13.125) * t,
    ]
}

/// Laser plane in camera frame: unit normal + signed distance.
///
/// The plane equation is: n̂ · p + d = 0
/// where p is a point in camera coordinates.
///
/// A plane may carry a [`bend`](Self::bend), when the calibration estimated
/// one: the laser's sheet then leaves the plane by up to a few tenths of a
/// millimetre. Measure with [`intersect`](Self::intersect) or
/// [`point_distance`](Self::point_distance), which follow the bent sheet;
/// [`normal`](Self::normal) and [`distance`](Self::distance) are the plane
/// closest to it.
///
/// A plane is valid by construction: its normal has unit length (within
/// `1e-9`) and every value is finite, and a plane read from JSON is checked
/// the same way.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(try_from = "LaserPlaneRaw")]
#[non_exhaustive]
pub struct LaserPlane {
    /// Unit normal vector in camera frame. Serializes as `[nx, ny, nz]`.
    #[cfg_attr(feature = "schemars", schemars(with = "[f64; 3]"))]
    normal: Unit<Vector3<f64>>,
    /// Signed distance from camera origin
    distance: f64,
    /// The bend of the laser's sheet, when one was estimated. Absent: the
    /// sheet is the plane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bend: Option<LaserBend>,
}

/// The wire form of [`LaserPlane`], validated on conversion; it also
/// describes its JSON Schema.
#[derive(Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(rename = "LaserPlane"))]
struct LaserPlaneRaw {
    /// Unit normal vector in camera frame. Serializes as `[nx, ny, nz]`.
    #[cfg_attr(feature = "schemars", schemars(with = "[f64; 3]"))]
    normal: Vector3<f64>,
    /// Signed distance from camera origin
    distance: f64,
    /// The bend of the laser's sheet, when one was estimated. Absent: the
    /// sheet is the plane.
    bend: Option<LaserBend>,
}

impl TryFrom<LaserPlaneRaw> for LaserPlane {
    type Error = Error;

    fn try_from(raw: LaserPlaneRaw) -> Result<Self, Self::Error> {
        let plane = Self::new(raw.normal, raw.distance)?;
        match raw.bend {
            Some(bend) => plane.with_bend(bend),
            None => Ok(plane),
        }
    }
}

/// How far from 1 a unit normal's length may be.
const UNIT_NORMAL_TOLERANCE: f64 = 1e-9;

/// How far off the plane a bend's gradient may point. Off-plane, it moves a
/// point of the sheet by its size times the bend times the sheet's distance
/// from the plane: under a nanometre for a millimetre of distance.
const GRADIENT_TOLERANCE: f64 = 1e-3;

/// The smallest `|n · b|` of a ray `b` and a normal `n` that intersect.
const MIN_INCIDENCE_SINE: f64 = 1e-9;

/// The signed distance of a point from a laser's sheet and its first
/// derivatives ([`LaserPlane::sheet_at`]).
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct SheetDerivatives {
    /// `n̂ · p + d − κ (|q| − g · q) − |q| Σ cₖ Pₖ`, metres.
    pub value: f64,
    /// By the point: the sheet's normal there, of unit length up to the
    /// square of the bend.
    pub d_point: Vector3<f64>,
    /// By the plane's normal, its three components taken as free.
    pub d_normal: Vector3<f64>,
    /// By the plane's distance.
    pub d_distance: f64,
    /// By the bend; `None` for a plane without one.
    pub d_bend: Option<f64>,
    /// By the coefficients of the shape; `None` for a sheet without one.
    pub d_shape: Option<[f64; 4]>,
}

impl LaserPlane {
    /// The plane `n̂ · p + d = 0` with unit normal `normal` and signed
    /// distance `distance` from the camera origin.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] unless every value is finite and the normal
    /// has unit length (within `1e-9`). `distance` is a distance only for a
    /// unit normal, so a normal of another length is rejected rather than
    /// rescaled: rescaling the normal alone would move the plane. For a plane
    /// equation `n · p + d = 0` with any nonzero `n`, use
    /// [`LaserPlane::from_coefficients`].
    pub fn new(normal: Vector3<f64>, distance: f64) -> Result<Self, Error> {
        if !(distance.is_finite() && normal.iter().all(|c| c.is_finite())) {
            return Err(Error::invalid_input(format!(
                "a laser plane must be finite, got normal [{}, {}, {}] and distance {distance}",
                normal.x, normal.y, normal.z
            )));
        }
        let length = normal.norm();
        if (length - 1.0).abs() > UNIT_NORMAL_TOLERANCE {
            return Err(Error::invalid_input(format!(
                "a laser plane's normal must have unit length, got {length}; divide the \
                 normal and the distance by its length (LaserPlane::from_coefficients)"
            )));
        }
        Ok(Self {
            normal: Unit::new_normalize(normal),
            distance,
            bend: None,
        })
    }

    /// The same plane with the bend `bend` of its sheet.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when the bend's gradient, or the middle of
    /// its shape's fan, points out of the plane by more than `1e-3`.
    pub fn with_bend(mut self, bend: LaserBend) -> Result<Self, Error> {
        let off_plane = self.normal.dot(&Vector3::from(bend.gradient));
        if off_plane.abs() > GRADIENT_TOLERANCE {
            return Err(Error::invalid_input(format!(
                "the gradient of a laser's bend must lie in its plane, got {:?}, which points \
                 {off_plane} along the normal",
                bend.gradient
            )));
        }
        if let Some(shape) = &bend.shape {
            let off_plane = self.normal.dot(&Vector3::from(shape.middle));
            if off_plane.abs() > GRADIENT_TOLERANCE {
                return Err(Error::invalid_input(format!(
                    "the middle of a laser's fan must lie in its plane, got {:?}, which points \
                     {off_plane} along the normal",
                    shape.middle
                )));
            }
        }
        self.bend = Some(bend);
        Ok(self)
    }

    /// The plane alone, without the bend of its sheet.
    pub fn without_bend(mut self) -> Self {
        self.bend = None;
        self
    }

    /// The bend of the laser's sheet, with its [`LaserShape`] when one was
    /// estimated; `None` when the sheet is the plane.
    pub fn bend(&self) -> Option<&LaserBend> {
        self.bend.as_ref()
    }

    /// The plane `n · p + d = 0` for any nonzero, finite `n`: both are
    /// divided by `|n|`, which leaves the plane where it is.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a value that is not finite or a zero
    /// normal.
    pub fn from_coefficients(n: Vector3<f64>, d: f64) -> Result<Self, Error> {
        let length = n.norm();
        if !(length.is_finite() && length > 0.0 && d.is_finite()) {
            return Err(Error::invalid_input(format!(
                "a plane equation needs a finite, nonzero normal and a finite offset, got \
                 [{}, {}, {}] and {d}",
                n.x, n.y, n.z
            )));
        }
        Self::new(n / length, d / length)
    }

    /// The unit normal of the plane, in the camera frame.
    pub fn normal(&self) -> Unit<Vector3<f64>> {
        self.normal
    }

    /// The plane's signed distance from the camera origin, metres:
    /// `n̂ · p + d = 0`.
    pub fn distance(&self) -> f64 {
        self.distance
    }

    /// Compute signed distance from a point to the laser's sheet: the plane,
    /// or with a [`bend`](Self::bend) the bent sheet (to first order in the
    /// distance, and exactly zero on it).
    ///
    /// Returns positive if the point is on the side the normal points to,
    /// negative otherwise.
    pub fn point_distance(&self, point: &Pt3) -> f64 {
        let off_plane = self.normal.dot(&point.coords) + self.distance;
        match &self.bend {
            None => off_plane,
            Some(bend) => {
                let q = point.coords - self.apex_foot(bend);
                let bent = bend.bend_rad * (q.norm() - Vector3::from(bend.gradient).dot(&q));
                off_plane - bent - q.norm() * self.shape_toward(&q)
            }
        }
    }

    /// `Σ cₖ Pₖ`, radians, of the sheet's [`LaserShape`] in the direction `q`
    /// from the foot of the laser's apex: how far, per metre from it, the
    /// sheet leaves its bent plane. Zero without a shape. Workspace-internal:
    /// hidden from the docs and outside the semver promise.
    #[doc(hidden)]
    pub fn shape_toward(&self, q: &Vector3<f64>) -> f64 {
        let Some(shape) = self.bend.as_ref().and_then(LaserBend::shape) else {
            return 0.0;
        };
        let t = laser_fan_position(
            q,
            &self.normal.into_inner(),
            &shape.middle,
            shape.half_angle_rad,
        );
        let basis = laser_shape_basis(&t);
        shape
            .coefficients_rad
            .iter()
            .zip(basis)
            .map(|(c, p)| c * p)
            .sum()
    }

    /// The foot of `bend`'s apex on the plane, the tip of the cone.
    fn apex_foot(&self, bend: &LaserBend) -> Vector3<f64> {
        let apex = Vector3::from(bend.apex);
        apex - self.normal.into_inner() * (self.normal.dot(&apex) + self.distance)
    }

    /// The point where the ray from `origin` along `direction` (any length)
    /// meets the laser's sheet: the plane, or with a [`bend`](Self::bend)
    /// the bent sheet. All are in the plane's frame, metres.
    ///
    /// This is the measurement of a laser triangulation sensor: the ray of a
    /// laser pixel, from the camera, meets the sheet at the lit point.
    ///
    /// `None` for a ray parallel to the sheet or one that meets it behind
    /// the origin.
    pub fn intersect(&self, origin: &Pt3, direction: &Vector3<f64>) -> Option<Pt3> {
        /// Newton steps on a bent sheet; the plane's intersection starts
        /// them a fraction of a millimetre off, and two or three suffice.
        const MAX_STEPS: usize = 20;

        let direction = direction.try_normalize(0.0)?;
        let along = self.normal.dot(&direction);
        if along.abs() <= MIN_INCIDENCE_SINE {
            return None;
        }
        let mut t = -(self.normal.dot(&origin.coords) + self.distance) / along;
        if self.bend.is_some() {
            let mut converged = false;
            for _ in 0..MAX_STEPS {
                let at = self.sheet_at(&(origin + direction * t));
                let slope = at.d_point.dot(&direction);
                if slope.abs() <= MIN_INCIDENCE_SINE {
                    return None;
                }
                let step = at.value / slope;
                t -= step;
                if step.abs() <= 1e-14 * t.abs() {
                    converged = true;
                    break;
                }
                // Rounding of the residual keeps the last steps from
                // shrinking further: a picometre per metre is enough.
                converged = step.abs() <= 1e-12 * t.abs();
            }
            if !converged {
                return None;
            }
        }
        // A NaN of the ray ends here.
        (t.is_finite() && t > 0.0).then(|| origin + direction * t)
    }

    /// [`point_distance`](Self::point_distance) with its derivatives by the
    /// point and by the plane's parameters, the apex and the gradient held.
    /// Workspace-internal: hidden from the docs and outside the semver
    /// promise.
    #[doc(hidden)]
    pub fn sheet_at(&self, point: &Pt3) -> SheetDerivatives {
        let n = self.normal.into_inner();
        let off_plane = n.dot(&point.coords) + self.distance;
        let Some(bend) = &self.bend else {
            return SheetDerivatives {
                value: off_plane,
                d_point: n,
                d_normal: point.coords,
                d_distance: 1.0,
                d_bend: None,
                d_shape: None,
            };
        };
        let kappa = bend.bend_rad;
        let gradient = Vector3::from(bend.gradient);
        let apex = Vector3::from(bend.apex);
        let height = n.dot(&apex) + self.distance;
        let q = point.coords - (apex - n * height);
        let r = q.norm();
        // By q of |q| − g · q; at the tip itself the first term has no
        // derivative and is left out.
        let w = q.try_normalize(0.0).unwrap_or_default() - gradient;
        let excess = r - gradient.dot(&q);
        // q moves with the plane as its foot does: ∂q/∂n = n aᵀ + h I and
        // ∂q/∂d = n.
        let mut at = SheetDerivatives {
            value: off_plane - kappa * excess,
            d_point: n - w * kappa,
            d_normal: point.coords - (apex * w.dot(&n) + w * height) * kappa,
            d_distance: 1.0 - kappa * w.dot(&n),
            d_bend: Some(-excess),
            d_shape: None,
        };
        let Some(shape) = &bend.shape else {
            return at;
        };
        let t = laser_fan_position(&q, &n, &shape.middle, shape.half_angle_rad);
        let basis = laser_shape_basis(&t);
        let sum = |values: &[f64; 4]| -> f64 {
            let terms = shape.coefficients_rad.iter().zip(values);
            terms.map(|(c, v)| c * v).sum()
        };
        let height_per_metre = sum(&basis);
        // By the angle.
        let slope = sum(&laser_shape_slopes(t)) * laser_fan_slope(t) / shape.half_angle_rad;
        // The angle's derivatives, of atan2(across · q, middle · q) with
        // across = n × middle: by q, and by n with q held.
        let middle = Vector3::from(shape.middle);
        let across = n.cross(&middle);
        let (x, y) = (middle.dot(&q), across.dot(&q));
        let rho2 = x * x + y * y;
        let (angle_by_q, angle_by_n) = if rho2 > 0.0 {
            (
                (across * x - middle * y) / rho2,
                middle.cross(&q) * (x / rho2),
            )
        } else {
            (Vector3::zeros(), Vector3::zeros())
        };
        let by_q =
            q.try_normalize(0.0).unwrap_or_default() * height_per_metre + angle_by_q * (r * slope);
        at.value -= r * height_per_metre;
        at.d_point -= by_q;
        at.d_normal -= apex * by_q.dot(&n) + by_q * height + angle_by_n * (r * slope);
        at.d_distance -= by_q.dot(&n);
        at.d_shape = Some(basis.map(|p| -r * p));
        at
    }

    /// Transform this plane from frame A to frame B.
    ///
    /// Given `T_B_A` (a pose that maps points from frame A to frame B, i.e.
    /// `p_B = T_B_A * p_A`), compute the plane equation in frame B:
    /// `n_B · p_B + d_B = 0`.
    ///
    /// Derivation: `p_A = R^T (p_B - t)` where `(R, t) = T_B_A`, so
    /// `n_A · p_A + d_A = (R n_A) · p_B + (d_A - (R n_A) · t) = 0`.
    ///
    /// A [`bend`](Self::bend) moves with the plane: its apex as a point, its
    /// gradient and the middle of its shape's fan as directions.
    pub fn transform_by(&self, t_b_a: &Iso3) -> Self {
        let r = t_b_a.rotation.to_rotation_matrix();
        let t = t_b_a.translation.vector;
        let n_b = r * self.normal.into_inner();
        let d_b = self.distance - n_b.dot(&t);
        Self {
            normal: Unit::new_normalize(n_b),
            distance: d_b,
            bend: self.bend.map(|bend| LaserBend {
                apex: (t_b_a * Pt3::from(bend.apex)).into(),
                gradient: (r * Vector3::from(bend.gradient)).into(),
                bend_rad: bend.bend_rad,
                shape: bend.shape.map(|shape| LaserShape {
                    middle: (r * Vector3::from(shape.middle)).into(),
                    ..shape
                }),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plane_needs_a_unit_normal_and_finite_values() {
        let plane = LaserPlane::new(Vector3::new(0.0, 0.6, 0.8), -0.5).unwrap();
        assert!((plane.normal().norm() - 1.0).abs() < 1e-15);
        assert_eq!(plane.distance(), -0.5);
        assert!(LaserPlane::new(Vector3::new(0.0, 0.0, 2.0), -0.5).is_err());
        assert!(LaserPlane::new(Vector3::new(0.0, 0.0, 1.0), f64::NAN).is_err());
        assert!(LaserPlane::new(Vector3::new(f64::INFINITY, 0.0, 1.0), 0.0).is_err());
    }

    #[test]
    fn coefficients_are_divided_by_the_normal_length() {
        // 2z − 1 = 0 is the plane z = 0.5: both parts are halved.
        let plane = LaserPlane::from_coefficients(Vector3::new(0.0, 0.0, 2.0), -1.0).unwrap();
        assert!((plane.normal().z - 1.0).abs() < 1e-15);
        assert!((plane.distance() + 0.5).abs() < 1e-15);
        assert!(plane.point_distance(&Pt3::new(3.0, -1.0, 0.5)).abs() < 1e-15);
        assert!(LaserPlane::from_coefficients(Vector3::zeros(), 1.0).is_err());
    }

    #[test]
    fn deserialization_validates_and_round_trips() {
        let plane = LaserPlane::new(Vector3::new(0.0, 0.6, 0.8), -0.25).unwrap();
        let json = serde_json::to_string(&plane).unwrap();
        let back: LaserPlane = serde_json::from_str(&json).unwrap();
        assert_eq!(back.normal(), plane.normal());
        assert_eq!(back.distance(), plane.distance());
        // A normal of another length, as hand-written JSON can carry: rejected,
        // not silently renormalized (which would move the plane).
        let err = serde_json::from_str::<LaserPlane>(r#"{"normal":[0.0,0.0,2.0],"distance":-0.5}"#)
            .unwrap_err();
        assert!(err.to_string().contains("unit length"), "{err}");
        assert!(
            serde_json::from_str::<LaserPlane>(r#"{"normal":[0.0,0.0,1.0],"distance":null}"#)
                .is_err()
        );
    }

    #[test]
    fn plane_point_distance() {
        // Plane: z = 0.5 (parallel to XY plane)
        // Normal: [0, 0, 1], distance: -0.5
        let plane = LaserPlane::new((Vector3::new(0.0, 0.0, 1.0)).normalize(), -0.5).unwrap();

        // Point on the plane
        let p1 = Pt3::new(1.0, 2.0, 0.5);
        assert!(plane.point_distance(&p1).abs() < 1e-10);

        // Point above the plane
        let p2 = Pt3::new(1.0, 2.0, 0.7);
        assert!((plane.point_distance(&p2) - 0.2).abs() < 1e-10);

        // Point below the plane
        let p3 = Pt3::new(1.0, 2.0, 0.3);
        assert!((plane.point_distance(&p3) + 0.2).abs() < 1e-10);
    }

    #[test]
    fn plane_transform_identity_is_noop() {
        let plane = LaserPlane::new((Vector3::new(0.1, -0.2, 0.9)).normalize(), -0.4).unwrap();
        let t = Iso3::identity();
        let out = plane.transform_by(&t);
        assert!((plane.normal.x - out.normal.x).abs() < 1e-12);
        assert!((plane.normal.y - out.normal.y).abs() < 1e-12);
        assert!((plane.normal.z - out.normal.z).abs() < 1e-12);
        assert!((plane.distance - out.distance).abs() < 1e-12);
    }

    #[test]
    fn plane_transform_preserves_geometry() {
        use nalgebra::{Rotation3, Translation3};
        let plane = LaserPlane::new((Vector3::new(0.2, 0.3, 0.95)).normalize(), -0.5).unwrap();
        let t_b_a = Iso3::from_parts(
            Translation3::new(0.1, -0.05, 0.2),
            Rotation3::from_euler_angles(0.2, -0.1, 0.15).into(),
        );
        let plane_b = plane.transform_by(&t_b_a);

        // Pick a point on the original plane and verify its image is on the new plane.
        let n_a = plane.normal.into_inner();
        let p_a_on_plane = Pt3::from(-plane.distance * n_a);
        let p_b = t_b_a.transform_point(&p_a_on_plane);
        assert!(
            plane_b.point_distance(&p_b).abs() < 1e-10,
            "transformed point not on transformed plane: {}",
            plane_b.point_distance(&p_b)
        );
    }

    /// A plane 0.2 m in front of a laser at `[0, -0.03, 0.01]`, tilted, with
    /// the bend `kappa` and the gradient of a fan 0.9 along its middle.
    fn bent(kappa: f64) -> LaserPlane {
        let plane = LaserPlane::new(Vector3::new(0.1, 0.8, 0.59).normalize(), -0.1).unwrap();
        let n = plane.normal().into_inner();
        let middle = (Vector3::z() - n * n.z).normalize();
        plane
            .with_bend(LaserBend::new([0.0, -0.03, 0.01], (middle * 0.9).into(), kappa).unwrap())
            .unwrap()
    }

    #[test]
    fn a_bend_is_validated_and_survives_json() {
        let plane = bent(0.012);
        let json = serde_json::to_string(&plane).unwrap();
        let back: LaserPlane = serde_json::from_str(&json).unwrap();
        assert_eq!(back.bend(), plane.bend());
        // Without a bend the wire form is the one of a plane alone.
        assert_eq!(
            serde_json::to_string(&LaserPlane::new(Vector3::z(), -0.5).unwrap()).unwrap(),
            r#"{"normal":[0.0,0.0,1.0],"distance":-0.5}"#
        );
        assert!(plane.without_bend().bend().is_none());

        assert!(LaserBend::new([0.0; 3], [0.0; 3], 0.2).is_err());
        assert!(LaserBend::new([0.0; 3], [0.0; 3], f64::NAN).is_err());
        assert!(LaserBend::new([f64::INFINITY, 0.0, 0.0], [0.0; 3], 0.0).is_err());
        // The gradient lies in the plane.
        let along_normal = LaserBend::new([0.0; 3], [0.0, 0.0, 0.5], 0.01).unwrap();
        let err = LaserPlane::new(Vector3::z(), -0.5)
            .unwrap()
            .with_bend(along_normal)
            .unwrap_err();
        assert!(err.to_string().contains("in its plane"), "{err}");
        let json = r#"{"normal":[0.0,0.0,1.0],"distance":-0.5,
            "bend":{"apex":[0.0,0.0,0.0],"gradient":[1.0,0.0,0.0],"bend_rad":0.3}}"#;
        assert!(serde_json::from_str::<LaserPlane>(json).is_err());
    }

    #[test]
    fn a_ray_meets_the_sheet_where_its_distance_is_zero() {
        let origin = Pt3::new(0.001, -0.002, 0.0);
        for kappa in [0.0, 0.02, -0.02, 0.15] {
            for (x, y) in [(-0.4, 0.2), (0.0, 0.0), (0.3, -0.1)] {
                let direction = Vector3::new(x, y, 1.0);
                let p = bent(kappa).intersect(&origin, &direction).unwrap();
                assert!(bent(kappa).point_distance(&p).abs() < 1e-15, "{kappa} {x}");
                assert!((p - origin).cross(&direction).norm() < 1e-15);
                let flat = bent(kappa).without_bend().intersect(&origin, &direction);
                let apart = (flat.unwrap() - p).norm();
                assert_eq!(apart > 1e-6, kappa != 0.0, "{kappa}: {apart}");
            }
        }
        // Parallel to the plane, behind the origin, no direction.
        let plane = LaserPlane::new(Vector3::z(), -0.5).unwrap();
        assert!(plane.intersect(&Pt3::origin(), &Vector3::x()).is_none());
        assert!(plane.intersect(&Pt3::origin(), &-Vector3::z()).is_none());
        assert!(plane.intersect(&Pt3::origin(), &Vector3::zeros()).is_none());
    }

    #[test]
    fn a_bent_sheet_is_a_circular_cone_from_the_apex() {
        // Every ray from the foot of the apex to a point of the sheet makes
        // one angle with the cone's axis, n + κ g.
        let plane = bent(0.05);
        let bend = *plane.bend().unwrap();
        let foot = plane.apex_foot(&bend);
        let axis = (plane.normal().into_inner() + Vector3::from(bend.gradient) * 0.05).normalize();
        let angles: Vec<f64> = [(-0.5, 0.1), (0.0, 0.0), (0.2, -0.2), (0.6, 0.3)]
            .map(|(x, y)| {
                let p = plane
                    .intersect(&Pt3::origin(), &Vector3::new(x, y, 1.0))
                    .unwrap();
                axis.dot(&(p.coords - foot).normalize())
            })
            .to_vec();
        for a in &angles {
            assert!((a - angles[0]).abs() < 1e-14, "{angles:?}");
        }
    }

    #[test]
    fn sheet_derivatives_match_finite_differences() {
        let plane = bent(0.03);
        let bend = *plane.bend().unwrap();
        let p = Pt3::new(0.03, 0.02, 0.15);
        let at = plane.sheet_at(&p);
        assert!((at.value - plane.point_distance(&p)).abs() < 1e-16);
        // The normal's components are taken as free: evaluate on raw values.
        let value = |n: Vector3<f64>, d: f64, kappa: f64, p: Pt3| {
            LaserPlane {
                normal: Unit::new_unchecked(n),
                distance: d,
                bend: Some(LaserBend {
                    bend_rad: kappa,
                    ..bend
                }),
            }
            .point_distance(&p)
        };
        let (n, d, k) = (plane.normal().into_inner(), plane.distance(), 0.03);
        let h = 1e-6;
        for axis in 0..3 {
            let e = Vector3::ith(axis, h);
            let by_point = (value(n, d, k, p + e) - value(n, d, k, p - e)) / (2.0 * h);
            assert!((by_point - at.d_point[axis]).abs() < 1e-9);
            let by_normal = (value(n + e, d, k, p) - value(n - e, d, k, p)) / (2.0 * h);
            assert!((by_normal - at.d_normal[axis]).abs() < 1e-9);
        }
        let by_distance = (value(n, d + h, k, p) - value(n, d - h, k, p)) / (2.0 * h);
        assert!((by_distance - at.d_distance).abs() < 1e-9);
        let by_bend = (value(n, d, k + h, p) - value(n, d, k - h, p)) / (2.0 * h);
        assert!((by_bend - at.d_bend.unwrap()).abs() < 1e-9);
    }

    #[test]
    fn a_bend_moves_with_its_plane() {
        use nalgebra::{Rotation3, Translation3};
        let t = Iso3::from_parts(
            Translation3::new(0.1, -0.05, 0.2),
            Rotation3::from_euler_angles(0.2, -0.1, 0.15).into(),
        );
        let (origin, direction) = (Pt3::new(0.0, 0.0, 0.01), Vector3::new(0.2, -0.1, 1.0));
        let plane = bent(-0.02);
        let here = plane.intersect(&origin, &direction).unwrap();
        let there = plane
            .transform_by(&t)
            .intersect(&(t * origin), &(t * direction))
            .unwrap();
        assert!((t * here - there).norm() < 1e-15);
    }

    /// The same sheet named by another plane: tilted by up to the bend's
    /// size, with the gradient that goes with it, it is the same surface.
    #[test]
    fn the_gradient_only_chooses_the_plane() {
        let plane = bent(0.02);
        let bend = *plane.bend().unwrap();
        let n = plane.normal().into_inner();
        let foot = plane.apex_foot(&bend);
        // The cone is `axis · q = κ |q|`; split `axis` along a new normal.
        let axis = n + Vector3::from(bend.gradient) * bend.bend_rad;
        let normal = (n + Vector3::new(0.003, 0.001, -0.002)).normalize();
        let scale = 1.0 / normal.dot(&axis);
        let kappa = bend.bend_rad * scale;
        let gradient = (axis * scale - normal) / kappa;
        let other = LaserPlane::new(normal, -normal.dot(&foot))
            .unwrap()
            .with_bend(LaserBend::new(foot.into(), gradient.into(), kappa).unwrap())
            .unwrap();
        assert!((gradient - Vector3::from(bend.gradient)).norm() > 0.1);
        assert!((kappa / bend.bend_rad - 1.0).abs() < 1e-4);
        for (x, y) in [(-0.4, 0.2), (0.0, 0.0), (0.4, 0.2)] {
            let ray = Vector3::new(x, y, 1.0);
            let a = plane.intersect(&Pt3::origin(), &ray).unwrap();
            let b = other.intersect(&Pt3::origin(), &ray).unwrap();
            assert!((a - b).norm() < 1e-14, "{}", (a - b).norm());
        }
    }

    /// [`bent`] with a shape of the size real sheets have, over a fan of
    /// 0.3 rad to each side.
    fn shaped(kappa: f64, size: f64) -> LaserPlane {
        let plane = bent(kappa);
        let bend = *plane.bend().unwrap();
        let middle = Vector3::from(bend.gradient()).normalize();
        let shape = LaserShape::new(
            middle.into(),
            0.3,
            [size, -0.7 * size, 0.5 * size, 0.9 * size],
        );
        plane.with_bend(bend.with_shape(shape.unwrap())).unwrap()
    }

    #[test]
    fn a_shape_is_validated_and_survives_json() {
        let plane = shaped(0.012, 1e-3);
        let json = serde_json::to_string(&plane).unwrap();
        let back: LaserPlane = serde_json::from_str(&json).unwrap();
        assert_eq!(back.bend(), plane.bend());
        assert_eq!(serde_json::to_string(&back).unwrap(), json);
        // Without a shape the wire form is the one of a bend alone.
        let bend = plane.bend().unwrap().without_shape();
        assert!(bend.shape().is_none());
        assert!(!serde_json::to_string(&bend).unwrap().contains("shape"));

        let x = [1.0, 0.0, 0.0];
        assert!(LaserShape::new(x, 0.3, [0.0; 4]).is_ok());
        assert!(LaserShape::new([0.9, 0.0, 0.0], 0.3, [0.0; 4]).is_err());
        assert!(LaserShape::new([f64::NAN, 0.0, 0.0], 0.3, [0.0; 4]).is_err());
        for half in [0.0, -0.1, 1.6, f64::NAN] {
            assert!(LaserShape::new(x, half, [0.0; 4]).is_err(), "{half}");
        }
        for c in [0.01, -0.01, f64::NAN] {
            assert!(LaserShape::new(x, 0.3, [0.0, c, 0.0, 0.0]).is_err(), "{c}");
        }
        // The middle lies in the plane, also read from JSON.
        let off = LaserShape::new([0.0, 0.0, 1.0], 0.3, [0.0; 4]).unwrap();
        let bend = LaserBend::new([0.0; 3], x, 0.01).unwrap().with_shape(off);
        let flat = LaserPlane::new(Vector3::z(), -0.5).unwrap();
        let err = flat.with_bend(bend).unwrap_err();
        assert!(err.to_string().contains("fan"), "{err}");
        let bad = json.replace(r#""half_angle_rad":0.3"#, r#""half_angle_rad":3.0"#);
        assert_ne!(bad, json);
        assert!(serde_json::from_str::<LaserPlane>(&bad).is_err());
    }

    /// The basis is orthogonal and starts past the plane's and the bend's
    /// orders: Legendre's, by its recurrence.
    #[test]
    fn the_shape_is_of_legendre_polynomials() {
        for i in -10..=10 {
            let t = f64::from(i) / 10.0;
            let mut p = [1.0, t, 0.0, 0.0, 0.0, 0.0, 0.0];
            for k in 1..6 {
                let n = k as f64;
                p[k + 1] = ((2.0 * n + 1.0) * t * p[k] - n * p[k - 1]) / (n + 1.0);
            }
            let (basis, slopes) = (laser_shape_basis(&t), laser_shape_slopes(t));
            let h = 1e-6;
            let (up, down) = (laser_shape_basis(&(t + h)), laser_shape_basis(&(t - h)));
            for k in 0..4 {
                assert!((basis[k] - p[k + 3]).abs() < 1e-14, "P{} at {t}", k + 3);
                let slope = (up[k] - down[k]) / (2.0 * h);
                assert!((slopes[k] - slope).abs() < 1e-8, "P{}' at {t}", k + 3);
            }
        }
    }

    #[test]
    fn a_shape_follows_its_fan_and_is_held_beyond_it() {
        let plane = shaped(0.0, 1e-3);
        let bend = *plane.bend().unwrap();
        let foot = plane.apex_foot(&bend);
        let n = plane.normal().into_inner();
        let middle = Vector3::from(bend.shape().unwrap().middle());
        let across = n.cross(&middle);
        // How far the sheet is off the plane at the angle `phi`, per metre.
        let off = |phi: f64| {
            let q = (middle * phi.cos() + across * phi.sin()) * 0.2;
            -plane.point_distance(&Pt3::from(foot + q)) / 0.2
        };
        let at = |t: f64| {
            let c = bend.shape().unwrap().coefficients_rad();
            let p = laser_shape_basis(&t);
            (0..4).map(|k| c[k] * p[k]).sum::<f64>()
        };
        for t in [-0.95, -0.6, 0.0, 0.35, 0.9499] {
            assert!((off(0.3 * t) - at(t)).abs() < 1e-15, "{t}");
        }
        // Rounded at the ends, without a step in the value or the slope.
        for (t, held) in [(0.95, 0.95), (1.0, 0.9875), (1.02, 0.9955), (1.05, 1.0)] {
            for sign in [1.0, -1.0] {
                let (at, off) = (at(sign * held), off(0.3 * sign * t));
                assert!((off - at).abs() < 1e-15, "{t}: {off} for {at}");
            }
        }
        // Every polynomial is 1 at the end.
        for beyond in [0.316, 0.5, 1.2, 3.0] {
            assert!((off(beyond) - 1.7e-3).abs() < 1e-15, "{beyond}");
            assert!((off(-beyond) - at(-1.0)).abs() < 1e-15, "-{beyond}");
        }
    }

    #[test]
    fn a_ray_meets_a_shaped_sheet_and_the_sheet_moves_with_its_plane() {
        use nalgebra::{Rotation3, Translation3};
        let t = Iso3::from_parts(
            Translation3::new(0.1, -0.05, 0.2),
            Rotation3::from_euler_angles(0.2, -0.1, 0.15).into(),
        );
        let origin = Pt3::new(0.001, -0.002, 0.0);
        for size in [1e-3, -5e-3] {
            let plane = shaped(0.015, size);
            for i in -40..=40 {
                // Across the fan and well past both its ends.
                let ray = Vector3::new(f64::from(i) * 0.02, -0.1, 1.0);
                let p = plane.intersect(&origin, &ray).unwrap();
                assert!(plane.point_distance(&p).abs() < 1e-14, "{size} {i}");
                let moved = plane.transform_by(&t).intersect(&(t * origin), &(t * ray));
                assert!((t * p - moved.unwrap()).norm() < 1e-14, "{size} {i}");
            }
        }
    }

    #[test]
    fn shaped_sheet_derivatives_match_finite_differences() {
        let plane = shaped(0.03, 4e-3);
        let bend = *plane.bend().unwrap();
        let shape = *bend.shape().unwrap();
        let (n, d) = (plane.normal().into_inner(), plane.distance());
        let foot = plane.apex_foot(&bend);
        let middle = Vector3::from(shape.middle());
        let value = |n: Vector3<f64>, d: f64, c: [f64; 4], p: Pt3| {
            LaserPlane {
                normal: Unit::new_unchecked(n),
                distance: d,
                bend: Some(LaserBend {
                    shape: Some(LaserShape {
                        coefficients_rad: c,
                        ..shape
                    }),
                    ..bend
                }),
            }
            .point_distance(&p)
        };
        // In the fan, close to its ends on both sides of each, and beyond.
        for phi in [-0.5, -0.301, -0.299, -0.1, 0.0, 0.2, 0.299, 0.301, 0.7] {
            let q = (middle * f64::cos(phi) + n.cross(&middle) * f64::sin(phi)) * 0.17;
            let p = Pt3::from(foot + q + n * 2e-4);
            let at = plane.sheet_at(&p);
            assert!((at.value - plane.point_distance(&p)).abs() < 1e-16);
            let (h, c) = (1e-6, shape.coefficients_rad());
            for axis in 0..3 {
                let e = Vector3::ith(axis, h);
                let by_point = (value(n, d, c, p + e) - value(n, d, c, p - e)) / (2.0 * h);
                assert!((by_point - at.d_point[axis]).abs() < 1e-8, "{phi} {axis}");
                let by_normal = (value(n + e, d, c, p) - value(n - e, d, c, p)) / (2.0 * h);
                assert!((by_normal - at.d_normal[axis]).abs() < 1e-8, "{phi} {axis}");
            }
            let by_distance = (value(n, d + h, c, p) - value(n, d - h, c, p)) / (2.0 * h);
            assert!((by_distance - at.d_distance).abs() < 1e-8, "{phi}");
            for k in 0..4 {
                let step = |s: f64| {
                    let mut c = c;
                    c[k] += s;
                    value(n, d, c, p)
                };
                let by_c = (step(h) - step(-h)) / (2.0 * h);
                assert!((by_c - at.d_shape.unwrap()[k]).abs() < 1e-9, "{phi} {k}");
            }
        }
    }
}
