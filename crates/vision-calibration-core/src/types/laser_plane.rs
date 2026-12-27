//! A laser plane in a camera frame.
//!
//! A laser plane is parameterized as (n̂, d) where n̂ is a unit normal vector
//! and d is the signed distance from the camera origin. It may carry a
//! [`LaserBend`]: how far the laser's light sheet leaves the plane.

use crate::{Error, Iso3, Pt3};
use nalgebra::{Unit, Vector3};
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
}

impl TryFrom<LaserBendRaw> for LaserBend {
    type Error = Error;

    fn try_from(raw: LaserBendRaw) -> Result<Self, Self::Error> {
        Self::new(raw.apex, raw.gradient, raw.bend_rad)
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
        })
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
    /// `n̂ · p + d − κ (|q| − g · q)`, metres.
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
    /// [`Error::InvalidInput`] when the bend's gradient points out of the
    /// plane by more than `1e-3`.
    pub fn with_bend(mut self, bend: LaserBend) -> Result<Self, Error> {
        let off_plane = self.normal.dot(&Vector3::from(bend.gradient));
        if off_plane.abs() > GRADIENT_TOLERANCE {
            return Err(Error::invalid_input(format!(
                "the gradient of a laser's bend must lie in its plane, got {:?}, which points \
                 {off_plane} along the normal",
                bend.gradient
            )));
        }
        self.bend = Some(bend);
        Ok(self)
    }

    /// The plane alone, without the bend of its sheet.
    pub fn without_bend(mut self) -> Self {
        self.bend = None;
        self
    }

    /// The bend of the laser's sheet; `None` when the sheet is the plane.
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
                off_plane - bend.bend_rad * (q.norm() - Vector3::from(bend.gradient).dot(&q))
            }
        }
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
        SheetDerivatives {
            value: off_plane - kappa * excess,
            d_point: n - w * kappa,
            d_normal: point.coords - (apex * w.dot(&n) + w * height) * kappa,
            d_distance: 1.0 - kappa * w.dot(&n),
            d_bend: Some(-excess),
        }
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
    /// gradient as a direction.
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
}
