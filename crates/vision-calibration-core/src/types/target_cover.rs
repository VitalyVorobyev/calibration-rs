//! A transparent plane-parallel cover over a planar target.
//!
//! A pattern point `P` under a cover of thickness `t` and refractive index
//! `n` is seen along a refracted ray: from `P` through the cover to the
//! point `Q` where the ray leaves the cover's top surface, then in air to
//! the camera centre `C`. A central camera images `Q` exactly, so the exact
//! forward model of a covered target projects `Q` in place of `P`. `Q`
//! depends on where the camera is: each camera sees the pattern displaced
//! toward its own foot point on the target, by `t·(1 − 1/n)` along the
//! line of sight at normal incidence and more at oblique incidence.
//!
//! # Frame and solution
//!
//! Target frame, the pattern on `z = 0` (a point's own `z` is honoured).
//! The cover lies on the side of the pattern the camera is on, between the
//! pattern and `z = ±t`. With `d = C − P`, `h = |d_z|` the camera's height
//! above the pattern, `D² = d_x² + d_y²` and the unknown `μ`, the exit point
//! is
//!
//! ```text
//! Q = P + (t·μ·d_x, t·μ·d_y, ±t)
//! ```
//!
//! so `t·μ·D` is its lateral offset and `D·μ` the tangent of the ray's angle
//! in the cover. Snell's law at the top surface, `sin θ_air = n·sin θ_cover`,
//! reads
//!
//! ```text
//! G(μ) = n·μ·√((h − t)² + D²(1 − tμ)²) − (1 − tμ)·√(1 + D²μ²) = 0.
//! ```
//!
//! `G` is smooth in `μ`, `t` and `d` (it holds `D` only squared, so it has
//! no singularity at normal incidence) and increasing at its root. At `t = 0`
//! the root is `μ₀ = 1/√(n²h² + (n² − 1)D²)`; from there four Newton
//! steps reach the root to machine precision
//! wherever the cover is thinner than the camera's height (the relative
//! error squares each step from `O(t/h)`). Under automatic differentiation
//! the iteration runs on the real parts alone; the last step, taken at the
//! full scalar type from the converged `μ`, has the derivative of the
//! implicit function, `−∂G/∂x / ∂G/∂μ`.
//!
//! A negative `t` is the analytic continuation of the same formula: the
//! surface on the far side and the lateral shift reversed. A fitted
//! thickness can therefore cross zero smoothly.
//!
//! # A laser line under the cover
//!
//! Light that scatters on the pattern under a clear cover, such as a laser
//! line, crosses the cover twice. A ray of the laser's fan leaves its apex
//! `A`, enters the cover at `E` on the top surface, refracts, and lights the
//! pattern point `P`; the camera sees `P` through the cover, at the point
//! `X` of the top surface. Both crossings are the exit-point map above:
//! `X = Q(P, C)` and, the path being reversible, `E = Q(P, A)`.
//!
//! A camera ray gives `X` and its direction `u` (unit, pointing at the
//! target), so `P` follows in closed form
//! ([`cover_refract_to_pattern`]): Snell's law keeps the tangential part of
//! the direction up to the factor `1/n`, hence
//!
//! ```text
//! P = X + t·u_∥ / √(n² − |u_∥|²) − t·ẑ·side
//! ```
//!
//! with `u_∥` the part of `u` in the surface and `side` the camera's side.
//! [`cover_laser_entry_point`] composes the two: `E` for a camera ray and a
//! laser apex. A laser plane holds its apex and `E`, not `X` or `P`.

use nalgebra::{RealField, Vector3};
use serde::{Deserialize, Serialize};

use crate::linalg::real_part;
use crate::{Error, Iso3, Pt3};

/// Newton steps from `μ₀`: the relative error of `μ` falls as `ε, ε², ε⁴,
/// ε⁸, ε¹⁶` from `ε = O(t/h)`, so four steps are exact to machine precision
/// for `t/h` up to about 0.1 (a 5 mm cover seen from 50 mm) at every
/// incidence; a calibration's covers are thinner still.
const NEWTON_STEPS: usize = 4;

/// Relative Newton step below which `μ` has converged: the error left is of
/// the order of its square, far below machine precision.
const NEWTON_CONVERGED: f64 = 1e-9;

/// A transparent plane-parallel cover over a planar target: a layer of
/// thickness `thickness_m` and refractive index `refractive_index` lying on
/// the pattern, on the side the cameras see it from, such as the front
/// glass of a display a pattern is shown on.
///
/// A cover is valid by construction: both values are finite and the index
/// is at least 1. The thickness may be negative only as an estimate (the
/// analytic continuation of the refraction through zero); a declared
/// thickness is not.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(try_from = "TargetCoverRaw")]
#[non_exhaustive]
pub struct TargetCover {
    /// Thickness of the layer in metres.
    thickness_m: f64,
    /// Refractive index of the layer (1 is air).
    refractive_index: f64,
}

/// The wire form of [`TargetCover`], validated on conversion; it also
/// describes its JSON Schema.
#[derive(Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schemars", schemars(rename = "TargetCover"))]
struct TargetCoverRaw {
    /// Thickness of the layer in metres.
    thickness_m: f64,
    /// Refractive index of the layer (1 is air).
    refractive_index: f64,
}

impl TryFrom<TargetCoverRaw> for TargetCover {
    type Error = Error;

    fn try_from(raw: TargetCoverRaw) -> Result<Self, Self::Error> {
        Self::new(raw.thickness_m, raw.refractive_index)
    }
}

impl TargetCover {
    /// A cover of `thickness_m` metres and refractive index
    /// `refractive_index`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] unless both values are finite and
    /// `refractive_index ≥ 1`.
    pub fn new(thickness_m: f64, refractive_index: f64) -> Result<Self, Error> {
        if !thickness_m.is_finite() {
            return Err(Error::invalid_input(format!(
                "a target cover's thickness must be finite, got {thickness_m}"
            )));
        }
        if !(refractive_index.is_finite() && refractive_index >= 1.0) {
            return Err(Error::invalid_input(format!(
                "a target cover's refractive index must be finite and at least 1, got \
                 {refractive_index}"
            )));
        }
        Ok(Self {
            thickness_m,
            refractive_index,
        })
    }

    /// Thickness of the layer in metres.
    pub fn thickness_m(&self) -> f64 {
        self.thickness_m
    }

    /// Refractive index of the layer.
    pub fn refractive_index(&self) -> f64 {
        self.refractive_index
    }

    /// The point a camera centred at `camera_centre` (target frame) images
    /// for the pattern point `point` (target frame): where the refracted
    /// ray leaves the cover's top surface.
    pub fn exit_point(&self, camera_centre: &Pt3, point: &Pt3) -> Pt3 {
        Pt3::from(cover_exit_point(
            &point.coords,
            &camera_centre.coords,
            self.thickness_m,
            self.refractive_index,
        ))
    }

    /// [`exit_point`](Self::exit_point) for the camera at `cam_se3_target`
    /// (target frame to camera frame).
    pub fn exit_point_in_view(&self, cam_se3_target: &Iso3, point: &Pt3) -> Pt3 {
        let centre = cam_se3_target.inverse_transform_point(&Pt3::origin());
        self.exit_point(&centre, point)
    }

    /// Where the laser light seen along a camera ray entered the cover, for
    /// a line that scatters on the pattern under it: the ray meets the top
    /// surface at `seen` with direction `view_direction` (toward the
    /// target, any length), and the laser's fan starts at `apex`; all in
    /// the target frame. The point lies on the top surface and, with the
    /// apex, on the laser's plane ([`cover_laser_entry_point`]).
    pub fn laser_entry_point(&self, seen: &Pt3, view_direction: &Vector3<f64>, apex: &Pt3) -> Pt3 {
        Pt3::from(cover_laser_entry_point(
            &seen.coords,
            view_direction,
            &apex.coords,
            self.thickness_m,
            self.refractive_index,
        ))
    }

    /// The cover's top surface as a target pose for the camera at
    /// `cam_se3_target` (target frame to camera frame): the target frame
    /// moved by the thickness along its normal toward the camera, so the
    /// surface is its `z = 0` plane. Light scattered on the surface, such
    /// as a laser line, lies there and is seen directly, without
    /// refraction. A camera in the pattern's plane has no side: the pose
    /// comes back unchanged.
    pub fn top_surface_in_view(&self, cam_se3_target: &Iso3) -> Iso3 {
        let centre = cam_se3_target.inverse_transform_point(&Pt3::origin());
        let z = cover_top_surface_z(&centre.coords, self.thickness_m);
        cam_se3_target * nalgebra::Translation3::new(0.0, 0.0, z)
    }
}

/// The height of a cover's top surface in the target frame for a camera
/// centred at `camera_centre` (target frame): `±thickness` on the camera's
/// side of the pattern (`z = 0`), zero for a camera in the pattern's plane;
/// generic over the scalar for automatic differentiation.
#[inline]
pub fn cover_top_surface_z<T: RealField>(camera_centre: &Vector3<T>, thickness: T) -> T {
    let zero = T::zero();
    if camera_centre.z > zero {
        thickness
    } else if camera_centre.z < zero {
        -thickness
    } else {
        zero
    }
}

/// Snell's law at the cover's top surface, `G(μ) = 0`, for one pattern point
/// and camera centre (see the module documentation).
struct Snell<T: RealField> {
    n: T,
    thickness: T,
    /// The camera's height above the pattern.
    h: T,
    /// `(h − t)²`.
    air2: T,
    /// The squared lateral distance `D²`.
    d2: T,
}

impl<T: RealField> Snell<T> {
    /// The same equation without derivatives.
    #[inline]
    fn real_part(&self) -> Snell<f64> {
        Snell {
            n: real_part(&self.n),
            thickness: real_part(&self.thickness),
            h: real_part(&self.h),
            air2: real_part(&self.air2),
            d2: real_part(&self.d2),
        }
    }

    /// The root at zero thickness.
    #[inline]
    fn start(&self) -> T {
        let n2 = self.n.clone() * self.n.clone();
        let h2 = n2.clone() * self.h.clone() * self.h.clone();
        T::one() / (h2 + (n2 - T::one()) * self.d2.clone()).sqrt()
    }

    /// The Newton step `G/G′` at `mu`, to subtract from it.
    #[inline]
    fn step(&self, mu: &T) -> T {
        let Self {
            n,
            thickness,
            air2,
            d2,
            ..
        } = self;
        let s = T::one() - thickness.clone() * mu.clone();
        let a = (air2.clone() + d2.clone() * s.clone() * s.clone()).sqrt();
        let b = (T::one() + d2.clone() * mu.clone() * mu.clone()).sqrt();
        let g = n.clone() * mu.clone() * a.clone() - s.clone() * b.clone();
        let dg = n.clone() * a.clone()
            - n.clone() * mu.clone() * thickness.clone() * d2.clone() * s.clone() / a
            + thickness.clone() * b.clone()
            - s * d2.clone() * mu.clone() / b;
        g / dg
    }

    /// The root `μ`.
    #[inline]
    fn solve(&self) -> T {
        let real = self.real_part();
        let mut mu = real.start();
        for _ in 0..NEWTON_STEPS {
            let step = real.step(&mu);
            mu -= step;
            if step.abs() <= NEWTON_CONVERGED * mu.abs() {
                let mu = T::from_f64(mu).unwrap();
                return mu.clone() - self.step(&mu);
            }
        }
        // A cover about as thick as the camera is high: `NEWTON_STEPS` at the
        // full type, for the derivatives of the point they reach.
        (0..NEWTON_STEPS).fold(self.start(), |mu, _| mu.clone() - self.step(&mu))
    }
}

/// The exit point `Q` of the ray from the pattern point `point` to the
/// camera centre `camera_centre` through a cover of `thickness` and index
/// `refractive_index`, both points in the target frame; generic over the
/// scalar for automatic differentiation (see the module documentation).
///
/// The cover is on the camera's side of the pattern. A camera in the
/// pattern's plane has no side: the point comes back unchanged.
#[inline]
pub fn cover_exit_point<T: RealField>(
    point: &Vector3<T>,
    camera_centre: &Vector3<T>,
    thickness: T,
    refractive_index: f64,
) -> Vector3<T> {
    let d = camera_centre - point;
    let zero = T::zero();
    let side = if d.z > zero {
        T::one()
    } else if d.z < zero {
        -T::one()
    } else {
        return point.clone();
    };
    let h = d.z.clone() * side.clone();
    let air = h.clone() - thickness.clone();
    let mu = Snell {
        n: T::from_f64(refractive_index).unwrap(),
        thickness: thickness.clone(),
        h,
        air2: air.clone() * air,
        d2: d.x.clone() * d.x.clone() + d.y.clone() * d.y.clone(),
    }
    .solve();
    let lateral = thickness.clone() * mu;
    Vector3::new(
        point.x.clone() + lateral.clone() * d.x.clone(),
        point.y.clone() + lateral * d.y.clone(),
        point.z.clone() + side * thickness,
    )
}

/// The pattern point lit by a ray that enters the cover's top surface at
/// `entry` with direction `direction` (any length, pointing into the
/// cover), or, the path being reversible, the pattern point a camera sees
/// along that ray. The surface's normal is the frame's `z` axis (the target
/// frame, or the frame of the top surface); the pattern is `thickness`
/// below `entry` along the ray's side. Generic over the scalar for
/// automatic differentiation; closed form, linear in the thickness, so a
/// negative one continues it (see the module documentation).
///
/// A ray in the surface (`direction.z = 0`) does not enter: the pattern
/// point is then taken on the `−z` side.
#[inline]
pub fn cover_refract_to_pattern<T: RealField>(
    entry: &Vector3<T>,
    direction: &Vector3<T>,
    thickness: T,
    refractive_index: f64,
) -> Vector3<T> {
    let n = T::from_f64(refractive_index).unwrap();
    let norm2 = direction.x.clone() * direction.x.clone()
        + direction.y.clone() * direction.y.clone()
        + direction.z.clone() * direction.z.clone();
    // sin² of the angle in air, and the lateral shift per unit of the
    // tangential direction: t / √(n² − sin²θ) / |direction|.
    let sin2 = (direction.x.clone() * direction.x.clone()
        + direction.y.clone() * direction.y.clone())
        / norm2.clone();
    let scale = thickness.clone() / ((n.clone() * n - sin2) * norm2).sqrt();
    let down = if direction.z > T::zero() {
        thickness
    } else {
        -thickness
    };
    Vector3::new(
        entry.x.clone() + scale.clone() * direction.x.clone(),
        entry.y.clone() + scale * direction.y.clone(),
        entry.z.clone() + down,
    )
}

/// Where the laser light seen along a camera ray entered the cover, for a
/// line that scatters on the pattern under it. The camera ray meets the top
/// surface at `seen` with direction `view_direction` (any length, pointing
/// at the target); it refracts to the pattern point
/// ([`cover_refract_to_pattern`]), and the light that reached that point
/// from the laser's fan apex `apex` entered the cover at the returned point
/// ([`cover_exit_point`] with the apex in place of the camera centre). All
/// in a frame whose `z` axis is the surface normal; generic over the scalar
/// for automatic differentiation.
///
/// The returned point lies on the top surface when the apex is on the
/// camera's side of the cover; the laser plane holds it and the apex. With
/// a zero thickness it is `seen`.
#[inline]
pub fn cover_laser_entry_point<T: RealField>(
    seen: &Vector3<T>,
    view_direction: &Vector3<T>,
    apex: &Vector3<T>,
    thickness: T,
    refractive_index: f64,
) -> Vector3<T> {
    let pattern =
        cover_refract_to_pattern(seen, view_direction, thickness.clone(), refractive_index);
    cover_exit_point(&pattern, apex, thickness, refractive_index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Translation3, UnitQuaternion};

    fn centre() -> Vector3<f64> {
        Vector3::new(0.05, -0.03, 0.2)
    }

    /// The exit point by bisection on the cover angle, independent of the
    /// Newton scheme: `t·tan θc + (h − t)·tan θa = D`, `sin θa = n sin θc`.
    fn bisected(p: &Vector3<f64>, c: &Vector3<f64>, t: f64, n: f64) -> Vector3<f64> {
        let side = (c.z - p.z).signum();
        let h = (c.z - p.z).abs() - t;
        let (dx, dy) = (c.x - p.x, c.y - p.y);
        let d = (dx * dx + dy * dy).sqrt();
        let g = |tc: f64| {
            let sa = n * tc.sin();
            t * tc.tan() + h * sa / (1.0 - sa * sa).sqrt() - d
        };
        let (mut lo, mut hi) = (0.0_f64, (1.0 / n).asin() * (1.0 - 1e-15));
        for _ in 0..400 {
            let mid = 0.5 * (lo + hi);
            if g(mid) < 0.0 { lo = mid } else { hi = mid }
        }
        let r = t * (0.5 * (lo + hi)).tan();
        Vector3::new(p.x + r * dx / d, p.y + r * dy / d, p.z + side * t)
    }

    #[test]
    fn zero_thickness_is_the_pattern_point() {
        let p = Vector3::new(0.01, 0.02, 0.0);
        assert_eq!(cover_exit_point(&p, &centre(), 0.0, 1.5), p);
    }

    #[test]
    fn unit_index_keeps_the_line_of_sight() {
        // n = 1: Q lies on the segment P → C, so it projects onto P.
        let p = Vector3::new(0.01, 0.02, 0.0);
        let q = cover_exit_point(&p, &centre(), 0.002, 1.0);
        let (pc, pq) = (centre() - p, q - p);
        assert!(pc.cross(&pq).norm() < 1e-17, "{}", pc.cross(&pq).norm());
        assert!((q.z - 0.002).abs() < 1e-18);
    }

    /// Snell's law at the top surface, `Q` in the vertical plane through `P`
    /// and the camera's foot point, on the camera's side of `P`; and the
    /// Newton iterate equals an independent bisection to machine precision
    /// from normal to grazing incidence, thin to thick covers, both sides.
    #[test]
    fn exit_point_obeys_snell_and_matches_bisection() {
        let p = Vector3::new(0.01, 0.02, 0.0);
        for &(t, n) in &[(0.0015, 1.5), (0.001, 1.33), (0.003, 1.9), (0.005, 2.0)] {
            for &height in &[0.05, 0.2, 1.0] {
                for &angle_deg in &[0.0_f64, 5.0, 30.0, 50.0, 70.0, 80.0] {
                    for side in [1.0, -1.0] {
                        let lateral = height * angle_deg.to_radians().tan();
                        let c = p + Vector3::new(0.6 * lateral, -0.8 * lateral, side * height);
                        let q = cover_exit_point(&p, &c, t, n);
                        let air = (c - q).normalize();
                        let cover = (q - p).normalize();
                        let sin_a = (1.0 - air.z * air.z).max(0.0).sqrt();
                        let sin_c = (1.0 - cover.z * cover.z).max(0.0).sqrt();
                        assert!((sin_a - n * sin_c).abs() < 1e-12, "{t} {n} {angle_deg}");
                        assert!((q.z - side * t).abs() < 1e-18);
                        if angle_deg > 0.0 {
                            let foot = Vector3::new(c.x - p.x, c.y - p.y, 0.0);
                            let shift = Vector3::new(q.x - p.x, q.y - p.y, 0.0);
                            assert!(foot.cross(&shift).norm() < 1e-15 * foot.norm());
                            assert!(shift.dot(&foot) > 0.0);
                            let b = bisected(&p, &c, t, n);
                            assert!(
                                (q - b).norm() < 1e-15,
                                "{t} {n} {height} {angle_deg}: {}",
                                (q - b).norm()
                            );
                        }
                    }
                }
            }
        }
    }

    /// At normal incidence the pattern appears raised by the textbook
    /// `t(1 − 1/n)`: the paraxial ray through `Q` meets the vertical
    /// through `P` that far above it.
    #[test]
    fn paraxial_apparent_rise_is_t_times_one_minus_inverse_n() {
        let (t, n) = (0.0015, 1.5);
        let p = Vector3::new(0.0, 0.0, 0.0);
        // A camera almost straight above: the apparent rise tends to the
        // paraxial value as the angle goes to zero.
        let c = Vector3::new(1e-5, 0.0, 0.3);
        let q = cover_exit_point(&p, &c, t, n);
        let dir = (q - c).normalize();
        let s = (p.x - c.x) / dir.x;
        let rise = c.z + s * dir.z;
        assert!((rise - t * (1.0 - 1.0 / n)).abs() < 1e-11, "{rise}");
    }

    /// A negative thickness continues the same formula: the surface on the
    /// far side, the lateral shift reversed, and the exit point smooth
    /// through zero.
    #[test]
    fn negative_thickness_continues_through_zero() {
        let p = Vector3::new(0.01, 0.02, 0.0);
        let shift = |t: f64| {
            let q = cover_exit_point(&p, &centre(), t, 1.5);
            ((q.x - p.x).hypot(q.y - p.y) * t.signum(), q.z)
        };
        let (up, up_z) = shift(1e-4);
        let (down, down_z) = shift(-1e-4);
        assert!(up > 0.0 && down < 0.0);
        assert!((up + down).abs() < 1e-3 * up.abs(), "{up} {down}");
        assert!((up_z + down_z).abs() < 1e-18);
    }

    /// The forward-mode derivative of the Newton iterate equals a central
    /// finite difference of the converged exit point, in the thickness and
    /// in the camera centre.
    #[test]
    fn derivative_matches_finite_difference() {
        use num_dual::Dual64;
        let p = Vector3::new(0.01, 0.02, 0.0);
        let (t, n) = (0.0015, 1.5);
        let c = centre();
        let h = 1e-7;
        // ∂Q/∂t.
        let dual = cover_exit_point(
            &p.map(Dual64::from),
            &c.map(Dual64::from),
            Dual64::new(t, 1.0),
            n,
        );
        let fd =
            (cover_exit_point(&p, &c, t + h, n) - cover_exit_point(&p, &c, t - h, n)) / (2.0 * h);
        for k in 0..3 {
            assert!(
                (dual[k].eps - fd[k]).abs() < 1e-7,
                "∂Q{k}/∂t {} {}",
                dual[k].eps,
                fd[k]
            );
        }
        // ∂Q/∂C along each axis.
        for axis in 0..3 {
            let mut cd = c.map(Dual64::from);
            cd[axis] = Dual64::new(c[axis], 1.0);
            let dual = cover_exit_point(&p.map(Dual64::from), &cd, Dual64::from(t), n);
            let mut e = Vector3::zeros();
            e[axis] = h;
            let fd = (cover_exit_point(&p, &(c + e), t, n) - cover_exit_point(&p, &(c - e), t, n))
                / (2.0 * h);
            for k in 0..3 {
                assert!(
                    (dual[k].eps - fd[k]).abs() < 1e-8,
                    "∂Q{k}/∂C{axis} {} {}",
                    dual[k].eps,
                    fd[k]
                );
            }
        }
    }

    /// `cover_exit_point` by `steps` Newton steps at the full scalar type.
    fn iterated_exit_point<T: RealField>(
        p: &Vector3<T>,
        c: &Vector3<T>,
        thickness: T,
        n: f64,
        steps: usize,
    ) -> Vector3<T> {
        let d = c - p;
        let side = if d.z > T::zero() { T::one() } else { -T::one() };
        let h = d.z.clone() * side.clone();
        let air = h.clone() - thickness.clone();
        let snell = Snell {
            n: T::from_f64(n).unwrap(),
            thickness: thickness.clone(),
            h,
            air2: air.clone() * air,
            d2: d.x.clone() * d.x.clone() + d.y.clone() * d.y.clone(),
        };
        let mu = (0..steps).fold(snell.start(), |mu, _| mu.clone() - snell.step(&mu));
        let lateral = thickness.clone() * mu;
        Vector3::new(
            p.x.clone() + lateral.clone() * d.x.clone(),
            p.y.clone() + lateral * d.y.clone(),
            p.z.clone() + side * thickness,
        )
    }

    /// The derivative in every variable is that of the iteration run at dual
    /// numbers throughout: from normal to grazing incidence, thin covers and
    /// one a tenth as thick as the camera is high, at zero and negative
    /// thickness, on both sides, and for a cover thicker than the camera is
    /// high, where the iteration on the real parts does not converge.
    #[test]
    fn derivative_is_that_of_the_iteration_at_dual_numbers() {
        use num_dual::Dual64;
        let p = Vector3::new(0.01, 0.02, 0.0);
        for (t, n) in [
            (0.0015, 1.5),
            (0.005, 2.0),
            (0.0, 1.5),
            (-0.0004, 1.5),
            (0.0015, 1.0),
        ] {
            for height in [0.05, 0.2, 1.0, -0.2] {
                for angle_deg in [0.0_f64, 5.0, 50.0, 80.0] {
                    let lateral = height * angle_deg.to_radians().tan();
                    let c = p + Vector3::new(0.6 * lateral, -0.8 * lateral, height);
                    for i in 0..7 {
                        let dual = |k: usize, v: f64| Dual64::new(v, f64::from(u8::from(k == i)));
                        let (pd, cd) = (
                            Vector3::from_fn(|k, _| dual(k, p[k])),
                            Vector3::from_fn(|k, _| dual(3 + k, c[k])),
                        );
                        let q = cover_exit_point(&pd, &cd, dual(6, t), n);
                        let reference = iterated_exit_point(&pd, &cd, dual(6, t), n, 5);
                        for k in 0..3 {
                            let what = format!("∂Q{k}/∂{i} {t} {n} {height} {angle_deg}");
                            let error = q[k].eps - reference[k].eps;
                            let scale = 1.0 + reference[k].eps.abs();
                            assert!(error.abs() < 1e-13 * scale, "{what}: {error:e}");
                            assert!((q[k].re - reference[k].re).abs() < 1e-16, "{what}");
                        }
                    }
                }
            }
        }
        // A camera inside the cover.
        let (p, c) = (p.map(Dual64::from), Vector3::new(0.03, 0.02, 0.001));
        let (c, t) = (c.map(Dual64::from), Dual64::new(0.0015, 1.0));
        let q = cover_exit_point(&p, &c, t, 1.5);
        let reference = iterated_exit_point(&p, &c, t, 1.5, NEWTON_STEPS);
        for k in 0..3 {
            assert_eq!((q[k].re, q[k].eps), (reference[k].re, reference[k].eps));
        }
    }

    /// A camera in the pattern's plane has no side: the point comes back
    /// with its own derivative.
    #[test]
    fn a_camera_in_the_patterns_plane_returns_the_point() {
        use num_dual::Dual64;
        let p = Vector3::new(
            Dual64::new(0.01, 1.0),
            Dual64::from(0.02),
            Dual64::from(0.0),
        );
        let c = Vector3::new(0.3, 0.1, 0.0).map(Dual64::from);
        let q = cover_exit_point(&p, &c, Dual64::new(0.0015, 1.0), 1.5);
        for k in 0..3 {
            assert_eq!((q[k].re, q[k].eps), (p[k].re, p[k].eps));
        }
    }

    /// Refracting a camera ray into the cover inverts the exit-point map:
    /// the pattern point of the ray through `Q(P, C)` is `P`, from normal
    /// to grazing incidence and on both sides.
    #[test]
    fn refraction_to_the_pattern_inverts_the_exit_point() {
        for &(t, n) in &[(0.0015, 1.5), (0.001, 1.33), (0.005, 2.0), (-0.0004, 1.5)] {
            for &angle_deg in &[0.0_f64, 5.0, 30.0, 60.0, 80.0] {
                for side in [1.0, -1.0] {
                    let p = Vector3::new(0.01, 0.02, 0.0);
                    let lateral = 0.2 * angle_deg.to_radians().tan();
                    let c = p + Vector3::new(0.6 * lateral, -0.8 * lateral, side * 0.2);
                    let q = cover_exit_point(&p, &c, t, n);
                    // Any length of the direction serves.
                    let back = cover_refract_to_pattern(&q, &((q - c) * 3.7), t, n);
                    assert!((back - p).norm() < 1e-15, "{t} {n} {angle_deg} {side}");
                }
            }
        }
    }

    /// At normal incidence nothing shifts: the pattern point is straight
    /// under the entry point, and a laser straight above enters where the
    /// camera sees the line.
    #[test]
    fn normal_incidence_has_no_lateral_shift() {
        let (t, n) = (0.0015, 1.5);
        let seen = Vector3::new(0.01, -0.02, t);
        let down = Vector3::new(0.0, 0.0, -1.0);
        let pattern = cover_refract_to_pattern(&seen, &down, t, n);
        assert_eq!(pattern, Vector3::new(0.01, -0.02, 0.0));
        let apex = Vector3::new(0.01, -0.02, 0.3);
        assert_eq!(cover_laser_entry_point(&seen, &down, &apex, t, n), seen);
    }

    /// A hand-computed oblique case. With `n = √2` a ray at 45° in air runs
    /// at 30° in the cover, so it moves `t/√3` sideways across a cover `t`
    /// thick. A camera looking along `(1, 0, −1)` at `X = (0, 0, t)` sees
    /// the pattern point `P = (t/√3, 0, 0)`. A laser straight above `P`
    /// entered at `(t/√3, 0, t)`; one on the camera's line of sight entered
    /// at `X` itself (the two refractions cancel); one mirrored about the
    /// normal entered at `(2t/√3, 0, t)`.
    #[test]
    fn oblique_laser_entry_matches_the_hand_computation() {
        let (t, n) = (0.003, std::f64::consts::SQRT_2);
        let shift = t / 3f64.sqrt();
        let seen = Vector3::new(0.0, 0.0, t);
        let view = Vector3::new(1.0, 0.0, -1.0);
        let pattern = cover_refract_to_pattern(&seen, &view, t, n);
        assert!((pattern - Vector3::new(shift, 0.0, 0.0)).norm() < 1e-17);
        let entry = |apex: Vector3<f64>| cover_laser_entry_point(&seen, &view, &apex, t, n);
        let above = entry(Vector3::new(shift, 0.0, 0.25));
        assert!(
            (above - Vector3::new(shift, 0.0, t)).norm() < 1e-16,
            "{above}"
        );
        let along = entry(seen + Vector3::new(-0.2, 0.0, 0.2));
        assert!((along - seen).norm() < 1e-16, "{along}");
        let mirrored = entry(Vector3::new(2.0 * shift, 0.0, t) + Vector3::new(0.2, 0.0, 0.2));
        assert!(
            (mirrored - Vector3::new(2.0 * shift, 0.0, t)).norm() < 1e-16,
            "{mirrored}"
        );
    }

    /// The entry point's offset from the seen point is
    /// `t·(tan θl′·ĥl − tan θc′·ĥc)` with the angles in the cover by Snell
    /// and `ĥ` the horizontal directions toward the laser and the camera;
    /// it vanishes with the thickness, so on a thin cover the pattern and
    /// the top surface are one.
    #[test]
    fn entry_offset_is_the_difference_of_the_two_refractions() {
        let n = 1.5;
        let camera = Vector3::new(0.09, -0.04, 0.21);
        let apex = Vector3::new(-0.03, 0.02, 0.24);
        let in_cover = |from: Vector3<f64>, to: Vector3<f64>| {
            // tan θ′ times the horizontal unit vector, of the ray `from → to`.
            let d = to - from;
            let h = Vector3::new(d.x, d.y, 0.0);
            let sin = h.norm() / d.norm();
            let tan = (sin / n) / (1.0 - (sin / n).powi(2)).sqrt();
            h.normalize() * tan
        };
        let mut previous = f64::INFINITY;
        for &t in &[1.5e-3_f64, 1.5e-4, 1.5e-5, 0.0] {
            let seen = Vector3::new(0.004, 0.011, t);
            let entry = cover_laser_entry_point(&seen, &(seen - camera), &apex, t, n);
            assert!((entry.z - t).abs() < 1e-18);
            let expected = (in_cover(entry, apex) - in_cover(seen, camera)) * t;
            let offset = entry - seen;
            assert!(
                (offset - expected).norm() < 1e-15,
                "{t}: {offset} {expected}"
            );
            assert!(offset.norm() < previous || t == 0.0);
            assert!(offset.norm() <= 0.6 * t, "{t}: {}", offset.norm());
            previous = offset.norm();
        }
    }

    /// The forward-mode derivative of the entry point equals a central
    /// finite difference, in the thickness and in the apex.
    #[test]
    fn entry_point_derivative_matches_finite_difference() {
        use num_dual::Dual64;
        let (t, n) = (0.0015, 1.5);
        let seen = Vector3::new(0.004, 0.011, 0.0);
        let view = Vector3::new(0.3, -0.2, -1.0);
        let apex = Vector3::new(-0.03, 0.02, 0.24);
        let h = 1e-7;
        let dual = cover_laser_entry_point(
            &seen.map(Dual64::from),
            &view.map(Dual64::from),
            &apex.map(Dual64::from),
            Dual64::new(t, 1.0),
            n,
        );
        let fd = (cover_laser_entry_point(&seen, &view, &apex, t + h, n)
            - cover_laser_entry_point(&seen, &view, &apex, t - h, n))
            / (2.0 * h);
        // The top surface is this frame's z = 0 here, the pattern below it:
        // the entry point stays on the surface as the thickness moves.
        for k in 0..3 {
            assert!((dual[k].eps - fd[k]).abs() < 1e-7, "∂E{k}/∂t");
        }
        assert!(dual[2].eps.abs() < 1e-15);
        for axis in 0..3 {
            let mut ad = apex.map(Dual64::from);
            ad[axis] = Dual64::new(apex[axis], 1.0);
            let dual = cover_laser_entry_point(
                &seen.map(Dual64::from),
                &view.map(Dual64::from),
                &ad,
                Dual64::from(t),
                n,
            );
            let mut e = Vector3::zeros();
            e[axis] = h;
            let fd = (cover_laser_entry_point(&seen, &view, &(apex + e), t, n)
                - cover_laser_entry_point(&seen, &view, &(apex - e), t, n))
                / (2.0 * h);
            for k in 0..3 {
                assert!((dual[k].eps - fd[k]).abs() < 1e-9, "∂E{k}/∂A{axis}");
            }
        }
    }

    #[test]
    fn exit_point_in_view_uses_the_camera_centre() {
        let cover = TargetCover::new(0.0015, 1.5).unwrap();
        let cam_se3_target = Iso3::from_parts(
            Translation3::new(0.02, -0.01, 0.25),
            UnitQuaternion::from_euler_angles(2.8, 0.3, -0.2),
        );
        let p = Pt3::new(0.01, 0.02, 0.0);
        let centre = cam_se3_target.inverse() * Pt3::origin();
        assert_eq!(
            cover.exit_point_in_view(&cam_se3_target, &p),
            cover.exit_point(&centre, &p)
        );
    }

    #[test]
    fn the_top_surface_is_the_thickness_toward_the_camera() {
        let cover = TargetCover::new(0.0015, 1.5).unwrap();
        // The camera above the pattern (+z) and below it (-z): the surface
        // is on the camera's side either way.
        for flip in [false, true] {
            let rotation = if flip {
                UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.1, 0.0)
            } else {
                UnitQuaternion::from_euler_angles(0.2, -0.1, 0.3)
            };
            let cam_se3_target = Iso3::from_parts(Translation3::new(0.01, -0.02, 0.3), rotation);
            let surface = cover.top_surface_in_view(&cam_se3_target);
            let centre = cam_se3_target.inverse() * Pt3::origin();
            // The surface frame's origin is the pattern origin moved by t
            // along the target normal, toward the centre.
            let origin_t = cam_se3_target.inverse() * (surface * Pt3::origin());
            assert!((origin_t.x).abs() < 1e-15 && (origin_t.y).abs() < 1e-15);
            assert!((origin_t.z.abs() - 0.0015).abs() < 1e-15);
            assert_eq!(origin_t.z.signum(), centre.z.signum());
            assert_eq!(surface.rotation, cam_se3_target.rotation);
            // A pattern point's exit point lies on the surface.
            let p = Pt3::new(0.02, 0.01, 0.0);
            let q = cover.exit_point_in_view(&cam_se3_target, &p);
            let q_surface = surface.inverse() * (cam_se3_target * q);
            assert!(q_surface.z.abs() < 1e-15, "{}", q_surface.z);
        }
    }

    #[test]
    fn invalid_covers_are_rejected_and_json_round_trips() {
        assert!(TargetCover::new(f64::NAN, 1.5).is_err());
        assert!(TargetCover::new(0.001, 0.9).is_err());
        assert!(TargetCover::new(0.001, f64::INFINITY).is_err());
        let cover = TargetCover::new(-0.0002, 1.52).unwrap();
        let json = serde_json::to_string(&cover).unwrap();
        assert_eq!(json, r#"{"thickness_m":-0.0002,"refractive_index":1.52}"#);
        let back: TargetCover = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cover);
        assert!(
            serde_json::from_str::<TargetCover>(r#"{"thickness_m":0.001,"refractive_index":0.5}"#)
                .is_err()
        );
    }

    #[test]
    fn unknown_keys_are_accepted() {
        // A later version of an export may add a field; this reader keeps
        // reading it.
        let cover: TargetCover = serde_json::from_str(
            r#"{"thickness_m":0.001,"refractive_index":1.5,"thickness_sigma_m":1e-5}"#,
        )
        .unwrap();
        assert_eq!(cover, TargetCover::new(0.001, 1.5).unwrap());
    }
}
