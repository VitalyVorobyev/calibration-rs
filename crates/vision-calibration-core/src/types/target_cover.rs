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
//! error squares each step from `O(t/h)`). Every step is an arithmetic
//! expression, so the function differentiates through automatic
//! differentiation exactly; at a converged root the derivative of the last
//! iterate is the implicit-function derivative `−∂G/∂x / ∂G/∂μ`.
//!
//! A negative `t` is the analytic continuation of the same formula: the
//! surface on the far side and the lateral shift reversed. A fitted
//! thickness can therefore cross zero smoothly.

use nalgebra::{RealField, Vector3};
use serde::{Deserialize, Serialize};

use crate::{Error, Iso3, Pt3};

/// Newton steps from `μ₀`: the relative error of `μ` falls as `ε, ε², ε⁴,
/// ε⁸, ε¹⁶` from `ε = O(t/h)`, so four steps are exact to machine precision
/// for `t/h` up to about 0.1 (a 5 mm cover seen from 50 mm) at every
/// incidence; a calibration's covers are thinner still.
const NEWTON_STEPS: usize = 4;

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

/// The exit point `Q` of the ray from the pattern point `point` to the
/// camera centre `camera_centre` through a cover of `thickness` and index
/// `refractive_index`, both points in the target frame; generic over the
/// scalar for automatic differentiation (see the module documentation).
///
/// The cover is on the camera's side of the pattern. A camera in the
/// pattern's plane has no side: the point comes back unchanged.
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
    let n = T::from_f64(refractive_index).unwrap();
    let h = d.z.clone() * side.clone();
    let d2 = d.x.clone() * d.x.clone() + d.y.clone() * d.y.clone();
    let big_h = h.clone() - thickness.clone();
    let big_h2 = big_h.clone() * big_h;
    let n2 = n.clone() * n.clone();
    // The root at zero thickness.
    let mut mu = T::one() / (n2.clone() * h.clone() * h + (n2 - T::one()) * d2.clone()).sqrt();
    for _ in 0..NEWTON_STEPS {
        let s = T::one() - thickness.clone() * mu.clone();
        let a = (big_h2.clone() + d2.clone() * s.clone() * s.clone()).sqrt();
        let b = (T::one() + d2.clone() * mu.clone() * mu.clone()).sqrt();
        let g = n.clone() * mu.clone() * a.clone() - s.clone() * b.clone();
        let dg = n.clone() * a.clone()
            - n.clone() * mu.clone() * thickness.clone() * d2.clone() * s.clone() / a
            + thickness.clone() * b.clone()
            - s * d2.clone() * mu.clone() / b;
        mu -= g / dg;
    }
    let lateral = thickness.clone() * mu;
    Vector3::new(
        point.x.clone() + lateral.clone() * d.x.clone(),
        point.y.clone() + lateral * d.y.clone(),
        point.z.clone() + side * thickness,
    )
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
