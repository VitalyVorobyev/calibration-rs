//! Target point models: the exact refraction through a plane-parallel cover,
//! and the two controls with one parameter each (an offset of the target
//! plane along its normal, a scale of the target).
//!
//! Frame: the target frame, the pattern on `z = 0`. The cover lies on the
//! side of the plane the camera is on, between `z = 0` and `z = ±t`. A ray
//! from a pattern point `P` leaves the cover's top surface at `Q` and reaches
//! the camera centre `C`; Snell's law at the top surface,
//! `sin θ_air = n · sin θ_glass`, fixes `Q`. The camera images `Q` exactly
//! (a central camera sees the ray `Q → C`), so projecting `Q` is the exact
//! forward model; no small-angle approximation is made.
//!
//! A negative `t` is the analytic continuation of the same formula (the
//! surface on the far side, the lateral shift reversed), so a scan can cross
//! zero smoothly.

use nalgebra::Vector3;
use vision_calibration_core::Pt3;

/// How a board point is placed in the target frame for one camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TargetModel {
    /// A cover of thickness `t` (metres) and refractive index `n`.
    Refraction { t: f64, n: f64 },
    /// The target plane moved by `d` (metres) along its normal, toward the
    /// cameras: the same for every camera.
    Offset { d: f64 },
    /// The board coordinates scaled by `k`.
    Scale { k: f64 },
    /// A bowed target: the plane raised toward the cameras by
    /// `sag · (r / 50 mm)²`, `r` the distance from `(cx, cy)` (metres).
    Bow { sag: f64, cx: f64, cy: f64 },
    /// A cover of thickness `t` and index `n` over a bowed target (the cover
    /// follows the bow; the local slope is neglected).
    RefrOnBow {
        t: f64,
        n: f64,
        sag: f64,
        cx: f64,
        cy: f64,
    },
}

impl TargetModel {
    /// The identity model (no cover, no offset, unit scale).
    pub const NONE: TargetModel = TargetModel::Refraction { t: 0.0, n: 1.5 };

    /// Whether the placed point depends on the camera centre (and so needs
    /// the fixed-point loop over the poses).
    pub fn depends_on_camera(&self) -> bool {
        matches!(self, TargetModel::Refraction { t, n } | TargetModel::RefrOnBow { t, n, .. }
            if *t != 0.0 && *n != 1.0)
    }

    /// The point a camera centred at `c` (target frame) images for the board
    /// point `p`.
    pub fn point(&self, p: [f64; 2], c: &Vector3<f64>) -> Pt3 {
        match *self {
            TargetModel::Refraction { t, n } => refracted_exit_point(p, c, t, n),
            TargetModel::Offset { d } => Pt3::new(p[0], p[1], d * c.z.signum()),
            TargetModel::Scale { k } => Pt3::new(k * p[0], k * p[1], 0.0),
            TargetModel::Bow { sag, cx, cy } => {
                let r2 = ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)) / (0.05 * 0.05);
                Pt3::new(p[0], p[1], sag * r2 * c.z.signum())
            }
            TargetModel::RefrOnBow { t, n, sag, cx, cy } => {
                let side = c.z.signum();
                let lift = sag * ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)) / (0.05 * 0.05);
                let local = Vector3::new(c.x, c.y, c.z - side * lift);
                let q = refracted_exit_point(p, &local, t, n);
                Pt3::new(q.x, q.y, q.z + side * lift)
            }
        }
    }
}

/// The point `Q` on the cover's top surface where the ray from the pattern
/// point `p` (on `z = 0`) to the camera centre `c` leaves the cover of
/// thickness `t` and index `n`.
///
/// Solves `t·tan θg + H·tan θa = D` with `sin θa = n·sin θg`, `H = |c_z| − t`
/// the camera's height above the top surface and `D` the horizontal distance
/// from `p` to the camera's foot point, by bisection on `θg ∈ [0, asin(1/n))`
/// (the left side grows from `0` to `+∞`, so the root is unique while
/// `H·n > |t|`).
pub fn refracted_exit_point(p: [f64; 2], c: &Vector3<f64>, t: f64, n: f64) -> Pt3 {
    let side = if c.z >= 0.0 { 1.0 } else { -1.0 };
    if t == 0.0 {
        return Pt3::new(p[0], p[1], 0.0);
    }
    let h = c.z.abs() - t;
    let dx = c.x - p[0];
    let dy = c.y - p[1];
    let d = (dx * dx + dy * dy).sqrt();
    if d < 1e-15 || h <= 0.0 {
        return Pt3::new(p[0], p[1], side * t);
    }
    let g = |theta_g: f64| {
        let sa = n * theta_g.sin();
        let ta = sa / (1.0 - sa * sa).max(1e-300).sqrt();
        t * theta_g.tan() + h * ta - d
    };
    let mut lo = 0.0_f64;
    let mut hi = (1.0 / n).min(1.0).asin() * (1.0 - 1e-12);
    // g(lo) = -d < 0 and g(hi) > 0 for any realistic geometry; bisect.
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-17 {
            break;
        }
    }
    let theta_g = 0.5 * (lo + hi);
    let r = t * theta_g.tan();
    Pt3::new(p[0] + r * dx / d, p[1] + r * dy / d, side * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The apparent rise of a pattern point seen at air incidence `theta_a`
    /// under a cover `(t, n)`: where the ray `C → Q` crosses the vertical through
    /// `P`, above `P`. `t·(1 − cos θa / √(n² − sin² θa))`; at normal incidence
    /// `t·(1 − 1/n)`, the textbook apparent-depth shift.
    fn apparent_rise(t: f64, n: f64, theta_a: f64) -> f64 {
        let s = theta_a.sin();
        t * (1.0 - theta_a.cos() / (n * n - s * s).sqrt())
    }

    fn c() -> Vector3<f64> {
        Vector3::new(0.05, -0.03, 0.2)
    }

    #[test]
    fn zero_thickness_is_the_pattern_point() {
        let q = refracted_exit_point([0.01, 0.02], &c(), 0.0, 1.5);
        assert_eq!(q, Pt3::new(0.01, 0.02, 0.0));
    }

    #[test]
    fn unit_index_keeps_the_line_of_sight() {
        // n = 1: Q lies on the segment P → C, so it projects onto P.
        let p = [0.01, 0.02];
        let q = refracted_exit_point(p, &c(), 0.002, 1.0);
        let pc = c() - Vector3::new(p[0], p[1], 0.0);
        let pq = q.coords - Vector3::new(p[0], p[1], 0.0);
        assert!(pc.cross(&pq).norm() < 1e-14, "{}", pc.cross(&pq).norm());
    }

    #[test]
    fn snell_holds_at_the_top_surface() {
        for &(t, n) in &[(0.002, 1.5), (0.001, 1.33), (0.003, 1.9)] {
            let p = [0.01, 0.02];
            let q = refracted_exit_point(p, &c(), t, n);
            let air = (c() - q.coords).normalize();
            let glass = (q.coords - Vector3::new(p[0], p[1], 0.0)).normalize();
            let sin_a = (1.0 - air.z * air.z).sqrt();
            let sin_g = (1.0 - glass.z * glass.z).sqrt();
            assert!(
                (sin_a - n * sin_g).abs() < 1e-12,
                "{sin_a} vs {}",
                n * sin_g
            );
            // Q lies in the vertical plane through P and the foot point.
            let foot = Vector3::new(c().x - p[0], c().y - p[1], 0.0);
            let lateral = Vector3::new(q.x - p[0], q.y - p[1], 0.0);
            assert!(foot.cross(&lateral).norm() < 1e-15);
            assert!(lateral.dot(&foot) > 0.0);
        }
    }

    #[test]
    fn apparent_rise_matches_the_ray_geometry() {
        let p = [0.01, 0.02];
        let (t, n) = (0.002, 1.5);
        let q = refracted_exit_point(p, &c(), t, n);
        // Where the ray C → Q crosses the vertical through P.
        let dir = (q.coords - c()).normalize();
        let horiz = Vector3::new(p[0] - c().x, p[1] - c().y, 0.0);
        let s = horiz.norm() / Vector3::new(dir.x, dir.y, 0.0).norm();
        let z_at_p = c().z + s * dir.z;
        let theta_a = (Vector3::new(dir.x, dir.y, 0.0).norm()).atan2(-dir.z);
        assert!((z_at_p - apparent_rise(t, n, theta_a)).abs() < 1e-12);
        // Normal incidence: the textbook t (1 − 1/n).
        assert!((apparent_rise(t, n, 0.0) - t * (1.0 - 1.0 / n)).abs() < 1e-15);
    }

    #[test]
    fn camera_below_the_plane_mirrors_the_cover() {
        let p = [0.01, 0.02];
        let up = refracted_exit_point(p, &c(), 0.002, 1.5);
        let mut below = c();
        below.z = -below.z;
        let down = refracted_exit_point(p, &below, 0.002, 1.5);
        assert!((up.x - down.x).abs() < 1e-15 && (up.y - down.y).abs() < 1e-15);
        assert!((up.z + down.z).abs() < 1e-15);
    }
}
