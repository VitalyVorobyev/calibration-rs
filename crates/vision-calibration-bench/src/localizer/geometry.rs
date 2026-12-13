//! The geometric judges of a rig's cameras: each held-out corner's
//! distance from its match's epipolar line, board lengths triangulated by a
//! camera pair against the printed square, and the board's local geometry
//! for binning the residual.
//!
//! All of them are consistency measures: they test the calibration and the
//! corners together, and only the board length is anchored to a known size.

use std::collections::HashMap;

use vision_calibration_core::{CameraModel, CorrespondenceView, Iso3, Pt3};

use super::data::{PointId, point_id};
use super::fit::Fitted;

/// The board pitch of a view: the smallest step between its corners'
/// target x coordinates.
pub fn pitch(obs: &CorrespondenceView) -> f64 {
    let mut xs: Vec<f64> = obs.points_3d.iter().map(|p| p.x).collect();
    xs.sort_by(f64::total_cmp);
    xs.windows(2)
        .map(|w| w[1] - w[0])
        .filter(|d| *d > 1e-9)
        .fold(f64::INFINITY, f64::min)
}

/// Obliquity (the angle between the board's normal and the ray to `p`,
/// degrees) and projected square size (px) of the board at `p`.
pub fn local_geometry(
    model: &CameraModel,
    cam_se3_target: &Iso3,
    p: &Pt3,
    pitch: f64,
) -> (f64, f64) {
    let s = pitch * 0.01;
    let proj = |q: Pt3| model.project_point(&(cam_se3_target * q));
    let (Some(p0), Some(pa), Some(pb)) = (
        proj(*p),
        proj(Pt3::new(p.x + s, p.y, p.z)),
        proj(Pt3::new(p.x, p.y + s, p.z)),
    ) else {
        return (f64::NAN, f64::NAN);
    };
    let (a, b) = ((pa - p0) / s, (pb - p0) / s);
    let normal = cam_se3_target.rotation * nalgebra::Vector3::z();
    let ray = (cam_se3_target * p).coords;
    let cos = (normal.dot(&ray).abs() / ray.norm()).clamp(0.0, 1.0);
    (
        cos.acos().to_degrees(),
        (a.norm() * b.norm()).sqrt() * pitch,
    )
}

/// The rotation between `a` and `b`, millidegrees.
pub fn rot_mdeg(a: &Iso3, b: &Iso3) -> f64 {
    a.rotation.angle_to(&b.rotation).to_degrees() * 1e3
}

/// The translation between `a` and `b`, target units × 1000.
pub fn trans_milli(a: &Iso3, b: &Iso3) -> f64 {
    (a.translation.vector - b.translation.vector).norm() * 1e3
}

/// The signed distance (px, in the first camera of each pair) of each
/// corner the pair both see from the epipolar line of its match, by the
/// fold's calibration. The sign is fixed for an ordered pair (the side of
/// the epipolar plane through the pair's baseline), so a mean over a
/// pair's corners shows a systematic offset that the RMS hides.
pub fn epipolar(fold: &Fitted, present: &[(usize, &CorrespondenceView)], out: &mut Vec<f64>) {
    for (a, &(i, oi)) in present.iter().enumerate() {
        for &(j, oj) in &present[a + 1..] {
            let i_se3_j = fold.cam_se3_rig[i] * fold.cam_se3_rig[j].inverse();
            let t = i_se3_j.translation.vector;
            let fx = fold.cameras[i].intrinsics.fx;
            let index: HashMap<PointId, usize> =
                (0..oj.len()).map(|k| (point_id(oj, k), k)).collect();
            for k in 0..oi.len() {
                let Some(&m) = index.get(&point_id(oi, k)) else {
                    continue;
                };
                let bi = fold.models[i].backproject_pixel(&oi.points_2d[k]).direction;
                let bj =
                    i_se3_j.rotation * fold.models[j].backproject_pixel(&oj.points_2d[m]).direction;
                let n = t.cross(&bj);
                let (nn, bn) = (n.norm(), bi.norm());
                if nn > 0.0 && bn > 0.0 {
                    out.push((bi.dot(&n) / (nn * bn)).asin() * fx);
                }
            }
        }
    }
}

/// The longest board distance measured, in squares.
const MAX_SQUARES: i64 = 7;

/// For each camera pair, the held-out corners both see triangulated (the
/// midpoint of the two rays, by the fold's calibration), and each distance
/// between two of them on one board row or column, 1 to [`MAX_SQUARES`]
/// squares apart, against the board's declared size: the signed error in
/// % of a square (positive: measured longer than printed), pushed to `out`.
pub fn board_lengths(fold: &Fitted, present: &[(usize, &CorrespondenceView)], out: &mut Vec<f64>) {
    for (a, &(i, oi)) in present.iter().enumerate() {
        for &(j, oj) in &present[a + 1..] {
            let i_se3_j = fold.cam_se3_rig[i] * fold.cam_se3_rig[j].inverse();
            let cj = i_se3_j.translation.vector;
            let step = pitch(oi);
            if !step.is_finite() {
                continue;
            }
            let index: HashMap<PointId, usize> =
                (0..oj.len()).map(|k| (point_id(oj, k), k)).collect();
            // Grid cell → triangulated point.
            let mut grid: HashMap<(i64, i64), nalgebra::Vector3<f64>> = HashMap::new();
            for k in 0..oi.len() {
                let Some(&m) = index.get(&point_id(oi, k)) else {
                    continue;
                };
                let di = fold.models[i].backproject_pixel(&oi.points_2d[k]).direction;
                let dj =
                    i_se3_j.rotation * fold.models[j].backproject_pixel(&oj.points_2d[m]).direction;
                // Closest points of `s·di` and `cj + t·dj`.
                let (a11, a12, a22) = (di.dot(&di), -di.dot(&dj), dj.dot(&dj));
                let (b1, b2) = (di.dot(&cj), -dj.dot(&cj));
                let det = a11 * a22 - a12 * a12;
                if det.abs() < 1e-12 {
                    continue;
                }
                let s = (b1 * a22 - a12 * b2) / det;
                let t = (a11 * b2 - a12 * b1) / det;
                let x = (di * s + cj + dj * t) * 0.5;
                let p = oi.points_3d[k];
                grid.insert(
                    ((p.x / step).round() as i64, (p.y / step).round() as i64),
                    x,
                );
            }
            for (&(gx, gy), x) in &grid {
                for n in 1..=MAX_SQUARES {
                    for other in [(gx + n, gy), (gx, gy + n)] {
                        if let Some(y) = grid.get(&other) {
                            out.push(((x - y).norm() - n as f64 * step) / step * 100.0);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Translation3, UnitQuaternion};
    use vision_calibration_core::{
        CameraParams, DistortionParams, FxFyCxCy, ProjectionParams, SensorParams, Uncertainty,
    };

    const STEP: f64 = 0.03;

    fn camera() -> CameraParams {
        CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::None,
            SensorParams::Identity,
            FxFyCxCy {
                fx: 900.0,
                fy: 900.0,
                cx: 640.0,
                cy: 480.0,
            },
        )
    }

    /// Two cameras 0.2 apart along x, the second's `cam_se3_rig` scaled by
    /// `baseline_scale` in the calibration only.
    fn rig(baseline_scale: f64) -> (Fitted, Vec<Iso3>) {
        let truth = vec![
            Iso3::identity(),
            Iso3::from_parts(
                Translation3::new(-0.2, 0.0, 0.0),
                UnitQuaternion::identity(),
            ),
        ];
        let mut calibrated = truth.clone();
        calibrated[1].translation.vector *= baseline_scale;
        let params = camera();
        let model = params.build().unwrap();
        let fitted = Fitted {
            cameras: vec![params.clone(), params],
            models: vec![model.clone(), model],
            cam_se3_rig: calibrated,
            robot: None,
            uncertainty: Uncertainty::default(),
        };
        (fitted, truth)
    }

    /// A 6 × 5 board 1 m in front of the rig, seen exactly by each camera,
    /// the first camera's corners moved by `shift` px.
    fn views(fitted: &Fitted, truth: &[Iso3], shift: [f64; 2]) -> Vec<CorrespondenceView> {
        let rig_se3_target = Iso3::from_parts(
            Translation3::new(-0.05, -0.05, 1.0),
            UnitQuaternion::from_euler_angles(0.1, -0.05, 0.0),
        );
        let p3: Vec<Pt3> = (0..30)
            .map(|k| Pt3::new(f64::from(k % 6) * STEP, f64::from(k / 6) * STEP, 0.0))
            .collect();
        (0..2)
            .map(|c| {
                let p2 = p3
                    .iter()
                    .map(|p| {
                        let u = fitted.models[c]
                            .project_point(&(truth[c] * rig_se3_target * p))
                            .unwrap();
                        if c == 0 {
                            vision_calibration_core::Pt2::new(u.x + shift[0], u.y + shift[1])
                        } else {
                            u
                        }
                    })
                    .collect();
                CorrespondenceView::new(p3.clone(), p2).unwrap()
            })
            .collect()
    }

    fn present(v: &[CorrespondenceView]) -> Vec<(usize, &CorrespondenceView)> {
        v.iter().enumerate().collect()
    }

    #[test]
    fn epipolar_distance_is_zero_for_exact_corners_and_signed_for_an_offset() {
        let (fitted, truth) = rig(1.0);
        let mut out = Vec::new();
        epipolar(
            &fitted,
            &present(&views(&fitted, &truth, [0.0, 0.0])),
            &mut out,
        );
        assert_eq!(out.len(), 30);
        assert!(out.iter().all(|d| d.abs() < 1e-9), "{out:?}");
        // A horizontal baseline: epipolar lines run along x, so a shift
        // along y is a distance of about the shift, one sign for all.
        for dy in [0.5, -0.5] {
            out.clear();
            epipolar(
                &fitted,
                &present(&views(&fitted, &truth, [0.0, dy])),
                &mut out,
            );
            assert!(out.iter().all(|d| (d.abs() - 0.5).abs() < 0.02), "{out:?}");
            assert!(out.iter().all(|d| d.signum() == out[0].signum()));
        }
        // ... and a shift along x moves no corner off its line.
        out.clear();
        epipolar(
            &fitted,
            &present(&views(&fitted, &truth, [0.5, 0.0])),
            &mut out,
        );
        assert!(out.iter().all(|d| d.abs() < 1e-3), "{out:?}");
    }

    #[test]
    fn board_lengths_are_exact_and_carry_the_scale_of_the_baseline() {
        let (fitted, truth) = rig(1.0);
        let obs = views(&fitted, &truth, [0.0, 0.0]);
        let mut out = Vec::new();
        board_lengths(&fitted, &present(&obs), &mut out);
        // Rows of 6 and columns of 5, every pair 1 to 7 squares apart.
        let rows = 5 * (5 + 4 + 3 + 2 + 1);
        let cols = 6 * (4 + 3 + 2 + 1);
        assert_eq!(out.len(), rows + cols);
        assert!(out.iter().all(|e| e.abs() < 1e-6), "{out:?}");
        // A baseline calibrated 1 % long triangulates everything 1 % large:
        // n squares measure n % of a square long.
        let (long, _) = rig(1.01);
        out.clear();
        board_lengths(&long, &present(&obs), &mut out);
        assert!(out.iter().all(|e| *e > 0.9 && *e < 5.1), "{out:?}");
        let mean = out.iter().sum::<f64>() / out.len() as f64;
        assert!(mean > 1.5, "{mean}");
    }

    #[test]
    fn pitch_is_the_smallest_step() {
        let (fitted, truth) = rig(1.0);
        let obs = views(&fitted, &truth, [0.0, 0.0]);
        assert!((pitch(&obs[0]) - STEP).abs() < 1e-12);
    }
}
