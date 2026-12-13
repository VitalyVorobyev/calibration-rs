//! The target's pose in a calibrated rig from one view's corners alone, the
//! cameras held fixed: the held-out tests' only per-view fit.
//!
//! The pipeline scores held-out views the same way for one camera
//! (`analysis::cross_validation`, a pose-only solve with the camera fixed),
//! but only inside its camera-model comparison of a planar calibration,
//! and not for public use. The study needs one pose for several cameras
//! through a rig's extrinsics, every problem kind, and a fit that is
//! deterministic and cheap enough to run for every view of every fold of
//! every localizer, so it keeps this small Levenberg–Marquardt on the six
//! pose parameters (unweighted, no robust loss: the score is the plain
//! residual). It predicts each corner where its point projects; the study
//! refuses an entry with a target cover or a blur shift, which this
//! prediction would score as error.

use nalgebra::{Matrix6, Translation3, UnitQuaternion, Vector3, Vector6};
use vision_calibration_core::{CameraModel, CorrespondenceView, Iso3, Pt2};
use vision_calibration_linear::planar_pose::estimate_planar_pose_from_bearings;

/// Observations of one view: `(camera, its corners)`.
pub type ViewObs<'a> = [(usize, &'a CorrespondenceView)];

/// The residual `observed − projected` (px) of each corner of `obs`, the
/// target at `rig_se3_target`; `None` where the point does not project.
pub fn residuals(
    model: &CameraModel,
    cam_se3_target: &Iso3,
    obs: &CorrespondenceView,
) -> Vec<Option<[f64; 2]>> {
    obs.iter()
        .map(|(p3, p2)| {
            let pc = cam_se3_target * p3;
            model.project_point(&pc).map(|u| [p2.x - u.x, p2.y - u.y])
        })
        .collect()
}

/// A residual too large to come from a point that projects, for points
/// that do not; it pushes the solve away from such poses.
const NO_PROJECTION_PX: f64 = 1e3;

fn stack(models: &[CameraModel], cam_se3_rig: &[Iso3], obs: &ViewObs<'_>, pose: &Iso3) -> Vec<f64> {
    let mut r = Vec::new();
    for &(c, view) in obs {
        let cam_se3_target = cam_se3_rig[c] * pose;
        for e in residuals(&models[c], &cam_se3_target, view) {
            let [x, y] = e.unwrap_or([NO_PROJECTION_PX; 2]);
            r.push(x);
            r.push(y);
        }
    }
    r
}

/// `pose` moved by `delta` (rotation vector, then translation) on the left.
fn perturb(pose: &Iso3, delta: &Vector6<f64>) -> Iso3 {
    let rot = UnitQuaternion::from_scaled_axis(Vector3::new(delta[0], delta[1], delta[2]));
    let step = Iso3::from_parts(Translation3::new(delta[3], delta[4], delta[5]), rot);
    step * pose
}

/// A first pose from the camera with the most corners: the planar pose of
/// its bearings, moved into the rig.
fn seed(models: &[CameraModel], cam_se3_rig: &[Iso3], obs: &ViewObs<'_>) -> Option<Iso3> {
    let &(c, view) = obs.iter().max_by_key(|(_, v)| v.len())?;
    let board: Vec<Pt2> = view.points_3d.iter().map(|p| Pt2::new(p.x, p.y)).collect();
    let bearings: Vec<Vector3<f64>> = view
        .points_2d
        .iter()
        .map(|u| models[c].backproject_pixel(u).direction)
        .collect();
    let cam_se3_target = estimate_planar_pose_from_bearings(&board, &bearings).ok()?;
    Some(cam_se3_rig[c].inverse() * cam_se3_target)
}

/// The target pose in the rig (`rig_se3_target`) that best explains the
/// corners of `obs` (Levenberg–Marquardt, central-difference Jacobian with
/// a 1e-7 step in radians and target units), from `init` or a planar seed.
/// `None` without a seed or when the solve diverges.
pub fn solve(
    models: &[CameraModel],
    cam_se3_rig: &[Iso3],
    obs: &ViewObs<'_>,
    init: Option<Iso3>,
) -> Option<Iso3> {
    let mut pose = init.or_else(|| seed(models, cam_se3_rig, obs))?;
    let mut r = stack(models, cam_se3_rig, obs, &pose);
    let mut cost: f64 = r.iter().map(|x| x * x).sum();
    let mut lambda = 1e-3;
    const H: f64 = 1e-7;
    for _ in 0..50 {
        let mut jac = vec![Vector6::<f64>::zeros(); r.len()];
        for k in 0..6 {
            let mut d = Vector6::zeros();
            d[k] = H;
            let plus = stack(models, cam_se3_rig, obs, &perturb(&pose, &d));
            let minus = stack(models, cam_se3_rig, obs, &perturb(&pose, &(-d)));
            for (row, (p, m)) in jac.iter_mut().zip(plus.iter().zip(&minus)) {
                row[k] = (p - m) / (2.0 * H);
            }
        }
        let mut jtj = Matrix6::<f64>::zeros();
        let mut jtr = Vector6::<f64>::zeros();
        for (row, ri) in jac.iter().zip(&r) {
            jtj += row * row.transpose();
            jtr += row * *ri;
        }
        let mut improved = false;
        for _ in 0..10 {
            let mut a = jtj;
            for k in 0..6 {
                a[(k, k)] *= 1.0 + lambda;
            }
            let Some(delta) = a.lu().solve(&(-jtr)) else {
                lambda *= 10.0;
                continue;
            };
            let candidate = perturb(&pose, &delta);
            let rc = stack(models, cam_se3_rig, obs, &candidate);
            let cc: f64 = rc.iter().map(|x| x * x).sum();
            if cc < cost {
                let converged = (cost - cc) <= 1e-12 * cost.max(1e-12) || delta.norm() < 1e-12;
                pose = candidate;
                r = rc;
                cost = cc;
                lambda = (lambda * 0.3).max(1e-9);
                improved = true;
                if converged {
                    return Some(pose);
                }
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    cost.is_finite().then_some(pose)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::{
        CameraParams, DistortionParams, FxFyCxCy, ProjectionParams, Pt3, SensorParams,
    };

    #[test]
    fn recovers_a_pose_from_exact_corners() {
        let params = CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::None,
            SensorParams::Identity,
            FxFyCxCy {
                fx: 800.0,
                fy: 800.0,
                cx: 320.0,
                cy: 240.0,
            },
        );
        let model = params.build().unwrap();
        let truth = Iso3::from_parts(
            Translation3::new(-0.05, 0.02, 0.6),
            UnitQuaternion::from_euler_angles(0.2, -0.1, 0.05),
        );
        let mut p3 = Vec::new();
        for i in 0..6 {
            for j in 0..5 {
                p3.push(Pt3::new(f64::from(i) * 0.02, f64::from(j) * 0.02, 0.0));
            }
        }
        let p2 = p3
            .iter()
            .map(|p| model.project_point(&(truth * p)).unwrap())
            .collect();
        let view = CorrespondenceView::new(p3, p2).unwrap();
        let pose = solve(&[model], &[Iso3::identity()], &[(0, &view)], None).unwrap();
        assert!((pose.translation.vector - truth.translation.vector).norm() < 1e-9);
        assert!(pose.rotation.angle_to(&truth.rotation) < 1e-9);
    }
}
