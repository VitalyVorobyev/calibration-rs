//! Fits under a target point model: the rig (one target pose per view, the
//! cameras rigidly related), each camera on its own, and a held-out view's
//! pose with everything else fixed.
//!
//! A refraction model places each camera's points from that camera's centre,
//! which moves with the poses being solved: the fits alternate between
//! placing the points from the current poses and solving with them fixed,
//! until the camera centres stop moving (a fixed point; the neglected
//! derivative of the placement with respect to the pose is `O(t/H)`).

use anyhow::{Context, Result};
use nalgebra::{Matrix6, Vector3, Vector6};
use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    CameraModel, CameraParams, CorrespondenceView, Iso3, NoMeta, PlanarDataset, Pt2, RigDataset,
    RigView, RigViewObs, View,
};
use vision_calibration_optim::{
    BackendSolveOptions, PlanarIntrinsicsParams, PlanarIntrinsicsSolveOptions, RigExtrinsicsParams,
    RigExtrinsicsSolveOptions, RobustLoss, SolverBackend, optimize_planar_intrinsics_warm_start,
    optimize_rig_extrinsics_warm_start,
};

use crate::capture::{CamObs, CapView, Capture};
use crate::refract::TargetModel;

/// Solver settings shared by every fit of the study.
#[derive(Debug, Clone)]
pub struct SolveCfg {
    pub backend: SolverBackend,
    /// Huber scale on the reprojection residuals, pixels.
    pub huber: f64,
    pub max_iters: usize,
    /// The backend's σ-step stopping rule; tighter than the library's
    /// default so that held-out differences of 1e-3 px are not stopping
    /// noise.
    pub sigma_tol: f64,
    /// Fixed-point passes for a camera-dependent model.
    pub fp_iters: usize,
}

impl Default for SolveCfg {
    fn default() -> Self {
        Self {
            backend: SolverBackend::default(),
            huber: 1.0,
            max_iters: 200,
            sigma_tol: 1e-4,
            fp_iters: 4,
        }
    }
}

impl SolveCfg {
    fn backend_opts(&self) -> BackendSolveOptions {
        BackendSolveOptions {
            backend: self.backend,
            max_iters: self.max_iters,
            sigma_tolerance: self.sigma_tol,
            ..BackendSolveOptions::default()
        }
    }
}

/// A rig solution: per-camera models, `cam_se3_rig` (the reference camera is
/// the rig frame), and `rig_se3_target` per view (`None` for a view outside
/// the fit).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RigState {
    pub cameras: Vec<CameraParams>,
    pub cam_se3_rig: Vec<Iso3>,
    pub rig_se3_target: Vec<Option<Iso3>>,
    pub reference: usize,
}

impl RigState {
    pub fn cam_se3_target(&self, cam: usize, view: usize) -> Option<Iso3> {
        self.rig_se3_target[view].map(|t| self.cam_se3_rig[cam] * t)
    }

    pub fn models(&self) -> Result<Vec<CameraModel>> {
        self.cameras
            .iter()
            .map(|c| c.build().map_err(|e| anyhow::anyhow!("{e}")))
            .collect()
    }
}

/// The camera centre in the target frame of `cam_se3_target`.
pub fn centre(cam_se3_target: &Iso3) -> Vector3<f64> {
    cam_se3_target.inverse().translation.vector
}

/// The rig's start from the per-camera planar poses: the camera with the
/// most views is the rig frame; every other camera's `cam_se3_ref` is the
/// mean over the views both see (chained through other cameras when it never
/// shares a view with the reference); a view's target pose comes from the
/// first camera that saw it.
pub fn init_rig(capture: &Capture) -> Result<RigState> {
    let n_cam = capture.num_cameras();
    let n_view = capture.views.len();
    let counts: Vec<usize> = (0..n_cam)
        .map(|c| capture.planar_poses[c].iter().flatten().count())
        .collect();
    let reference = (0..n_cam).max_by_key(|&c| counts[c]).unwrap_or(0);
    let mut cam_se3_rig: Vec<Option<Iso3>> = vec![None; n_cam];
    cam_se3_rig[reference] = Some(Iso3::identity());
    loop {
        let mut progressed = false;
        for c in 0..n_cam {
            if cam_se3_rig[c].is_some() {
                continue;
            }
            for k in 0..n_cam {
                let Some(k_se3_rig) = cam_se3_rig[k] else {
                    continue;
                };
                let samples: Vec<Iso3> = (0..n_view)
                    .filter_map(|v| {
                        let a = capture.planar_poses[c][v]?;
                        let b = capture.planar_poses[k][v]?;
                        Some(a * b.inverse() * k_se3_rig)
                    })
                    .collect();
                if !samples.is_empty() {
                    cam_se3_rig[c] = Some(mean_pose(&samples));
                    progressed = true;
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
    }
    let cam_se3_rig: Vec<Iso3> = cam_se3_rig
        .into_iter()
        .enumerate()
        .map(|(c, p)| p.with_context(|| format!("camera {c} shares no view with the rig")))
        .collect::<Result<_>>()?;
    let rig_se3_target = (0..n_view)
        .map(|v| {
            (0..n_cam)
                .find_map(|c| capture.planar_poses[c][v].map(|p| cam_se3_rig[c].inverse() * p))
        })
        .collect();
    Ok(RigState {
        cameras: capture.planar_cameras.clone(),
        cam_se3_rig,
        rig_se3_target,
        reference,
    })
}

/// The mean of poses that are close together: sign-aligned quaternion mean
/// and translation mean.
fn mean_pose(poses: &[Iso3]) -> Iso3 {
    let q0 = poses[0].rotation.into_inner();
    let mut q = nalgebra::Quaternion::new(0.0, 0.0, 0.0, 0.0);
    let mut t = Vector3::zeros();
    for p in poses {
        let qi = p.rotation.into_inner();
        q += if qi.dot(&q0) < 0.0 { -qi } else { qi };
        t += p.translation.vector;
    }
    let rot = nalgebra::UnitQuaternion::from_quaternion(q);
    Iso3::from_parts((t / poses.len() as f64).into(), rot)
}

/// The correspondences a camera images under `model` from centre `c`.
fn placed(obs: &CamObs, model: TargetModel, c: &Vector3<f64>) -> Result<CorrespondenceView> {
    Ok(CorrespondenceView::new(
        obs.board.iter().map(|b| model.point(*b, c)).collect(),
        obs.px.iter().map(|p| Pt2::new(p[0], p[1])).collect(),
    )?)
}

/// Sum of squared reprojection errors (px²) and the point count.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Sse {
    pub sse: f64,
    pub n: usize,
}

impl Sse {
    pub fn add(&mut self, e2: f64) {
        self.sse += e2;
        self.n += 1;
    }
}

/// Fit the rig on `views` under `model` from `init`. Returns the solution and
/// its in-sample error (the fit scoring itself).
pub fn solve_rig(
    capture: &Capture,
    views: &[usize],
    init: &RigState,
    model: TargetModel,
    cfg: &SolveCfg,
) -> Result<(RigState, Sse)> {
    let n_cam = capture.num_cameras();
    let mut state = init.clone();
    let passes = if model.depends_on_camera() {
        cfg.fp_iters
    } else {
        1
    };
    for _ in 0..passes {
        let mut rig_views = Vec::with_capacity(views.len());
        for &v in views {
            let cams = (0..n_cam)
                .map(|c| {
                    capture.views[v].cams[c]
                        .as_ref()
                        .map(|obs| {
                            let pose = state.cam_se3_target(c, v).context("view without pose")?;
                            placed(obs, model, &centre(&pose))
                        })
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            rig_views.push(RigView::new(RigViewObs::new(cams), NoMeta));
        }
        let dataset = RigDataset::new(rig_views, n_cam)?;
        let params = RigExtrinsicsParams::new(
            state.cameras.clone(),
            state.cam_se3_rig.clone(),
            views
                .iter()
                .map(|&v| state.rig_se3_target[v].context("view without pose"))
                .collect::<Result<_>>()?,
        );
        let opts = RigExtrinsicsSolveOptions {
            robust_loss: RobustLoss::Huber { scale: cfg.huber },
            fix: Vec::new(),
            fix_extrinsics: (0..n_cam).map(|c| c == state.reference).collect(),
            fix_rig_poses: Vec::new(),
        };
        let est = optimize_rig_extrinsics_warm_start(dataset, params, opts, cfg.backend_opts())?;
        let before: Vec<Vector3<f64>> = centres(&state, views);
        state.cameras = est.params.cameras;
        state.cam_se3_rig = est.params.cam_se3_rig;
        for (k, &v) in views.iter().enumerate() {
            state.rig_se3_target[v] = Some(est.params.rig_se3_target[k]);
        }
        let after = centres(&state, views);
        let moved = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        if moved < 1e-9 {
            break;
        }
    }
    let models = state.models()?;
    let mut sse = Sse::default();
    for &v in views {
        let pose = state.rig_se3_target[v].context("view without pose")?;
        for r in view_residuals(&capture.views[v], &models, &state.cam_se3_rig, &pose, model) {
            sse.add(r.e2());
        }
    }
    Ok((state, sse))
}

fn centres(state: &RigState, views: &[usize]) -> Vec<Vector3<f64>> {
    let mut out = Vec::new();
    for &v in views {
        for c in 0..state.cam_se3_rig.len() {
            if let Some(p) = state.cam_se3_target(c, v) {
                out.push(centre(&p));
            }
        }
    }
    out
}

/// One point's reprojection residual `observed − model`, pixels.
#[derive(Debug, Clone, Copy)]
pub struct PointResidual {
    pub cam: usize,
    pub index: usize,
    pub r: [f64; 2],
}

impl PointResidual {
    pub fn e2(&self) -> f64 {
        self.r[0] * self.r[0] + self.r[1] * self.r[1]
    }
}

/// Residuals of one view's points under `model`, every camera through
/// `cam_se3_rig[c] · rig_se3_target`; a point that does not project is
/// skipped.
pub fn view_residuals(
    view: &CapView,
    models: &[CameraModel],
    cam_se3_rig: &[Iso3],
    rig_se3_target: &Iso3,
    model: TargetModel,
) -> Vec<PointResidual> {
    let mut out = Vec::new();
    for (c, obs) in view.cams.iter().enumerate() {
        let Some(obs) = obs else { continue };
        let cam_se3_target = cam_se3_rig[c] * rig_se3_target;
        let ctr = centre(&cam_se3_target);
        for (i, (b, px)) in obs.board.iter().zip(&obs.px).enumerate() {
            let q = model.point(*b, &ctr);
            if let Some(p) = models[c].project_point(&cam_se3_target.transform_point(&q)) {
                out.push(PointResidual {
                    cam: c,
                    index: i,
                    r: [px[0] - p.x, px[1] - p.y],
                });
            }
        }
    }
    out
}

fn perturb(pose: &Iso3, d: &Vector6<f64>) -> Iso3 {
    Iso3::new(
        Vector3::new(d[3], d[4], d[5]),
        Vector3::new(d[0], d[1], d[2]),
    ) * pose
}

/// The target pose of one view with the cameras and the rig fixed: Huber-
/// weighted Gauss–Newton (Levenberg–Marquardt damped) on a left
/// perturbation, central-difference Jacobian; a camera-dependent model is
/// re-placed from the current pose between passes.
pub fn solve_view_pose(
    view: &CapView,
    models: &[CameraModel],
    cam_se3_rig: &[Iso3],
    init: &Iso3,
    model: TargetModel,
    cfg: &SolveCfg,
) -> Iso3 {
    let mut pose = *init;
    let passes = if model.depends_on_camera() {
        cfg.fp_iters + 2
    } else {
        1
    };
    for _ in 0..passes {
        let start = pose;
        // Freeze the placed points for this pass.
        let frozen: Vec<Option<Vec<vision_calibration_core::Pt3>>> = view
            .cams
            .iter()
            .enumerate()
            .map(|(c, obs)| {
                obs.as_ref().map(|obs| {
                    let ctr = centre(&(cam_se3_rig[c] * pose));
                    obs.board.iter().map(|b| model.point(*b, &ctr)).collect()
                })
            })
            .collect();
        let residuals = |p: &Iso3| -> Vec<f64> {
            let mut r = Vec::new();
            for (c, obs) in view.cams.iter().enumerate() {
                let (Some(obs), Some(pts)) = (obs, &frozen[c]) else {
                    continue;
                };
                let t = cam_se3_rig[c] * p;
                for (q, px) in pts.iter().zip(&obs.px) {
                    match models[c].project_point(&t.transform_point(q)) {
                        Some(u) => {
                            r.push(px[0] - u.x);
                            r.push(px[1] - u.y);
                        }
                        None => {
                            r.push(0.0);
                            r.push(0.0);
                        }
                    }
                }
            }
            r
        };
        let cost = |r: &[f64]| -> f64 {
            r.chunks(2)
                .map(|e| huber_rho((e[0] * e[0] + e[1] * e[1]).sqrt(), cfg.huber))
                .sum()
        };
        let mut lambda = 1e-6;
        let mut r0 = residuals(&pose);
        let mut c0 = cost(&r0);
        'gn: for _ in 0..60 {
            let h = 1e-6;
            let mut jac: Vec<Vector6<f64>> = vec![Vector6::zeros(); r0.len()];
            for k in 0..6 {
                let mut d = Vector6::zeros();
                d[k] = h;
                let rp = residuals(&perturb(&pose, &d));
                d[k] = -h;
                let rm = residuals(&perturb(&pose, &d));
                for i in 0..r0.len() {
                    // r = obs − proj: J of the projection is −∂r/∂δ.
                    jac[i][k] = -(rp[i] - rm[i]) / (2.0 * h);
                }
            }
            let mut a = Matrix6::zeros();
            let mut g = Vector6::zeros();
            for (i, pair) in r0.chunks(2).enumerate() {
                let e = (pair[0] * pair[0] + pair[1] * pair[1]).sqrt();
                let w = if e <= cfg.huber { 1.0 } else { cfg.huber / e };
                for k in 0..2 {
                    let j = jac[2 * i + k];
                    a += w * j * j.transpose();
                    g += w * j * pair[k];
                }
            }
            for _ in 0..12 {
                let mut damped = a;
                for k in 0..6 {
                    damped[(k, k)] *= 1.0 + lambda;
                }
                let Some(step) = damped.cholesky().map(|ch| ch.solve(&g)) else {
                    lambda *= 10.0;
                    continue;
                };
                let trial = perturb(&pose, &step);
                let rt = residuals(&trial);
                let ct = cost(&rt);
                if ct <= c0 {
                    let done = step.norm() < 1e-13 || (c0 - ct) <= 1e-15 * c0.max(1e-300);
                    pose = trial;
                    r0 = rt;
                    c0 = ct;
                    lambda = (lambda * 0.1).max(1e-12);
                    if done {
                        break 'gn;
                    }
                    continue 'gn;
                }
                lambda *= 10.0;
            }
            break;
        }
        if (centre(&pose) - centre(&start)).norm() < 1e-10 && passes > 1 {
            break;
        }
    }
    pose
}

fn huber_rho(e: f64, k: f64) -> f64 {
    if e <= k {
        0.5 * e * e
    } else {
        k * (e - 0.5 * k)
    }
}

/// Fit camera `cam` on its own over `views` under `model`: its model and a
/// pose per view, from `camera` and `poses` (indexed by view).
pub fn solve_percam(
    capture: &Capture,
    cam: usize,
    views: &[usize],
    camera: &CameraParams,
    poses: &[Option<Iso3>],
    model: TargetModel,
    cfg: &SolveCfg,
) -> Result<(CameraParams, Vec<Option<Iso3>>, Sse)> {
    let mut camera = camera.clone();
    let mut poses = poses.to_vec();
    let views: Vec<usize> = views
        .iter()
        .copied()
        .filter(|&v| capture.views[v].cams[cam].is_some())
        .collect();
    let passes = if model.depends_on_camera() {
        cfg.fp_iters
    } else {
        1
    };
    for _ in 0..passes {
        let mut planar = Vec::with_capacity(views.len());
        let mut init = Vec::with_capacity(views.len());
        for &v in &views {
            let obs = capture.views[v].cams[cam].as_ref().context("no obs")?;
            let pose = poses[v].context("view without pose")?;
            planar.push(View::new(placed(obs, model, &centre(&pose))?, NoMeta));
            init.push(pose);
        }
        let dataset = PlanarDataset::new(planar)?;
        let params = PlanarIntrinsicsParams::new(camera.clone(), init)?;
        let opts = PlanarIntrinsicsSolveOptions {
            robust_loss: RobustLoss::Huber { scale: cfg.huber },
            ..PlanarIntrinsicsSolveOptions::default()
        };
        let est =
            optimize_planar_intrinsics_warm_start(&dataset, &params, opts, cfg.backend_opts())?;
        let mut moved: f64 = 0.0;
        for (k, &v) in views.iter().enumerate() {
            let next = est.params.cam_se3_target[k];
            if let Some(prev) = poses[v] {
                moved = moved.max((centre(&prev) - centre(&next)).norm());
            }
            poses[v] = Some(next);
        }
        camera = est.params.camera;
        if moved < 1e-9 {
            break;
        }
    }
    let model_cam = camera.build().map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut sse = Sse::default();
    let one = [model_cam];
    for &v in &views {
        let view = single_camera_view(&capture.views[v], cam);
        let pose = poses[v].context("pose")?;
        for r in view_residuals(&view, &one, &[Iso3::identity()], &pose, model) {
            sse.add(r.e2());
        }
    }
    Ok((camera, poses, sse))
}

/// A view holding camera `cam`'s observation only, as camera 0.
pub fn single_camera_view(view: &CapView, cam: usize) -> CapView {
    CapView {
        base_se3_gripper: view.base_se3_gripper,
        cams: vec![view.cams[cam].clone()],
    }
}
