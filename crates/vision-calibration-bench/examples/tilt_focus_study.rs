//! Does the plane of sharp focus fitted to ring-marker blur give the
//! Scheimpflug tilt, and is a calibration better with that tilt? A study
//! over the dumps of `ringgrid_weighting_study dump` (detected views with
//! photometric blur, and the entry's seed).
//!
//! - `focus --dumps DIR --out FILE [--max-sigma S] ID...`: per entry the
//!   seeded acceptance
//!   route (Brown-Conrady `k1, k2` + tilt), then `fit_focus` with the view
//!   jackknife at that calibration; writes the plane, its stated and
//!   jackknife covariances, the camera, the distortion tilt with its stated
//!   covariance, the blur statistics and the residual structure (image
//!   thirds, depth terciles, the two sides of focus, markers past the
//!   detector's `σ > R/4`). `--max-sigma` keeps only markers whose blur σ
//!   is below `S` px.
//! - `policies --dumps DIR --pitch M --mp X [--folds K] [--sharp-px S]
//!   --out FILE PAIR...` (`PAIR` = `CODED_ID:PLAIN_ID`): per pair and
//!   pattern, three
//!   calibrations of every training fold — (a) the route, (b) the tilt held
//!   at the training fold's focus tilt with `p1, p2` free, (c) an untilted
//!   camera with `p1, p2` free — scored on held-out sharp markers (pose
//!   re-solved, camera held) and across targets (calibrate on all views of
//!   one pattern, score every view of the other).
//!
//! - `poses --dumps DIR --out FILE ID...`: per entry the route's camera and
//!   `cam_se3_target` per view, for checking the target's metric scale
//!   against the robot's motion.
//!
//! ```text
//! cargo run --release -p vision-calibration-bench --features tier-b \
//!     --example tilt_focus_study -- focus --dumps DIR --out FILE ID...
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};
use vision_calibration::analysis::{
    FocusDiagnostic, FocusFit, FocusJackknife, FocusOptions, fit_focus,
};
use vision_calibration::common::IntrinsicsManualInit;
use vision_calibration::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem, step_init, step_init_with_seed, step_optimize,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration_core::{
    AnySensor, CameraFix, CameraModelSpec, CameraParams, CameraProject, CorrespondenceView,
    DistortionKind, Iso3, PlanarDataset, ScheimpflugParams, SensorKind, SensorParams, View,
};
use vision_calibration_optim::{
    BackendSolveOptions, PlanarIntrinsicsEstimate, PlanarIntrinsicsParams,
    PlanarIntrinsicsSolveOptions, RobustLoss, SolverBackend, optimize_planar_intrinsics,
};

#[derive(Serialize, Deserialize)]
struct Dump {
    camera_id: String,
    seed: IntrinsicsManualInit,
    dataset: PlanarDataset,
    view_files: Vec<String>,
}

fn load_dump(dir: &Path, id: &str) -> Result<Dump> {
    let path = dir.join(format!("{id}.json"));
    Ok(serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("{}", path.display()))?,
    )?)
}

// ───────────────────────────── fitting ─────────────────────────────

fn config(sensor: SensorKind) -> PlanarIntrinsicsConfig {
    let mut config = PlanarIntrinsicsConfig::default();
    config.camera.model = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, sensor);
    config.solver.max_iters = 120;
    config.optimize.reprojection_loss = RobustLoss::Huber { scale: 1.0 };
    config
}

/// (a) The seeded acceptance route: tilt free, `p1, p2` held.
fn route(dataset: &PlanarDataset, seed: &IntrinsicsManualInit) -> Result<PlanarIntrinsicsEstimate> {
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_input(dataset.clone())?;
    session.set_config(config(SensorKind::Scheimpflug))?;
    step_init_with_seed(&mut session, seed.clone(), None)?;
    step_optimize(&mut session, None)?;
    session.output().cloned().context("no estimate")
}

/// (c) An untilted camera, `p1, p2` free (Brown-Conrady's default, `k3`
/// held), from Zhang's init.
fn untilted(dataset: &PlanarDataset) -> Result<PlanarIntrinsicsEstimate> {
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session.set_input(dataset.clone())?;
    session.set_config(config(SensorKind::Identity))?;
    step_init(&mut session, None)?;
    step_optimize(&mut session, None)?;
    session.output().cloned().context("no estimate")
}

fn solve_opts() -> BackendSolveOptions {
    BackendSolveOptions {
        backend: SolverBackend::TinySolver,
        max_iters: 300,
        ..BackendSolveOptions::default()
    }
}

fn tilt_of(camera: &CameraParams) -> [f64; 2] {
    match &camera.sensor {
        SensorParams::Scheimpflug { params } => [params.tilt_x, params.tilt_y],
        _ => [0.0, 0.0],
    }
}

/// OpenCV's `proj_z · R(τ)` and `R(τ) = Ry(τy)·Rx(τx)`.
fn tilt_rotation(t: [f64; 2]) -> Matrix3<f64> {
    let (sx, cx) = t[0].sin_cos();
    let (sy, cy) = t[1].sin_cos();
    let rx = Matrix3::new(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);
    let ry = Matrix3::new(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    ry * rx
}

fn tilt_h(t: [f64; 2]) -> Matrix3<f64> {
    let r = tilt_rotation(t);
    let p = Matrix3::new(
        r[(2, 2)],
        0.0,
        -r[(0, 2)],
        0.0,
        r[(2, 2)],
        -r[(1, 2)],
        0.0,
        0.0,
        1.0,
    );
    p * r
}

/// The camera and poses moved to the tilt `to` by the gauge of the
/// distortion-free model: `K·H(τ) = K₂·H(τ₂)·R(τ₂)ᵀR(τ)`, skew dropped.
fn transport(camera: &CameraParams, poses: &[Iso3], to: [f64; 2]) -> (CameraParams, Vec<Iso3>) {
    let from = tilt_of(camera);
    let k = &camera.intrinsics;
    let kmat = Matrix3::new(k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0);
    // K·H(from) = K'·R(from) (RQ); K₂ = K'·proj_z(to)⁻¹.
    let kp = kmat * tilt_h(from) * tilt_rotation(from).transpose();
    let r_to = tilt_rotation(to);
    let proj_to = tilt_h(to) * r_to.transpose();
    let k2 = kp * proj_to.try_inverse().unwrap();
    let k2 = k2 / k2[(2, 2)];
    let mut cam = camera.clone();
    cam.intrinsics.fx = k2[(0, 0)];
    cam.intrinsics.fy = k2[(1, 1)];
    cam.intrinsics.cx = k2[(0, 2)];
    cam.intrinsics.cy = k2[(1, 2)];
    cam.sensor = SensorParams::Scheimpflug {
        params: ScheimpflugParams {
            tilt_x: to[0],
            tilt_y: to[1],
        },
    };
    let delta = r_to.transpose() * tilt_rotation(from);
    let rot = nalgebra::UnitQuaternion::from_rotation_matrix(
        &nalgebra::Rotation3::from_matrix_unchecked(delta),
    );
    let poses = poses
        .iter()
        .map(|p| {
            Iso3::from_parts(
                nalgebra::Translation3::from(rot * p.translation.vector),
                rot * p.rotation,
            )
        })
        .collect();
    (cam, poses)
}

/// (b) The tilt held at `tilt` with `p1, p2` free, from the route's
/// camera and poses moved to that tilt.
fn held_tilt(
    dataset: &PlanarDataset,
    start: &PlanarIntrinsicsEstimate,
    tilt: [f64; 2],
) -> Result<PlanarIntrinsicsEstimate> {
    let (camera, poses) = transport(&start.params.camera, &start.params.cam_se3_target, tilt);
    let params = PlanarIntrinsicsParams::new(camera, poses)?;
    let mut fix = CameraFix::none();
    fix.distortion = Some(vec!["k3".into()]);
    fix.sensor = Some(vec!["tilt_x".into(), "tilt_y".into()]);
    let opts = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::Huber { scale: 1.0 },
        fix,
        fix_poses: Vec::new(),
        bounds: None,
    };
    Ok(optimize_planar_intrinsics(
        dataset,
        &params,
        opts,
        solve_opts(),
    )?)
}

/// Solve the pose of one view, the camera held, unweighted, Huber 1 px.
fn pose_only(
    view: View<vision_calibration_core::NoMeta>,
    camera: &CameraParams,
    pose: Iso3,
) -> Result<Iso3> {
    let spec = camera.spec().context("camera spec")?;
    let dataset = PlanarDataset::new(vec![view])?;
    let params = PlanarIntrinsicsParams::new(camera.clone(), vec![pose])?;
    let opts = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::Huber { scale: 1.0 },
        fix: CameraFix::all(spec),
        fix_poses: Vec::new(),
        bounds: None,
    };
    let est = optimize_planar_intrinsics(&dataset, &params, opts, solve_opts())?;
    Ok(est.params.cam_se3_target[0])
}

/// A pose for `view` under `camera` from scratch: the homography of the
/// distortion-free normalized points, decomposed, then refined.
fn initial_pose(
    view: &View<vision_calibration_core::NoMeta>,
    camera: &CameraParams,
) -> Result<Iso3> {
    let model = camera.build()?;
    let mut src = Vec::new();
    let mut dst = Vec::new();
    for (p3, p2) in view.obs.points_3d.iter().zip(&view.obs.points_2d) {
        let ray = model.backproject_pixel(p2).direction;
        // A NaN direction fails the test too.
        if ray.z.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        src.push(nalgebra::Point2::new(p3.x, p3.y));
        dst.push(nalgebra::Point2::new(ray.x / ray.z, ray.y / ray.z));
    }
    let h = vision_calibration::mvg::solvers::dlt_homography(&src, &dst)?;
    let pose = vision_calibration::init::estimate_planar_pose_from_h(&Matrix3::identity(), &h)?;
    Ok(pose)
}

// ───────────────────────────── focus ─────────────────────────────

#[derive(Serialize)]
struct FocusRecord {
    id: String,
    views: usize,
    blur_points: usize,
    points: usize,
    /// Points flagged by the detector's `σ > R/4` (R the marker's outer
    /// radius in px at its depth): how many, and how many carry blur.
    over_quarter_radius: usize,
    camera: CameraParams,
    tilt_cov: [[f64; 2]; 2],
    fy_over_fx: f64,
    fit_rms_px: f64,
    status: String,
    plane: [f64; 3],
    kappa: f64,
    s0sq: f64,
    cov: [[f64; 5]; 5],
    jk_cov: Option<[[f64; 5]; 5]>,
    noise_scale: f64,
    residual_rms_px: f64,
    blur_var_px2: f64,
    explained: f64,
    explained_no_offsets: f64,
    sensor_normal: [f64; 3],
    /// The camera's distortion-free pixel Jacobian at the axis, per unit of
    /// normalized coordinate, row-major.
    axis_jacobian: [[f64; 2]; 2],
    crossing_views: usize,
    thirds: [[f64; 3]; 3],
    thirds_n: [[usize; 3]; 3],
    depth_terciles: [f64; 3],
    sides: [f64; 2],
    offsets: Vec<f64>,
    sigma_range: [f64; 2],
    depth_range: [f64; 2],
    /// Mean residual of markers by blur band (< 1, 1–2, 2–4, > 4 px).
    blur_bands: [f64; 4],
    blur_bands_n: [usize; 4],
}

/// Distortion-free pixel map `K·H` and its Jacobian at the axis.
fn axis_jacobian(camera: &CameraParams) -> Result<(Matrix3<f64>, [[f64; 2]; 2])> {
    let model = camera.build()?;
    let h = match &model.sensor {
        AnySensor::Identity(_) => Matrix3::identity(),
        AnySensor::Homography(s) => s.h,
        _ => bail!("sensor"),
    };
    let k = &camera.intrinsics;
    let m = Matrix3::new(k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0) * h;
    let p = m * Vector3::z();
    let (u, v) = (p.x / p.z, p.y / p.z);
    let j = [
        [
            (m[(0, 0)] - u * m[(2, 0)]) / p.z,
            (m[(0, 1)] - u * m[(2, 1)]) / p.z,
        ],
        [
            (m[(1, 0)] - v * m[(2, 0)]) / p.z,
            (m[(1, 1)] - v * m[(2, 1)]) / p.z,
        ],
    ];
    Ok((m, j))
}

fn marker_radius_m(id: &str) -> f64 {
    if id.contains("plain") {
        0.0013546666666666668
    } else {
        0.0024
    }
}

#[derive(Serialize)]
struct PoseRecord {
    id: String,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    tilt: [f64; 2],
    /// Per view: the image file and `cam_se3_target` as
    /// `[qx, qy, qz, qw, tx, ty, tz]` (metres in the declared target scale).
    views: Vec<(String, [f64; 7])>,
}

/// Per entry the route's calibrated poses, for the target-scale check.
fn poses(dumps: &Path, out: &Path, ids: &[String]) -> Result<()> {
    let mut records = Vec::new();
    for id in ids {
        eprintln!("{id}");
        let dump = load_dump(dumps, id)?;
        let est = route(&dump.dataset, &dump.seed)?;
        let k = est.params.camera.intrinsics;
        let views = dump
            .view_files
            .iter()
            .zip(&est.params.cam_se3_target)
            .map(|(file, pose)| {
                let (q, t) = (pose.rotation.coords, pose.translation.vector);
                (file.clone(), [q.x, q.y, q.z, q.w, t.x, t.y, t.z])
            })
            .collect();
        records.push(PoseRecord {
            id: id.clone(),
            fx: k.fx,
            fy: k.fy,
            cx: k.cx,
            cy: k.cy,
            tilt: tilt_of(&est.params.camera),
            views,
        });
    }
    std::fs::write(out, serde_json::to_vec_pretty(&records)?)?;
    Ok(())
}

fn focus(dumps: &Path, out: &Path, ids: &[String], max_sigma: Option<f64>) -> Result<()> {
    let mut records = Vec::new();
    for id in ids {
        eprintln!("{id}");
        let dump = load_dump(dumps, id)?;
        let est = route(&dump.dataset, &dump.seed)?;
        // The calibration uses every marker; the focus fit only the blur
        // below `max_sigma` (px), when given.
        let mut trimmed = dump.dataset.clone();
        if let Some(limit) = max_sigma {
            for view in &mut trimmed.views {
                let blur = (0..view.obs.len())
                    .map(|i| view.obs.blur(i).filter(|b| b.sigma_px() < limit))
                    .collect();
                view.obs = view.obs.clone().with_blur(blur)?;
            }
        }
        let ds = &trimmed;
        let camera = est.params.camera.clone();
        let poses = &est.params.cam_se3_target;
        let model = camera.build()?;
        let cov = est.uncertainty.covariance().context("no covariance")?;
        let idx = |n: &str| {
            cov.labels
                .iter()
                .position(|l| l == n || l.ends_with(&format!(".{n}")))
        };
        let (ix, iy) = (
            idx("tilt_x").context("tilt_x")?,
            idx("tilt_y").context("tilt_y")?,
        );
        let c = &cov.covariance;
        let tilt_cov = [[c[ix][ix], c[ix][iy]], [c[iy][ix], c[iy][iy]]];
        let (mut sse, mut npts) = (0.0, 0usize);
        for (view, pose) in ds.views.iter().zip(poses) {
            for (p3, p2) in view.obs.points_3d.iter().zip(&view.obs.points_2d) {
                if let Some(q) = model.project_point(&(pose * p3)) {
                    sse += (p2 - q).norm_squared();
                    npts += 1;
                }
            }
        }
        let opts = FocusOptions::new(None, true);
        let diag = fit_focus(ds, &camera, poses, &opts)?;
        let (status, fit): (&str, &FocusFit) = match &diag {
            FocusDiagnostic::Fitted(f) => ("fitted", f),
            FocusDiagnostic::NotCrossed(f) => ("not_crossed", f),
            other => {
                eprintln!("{id}: {other:?}");
                continue;
            }
        };
        let jk_cov = match &fit.view_jackknife {
            Some(FocusJackknife::Estimated(j)) => Some(j.covariance),
            _ => None,
        };
        let (pixel_map, jac) = axis_jacobian(&camera)?;
        let _ = pixel_map;
        // Residual structure: the model's prediction per point.
        let n = Vector3::from(fit.sensor_normal);
        let pi = Vector3::from(fit.plane_inv_m);
        let h = match &model.sensor {
            AnySensor::Identity(_) => Matrix3::identity(),
            AnySensor::Homography(s) => s.h,
            _ => bail!("sensor"),
        };
        let u1 = (Vector3::x() - n * n.x).normalize();
        let u2 = n.cross(&u1);
        let rot = Matrix3::from_rows(&[u1.transpose(), u2.transpose(), n.transpose()]);
        let k = &camera.intrinsics;
        let jm =
            Matrix3::new(k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0) * h * rot.transpose();
        let fref =
            ((jm[(0, 0)].powi(2) + jm[(0, 1)].powi(2) + jm[(1, 0)].powi(2) + jm[(1, 1)].powi(2))
                / 2.0)
                .sqrt()
                / jm[(2, 2)];
        let r_m = marker_radius_m(id);
        let mut rows = Vec::new(); // (u, v, z, sigma, resid, defocus sign)
        let mut over = 0usize;
        let mut blur_points = 0usize;
        let mut total_points = 0usize;
        let mut res_no_off = Vec::new();
        for (vi, (view, pose)) in ds.views.iter().zip(poses).enumerate() {
            let vs = &fit.views[vi];
            for (i, p3) in view.obs.points_3d.iter().enumerate() {
                total_points += 1;
                let x = (pose * p3).coords;
                let Some(px) = model.project_point(&(pose * p3)) else {
                    continue;
                };
                let r_px = r_m * fref / x.z;
                let blur = view.obs.blur(i);
                let sig = blur.map(|b| b.sigma_px());
                if let Some(s) = sig {
                    if s > 0.25 * r_px {
                        over += 1;
                    }
                } else {
                    // A point without blur: count it as over the limit when
                    // that is where it is missing.
                }
                let Some(s) = sig else { continue };
                if !vs.used {
                    continue;
                }
                blur_points += 1;
                let (a, b) = (x.x / x.z, x.y / x.z);
                let proj = |a: f64, b: f64| {
                    model
                        .project_camera_point(&Vector3::new(a, b, 1.0))
                        .map(|p| p.coords)
                };
                let e = 1e-6;
                let du = (proj(a + e, b).unwrap() - proj(a - e, b).unwrap()) / (2.0 * e);
                let dv = (proj(a, b + e).unwrap() - proj(a, b - e).unwrap()) / (2.0 * e);
                let xs = rot * x;
                let local = ((du.norm_squared() + dv.norm_squared()) / 2.0).sqrt() * xs.z / x.z;
                let scale = local / fref;
                let d = (1.0 - pi.dot(&x)) / n.dot(&x);
                let g = fit.blur_scale_px_m * scale * d;
                let pred = (fit.in_focus_variance_px2 + 1.0 / 12.0 + g * g)
                    .max(1e-12)
                    .sqrt();
                let r = s - pred - vs.offset_px;
                res_no_off.push(s - pred);
                rows.push((px.x, px.y, x.z, s, r, d));
            }
        }
        let nr = rows.len() as f64;
        let mean_s = rows.iter().map(|r| r.3).sum::<f64>() / nr;
        let var_s = rows.iter().map(|r| (r.3 - mean_s).powi(2)).sum::<f64>() / nr;
        let ss = rows.iter().map(|r| r.4 * r.4).sum::<f64>() / nr;
        let ss0 = res_no_off.iter().map(|r| r * r).sum::<f64>() / nr;
        let mut thirds = [[0.0; 3]; 3];
        let mut thirds_n = [[0usize; 3]; 3];
        let mut zs: Vec<f64> = rows.iter().map(|r| r.2).collect();
        zs.sort_by(f64::total_cmp);
        let t1 = zs[zs.len() / 3];
        let t2 = zs[2 * zs.len() / 3];
        let mut dt = [0.0; 3];
        let mut dn = [0usize; 3];
        let mut sides = [0.0; 2];
        let mut sn = [0usize; 2];
        let mut bands = [0.0; 4];
        let mut bn = [0usize; 4];
        for &(u, v, z, s, r, d) in &rows {
            let cu = ((u / 240.0).floor() as i64).clamp(0, 2) as usize;
            let cv = ((v / 180.0).floor() as i64).clamp(0, 2) as usize;
            thirds[cv][cu] += r;
            thirds_n[cv][cu] += 1;
            let t = if z < t1 {
                0
            } else if z < t2 {
                1
            } else {
                2
            };
            dt[t] += r;
            dn[t] += 1;
            let sd = if d > 0.0 { 0 } else { 1 };
            sides[sd] += r;
            sn[sd] += 1;
            let b = if s < 1.0 {
                0
            } else if s < 2.0 {
                1
            } else if s < 4.0 {
                2
            } else {
                3
            };
            bands[b] += r;
            bn[b] += 1;
        }
        for i in 0..3 {
            for j in 0..3 {
                thirds[i][j] /= thirds_n[i][j].max(1) as f64;
            }
            dt[i] /= dn[i].max(1) as f64;
        }
        for i in 0..2 {
            sides[i] /= sn[i].max(1) as f64;
        }
        for i in 0..4 {
            bands[i] /= bn[i].max(1) as f64;
        }
        let k = &camera.intrinsics;
        records.push(FocusRecord {
            id: id.clone(),
            views: ds.views.len(),
            blur_points,
            points: total_points,
            over_quarter_radius: over,
            camera: camera.clone(),
            tilt_cov,
            fy_over_fx: k.fy / k.fx,
            fit_rms_px: (sse / npts as f64).sqrt(),
            status: status.into(),
            plane: fit.plane_inv_m,
            kappa: fit.blur_scale_px_m,
            s0sq: fit.in_focus_variance_px2,
            cov: fit.covariance,
            jk_cov,
            noise_scale: fit.noise_scale,
            residual_rms_px: fit.residual_rms_px,
            blur_var_px2: var_s,
            explained: 1.0 - ss / var_s,
            explained_no_offsets: 1.0 - ss0 / var_s,
            sensor_normal: fit.sensor_normal,
            axis_jacobian: jac,
            crossing_views: fit.views.iter().filter(|v| v.crosses_focus).count(),
            thirds,
            thirds_n,
            depth_terciles: dt,
            sides,
            offsets: fit.views.iter().map(|v| v.offset_px).collect(),
            sigma_range: [
                rows.iter().map(|r| r.3).fold(f64::INFINITY, f64::min),
                rows.iter().map(|r| r.3).fold(0.0, f64::max),
            ],
            depth_range: [zs[0], zs[zs.len() - 1]],
            blur_bands: bands,
            blur_bands_n: bn,
        });
        std::fs::write(out, serde_json::to_vec_pretty(&records)?)?;
    }
    Ok(())
}

// ───────────────────────────── policies ─────────────────────────────

/// The focus tilt at a calibration: `n ∝ (−c·π_x, −c·π_y, 1)`, `c = v0/m_p`,
/// `v0` = pitch × the pixel scale along the hinge at the axis.
fn focus_tilt(camera: &CameraParams, pi: [f64; 3], pitch: f64, mp: f64) -> Result<[f64; 2]> {
    let (_, j) = axis_jacobian(camera)?;
    let norm = pi[0].hypot(pi[1]);
    let (hx, hy) = if norm > 0.0 {
        (pi[1] / norm, -pi[0] / norm)
    } else {
        (1.0, 0.0)
    };
    let ju = j[0][0] * hx + j[0][1] * hy;
    let jv = j[1][0] * hx + j[1][1] * hy;
    let v0 = pitch * ju.hypot(jv);
    let c = v0 / mp;
    let n = Vector3::new(-c * pi[0], -c * pi[1], 1.0).normalize();
    Ok([(-n.y).atan2(n.z), n.x.asin()])
}

fn image_index(file: &str) -> usize {
    file.chars()
        .filter(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap_or(0)
}

/// The view's sharp markers (`σ < sharp_px`) as a view.
fn sharp_view(
    view: &View<vision_calibration_core::NoMeta>,
    sharp_px: f64,
) -> Option<View<vision_calibration_core::NoMeta>> {
    let (mut p3s, mut p2s) = (Vec::new(), Vec::new());
    for (i, (p3, p2)) in view
        .obs
        .points_3d
        .iter()
        .zip(&view.obs.points_2d)
        .enumerate()
    {
        if view.obs.blur(i).is_some_and(|b| b.sigma_px() < sharp_px) {
            p3s.push(*p3);
            p2s.push(*p2);
        }
    }
    if p3s.len() < 8 {
        return None;
    }
    Some(View::without_meta(CorrespondenceView::new(p3s, p2s).ok()?))
}

/// Squared errors of `view`'s sharp markers, the pose re-solved with the
/// camera held, starting at `pose` (or from scratch).
fn score_view(
    view: &View<vision_calibration_core::NoMeta>,
    camera: &CameraParams,
    pose: Option<Iso3>,
    sharp_px: f64,
) -> Result<Vec<f64>> {
    let Some(sv) = sharp_view(view, sharp_px) else {
        return Ok(Vec::new());
    };
    let start = match pose {
        Some(p) => p,
        None => initial_pose(&sv, camera)?,
    };
    let pose = pose_only(sv.clone(), camera, start)?;
    let model = camera.build()?;
    Ok(sv
        .obs
        .points_3d
        .iter()
        .zip(&sv.obs.points_2d)
        .filter_map(|(p3, p2)| {
            model
                .project_point(&(pose * p3))
                .map(|q| (p2 - q).norm_squared())
        })
        .collect())
}

#[derive(Serialize, Default, Clone)]
struct PolicyScore {
    heldout_sq: f64,
    heldout_n: usize,
    cross_sq: f64,
    cross_n: usize,
    /// Per scored view (file name): sum of squared errors and count.
    heldout_views: BTreeMap<String, (f64, usize)>,
    cross_views: BTreeMap<String, (f64, usize)>,
    fit_rms_px: f64,
    tilt: [f64; 2],
    fold_tilts: Vec<[f64; 2]>,
    camera: Option<CameraParams>,
    error: Option<String>,
}

fn fit_rms(ds: &PlanarDataset, est: &PlanarIntrinsicsEstimate) -> f64 {
    let model = est.params.camera.build().unwrap();
    let (mut s, mut n) = (0.0, 0usize);
    for (view, pose) in ds.views.iter().zip(&est.params.cam_se3_target) {
        for (p3, p2) in view.obs.points_3d.iter().zip(&view.obs.points_2d) {
            if let Some(q) = model.project_point(&(pose * p3)) {
                s += (p2 - q).norm_squared();
                n += 1;
            }
        }
    }
    (s / n as f64).sqrt()
}

/// The three policies' calibrations of `ds`; the focus tilt from `ds`'s
/// own blur at the route.
fn policies_fit(
    ds: &PlanarDataset,
    seed: &IntrinsicsManualInit,
    pitch: f64,
    mp: f64,
) -> Result<[PlanarIntrinsicsEstimate; 3]> {
    let a = route(ds, seed)?;
    let diag = fit_focus(
        ds,
        &a.params.camera,
        &a.params.cam_se3_target,
        &FocusOptions::default(),
    )?;
    let pi = match diag {
        FocusDiagnostic::Fitted(f) | FocusDiagnostic::NotCrossed(f) => f.plane_inv_m,
        other => bail!("focus: {other:?}"),
    };
    let tf = focus_tilt(&a.params.camera, pi, pitch, mp)?;
    let b = held_tilt(ds, &a, tf)?;
    let c = untilted(ds)?;
    Ok([a, b, c])
}

const NAMES: [&str; 3] = ["a_distortion", "b_focus", "c_untilted"];

fn policies(
    dumps: &Path,
    out: &Path,
    pairs: &[String],
    pitch: f64,
    mp: f64,
    folds: usize,
    sharp_px: f64,
) -> Result<()> {
    let mut report: BTreeMap<String, BTreeMap<String, PolicyScore>> = BTreeMap::new();
    for pair in pairs {
        let (ca, cb) = pair.split_once(':').context("PAIR = CODED:PLAIN")?;
        let dumps_pair = [load_dump(dumps, ca)?, load_dump(dumps, cb)?];
        let ids = [ca, cb];
        // Full-data fits, for the cross-target score.
        let full: Vec<Result<[PlanarIntrinsicsEstimate; 3]>> = dumps_pair
            .iter()
            .map(|d| policies_fit(&d.dataset, &d.seed, pitch, mp))
            .collect();
        for (t, dump) in dumps_pair.iter().enumerate() {
            let id = ids[t];
            eprintln!("{id}");
            let ds = &dump.dataset;
            let mut scores: Vec<PolicyScore> = vec![PolicyScore::default(); 3];
            match &full[t] {
                Ok(fits) => {
                    for (p, est) in fits.iter().enumerate() {
                        scores[p].fit_rms_px = fit_rms(ds, est);
                        scores[p].tilt = tilt_of(&est.params.camera);
                        scores[p].camera = Some(est.params.camera.clone());
                        // Cross-target: this pattern's camera on every view of
                        // the other pattern, the pose from scratch.
                        let other = &dumps_pair[1 - t];
                        for (view, file) in other.dataset.views.iter().zip(&other.view_files) {
                            match score_view(view, &est.params.camera, None, sharp_px) {
                                Ok(e) => {
                                    scores[p].cross_n += e.len();
                                    scores[p].cross_sq += e.iter().sum::<f64>();
                                    scores[p]
                                        .cross_views
                                        .insert(file.clone(), (e.iter().sum::<f64>(), e.len()));
                                }
                                Err(e) => eprintln!("  cross {}: {e:#}", NAMES[p]),
                            }
                        }
                    }
                }
                Err(e) => {
                    for s in &mut scores {
                        s.error = Some(format!("{e:#}"));
                    }
                }
            }
            // Held-out folds by image index.
            let fold_of: Vec<usize> = dump
                .view_files
                .iter()
                .map(|f| image_index(f) % folds)
                .collect();
            for k in 0..folds {
                let train: Vec<usize> = (0..ds.views.len()).filter(|&v| fold_of[v] != k).collect();
                let test: Vec<usize> = (0..ds.views.len()).filter(|&v| fold_of[v] == k).collect();
                if test.is_empty() || train.len() < 4 {
                    continue;
                }
                let train_ds =
                    PlanarDataset::new(train.iter().map(|&v| ds.views[v].clone()).collect())?;
                let fits = match policies_fit(&train_ds, &dump.seed, pitch, mp) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("  fold {k}: {e:#}");
                        continue;
                    }
                };
                for (p, est) in fits.iter().enumerate() {
                    scores[p].fold_tilts.push(tilt_of(&est.params.camera));
                    for &v in &test {
                        // Start the held-out pose at the full route's pose
                        // moved by nothing: solve from scratch for fairness.
                        match score_view(&ds.views[v], &est.params.camera, None, sharp_px) {
                            Ok(e) => {
                                scores[p].heldout_n += e.len();
                                scores[p].heldout_sq += e.iter().sum::<f64>();
                                scores[p].heldout_views.insert(
                                    dump.view_files[v].clone(),
                                    (e.iter().sum::<f64>(), e.len()),
                                );
                            }
                            Err(e) => eprintln!("  heldout {} view {v}: {e:#}", NAMES[p]),
                        }
                    }
                }
            }
            let entry = report.entry(id.to_string()).or_default();
            for (p, s) in scores.into_iter().enumerate() {
                entry.insert(NAMES[p].to_string(), s);
            }
            std::fs::write(out, serde_json::to_vec_pretty(&report)?)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        bail!("usage: focus|policies ...")
    };
    let (mut dumps, mut out) = (None, None);
    let (mut pitch, mut mp, mut folds, mut sharp_px) = (6.9e-6, 1.0, 5usize, 1.5);
    let mut max_sigma = None;
    let mut ids = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().context("missing value");
        match a.as_str() {
            "--dumps" => dumps = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--pitch" => pitch = val()?.parse()?,
            "--mp" => mp = val()?.parse()?,
            "--folds" => folds = val()?.parse()?,
            "--sharp-px" => sharp_px = val()?.parse()?,
            "--max-sigma" => max_sigma = Some(val()?.parse()?),
            other => ids.push(other.to_string()),
        }
    }
    let dumps = dumps.context("--dumps")?;
    let out = out.context("--out")?;
    match cmd.as_str() {
        "focus" => focus(&dumps, &out, &ids, max_sigma),
        "poses" => poses(&dumps, &out, &ids),
        "policies" => policies(&dumps, &out, &ids, pitch, mp, folds, sharp_px),
        other => bail!("unknown command {other}"),
    }
}
