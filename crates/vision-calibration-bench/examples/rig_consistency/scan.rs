//! Held-out scans of a target point model, the synthetic captures that check
//! them, and the board-frame residual signature.
//!
//! A scan splits the views into `K` folds (`view % K`). For each fold and
//! each value of the model it fits on the other folds (warm-started from that
//! fold's zero-cover fit) and scores the fold's views with everything but
//! their target pose fixed: the rig mode solves one target pose per held-out
//! view for all cameras together, the per-camera mode one pose per camera.

use anyhow::{Context, Result};
use nalgebra::{Matrix2, Vector2, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vision_calibration_core::Iso3;

use crate::capture::{CamObs, Capture};
use crate::fit::{
    RigState, SolveCfg, Sse, centre, single_camera_view, solve_percam, solve_rig, solve_view_pose,
    view_residuals,
};
use crate::refract::TargetModel;

/// Whether the fit ties the cameras together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum Mode {
    /// One target pose per view, cameras rigidly related.
    Rig,
    /// Each camera with its own pose per view.
    Percam,
}

/// One held-out score cell.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeldOut {
    pub value: f64,
    pub fold: usize,
    pub view: usize,
    pub cam: usize,
    pub sse: f64,
    pub n: usize,
    /// Points with error above 2 px.
    pub n_gt2: usize,
}

/// One training fit's in-sample error (the fit scoring itself).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InSample {
    pub value: f64,
    pub fold: usize,
    /// Camera for the per-camera mode, `None` for the rig.
    pub cam: Option<usize>,
    pub sse: f64,
    pub n: usize,
}

/// The board-frame residual toward the camera's foot point, binned by the
/// air incidence angle (1° bins).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Signature {
    pub value: f64,
    /// Per bin: count, Σ toward-foot (µm), Σ² (µm²), Σ across (µm).
    pub bins: Vec<[f64; 4]>,
}

/// A scan's output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanOut {
    pub capture: String,
    pub mode: Mode,
    pub kind: String,
    pub n_index: f64,
    /// The fixed bow sag under a `refr` scan (metres at 50 mm).
    pub bow: f64,
    pub folds: usize,
    pub values: Vec<f64>,
    pub held_out: Vec<HeldOut>,
    pub in_sample: Vec<InSample>,
    pub signature: Vec<Signature>,
}

/// The model of `kind` at `value` (`refr` thickness in metres at index `n`,
/// `offset` in metres, `scale` as a factor).
pub fn make_model(
    kind: &str,
    value: f64,
    n: f64,
    centroid: [f64; 2],
    bow: f64,
) -> Result<TargetModel> {
    Ok(match kind {
        "refr" if bow != 0.0 => TargetModel::RefrOnBow {
            t: value,
            n,
            sag: bow,
            cx: centroid[0],
            cy: centroid[1],
        },
        "bow" => TargetModel::Bow {
            sag: value,
            cx: centroid[0],
            cy: centroid[1],
        },
        "refr" => TargetModel::Refraction { t: value, n },
        "offset" => TargetModel::Offset { d: value },
        "scale" => TargetModel::Scale { k: value },
        other => anyhow::bail!("unknown model kind {other}"),
    })
}

fn zero_model(kind: &str, n: f64, centroid: [f64; 2], bow: f64) -> Result<TargetModel> {
    make_model(
        kind,
        if kind == "scale" { 1.0 } else { 0.0 },
        n,
        centroid,
        bow,
    )
}

/// The mean of every observed board point of the capture.
pub fn board_centroid(capture: &Capture) -> [f64; 2] {
    let (mut sx, mut sy, mut k) = (0.0, 0.0, 0usize);
    for view in &capture.views {
        for obs in view.cams.iter().flatten() {
            for b in &obs.board {
                sx += b[0];
                sy += b[1];
                k += 1;
            }
        }
    }
    [sx / k.max(1) as f64, sy / k.max(1) as f64]
}

const BINS: usize = 70;

/// The scanned model family: its kind (`refr`, `offset`, `scale`, `bow`),
/// the refractive index of a `refr` scan, and the fixed bow under it.
#[derive(Debug, Clone)]
pub struct Family {
    pub kind: String,
    pub n: f64,
    pub bow: f64,
}

/// A camera's own fit: its model and a pose per view.
type CameraFit = (vision_calibration_core::CameraParams, Vec<Option<Iso3>>);

/// Run a scan.
pub fn scan(
    capture: &Capture,
    mode: Mode,
    family: &Family,
    values: &[f64],
    folds: usize,
    cfg: &SolveCfg,
) -> Result<ScanOut> {
    let (kind, n, bow) = (family.kind.as_str(), family.n, family.bow);
    let n_view = capture.views.len();
    let fold_views =
        |f: usize| -> (Vec<usize>, Vec<usize>) { (0..n_view).partition(|v| v % folds != f) };
    let centroid = board_centroid(capture);
    let zero = zero_model(kind, n, centroid, bow)?;
    let mut out = ScanOut {
        capture: capture.id.clone(),
        mode,
        kind: kind.to_string(),
        n_index: n,
        bow,
        folds,
        values: values.to_vec(),
        held_out: Vec::new(),
        in_sample: Vec::new(),
        signature: Vec::new(),
    };
    match mode {
        Mode::Rig => {
            // Each fold's zero-model fit, the warm start of its scan.
            let bases: Vec<RigState> = (0..folds)
                .into_par_iter()
                .map(|f| {
                    let (train, _) = fold_views(f);
                    solve_rig(capture, &train, &capture.rig, zero, cfg).map(|(s, _)| s)
                })
                .collect::<Result<_>>()?;
            let jobs: Vec<(usize, usize)> = (0..folds)
                .flat_map(|f| (0..values.len()).map(move |i| (f, i)))
                .collect();
            let results: Vec<(Vec<HeldOut>, InSample, Vec<[f64; 4]>)> = jobs
                .par_iter()
                .map(|&(f, i)| -> Result<_> {
                    let model = make_model(kind, values[i], n, centroid, bow)?;
                    let (train, test) = fold_views(f);
                    let (state, sse) = solve_rig(capture, &train, &bases[f], model, cfg)?;
                    let models = state.models()?;
                    let mut held = Vec::new();
                    let mut bins = vec![[0.0; 4]; BINS];
                    for &v in &test {
                        let view = &capture.views[v];
                        let init = (0..capture.num_cameras())
                            .find_map(|c| {
                                capture.planar_poses[c][v]
                                    .map(|p| state.cam_se3_rig[c].inverse() * p)
                            })
                            .context("held-out view without a planar pose")?;
                        let pose =
                            solve_view_pose(view, &models, &state.cam_se3_rig, &init, model, cfg);
                        let res = view_residuals(view, &models, &state.cam_se3_rig, &pose, model);
                        let mut per_cam = vec![(Sse::default(), 0usize); capture.num_cameras()];
                        for r in &res {
                            per_cam[r.cam].0.add(r.e2());
                            if r.e2() > 4.0 {
                                per_cam[r.cam].1 += 1;
                            }
                        }
                        for (c, (s, g)) in per_cam.into_iter().enumerate() {
                            if s.n > 0 {
                                held.push(HeldOut {
                                    value: values[i],
                                    fold: f,
                                    view: v,
                                    cam: c,
                                    sse: s.sse,
                                    n: s.n,
                                    n_gt2: g,
                                });
                            }
                        }
                        accumulate_signature(
                            &mut bins,
                            view,
                            &models,
                            &state.cam_se3_rig,
                            &pose,
                            model,
                            &res,
                        );
                    }
                    Ok((
                        held,
                        InSample {
                            value: values[i],
                            fold: f,
                            cam: None,
                            sse: sse.sse,
                            n: sse.n,
                        },
                        bins,
                    ))
                })
                .collect::<Result<_>>()?;
            let mut sigs: Vec<Signature> = values
                .iter()
                .map(|&value| Signature {
                    value,
                    bins: vec![[0.0; 4]; BINS],
                })
                .collect();
            for ((f, i), (held, ins, bins)) in jobs.iter().zip(results) {
                let _ = f;
                out.held_out.extend(held);
                out.in_sample.push(ins);
                for (acc, b) in sigs[*i].bins.iter_mut().zip(bins) {
                    for k in 0..4 {
                        acc[k] += b[k];
                    }
                }
            }
            out.signature = sigs;
        }
        Mode::Percam => {
            let n_cam = capture.num_cameras();
            let bases: Vec<(usize, usize, CameraFit)> = (0..folds)
                .flat_map(|f| (0..n_cam).map(move |c| (f, c)))
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(f, c)| {
                    let (train, _) = fold_views(f);
                    solve_percam(
                        capture,
                        c,
                        &train,
                        &capture.planar_cameras[c],
                        &capture.planar_poses[c],
                        zero,
                        cfg,
                    )
                    .map(|(cam, poses, _)| (f, c, (cam, poses)))
                })
                .collect::<Result<_>>()?;
            let jobs: Vec<(usize, usize, usize)> = bases
                .iter()
                .enumerate()
                .flat_map(|(b, _)| (0..values.len()).map(move |i| (b, i, 0)))
                .collect();
            let results: Vec<(Vec<HeldOut>, InSample)> = jobs
                .par_iter()
                .map(|&(b, i, _)| -> Result<_> {
                    let (f, c, (cam0, poses0)) = &bases[b];
                    let model = make_model(kind, values[i], n, centroid, bow)?;
                    let (train, test) = fold_views(*f);
                    let (camera, _poses, sse) =
                        solve_percam(capture, *c, &train, cam0, poses0, model, cfg)?;
                    let models = [camera.build().map_err(|e| anyhow::anyhow!("{e}"))?];
                    let mut held = Vec::new();
                    for &v in &test {
                        let Some(init) = capture.planar_poses[*c][v] else {
                            continue;
                        };
                        let view = single_camera_view(&capture.views[v], *c);
                        let rig = [Iso3::identity()];
                        let pose = solve_view_pose(&view, &models, &rig, &init, model, cfg);
                        let mut s = Sse::default();
                        let mut g = 0;
                        for r in view_residuals(&view, &models, &rig, &pose, model) {
                            s.add(r.e2());
                            if r.e2() > 4.0 {
                                g += 1;
                            }
                        }
                        held.push(HeldOut {
                            value: values[i],
                            fold: *f,
                            view: v,
                            cam: *c,
                            sse: s.sse,
                            n: s.n,
                            n_gt2: g,
                        });
                    }
                    Ok((
                        held,
                        InSample {
                            value: values[i],
                            fold: *f,
                            cam: Some(*c),
                            sse: sse.sse,
                            n: sse.n,
                        },
                    ))
                })
                .collect::<Result<_>>()?;
            for (held, ins) in results {
                out.held_out.extend(held);
                out.in_sample.push(ins);
            }
        }
    }
    Ok(out)
}

/// Add one held-out view's residuals to the signature bins: each pixel
/// residual mapped to the board through the inverse of the local projection
/// Jacobian at the model's own point, split into the component toward the
/// camera's foot point and across it.
fn accumulate_signature(
    bins: &mut [[f64; 4]],
    view: &crate::capture::CapView,
    models: &[vision_calibration_core::CameraModel],
    cam_se3_rig: &[Iso3],
    rig_se3_target: &Iso3,
    model: TargetModel,
    residuals: &[crate::fit::PointResidual],
) {
    for r in residuals {
        let obs: &CamObs = view.cams[r.cam]
            .as_ref()
            .expect("residual of an observed camera");
        let pose = cam_se3_rig[r.cam] * rig_se3_target;
        let ctr = centre(&pose);
        let b = obs.board[r.index];
        let proj = |x: f64, y: f64| {
            models[r.cam]
                .project_point(&pose.transform_point(&model.point([x, y], &ctr)))
                .map(|p| Vector2::new(p.x, p.y))
        };
        let h = 1e-6;
        let (Some(xp), Some(xm), Some(yp), Some(ym)) = (
            proj(b[0] + h, b[1]),
            proj(b[0] - h, b[1]),
            proj(b[0], b[1] + h),
            proj(b[0], b[1] - h),
        ) else {
            continue;
        };
        let j = Matrix2::from_columns(&[(xp - xm) / (2.0 * h), (yp - ym) / (2.0 * h)]);
        let Some(ji) = j.try_inverse() else { continue };
        let d = ji * Vector2::new(r.r[0], r.r[1]);
        let foot = Vector2::new(ctr.x - b[0], ctr.y - b[1]);
        let dist = foot.norm();
        if dist < 1e-9 {
            continue;
        }
        let u = foot / dist;
        let theta = dist.atan2(ctr.z.abs()).to_degrees();
        let k = (theta.floor() as usize).min(BINS - 1);
        let toward = d.dot(&u) * 1e6;
        let across = (d.x * -u.y + d.y * u.x) * 1e6;
        bins[k][0] += 1.0;
        bins[k][1] += toward;
        bins[k][2] += toward * toward;
        bins[k][3] += across;
    }
}

/// Robust per-camera noise of the capture's zero-cover rig fit: 1.4826 ×
/// the median absolute residual component.
pub fn rig_noise(capture: &Capture) -> Result<Vec<f64>> {
    let models = capture.rig.models()?;
    let mut comps: Vec<Vec<f64>> = vec![Vec::new(); capture.num_cameras()];
    for (v, view) in capture.views.iter().enumerate() {
        let Some(pose) = capture.rig.rig_se3_target[v] else {
            continue;
        };
        for r in view_residuals(
            view,
            &models,
            &capture.rig.cam_se3_rig,
            &pose,
            TargetModel::NONE,
        ) {
            comps[r.cam].push(r.r[0].abs());
            comps[r.cam].push(r.r[1].abs());
        }
    }
    Ok(comps
        .into_iter()
        .map(|mut c| {
            c.sort_by(f64::total_cmp);
            1.4826 * c.get(c.len() / 2).copied().unwrap_or(f64::NAN)
        })
        .collect())
}

/// A synthetic copy of `capture`: the same views, cameras, board points and
/// geometry (its zero-cover rig fit), the pixels regenerated under `truth`
/// with Gaussian noise of `sigma` px per axis per camera.
pub fn synthesize(
    capture: &Capture,
    truth: TargetModel,
    sigma: &[f64],
    seed: u64,
) -> Result<Capture> {
    let models = capture.rig.models()?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut normal = move || -> f64 {
        // Box–Muller.
        let u1: f64 = rng.random::<f64>().max(1e-300);
        let u2: f64 = rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    let mut out = capture.clone();
    out.id = format!("{}#synth", capture.id);
    for (v, view) in out.views.iter_mut().enumerate() {
        let pose = capture.rig.rig_se3_target[v].context("view without pose")?;
        for (c, obs) in view.cams.iter_mut().enumerate() {
            let Some(obs) = obs else { continue };
            let cam_se3_target = capture.rig.cam_se3_rig[c] * pose;
            let ctr: Vector3<f64> = centre(&cam_se3_target);
            let mut board = Vec::new();
            let mut px = Vec::new();
            for b in &obs.board {
                let q = truth.point(*b, &ctr);
                if let Some(p) = models[c].project_point(&cam_se3_target.transform_point(&q)) {
                    board.push(*b);
                    px.push([p.x + sigma[c] * normal(), p.y + sigma[c] * normal()]);
                }
            }
            *obs = CamObs { board, px };
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::CapView;
    use nalgebra::Vector3;
    use vision_calibration_core::{
        BrownConrady5, CameraParams, DistortionParams, FxFyCxCy, ProjectionParams, SensorParams,
    };

    /// Three cameras 5 cm apart, converging 15°, eight target poses: a small
    /// rig whose pixels are generated under `truth` with noise `sigma`.
    fn synthetic_rig(truth: TargetModel, sigma: f64) -> Capture {
        let camera = CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 {
                params: BrownConrady5::default(),
            },
            SensorParams::Identity,
            FxFyCxCy {
                fx: 2000.0,
                fy: 2000.0,
                cx: 640.0,
                cy: 480.0,
            },
        );
        let deg = std::f64::consts::PI / 180.0;
        let cam_se3_rig = vec![
            Iso3::identity(),
            Iso3::new(
                Vector3::new(-0.05, 0.0, 0.013),
                Vector3::new(0.0, -15.0 * deg, 0.0),
            ),
            Iso3::new(
                Vector3::new(0.05, 0.0, 0.013),
                Vector3::new(0.0, 15.0 * deg, 0.0),
            ),
        ];
        let board: Vec<[f64; 2]> = (0..12)
            .flat_map(|i| {
                (0..12).map(move |j| [(i as f64 - 5.5) * 0.005, (j as f64 - 5.5) * 0.005])
            })
            .collect();
        let tilts = [
            (0.0, 0.0),
            (20.0, 0.0),
            (-20.0, 0.0),
            (0.0, 20.0),
            (0.0, -20.0),
            (12.0, 12.0),
            (-12.0, 12.0),
            (12.0, -12.0),
        ];
        let rig_se3_target: Vec<Iso3> = tilts
            .iter()
            .enumerate()
            .map(|(k, (a, b))| {
                Iso3::new(
                    Vector3::new(0.004 * k as f64 - 0.014, 0.003, 0.22 + 0.01 * k as f64),
                    Vector3::new(a * deg, b * deg, 0.0),
                )
            })
            .collect();
        let mut capture = Capture {
            id: "synthetic".into(),
            camera_ids: vec!["a".into(), "b".into(), "c".into()],
            handeye_mode: None,
            views: Vec::new(),
            planar_cameras: vec![camera.clone(); 3],
            planar_poses: vec![rig_se3_target.iter().map(|p| Some(*p)).collect(); 3],
            rig: RigState {
                cameras: vec![camera; 3],
                cam_se3_rig: cam_se3_rig.clone(),
                rig_se3_target: rig_se3_target.iter().map(|p| Some(*p)).collect(),
                reference: 0,
            },
        };
        for (c, p) in capture.planar_poses.iter_mut().enumerate() {
            for (v, pose) in p.iter_mut().enumerate() {
                *pose = Some(cam_se3_rig[c] * rig_se3_target[v]);
            }
        }
        capture.views = rig_se3_target
            .iter()
            .map(|_| CapView {
                base_se3_gripper: None,
                cams: vec![
                    Some(CamObs {
                        board: board.clone(),
                        px: vec![[0.0; 2]; board.len()],
                    });
                    3
                ],
            })
            .collect();
        synthesize(&capture, truth, &[sigma; 3], 11).expect("synthesize")
    }

    fn held_out_rms(capture: &Capture, values: &[f64]) -> Vec<f64> {
        let family = Family {
            kind: "refr".into(),
            n: 1.5,
            bow: 0.0,
        };
        let out = scan(capture, Mode::Rig, &family, values, 4, &SolveCfg::default()).expect("scan");
        values
            .iter()
            .map(|&v| {
                let (s, n) = out
                    .held_out
                    .iter()
                    .filter(|h| h.value == v)
                    .fold((0.0, 0usize), |(s, n), h| (s + h.sse, n + h.n));
                (s / n as f64).sqrt()
            })
            .collect()
    }

    #[test]
    fn a_cover_is_recovered_and_none_is_not_invented() {
        let sigma = 0.1;
        let noise_2d = sigma * 2f64.sqrt();
        let values = [0.0, 0.0015];
        // Recovery: data with a 1.5 mm cover score better with it.
        let covered = held_out_rms(
            &synthetic_rig(TargetModel::Refraction { t: 0.0015, n: 1.5 }, sigma),
            &values,
        );
        assert!(covered[1] < covered[0], "{covered:?}");
        // No gain: data without a cover score no better with one, and the
        // held-out error does not fall below the injected noise.
        let plain = held_out_rms(&synthetic_rig(TargetModel::NONE, sigma), &values);
        assert!(plain[0] <= plain[1], "{plain:?}");
        assert!(plain[0] > 0.9 * noise_2d, "{plain:?}");
    }
}
