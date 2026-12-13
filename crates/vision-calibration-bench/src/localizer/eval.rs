//! The tests a biased localizer cannot win by fitting its own bias: views
//! held out of the calibration, the robot's prediction of a view, the
//! agreement of a rig's cameras, the scatter of split-half calibrations,
//! and where the held-out residual grows.

use std::collections::HashMap;

use serde::Serialize;
use vision_calibration_core::{CameraModel, CorrespondenceView, Iso3, Pt3};

use super::data::{PointId, StudyData, StudyView, point_id};
use super::fit::{FitContext, Fitted, fit};
use super::pose::{residuals, solve};

/// The study's resampling settings.
#[derive(Debug, Clone, Copy)]
pub struct EvalOptions {
    /// Folds of the held-out test (a view's fold is its key modulo this).
    pub folds: usize,
    /// Random split-half pairs.
    pub splits: usize,
    /// Seed of the split-half draws.
    pub seed: u64,
}

/// Each corner's measured blur σ (px), by `(view key, camera, point)`.
pub type BlurMap = HashMap<(usize, usize, PointId), f64>;

/// Residual lengths (px) and their summaries.
#[derive(Debug, Clone, Default)]
struct Acc {
    errs: Vec<f64>,
    radial_sum: f64,
}

impl Acc {
    fn push(&mut self, e: [f64; 2]) {
        self.errs.push(e[0].hypot(e[1]));
    }
    fn rms(&self) -> Option<f64> {
        (!self.errs.is_empty())
            .then(|| (self.errs.iter().map(|e| e * e).sum::<f64>() / self.errs.len() as f64).sqrt())
    }
    fn median(&self) -> Option<f64> {
        if self.errs.is_empty() {
            return None;
        }
        let mut v = self.errs.clone();
        v.sort_by(f64::total_cmp);
        Some(v[v.len() / 2])
    }
    fn ssr(&self) -> f64 {
        self.errs.iter().map(|e| e * e).sum()
    }
}

/// One bin of the held-out residual.
#[derive(Debug, Clone, Serialize)]
pub struct Bin {
    /// The bin's range.
    pub label: String,
    /// Corners in it.
    pub n: usize,
    /// Their RMS residual, px.
    pub rms_px: Option<f64>,
    /// Their mean residual along the radius from the principal point
    /// (positive outward), px; radial bins only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_radial_px: Option<f64>,
}

struct Bins {
    edges: &'static [f64],
    unit: &'static str,
    accs: Vec<Acc>,
}

impl Bins {
    fn new(edges: &'static [f64], unit: &'static str) -> Self {
        Self {
            edges,
            unit,
            accs: vec![Acc::default(); edges.len()],
        }
    }
    fn push(&mut self, x: f64, e: [f64; 2], radial: f64) {
        if !x.is_finite() {
            return;
        }
        let i = self.edges.iter().rposition(|&lo| x >= lo).unwrap_or(0);
        self.accs[i].push(e);
        self.accs[i].radial_sum += radial;
    }
    fn finish(&self, with_radial: bool) -> Vec<Bin> {
        self.accs
            .iter()
            .enumerate()
            .map(|(i, acc)| Bin {
                label: match self.edges.get(i + 1) {
                    Some(hi) => format!("{}–{} {}", self.edges[i], hi, self.unit),
                    None => format!("≥{} {}", self.edges[i], self.unit),
                },
                n: acc.errs.len(),
                rms_px: acc.rms(),
                mean_radial_px: (with_radial && !acc.errs.is_empty())
                    .then(|| acc.radial_sum / acc.errs.len() as f64),
            })
            .collect()
    }
}

/// Split-half scatter: the standard deviation of one half's estimate,
/// `sqrt(mean((a − b)²) / 2)` over the pairs.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SplitSpread {
    /// Pairs that calibrated.
    pub pairs: usize,
    /// Per camera `[fx, fy, cx, cy, first distortion term]`, px (the
    /// distortion term unitless).
    pub intrinsics: Vec<[f64; 5]>,
    /// Per camera after the first, its pose relative to the first:
    /// `[rotation mdeg, translation in target units × 1000]`.
    pub extrinsics: Vec<[f64; 2]>,
    /// The hand-eye: `[rotation mdeg, translation in target units × 1000]`.
    pub handeye: Option<[f64; 2]>,
}

/// Everything the study measures for one localizer on one dataset.
#[derive(Debug, Clone, Serialize)]
pub struct VariantEval {
    /// The localizer.
    pub variant: String,
    /// Kept views of `total_views`.
    pub views: usize,
    /// Images (or paired views) detected.
    pub total_views: usize,
    /// Camera observations.
    pub observations: usize,
    /// Corners.
    pub features: usize,
    /// Detection time, ms (cold cache on a first run).
    pub detection_ms: u64,
    /// RMS residual of the calibration on all views, each camera's pose
    /// refitted, px.
    pub in_sample_rms_px: Option<f64>,
    /// Noise σ from that fit with its degrees of freedom, px.
    pub noise_sigma_px: Option<f64>,
    /// Held-out views, each camera's pose fitted to its own corners: RMS
    /// and median, px.
    pub heldout_pose_rms_px: Option<f64>,
    /// The median of the same.
    pub heldout_pose_median_px: Option<f64>,
    /// Held-out corners.
    pub heldout_n: usize,
    /// Held-out views, one rig pose for all cameras: RMS, px.
    pub heldout_rig_rms_px: Option<f64>,
    /// Held-out views placed by the robot and the hand-eye, no fit: RMS, px.
    pub heldout_robot_rms_px: Option<f64>,
    /// The median of the same.
    pub heldout_robot_median_px: Option<f64>,
    /// Held-out matched corners' distance from the epipolar line of the
    /// other camera, RMS, px.
    pub epipolar_rms_px: Option<f64>,
    /// Held-out corners triangulated by each camera pair, the distance of
    /// every two on one board row or column 1 to 7 squares apart against
    /// the board's declared size: RMS error, % of a square.
    pub board_length_rms_pct: Option<f64>,
    /// Corner pairs measured.
    pub board_length_pairs: usize,
    /// Per-view pose of each camera pair against the calibrated one,
    /// RMS rotation, mdeg.
    pub rel_pose_rot_mdeg: Option<f64>,
    /// The same, RMS translation, target units × 1000.
    pub rel_pose_trans_milli: Option<f64>,
    /// Split-half scatter.
    pub split: SplitSpread,
    /// Held-out residual by distance from the principal point (fraction of
    /// the farthest corner's).
    pub radial_bins: Vec<Bin>,
    /// By the board's obliquity to the ray, degrees.
    pub obliquity_bins: Vec<Bin>,
    /// By the projected square size, px.
    pub scale_bins: Vec<Bin>,
    /// By measured blur σ, px.
    pub blur_bins: Vec<Bin>,
    /// Folds whose calibration failed.
    pub fold_failures: usize,
    /// Split halves whose calibration failed.
    pub split_failures: usize,
    /// Each held-out view's squared residuals, for paired comparisons
    /// between localizers over the same views.
    pub per_view: Vec<ViewScore>,
}

/// One held-out view's residuals: sums of squares (px²) and counts.
#[derive(Debug, Clone, Serialize)]
pub struct ViewScore {
    /// The view's key.
    pub key: usize,
    /// Each camera's own pose fitted.
    pub pose_ssr: f64,
    /// Corners in `pose_ssr`.
    pub pose_n: usize,
    /// Placed by the robot and the hand-eye.
    pub robot_ssr: f64,
    /// Corners in `robot_ssr`.
    pub robot_n: usize,
}

const RADIAL: &[f64] = &[0.0, 0.25, 0.5, 0.75];
const OBLIQUITY: &[f64] = &[0.0, 20.0, 35.0, 50.0];
const SCALE: &[f64] = &[0.0, 10.0, 20.0, 40.0];
const BLUR: &[f64] = &[0.0, 1.0, 2.0, 3.0];

/// The board pitch of a view: the smallest step between its corners'
/// target x coordinates.
fn pitch(obs: &CorrespondenceView) -> f64 {
    let mut xs: Vec<f64> = obs.points_3d.iter().map(|p| p.x).collect();
    xs.sort_by(f64::total_cmp);
    xs.windows(2)
        .map(|w| w[1] - w[0])
        .filter(|d| *d > 1e-9)
        .fold(f64::INFINITY, f64::min)
}

/// Obliquity (the angle between the board's normal and the ray to `p`,
/// degrees) and projected square size (px) of the board at `p`.
fn local_geometry(model: &CameraModel, cam_se3_target: &Iso3, p: &Pt3, pitch: f64) -> (f64, f64) {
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

fn rot_mdeg(a: &Iso3, b: &Iso3) -> f64 {
    a.rotation.angle_to(&b.rotation).to_degrees() * 1e3
}

fn trans_milli(a: &Iso3, b: &Iso3) -> f64 {
    (a.translation.vector - b.translation.vector).norm() * 1e3
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rms(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt())
}

/// Each camera's pose fitted to its own corners in `view`.
fn camera_poses(fitted: &Fitted, view: &StudyView) -> Vec<Option<Iso3>> {
    view.cameras
        .iter()
        .enumerate()
        .map(|(c, obs)| {
            let obs = obs.as_ref()?;
            solve(
                std::slice::from_ref(&fitted.models[c]),
                &[Iso3::identity()],
                &[(0, obs)],
                None,
            )
        })
        .collect()
}

/// Evaluate one localizer's detections `data` of an entry.
pub fn evaluate(
    ctx: &FitContext<'_>,
    variant: String,
    data: &StudyData,
    blur: Option<&BlurMap>,
    opts: EvalOptions,
) -> anyhow::Result<VariantEval> {
    let n_cam = data.num_cameras;
    let all: Vec<&StudyView> = data.views.iter().collect();
    let full = fit(ctx, data.problem, n_cam, &all)?;

    // The farthest corner from each camera's principal point.
    let mut r_max = vec![0.0f64; n_cam];
    for view in &data.views {
        for (c, obs) in view.cameras.iter().enumerate() {
            let Some(obs) = obs else { continue };
            let k = &full.cameras[c].intrinsics;
            for u in &obs.points_2d {
                r_max[c] = r_max[c].max((u.x - k.cx).hypot(u.y - k.cy));
            }
        }
    }

    // ── In-sample fit and the per-view pose of each camera pair ─────────
    let mut in_sample = Acc::default();
    let mut camera_views = 0usize;
    let (mut rel_rot, mut rel_trans) = (Vec::new(), Vec::new());
    for view in &data.views {
        let poses = camera_poses(&full, view);
        for (c, (obs, pose)) in view.cameras.iter().zip(&poses).enumerate() {
            let (Some(obs), Some(pose)) = (obs, pose) else {
                continue;
            };
            camera_views += 1;
            residuals(&full.models[c], pose, obs)
                .into_iter()
                .flatten()
                .for_each(|e| in_sample.push(e));
        }
        for i in 0..n_cam {
            for j in i + 1..n_cam {
                let (Some(pi), Some(pj)) = (&poses[i], &poses[j]) else {
                    continue;
                };
                let measured = pj * pi.inverse();
                let calibrated = full.cam_se3_rig[j] * full.cam_se3_rig[i].inverse();
                rel_rot.push(rot_mdeg(&measured, &calibrated));
                rel_trans.push(trans_milli(&measured, &calibrated));
            }
        }
    }
    let n_obs = in_sample.errs.len();
    let dof = (2 * n_obs).saturating_sub(6 * camera_views + 9 * n_cam);
    let noise_sigma_px = (dof > 0).then(|| (in_sample.ssr() / dof as f64).sqrt());

    // ── Held-out views ────────────────────────────────────────────────
    let folds = opts.folds.max(2);
    let mut pose_acc = Acc::default();
    let mut rig_acc = Acc::default();
    let mut robot_acc = Acc::default();
    let mut epi = Vec::new();
    let mut lengths = Vec::new();
    let mut radial = Bins::new(RADIAL, "r/rmax");
    let mut obliquity = Bins::new(OBLIQUITY, "deg");
    let mut scale = Bins::new(SCALE, "px/square");
    let mut blur_bins = Bins::new(BLUR, "px σ");
    let mut fold_failures = 0;
    let mut per_view = Vec::new();
    for f in 0..folds {
        let train: Vec<&StudyView> = all.iter().copied().filter(|v| v.key % folds != f).collect();
        let test: Vec<&StudyView> = all.iter().copied().filter(|v| v.key % folds == f).collect();
        if test.is_empty() {
            continue;
        }
        let Ok(fold) = fit(ctx, data.problem, n_cam, &train) else {
            fold_failures += 1;
            continue;
        };
        for view in test {
            let (pose_from, robot_from) = (pose_acc.errs.len(), robot_acc.errs.len());
            let poses = camera_poses(&fold, view);
            for (c, (obs, pose)) in view.cameras.iter().zip(&poses).enumerate() {
                let (Some(obs), Some(pose)) = (obs, pose) else {
                    continue;
                };
                let k = &fold.cameras[c].intrinsics;
                let step = pitch(obs);
                for (i, e) in residuals(&fold.models[c], pose, obs)
                    .into_iter()
                    .enumerate()
                {
                    let Some(e) = e else { continue };
                    pose_acc.push(e);
                    let u = obs.points_2d[i];
                    let (dx, dy) = (u.x - k.cx, u.y - k.cy);
                    let r = dx.hypot(dy);
                    let out = if r > 0.0 {
                        (e[0] * dx + e[1] * dy) / r
                    } else {
                        0.0
                    };
                    radial.push(r / r_max[c].max(1e-9), e, out);
                    let (sk, sc) = local_geometry(&fold.models[c], pose, &obs.points_3d[i], step);
                    obliquity.push(sk, e, 0.0);
                    scale.push(sc, e, 0.0);
                    if let Some(sigma) = blur.and_then(|b| b.get(&(view.key, c, point_id(obs, i))))
                    {
                        blur_bins.push(*sigma, e, 0.0);
                    }
                }
            }
            let present: Vec<(usize, &CorrespondenceView)> = view
                .cameras
                .iter()
                .enumerate()
                .filter_map(|(c, o)| o.as_ref().map(|o| (c, o)))
                .collect();
            if n_cam > 1 {
                if let Some(rig_pose) = solve(&fold.models, &fold.cam_se3_rig, &present, None) {
                    for &(c, obs) in &present {
                        residuals(&fold.models[c], &(fold.cam_se3_rig[c] * rig_pose), obs)
                            .into_iter()
                            .flatten()
                            .for_each(|e| rig_acc.push(e));
                    }
                }
                epipolar(&fold, &present, &mut epi);
                board_lengths(&fold, &present, &mut lengths);
            }
            if let (Some(chain), Some(robot)) = (&fold.robot, &view.robot) {
                let rig_se3_target = chain.rig_se3_target(robot);
                for &(c, obs) in &present {
                    residuals(
                        &fold.models[c],
                        &(fold.cam_se3_rig[c] * rig_se3_target),
                        obs,
                    )
                    .into_iter()
                    .flatten()
                    .for_each(|e| robot_acc.push(e));
                }
            }
            let ssr = |v: &[f64]| (v.iter().map(|e| e * e).sum::<f64>(), v.len());
            let (pose_ssr, pose_n) = ssr(&pose_acc.errs[pose_from..]);
            let (robot_ssr, robot_n) = ssr(&robot_acc.errs[robot_from..]);
            per_view.push(ViewScore {
                key: view.key,
                pose_ssr,
                pose_n,
                robot_ssr,
                robot_n,
            });
        }
    }

    // ── Split halves ──────────────────────────────────────────────────
    let mut split = SplitSpread::default();
    let mut split_failures = 0;
    let mut d_int: Vec<Vec<[f64; 5]>> = vec![Vec::new(); n_cam];
    let mut d_ext: Vec<Vec<[f64; 2]>> = vec![Vec::new(); n_cam.saturating_sub(1)];
    let mut d_he: Vec<[f64; 2]> = Vec::new();
    for s in 0..opts.splits {
        let half =
            |v: &&StudyView| splitmix(opts.seed ^ ((s as u64) << 32) ^ v.key as u64) & 1 == 0;
        let a: Vec<&StudyView> = all.iter().copied().filter(half).collect();
        let b: Vec<&StudyView> = all.iter().copied().filter(|v| !half(v)).collect();
        let (Ok(fa), Ok(fb)) = (
            fit(ctx, data.problem, n_cam, &a),
            fit(ctx, data.problem, n_cam, &b),
        ) else {
            split_failures += 1;
            continue;
        };
        split.pairs += 1;
        for c in 0..n_cam {
            let (ka, kb) = (&fa.cameras[c].intrinsics, &fb.cameras[c].intrinsics);
            let k1 = |f: &Fitted| {
                f.cameras[c]
                    .distortion
                    .values()
                    .first()
                    .copied()
                    .unwrap_or(0.0)
            };
            d_int[c].push([
                ka.fx - kb.fx,
                ka.fy - kb.fy,
                ka.cx - kb.cx,
                ka.cy - kb.cy,
                k1(&fa) - k1(&fb),
            ]);
        }
        for j in 1..n_cam {
            let ra = fa.cam_se3_rig[j] * fa.cam_se3_rig[0].inverse();
            let rb = fb.cam_se3_rig[j] * fb.cam_se3_rig[0].inverse();
            d_ext[j - 1].push([rot_mdeg(&ra, &rb), trans_milli(&ra, &rb)]);
        }
        if let (Some(ha), Some(hb)) = (&fa.robot, &fb.robot) {
            let (ha, hb) = (ha.handeye(), hb.handeye());
            d_he.push([rot_mdeg(&ha, &hb), trans_milli(&ha, &hb)]);
        }
    }
    let half_sd = |v: &[f64]| rms(v).map_or(f64::NAN, |r| r / 2f64.sqrt());
    split.intrinsics = d_int
        .iter()
        .map(|d| std::array::from_fn(|k| half_sd(&d.iter().map(|x| x[k]).collect::<Vec<_>>())))
        .collect();
    split.extrinsics = d_ext
        .iter()
        .map(|d| std::array::from_fn(|k| half_sd(&d.iter().map(|x| x[k]).collect::<Vec<_>>())))
        .collect();
    split.handeye = (!d_he.is_empty())
        .then(|| std::array::from_fn(|k| half_sd(&d_he.iter().map(|x| x[k]).collect::<Vec<_>>())));

    Ok(VariantEval {
        variant,
        views: data.views.len(),
        total_views: data.total_views,
        observations: data.observation_count(),
        features: data.feature_count(),
        detection_ms: data.detection_ms,
        in_sample_rms_px: in_sample.rms(),
        noise_sigma_px,
        heldout_pose_rms_px: pose_acc.rms(),
        heldout_pose_median_px: pose_acc.median(),
        heldout_n: pose_acc.errs.len(),
        heldout_rig_rms_px: rig_acc.rms(),
        heldout_robot_rms_px: robot_acc.rms(),
        heldout_robot_median_px: robot_acc.median(),
        epipolar_rms_px: rms(&epi),
        board_length_rms_pct: rms(&lengths),
        board_length_pairs: lengths.len(),
        rel_pose_rot_mdeg: rms(&rel_rot),
        rel_pose_trans_milli: rms(&rel_trans),
        split,
        radial_bins: radial.finish(true),
        obliquity_bins: obliquity.finish(false),
        scale_bins: scale.finish(false),
        blur_bins: blur_bins.finish(false),
        fold_failures,
        split_failures,
        per_view,
    })
}

/// The distance (px, in the first camera of each pair) of each corner the
/// pair both see from the epipolar line of its match, by the fold's
/// calibration.
fn epipolar(fold: &Fitted, present: &[(usize, &CorrespondenceView)], out: &mut Vec<f64>) {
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
/// squares apart, against the board's declared size: the error in % of a
/// square, pushed to `out`.
fn board_lengths(fold: &Fitted, present: &[(usize, &CorrespondenceView)], out: &mut Vec<f64>) {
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
