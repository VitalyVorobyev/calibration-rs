//! What the study measures for one localizer on one dataset.
//!
//! Most of it measures noise and consistency, not accuracy: a residual
//! after each view's pose is refitted to that view's corners (in-sample or
//! held out of the camera's fit, which differ little), a rig's epipolar
//! distance and triangulated board lengths. A localizer with a smaller
//! residual places corners with less scatter about *some* consistent
//! model; a bias it shares across views is absorbed by the camera and the
//! poses and never shows. The bias-sensitive measures are the signed means
//! (epipolar offset, board length against the printed square), the pixel
//! lock of the corners, the split-half scatter of the parameters, and,
//! the only prediction with an external reference, a robot dataset's views
//! placed by the robot and the hand-eye with no per-view fit.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use vision_calibration_core::{CorrespondenceView, Iso3};

use super::data::{PointId, StudyData, StudyView, point_id};
use super::fit::{FitContext, Fitted, fit};
use super::geometry::{board_lengths, epipolar, local_geometry, pitch, rot_mdeg, trans_milli};
use super::lock::PixelLock;
use super::pose::{residuals, solve};
use super::stats::{Acc, Bin, Bins, Clustered, ClusteredMean, rms, splitmix64};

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

/// Split-half scatter: the standard deviation of one half's estimate,
/// `sqrt(mean((a − b)²) / 2)` over the pairs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SplitSpread {
    /// Pairs that calibrated.
    pub pairs: usize,
    /// Per camera `[fx, fy, cx, cy, first distortion term]`, px (the
    /// distortion term unitless); NaN (`null` in JSON) without a pair.
    #[serde(deserialize_with = "nan_from_null")]
    pub intrinsics: Vec<[f64; 5]>,
    /// Per camera after the first, its pose relative to the first:
    /// `[rotation mdeg, translation in target units × 1000]`.
    #[serde(deserialize_with = "nan_from_null")]
    pub extrinsics: Vec<[f64; 2]>,
    /// The hand-eye: `[rotation mdeg, translation in target units × 1000]`.
    pub handeye: Option<[f64; 2]>,
}

/// One camera's intrinsics from the fit to every view, px, with the
/// standard deviations the calibration reports (`None` without a
/// covariance).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraEstimate {
    /// `[fx, fy, cx, cy]`.
    pub value: [f64; 4],
    /// Their standard deviations.
    pub sigma: [Option<f64>; 4],
}

/// Read arrays whose NaNs were written as `null` (JSON has no NaN).
fn nan_from_null<'de, D, const N: usize>(d: D) -> Result<Vec<[f64; N]>, D::Error>
where
    D: serde::Deserializer<'de>,
    [Option<f64>; N]: Deserialize<'de>,
{
    let v: Vec<[Option<f64>; N]> = Deserialize::deserialize(d)?;
    Ok(v.into_iter()
        .map(|a| a.map(|x| x.unwrap_or(f64::NAN)))
        .collect())
}

/// Everything the study measures for one localizer on one dataset.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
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
    /// Per camera, the intrinsics fitted to every view, with their reported
    /// standard deviations.
    pub cameras: Vec<CameraEstimate>,
    /// Pixel locking of the corner coordinates (see [`PixelLock`]): a
    /// systematic error visible without a truth.
    pub pixel_lock: Option<PixelLock>,
    /// Median projected square size of the held-out corners, px.
    pub square_px_median: Option<f64>,
    /// Median measured blur σ of the held-out corners, px.
    pub blur_px_median: Option<f64>,
    /// RMS residual of the calibration on all views, each camera's pose
    /// refitted, px.
    pub in_sample_rms_px: Option<f64>,
    /// Noise σ from that fit with its degrees of freedom, px.
    pub noise_sigma_px: Option<f64>,
    /// Held-out views, the fold's camera fixed and each camera's pose
    /// refitted to the view's own corners: RMS, px. A corner-noise measure,
    /// not a prediction: the refitted pose absorbs most of what the camera
    /// gets wrong, and it is close to `in_sample_rms_px`.
    pub refit_rms_px: Option<f64>,
    /// The median of the same.
    pub refit_median_px: Option<f64>,
    /// Corners in `refit_rms_px`.
    pub refit_n: usize,
    /// Held-out views, one rig pose refitted to all cameras' corners
    /// through the fold's extrinsics: RMS, px (a consistency measure).
    pub rig_refit_rms_px: Option<f64>,
    /// Held-out views placed by the robot and the hand-eye, no fit: RMS, px.
    /// The study's only prediction with an external reference.
    pub heldout_robot_rms_px: Option<f64>,
    /// The median of the same.
    pub heldout_robot_median_px: Option<f64>,
    /// Held-out matched corners' signed distance from the epipolar line of
    /// the other camera: RMS, px (a consistency measure).
    pub epipolar_rms_px: Option<f64>,
    /// Their signed mean with a standard error clustered by view: a
    /// systematic offset between the cameras.
    pub epipolar_mean_px: Option<ClusteredMean>,
    /// Held-out corners triangulated by each camera pair, the distance of
    /// every two on one board row or column 1 to 7 squares apart against
    /// the board's declared size: RMS error, % of a square (scatter and
    /// scale error together).
    pub board_length_rms_pct: Option<f64>,
    /// Their signed mean (positive: longer than printed) with a standard
    /// error clustered by view: the scale error alone.
    pub board_length_mean_pct: Option<ClusteredMean>,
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
    /// between localizers over the same views and folds.
    pub per_view: Vec<ViewScore>,
}

/// One held-out view's residuals: sums of squares (px²) and counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewScore {
    /// The view's key.
    pub key: usize,
    /// The fold that held it out.
    pub fold: usize,
    /// Each camera's own pose refitted.
    pub refit_ssr: f64,
    /// Corners in `refit_ssr`.
    pub refit_n: usize,
    /// Placed by the robot and the hand-eye.
    pub robot_ssr: f64,
    /// Corners in `robot_ssr`.
    pub robot_n: usize,
}

const RADIAL: &[f64] = &[0.0, 0.25, 0.5, 0.75];
const OBLIQUITY: &[f64] = &[0.0, 20.0, 35.0, 50.0];
const SCALE: &[f64] = &[0.0, 10.0, 20.0, 40.0];
const BLUR: &[f64] = &[0.0, 1.0, 2.0, 3.0];

fn median(v: &mut [f64]) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied()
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
    let mut epi = Clustered::default();
    let mut lengths = Clustered::default();
    let mut radial = Bins::new(RADIAL, "r/rmax");
    let mut obliquity = Bins::new(OBLIQUITY, "deg");
    let mut scale = Bins::new(SCALE, "px/square");
    let mut blur_bins = Bins::new(BLUR, "px σ");
    let mut fold_failures = 0;
    let mut per_view = Vec::new();
    let (mut squares, mut blurs) = (Vec::new(), Vec::new());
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
                    if sc.is_finite() {
                        squares.push(sc);
                    }
                    if let Some(sigma) = blur.and_then(|b| b.get(&(view.key, c, point_id(obs, i))))
                    {
                        blur_bins.push(*sigma, e, 0.0);
                        blurs.push(*sigma);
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
                epi.next_view();
                epipolar(&fold, &present, epi.current());
                lengths.next_view();
                board_lengths(&fold, &present, lengths.current());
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
            let (refit_ssr, refit_n) = ssr(&pose_acc.errs[pose_from..]);
            let (robot_ssr, robot_n) = ssr(&robot_acc.errs[robot_from..]);
            per_view.push(ViewScore {
                key: view.key,
                fold: f,
                refit_ssr,
                refit_n,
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
            |v: &&StudyView| splitmix64(opts.seed ^ ((s as u64) << 32) ^ v.key as u64) & 1 == 0;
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
        cameras: (0..n_cam)
            .map(|c| {
                let k = &full.cameras[c].intrinsics;
                CameraEstimate {
                    value: [k.fx, k.fy, k.cx, k.cy],
                    sigma: ["fx", "fy", "cx", "cy"].map(|name| full.sigma(c, name)),
                }
            })
            .collect(),
        detection_ms: data.detection_ms,
        pixel_lock: PixelLock::of(
            data.views
                .iter()
                .flat_map(|v| v.cameras.iter().flatten())
                .flat_map(|obs| obs.points_2d.iter()),
        ),
        square_px_median: median(&mut squares),
        blur_px_median: median(&mut blurs),
        in_sample_rms_px: in_sample.rms(),
        noise_sigma_px,
        refit_rms_px: pose_acc.rms(),
        refit_median_px: pose_acc.median(),
        refit_n: pose_acc.errs.len(),
        rig_refit_rms_px: rig_acc.rms(),
        heldout_robot_rms_px: robot_acc.rms(),
        heldout_robot_median_px: robot_acc.median(),
        epipolar_rms_px: epi.rms(),
        epipolar_mean_px: epi.mean(),
        board_length_rms_pct: lengths.rms(),
        board_length_mean_pct: lengths.mean(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_without_pairs_round_trips_through_json() {
        let e = VariantEval {
            split: SplitSpread {
                intrinsics: vec![[f64::NAN; 5]],
                extrinsics: vec![[1.0, f64::NAN]],
                ..SplitSpread::default()
            },
            ..VariantEval::default()
        };
        let text = serde_json::to_string(&e).unwrap();
        assert!(text.contains("[null,null,null,null,null]"), "{text}");
        let back: VariantEval = serde_json::from_str(&text).unwrap();
        assert!(back.split.intrinsics[0].iter().all(|x| x.is_nan()));
        assert_eq!(back.split.extrinsics[0][0], 1.0);
        assert!(back.split.extrinsics[0][1].is_nan());
    }
}
