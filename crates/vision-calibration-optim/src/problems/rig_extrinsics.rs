//! Multi-camera rig extrinsics calibration.
//!
//! Optimizes per-camera camera parameters, per-camera extrinsics (`T_R_C`,
//! camera-to-rig) and per-view rig poses (`T_R_T`, target-to-rig). Each
//! camera has its own model ([`CameraParams::spec`]): any distortion kind and
//! an identity or Scheimpflug sensor, so one rig can mix lenses.

use crate::Error;
use crate::backend::{self, BackendSolveOptions, SolveReport};
use crate::ir::ReprojSqrtInfo;
use crate::ir::{FactorKind, FixedMask, ManifoldKind, ProblemIR, ReprojChain, ResidualBlock};
use crate::ir::{ParamId, RobustLoss};
use crate::params::blur_shift::{
    add_rig_blur_shift_blocks, coupling, shifted_rig_dataset, solved_rig_blur_shifts,
};
use crate::params::camera::{CameraBlockInput, add_camera_blocks, camera_spec, unpack_camera};
use crate::params::cover::{add_cover_block, solved_cover};
use crate::params::pose_se3::{iso3_to_se3_dvec, se3_dvec_to_iso3};
use crate::uncertainty::{self, RigLabelling};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use vision_calibration_core::{
    BlurShift, CameraFix, CameraModel, CameraModelSpec, CameraParams, FixedParams, Iso3, NoMeta,
    Pt3, RigDataset, TargetCover, Uncertainty,
};

/// Dataset type for rig extrinsics optimization.
pub type RigExtrinsicsDataset = RigDataset<NoMeta>;

/// Result of rig extrinsics optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigExtrinsicsParams {
    /// Per-camera calibrated parameters, each in its own model.
    pub cameras: Vec<CameraParams>,
    /// Each camera's extrinsics, `cam_se3_rig` (rig frame → camera frame).
    pub cam_se3_rig: Vec<Iso3>,
    /// Per-view target poses in the rig frame (`rig_se3_target`, `T_R_T`).
    pub rig_se3_target: Vec<Iso3>,
    /// The transparent cover the target is seen through, if any; its
    /// thickness is estimated when the solve options say so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Each camera's blur shift, one per camera, if feature centres are
    /// modelled as moving with their blur: estimated when the solve options
    /// say so, held otherwise. Every feature then needs a blur.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shifts: Option<Vec<BlurShift>>,
}
impl RigExtrinsicsParams {
    /// A [`RigExtrinsicsParams`] with the given fields.
    pub fn new(
        cameras: Vec<CameraParams>,
        cam_se3_rig: Vec<Iso3>,
        rig_se3_target: Vec<Iso3>,
    ) -> Self {
        Self {
            cameras,
            cam_se3_rig,
            rig_se3_target,
            target_cover: None,
            blur_shifts: None,
        }
    }

    /// These parameters with each camera's feature centres shifted by its
    /// shift per pixel of blur, `shifts` one per camera (`None`: no shift).
    pub fn with_blur_shifts(mut self, shifts: Option<Vec<BlurShift>>) -> Self {
        self.blur_shifts = shifts;
        self
    }

    /// These parameters with the target seen through `cover` (`None`: an
    /// uncovered target).
    pub fn with_target_cover(mut self, cover: Option<TargetCover>) -> Self {
        self.target_cover = cover;
        self
    }
}

/// Output of rig extrinsics optimization.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigExtrinsicsEstimate {
    /// Refined rig extrinsics parameters.
    pub params: RigExtrinsicsParams,
    /// Covariance of the estimated parameters at the solution.
    #[serde(default)]
    pub uncertainty: Uncertainty,
    /// Backend solve report.
    pub report: SolveReport,
    /// Mean reprojection error in pixels (computed post-optimization).
    pub mean_reproj_error: f64,
    /// Per-camera reprojection errors in pixels.
    pub per_cam_reproj_errors: Vec<f64>,
}
impl RigExtrinsicsEstimate {
    /// A [`RigExtrinsicsEstimate`] with the given fields.
    pub fn new(
        params: RigExtrinsicsParams,
        uncertainty: Uncertainty,
        report: SolveReport,
        mean_reproj_error: f64,
        per_cam_reproj_errors: Vec<f64>,
    ) -> Self {
        Self {
            params,
            uncertainty,
            report,
            mean_reproj_error,
            per_cam_reproj_errors,
        }
    }
}

/// Solve options for rig extrinsics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RigExtrinsicsSolveOptions {
    /// Robust loss applied per observation.
    pub robust_loss: RobustLoss,
    /// Camera parameters held fixed, one entry per camera, each resolved
    /// against that camera's model. Empty holds every camera's model
    /// defaults (`k3` for Brown-Conrady; everything but the low-order radial
    /// terms under a Scheimpflug sensor).
    pub fix: Vec<CameraFix>,
    /// Per-camera extrinsics masking (fix camera-to-rig transform).
    pub fix_extrinsics: Vec<bool>,
    /// View indices to fix (e.g., first view for gauge freedom).
    pub fix_rig_poses: Vec<usize>,
    /// Estimate the thickness of the initial parameters' target cover
    /// (otherwise it is held). Requires a cover and a view that two cameras
    /// see.
    #[serde(default)]
    pub estimate_cover_thickness: bool,
    /// Estimate each camera's blur shift of the initial parameters
    /// (otherwise they are held). Requires blur shifts, a blur on every
    /// feature and, per camera, blur widths that vary by at least
    /// [`vision_calibration_core::MIN_BLUR_SPREAD`] of their mean.
    #[serde(default)]
    pub estimate_blur_shift: bool,
}

/// The blur-shift blocks of a rig problem: one per camera, or none.
///
/// # Errors
///
/// [`Error::InvalidInput`] when the shift is estimated without initial
/// shifts, or [`add_rig_blur_shift_blocks`] refuses them.
pub(crate) fn rig_blur_shift_blocks<M>(
    ir: &mut ProblemIR,
    initial_map: &mut HashMap<String, DVector<f64>>,
    dataset: &RigDataset<M>,
    shifts: Option<&[BlurShift]>,
    estimate: bool,
) -> Result<Option<Vec<ParamId>>, Error> {
    match shifts {
        Some(shifts) => {
            add_rig_blur_shift_blocks(ir, initial_map, dataset, shifts, estimate).map(Some)
        }
        None if estimate => Err(Error::invalid_input(
            "estimating blur shifts needs them in the initial parameters",
        )),
        None => Ok(None),
    }
}

/// Checks that a cover's thickness can be estimated: there is a cover, and
/// some view is seen by two cameras (with one camera per view, each view's
/// pose absorbs almost all of the refraction and the thickness is not
/// observable).
pub(crate) fn check_cover_estimable(
    cover: Option<&TargetCover>,
    cameras_per_view: impl IntoIterator<Item = usize>,
) -> Result<(), Error> {
    if cover.is_none() {
        return Err(Error::invalid_input(
            "estimating a target cover's thickness needs a cover in the initial parameters",
        ));
    }
    if !cameras_per_view.into_iter().any(|n| n >= 2) {
        return Err(Error::invalid_input(
            "a target cover's thickness is observable only when two or more cameras see the \
             target in one view; with one camera per view, give the thickness instead",
        ));
    }
    Ok(())
}

/// Each camera's model and resolved fixed parameters: `fix` holds one entry
/// per camera, or none for the model defaults.
pub(crate) fn resolve_camera_fix(
    cameras: &[CameraParams],
    fix: &[CameraFix],
) -> Result<(Vec<CameraModelSpec>, Vec<FixedParams>), Error> {
    if !fix.is_empty() && fix.len() != cameras.len() {
        return Err(Error::invalid_input(format!(
            "fix has {} entries; expected none or one per camera ({})",
            fix.len(),
            cameras.len()
        )));
    }
    let specs = cameras
        .iter()
        .map(camera_spec)
        .collect::<Result<Vec<_>, _>>()?;
    let default = CameraFix::default();
    let fixed = specs
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            fix.get(i)
                .unwrap_or(&default)
                .resolve(*spec)
                .map_err(|e| Error::invalid_input(format!("camera {i}: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((specs, fixed))
}

/// The runtime models of rig cameras.
pub(crate) fn camera_models(cameras: &[CameraParams]) -> Result<Vec<CameraModel>, Error> {
    cameras
        .iter()
        .map(|c| {
            c.build()
                .map_err(|e| Error::invalid_input(format!("camera model: {e}")))
        })
        .collect()
}

/// Per-camera reprojection sums, for the mean errors a rig solve reports.
#[derive(Debug, Clone)]
pub(crate) struct ReprojectionSums {
    sums: Vec<f64>,
    counts: Vec<usize>,
}

impl ReprojectionSums {
    pub(crate) fn new(num_cameras: usize) -> Self {
        Self {
            sums: vec![0.0; num_cameras],
            counts: vec![0; num_cameras],
        }
    }

    /// Add camera `cam`'s error for one point; a point that does not project
    /// to a finite pixel is skipped.
    pub(crate) fn add(&mut self, cam: usize, error: Option<f64>) {
        if let Some(e) = error.filter(|e| e.is_finite()) {
            self.sums[cam] += e;
            self.counts[cam] += 1;
        }
    }

    /// The mean over all cameras and each camera's mean (zero for a camera
    /// without a valid point).
    pub(crate) fn means(&self) -> (f64, Vec<f64>) {
        let per_cam = self
            .sums
            .iter()
            .zip(&self.counts)
            .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 0.0 })
            .collect();
        let total: usize = self.counts.iter().sum();
        let mean = if total > 0 {
            self.sums.iter().sum::<f64>() / total as f64
        } else {
            0.0
        };
        (mean, per_cam)
    }
}

/// Build IR for rig extrinsics optimization.
fn build_rig_extrinsics_ir(
    dataset: &RigExtrinsicsDataset,
    initial: &RigExtrinsicsParams,
    fixed: &[FixedParams],
    opts: &RigExtrinsicsSolveOptions,
) -> Result<(ProblemIR, HashMap<String, DVector<f64>>), Error> {
    if initial.cameras.len() != dataset.num_cameras {
        return Err(Error::invalid_input(format!(
            "camera count {} != num_cameras {}",
            initial.cameras.len(),
            dataset.num_cameras
        )));
    }
    if initial.cam_se3_rig.len() != dataset.num_cameras {
        return Err(Error::invalid_input(format!(
            "cam_se3_rig count {} != num_cameras {}",
            initial.cam_se3_rig.len(),
            dataset.num_cameras
        )));
    }
    if initial.rig_se3_target.len() != dataset.num_views() {
        return Err(Error::invalid_input(format!(
            "rig_se3_target count {} != num_views {}",
            initial.rig_se3_target.len(),
            dataset.num_views()
        )));
    }
    if !opts.fix_extrinsics.is_empty() && opts.fix_extrinsics.len() != dataset.num_cameras {
        return Err(Error::invalid_input(format!(
            "fix_extrinsics len {} must be 0 or num_cameras {}",
            opts.fix_extrinsics.len(),
            dataset.num_cameras
        )));
    }
    if let Some(&bad) = opts
        .fix_rig_poses
        .iter()
        .find(|&&i| i >= dataset.num_views())
    {
        return Err(Error::invalid_input(format!(
            "fix_rig_poses index {bad} out of bounds for {} views",
            dataset.num_views()
        )));
    }

    if opts.estimate_cover_thickness {
        check_cover_estimable(
            initial.target_cover.as_ref(),
            dataset
                .views
                .iter()
                .map(|v| v.obs.cameras.iter().flatten().count()),
        )?;
    }

    let mut ir = ProblemIR::new();
    let mut initial_map = HashMap::new();

    // 1. Per-camera blocks, grouped by slot.
    let inputs: Vec<CameraBlockInput<'_>> = initial
        .cameras
        .iter()
        .zip(fixed)
        .map(|(params, fixed)| CameraBlockInput {
            params,
            fixed,
            bounds: None,
        })
        .collect();
    let camera_blocks = add_camera_blocks(&mut ir, &mut initial_map, &inputs, true)?;
    let models: Vec<CameraModelSpec> = initial
        .cameras
        .iter()
        .map(camera_spec)
        .collect::<Result<_, _>>()?;

    // 2. Per-camera extrinsics, held as `rig_se3_cam`.
    let mut extr_ids: Vec<ParamId> = Vec::new();
    for (cam_idx, cam_se3_rig) in initial.cam_se3_rig.iter().enumerate() {
        let fixed = if opts.fix_extrinsics.get(cam_idx).copied().unwrap_or(false) {
            FixedMask::all_fixed(7)
        } else {
            FixedMask::all_free()
        };
        let key = format!("extr/{}", cam_idx);
        let id = ir.add_param_block(&key, 7, ManifoldKind::SE3, fixed, None);
        extr_ids.push(id);
        initial_map.insert(key, iso3_to_se3_dvec(&cam_se3_rig.inverse()));
    }

    // 3. The target cover's thickness and the cameras' blur shifts, then
    // per-view rig poses + residuals.
    let cover = initial.target_cover.as_ref().map(|cover| {
        add_cover_block(
            &mut ir,
            &mut initial_map,
            cover,
            opts.estimate_cover_thickness,
        )
    });
    let shift_ids = rig_blur_shift_blocks(
        &mut ir,
        &mut initial_map,
        dataset,
        initial.blur_shifts.as_deref(),
        opts.estimate_blur_shift,
    )?;
    for (view_idx, view) in dataset.views.iter().enumerate() {
        let fixed = if opts.fix_rig_poses.contains(&view_idx) {
            FixedMask::all_fixed(7)
        } else {
            FixedMask::all_free()
        };
        let key = format!("rig_pose/{}", view_idx);
        let rig_pose_id = ir.add_param_block(&key, 7, ManifoldKind::SE3, fixed, None);
        initial_map.insert(key, iso3_to_se3_dvec(&initial.rig_se3_target[view_idx]));

        for (cam_idx, cam_obs) in view.obs.cameras.iter().enumerate() {
            let Some(obs) = cam_obs else { continue };
            let shift_id = shift_ids.as_ref().map(|ids| ids[cam_idx]);
            let chain: Vec<ParamId> = shift_id
                .into_iter()
                .chain([extr_ids[cam_idx], rig_pose_id])
                .chain(cover.map(|(id, _)| id))
                .collect();
            let params = camera_blocks[cam_idx].with(&chain);
            for (pt_idx, (pw, uv)) in obs.points_3d.iter().zip(&obs.points_2d).enumerate() {
                ir.add_residual_block(ResidualBlock {
                    params: params.clone(),
                    loss: opts.robust_loss,
                    factor: FactorKind::ReprojPoint {
                        model: models[cam_idx],
                        chain: ReprojChain::TwoSe3,
                        pw: [pw.x, pw.y, pw.z],
                        uv: [uv.x, uv.y],
                        sqrt_info: ReprojSqrtInfo::for_point(obs, pt_idx),
                        cover: cover.map(|(_, refraction)| refraction),
                        blur: shift_id.map(|_| coupling(obs, pt_idx)),
                    },
                    residual_dim: 2,
                });
            }
        }
    }

    ir.validate()?;
    Ok((ir, initial_map))
}

/// The pose a solution holds in block `name`.
pub(crate) fn solved_pose(
    solution: &HashMap<String, DVector<f64>>,
    name: &str,
) -> Result<Iso3, Error> {
    let block = solution
        .get(name)
        .ok_or_else(|| Error::numerical(format!("missing {name} solution block")))?;
    se3_dvec_to_iso3(block.as_view())
}

/// The camera-frame point a camera at `cam_se3_target` images for the
/// target point `p`: `p`, or where its ray leaves `cover`.
pub(crate) fn seen_in_camera(cam_se3_target: &Iso3, p: &Pt3, cover: Option<&TargetCover>) -> Pt3 {
    match cover {
        None => cam_se3_target.transform_point(p),
        Some(cover) => cam_se3_target.transform_point(&cover.exit_point_in_view(cam_se3_target, p)),
    }
}

/// Optimize rig extrinsics using specified backend.
///
/// Each camera keeps its own model, and `opts.fix` is resolved against it.
///
/// # Errors
///
/// - [`Error::InvalidInput`] when a camera has a general homography sensor,
///   `opts.fix` names a parameter a camera's model does not have or has the
///   wrong length, the parameter counts do not match the dataset, or the
///   cover's thickness is to be estimated without a cover or without a
///   view two cameras see.
/// - Any IR construction or solver backend failure.
pub fn optimize_rig_extrinsics(
    dataset: RigExtrinsicsDataset,
    initial: RigExtrinsicsParams,
    opts: RigExtrinsicsSolveOptions,
    backend_opts: BackendSolveOptions,
) -> Result<RigExtrinsicsEstimate, Error> {
    optimize_rig_extrinsics_with_cov(dataset, initial, opts, backend_opts, true)
}

/// Intermediate warm-start variant of [`optimize_rig_extrinsics`] that skips
/// covariance estimation.
#[doc(hidden)]
pub fn optimize_rig_extrinsics_warm_start(
    dataset: RigExtrinsicsDataset,
    initial: RigExtrinsicsParams,
    opts: RigExtrinsicsSolveOptions,
    backend_opts: BackendSolveOptions,
) -> Result<RigExtrinsicsEstimate, Error> {
    optimize_rig_extrinsics_with_cov(dataset, initial, opts, backend_opts, false)
}

fn optimize_rig_extrinsics_with_cov(
    dataset: RigExtrinsicsDataset,
    initial: RigExtrinsicsParams,
    opts: RigExtrinsicsSolveOptions,
    backend_opts: BackendSolveOptions,
    compute_covariance: bool,
) -> Result<RigExtrinsicsEstimate, Error> {
    let (specs, fixed) = resolve_camera_fix(&initial.cameras, &opts.fix)?;
    let (ir, initial_map) = build_rig_extrinsics_ir(&dataset, &initial, &fixed, &opts)?;
    let solution = if compute_covariance {
        backend::solve(&ir, &initial_map, &backend_opts)?
    } else {
        backend::solve_without_covariance(&ir, &initial_map, &backend_opts)?
    };

    let cameras = specs
        .iter()
        .enumerate()
        .map(|(i, spec)| unpack_camera(&solution.params, *spec, Some(i)))
        .collect::<Result<Vec<_>, Error>>()?;
    let cam_se3_rig = (0..dataset.num_cameras)
        .map(|i| solved_pose(&solution.params, &format!("extr/{i}")).map(|p| p.inverse()))
        .collect::<Result<Vec<_>, Error>>()?;
    let rig_se3_target = (0..dataset.num_views())
        .map(|i| solved_pose(&solution.params, &format!("rig_pose/{i}")))
        .collect::<Result<Vec<_>, Error>>()?;
    let target_cover = initial
        .target_cover
        .as_ref()
        .map(|cover| solved_cover(&solution.params, cover))
        .transpose()?;
    let blur_shifts = match initial.blur_shifts {
        Some(_) => Some(solved_rig_blur_shifts(
            &solution.params,
            dataset.num_cameras,
        )?),
        None => None,
    };
    // The errors are of the observations against the prediction, the
    // projection plus the blur shift.
    let scored = match &blur_shifts {
        Some(shifts) => shifted_rig_dataset(&dataset, shifts)?,
        None => dataset,
    };

    let (mean_reproj_error, per_cam_reproj_errors) = rig_reprojection_errors(
        &scored,
        &cameras,
        &cam_se3_rig,
        &rig_se3_target,
        target_cover.as_ref(),
    )?;

    let labels = RigLabelling {
        cameras: &specs,
        multi_camera: scored.num_cameras > 1,
        handeye_mode: None,
    }
    .labels(&ir, &solution);
    let uncertainty = uncertainty::labelled(&ir, &solution.uncertainty, &solution.noise, &labels);

    Ok(RigExtrinsicsEstimate {
        params: RigExtrinsicsParams {
            cameras,
            cam_se3_rig,
            rig_se3_target,
            target_cover,
            blur_shifts,
        },
        uncertainty,
        report: solution.solve_report,
        mean_reproj_error,
        per_cam_reproj_errors,
    })
}

/// Mean reprojection error over the rig and per camera, through
/// `cam_se3_rig · rig_se3_target`, each point seen through `cover` when
/// there is one; points that do not project to a finite pixel are skipped,
/// and a camera without a valid point reports zero.
fn rig_reprojection_errors(
    dataset: &RigExtrinsicsDataset,
    cameras: &[CameraParams],
    cam_se3_rig: &[Iso3],
    rig_se3_target: &[Iso3],
    cover: Option<&TargetCover>,
) -> Result<(f64, Vec<f64>), Error> {
    let models = camera_models(cameras)?;
    let mut sums = ReprojectionSums::new(dataset.num_cameras);
    for (view_idx, view) in dataset.views.iter().enumerate() {
        for (cam_idx, cam_obs) in view.obs.cameras.iter().enumerate() {
            let Some(obs) = cam_obs else { continue };
            let cam_se3_target = cam_se3_rig[cam_idx] * rig_se3_target[view_idx];
            for (p3d, p2d) in obs.points_3d.iter().zip(obs.points_2d.iter()) {
                let p_cam = seen_in_camera(&cam_se3_target, p3d, cover);
                let error = models[cam_idx]
                    .project_point(&p_cam)
                    .map(|projected| (projected - *p2d).norm());
                sums.add(cam_idx, error);
            }
        }
    }
    Ok(sums.means())
}
