//! Planar intrinsics optimization using the backend-agnostic IR.
//!
//! One builder serves every camera model: the camera's spec
//! ([`CameraParams::spec`]) selects the parameter blocks, and a
//! [`CameraFix`] names the parameters held fixed. Each observation
//! contributes a residual block with two residuals (u, v), so a robust loss
//! acts per point rather than per view.

use std::collections::{HashMap, HashSet};

use crate::Error;
use crate::backend::{self, BackendSolveOptions, SolveReport};
use crate::ir::ReprojSqrtInfo;
use crate::ir::{
    CameraModelSpec, FactorKind, FixedMask, ManifoldKind, ParamId, ProblemIR, ReprojChain,
    ResidualBlock, RobustLoss, SensorKind,
};
use crate::params::blur_shift::{
    BLUR_SHIFT_BLOCK, add_blur_shift_block, check_blur_shift_views, coupling, solved_blur_shift,
};
pub use crate::params::camera::CameraBounds;
use crate::params::camera::{CameraBlockInput, add_camera_blocks, camera_spec, unpack_camera};
use crate::params::cover::add_cover_block;
use crate::params::pose_se3::{iso3_to_se3_dvec, se3_dvec_to_iso3};
use crate::uncertainty;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    BlurShift, BrownConrady5, CameraFix, CameraModel, CameraParams, CorrespondenceView,
    FixedParams, FxFyCxCy, Iso3, ParameterCovariance, PinholeCamera, PlanarDataset, Real,
    TargetCover, Uncertainty, View, blur_shifted_view, compute_mean_reproj_error,
    make_pinhole_camera, mean_finite_reproj_error, pinhole_camera_params,
};

/// Optimization result for planar intrinsics.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct PlanarIntrinsicsParams {
    /// Refined camera model (model-agnostic serializable parameters).
    pub camera: CameraParams,
    /// Refined per-view target poses (`cam_se3_target`).
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub cam_se3_target: Vec<Iso3>,
    /// The transparent cover the target is seen through, if any. A planar
    /// solve holds it fixed: one camera's per-view poses absorb almost all
    /// of the refraction, so its thickness is not observable here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// The camera's blur shift, if its feature centres are modelled as
    /// moving with their blur: estimated when the solve options say so,
    /// held otherwise. Every feature then needs a blur.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shift: Option<BlurShift>,
}

impl PlanarIntrinsicsParams {
    /// Construct parameter pack from model-agnostic [`CameraParams`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if `cam_se3_target` is empty.
    pub fn new(camera: CameraParams, cam_se3_target: Vec<Iso3>) -> Result<Self, Error> {
        if cam_se3_target.is_empty() {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        Ok(Self {
            camera,
            cam_se3_target,
            target_cover: None,
            blur_shift: None,
        })
    }

    /// These parameters with the camera's feature centres shifted by
    /// `shift` per pixel of blur (`None`: no shift).
    pub fn with_blur_shift(mut self, shift: Option<BlurShift>) -> Self {
        self.blur_shift = shift;
        self
    }

    /// These parameters with the target seen through `cover` (`None`: an
    /// uncovered target).
    pub fn with_target_cover(mut self, cover: Option<TargetCover>) -> Self {
        self.target_cover = cover;
        self
    }

    /// Construct from a concrete [`PinholeCamera`] (Brown-Conrady, untilted)
    /// and poses — the camera the linear initialization returns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if `cam_se3_target` is empty.
    pub fn from_pinhole(camera: PinholeCamera, cam_se3_target: Vec<Iso3>) -> Result<Self, Error> {
        Self::new(pinhole_camera_params(&camera), cam_se3_target)
    }

    /// Build the runtime [`CameraModel`] for residual computation.
    ///
    /// # Errors
    ///
    /// Returns [`vision_calibration_core::Error::Singular`] if a stored
    /// homography sensor is not invertible. The planar solve writes an
    /// identity or Scheimpflug sensor, so this is reachable only via a
    /// hand-edited or corrupted export.
    pub fn build_camera(&self) -> Result<CameraModel, vision_calibration_core::Error> {
        self.camera.build()
    }

    /// Create from individual components (Brown-Conrady).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if `poses` is empty.
    pub fn new_from_components(
        intrinsics: FxFyCxCy<Real>,
        distortion: BrownConrady5<Real>,
        poses: Vec<Iso3>,
    ) -> Result<Self, Error> {
        Self::from_pinhole(make_pinhole_camera(intrinsics, distortion), poses)
    }

    /// Create with zero distortion (pinhole model only).
    pub fn from_intrinsics(
        intrinsics: FxFyCxCy<Real>,
        cam_se3_target: Vec<Iso3>,
    ) -> Result<Self, Error> {
        Self::from_pinhole(
            make_pinhole_camera(intrinsics, BrownConrady5::default()),
            cam_se3_target,
        )
    }
}

/// Output of planar intrinsics optimization.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PlanarIntrinsicsEstimate {
    /// Refined camera and poses.
    pub params: PlanarIntrinsicsParams,
    /// Backend solve report.
    pub report: SolveReport,
    /// Mean reprojection error in pixels.
    pub mean_reproj_error: f64,
    /// Covariance of the estimated camera parameters and poses.
    #[serde(default)]
    pub uncertainty: Uncertainty,
    /// When the solve stopped on its iteration budget (`uncertainty` then
    /// unavailable, not converged): the first-order covariance at its last
    /// iterate, a diagnostic of which parameters the data separates there.
    /// Not an uncertainty: the iterate is not a minimum. `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_iterate_covariance: Option<ParameterCovariance>,
}
impl PlanarIntrinsicsEstimate {
    /// A [`PlanarIntrinsicsEstimate`] with the given fields.
    pub fn new(
        params: PlanarIntrinsicsParams,
        report: SolveReport,
        mean_reproj_error: f64,
        uncertainty: Uncertainty,
    ) -> Self {
        Self {
            params,
            report,
            mean_reproj_error,
            uncertainty,
            last_iterate_covariance: None,
        }
    }
}

/// Solve options for planar intrinsics, for any camera model.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlanarIntrinsicsSolveOptions {
    /// Robust loss applied per observation.
    pub robust_loss: RobustLoss,
    /// Camera parameters held fixed, named per slot and resolved against the
    /// initial camera's model. The default holds the model's defaults (`k3`
    /// for Brown-Conrady; everything but the low-order radial terms under a
    /// Scheimpflug sensor).
    pub fix: CameraFix,
    /// Indices of poses to keep fixed.
    pub fix_poses: Vec<usize>,
    /// Optional box bounds on intrinsics and tilt. `None` ⇒ unbounded.
    #[serde(default)]
    pub bounds: Option<CameraBounds>,
    /// Estimate the initial parameters' blur shift (otherwise it is held).
    /// Requires a blur shift, a blur on every feature and blur widths that
    /// vary by at least [`vision_calibration_core::MIN_BLUR_SPREAD`] of
    /// their mean.
    #[serde(default)]
    pub estimate_blur_shift: bool,
}

/// IR options of one planar solve, with the fix lists already resolved.
#[derive(Debug, Clone)]
pub(crate) struct PlanarIrOptions<'a> {
    pub robust_loss: RobustLoss,
    pub fixed: &'a FixedParams,
    pub fix_poses: &'a [usize],
    pub bounds: Option<&'a CameraBounds>,
    /// The cover the target is seen through, held fixed.
    pub cover: Option<&'a TargetCover>,
    /// The camera's blur shift and whether it is estimated.
    pub blur_shift: Option<(&'a BlurShift, bool)>,
}

/// Build the backend-agnostic IR and initial values for a planar solve of
/// `camera` (any camera model) and one pose per view.
///
/// Blocks are the camera's (`cam`, then `proj`, `dist` and `sensor` for the
/// kinds that have parameters), `pose/{i}`, and with a cover its fixed
/// thickness `cover`, in that order; the covariance labels rely on these
/// names.
pub(crate) fn build_planar_reprojection_ir(
    dataset: &PlanarDataset,
    camera: &CameraParams,
    poses: &[Iso3],
    opts: &PlanarIrOptions<'_>,
) -> Result<(ProblemIR, HashMap<String, DVector<f64>>), Error> {
    let model = camera_spec(camera)?;
    if dataset.num_views() != poses.len() {
        return Err(Error::invalid_input(format!(
            "pose count ({}) must match number of views ({})",
            poses.len(),
            dataset.num_views()
        )));
    }
    if let Some(&bad) = opts.fix_poses.iter().find(|&&i| i >= dataset.num_views()) {
        return Err(Error::invalid_input(format!(
            "fixed pose index {} out of range ({} views)",
            bad,
            dataset.num_views()
        )));
    }

    let mut ir = ProblemIR::new();
    let mut initial_map: HashMap<String, DVector<f64>> = HashMap::new();
    let fixed_pose_set: HashSet<usize> = opts.fix_poses.iter().copied().collect();

    let camera_blocks = add_camera_blocks(
        &mut ir,
        &mut initial_map,
        &[CameraBlockInput {
            params: camera,
            fixed: opts.fixed,
            bounds: opts.bounds,
        }],
        false,
    )?
    .remove(0);

    let mut pose_ids = Vec::with_capacity(poses.len());
    for (view_idx, pose) in poses.iter().enumerate() {
        let fixed = if fixed_pose_set.contains(&view_idx) {
            FixedMask::all_fixed(7)
        } else {
            FixedMask::all_free()
        };
        let pose_key = format!("pose/{view_idx}");
        let pose_id = ir.add_param_block(&pose_key, 7, ManifoldKind::SE3, fixed, None);
        initial_map.insert(pose_key, iso3_to_se3_dvec(pose));
        pose_ids.push(pose_id);
    }

    let cover = opts
        .cover
        .map(|cover| add_cover_block(&mut ir, &mut initial_map, cover, false));
    let shift_id = match opts.blur_shift {
        Some((shift, estimate)) => {
            check_blur_shift_views(dataset.views.iter().map(|v| &v.obs), estimate, "camera")?;
            Some(add_blur_shift_block(
                &mut ir,
                &mut initial_map,
                BLUR_SHIFT_BLOCK,
                shift,
                estimate,
            ))
        }
        None => None,
    };

    for (view_idx, view) in dataset.views.iter().enumerate() {
        let pose_id = pose_ids[view_idx];
        for (point_idx, (pw, uv)) in view
            .obs
            .points_3d
            .iter()
            .zip(view.obs.points_2d.iter())
            .enumerate()
        {
            let factor = FactorKind::ReprojPoint {
                model,
                chain: ReprojChain::SinglePose,
                pw: [pw.x, pw.y, pw.z],
                uv: [uv.x, uv.y],
                sqrt_info: ReprojSqrtInfo::for_point(&view.obs, point_idx),
                cover: cover.map(|(_, refraction)| refraction),
                blur: shift_id.map(|_| coupling(&view.obs, point_idx)),
            };
            let chain: Vec<ParamId> = shift_id
                .into_iter()
                .chain([pose_id])
                .chain(cover.map(|(id, _)| id))
                .collect();
            let params = camera_blocks.with(&chain);
            ir.add_residual_block(ResidualBlock {
                params,
                loss: opts.robust_loss,
                factor,
                residual_dim: 2,
            });
        }
    }

    ir.validate()?;
    Ok((ir, initial_map))
}

/// Build the IR of [`optimize_planar_intrinsics`] (for tests that inspect it).
#[cfg(test)]
pub(crate) fn build_planar_intrinsics_ir(
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    opts: &PlanarIntrinsicsSolveOptions,
) -> Result<(ProblemIR, HashMap<String, DVector<f64>>), Error> {
    let fixed = opts.fix.resolve(camera_spec(&initial.camera)?)?;
    build_planar_reprojection_ir(
        dataset,
        &initial.camera,
        &initial.cam_se3_target,
        &PlanarIrOptions {
            robust_loss: opts.robust_loss,
            fixed: &fixed,
            fix_poses: &opts.fix_poses,
            bounds: opts.bounds.as_ref(),
            cover: initial.target_cover.as_ref(),
            blur_shift: blur_shift_opts(initial, opts)?,
        },
    )
}

/// Optimize planar intrinsics, distortion, sensor and per-view poses with
/// the backend `backend_opts` selects.
///
/// The camera model is the one `initial.camera` holds: any distortion, and
/// an identity or Scheimpflug sensor. `opts.fix` is resolved against it.
///
/// # Errors
///
/// - [`Error::InvalidInput`] when the camera has a general homography
///   sensor, a fix list names a parameter the model does not have, tilt
///   bounds are given for a non-Scheimpflug sensor, or poses and views do
///   not match.
/// - Any IR construction or solver backend failure.
pub fn optimize_planar_intrinsics(
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    opts: PlanarIntrinsicsSolveOptions,
    backend_opts: BackendSolveOptions,
) -> Result<PlanarIntrinsicsEstimate, Error> {
    Ok(
        optimize_planar_intrinsics_deferred(dataset, initial, opts, backend_opts)?
            .with_uncertainty(),
    )
}

/// [`optimize_planar_intrinsics`] leaving the covariance to
/// [`DeferredPlanarEstimate::with_uncertainty`], for a solve that may be
/// discarded or whose covariance nothing reads. It fails exactly where
/// [`optimize_planar_intrinsics`] does.
#[doc(hidden)]
pub fn optimize_planar_intrinsics_deferred(
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    opts: PlanarIntrinsicsSolveOptions,
    backend_opts: BackendSolveOptions,
) -> Result<DeferredPlanarEstimate, Error> {
    solve_planar(dataset, initial, opts, backend_opts, true)
}

/// Intermediate warm-start variant of [`optimize_planar_intrinsics`] that skips
/// covariance estimation and the check that the problem is differentiable at
/// the solution.
#[doc(hidden)]
pub fn optimize_planar_intrinsics_warm_start(
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    opts: PlanarIntrinsicsSolveOptions,
    backend_opts: BackendSolveOptions,
) -> Result<PlanarIntrinsicsEstimate, Error> {
    Ok(solve_planar(dataset, initial, opts, backend_opts, false)?.without_uncertainty())
}

/// A finished planar solve whose covariance is computed only when asked for.
#[doc(hidden)]
pub struct DeferredPlanarEstimate {
    ir: ProblemIR,
    solution: backend::DeferredSolution,
    spec: CameraModelSpec,
    params: PlanarIntrinsicsParams,
    mean_reproj_error: f64,
}

impl DeferredPlanarEstimate {
    /// The solver's report.
    pub fn report(&self) -> &SolveReport {
        &self.solution.solve_report
    }

    /// The solved camera and poses.
    pub fn params(&self) -> &PlanarIntrinsicsParams {
        &self.params
    }

    /// The estimate with its covariance.
    pub fn with_uncertainty(self) -> PlanarIntrinsicsEstimate {
        let Self {
            ir,
            solution,
            spec,
            params,
            mean_reproj_error,
        } = self;
        let solution = solution.finish(&ir, true);
        let labels: Vec<_> = ir
            .params
            .iter()
            .map(|block| uncertainty::planar_block_labels(block, spec))
            .collect();
        PlanarIntrinsicsEstimate {
            last_iterate_covariance: uncertainty::labelled_last_iterate(&ir, &solution, &labels),
            uncertainty: uncertainty::labelled(
                &ir,
                &solution.uncertainty,
                &solution.noise,
                &labels,
            ),
            params,
            report: solution.solve_report,
            mean_reproj_error,
        }
    }

    /// The estimate without its covariance (unavailable, not computed).
    pub fn without_uncertainty(self) -> PlanarIntrinsicsEstimate {
        Self {
            solution: self.solution.without_covariance(),
            ..self
        }
        .with_uncertainty()
    }
}

/// The planar solve, its covariance deferred; without `linearize` it has
/// none, and the solution is not checked to be differentiable.
fn solve_planar(
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    opts: PlanarIntrinsicsSolveOptions,
    backend_opts: BackendSolveOptions,
    linearize: bool,
) -> Result<DeferredPlanarEstimate, Error> {
    let spec = camera_spec(&initial.camera)?;
    let fixed = opts.fix.resolve(spec)?;
    let (ir, initial_map) = build_planar_reprojection_ir(
        dataset,
        &initial.camera,
        &initial.cam_se3_target,
        &PlanarIrOptions {
            robust_loss: opts.robust_loss,
            fixed: &fixed,
            fix_poses: &opts.fix_poses,
            bounds: opts.bounds.as_ref(),
            cover: initial.target_cover.as_ref(),
            blur_shift: blur_shift_opts(initial, &opts)?,
        },
    )?;
    let solution = backend::solve_deferred(&ir, &initial_map, &backend_opts, linearize)?;

    let camera = unpack_camera(&solution.params, spec, None)?;
    let mut poses = Vec::with_capacity(dataset.num_views());
    for i in 0..dataset.num_views() {
        let name = format!("pose/{i}");
        let block = solution
            .params
            .get(&name)
            .ok_or_else(|| Error::numerical(format!("missing {name} solution block")))?;
        poses.push(se3_dvec_to_iso3(block.as_view())?);
    }

    let blur_shift = match initial.blur_shift {
        Some(_) => Some(solved_blur_shift(&solution.params, BLUR_SHIFT_BLOCK)?),
        None => None,
    };
    // The errors below are of the observations against the prediction, the
    // projection plus the blur shift.
    let shifted;
    let scored = match &blur_shift {
        Some(shift) => {
            shifted = shifted_dataset(dataset, shift)?;
            &shifted
        }
        None => dataset,
    };

    // The sensor is identity or Scheimpflug (compiled from its tilt angles),
    // both invertible by construction; only a general homography can fail.
    let camera_model = camera
        .build()
        .expect("identity and Scheimpflug sensors are invertible");
    // A tilted sensor is solved as a multi-start whose stages rank
    // candidates by the mean of the finite errors.
    let mean_reproj_error = if spec.sensor == SensorKind::Identity {
        compute_mean_reproj_error(
            &camera_model,
            posed_views(scored, &poses),
            initial.target_cover.as_ref(),
        )?
    } else {
        mean_finite_reproj_error(
            &camera_model,
            posed_views(scored, &poses),
            initial.target_cover.as_ref(),
        )
        .unwrap_or(f64::INFINITY)
    };
    // The ranking above scores a candidate whose points all fail to project
    // as infinitely bad; a result is not allowed to be that candidate.
    if !mean_reproj_error.is_finite() {
        return Err(Error::numerical(
            "no observation projects through the solved camera, so the solution \
             has no reprojection error",
        ));
    }

    Ok(DeferredPlanarEstimate {
        ir,
        solution,
        spec,
        params: PlanarIntrinsicsParams::new(camera, poses)?
            .with_target_cover(initial.target_cover)
            .with_blur_shift(blur_shift),
        mean_reproj_error,
    })
}

/// The blur shift of a planar solve and whether it is estimated.
///
/// # Errors
///
/// [`Error::InvalidInput`] when the options estimate a shift the initial
/// parameters do not have.
fn blur_shift_opts<'a>(
    initial: &'a PlanarIntrinsicsParams,
    opts: &PlanarIntrinsicsSolveOptions,
) -> Result<Option<(&'a BlurShift, bool)>, Error> {
    match (&initial.blur_shift, opts.estimate_blur_shift) {
        (Some(shift), estimate) => Ok(Some((shift, estimate))),
        (None, true) => Err(Error::invalid_input(
            "estimating a blur shift needs one in the initial parameters",
        )),
        (None, false) => Ok(None),
    }
}

/// `dataset` with each observation moved by `−σ·c`: its residuals against
/// a projection are the residuals against the projection plus the shift.
pub(crate) fn shifted_dataset(
    dataset: &PlanarDataset,
    shift: &BlurShift,
) -> Result<PlanarDataset, Error> {
    let views = dataset
        .views
        .iter()
        .map(|view| View::new(blur_shifted_view(&view.obs, shift), view.meta.clone()))
        .collect();
    Ok(PlanarDataset::new(views)?)
}

/// The posed views of `dataset`, each with its solved `cam_se3_target`.
fn posed_views<'a>(
    dataset: &'a PlanarDataset,
    poses: &'a [Iso3],
) -> impl Iterator<Item = (&'a CorrespondenceView, Iso3)> {
    dataset
        .views
        .iter()
        .zip(poses.iter())
        .map(|(view, pose)| (&view.obs, *pose))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DistortionKind, SensorKind};
    use crate::ir::{FactorKind, FixedMask, ManifoldKind, ProblemIR, ResidualBlock};
    use crate::params::intrinsics::INTRINSICS_DIM;

    #[test]
    fn ir_validation_catches_missing_param() {
        let mut ir = ProblemIR::new();
        let cam_id = ir.add_param_block(
            "cam",
            INTRINSICS_DIM,
            ManifoldKind::Euclidean,
            FixedMask::all_free(),
            None,
        );
        let residual = ResidualBlock {
            params: vec![cam_id, crate::ir::ParamId(42)],
            loss: RobustLoss::None,
            factor: FactorKind::ReprojPoint {
                model: crate::ir::CameraModelSpec::pinhole(
                    DistortionKind::None,
                    SensorKind::Identity,
                ),
                chain: crate::ir::ReprojChain::SinglePose,
                pw: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                sqrt_info: ReprojSqrtInfo::IDENTITY,
                cover: None,
                blur: None,
            },
            residual_dim: 2,
        };
        ir.add_residual_block(residual);

        let err = ir.validate().unwrap_err().to_string();
        assert!(
            err.contains("references missing param"),
            "unexpected validation error: {}",
            err
        );
    }
}
