//! Rig-level laserline calibration.
//!
//! Thin orchestrator around [`super::laserline_bundle::optimize_laserline`]
//! that runs per-camera single-device calibration with each camera (in its
//! own model) and the per-view target poses all frozen (they are expected to
//! come from an upstream rig + hand-eye calibration). The resulting per-camera
//! planes (in camera frame) are transformed into the rig frame via the
//! provided `rig_se3_cam` (`T_R_C`) transforms.
//!
//! The joint rig + hand-eye + plane bundle adjustment is
//! [`super::rig_handeye_laserline_bundle`].
//!
//! # Input shape
//!
//! The dataset is organized as a 2-D grid of `(view_idx, cam_idx)`:
//!
//! ```text
//! views[v].cameras[c]       -- Option<CorrespondenceView>  (3D-2D target pairs)
//! views[v].laser_pixels[c]  -- Option<Vec<Pt2>>            (laser-line pixel coords)
//! ```
//!
//! `None` in either slot means the camera produced no usable data for that
//! view (occluded, out-of-FOV, etc.).  An empty `Some(vec![])` is never
//! returned by the solvers but is accepted as input and treated the same as
//! `None` for residual purposes.  The outer `Vec` length must equal
//! `num_cameras` for every view; the constructor enforces this at creation
//! time.

use crate::Error;
use crate::backend::{BackendSolveOptions, SolveReport};
use crate::ir::HandeyeMode;
use crate::params::camera::camera_spec;
use crate::problems::laserline_bundle::{
    HeldParameter, LaserCameraModel, LaserResidualRecords, LaserlineDataset, LaserlineMeta,
    LaserlineParams, LaserlineResidualType, LaserlineSolveOptions, LaserlineStats, LaserlineView,
    PlaneSensitivity, compute_laserline_stats, laser_surface, optimize_laserline,
    plane_sensitivity,
};
use crate::uncertainty::{self, COVER_THICKNESS, handeye_pose_names, pose_labels};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use vision_calibration_core::{CalibratedRig, LaserPlane, se3_adjoint};
use vision_calibration_core::{
    CameraFix, CameraParams, CorrespondenceView, Iso3, ParameterCovariance, Pt2, TargetCover,
    Uncertainty, View,
};

/// Per-view observations for a rig-level laserline calibration.
///
/// Both `cameras` and `laser_pixels` are indexed by `cam_idx ∈ [0, num_cameras)`.
/// A slot is `None` when that camera had no usable data in this view (occlusion,
/// out-of-FOV, etc.).  An empty inner `Vec` is accepted but treated the same as
/// `None` by the solver.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigLaserlineView {
    /// Target correspondences per camera (`cam_idx` → `Option<CorrespondenceView>`).
    ///
    /// `None` means the camera did not see the calibration target in this view.
    /// The slice length must equal `RigLaserlineDataset::num_cameras`.
    pub cameras: Vec<Option<CorrespondenceView>>,
    /// Laser pixel observations per camera (`cam_idx` → `Option<Vec<Pt2>>`).
    ///
    /// `None` means the camera has no usable laser data for this view.
    /// The slice length must equal `RigLaserlineDataset::num_cameras`.
    #[cfg_attr(feature = "schemars", schemars(with = "Vec<Option<Vec<[f64; 2]>>>"))]
    pub laser_pixels: Vec<Option<Vec<Pt2>>>,
}

impl RigLaserlineView {
    /// One rig view from its per-camera target correspondences and laser
    /// pixels (one slot per camera in each, `None` where the camera saw
    /// none).
    pub fn new(
        cameras: Vec<Option<CorrespondenceView>>,
        laser_pixels: Vec<Option<Vec<Pt2>>>,
    ) -> Self {
        Self {
            cameras,
            laser_pixels,
        }
    }
}

/// Dataset for rig-level laserline calibration.
///
/// Each view contains one row of the `(view, camera)` observation grid.
/// Use [`RigLaserlineDataset::new`] to construct — it validates that every
/// view has exactly `num_cameras` slots in both `cameras` and `laser_pixels`.
///
/// # Missing-observation convention
///
/// * `Some(obs)` — camera contributed data; `obs` may still be empty (no
///   correspondences / pixels), in which case it contributes zero residuals.
/// * `None` — camera is absent for this view and is skipped entirely.
///
/// # Example
///
/// ```
/// # use vision_calibration_core::{CorrespondenceView, Pt2, Pt3};
/// # use vision_calibration_optim::{RigLaserlineDataset, RigLaserlineView};
/// # let board = || {
/// #     let target = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)];
/// #     CorrespondenceView::new(
/// #         target.iter().map(|&(x, y)| Pt3::new(x, y, 0.0)).collect(),
/// #         target.iter().map(|&(x, y)| Pt2::new(100.0 + 1e3 * x, 100.0 + 1e3 * y)).collect(),
/// #     )
/// #     .unwrap()
/// # };
/// // Two views, two cameras; camera 1 missed the target in view 0.
/// let views = vec![
///     RigLaserlineView::new(vec![Some(board()), None], vec![Some(vec![]), None]),
///     RigLaserlineView::new(
///         vec![Some(board()), Some(board())],
///         vec![Some(vec![]), Some(vec![])],
///     ),
/// ];
/// let dataset = RigLaserlineDataset::new(views, 2).unwrap();
/// assert_eq!(dataset.num_cameras, 2);
/// assert_eq!(dataset.num_views(), 2);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct RigLaserlineDataset {
    /// Per-view observation rows; length = number of views.
    ///
    /// Each `RigLaserlineView` contains two `Vec`s of length `num_cameras`,
    /// one for target correspondences and one for laser pixels.
    pub views: Vec<RigLaserlineView>,
    /// Number of cameras in the rig; governs the expected slot count per view.
    pub num_cameras: usize,
}

impl RigLaserlineDataset {
    /// Construct with consistency checks.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if any view's per-camera slice length
    /// does not match `num_cameras`, or if `views` is empty.
    pub fn new(views: Vec<RigLaserlineView>, num_cameras: usize) -> Result<Self, Error> {
        if views.is_empty() {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        for (i, v) in views.iter().enumerate() {
            if v.cameras.len() != num_cameras || v.laser_pixels.len() != num_cameras {
                return Err(Error::invalid_input(format!(
                    "view {i} has {}/{} camera slots, expected {num_cameras}",
                    v.cameras.len(),
                    v.laser_pixels.len()
                )));
            }
        }
        Ok(Self { views, num_cameras })
    }

    /// Number of views.
    pub fn num_views(&self) -> usize {
        self.views.len()
    }
}

/// Upstream calibration consumed by the rig laserline solver.
///
/// All of these parameters are held fixed during optimization (by design).
/// They typically come from a rig hand-eye calibration. Each camera is
/// evaluated in its own model: any distortion kind, and an identity or
/// Scheimpflug sensor.
#[derive(Debug, Clone)]
pub struct RigLaserlineUpstream {
    /// Per-camera camera parameters.
    pub cameras: Vec<CameraParams>,
    /// Per-camera extrinsics (camera-to-rig, `T_R_C`).
    pub rig_se3_cam: Vec<Iso3>,
    /// Per-view rig poses (`rig_se3_target`, `T_R_T`).
    pub rig_se3_target: Vec<Iso3>,
    /// The covariance of the parameters above, which enters the planes'
    /// as consider parameters; unavailable holds them exact. Its labels:
    /// each camera's parameters (`cam<i>.fx`, no prefix for one camera),
    /// `cam<i>.cam_se3_rig.rx … tz` (a right perturbation of `cam_se3_rig`)
    /// and each view's target pose `view<v>.rig_se3_target.rx … tz` among
    /// the shared parameters, or `rig_se3_target.rx … tz` in view `v`'s
    /// block (uncorrelated with the rest), and the cover's thickness
    /// `target.cover_thickness`. Parameters it does not list count as
    /// exact.
    pub uncertainty: Uncertainty,
    /// The transparent cover over the target the upstream calibration
    /// modelled, if any: its target poses are the pattern's under it, and
    /// the laser lines lie on its top surface or, with
    /// [`laser_apexes_cam`](Self::laser_apexes_cam), on the pattern under
    /// it.
    pub target_cover: Option<TargetCover>,
    /// Each camera's laser fan apex in that camera's frame, metres, for
    /// lines that scatter on the pattern under the cover
    /// ([`LaserlineParams::laser_apex`]); `None`: the lines scatter on the
    /// cover's top surface. Requires a cover and one apex per camera.
    pub laser_apexes_cam: Option<Vec<[f64; 3]>>,
}

/// Solve options for rig laserline calibration.
#[derive(Debug, Clone, Default)]
pub struct RigLaserlineSolveOptions {
    /// Per-camera laserline solver knobs (shared by all cameras).
    ///
    /// Its camera fix lists and fixed poses are overridden by this
    /// orchestrator so that the upstream calibration stays frozen.
    pub laserline: LaserlineSolveOptions,
    /// Laser residual type (propagated to the per-camera solver).
    pub laser_residual_type: LaserlineResidualType,
    /// Estimate the bend of each laser's sheet, camera `i`'s fan starting at
    /// `bend_apexes_cam[i]` in its frame, metres
    /// ([`LaserlineSolveOptions::bend_apex`], which this overrides); one apex
    /// per camera. `None`: planes.
    pub bend_apexes_cam: Option<Vec<[f64; 3]>>,
}

/// Compute per-pixel laser residual records for every laser observation in a
/// rig dataset, indexed view-major then by camera then by pixel.
///
/// Like [`super::laserline_bundle::compute_laserline_feature_residuals`] but
/// fans out across all cameras of a rig: each (view, cam_idx, pixel_idx)
/// triple becomes one record tagged with its triple, and each (view, cam_idx)
/// with laser pixels one projected line. None slots in
/// `dataset.views[v].laser_pixels[c]` produce neither.
///
/// `cam_se3_target_per_view_cam[v][c]` is the camera-frame target pose for
/// view `v`, camera `c`, derived by composing `cam_se3_rig[c] *
/// rig_se3_target[v]`. With a `target_cover` the lines lie on its top
/// surface, or with `laser_apexes_cam` (one apex per camera, in its frame)
/// on the pattern under it.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if the per-camera or per-view slice
/// lengths are inconsistent with the dataset shape, or a camera has a
/// general homography sensor.
pub fn compute_rig_laserline_feature_residuals(
    dataset: &RigLaserlineDataset,
    cameras: &[CameraParams],
    cam_se3_rig: &[Iso3],
    rig_se3_target: &[Iso3],
    laser_planes_cam: &[LaserPlane],
    target_cover: Option<&TargetCover>,
    laser_apexes_cam: Option<&[[f64; 3]]>,
) -> Result<LaserResidualRecords, Error> {
    let n = dataset.num_cameras;
    check_apexes(laser_apexes_cam, target_cover, n)?;
    if cameras.len() != n || cam_se3_rig.len() != n || laser_planes_cam.len() != n {
        return Err(Error::invalid_input(format!(
            "per-camera slice length mismatch (expected {n})"
        )));
    }
    if rig_se3_target.len() != dataset.num_views() {
        return Err(Error::invalid_input(format!(
            "rig_se3_target has {} entries, expected {}",
            rig_se3_target.len(),
            dataset.num_views()
        )));
    }

    let cameras = cameras
        .iter()
        .enumerate()
        .map(|(c, camera)| {
            LaserCameraModel::new(camera)
                .map_err(|e| Error::invalid_input(format!("camera {c}: {e}")))
        })
        .collect::<Result<Vec<_>, Error>>()?;

    let mut out = LaserResidualRecords::default();
    for (view_idx, view) in dataset.views.iter().enumerate() {
        for (cam_idx, camera) in cameras.iter().enumerate() {
            let Some(pixels) = view.laser_pixels.get(cam_idx).and_then(|p| p.as_ref()) else {
                continue;
            };
            camera.view_residuals(
                &laser_surface(
                    &(cam_se3_rig[cam_idx] * rig_se3_target[view_idx]),
                    target_cover,
                    laser_apexes_cam.map(|apexes| &apexes[cam_idx]),
                ),
                &laser_planes_cam[cam_idx],
                pixels,
                (view_idx, cam_idx),
                &mut out,
            );
        }
    }
    Ok(out)
}

/// Check a rig's laser apexes: with a cover, one finite apex per camera.
///
/// # Errors
///
/// [`Error::InvalidInput`] for apexes without a cover, a count other than
/// `num_cameras`, or a value that is not finite.
pub(crate) fn check_apexes(
    laser_apexes_cam: Option<&[[f64; 3]]>,
    target_cover: Option<&TargetCover>,
    num_cameras: usize,
) -> Result<(), Error> {
    let Some(apexes) = laser_apexes_cam else {
        return Ok(());
    };
    if target_cover.is_none() {
        return Err(Error::invalid_input(
            "laser apexes are given without a target cover: they describe lines that scatter \
             on the pattern under a cover",
        ));
    }
    if apexes.len() != num_cameras {
        return Err(Error::invalid_input(format!(
            "{} laser apexes for {num_cameras} cameras: lines on the pattern under a cover \
             need one per camera",
            apexes.len()
        )));
    }
    if let Some((c, apex)) = apexes
        .iter()
        .enumerate()
        .find(|(_, apex)| !apex.iter().all(|v| v.is_finite()))
    {
        return Err(Error::invalid_input(format!(
            "camera {c}: a laser's apex must be finite, got {apex:?}"
        )));
    }
    Ok(())
}

/// Result of rig-level laserline calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RigLaserlineEstimate {
    /// Per-camera laser plane expressed in rig frame.
    pub laser_planes_rig: Vec<LaserPlane>,
    /// Per-camera laser plane expressed in the camera's own frame.
    pub laser_planes_cam: Vec<LaserPlane>,
    /// Per-camera stats (mean reprojection + laser residual).
    pub per_cam_stats: Vec<LaserlineStats>,
    /// The report of each camera's plane solve; empty in a result written
    /// before the reports were recorded.
    #[serde(default)]
    pub per_cam_reports: Vec<SolveReport>,
    /// Covariance of the laser planes in their camera frames
    /// (`cam<i>.plane.nx … cam<i>.plane.d`). With an upstream covariance it
    /// carries the upstream's share (consider parameters) and lists the
    /// cameras' parameters and extrinsics, with their cross terms against
    /// the planes; without one it is conditional on the upstream
    /// calibration, and planes of different cameras are uncorrelated. Each
    /// camera's plane is solved on its own, so each camera has its own noise
    /// levels. A plane with an estimated bend also lists `cam<i>.plane.bend`,
    /// one with a shape `cam<i>.plane.shape3` to `cam<i>.plane.shape6`.
    #[serde(default)]
    pub uncertainty: Uncertainty,
}

/// Run per-camera laserline calibration and assemble rig-frame planes.
///
/// Every camera parameter and the per-view poses are always frozen: the
/// wrapper overrides `opts.laserline` to force this invariant so callers
/// cannot accidentally refine upstream parameters here. Use
/// [`super::laserline_bundle::optimize_laserline`] directly for single-
/// camera cases that need joint refinement.
///
/// `initial_planes_cam` supplies the starting normal/distance for each camera's
/// plane in that camera's own frame. Typical sources: a short per-camera
/// linear plane-fit, or a constant (e.g. `LaserPlane::new([0,0,1], -0.1)`).
///
/// # Errors
///
/// Returns [`Error`] if any per-camera optimization fails, if camera
/// observation or laser-pixel slices have inconsistent shapes with
/// `upstream`, or if intermediate stats computation fails.
pub fn optimize_rig_laserline(
    dataset: &RigLaserlineDataset,
    upstream: &RigLaserlineUpstream,
    initial_planes_cam: &[LaserPlane],
    opts: &RigLaserlineSolveOptions,
    backend_opts: &BackendSolveOptions,
) -> Result<RigLaserlineEstimate, Error> {
    if opts.laserline.fix_plane {
        return Err(Error::invalid_input(
            "optimize_rig_laserline solves for the per-camera laser planes, so fix_plane must be false",
        ));
    }
    let n = dataset.num_cameras;
    if upstream.cameras.len() != n
        || upstream.rig_se3_cam.len() != n
        || initial_planes_cam.len() != n
    {
        return Err(Error::invalid_input(format!(
            "upstream or initial_planes_cam length mismatch: cameras={n}, \
            upstream cameras={}, rig_se3_cam={}, planes={}",
            upstream.cameras.len(),
            upstream.rig_se3_cam.len(),
            initial_planes_cam.len(),
        )));
    }
    let frozen = upstream
        .cameras
        .iter()
        .enumerate()
        .map(|(c, camera)| {
            camera_spec(camera)
                .map(CameraFix::all)
                .map_err(|e| Error::invalid_input(format!("camera {c}: {e}")))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    check_apexes(
        upstream.laser_apexes_cam.as_deref(),
        upstream.target_cover.as_ref(),
        n,
    )?;
    if let Some(apexes) = &opts.bend_apexes_cam
        && apexes.len() != n
    {
        return Err(Error::invalid_input(format!(
            "{} laser apexes for {n} cameras: estimating the bend of the lasers' sheets needs \
             one per camera",
            apexes.len()
        )));
    }
    if upstream.rig_se3_target.len() != dataset.num_views() {
        return Err(Error::invalid_input(format!(
            "rig_se3_target has {} entries, expected {} (one per view)",
            upstream.rig_se3_target.len(),
            dataset.num_views()
        )));
    }

    let mut laser_planes_cam = Vec::with_capacity(n);
    let mut laser_planes_rig = Vec::with_capacity(n);
    let mut per_cam_stats = Vec::with_capacity(n);
    let mut per_cam_reports = Vec::with_capacity(n);
    let mut per_camera_uncertainty = Vec::with_capacity(n);
    let mut share = upstream
        .uncertainty
        .covariance()
        .map(|c| UpstreamShare::new(c, n));
    let mut planes_of = Vec::with_capacity(n);

    // Propagate the residual type; the camera fix and poses are forced per
    // camera below.
    let mut laser_opts = opts.laserline.clone();
    laser_opts.laser_residual_type = opts.laser_residual_type;

    for (cam_idx, initial_plane_cam) in initial_planes_cam.iter().enumerate() {
        let rig_se3_cam = upstream.rig_se3_cam[cam_idx];
        let rig_to_cam = rig_se3_cam.inverse();

        // Build per-camera LaserlineView sequence + cam_se3_target poses.
        // Skip views that lack either target correspondences or laser pixels
        // for this camera.
        let mut views: Vec<LaserlineView> = Vec::new();
        let mut poses_cam: Vec<Iso3> = Vec::new();
        let mut view_of: Vec<usize> = Vec::new();
        for (view_idx, view) in dataset.views.iter().enumerate() {
            let Some(corr) = view.cameras.get(cam_idx).and_then(|o| o.clone()) else {
                continue;
            };
            let Some(laser) = view
                .laser_pixels
                .get(cam_idx)
                .and_then(|o| o.clone())
                .filter(|v| !v.is_empty())
            else {
                continue;
            };
            let cam_se3_target = rig_to_cam * upstream.rig_se3_target[view_idx];
            views.push(View::new(
                corr,
                LaserlineMeta {
                    laser_pixels: laser,
                    laser_weights: Vec::new(),
                },
            ));
            poses_cam.push(cam_se3_target);
            view_of.push(view_idx);
        }

        if views.is_empty() {
            return Err(Error::invalid_input(format!(
                "camera {cam_idx} has no views with both target correspondences and laser pixels"
            )));
        }

        // Fix the camera and all poses (upstream already calibrated them).
        let mut per_cam_opts = laser_opts.clone();
        per_cam_opts.fix = frozen[cam_idx].clone();
        per_cam_opts.fix_poses = (0..views.len()).collect();
        per_cam_opts.bend_apex = opts.bend_apexes_cam.as_ref().map(|apexes| apexes[cam_idx]);

        let initial = LaserlineParams::new(
            upstream.cameras[cam_idx].clone(),
            poses_cam,
            initial_plane_cam.clone(),
        )?
        .with_target_cover(upstream.target_cover)
        .with_laser_apex(
            upstream
                .laser_apexes_cam
                .as_ref()
                .map(|apexes| apexes[cam_idx]),
        );

        // A struct literal, not `LaserlineDataset::new`: the rig's per-camera
        // views keep the rig problem's own rules.
        let views = LaserlineDataset { views };
        let est = optimize_laserline(&views, &initial, &per_cam_opts, backend_opts).map_err(
            |e| match e {
                Error::BendUndetermined {
                    sigma_rad, max_rad, ..
                } => Error::BendUndetermined {
                    camera: cam_idx,
                    sigma_rad,
                    max_rad,
                },
                Error::ShapeUndetermined {
                    lines,
                    min_lines,
                    sigma_rad,
                    max_rad,
                    ..
                } => Error::ShapeUndetermined {
                    camera: cam_idx,
                    lines,
                    min_lines,
                    sigma_rad,
                    max_rad,
                },
                e => e,
            },
        )?;
        let stats = compute_laserline_stats(&views, &est.params, opts.laser_residual_type)?;
        if let Some(share) = share.as_mut()
            && matches!(est.uncertainty, Uncertainty::Available(_))
        {
            let sensitivity = plane_sensitivity(
                &views,
                &est.params,
                &per_cam_opts,
                |label| share.lists_camera(cam_idx, label),
                |k| share.lists_pose(cam_idx, view_of[k]),
                upstream.target_cover.is_some() && share.lists_cover(),
            )?;
            planes_of.push(share.plane_columns(
                cam_idx,
                &sensitivity,
                &view_of,
                &upstream.rig_se3_target,
            )?);
        }

        let plane_cam = est.params.laser_plane.clone();
        let plane_rig = plane_cam.transform_by(&rig_se3_cam);
        laser_planes_cam.push(plane_cam);
        laser_planes_rig.push(plane_rig);
        per_cam_stats.push(stats);
        per_cam_reports.push(est.report);
        per_camera_uncertainty.push(est.uncertainty);
    }

    let mut rig_fixed: Vec<String> = (0..n)
        .map(|i| match n {
            1 => "cam_se3_rig".to_string(),
            _ => format!("cam{i}.cam_se3_rig"),
        })
        .collect();
    rig_fixed.extend((0..dataset.num_views()).map(|v| format!("view{v}.rig_se3_target")));

    let conditional = uncertainty::per_camera(&per_camera_uncertainty, rig_fixed);
    let uncertainty = match (share, conditional) {
        (Some(share), Uncertainty::Available(planes)) => share.with_planes(planes, &planes_of),
        (_, conditional) => conditional,
    };
    Ok(RigLaserlineEstimate {
        laser_planes_rig,
        laser_planes_cam,
        per_cam_stats,
        per_cam_reports,
        uncertainty,
    })
}

/// Where a label of the upstream covariance sits.
#[derive(Debug, Clone, Copy)]
enum Position {
    /// Among the shared parameters, at this index.
    Shared(usize),
    /// In `views[block]`, at `index`.
    View { block: usize, index: usize },
}

/// The upstream calibration's covariance over the coordinates `u` the
/// laser planes move with: each camera's parameters, its `cam_se3_rig`
/// and each view's `rig_se3_target`, those the covariance lists.
///
/// A plane is solved with its camera and its views' `cam_se3_target =
/// cam_se3_rig · rig_se3_target` held, so it moves with them as `S =
/// ∂plane/∂(θ, cam_se3_target)` ([`plane_sensitivity`]). A right
/// perturbation `Exp(ε)` of `cam_se3_rig` moves `cam_se3_target` by
/// `Exp(Ad(rig_se3_target⁻¹) ε)` and one of `rig_se3_target` by `Exp(ε)`,
/// which chains `S` to `A = ∂plane/∂u`. Then every plane has the
/// covariance `Σ_obs + A Σ_u Aᵀ` and the cross-covariance `A Σ_u` with the
/// cameras' parameters and extrinsics, and two cameras' planes `A_i Σ_u
/// A_jᵀ`: they were fitted against one calibration.
struct UpstreamShare<'a> {
    covariance: &'a ParameterCovariance,
    multi_camera: bool,
    /// The coordinates `u`, in the order first used.
    labels: Vec<String>,
    positions: Vec<Position>,
    /// Whether `u[i]` is a camera parameter or extrinsic (reported with the
    /// planes), not a target pose.
    reported: Vec<bool>,
}

impl<'a> UpstreamShare<'a> {
    fn new(covariance: &'a ParameterCovariance, num_cameras: usize) -> Self {
        Self {
            covariance,
            multi_camera: num_cameras > 1,
            labels: Vec::new(),
            positions: Vec::new(),
            reported: Vec::new(),
        }
    }

    /// `label` of camera `camera`, as the rig names it.
    fn camera_label(&self, camera: usize, label: &str) -> String {
        if self.multi_camera {
            format!("cam{camera}.{label}")
        } else {
            label.to_string()
        }
    }

    /// `label`'s place in the covariance: a shared label, or
    /// `view<v>.<label>` as `<label>` in view `v`'s block.
    fn find(&self, label: &str) -> Option<Position> {
        if let Some(i) = self.covariance.index(label) {
            return Some(Position::Shared(i));
        }
        let (view, local) = label.strip_prefix("view")?.split_once('.')?;
        let view: usize = view.parse().ok()?;
        self.covariance
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| v.view == view)
            .find_map(|(block, v)| {
                let index = v.labels.iter().position(|l| l == local)?;
                Some(Position::View { block, index })
            })
    }

    /// The column of `label` in `u`, added on first use; `None` when the
    /// covariance does not list it.
    fn column(&mut self, label: &str, reported: bool) -> Option<usize> {
        if let Some(i) = self.labels.iter().position(|l| l == label) {
            return Some(i);
        }
        let position = self.find(label)?;
        self.labels.push(label.to_string());
        self.positions.push(position);
        self.reported.push(reported);
        Some(self.labels.len() - 1)
    }

    /// The six columns of the pose `name`, or `None` when the covariance
    /// lists none of them.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when it lists part of the pose: a pose is
    /// estimated whole or held.
    fn pose_columns(&mut self, name: &str, reported: bool) -> Result<Option<[usize; 6]>, Error> {
        let labels = pose_labels(name);
        let listed = labels.iter().filter(|l| self.find(l).is_some()).count();
        match listed {
            0 => Ok(None),
            6 => {
                let mut columns = [0; 6];
                for (column, label) in columns.iter_mut().zip(&labels) {
                    *column = self
                        .column(label, reported)
                        .expect("every coordinate is listed");
                }
                Ok(Some(columns))
            }
            _ => Err(Error::invalid_input(format!(
                "the upstream covariance lists part of {name}; a pose is estimated whole or held"
            ))),
        }
    }

    fn extrinsic_name(camera: usize) -> String {
        format!("cam{camera}.cam_se3_rig")
    }

    fn target_name(view: usize) -> String {
        format!("view{view}.rig_se3_target")
    }

    /// Whether the covariance lists camera `camera`'s parameter `label`.
    fn lists_camera(&self, camera: usize, label: &str) -> bool {
        self.find(&self.camera_label(camera, label)).is_some()
    }

    /// Whether the covariance lists camera `camera`'s extrinsic or view
    /// `view`'s target pose, which its `cam_se3_target` composes.
    fn lists_pose(&self, camera: usize, view: usize) -> bool {
        let listed = |name: String| self.find(&format!("{name}.rx")).is_some();
        (self.multi_camera && listed(Self::extrinsic_name(camera)))
            || listed(Self::target_name(view))
    }

    /// Whether the covariance lists the cover's thickness.
    fn lists_cover(&self) -> bool {
        self.find(COVER_THICKNESS).is_some()
    }

    /// `A = ∂plane/∂u` of camera `camera`'s plane, 4 rows (5 with a bend, 9 with its shape) ×
    /// the columns of `u` so far, from its sensitivity to what its solve held (`view_of[k]` is
    /// the rig view of the solve's view `k`).
    fn plane_columns(
        &mut self,
        camera: usize,
        sensitivity: &PlaneSensitivity,
        view_of: &[usize],
        rig_se3_target: &[Iso3],
    ) -> Result<DMatrix<f64>, Error> {
        // Map each held parameter to `(column of u, weight)`.
        let extrinsic = if self.multi_camera {
            self.pose_columns(&Self::extrinsic_name(camera), true)?
        } else {
            None
        };
        let mut terms: Vec<Vec<(usize, f64)>> = Vec::with_capacity(sensitivity.columns.len());
        for held in &sensitivity.columns {
            let mut term = Vec::new();
            match held {
                HeldParameter::Camera(label) => {
                    let label = self.camera_label(camera, label);
                    let column = self.column(&label, true).ok_or_else(|| {
                        Error::numerical(format!("{label} is not in the upstream covariance"))
                    })?;
                    term.push((column, 1.0));
                }
                HeldParameter::Pose { view, index } => {
                    let view = view_of[*view];
                    if let Some(extrinsic) = extrinsic {
                        let ad = se3_adjoint(&rig_se3_target[view].inverse());
                        term.extend((0..6).map(|b| (extrinsic[b], ad[(*index, b)])));
                    }
                    if let Some(target) = self.pose_columns(&Self::target_name(view), false)? {
                        term.push((target[*index], 1.0));
                    }
                }
                HeldParameter::CoverThickness => {
                    let column = self.column(COVER_THICKNESS, true).ok_or_else(|| {
                        Error::numerical("the cover's thickness is not in the upstream covariance")
                    })?;
                    term.push((column, 1.0));
                }
            }
            terms.push(term);
        }
        let rows = sensitivity.matrix.nrows();
        let mut a = DMatrix::zeros(rows, self.labels.len());
        for (j, term) in terms.iter().enumerate() {
            for &(column, weight) in term {
                for row in 0..rows {
                    a[(row, column)] += weight * sensitivity.matrix[(row, j)];
                }
            }
        }
        Ok(a)
    }

    /// `Σ_u` over the columns of `u`; coordinates of different blocks (the
    /// shared ones, each view's) are uncorrelated.
    fn sigma(&self) -> DMatrix<f64> {
        let n = self.labels.len();
        DMatrix::from_fn(n, n, |a, b| match (self.positions[a], self.positions[b]) {
            (Position::Shared(i), Position::Shared(j)) => self.covariance.covariance[i][j],
            (
                Position::View { block, index: i },
                Position::View {
                    block: other,
                    index: j,
                },
            ) if block == other => self.covariance.views[block].covariance[i][j],
            _ => 0.0,
        })
    }

    /// The planes' covariance `planes` (conditional on the upstream) with
    /// the upstream's share added, and the cameras' parameters and
    /// extrinsics in front of the planes, in the upstream's order;
    /// `planes_of[c]` is camera `c`'s `A`.
    fn with_planes(self, planes: ParameterCovariance, planes_of: &[DMatrix<f64>]) -> Uncertainty {
        let n = self.labels.len();
        let p = planes.labels.len();
        debug_assert_eq!(
            p,
            planes_of.iter().map(DMatrix::nrows).sum::<usize>(),
            "each plane's own coordinates"
        );
        // `A` over every plane, in the order of `planes.labels`.
        let mut a = DMatrix::zeros(p, n);
        for (camera, plane) in planes_of.iter().enumerate() {
            // The bend and the shape only for a plane with them, whose `A`
            // has their rows.
            let labels = CalibratedRig::plane_labels(camera, self.multi_camera)
                .into_iter()
                .chain([CalibratedRig::bend_label(camera, self.multi_camera)])
                .chain(CalibratedRig::shape_labels(camera, self.multi_camera));
            for (row, label) in labels.enumerate().take(plane.nrows()) {
                let at = planes
                    .index(&label)
                    .expect("the planes' covariance lists each camera's plane");
                for column in 0..plane.ncols() {
                    a[(at, column)] = plane[(row, column)];
                }
            }
        }
        let sigma = self.sigma();
        let a_sigma = &a * &sigma;
        let share = &a_sigma * a.transpose();
        // The cameras' parameters and extrinsics, in the upstream's order.
        let mut kept: Vec<usize> = (0..n).filter(|&i| self.reported[i]).collect();
        kept.sort_by_key(|&i| match self.positions[i] {
            Position::Shared(at) => (0, at),
            Position::View { block, index } => (1 + block, index),
        });
        let k = kept.len();
        let mut covariance = vec![vec![0.0; k + p]; k + p];
        for (r, &i) in kept.iter().enumerate() {
            for (c, &j) in kept.iter().enumerate() {
                covariance[r][c] = sigma[(i, j)];
            }
        }
        for r in 0..p {
            for (c, &j) in kept.iter().enumerate() {
                covariance[k + r][c] = a_sigma[(r, j)];
                covariance[c][k + r] = a_sigma[(r, j)];
            }
            for c in 0..p {
                covariance[k + r][k + c] = 0.5
                    * (planes.covariance[r][c]
                        + planes.covariance[c][r]
                        + share[(r, c)]
                        + share[(c, r)]);
            }
        }
        let covered = |label: &str| {
            let pose = format!("{label}.");
            self.labels
                .iter()
                .any(|l| l == label || l.starts_with(&pose))
        };
        let mut labels: Vec<String> = kept.iter().map(|&i| self.labels[i].clone()).collect();
        labels.extend(planes.labels);
        let mut joint = ParameterCovariance::new(
            labels,
            covariance,
            planes.noise,
            planes.num_residuals,
            planes.dof,
        );
        joint.fixed = planes.fixed.into_iter().filter(|l| !covered(l)).collect();
        joint.view_scatter = planes.view_scatter;
        Uncertainty::Available(joint)
    }
}

/// The covariance of a rig hand-eye calibration in the coordinates of a
/// [`RigLaserlineUpstream`] whose target poses `rig_se3_target` follow the
/// calibration's chain.
///
/// `uncertainty` is the calibration's (cameras, extrinsics, the hand-eye
/// pose `handeye` and the target's pose, labelled as its export labels
/// them for `mode`). Its parameters other than the two poses are kept as
/// they are; the two poses become each view's `view<v>.rig_se3_target`,
/// correlated across views and with the cameras:
///
/// - `EyeInHand`, `T_R_T = T_G_R⁻¹ · T_B_G⁻¹ · T_B_T`: a right perturbation
///   `ε` of `T_G_R` moves it by `−Ad(T_R_T⁻¹) ε`, one of `T_B_T` by `ε`;
/// - `EyeToHand`, `T_R_T = T_R_B · T_B_G · T_G_T`: `ε` of `T_R_B` moves it by
///   `Ad(T_R_T⁻¹ · T_R_B) ε`, one of `T_G_T` by `ε`.
///
/// The robot poses, with any per-view corrections the calibration
/// estimated, count as exact: the export states no correlation between a
/// correction and the shared parameters, so its per-view blocks are left
/// out. An unavailable uncertainty stays as it is.
///
/// # Errors
///
/// [`Error::InvalidInput`] when the covariance lists part of a pose.
#[doc(hidden)]
pub fn handeye_upstream_uncertainty(
    uncertainty: &Uncertainty,
    mode: HandeyeMode,
    handeye: &Iso3,
    num_cameras: usize,
    rig_se3_target: &[Iso3],
) -> Result<Uncertainty, Error> {
    let Some(covariance) = uncertainty.covariance() else {
        return Ok(uncertainty.clone());
    };
    let (handeye_name, target_name) = handeye_pose_names(mode, num_cameras > 1);
    let whole = |name: &str| -> Result<Option<[usize; 6]>, Error> {
        let at: Vec<Option<usize>> = pose_labels(name)
            .iter()
            .map(|l| covariance.index(l))
            .collect();
        match at.iter().filter(|i| i.is_some()).count() {
            0 => Ok(None),
            6 => Ok(Some(std::array::from_fn(|i| {
                at[i].expect("every coordinate is listed")
            }))),
            _ => Err(Error::invalid_input(format!(
                "the calibration's covariance lists part of {name}; a pose is estimated whole \
                 or held"
            ))),
        }
    };
    let handeye_at = whole(&handeye_name)?;
    let target_at = whole(target_name)?;
    let poses: Vec<usize> = handeye_at
        .iter()
        .chain(target_at.iter())
        .flatten()
        .copied()
        .collect();
    let kept: Vec<usize> = (0..covariance.labels.len())
        .filter(|i| !poses.contains(i))
        .collect();
    let views = if poses.is_empty() {
        0
    } else {
        rig_se3_target.len()
    };

    // Linear map from calibration coordinates to upstream coordinates:
    // kept params map via identity, each view pose via `[A_v | I]` on `(handeye, target)`.
    let k = kept.len();
    let m = k + 6 * views;
    let mut labels: Vec<String> = Vec::with_capacity(m);
    labels.extend(kept.iter().map(|&i| covariance.labels[i].clone()));
    for v in 0..views {
        labels.extend(pose_labels(&format!("view{v}.rig_se3_target")));
    }

    let sig = &covariance.covariance;
    let mut out = vec![vec![0.0; m]; m];
    // Kept × kept block (identity selection).
    for (r, &kr) in kept.iter().enumerate() {
        for (c, &kc) in kept.iter().enumerate().take(r + 1) {
            let val = 0.5 * (sig[kr][kc] + sig[kc][kr]);
            out[r][c] = val;
            out[c][r] = val;
        }
    }

    if views > 0 {
        let block6 = |rows: &[usize; 6], cols: &[usize; 6]| -> nalgebra::Matrix6<f64> {
            nalgebra::Matrix6::from_fn(|a, b| sig[rows[a]][cols[b]])
        };
        let s_hh = handeye_at.map(|h| block6(&h, &h));
        let s_tt = target_at.map(|t| block6(&t, &t));
        let s_ht = handeye_at.zip(target_at).map(|(h, t)| block6(&h, &t));
        let s_th = s_ht.map(|m| m.transpose());
        let s_hk: Vec<[f64; 6]> = handeye_at
            .map(|h| {
                kept.iter()
                    .map(|&kc| std::array::from_fn(|a| sig[h[a]][kc]))
                    .collect()
            })
            .unwrap_or_default();
        let s_tk: Vec<[f64; 6]> = target_at
            .map(|t| {
                kept.iter()
                    .map(|&kc| std::array::from_fn(|a| sig[t[a]][kc]))
                    .collect()
            })
            .unwrap_or_default();

        let ads: Vec<Option<nalgebra::Matrix6<f64>>> = rig_se3_target
            .iter()
            .take(views)
            .map(|pose| {
                handeye_at.map(|_| match mode {
                    HandeyeMode::EyeInHand => -se3_adjoint(&pose.inverse()),
                    HandeyeMode::EyeToHand => se3_adjoint(&(pose.inverse() * handeye)),
                })
            })
            .collect();

        // View × kept blocks.
        for (v, ad_opt) in ads.iter().enumerate() {
            let v0 = k + 6 * v;
            for c in 0..k {
                for a in 0..6 {
                    let mut val = 0.0;
                    if let Some(ad) = ad_opt {
                        let hk = &s_hk[c];
                        for b in 0..6 {
                            val += ad[(a, b)] * hk[b];
                        }
                    }
                    if !s_tk.is_empty() {
                        val += s_tk[c][a];
                    }
                    out[v0 + a][c] = val;
                    out[c][v0 + a] = val;
                }
            }
        }

        // View × view 6×6 blocks via sparse adjoint algebra.
        for (u, ad_u) in ads.iter().enumerate() {
            let u0 = k + 6 * u;
            for (v, ad_v) in ads.iter().enumerate().take(u + 1) {
                let mut block = s_tt.unwrap_or_else(nalgebra::Matrix6::zeros);
                if let (Some(au), Some(av), Some(hh)) = (ad_u, ad_v, &s_hh) {
                    block += au * hh * av.transpose();
                }
                if let (Some(au), Some(ht)) = (ad_u, &s_ht) {
                    block += au * ht;
                }
                if let (Some(av), Some(th)) = (ad_v, &s_th) {
                    block += th * av.transpose();
                }
                if u == v {
                    // Symmetric up to rounding; make it exactly so.
                    block = 0.5 * (block + block.transpose());
                }
                for a in 0..6 {
                    for b in 0..6 {
                        let val = block[(a, b)];
                        out[u0 + a][k + 6 * v + b] = val;
                        out[k + 6 * v + b][u0 + a] = val;
                    }
                }
            }
        }
    }

    let mut upstream = ParameterCovariance::new(
        labels,
        out,
        covariance.noise.clone(),
        covariance.num_residuals,
        covariance.dof,
    );
    upstream.fixed = covariance.fixed.clone();
    upstream.view_scatter = covariance.view_scatter;
    Ok(Uncertainty::Available(upstream))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Rotation3, Translation3, Unit, Vector3};
    use vision_calibration_core::{
        BrownConrady5, Camera, FxFyCxCy, Pinhole, Pt3, Real, ScheimpflugParams,
    };

    fn make_target_points() -> Vec<Pt3> {
        let mut pts = Vec::new();
        for y in -2..=2 {
            for x in -3..=3 {
                pts.push(Pt3::new(x as Real * 0.02, y as Real * 0.02, 0.0));
            }
        }
        pts
    }

    #[test]
    fn rig_laserline_two_cameras_zero_tilt_recovers_planes() {
        let intr = FxFyCxCy {
            fx: 600.0,
            fy: 600.0,
            cx: 320.0,
            cy: 240.0,
        };
        let dist = BrownConrady5 {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 5,
        };
        let sensor = ScheimpflugParams::default();

        // Two cameras: cam0 at origin, cam1 displaced.
        let rig_se3_cam = [
            Isometry3::identity(),
            Isometry3::from_parts(
                Translation3::new(0.15, 0.0, 0.0),
                Rotation3::identity().into(),
            ),
        ];

        // Rig poses put target at varying depths in front of the cameras.
        let rig_se3_target = vec![
            Isometry3::from_parts(
                Translation3::new(0.0, 0.0, 0.30),
                Rotation3::identity().into(),
            ),
            Isometry3::from_parts(
                Translation3::new(0.0, 0.0, 0.32),
                Rotation3::identity().into(),
            ),
            Isometry3::from_parts(
                Translation3::new(0.0, 0.0, 0.34),
                Rotation3::identity().into(),
            ),
            Isometry3::from_parts(
                Translation3::new(0.0, 0.0, 0.36),
                Rotation3::identity().into(),
            ),
        ];

        // Ground-truth laser planes in rig frame: intersect target plane (z=d in cam frame)
        // but are distinct per camera. Planes pass through y=0 with slight tilt.
        let planes_rig_gt = [
            LaserPlane::new((Vector3::new(0.0, 1.0, 0.1)).normalize(), -0.0).unwrap(),
            LaserPlane::new((Vector3::new(0.0, 1.0, -0.1)).normalize(), -0.0).unwrap(),
        ];
        // Convert to each camera's frame for synthetic pixel generation.
        let planes_cam_gt: Vec<LaserPlane> = planes_rig_gt
            .iter()
            .zip(rig_se3_cam.iter())
            .map(|(p_rig, t)| p_rig.transform_by(&t.inverse()))
            .collect();

        // Generate synthetic views: target corners + laser pixels per camera per view.
        let mut views: Vec<RigLaserlineView> = Vec::new();
        let cam_gt: Vec<Camera<Real, Pinhole, BrownConrady5<Real>, _, FxFyCxCy<Real>>> = (0..2)
            .map(|_| Camera::new(Pinhole, dist, sensor.compile(), intr))
            .collect();
        let target_pts = make_target_points();

        for rig_pose in &rig_se3_target {
            let mut cam_obs: Vec<Option<CorrespondenceView>> = Vec::new();
            let mut laser_obs: Vec<Option<Vec<Pt2>>> = Vec::new();
            for cam_idx in 0..2 {
                let cam_se3_target = rig_se3_cam[cam_idx].inverse() * rig_pose;

                // Target correspondences
                let mut pts3 = Vec::new();
                let mut pts2 = Vec::new();
                for p in &target_pts {
                    let p_cam = cam_se3_target.transform_point(p);
                    if let Some(uv) = cam_gt[cam_idx].project_point(&p_cam) {
                        pts3.push(*p);
                        pts2.push(uv);
                    }
                }
                cam_obs.push(Some(CorrespondenceView::new(pts3, pts2).unwrap()));

                // Synthetic laser pixels: intersect the GT plane with the target plane (z=0 in
                // target frame) along x ∈ [-0.04, 0.04], solve y, project.
                let plane = &planes_cam_gt[cam_idx];
                let n = plane.normal().into_inner();
                let d = plane.distance();
                let rot = cam_se3_target.rotation.to_rotation_matrix();
                let trans = cam_se3_target.translation.vector;
                // Point in camera frame = R * (x, y, 0) + t. The laser plane
                // constraint yields a linear equation in (x, y) for each x.
                // n . (R*[x, y, 0]^T + t) + d = 0
                // => (n . R_col1) * x + (n . R_col2) * y + (n . t + d) = 0
                let r_col0: Vector3<f64> = rot.matrix().column(0).into_owned();
                let r_col1: Vector3<f64> = rot.matrix().column(1).into_owned();
                let c1 = n.dot(&r_col0);
                let c2 = n.dot(&r_col1);
                let c0 = n.dot(&trans) + d;
                if c2.abs() < 1e-9 {
                    laser_obs.push(Some(Vec::new()));
                    continue;
                }
                let mut pixels = Vec::new();
                for k in -10..=10 {
                    let x = k as f64 * 0.004;
                    let y = -(c1 * x + c0) / c2;
                    let pt_target = Pt3::new(x, y, 0.0);
                    let pt_cam = cam_se3_target.transform_point(&pt_target);
                    if let Some(uv) = cam_gt[cam_idx].project_point(&pt_cam) {
                        pixels.push(uv);
                    }
                }
                laser_obs.push(Some(pixels));
            }
            views.push(RigLaserlineView {
                cameras: cam_obs,
                laser_pixels: laser_obs,
            });
        }

        let dataset = RigLaserlineDataset::new(views, 2).unwrap();
        let camera = vision_calibration_core::CameraParams::new(
            vision_calibration_core::ProjectionParams::Pinhole,
            vision_calibration_core::DistortionParams::BrownConrady5 { params: dist },
            vision_calibration_core::SensorParams::Scheimpflug { params: sensor },
            intr,
        );
        let upstream = RigLaserlineUpstream {
            cameras: vec![camera.clone(), camera],
            rig_se3_cam: rig_se3_cam.to_vec(),
            rig_se3_target,
            uncertainty: Uncertainty::default(),
            target_cover: None,
            laser_apexes_cam: None,
        };

        // Start planes slightly perturbed (in camera frame) from GT.
        let initial_planes_cam = planes_cam_gt
            .iter()
            .map(|p| {
                let n = p.normal().into_inner();
                let perturbed = Unit::new_normalize(Vector3::new(n.x + 0.05, n.y, n.z));
                LaserPlane::new(perturbed.into_inner(), p.distance() + 0.01).unwrap()
            })
            .collect::<Vec<_>>();

        let opts = RigLaserlineSolveOptions::default();
        let backend_opts = BackendSolveOptions {
            max_iters: 100,
            verbosity: 0,
            min_abs_decrease: Some(1e-12),
            sigma_tolerance: 0.0,
            min_rel_decrease: Some(1e-12),
            min_error: Some(1e-14),
            ..Default::default()
        };

        let est = optimize_rig_laserline(
            &dataset,
            &upstream,
            &initial_planes_cam,
            &opts,
            &backend_opts,
        )
        .unwrap();
        let Uncertainty::Available(cov) = &est.uncertainty else {
            panic!("no covariance: {:?}", est.uncertainty);
        };
        let planes = ["plane.nx", "plane.ny", "plane.nz", "plane.d"];
        let expected: Vec<String> = (0..2)
            .flat_map(|c| planes.map(|p| format!("cam{c}.{p}")))
            .collect();
        assert_eq!(cov.labels, expected);
        // The upstream calibration, named in rig terms.
        for label in ["cam1.fx", "cam1.cam_se3_rig", "view3.rig_se3_target"] {
            assert!(cov.fixed.iter().any(|l| l == label), "{:?}", cov.fixed);
        }
        assert!(!cov.fixed.iter().any(|l| l.contains("cam_se3_target")));
        assert_eq!(
            cov.noise.iter().map(|n| n.camera).collect::<Vec<_>>(),
            [Some(0), Some(0), Some(1), Some(1)]
        );

        // Compare recovered rig-frame planes with ground truth.
        for (cam_idx, (gt, got)) in planes_rig_gt.iter().zip(&est.laser_planes_rig).enumerate() {
            let n_dot = gt.normal().dot(&got.normal());
            let ang = n_dot.abs().min(1.0).acos();
            let d_err = (gt.distance() - got.distance()).abs();
            println!("camera {cam_idx}: plane ang={ang:.3e} d_err={d_err:.3e}");
            assert!(ang < 5e-3, "cam{cam_idx} normal error too large: {ang}");
            assert!(
                d_err < 5e-3,
                "cam{cam_idx} distance error too large: {d_err}"
            );
        }
    }

    /// A camera at the rig origin, ten noisy views of a 9 × 7 board at
    /// half a metre and their laser stripes: the noisy plane solve of a rig
    /// laserline workflow, with the true plane.
    fn noisy_one_camera_scene() -> (RigLaserlineDataset, RigLaserlineUpstream, LaserPlane) {
        use vision_calibration_core::synthetic::laser::{BoardExtent, laser_stripe_pixels};
        use vision_calibration_core::synthetic::noise::UniformPixelNoise;
        use vision_calibration_core::synthetic::{planar, poses};
        use vision_calibration_core::{DistortionParams, ProjectionParams, SensorParams};

        let camera = CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 {
                params: BrownConrady5 {
                    k1: -0.05,
                    ..BrownConrady5::default()
                },
            },
            SensorParams::Identity,
            FxFyCxCy {
                fx: 850.0,
                fy: 845.0,
                cx: 640.0,
                cy: 480.0,
            },
        );
        let model = camera.build().unwrap();
        let normal = Vector3::new(0.30, 0.0, 1.0).normalize();
        let truth = LaserPlane::new(normal, -0.5 * normal.z).unwrap();
        let extent = BoardExtent::from_grid(9, 7, 0.06);
        let c = extent.center();
        let specs = poses::seeded_board_pose_specs(10, 0.35, 0x1A5E);
        let board_poses = poses::centered_board_poses(&specs, (c[0], c[1]), 0.5);
        // 0.1 px per axis: uniform on ±0.1·√3.
        let noise = |seed| UniformPixelNoise {
            seed,
            max_abs_px: 0.1 * 3.0_f64.sqrt(),
        };
        let corners = planar::project_views_noisy(
            &model,
            &planar::grid_points(9, 7, 0.06),
            &board_poses,
            &noise(1),
        )
        .unwrap();
        let views = corners
            .into_iter()
            .zip(&board_poses)
            .enumerate()
            .map(|(v, (obs, pose))| {
                let stripe = laser_stripe_pixels(
                    &model,
                    pose,
                    &truth.normal(),
                    truth.distance(),
                    &extent,
                    v,
                    &noise(2),
                );
                assert!(stripe.len() >= 20, "view {v}: the stripe misses the board");
                RigLaserlineView::new(vec![Some(obs)], vec![Some(stripe)])
            })
            .collect();
        let upstream = RigLaserlineUpstream {
            cameras: vec![camera],
            rig_se3_cam: vec![Iso3::identity()],
            rig_se3_target: board_poses,
            uncertainty: Uncertainty::default(),
            target_cover: None,
            laser_apexes_cam: None,
        };
        (RigLaserlineDataset::new(views, 1).unwrap(), upstream, truth)
    }

    /// The plane solve under a held camera reaches its minimum from a start
    /// near it, on both backends and with either laser residual: from the
    /// true plane (within a σ of the minimum, not at it), from a plane moved
    /// 2 mm and from one also turned 1°, it ends at one point.
    ///
    /// The held camera's intrinsics (some 1400 in pixels) once set the scale
    /// of the relative-step rule: a step below 1.4e-5 counted as no step,
    /// about a σ of the normal and eight of the distance, so a start that
    /// close stopped where it began.
    #[test]
    fn a_plane_under_a_held_camera_converges_from_a_near_start() {
        use crate::backend::SolverBackend;
        let (dataset, upstream, truth) = noisy_one_camera_scene();
        let turn = nalgebra::UnitQuaternion::from_scaled_axis(Vector3::y() * 1.0_f64.to_radians());
        let shifted =
            LaserPlane::new(truth.normal().into_inner(), truth.distance() + 0.002).unwrap();
        let turned =
            LaserPlane::new(turn * truth.normal().into_inner(), truth.distance() + 0.002).unwrap();
        let coordinates = |p: &LaserPlane| {
            let n = p.normal();
            [n.x, n.y, n.z, p.distance()]
        };
        for residual in [
            LaserlineResidualType::LineDistNormalized,
            LaserlineResidualType::PointToPlane,
        ] {
            for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
                let backend_opts = BackendSolveOptions {
                    backend,
                    ..BackendSolveOptions::default()
                };
                let opts = RigLaserlineSolveOptions {
                    laser_residual_type: residual,
                    ..RigLaserlineSolveOptions::default()
                };
                let solve = |start: &LaserPlane| {
                    optimize_rig_laserline(
                        &dataset,
                        &upstream,
                        std::slice::from_ref(start),
                        &opts,
                        &backend_opts,
                    )
                    .unwrap()
                };
                let from_truth = solve(&truth);
                let Uncertainty::Available(cov) = &from_truth.uncertainty else {
                    panic!("{residual:?} {backend:?}: no covariance");
                };
                let sigmas = ["plane.nx", "plane.ny", "plane.nz", "plane.d"]
                    .map(|label| cov.std_dev(label).unwrap());
                let ends = coordinates(&from_truth.laser_planes_cam[0]);
                // The true plane is not the noisy data's minimum: the solve
                // from it moved.
                let moved = (0..4)
                    .map(|i| (ends[i] - coordinates(&truth)[i]).abs() / sigmas[i])
                    .fold(0.0, f64::max);
                assert!(moved > 0.1, "{residual:?} {backend:?}: moved {moved:.3} σ");
                for (name, start) in [("shifted", &shifted), ("turned", &turned)] {
                    let other = coordinates(&solve(start).laser_planes_cam[0]);
                    let apart = (0..4)
                        .map(|i| (other[i] - ends[i]).abs() / sigmas[i])
                        .fold(0.0, f64::max);
                    assert!(
                        apart < 0.01,
                        "{residual:?} {backend:?} {name}: {apart:.3} σ apart"
                    );
                }
            }
        }
    }
}
