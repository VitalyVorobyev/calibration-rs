//! Laserline bundle adjustment: joint optimization of a camera (any model),
//! target poses, and laser plane parameters.
//!
//! This problem builder combines standard planar calibration observations (corners)
//! with laser line observations to estimate laser plane parameters in camera frame.
//! The camera's model ([`CameraParams::spec`]) selects its parameter blocks: any
//! distortion kind, and an identity or Scheimpflug sensor (an untilted camera has
//! no sensor block).

use crate::Error;
#[cfg(test)]
use crate::backend::SolverBackend;
use crate::backend::{self, BackendSolveOptions, SolveReport};
use crate::factors::camera_blocks::CameraBlocks;
use crate::factors::laserline::{BendTerm, PatternScatter, sheet_plane_offset, sheet_point};
use crate::factors::laserline::{
    laser_line_dist_core, laser_line_distance, laser_point_to_plane_core,
};
use crate::ir::ReprojSqrtInfo;
use crate::ir::{
    FactorKind, FixedMask, LaserChain, LaserSurface, ManifoldKind, ProblemIR, ReprojChain,
    ResidualBlock, RobustLoss, SheetBend, SheetFan,
};
use crate::params::camera::{
    CameraBlockInput, add_camera_blocks, camera_block_values, camera_spec, unpack_camera,
};
use crate::params::cover::{COVER_BLOCK, add_cover_block};
use crate::params::laser_plane::{
    PLANE_BEND_BLOCK, PLANE_SHAPE_BLOCK, distance_to_dvec, normal_to_dvec, plane_from_split_dvec,
};
use crate::params::pose_se3::{iso3_to_se3_dvec, se3_dvec_to_iso3};
use crate::uncertainty;
use nalgebra::{DVector, Matrix2, SMatrix, SVector, Vector2, Vector3, Vector4};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use vision_calibration_core::{
    CameraFix, CameraModel, CameraModelSpec, CameraParams, Iso3, Pt2, TargetCover, Uncertainty,
    View,
};
use vision_calibration_core::{LaserBend, LaserPlane, LaserShape, laser_shape_basis};

/// Metadata for a laserline view (laser pixels + optional weights).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserlineMeta {
    /// Laser line pixel observations.
    #[cfg_attr(feature = "schemars", schemars(with = "Vec<[f64; 2]>"))]
    pub laser_pixels: Vec<Pt2>,
    /// Per-pixel weights (empty = unweighted, all default to 1.0).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub laser_weights: Vec<f64>,
}

impl LaserlineMeta {
    /// The laser pixels `laser_pixels` of one view, each weighted `1.0`.
    pub fn new(laser_pixels: Vec<Pt2>) -> Self {
        Self {
            laser_pixels,
            laser_weights: Vec::new(),
        }
    }

    /// Validate metadata consistency (non-empty pixels and optional weights).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if `laser_pixels` is empty.
    /// Returns [`Error::InvalidInput`] if any pixel coordinate is non-finite, weight count mismatches
    /// pixel count, or any weight is negative or non-finite.
    pub fn validate(&self) -> Result<(), Error> {
        if self.laser_pixels.is_empty() {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        if !self
            .laser_pixels
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite())
        {
            return Err(Error::invalid_input(
                "laser pixel coordinates must be finite",
            ));
        }
        if !self.laser_weights.is_empty() {
            if self.laser_weights.len() != self.laser_pixels.len() {
                return Err(Error::invalid_input(format!(
                    "laser weight count {} must match pixel count {}",
                    self.laser_weights.len(),
                    self.laser_pixels.len()
                )));
            }
            if !self
                .laser_weights
                .iter()
                .all(|w| w.is_finite() && *w >= 0.0)
            {
                return Err(Error::invalid_input(
                    "laser weights must be finite and non-negative",
                ));
            }
        }
        Ok(())
    }

    /// Return per-pixel weight, defaulting to `1.0` when absent.
    pub fn laser_weight(&self, idx: usize) -> f64 {
        if self.laser_weights.is_empty() {
            1.0
        } else {
            self.laser_weights[idx]
        }
    }
}

/// A single view with calibration correspondences and laserline pixels.
pub type LaserlineView = View<LaserlineMeta>;

/// Dataset for laserline bundle adjustment: one camera's views, each pairing
/// the target observation with the laser-stripe pixels on the target.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserlineDataset {
    /// The laserline views, in pose order.
    pub views: Vec<LaserlineView>,
}

impl LaserlineDataset {
    /// Construct a laserline dataset and validate its views.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if `views` is empty, and
    /// [`Error::InvalidInput`] if a view has fewer than 4 point
    /// correspondences, no laser pixels, or laser weights that do not match
    /// its pixels ([`LaserlineMeta::validate`]).
    pub fn new(views: Vec<LaserlineView>) -> Result<Self, Error> {
        let dataset = Self { views };
        dataset.validate()?;
        Ok(dataset)
    }

    /// Number of views.
    pub fn num_views(&self) -> usize {
        self.views.len()
    }

    /// The checks of [`Self::new`], for a dataset that did not come through
    /// it (deserialized). Workspace-internal: the laserline session's input
    /// check; hidden from the docs and outside the semver promise.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    #[doc(hidden)]
    pub fn validate(&self) -> Result<(), Error> {
        if self.views.is_empty() {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        for (i, view) in self.views.iter().enumerate() {
            if view.obs.len() < 4 {
                return Err(Error::invalid_input(format!(
                    "view {} has too few points (need >= 4 for homography, got {})",
                    i,
                    view.obs.len()
                )));
            }
            view.meta
                .validate()
                .map_err(|e| Error::invalid_input(format!("view {}: {}", i, e)))?;
        }
        Ok(())
    }
}

/// Initial values for laserline bundle adjustment.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserlineParams {
    /// The camera, in its model: any distortion kind, and an identity or
    /// Scheimpflug sensor.
    pub camera: CameraParams,
    /// Per-view target poses (`cam_se3_target`).
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "Vec<vision_calibration_core::Iso3Schema>")
    )]
    pub cam_se3_target: Vec<Iso3>,
    /// Laser plane parameters in camera frame, with the bend of the
    /// laser's sheet when it was estimated.
    pub laser_plane: LaserPlane,
    /// The transparent cover over the target, if any, held at its value: the
    /// corners are seen through it, and the laser line lies on its top
    /// surface or, with a [`laser_apex`](Self::laser_apex), on the pattern
    /// under it. Absent for an uncovered target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// The apex of the laser's fan in the camera frame, metres, for a line
    /// that scatters on the pattern under the cover and is seen through it
    /// (a clear cover): the sheet refracts entering the cover, so the fit
    /// needs where its rays come from. Only the apex's position within the
    /// laser plane matters (its foot on the current plane is used), and
    /// that weakly: a few millimetres are enough. Absent: the line
    /// scatters on the cover's top surface. Requires a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laser_apex: Option<[f64; 3]>,
}

impl LaserlineParams {
    /// Construct parameter pack with basic cardinality validation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if `cam_se3_target` is empty.
    pub fn new(
        camera: CameraParams,
        cam_se3_target: Vec<Iso3>,
        laser_plane: LaserPlane,
    ) -> Result<Self, Error> {
        if cam_se3_target.is_empty() {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        Ok(Self {
            camera,
            cam_se3_target,
            laser_plane,
            target_cover: None,
            laser_apex: None,
        })
    }

    /// These parameters with the target seen through `cover` (`None`: an
    /// uncovered target).
    pub fn with_target_cover(mut self, cover: Option<TargetCover>) -> Self {
        self.target_cover = cover;
        self
    }

    /// These parameters with the laser line scattering on the pattern
    /// under the cover, its fan starting at `apex` (camera frame, metres);
    /// `None`: on the cover's top surface (see
    /// [`laser_apex`](Self::laser_apex)).
    pub fn with_laser_apex(mut self, apex: Option<[f64; 3]>) -> Self {
        self.laser_apex = apex;
        self
    }

    /// The surface view `view`'s laser line is modelled on.
    fn laser_surface(&self, view: usize) -> LaserLineSurface {
        laser_surface(
            &self.cam_se3_target[view],
            self.target_cover.as_ref(),
            self.laser_apex.as_ref(),
        )
    }
}

/// The surface a view's laser line is modelled on, for the statistics and
/// records computed outside a solve.
#[derive(Debug, Clone)]
pub(crate) struct LaserLineSurface {
    /// The pose of the plane a laser pixel's ray is intersected with: the
    /// target's, or its cover's top surface.
    pub pose: Iso3,
    /// Set for a line that scatters on the pattern under the cover.
    pub pattern: Option<PatternScatter<f64>>,
}

/// The surface a laser line on the target at `cam_se3_target` is modelled
/// on: the pattern's plane, the top surface of `cover`, or with an `apex`
/// the pattern under `cover`.
pub(crate) fn laser_surface(
    cam_se3_target: &Iso3,
    cover: Option<&TargetCover>,
    apex: Option<&[f64; 3]>,
) -> LaserLineSurface {
    match cover {
        Some(cover) => LaserLineSurface {
            pose: cover.top_surface_in_view(cam_se3_target),
            pattern: apex.map(|apex| PatternScatter {
                thickness: cover.thickness_m(),
                refractive_index: cover.refractive_index(),
                apex: *apex,
            }),
        },
        None => LaserLineSurface {
            pose: *cam_se3_target,
            pattern: None,
        },
    }
}

/// The IR surface of a laser factor: the target's plane, the top surface of
/// `cover`, or with an `apex` the pattern under `cover`.
///
/// # Errors
///
/// [`Error::InvalidInput`] for an apex without a cover, or one that is not
/// finite.
pub(crate) fn ir_laser_surface(
    cover: Option<&TargetCover>,
    apex: Option<&[f64; 3]>,
) -> Result<LaserSurface, Error> {
    match (cover, apex) {
        (None, None) => Ok(LaserSurface::Target),
        (Some(_), None) => Ok(LaserSurface::CoverTop),
        (Some(cover), Some(apex)) if apex.iter().all(|v| v.is_finite()) => {
            Ok(LaserSurface::CoverPattern {
                refractive_index: cover.refractive_index(),
                apex: *apex,
            })
        }
        (Some(_), Some(apex)) => Err(Error::invalid_input(format!(
            "a laser's apex must be finite, got {apex:?}"
        ))),
        (None, Some(_)) => Err(Error::invalid_input(
            "a laser apex is given without a target cover: it describes a line that scatters \
             on the pattern under a cover",
        )),
    }
}

/// Result of laserline bundle adjustment.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserlineEstimate {
    /// Refined bundle parameters.
    pub params: LaserlineParams,
    /// Backend solve report.
    pub report: SolveReport,
    /// Covariance of the refined parameters: the camera's free parameters
    /// (intrinsics, distortion and, for a tilted sensor, the tilt) and the
    /// laser plane (`plane.nx … plane.d`, in the camera frame, and
    /// `plane.bend` with an estimated bend, `plane.shape3` to `plane.shape6`
    /// with a shape), with each
    /// view's target pose as a per-view block.
    #[serde(default)]
    pub uncertainty: Uncertainty,
}
impl LaserlineEstimate {
    /// A [`LaserlineEstimate`] with the given fields.
    pub fn new(params: LaserlineParams, report: SolveReport, uncertainty: Uncertainty) -> Self {
        Self {
            params,
            report,
            uncertainty,
        }
    }
}

/// Summary statistics for a laserline calibration result.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserlineStats {
    /// Mean reprojection error for calibration points (pixels).
    pub mean_reproj_error: f64,
    /// Mean laser residual (units depend on residual type).
    pub mean_laser_error: f64,
    /// Per-view mean reprojection error (pixels).
    pub per_view_reproj_errors: Vec<f64>,
    /// Per-view mean laser residual (same units as `mean_laser_error`).
    pub per_view_laser_errors: Vec<f64>,
}
impl LaserlineStats {
    /// A [`LaserlineStats`] with the given fields.
    pub fn new(
        mean_reproj_error: f64,
        mean_laser_error: f64,
        per_view_reproj_errors: Vec<f64>,
        per_view_laser_errors: Vec<f64>,
    ) -> Self {
        Self {
            mean_reproj_error,
            mean_laser_error,
            per_view_reproj_errors,
            per_view_laser_errors,
        }
    }
}

/// Type of laser plane residual to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LaserlineResidualType {
    /// Point-to-plane distance (original approach).
    ///
    /// Undistorts pixel, back-projects to 3D ray, intersects with target plane,
    /// computes 3D point in camera frame, measures signed distance to laser plane.
    /// Residual: 1D distance in meters.
    PointToPlane,
    /// Line-distance in normalized plane (alternative approach).
    ///
    /// Computes 3D intersection line of laser plane and target plane, projects
    /// line onto z=1 normalized camera plane, undistorts laser pixels to normalized
    /// coordinates, measures perpendicular distance from pixel to projected line,
    /// scales by sqrt(fx*fy) for pixel-comparable residual.
    /// Residual: 1D distance in pixels.
    #[default]
    LineDistNormalized,
}

/// Solve options for laserline bundle adjustment.
#[derive(Debug, Clone)]
pub struct LaserlineSolveOptions {
    /// Robust loss applied to calibration reprojection residuals
    pub reprojection_loss: RobustLoss,
    /// Global weight multiplier for calibration reprojection residuals.
    pub reprojection_weight: f64,
    /// Robust loss applied to laser residuals. Its scale is in the residual's
    /// unit: pixels for the line distance, meters for point-to-plane.
    pub laser_loss: RobustLoss,
    /// Global weight multiplier for laser plane residuals.
    pub laser_weight: f64,
    /// Camera parameters held fixed, named per slot and resolved against the
    /// initial camera's model. The default holds the model's defaults (`k3`
    /// for Brown-Conrady; everything but the low-order radial terms under a
    /// Scheimpflug sensor).
    pub fix: CameraFix,
    /// Indices of target poses to hold fixed. None by default: each view's
    /// pose is measured by its own corners, so there is no gauge to fix. A
    /// held pose keeps its initial value, and the linear init is not robust
    /// to outlying corners: holding one keeps the solve off the minimum when
    /// some corners are outliers.
    pub fix_poses: Vec<usize>,
    /// Hold the laser plane fixed, with the bend of its sheet when the
    /// initial one has it.
    pub fix_plane: bool,
    /// Estimate the bend of the laser's sheet, whose fan starts at this
    /// apex (camera frame, metres). `None`: the sheet is fitted as a plane,
    /// and a bend of the initial plane is dropped with the plane's other
    /// initial values.
    pub bend_apex: Option<[f64; 3]>,
    /// Estimate the shape of the sheet beyond its bend too
    /// ([`LaserShape`]); needs [`bend_apex`](Self::bend_apex).
    pub estimate_shape: bool,
    /// Laser residual type: point-to-plane distance or line-distance in normalized plane
    pub laser_residual_type: LaserlineResidualType,
}

impl Default for LaserlineSolveOptions {
    fn default() -> Self {
        Self {
            reprojection_loss: RobustLoss::Huber { scale: 1.0 },
            reprojection_weight: 1.0,
            // 1 px, as for the corners: the default residual is the line
            // distance in pixels.
            laser_loss: RobustLoss::Huber { scale: 1.0 },
            laser_weight: 1.0,
            fix: CameraFix::default(),
            fix_poses: Vec::new(),
            fix_plane: false,
            bend_apex: None,
            estimate_shape: false,
            laser_residual_type: LaserlineResidualType::LineDistNormalized, // New default
        }
    }
}

/// Compute reprojection and laser residual statistics for a solution.
///
/// - Reprojection errors are reported in pixels (mean Euclidean error).
/// - Laser residual units depend on `residual_type`:
///   - `point_to_plane`: meters (signed distance to plane)
///   - `line_dist_normalized`: pixels (normalized line distance scaled by sqrt(fx*fy))
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if the dataset and params have different view counts, or if
/// the camera has a general homography sensor.
pub fn compute_laserline_stats(
    dataset: &LaserlineDataset,
    params: &LaserlineParams,
    residual_type: LaserlineResidualType,
) -> Result<LaserlineStats, Error> {
    if dataset.num_views() != params.cam_se3_target.len() {
        return Err(Error::invalid_input(format!(
            "dataset has {} views but {} poses",
            dataset.num_views(),
            params.cam_se3_target.len()
        )));
    }

    let camera = LaserCameraModel::new(&params.camera)?;
    let plane_normal = normal_to_dvec(&params.laser_plane);
    let plane_distance = distance_to_dvec(&params.laser_plane);

    let mut per_view_reproj_errors = Vec::with_capacity(dataset.num_views());
    let mut per_view_laser_errors = Vec::with_capacity(dataset.num_views());

    let mut total_reproj_sum = 0.0;
    let mut total_reproj_count = 0usize;
    let mut total_laser_sum = 0.0;
    let mut total_laser_count = 0usize;

    for (view_idx, view) in dataset.views.iter().enumerate() {
        let pose = &params.cam_se3_target[view_idx];
        let surface = params.laser_surface(view_idx);
        let pose_vec = iso3_to_se3_dvec(&surface.pose);

        let mut view_reproj_sum = 0.0;
        let mut view_reproj_count = 0usize;
        for (p3d, p2d) in view.obs.points_3d.iter().zip(view.obs.points_2d.iter()) {
            let p_cam = crate::problems::rig_extrinsics::seen_in_camera(
                pose,
                p3d,
                params.target_cover.as_ref(),
            );
            if let Some(projected) = camera.camera.project_point(&p_cam) {
                let err = (projected - *p2d).norm();
                view_reproj_sum += err;
                view_reproj_count += 1;
            }
        }

        let view_reproj_mean = if view_reproj_count > 0 {
            view_reproj_sum / view_reproj_count as f64
        } else {
            0.0
        };
        per_view_reproj_errors.push(view_reproj_mean);
        total_reproj_sum += view_reproj_sum;
        total_reproj_count += view_reproj_count;

        let mut view_laser_sum = 0.0;
        let mut view_laser_count = 0usize;
        for laser_pixel in &view.meta.laser_pixels {
            let pixel = [laser_pixel.x, laser_pixel.y];
            // A line on the pattern under a cover, or of a bent sheet,
            // moves the plane's distance per pixel; undefined, it scores as
            // the cores do.
            let offset =
                camera.sheet_offset(&surface, pose_vec.as_view(), &params.laser_plane, pixel);
            let residual = match offset {
                None => 1.0e6,
                Some(offset) => {
                    let distance = DVector::from_element(1, plane_distance[0] + offset);
                    match residual_type {
                        LaserlineResidualType::PointToPlane => laser_point_to_plane_core(
                            &camera.blocks(),
                            pose_vec.as_view(),
                            plane_normal.as_view(),
                            distance.as_view(),
                            pixel,
                            1.0,
                        )[0],
                        LaserlineResidualType::LineDistNormalized => laser_line_dist_core(
                            &camera.blocks(),
                            pose_vec.as_view(),
                            plane_normal.as_view(),
                            distance.as_view(),
                            pixel,
                            1.0,
                        )[0],
                    }
                }
            };
            view_laser_sum += residual.abs();
            view_laser_count += 1;
        }

        let view_laser_mean = if view_laser_count > 0 {
            view_laser_sum / view_laser_count as f64
        } else {
            0.0
        };
        per_view_laser_errors.push(view_laser_mean);
        total_laser_sum += view_laser_sum;
        total_laser_count += view_laser_count;
    }

    if total_reproj_count == 0 {
        return Err(Error::invalid_input(
            "no valid reprojection errors for stats",
        ));
    }
    if total_laser_count == 0 {
        return Err(Error::invalid_input("no laser pixels for stats"));
    }

    Ok(LaserlineStats {
        mean_reproj_error: total_reproj_sum / total_reproj_count as f64,
        mean_laser_error: total_laser_sum / total_laser_count as f64,
        per_view_reproj_errors,
        per_view_laser_errors,
    })
}

/// Per-pixel laser residual records and per-view projected laser lines.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LaserResidualRecords {
    /// One record per laser pixel, view-major.
    pub features: Vec<vision_calibration_core::LaserFeatureResidual>,
    /// The projected laser line of each view with laser pixels.
    pub lines: Vec<vision_calibration_core::LaserLineTrace>,
}

/// Compute per-pixel laser residual records for every laser observation in the
/// dataset, indexed view-major, and each view's projected laser line.
///
/// With a cover in `params` the laser line lies on its top surface, or with
/// a laser apex on the pattern under it. For each `(view, laser_pixel)` in
/// the dataset the record carries:
/// - `residual_m`: signed point-to-plane distance in meters between the
///   back-projected ray's target-plane point and the laser plane (`None`
///   when the ray does not meet the target plane); for a line on the
///   pattern under a cover, of the point where the light seen at the pixel
///   entered the cover; from the bent sheet when the plane has a bend.
/// - `residual_px`: the line-distance residual the laser solve minimizes
///   (`None` when the laser and target planes have no line in common).
///
/// Records carry `camera = 0` (single-camera problem). Iteration order: outer
/// = view, inner = pixel index in `view.meta.laser_pixels`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `dataset.num_views() != params.poses.len()`
/// or the camera has a general homography sensor.
pub fn compute_laserline_feature_residuals(
    dataset: &LaserlineDataset,
    params: &LaserlineParams,
) -> Result<LaserResidualRecords, Error> {
    if dataset.num_views() != params.cam_se3_target.len() {
        return Err(Error::invalid_input(format!(
            "dataset has {} views but {} poses",
            dataset.num_views(),
            params.cam_se3_target.len()
        )));
    }

    let camera = LaserCameraModel::new(&params.camera)?;
    let mut out = LaserResidualRecords::default();
    for (view_idx, view) in dataset.views.iter().enumerate() {
        camera.view_residuals(
            &params.laser_surface(view_idx),
            &params.laser_plane,
            &view.meta.laser_pixels,
            (view_idx, 0),
            &mut out,
        );
    }
    Ok(out)
}

/// One camera of a laser problem, both as a projection model and as the
/// packed parameter blocks the laser residual kernels take.
pub(crate) struct LaserCameraModel {
    camera: CameraModel,
    spec: CameraModelSpec,
    blocks: Vec<DVector<f64>>,
}

/// Points sampled along a view's projected laser line.
const LASER_LINE_SAMPLES: usize = 33;

impl LaserCameraModel {
    /// The laser model of `camera`, in its own model.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a general homography sensor (no camera
    /// model describes it).
    pub(crate) fn new(camera: &CameraParams) -> Result<Self, Error> {
        let spec = camera_spec(camera)?;
        let model = camera
            .build()
            .map_err(|e| Error::invalid_input(format!("camera model: {e}")))?;
        Ok(Self {
            camera: model,
            spec,
            blocks: camera_block_values(camera),
        })
    }

    /// The camera's blocks, as the residual kernels take them.
    fn blocks(&self) -> CameraBlocks<'_, f64> {
        CameraBlocks::split(self.spec, &self.blocks).0
    }

    /// How far the laser plane's distance moves for the point of the sheet
    /// seen at `pixel` ([`sheet_plane_offset`]): zero unless the line
    /// scatters on the pattern under a cover or the sheet is bent, `None`
    /// where that is undefined.
    fn sheet_offset(
        &self,
        surface: &LaserLineSurface,
        surface_pose: nalgebra::DVectorView<'_, f64>,
        plane: &LaserPlane,
        pixel: [f64; 2],
    ) -> Option<f64> {
        let bend = plane.bend().map(|bend| BendTerm {
            kappa: bend.bend_rad(),
            shape: bend.shape().map(LaserShape::coefficients_rad),
            data: sheet_bend(bend),
        });
        if surface.pattern.is_none() && bend.is_none() {
            return Some(0.0);
        }
        sheet_plane_offset(
            &self.blocks(),
            surface_pose,
            normal_to_dvec(plane).as_view(),
            distance_to_dvec(plane).as_view(),
            pixel,
            surface.pattern.as_ref(),
            bend.as_ref(),
        )
    }

    /// Append the records of one view's laser pixels and its projected laser
    /// line; `slot` is `(view, camera)`. `surface` is the surface the line
    /// is modelled on (the target's, its cover's top surface, or the pattern
    /// under the cover).
    pub(crate) fn view_residuals(
        &self,
        surface: &LaserLineSurface,
        plane: &LaserPlane,
        pixels: &[Pt2],
        slot: (usize, usize),
        out: &mut LaserResidualRecords,
    ) {
        let (pose, camera) = slot;
        let cam_se3_target = &surface.pose;
        let pose_vec = iso3_to_se3_dvec(cam_se3_target);
        let normal = normal_to_dvec(plane);
        let distance = distance_to_dvec(plane);
        let mut points = Vec::with_capacity(pixels.len());
        let mut offsets = Vec::new();
        let mut moved = Vec::new();
        for (feature, px) in pixels.iter().enumerate() {
            let point = target_plane_point(&self.camera, cam_se3_target, px);
            let offset = self.sheet_offset(surface, pose_vec.as_view(), plane, [px.x, px.y]);
            let mut residual = vision_calibration_core::LaserFeatureResidual::default();
            residual.view = pose;
            residual.camera = camera;
            residual.feature = feature;
            residual.observed_px = [px.x, px.y];
            // The offset carries the bend: the point is measured against
            // the plane alone.
            residual.residual_m = point
                .zip(offset)
                .map(|(p, offset)| plane.normal().dot(&p.coords) + plane.distance() + offset);
            // The solver's residual is signed (smooth through zero); the
            // exported record is its magnitude.
            residual.residual_px = offset.and_then(|offset| {
                let distance = DVector::from_element(1, distance[0] + offset);
                laser_line_distance(
                    &self.blocks(),
                    pose_vec.as_view(),
                    normal.as_view(),
                    distance.as_view(),
                    [px.x, px.y],
                )
                .map(f64::abs)
            });
            out.features.push(residual);
            points.extend(point);
            offsets.extend(offset);
            moved.extend(point.zip(offset));
        }
        if plane.bend().is_some() {
            if let Some(points_px) = self.bent_line_px(cam_se3_target, plane, moved) {
                out.lines.push(line_trace(pose, camera, points_px));
            }
            return;
        }
        // The traced line: the plane's on the surface. Under a cover the
        // stripe is seen where the plane, moved by the view's mean offset,
        // meets the top surface (the offset varies little along a stripe).
        let seen_plane = (!offsets.is_empty())
            .then(|| offsets.iter().sum::<f64>() / offsets.len() as f64)
            .filter(|mean| *mean != 0.0)
            .and_then(|mean| {
                LaserPlane::new(plane.normal().into_inner(), plane.distance() + mean).ok()
            });
        let plane = seen_plane.as_ref().unwrap_or(plane);
        if let Some(points_px) = self.laser_line_px(cam_se3_target, plane, &points) {
            out.lines.push(line_trace(pose, camera, points_px));
        }
    }

    /// The line a bent sheet draws on the target plane, projected into the
    /// image and sampled over the extent of `moved`: the laser pixels' points
    /// on the target plane (camera frame), each with how far the plane's
    /// distance moves there ([`Self::sheet_offset`]). `None` as for
    /// [`Self::laser_line_px`].
    fn bent_line_px(
        &self,
        cam_se3_target: &Iso3,
        plane: &LaserPlane,
        moved: Vec<(nalgebra::Point3<f64>, f64)>,
    ) -> Option<Vec<[f64; 2]>> {
        let target_normal = cam_se3_target.rotation * Vector3::z();
        let normal = plane.normal().into_inner();
        let along = normal.cross(&target_normal).try_normalize(1.0e-12)?;
        // Across the line, on the target: the plane's distance changes by
        // `rate` per metre.
        let across = target_normal.cross(&along);
        let rate = normal.dot(&across);
        // Each point moved across onto the line, with its place along it.
        let mut on_line: Vec<(f64, Vector3<f64>)> = moved
            .into_iter()
            .map(|(p, offset)| {
                let off = normal.dot(&p.coords) + plane.distance() + offset;
                let p = p.coords - across * (off / rate);
                (p.dot(&along), p)
            })
            .collect();
        on_line.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (lo, hi) = (on_line.first()?.0, on_line.last()?.0);
        let step = (hi - lo) / (LASER_LINE_SAMPLES - 1) as f64;
        let points_px: Vec<[f64; 2]> = (0..LASER_LINE_SAMPLES)
            .filter_map(|i| {
                let s = lo + step * i as f64;
                let next = on_line.partition_point(|(at, _)| *at < s);
                let (a, b) = (
                    &on_line[next.saturating_sub(1)],
                    &on_line[next.min(on_line.len() - 1)],
                );
                let span = b.0 - a.0;
                let t = if span > 0.0 { (s - a.0) / span } else { 0.0 };
                let p = a.1 + (b.1 - a.1) * t;
                let px = self.camera.project_point(&nalgebra::Point3::from(p))?;
                Some([px.x, px.y])
            })
            .collect();
        (points_px.len() >= 2).then_some(points_px)
    }

    /// The laser plane's line on the target plane, projected into the image
    /// and sampled over the extent of `points` (the laser pixels' points on
    /// the target plane, camera frame). `None` if the planes are parallel or
    /// fewer than two samples project.
    fn laser_line_px(
        &self,
        cam_se3_target: &Iso3,
        plane: &LaserPlane,
        points: &[nalgebra::Point3<f64>],
    ) -> Option<Vec<[f64; 2]>> {
        use nalgebra::Vector3;

        let target_normal = cam_se3_target.rotation * Vector3::z_axis().into_inner();
        let target_d = -target_normal.dot(&cam_se3_target.translation.vector);
        let laser_normal = plane.normal().into_inner();
        let direction = laser_normal.cross(&target_normal);
        if direction.norm() < 1.0e-12 {
            return None;
        }
        let direction = direction.normalize();
        let origin = line_origin(
            &laser_normal,
            plane.distance(),
            &target_normal,
            target_d,
            &direction,
        )?;
        let (lo, hi) = points
            .iter()
            .map(|p| (p.coords - origin).dot(&direction))
            .fold(None, |range: Option<(f64, f64)>, s| {
                Some(range.map_or((s, s), |(lo, hi)| (lo.min(s), hi.max(s))))
            })?;
        let step = (hi - lo) / (LASER_LINE_SAMPLES - 1) as f64;
        let points_px: Vec<[f64; 2]> = (0..LASER_LINE_SAMPLES)
            .filter_map(|i| {
                let p = nalgebra::Point3::from(origin + direction * (lo + step * i as f64));
                self.camera.project_point(&p).map(|px| [px.x, px.y])
            })
            .collect();
        (points_px.len() >= 2).then_some(points_px)
    }
}

/// The projected laser line of camera `camera` in view `view`.
fn line_trace(
    view: usize,
    camera: usize,
    points_px: Vec<[f64; 2]>,
) -> vision_calibration_core::LaserLineTrace {
    let mut line = vision_calibration_core::LaserLineTrace::default();
    line.view = view;
    line.camera = camera;
    line.points_px = points_px;
    line
}

/// The factor data of `bend`.
fn sheet_bend(bend: &LaserBend) -> SheetBend {
    SheetBend {
        apex: bend.apex(),
        gradient: bend.gradient(),
        shape: bend.shape().map(|shape| SheetFan {
            middle: shape.middle(),
            half_angle_rad: shape.half_angle_rad(),
        }),
    }
}

/// The largest standard deviation of a bend, radians, that is still
/// estimated: three of them are the largest bend a laser plane admits
/// ([`LaserBend::MAX_BEND_RAD`]).
///
/// The fan's width sets it: the arch a bend draws grows with the square of
/// the angle, so on a narrow fan only an absurd bend shows. Above the limit
/// the lines cannot tell any admissible bend from none. The limit does not
/// protect the points measured on the calibrated part of the line, and need
/// not: an error of the bend moves them by no more than the pixels' own
/// error, whatever the fan's width, because the same lines that leave the
/// bend uncertain bound its effect there.
///
/// The deviation counts each line as one measurement, as uncertain as its
/// pixels scatter, because the errors along a line (speckle, the
/// extraction, the lens) are correlated: hundreds of pixels of one line are
/// not hundreds of measurements of its shape.
const MAX_BEND_SIGMA_RAD: f64 = LaserBend::MAX_BEND_RAD / 3.0;

/// The largest standard deviation of a coefficient of a sheet's shape,
/// radians, that is still estimated, by the rule of [`MAX_BEND_SIGMA_RAD`].
const MAX_SHAPE_SIGMA_RAD: f64 = LaserShape::MAX_COEFFICIENT_RAD / 3.0;

/// The lines that must cross every part of the fan a shape is given over.
///
/// The shape is fitted along the line, so where one line alone shows a part
/// of the fan its own errors, correlated along it, become the shape. The fan
/// ends where fewer lines reach, and the shape is held constant from there.
/// In simulations of a flat sheet, a fan that ended at the outermost line made
/// the shape's points up to 1.6 times as wrong as the bend's. A fan three
/// lines reach made them 1.0 to 1.2 times as wrong when three or more lines
/// span it, and up to 1.4 times when most lines end well inside it.
const MIN_SHAPE_LINES: usize = 3;

/// The equal parts of the fan the lines are counted in. A gap is noticed for
/// certain from two parts on, a quarter of the fan, which is about half the
/// shortest wave of the polynomials.
const SHAPE_FAN_PARTS: usize = 8;

/// The fan `(middle, half)`, radians, over which a shape is fitted to lines
/// whose points are seen at the angles `lines`: from the third line start to
/// the third-last line end ([`MIN_SHAPE_LINES`]).
///
/// A few points of a line far beyond its body (a reflection, a piece of
/// another surface) can put an end where hardly a line is. An end whose part
/// of the fan too few lines cross moves in to the lines before that part.
///
/// # Errors
///
/// The number of lines that cross the least covered part of the fan, when it
/// is below [`MIN_SHAPE_LINES`]: a gap inside the fan, which is not bridged.
fn shape_fan(lines: &[Vec<f64>]) -> Result<(f64, f64), usize> {
    // The part of the lines looked at: the ends that moved in are outside.
    let (mut from, mut to) = (f64::NEG_INFINITY, f64::INFINITY);
    loop {
        let ends = |of: fn(f64, f64) -> f64| {
            let inside = |l: &Vec<f64>| {
                let inside = l.iter().copied().filter(|a| (from..=to).contains(a));
                inside.reduce(of)
            };
            let mut ends: Vec<f64> = lines.iter().filter_map(inside).collect();
            ends.sort_by(f64::total_cmp);
            ends
        };
        let (starts, stops) = (ends(f64::min), ends(f64::max));
        if starts.len() < MIN_SHAPE_LINES {
            return Err(starts.len());
        }
        let low = starts[MIN_SHAPE_LINES - 1];
        let high = stops[stops.len() - MIN_SHAPE_LINES];
        if low >= high {
            // No angle is between the ends of three lines.
            return Err(MIN_SHAPE_LINES - 1);
        }
        let edge = |i: usize| low + (high - low) * i as f64 / SHAPE_FAN_PARTS as f64;
        let crossing: [usize; SHAPE_FAN_PARTS] = std::array::from_fn(|part| {
            let part = edge(part)..=edge(part + 1);
            let crosses = |line: &&Vec<f64>| line.iter().any(|a| part.contains(a));
            lines.iter().filter(crosses).count()
        });
        let least = crossing.into_iter().min().unwrap_or(0);
        if least >= MIN_SHAPE_LINES {
            return Ok((0.5 * (low + high), 0.5 * (high - low)));
        } else if crossing[SHAPE_FAN_PARTS - 1] < MIN_SHAPE_LINES {
            to = edge(SHAPE_FAN_PARTS - 1);
        } else if crossing[0] < MIN_SHAPE_LINES {
            from = edge(1);
        } else {
            return Err(least);
        }
    }
}

/// The bend a solve starts from: none, from the apex `apex`, with the
/// gradient of the least-squares fit of `|q|` by `g · q` over the laser
/// points at the initial plane, so the estimated plane stays the one closest
/// to the sheet ([`LaserBend`]). With `shape` it carries a [`LaserShape`] of
/// zero coefficients over the fan the lines cover ([`shape_fan`]).
///
/// # Errors
///
/// [`Error::InvalidInput`] for an apex that is not finite, and
/// [`Error::BendUndetermined`] or [`Error::ShapeUndetermined`] (their camera
/// 0) when the lines do not determine a bend ([`MAX_BEND_SIGMA_RAD`]) or a
/// shape ([`MIN_SHAPE_LINES`], [`MAX_SHAPE_SIGMA_RAD`]).
fn initial_bend(
    dataset: &LaserlineDataset,
    initial: &LaserlineParams,
    apex: [f64; 3],
    shape: bool,
) -> Result<LaserBend, Error> {
    /// Half the pixel step of the differences that turn a pixel into a
    /// distance from the plane.
    const HALF_STEP_PX: f64 = 0.5;

    if !apex.iter().all(|v| v.is_finite()) {
        return Err(Error::invalid_input(format!(
            "a laser's apex must be finite, got {apex:?}"
        )));
    }
    let camera = LaserCameraModel::new(&initial.camera)?;
    let blocks = camera.blocks();
    let (normal, distance) = (
        initial.laser_plane.normal().into_inner(),
        initial.laser_plane.distance(),
    );
    let (normal_vec, distance_vec) = (
        normal_to_dvec(&initial.laser_plane),
        distance_to_dvec(&initial.laser_plane),
    );
    let apex_vec = Vector3::from(apex);
    let foot = apex_vec - normal * (normal.dot(&apex_vec) + distance);
    // Two axes in the plane.
    let e1 = normal.cross(&Vector3::ith(normal.iamin(), 1.0)).normalize();
    let e2 = normal.cross(&e1);

    /// A laser point: from the apex's foot along the plane's axes, its
    /// distance off the plane, and how far off a pixel across the line
    /// reaches.
    struct Point {
        q: Vector2<f64>,
        off_plane: f64,
        metres_per_px: f64,
        view: usize,
    }
    let mut points = Vec::new();
    for (view_idx, view) in dataset.views.iter().enumerate() {
        let surface = initial.laser_surface(view_idx);
        let pose = iso3_to_se3_dvec(&surface.pose);
        let at = |u: f64, v: f64| {
            sheet_point(
                &blocks,
                pose.as_view(),
                normal_vec.as_view(),
                distance_vec.as_view(),
                [u, v],
                surface.pattern.as_ref(),
            )
            .map(|point| point.in_camera())
        };
        for (i, px) in view.meta.laser_pixels.iter().enumerate() {
            if view.meta.laser_weight(i) == 0.0 {
                continue;
            }
            let off_plane = |u: f64, v: f64| at(u, v).map(|p| normal.dot(&p));
            let h = HALF_STEP_PX;
            let (Some(p), Some(right), Some(left), Some(below), Some(above)) = (
                at(px.x, px.y),
                off_plane(px.x + h, px.y),
                off_plane(px.x - h, px.y),
                off_plane(px.x, px.y + h),
                off_plane(px.x, px.y - h),
            ) else {
                continue;
            };
            let metres_per_px = (right - left).hypot(below - above) / (2.0 * h);
            let from_foot = p - foot;
            let q = Vector2::new(e1.dot(&from_foot), e2.dot(&from_foot));
            if q.iter().all(|v| v.is_finite()) && metres_per_px.is_finite() && metres_per_px > 0.0 {
                points.push(Point {
                    q,
                    off_plane: normal.dot(&from_foot),
                    metres_per_px,
                    view: view_idx,
                });
            }
        }
    }

    let undetermined = |sigma_rad: f64| Error::BendUndetermined {
        camera: 0,
        sigma_rad,
        max_rad: MAX_BEND_SIGMA_RAD,
    };
    let (mut qq, mut qr) = (Matrix2::zeros(), Vector2::zeros());
    for p in &points {
        qq += p.q * p.q.transpose();
        qr += p.q * p.q.norm();
    }
    let gradient = qq
        .try_inverse()
        .map(|inverse| inverse * qr)
        .filter(|g| g.iter().all(|v| v.is_finite()))
        .ok_or_else(|| undetermined(f64::INFINITY))?;

    // The lines are fitted, in pixels, by the plane's change (two tilts and
    // an offset) and the bend, each with the weight of one measurement.
    let scale = (qq.trace() / points.len() as f64).sqrt();
    let mut count = vec![0usize; dataset.num_views()];
    for p in &points {
        count[p.view] += 1;
    }
    let bend_row = |p: &Point| {
        let bend = p.q.norm() - gradient.dot(&p.q);
        Vector4::new(p.q.x / scale, p.q.y / scale, 1.0, bend / scale) / p.metres_per_px
    };
    let line = |p: &Point| (p.off_plane / p.metres_per_px, 1.0 / count[p.view] as f64);
    let sigma = line_fit_sigma(points.iter().map(|p| (bend_row(p), line(p))), 3) / scale;
    if sigma.is_nan() || sigma >= MAX_BEND_SIGMA_RAD {
        return Err(undetermined(sigma));
    }
    let bend = LaserBend::new(apex, (e1 * gradient.x + e2 * gradient.y).into(), 0.0)?;
    if !shape {
        return Ok(bend);
    }

    let undetermined = |lines: usize, sigma_rad: f64| Error::ShapeUndetermined {
        camera: 0,
        lines,
        min_lines: MIN_SHAPE_LINES,
        sigma_rad,
        max_rad: MAX_SHAPE_SIGMA_RAD,
    };
    // Angles from the points' mean direction: no fan reaches around the apex.
    let toward = points.iter().fold(Vector2::zeros(), |sum, p| sum + p.q);
    let angle = |q: &Vector2<f64>| toward.perp(q).atan2(toward.dot(q));
    let mut angles = vec![Vec::new(); dataset.num_views()];
    for p in &points {
        angles[p.view].push(angle(&p.q));
    }
    let (middle, half) = shape_fan(&angles).map_err(|lines| undetermined(lines, f64::INFINITY))?;
    let shape_row = |p: &Point| {
        let t = ((angle(&p.q) - middle) / half).clamp(-1.0, 1.0);
        let r = p.q.norm() / scale / p.metres_per_px;
        let (bend, shape) = (bend_row(p), laser_shape_basis(&t));
        SVector::<f64, 8>::from_fn(|i, _| if i < 4 { bend[i] } else { r * shape[i - 4] })
    };
    let sigma = line_fit_sigma(points.iter().map(|p| (shape_row(p), line(p))), 4) / scale;
    if sigma.is_nan() || sigma >= MAX_SHAPE_SIGMA_RAD {
        return Err(undetermined(MIN_SHAPE_LINES, sigma));
    }
    let toward = toward.normalize();
    let (sin, cos) = middle.sin_cos();
    let middle = Vector2::new(
        toward.x * cos - toward.y * sin,
        toward.y * cos + toward.x * sin,
    );
    let middle = (e1 * middle.x + e2 * middle.y).normalize();
    Ok(bend.with_shape(LaserShape::new(middle.into(), half, [0.0; 4])?))
}

/// The largest standard deviation of the parameters from `first` on in the
/// least-squares fit of `rows`, each `(its derivatives, (its value, its
/// weight))`: the weighted normal matrix's inverse times the rows' scatter
/// about the fit. Infinite when the rows leave a parameter free.
fn line_fit_sigma<const N: usize>(
    rows: impl Iterator<Item = (SVector<f64, N>, (f64, f64))> + Clone,
    first: usize,
) -> f64 {
    /// The standard deviation of a normal variable over its median absolute
    /// deviation.
    const MAD_TO_SIGMA: f64 = 1.4826;

    let (mut normal_matrix, mut rhs) = (SMatrix::<f64, N, N>::zeros(), SVector::zeros());
    for (a, (value, weight)) in rows.clone() {
        normal_matrix += a * a.transpose() * weight;
        rhs += a * (weight * value);
    }
    let Some(inverse) = normal_matrix.cholesky().map(|c| c.inverse()) else {
        return f64::INFINITY;
    };
    // What is left of rounding when the others explain a parameter.
    if (first..N).any(|i| inverse[(i, i)] * normal_matrix[(i, i)] >= 1e12) {
        return f64::INFINITY;
    }
    let solution = inverse * rhs;
    // The scatter of the pixels about the fit; a median, so stray pixels do
    // not count as noise.
    let mut scatter: Vec<f64> = rows
        .map(|(a, (value, _))| (value - a.dot(&solution)).abs())
        .collect();
    scatter.sort_by(f64::total_cmp);
    let largest = (first..N).fold(0.0, |max: f64, i| max.max(inverse[(i, i)]));
    MAD_TO_SIGMA * scatter[scatter.len() / 2] * largest.sqrt()
}

/// Back-project a laser pixel and intersect its ray with the target plane
/// (z = 0 in the target frame); the point in the camera frame. `None` if the
/// ray is parallel to the plane or meets it behind the camera.
fn target_plane_point(
    camera: &CameraModel,
    cam_se3_target: &Iso3,
    px: &Pt2,
) -> Option<nalgebra::Point3<f64>> {
    use nalgebra::Point3;

    let ray = camera.backproject_pixel(px);
    let ray_dir_camera = ray.direction.normalize();
    let target_se3_cam = cam_se3_target.inverse();
    let ray_origin_target = target_se3_cam.transform_point(&Point3::from(ray.origin));
    let ray_dir_target = target_se3_cam.rotation.transform_vector(&ray_dir_camera);
    if ray_dir_target.z.abs() < 1.0e-12 {
        return None;
    }
    let t = -ray_origin_target.z / ray_dir_target.z;
    if t < 0.0 {
        return None;
    }
    Some(cam_se3_target.transform_point(&(ray_origin_target + ray_dir_target * t)))
}

/// Find a particular point on the line of intersection of two planes
/// `n1 · p = -d1` and `n2 · p = -d2`, given the line direction `v`.
fn line_origin(
    n1: &nalgebra::Vector3<f64>,
    d1: f64,
    n2: &nalgebra::Vector3<f64>,
    d2: f64,
    v: &nalgebra::Vector3<f64>,
) -> Option<nalgebra::Vector3<f64>> {
    use nalgebra::Vector3;
    let abs_v = [v.x.abs(), v.y.abs(), v.z.abs()];
    let axis = abs_v
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)?;
    match axis {
        2 => solve_2x2(n1.x, n1.y, -d1, n2.x, n2.y, -d2).map(|(x, y)| Vector3::new(x, y, 0.0)),
        1 => solve_2x2(n1.x, n1.z, -d1, n2.x, n2.z, -d2).map(|(x, z)| Vector3::new(x, 0.0, z)),
        _ => solve_2x2(n1.y, n1.z, -d1, n2.y, n2.z, -d2).map(|(y, z)| Vector3::new(0.0, y, z)),
    }
}

fn solve_2x2(a00: f64, a01: f64, b0: f64, a10: f64, a11: f64, b1: f64) -> Option<(f64, f64)> {
    let det = a00 * a11 - a01 * a10;
    if det.abs() < 1.0e-12 {
        return None;
    }
    Some(((b0 * a11 - a01 * b1) / det, (a00 * b1 - b0 * a10) / det))
}

/// Extract solution from backend result.
fn extract_solution(
    ir: &ProblemIR,
    solution: crate::backend::BackendSolution,
    spec: CameraModelSpec,
    num_poses: usize,
    initial: &LaserlineParams,
) -> Result<LaserlineEstimate, Error> {
    let camera = unpack_camera(&solution.params, spec, None)?;

    let mut poses = Vec::new();
    for i in 0..num_poses {
        let name = format!("pose/{i}");
        let pose_vec = solution
            .params
            .get(&name)
            .ok_or_else(|| Error::numerical(format!("missing {} in solution", name)))?;
        poses.push(se3_dvec_to_iso3(pose_vec.as_view())?);
    }

    let normal_name = "plane_n".to_owned();
    let distance_name = "plane_d".to_owned();
    let plane_normal = solution
        .params
        .get(&normal_name)
        .ok_or_else(|| Error::numerical(format!("missing {} in solution", normal_name)))?;
    let plane_distance = solution
        .params
        .get(&distance_name)
        .ok_or_else(|| Error::numerical(format!("missing {} in solution", distance_name)))?;

    let mut plane = plane_from_split_dvec(plane_normal.as_view(), plane_distance.as_view())?;
    if let Some(start) = initial.laser_plane.bend() {
        let kappa = solution
            .params
            .get(PLANE_BEND_BLOCK)
            .ok_or_else(|| Error::numerical(format!("missing {PLANE_BEND_BLOCK} in solution")))?[0];
        // The gradient is a vector in the plane; the solve turned the plane
        // under it a little. Its part `e` along the normal belongs to the
        // left side of `n · q = κ (|q| − g · q)`: dividing by `1 + κ e` names
        // the same sheet with the gradient in the plane.
        let normal = plane.normal().into_inner();
        let gradient = Vector3::from(start.gradient());
        let along = normal.dot(&gradient);
        let gradient = gradient - normal * along;
        let divisor = 1.0 + kappa * along;
        let mut bend =
            LaserBend::new(start.apex(), gradient.into(), kappa / divisor).map_err(|e| {
                Error::numerical(format!("the estimated bend of the laser's sheet: {e}"))
            })?;
        if let Some(start) = start.shape() {
            let shape = solution
                .params
                .get(PLANE_SHAPE_BLOCK)
                .ok_or_else(|| Error::numerical("missing the laser sheet's shape in solution"))?;
            // The same division; and the fan's middle in the plane, which
            // leaves every angle in it as it was.
            let middle = Vector3::from(start.middle());
            let middle = (middle - normal * normal.dot(&middle)).normalize();
            let coefficients = std::array::from_fn(|k| shape[k] / divisor);
            let shape = LaserShape::new(middle.into(), start.half_angle_rad(), coefficients)
                .map_err(|e| {
                    Error::numerical(format!("the estimated shape of the laser's sheet: {e}"))
                })?;
            bend = bend.with_shape(shape);
        }
        plane = plane.with_bend(bend)?;
    }

    let labels: Vec<_> = ir
        .params
        .iter()
        .map(|block| uncertainty::planar_block_labels(block, spec))
        .collect();
    Ok(LaserlineEstimate {
        params: LaserlineParams::new(camera, poses, plane)?
            .with_target_cover(initial.target_cover)
            .with_laser_apex(initial.laser_apex),
        uncertainty: uncertainty::labelled(ir, &solution.uncertainty, &solution.noise, &labels),
        report: solution.solve_report,
    })
}

/// Optimize laserline calibration with joint bundle adjustment.
///
/// This function jointly optimizes the camera (its parameters not held by
/// `opts.fix`), camera-to-target poses, and laser plane parameters using both
/// calibration feature observations and laser line observations. The camera
/// model is the one `initial.camera` holds: any distortion kind, and an
/// identity or Scheimpflug sensor.
///
/// # Errors
///
/// Returns [`Error`] if the camera has a general homography sensor, a fix
/// list names a parameter the model does not have, the line-distance
/// residual is asked of a projection that bends lines, a bend is asked of a
/// held plane or of lines that do not determine it
/// ([`Error::BendUndetermined`]), a shape is asked without a bend or of lines
/// that do not determine it ([`Error::ShapeUndetermined`]), or IR construction or the solver backend
/// fails.
///
/// # Example
///
/// ```ignore
/// use vision_calibration_optim::*;
///
/// let initial = LaserlineParams::new(camera, poses, plane)?;
/// let opts = LaserlineSolveOptions::default();
/// let backend_opts = BackendSolveOptions::default();
///
/// let result = optimize_laserline(&dataset, &initial, &opts, &backend_opts)?;
/// println!(
///     "Laser plane: normal={:?}, distance={}",
///     result.params.plane.normal(),
///     result.params.plane.distance()
/// );
/// ```
pub fn optimize_laserline(
    dataset: &LaserlineDataset,
    initial: &LaserlineParams,
    opts: &LaserlineSolveOptions,
    backend_opts: &BackendSolveOptions,
) -> Result<LaserlineEstimate, Error> {
    let spec = camera_spec(&initial.camera)?;
    let mut initial = initial.clone();
    if !opts.fix_plane {
        initial.laser_plane = initial.laser_plane.without_bend();
    }
    if opts.estimate_shape && opts.bend_apex.is_none() {
        return Err(Error::invalid_input(
            "the shape of a laser's sheet is estimated beside its bend: state the bend's apex",
        ));
    }
    if let Some(apex) = opts.bend_apex {
        if opts.fix_plane {
            return Err(Error::invalid_input(
                "the bend of a laser plane that is held fixed cannot be estimated",
            ));
        }
        // The checks of the IR, before the bend's start reads the views.
        build_laserline_ir(dataset, &initial, opts)?;
        let bend = initial_bend(dataset, &initial, apex, opts.estimate_shape)?;
        initial.laser_plane = initial.laser_plane.with_bend(bend)?;
    }
    let (ir, initial_map) = build_laserline_ir(dataset, &initial, opts)?;
    let solution = backend::solve(&ir, &initial_map, backend_opts)?;
    extract_solution(&ir, solution, spec, dataset.num_views(), &initial)
}

/// A parameter a laser plane was solved with held fixed, as a column of
/// [`PlaneSensitivity`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HeldParameter {
    /// A camera parameter, by its label (`fx`, `k1`, `tilt_x`).
    Camera(String),
    /// Coordinate `index` (`rx ry rz tx ty tz`) of the right-perturbation
    /// tangent of view `view`'s `cam_se3_target`.
    Pose { view: usize, index: usize },
    /// The thickness of the target's cover.
    CoverThickness,
}

/// How a laser plane solved with its camera and target poses held fixed
/// moves with them: `∂(nx, ny, nz, d)/∂c`, 4 × the held parameters, with a
/// fifth row for the bend of a plane that has one and four more for its
/// shape.
pub(crate) struct PlaneSensitivity {
    pub columns: Vec<HeldParameter>,
    pub matrix: nalgebra::DMatrix<f64>,
}

/// The sensitivity of the plane of a solve at `params` (with `opts`, which
/// held the camera and every pose fixed) to the camera parameters `camera`
/// names, the poses of the views `pose` names and, `cover`, the cover's
/// thickness, as consider parameters ([`covariance::consider_sensitivity`]).
///
/// [`covariance::consider_sensitivity`]: crate::backend::covariance::consider_sensitivity
pub(crate) fn plane_sensitivity(
    dataset: &LaserlineDataset,
    params: &LaserlineParams,
    opts: &LaserlineSolveOptions,
    camera: impl Fn(&str) -> bool,
    pose: impl Fn(usize) -> bool,
    cover: bool,
) -> Result<PlaneSensitivity, Error> {
    use crate::backend::covariance::{self, Coordinate};

    let spec = camera_spec(&params.camera)?;
    let (mut ir, values) = build_laserline_ir(dataset, params, opts)?;
    let mut consider = Vec::new();
    let mut columns = Vec::new();
    for (block, param) in ir.params.iter_mut().enumerate() {
        if let Some(labels) =
            crate::params::camera::camera_block_labels(&param.name, spec, str::to_string)
        {
            let held: Vec<usize> = (0..param.dim)
                .filter(|&i| !camera(&labels.coordinates[i]))
                .collect();
            param.fixed = FixedMask::fix_indices(&held);
            for (index, label) in labels.coordinates.into_iter().enumerate() {
                if !held.contains(&index) {
                    consider.push(Coordinate { block, index });
                    columns.push(HeldParameter::Camera(label));
                }
            }
        } else if let Some(view) = param
            .name
            .strip_prefix("pose/")
            .and_then(|v| v.parse::<usize>().ok())
            && pose(view)
        {
            param.fixed = FixedMask::all_free();
            for index in 0..6 {
                consider.push(Coordinate { block, index });
                columns.push(HeldParameter::Pose { view, index });
            }
        } else if cover && param.name == COVER_BLOCK {
            param.fixed = FixedMask::all_free();
            consider.push(Coordinate { block, index: 0 });
            columns.push(HeldParameter::CoverThickness);
        }
    }
    let raw = backend::raw_linearization(&ir, &values)?
        .ok_or_else(|| Error::numerical("the plane's linearization has no columns"))?;
    let (rows, s) = covariance::consider_sensitivity(&ir, &values, &raw, &consider)?;
    let block_of = |name: &str| ir.params.iter().position(|p| p.name == name);
    let (normal, distance) = (block_of("plane_n"), block_of("plane_d"));
    let bend = block_of(PLANE_BEND_BLOCK);
    let shape = block_of(PLANE_SHAPE_BLOCK);
    let size = 4 + usize::from(bend.is_some()) + 4 * usize::from(shape.is_some());
    let mut matrix = nalgebra::DMatrix::zeros(size, consider.len());
    for (r, c) in rows.iter().enumerate() {
        let at = match Some(c.block) {
            b if b == normal => c.index,
            b if b == distance => 3,
            b if b == bend => 4,
            b if b == shape => 5 + c.index,
            _ => {
                return Err(Error::numerical(
                    "the plane's solve has free coordinates besides the plane",
                ));
            }
        };
        matrix.row_mut(at).copy_from(&s.row(r));
    }
    Ok(PlaneSensitivity { columns, matrix })
}

/// Build IR for laserline bundle adjustment.
fn build_laserline_ir(
    dataset: &LaserlineDataset,
    initial: &LaserlineParams,
    opts: &LaserlineSolveOptions,
) -> Result<(ProblemIR, HashMap<String, DVector<f64>>), Error> {
    if dataset.views.is_empty() {
        return Err(Error::invalid_input("need at least one view"));
    }
    if dataset.num_views() != initial.cam_se3_target.len() {
        return Err(Error::invalid_input(format!(
            "dataset has {} views but {} initial poses",
            dataset.num_views(),
            initial.cam_se3_target.len()
        )));
    }
    if let Some(&bad) = opts.fix_poses.iter().find(|&&i| i >= dataset.num_views()) {
        return Err(Error::invalid_input(format!(
            "fix_poses index {bad} out of bounds for {} views",
            dataset.num_views()
        )));
    }
    for (idx, view) in dataset.views.iter().enumerate() {
        view.meta
            .validate()
            .map_err(|e| Error::invalid_input(format!("view {}: {}", idx, e)))?;
    }

    let mut ir = ProblemIR::new();
    let mut initial_map = HashMap::new();

    let spec = camera_spec(&initial.camera)?;
    let fixed = opts.fix.resolve(spec)?;
    let camera_blocks = add_camera_blocks(
        &mut ir,
        &mut initial_map,
        &[CameraBlockInput {
            params: &initial.camera,
            fixed: &fixed,
            bounds: None,
        }],
        false,
    )?
    .remove(0);

    // Add pose parameter blocks (one per view)
    let mut pose_ids = Vec::new();
    for (i, pose) in initial.cam_se3_target.iter().enumerate() {
        let fixed = if opts.fix_poses.contains(&i) {
            FixedMask::all_fixed(7)
        } else {
            FixedMask::all_free()
        };
        let name = format!("pose/{i}");
        let id = ir.add_param_block(&name, 7, ManifoldKind::SE3, fixed, None);
        pose_ids.push(id);
        initial_map.insert(name, iso3_to_se3_dvec(pose));
    }

    // Add laser plane parameter blocks (unit normal on S2 + scalar distance)
    let normal_fixed = if opts.fix_plane {
        FixedMask::all_fixed(3)
    } else {
        FixedMask::all_free()
    };
    let distance_fixed = if opts.fix_plane {
        FixedMask::all_fixed(1)
    } else {
        FixedMask::all_free()
    };

    let normal_name = "plane_n";
    let distance_name = "plane_d";
    let normal_id = ir.add_param_block(normal_name, 3, ManifoldKind::S2, normal_fixed, None);
    let distance_id = ir.add_param_block(
        distance_name,
        1,
        ManifoldKind::Euclidean,
        distance_fixed,
        None,
    );
    initial_map.insert(normal_name.to_owned(), normal_to_dvec(&initial.laser_plane));
    initial_map.insert(
        distance_name.to_owned(),
        distance_to_dvec(&initial.laser_plane),
    );
    // The bend's block and, with a shape, its own after it.
    let bend = initial.laser_plane.bend().map(|bend| {
        let mut add = |name: &str, values: DVector<f64>| {
            let fixed = if opts.fix_plane {
                FixedMask::all_fixed(values.len())
            } else {
                FixedMask::all_free()
            };
            let id = ir.add_param_block(name, values.len(), ManifoldKind::Euclidean, fixed, None);
            initial_map.insert(name.to_owned(), values);
            id
        };
        let mut ids = vec![add(
            PLANE_BEND_BLOCK,
            DVector::from_element(1, bend.bend_rad()),
        )];
        ids.extend(bend.shape().map(|shape| {
            let coefficients = shape.coefficients_rad();
            add(PLANE_SHAPE_BLOCK, DVector::from_row_slice(&coefficients))
        }));
        (ids, sheet_bend(bend))
    });
    let sheet = bend.as_ref().map(|(_, data)| *data);
    // The cover's thickness, held: one camera's views do not determine it.
    let cover = initial
        .target_cover
        .as_ref()
        .map(|cover| add_cover_block(&mut ir, &mut initial_map, cover, false));
    let surface = ir_laser_surface(initial.target_cover.as_ref(), initial.laser_apex.as_ref())?;

    // Add residual blocks
    for (view_idx, view) in dataset.views.iter().enumerate() {
        let pose_id = pose_ids[view_idx];

        // Calibration reprojection residuals
        for (pt_idx, (pt_3d, pt_2d)) in view
            .obs
            .points_3d
            .iter()
            .zip(&view.obs.points_2d)
            .enumerate()
        {
            let sqrt_info =
                ReprojSqrtInfo::for_point(&view.obs, pt_idx).weighted(opts.reprojection_weight);
            let mut params = camera_blocks.with(&[pose_id]);
            params.extend(cover.map(|(id, _)| id));
            ir.add_residual_block(ResidualBlock {
                params,
                loss: opts.reprojection_loss,
                factor: FactorKind::ReprojPoint {
                    model: spec,
                    chain: ReprojChain::SinglePose,
                    pw: [pt_3d.x, pt_3d.y, pt_3d.z],
                    uv: [pt_2d.x, pt_2d.y],
                    sqrt_info,
                    cover: cover.map(|(_, refraction)| refraction),
                    blur: None,
                },
                residual_dim: 2,
            });
        }

        // Laser plane residuals (one per plane, typically just one)
        for (laser_idx, laser_pixel) in view.meta.laser_pixels.iter().enumerate() {
            let w = view.meta.laser_weight(laser_idx) * opts.laser_weight;

            // Select factor type based on options
            let factor = match opts.laser_residual_type {
                LaserlineResidualType::PointToPlane => FactorKind::LaserPointToPlane {
                    model: spec,
                    chain: LaserChain::SinglePose,
                    laser_pixel: [laser_pixel.x, laser_pixel.y],
                    w,
                    surface,
                    bend: sheet,
                },
                LaserlineResidualType::LineDistNormalized => FactorKind::LaserLineDistance {
                    model: spec,
                    chain: LaserChain::SinglePose,
                    laser_pixel: [laser_pixel.x, laser_pixel.y],
                    w,
                    surface,
                    bend: sheet,
                },
            };

            let mut params = camera_blocks.with(&[pose_id, normal_id, distance_id]);
            params.extend(cover.map(|(id, _)| id));
            params.extend(bend.iter().flat_map(|(ids, _)| ids));
            ir.add_residual_block(ResidualBlock {
                params,
                loss: opts.laser_loss,
                factor,
                residual_dim: 1,
            });
        }
    }

    ir.validate()?;
    Ok((ir, initial_map))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::{
        BrownConrady5, Camera, CorrespondenceView, DistortionParams, FxFyCxCy, Pinhole,
        ProjectionParams, Pt3, Real, ScheimpflugParams, SensorParams,
    };

    /// A pinhole camera with Brown-Conrady distortion and `sensor`.
    fn bc_camera(
        intrinsics: FxFyCxCy<Real>,
        distortion: BrownConrady5<Real>,
        sensor: SensorParams,
    ) -> CameraParams {
        CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 { params: distortion },
            sensor,
            intrinsics,
        )
    }

    fn tilt(sensor: ScheimpflugParams) -> SensorParams {
        SensorParams::Scheimpflug { params: sensor }
    }

    #[test]
    fn ir_validation_catches_missing_param() {
        let dataset = LaserlineDataset::new(vec![View::new(
            CorrespondenceView::new(
                vec![Pt3::new(0.0, 0.0, 0.0); 4],
                vec![Pt2::new(100.0, 100.0); 4],
            )
            .unwrap(),
            LaserlineMeta {
                laser_pixels: vec![Pt2::new(200.0, 200.0); 5],
                laser_weights: Vec::new(),
            },
        )])
        .unwrap();

        let intrinsics = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 512.0,
            cy: 384.0,
        };
        let distortion = BrownConrady5 {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        };
        let poses = vec![Iso3::identity()];
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 0.0, 1.0)).normalize(), -0.5).unwrap();
        let initial = LaserlineParams::new(
            bc_camera(intrinsics, distortion, SensorParams::Identity),
            poses,
            plane,
        )
        .unwrap();

        let opts = LaserlineSolveOptions::default();
        let (ir, mut initial_map) = build_laserline_ir(&dataset, &initial, &opts).unwrap();

        // Remove intrinsics from initial values
        initial_map.remove("cam");

        // Every backend must refuse to compile with a missing parameter.
        for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
            let backend_opts = BackendSolveOptions {
                backend,
                ..BackendSolveOptions::default()
            };
            let result = crate::backend::solve(&ir, &initial_map, &backend_opts);
            assert!(result.is_err(), "{backend:?}");
        }
    }

    /// The default fix holds the model's defaults: intrinsics free and `k3`
    /// for Brown-Conrady; an untilted camera has no sensor block, a tilted
    /// one a free tilt and its higher-order distortion terms held.
    #[test]
    fn default_fix_follows_the_camera_model() {
        let dataset = LaserlineDataset::new(vec![View::new(
            CorrespondenceView::new(
                vec![Pt3::new(0.0, 0.0, 0.0); 4],
                vec![Pt2::new(100.0, 100.0); 4],
            )
            .unwrap(),
            LaserlineMeta {
                laser_pixels: vec![Pt2::new(200.0, 200.0); 5],
                laser_weights: Vec::new(),
            },
        )])
        .unwrap();
        let k = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 512.0,
            cy: 384.0,
        };
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 0.0, 1.0)).normalize(), -0.5).unwrap();
        let opts = LaserlineSolveOptions::default();

        let untilted = LaserlineParams::new(
            bc_camera(k, BrownConrady5::default(), SensorParams::Identity),
            vec![Iso3::identity()],
            plane.clone(),
        )
        .unwrap();
        let (ir, _) = build_laserline_ir(&dataset, &untilted, &opts).unwrap();
        let fixed =
            |ir: &ProblemIR, name: &str| ir.params[ir.param_by_name(name).unwrap().0].fixed.clone();
        assert_eq!(fixed(&ir, "cam"), FixedMask::all_free());
        assert_eq!(fixed(&ir, "dist"), FixedMask::fix_indices(&[2]));
        assert!(ir.param_by_name("sensor").is_none());

        let tilted = LaserlineParams::new(
            bc_camera(
                k,
                BrownConrady5::default(),
                tilt(ScheimpflugParams {
                    tilt_x: 0.02,
                    tilt_y: 0.0,
                }),
            ),
            vec![Iso3::identity()],
            plane,
        )
        .unwrap();
        let (ir, _) = build_laserline_ir(&dataset, &tilted, &opts).unwrap();
        assert_eq!(fixed(&ir, "dist"), FixedMask::fix_indices(&[2, 3, 4]));
        assert_eq!(fixed(&ir, "sensor"), FixedMask::all_free());
    }

    #[test]
    fn compute_laserline_feature_residuals_zero_on_synthetic_perfect_data() {
        // Synthetic scenario where every laser pixel lies exactly on the
        // projected laser line, so both residual_m and residual_px should be
        // ~0 (within float roundoff).
        //
        // Setup:
        // - Camera at origin, fx=fy=800, cx=320, cy=240, no distortion, no
        //   Scheimpflug.
        // - Target frame is translated by +1m along z (cam_se3_target =
        //   translation(0, 0, 1)). Target plane (z=0 in target frame) lives
        //   at z=1 in camera frame.
        // - Laser plane in camera frame: y = 0.1 (normal=(0,1,0), d=-0.1).
        // - Plane intersection line in camera frame: (x, 0.1, 1) for any x.
        // - Laser pixels generated by projecting points along that line, so
        //   they sit exactly on the projected line in image space.
        let intrinsics = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
        };
        let distortion = BrownConrady5::default();
        let sensor = ScheimpflugParams::default();
        let cam_se3_target = Iso3::from_parts(
            nalgebra::Translation3::new(0.0, 0.0, 1.0),
            nalgebra::UnitQuaternion::identity(),
        );
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 1.0, 0.0)).normalize(), -0.1).unwrap();
        let camera = Camera::new(Pinhole, distortion, sensor.compile(), intrinsics);

        // Generate laser pixels by projecting line points to image space.
        let line_points_camera = [
            (-0.10, 0.1, 1.0),
            (-0.05, 0.1, 1.0),
            (0.0, 0.1, 1.0),
            (0.05, 0.1, 1.0),
            (0.10, 0.1, 1.0),
        ];
        let laser_pixels: Vec<Pt2> = line_points_camera
            .iter()
            .map(|&(x, y, z)| {
                camera
                    .project_point_c(&nalgebra::Vector3::new(x, y, z))
                    .expect("projection in front of camera")
            })
            .collect();

        // Need at least one target observation for the dataset; placeholder.
        let target_view = CorrespondenceView::new(
            vec![Pt3::new(0.0, 0.0, 0.0); 4],
            vec![Pt2::new(100.0, 100.0); 4],
        )
        .unwrap();
        let dataset = LaserlineDataset::new(vec![View::new(
            target_view,
            LaserlineMeta {
                laser_pixels: laser_pixels.clone(),
                laser_weights: Vec::new(),
            },
        )])
        .unwrap();

        let params = LaserlineParams::new(
            bc_camera(intrinsics, distortion, SensorParams::Identity),
            vec![cam_se3_target],
            plane,
        )
        .unwrap();

        let records = compute_laserline_feature_residuals(&dataset, &params).unwrap();
        let residuals = &records.features;
        assert_eq!(residuals.len(), laser_pixels.len());
        assert_eq!(records.lines.len(), 1);
        for (i, r) in residuals.iter().enumerate() {
            assert_eq!(r.view, 0);
            assert_eq!(r.camera, 0);
            assert_eq!(r.feature, i);
            let res_m = r.residual_m.expect("ray intersects target plane");
            assert!(
                res_m.abs() < 1.0e-6,
                "feature {i} residual_m {res_m} not within 1e-6"
            );
            let res_px = r.residual_px.expect("the planes meet in a line");
            assert!(
                res_px.abs() < 1.0e-6,
                "feature {i} residual_px {res_px} not within 1e-6"
            );
        }
    }

    /// The exported line distance is a magnitude on both sides of the line.
    #[test]
    fn exported_laser_residual_px_is_unsigned_on_both_sides_of_the_line() {
        // Camera at the origin (f = 800, c = (320, 240)), target plane z = 1,
        // laser plane y = 0.1: the laser line is the image row v = 320.
        let intrinsics = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
        };
        let cam_se3_target = Iso3::from_parts(
            nalgebra::Translation3::new(0.0, 0.0, 1.0),
            nalgebra::UnitQuaternion::identity(),
        );
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 1.0, 0.0)).normalize(), -0.1).unwrap();
        let laser_pixels = vec![Pt2::new(250.0, 317.0), Pt2::new(400.0, 323.0)];
        let target_view = CorrespondenceView::new(
            vec![Pt3::new(0.0, 0.0, 0.0); 4],
            vec![Pt2::new(100.0, 100.0); 4],
        )
        .unwrap();
        let dataset = LaserlineDataset::new(vec![View::new(
            target_view,
            LaserlineMeta {
                laser_pixels,
                laser_weights: Vec::new(),
            },
        )])
        .unwrap();
        let params = LaserlineParams::new(
            bc_camera(intrinsics, BrownConrady5::default(), SensorParams::Identity),
            vec![cam_se3_target],
            plane,
        )
        .unwrap();
        let records = compute_laserline_feature_residuals(&dataset, &params).unwrap();
        for r in &records.features {
            let px = r.residual_px.expect("the planes meet in a line");
            assert!((px - 3.0).abs() < 1e-9, "feature {}: {px} px", r.feature);
        }
    }

    /// Distance from `p` to the polyline `line`, pixels.
    fn polyline_distance(p: [f64; 2], line: &[[f64; 2]]) -> f64 {
        line.windows(2)
            .map(|seg| {
                let (a, b) = (seg[0], seg[1]);
                let (vx, vy) = (b[0] - a[0], b[1] - a[1]);
                let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / (vx * vx + vy * vy))
                    .clamp(0.0, 1.0);
                ((p[0] - a[0] - t * vx).powi(2) + (p[1] - a[1] - t * vy).powi(2)).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn laser_residuals_and_line_follow_a_strongly_distorted_camera() {
        // A long-focal camera with strong radial distortion and a tilted
        // sensor, and a horizontal laser line far from the image centre, where
        // distortion bends it. The pixels are exact projections, so the solver
        // residual is zero and the projected line passes through every pixel.
        let intrinsics = FxFyCxCy {
            fx: 2100.0,
            fy: 2120.0,
            cx: 360.0,
            cy: 270.0,
        };
        let distortion = BrownConrady5 {
            k1: -0.4,
            k2: 6.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        };
        let sensor = ScheimpflugParams {
            tilt_x: -0.06,
            tilt_y: 0.005,
        };
        let cam_se3_target = Iso3::from_parts(
            nalgebra::Translation3::new(0.0, 0.0, 0.18),
            nalgebra::UnitQuaternion::from_euler_angles(0.4, 0.05, 0.0),
        );
        // A laser plane cutting the target along a line near the image's top.
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 0.94, -0.34)).normalize(), 0.05).unwrap();
        let camera = Camera::new(Pinhole, distortion, sensor.compile(), intrinsics);
        let target_normal = cam_se3_target.rotation * nalgebra::Vector3::z();
        let target_d = -target_normal.dot(&cam_se3_target.translation.vector);
        let direction = plane.normal().cross(&target_normal).normalize();
        let origin = line_origin(
            &plane.normal(),
            plane.distance(),
            &target_normal,
            target_d,
            &direction,
        )
        .unwrap();
        let laser_pixels: Vec<Pt2> = (-20..=20)
            .filter_map(|i| {
                let p = nalgebra::Point3::from(origin + direction * (i as f64 * 1.5e-3));
                camera.project_point(&p)
            })
            .filter(|px| (0.0..720.0).contains(&px.x) && (0.0..540.0).contains(&px.y))
            .collect();
        assert!(
            laser_pixels.len() > 20,
            "{} pixels in view",
            laser_pixels.len()
        );
        let rows: Vec<f64> = laser_pixels.iter().map(|p| p.y).collect();
        let bend = rows.iter().cloned().fold(f64::MIN, f64::max)
            - rows.iter().cloned().fold(f64::MAX, f64::min);
        assert!(bend > 1.0, "the line bends {bend} px across the image");

        let target_view = CorrespondenceView::new(
            vec![Pt3::new(0.0, 0.0, 0.0); 4],
            vec![Pt2::new(100.0, 100.0); 4],
        )
        .unwrap();
        let dataset = LaserlineDataset::new(vec![View::new(
            target_view,
            LaserlineMeta {
                laser_pixels: laser_pixels.clone(),
                laser_weights: Vec::new(),
            },
        )])
        .unwrap();
        let params = LaserlineParams::new(
            bc_camera(intrinsics, distortion, tilt(sensor)),
            vec![cam_se3_target],
            plane,
        )
        .unwrap();
        let records = compute_laserline_feature_residuals(&dataset, &params).unwrap();

        let line = &records.lines[0].points_px;
        assert_eq!(line.len(), LASER_LINE_SAMPLES);
        for r in &records.features {
            let px = r.residual_px.unwrap();
            assert!(px.abs() < 1e-6, "feature {}: residual {px} px", r.feature);
            let m = r.residual_m.unwrap();
            assert!(m.abs() < 1e-9, "feature {}: residual {m} m", r.feature);
            let off = polyline_distance(r.observed_px, line);
            assert!(off < 0.01, "feature {}: {off} px off the line", r.feature);
        }
    }

    #[test]
    fn compute_laserline_feature_residuals_rejects_pose_count_mismatch() {
        let intrinsics = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
        };
        let distortion = BrownConrady5::default();
        let sensor = ScheimpflugParams::default();
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 0.0, 1.0)).normalize(), -0.5).unwrap();

        let target_view = CorrespondenceView::new(
            vec![Pt3::new(0.0, 0.0, 0.0); 4],
            vec![Pt2::new(100.0, 100.0); 4],
        )
        .unwrap();
        // 2 dataset views, but only 1 pose in params → mismatch.
        let dataset = LaserlineDataset::new(vec![
            View::new(
                target_view.clone(),
                LaserlineMeta {
                    laser_pixels: vec![Pt2::new(200.0, 200.0); 3],
                    laser_weights: Vec::new(),
                },
            ),
            View::new(
                target_view,
                LaserlineMeta {
                    laser_pixels: vec![Pt2::new(200.0, 200.0); 3],
                    laser_weights: Vec::new(),
                },
            ),
        ])
        .unwrap();
        let params = LaserlineParams::new(
            bc_camera(intrinsics, distortion, tilt(sensor)),
            vec![Iso3::identity()],
            plane,
        )
        .unwrap();

        let result = compute_laserline_feature_residuals(&dataset, &params);
        assert!(result.is_err());
    }

    #[test]
    fn ir_uses_s2_for_plane_normal() {
        let dataset = LaserlineDataset::new(vec![View::new(
            CorrespondenceView::new(
                vec![Pt3::new(0.0, 0.0, 0.0); 4],
                vec![Pt2::new(100.0, 100.0); 4],
            )
            .unwrap(),
            LaserlineMeta {
                laser_pixels: vec![Pt2::new(200.0, 200.0); 5],
                laser_weights: Vec::new(),
            },
        )])
        .unwrap();

        let intrinsics = FxFyCxCy {
            fx: 800.0,
            fy: 800.0,
            cx: 512.0,
            cy: 384.0,
        };
        let distortion = BrownConrady5 {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        };
        let poses = vec![Iso3::identity()];
        let plane =
            LaserPlane::new((nalgebra::Vector3::new(0.0, 0.0, 1.0)).normalize(), -0.5).unwrap();
        let initial = LaserlineParams::new(
            bc_camera(intrinsics, distortion, SensorParams::Identity),
            poses,
            plane,
        )
        .unwrap();

        let opts = LaserlineSolveOptions::default();
        let (ir, _) = build_laserline_ir(&dataset, &initial, &opts).unwrap();

        let normal_id = ir.param_by_name("plane_n").unwrap();
        let distance_id = ir.param_by_name("plane_d").unwrap();

        let normal_param = &ir.params[normal_id.0];
        let distance_param = &ir.params[distance_id.0];

        assert_eq!(normal_param.dim, 3);
        assert_eq!(normal_param.manifold, ManifoldKind::S2);
        assert_eq!(distance_param.dim, 1);
        assert_eq!(distance_param.manifold, ManifoldKind::Euclidean);
    }

    /// Lines on a target at eight poses, arched by two pixels and with half a
    /// pixel of deviation from any sheet, and the plane they were made about.
    fn lines_about_a_plane() -> (LaserlineDataset, LaserlineParams) {
        lines_of(0.045)
    }

    /// Lines that reach `half` metres to both sides.
    fn lines_of(half: f64) -> (LaserlineDataset, LaserlineParams) {
        let k = FxFyCxCy {
            fx: 1000.0,
            fy: 1000.0,
            cx: 360.0,
            cy: 270.0,
        };
        let camera = bc_camera(k, BrownConrady5::default(), SensorParams::Identity);
        let model = camera.build().unwrap();
        let plane = LaserPlane::new(Vector3::new(0.0, 0.96, -0.28), 0.03).unwrap();
        let board: Vec<Pt3> = [(-0.05, -0.04), (0.05, -0.04), (0.05, 0.04), (-0.05, 0.04)]
            .map(|(x, y)| Pt3::new(x, y, 0.0))
            .to_vec();
        let (mut views, mut poses) = (Vec::new(), Vec::new());
        for v in 0..8 {
            let a = v as f64;
            let pose = Iso3::from_parts(
                nalgebra::Translation3::new(0.0, 0.0, 0.14 + 0.01 * a),
                nalgebra::UnitQuaternion::from_euler_angles(0.2 * a.sin(), 0.2 * a.cos(), 0.1 * a),
            );
            let corners = board
                .iter()
                .map(|p| model.project_point(&(pose * p)).unwrap())
                .collect();
            let normal = pose.rotation * Vector3::z();
            let laser_pixels = (0..25)
                .map(|i| {
                    // A point of the plane, moved onto the target.
                    let place = (i as f64 - 12.0) / 12.0;
                    let across = plane.normal().cross(&normal).normalize();
                    let start = Vector3::new(0.0, 0.0, pose.translation.vector.z);
                    let line = normal.cross(&across).normalize();
                    let foot = start
                        - line
                            * ((plane.normal().dot(&start) + plane.distance())
                                / plane.normal().dot(&line));
                    let p = foot + across * (place * half);
                    let px = model.project_point(&Pt3::from(p)).unwrap();
                    let off = 0.5 * (7.0 * a + 1.7 * i as f64).sin();
                    let arch = 2.0 * place.powi(2);
                    Pt2::new(px.x + off, px.y - off + arch)
                })
                .collect();
            let obs = CorrespondenceView::new(board.clone(), corners).unwrap();
            views.push(View::new(obs, LaserlineMeta::new(laser_pixels)));
            poses.push(pose);
        }
        (
            LaserlineDataset::new(views).unwrap(),
            LaserlineParams::new(camera, poses, plane).unwrap(),
        )
    }

    /// The gradient a bend is given with is a choice of coordinates: a solve
    /// with another one finds another plane and the same sheet, on both
    /// backends, to under a hundredth of the pixels' own scatter.
    #[test]
    fn the_gradient_of_a_bend_does_not_move_the_sheet() {
        let (dataset, initial) = lines_about_a_plane();
        let mut opts = LaserlineSolveOptions {
            laser_loss: RobustLoss::None,
            fix_poses: (0..dataset.num_views()).collect(),
            ..Default::default()
        };
        opts.fix.intrinsics = Some(["fx", "fy", "cx", "cy"].map(String::from).to_vec());
        opts.fix.distortion = Some(["k1", "k2", "k3", "p1", "p2"].map(String::from).to_vec());
        let apex = [0.0, -0.031, 0.002];
        let bend = initial_bend(&dataset, &initial, apex, false).unwrap();
        let normal = initial.laser_plane.normal().into_inner();
        for (backend, residual, tolerance) in [
            (
                SolverBackend::TinySolver,
                LaserlineResidualType::PointToPlane,
                1e-7,
            ),
            (
                SolverBackend::Factrs,
                LaserlineResidualType::PointToPlane,
                1e-7,
            ),
            (
                SolverBackend::TinySolver,
                LaserlineResidualType::LineDistNormalized,
                1e-6,
            ),
        ] {
            opts.laser_residual_type = residual;
            let solve = |turn: Vector3<f64>| {
                let turn = turn - normal * normal.dot(&turn);
                let gradient = Vector3::from(bend.gradient()) + turn;
                let mut initial = initial.clone();
                initial.laser_plane = initial
                    .laser_plane
                    .with_bend(LaserBend::new(apex, gradient.into(), 0.0).unwrap())
                    .unwrap();
                let (ir, map) = build_laserline_ir(&dataset, &initial, &opts).unwrap();
                let options = BackendSolveOptions {
                    backend,
                    max_iters: 100,
                    sigma_tolerance: 0.0,
                    min_rel_decrease: Some(1e-15),
                    min_abs_decrease: Some(1e-30),
                    ..Default::default()
                };
                let solution = backend::solve(&ir, &map, &options).unwrap();
                let spec = camera_spec(&initial.camera).unwrap();
                let estimate =
                    extract_solution(&ir, solution, spec, dataset.num_views(), &initial).unwrap();
                estimate.params.laser_plane
            };
            let best = solve(Vector3::zeros());
            let turned = solve(Vector3::new(0.2, 0.0, 0.1));
            assert!(best.bend().unwrap().bend_rad().abs() > 1e-3);
            let angle = best.normal().dot(&turned.normal()).min(1.0).acos();
            assert!(angle > 1e-4, "the plane turned by {angle} rad");
            let mut apart: f64 = 0.0;
            for i in -12..=12 {
                let ray = Vector3::new(0.025 * f64::from(i), 0.0, 1.0);
                let p = best.intersect(&Pt3::origin(), &ray).unwrap();
                apart = apart.max(turned.point_distance(&p).abs());
            }
            assert!(
                apart < tolerance,
                "{backend:?} {residual:?}: the sheet moved by {apart} m"
            );
        }
    }

    /// A bend is refused when the lines leave it as uncertain as any
    /// admissible bend, or there are none.
    #[test]
    fn a_bend_the_lines_do_not_determine_is_an_error() {
        let (dataset, initial) = lines_about_a_plane();
        let apex = [0.0, -0.031, 0.002];
        assert!(initial_bend(&dataset, &initial, apex, false).is_ok());
        let mut narrow = dataset.clone();
        for view in &mut narrow.views {
            view.meta.laser_pixels = view.meta.laser_pixels[12..14].to_vec();
        }
        let err = initial_bend(&narrow, &initial, apex, false).unwrap_err();
        assert!(
            matches!(err, Error::BendUndetermined { sigma_rad, .. } if sigma_rad > 0.1),
            "{err}"
        );
        let mut empty = dataset;
        for view in &mut empty.views {
            view.meta.laser_pixels.clear();
        }
        let err = initial_bend(&empty, &initial, apex, false).unwrap_err();
        assert!(matches!(err, Error::BendUndetermined { .. }), "{err}");
        assert!(initial_bend(&empty, &initial, [f64::NAN; 3], false).is_err());
    }

    /// A shape is refused when the lines leave a coefficient as uncertain as
    /// any admissible one. On a wide fan that is before the bend is.
    #[test]
    fn a_shape_the_lines_do_not_determine_is_an_error() {
        const AMP: f64 = 6.0;
        let (dataset, initial) = lines_of(0.12);
        let apex = [0.0, -0.031, 0.002];
        let bend = initial_bend(&dataset, &initial, apex, true).unwrap();
        assert_eq!(bend.shape().unwrap().coefficients_rad(), [0.0; 4]);
        let mut noisy = dataset.clone();
        for view in &mut noisy.views {
            for (i, px) in view.meta.laser_pixels.iter_mut().enumerate() {
                px.y += if i % 2 == 0 { AMP } else { -AMP };
            }
        }
        assert!(initial_bend(&noisy, &initial, apex, false).is_ok());
        let err = initial_bend(&noisy, &initial, apex, true).unwrap_err();
        let Error::ShapeUndetermined {
            lines, sigma_rad, ..
        } = err
        else {
            panic!("{err}");
        };
        assert_eq!(lines, MIN_SHAPE_LINES);
        assert!(sigma_rad.is_finite() && sigma_rad > MAX_SHAPE_SIGMA_RAD);
        assert!(err.to_string().contains("uncertain"), "{err}");
    }

    /// The sheet of the solve's own numbers, whose gradient and fan's middle
    /// have come off the final plane, is the sheet the estimate states.
    #[test]
    fn an_estimate_states_the_sheet_of_the_solve() {
        let (dataset, initial) = lines_about_a_plane();
        let apex = [0.0, -0.031, 0.002];
        let mut initial = initial;
        let bend = initial_bend(&dataset, &initial, apex, true).unwrap();
        initial.laser_plane = initial.laser_plane.with_bend(bend).unwrap();
        let mut opts = LaserlineSolveOptions {
            fix_poses: (0..dataset.num_views()).collect(),
            ..Default::default()
        };
        opts.bend_apex = Some(apex);
        opts.estimate_shape = true;
        let (ir, map) = build_laserline_ir(&dataset, &initial, &opts).unwrap();
        let mut solution = backend::solve(&ir, &map, &BackendSolveOptions::default()).unwrap();
        // Numbers far beyond a real solve's: the plane turned by 0.15 rad.
        let (kappa, c) = (0.15, [5e-3, -6e-3, 6e-3, 6e-3]);
        let start = initial.laser_plane.normal().into_inner();
        let turned = (start + Vector3::from(bend.gradient()) * 0.15).normalize();
        let (normal, distance) = (turned, initial.laser_plane.distance());
        let mut set = |name: &str, values: Vec<f64>| {
            let names: Vec<String> = solution.params.keys().cloned().collect();
            let name = names.iter().find(|n| *n == name).expect(name);
            solution
                .params
                .insert(name.clone(), DVector::from_vec(values));
        };
        set("plane_n", normal.iter().copied().collect());
        set("plane_d", vec![distance]);
        set(PLANE_BEND_BLOCK, vec![kappa]);
        set(PLANE_SHAPE_BLOCK, c.to_vec());
        let spec = camera_spec(&initial.camera).unwrap();
        let estimate =
            extract_solution(&ir, solution, spec, dataset.num_views(), &initial).unwrap();
        let sheet = &estimate.params.laser_plane;
        let tip = Vector3::from(apex);
        let tip = tip - normal * (normal.dot(&tip) + distance);
        let fan = bend.shape().unwrap();
        // Toward the fan's middle: there its angle is zero for both planes,
        // elsewhere it differs a little for a point off the plane.
        for r in [0.12, 0.15, 0.2] {
            let toward = tip + Vector3::from(fan.middle()) * r;
            let above = Pt3::from(toward + normal * 0.05);
            let p = sheet.intersect(&above, &-normal).unwrap();
            // The equation the residuals hold at their solution.
            let q = p.coords - tip;
            let t = vision_calibration_core::laser_fan_position(
                &q,
                &normal,
                &fan.middle(),
                fan.half_angle_rad(),
            );
            let shape = vision_calibration_core::laser_shape_basis(&t);
            let shape: f64 = c.iter().zip(shape).map(|(c, p)| c * p).sum();
            let bent = kappa * (q.norm() - Vector3::from(bend.gradient()).dot(&q));
            let off = normal.dot(&p.coords) + distance - bent - q.norm() * shape;
            // The coefficients as the solve has them would leave 10 µm.
            assert!(off.abs() < 1e-6, "{r}: {off}");
        }
    }

    /// The fan of a shape: from the third line start to the third-last end,
    /// an end moved in where isolated points alone reach it, and no fan over
    /// a gap or of two lines.
    #[test]
    fn a_shapes_fan_is_where_three_lines_are() {
        let line = |from: f64, to: f64| -> Vec<f64> {
            let n = ((to - from) / 1e-3).round() as usize;
            (0..=n).map(|i| from + 1e-3 * i as f64).collect()
        };
        let near = |found: Result<(f64, f64), usize>, low: f64, high: f64| {
            let (middle, half) = found.unwrap();
            assert!((middle - half - low).abs() < 1.5e-3, "{middle} {half}");
            assert!((middle + half - high).abs() < 1.5e-3, "{middle} {half}");
        };
        let full = || line(-0.3, 0.3);
        near(shape_fan(&[full(), full(), full()]), -0.3, 0.3);
        // One and two long lines do not widen it.
        let short = || line(-0.2, 0.1);
        let lines = [full(), full(), short(), short(), short()];
        near(shape_fan(&lines), -0.2, 0.1);
        // Neither do three isolated points beside them, on either side.
        for sign in [1.0, -1.0] {
            let mut fragment = short();
            fragment.push(0.27);
            let mut lines = vec![full(), full(), fragment, short(), short()];
            // The full lines' own last points: outside the last part.
            lines[1].retain(|a| *a < 0.15);
            lines[1].push(0.29);
            for a in lines.iter_mut().flatten() {
                *a *= sign;
            }
            let (low, high) = if sign > 0.0 { (-0.2, 0.1) } else { (-0.1, 0.2) };
            near(shape_fan(&lines), low, high);
        }
        // A gap is not bridged; two lines are too few, and so are lines that
        // do not overlap.
        let gap = || [line(-0.3, -0.1), line(0.1, 0.3)].concat();
        assert_eq!(shape_fan(&[full(), full(), gap(), gap()]), Err(2));
        assert_eq!(shape_fan(&[full(), full()]), Err(2));
        assert_eq!(shape_fan(&[full(), full(), Vec::new()]), Err(2));
        let apart = [line(-0.3, -0.2), line(-0.1, 0.1), line(0.2, 0.3)];
        assert_eq!(shape_fan(&apart), Err(2));
        assert_eq!(shape_fan(&[]), Err(0));
    }
}
