//! Analysis of calibration results: a quality verdict, next-view planning
//! and a hierarchical, multi-level reprojection-error report.
//!
//! # Quality verdict
//!
//! [`assess`] judges any export — observability, convergence, the noise
//! level, projection uncertainty, feature coverage, outlier views,
//! parameter correlations and conditioning, and on request how well a rig's
//! laser lines agree — and returns a [`QualityReport`] with a
//! pass / warn / fail [`Verdict`]; see [`QualityThresholds`] for the limits
//! and their defaults.
//!
//! # Report
//!
//! [`html_report`] renders a result as one self-contained HTML page: the
//! verdict and its checks, each camera's parameters with their σ, and the
//! residual and projection-σ figures.
//!
//! # Residual map
//!
//! [`residual_map`] estimates the systematic part of a camera's
//! reprojection residuals over its image (`observed − projected`, a
//! local-linear smoother with view-clustered standard errors and a
//! cross-validated bandwidth), on the same
//! [`ImageGrid`](vision_calibration_core::ImageGrid) as the
//! [`distortion_map`](vision_calibration_core::distortion_map). See
//! [`ResidualMap`] for how to read it.
//!
//! # Next-view planning
//!
//! [`predict_with_views`] predicts the covariance a planar calibration would
//! have with more views of its target, without a re-solve;
//! [`rank_candidates`] orders candidate target poses by how much each would
//! reduce the largest projection σ, and [`candidate_poses`] generates a
//! deterministic set of them ([`CandidateGrid`]).
//!
//! # Camera-model comparison
//!
//! [`compare_camera_models`] scores candidate camera configurations of a
//! planar calibration on views each fit did not see (K-fold over views,
//! [`CrossValidationOptions`]) and ranks them by held-out reprojection
//! error ([`ModelComparison`]).
//!
//! # Focus and depth of field
//!
//! [`fit_focus`] fits the plane of sharp focus to the per-point blur of a
//! calibrated planar dataset and derives the depth of field for a stated
//! blur limit ([`FocusDiagnostic`], [`FocusFit`]).
//!
//! # Laser lines that cross
//!
//! [`laser_crossings`] compares the lines of a rig's lasers where they cross
//! on a surface: how far apart two camera-laser pairs put one point
//! ([`LaserCrossing`]). [`laser_snap`] measures a view of the calibration's
//! own target with its lasers: the points, their heights against the
//! target's pose and the crossings ([`LaserSnap`]).
//!
//! # A fresh snap
//!
//! [`check_snap`] tells whether a rig calibration still holds, from one new
//! image of the target per camera: how far each camera's own pose of the
//! target is from the pose that all share ([`SnapCheck`]), and with laser
//! pixels what the lasers measure of it.
//!
//! # Reprojection report
//!
//! A single reprojection number per calibration (e.g. "kuka_1 hand-eye =
//! 1.19 px") does not tell us *where* the error comes from: feature detection,
//! the camera model, the rig extrinsics, or the robot / hand-eye chain. This
//! module turns **one** calibration result into a hierarchical report: it
//! re-evaluates the *same* detected corners at several **constraint levels** and
//! reports per-corner residuals plus aggregates. The jump between adjacent
//! levels localizes the error.
//!
//! # Constraint levels
//!
//! - [`ReprojLevel::Intrinsic`] — the "floor". For each `(camera, view)` the
//!   board pose is **free**: solved by PnP from that one image with the *final
//!   calibrated* camera, refined to a per-view reprojection minimum, then
//!   reprojected. This is the best the camera + detector could do if every board
//!   pose were unconstrained.
//! - [`ReprojLevel::RigExtrinsic`] — the board pose is shared across cameras per
//!   view through the calibrated rig extrinsics (`cam_se3_rig * rig_se3_target`).
//!   Only meaningful for multi-camera rigs.
//! - [`ReprojLevel::Handeye`] — the board pose comes from the robot pose composed
//!   with the hand-eye chain (fully constrained). This is the headline number.
//!
//! Reading the deltas:
//!
//! - intrinsic ≈ hand-eye → the limit is the camera model / detection.
//! - intrinsic ≪ hand-eye → the robot / hand-eye chain adds the error.
//!
//! # Per-corner records
//!
//! Every level reuses the workspace per-corner record [`TargetFeatureResidual`],
//! so a viewer can drill into a single `(view, camera, feature)` at any level
//! without a parallel struct. Each record already carries `projected_px`, so a
//! diagnose UI can draw overlay arrows directly from any [`LevelReport`].
//!
//! # Percentile convention
//!
//! [`LevelStats`] percentiles (`median`, `p95`) use **linear interpolation**
//! between order statistics on the ascending-sorted finite errors (the
//! numpy/pandas default): the `q`-quantile lies at fractional rank
//! `q * (n - 1)`. `rms` is `sqrt(mean(error^2))`. All aggregates ignore
//! non-finite / `None` errors.

use serde::{Deserialize, Serialize};

use nalgebra::{Matrix2x6, Matrix6, SVector, Vector2, Vector3, Vector6};

use vision_calibration_core::{
    BlurShift, Camera, CameraParams, CameraProject, CorrespondenceView, DistortionModel, FxFyCxCy,
    IntrinsicsModel, Iso3, ProjectionModel, Pt2, Pt3, ReprojectionStats, RigDataset, SensorModel,
    TargetCover, TargetFeatureResidual, View, compute_rig_target_residuals,
};
use vision_calibration_linear::planar_pose::estimate_planar_pose_from_bearings;
use vision_geometry::pnp;

mod compare;
pub(crate) use compare::check_run_count;
pub use compare::{
    BendDifference, CameraDifference, CameraEvidence, CompareRunsOptions, ComparedRun,
    ConfigChange, CovarianceStatus, DataOverlap, DataRelation, DifferenceTest, ExclusionChanges,
    JointTest, NoTest, ParameterComparison, ParameterDifference, PlaneDifference, PoseDifference,
    ProjectionComparison, ProjectionUnavailable, RefusalReason, RelationRefusal, RunComparison,
    RunDifference, RunEvidence, RunSide, ShapeDifference, compare_runs, run_projection_difference,
};
mod cross_validation;
pub use cross_validation::{
    CrossValidationOptions, FoldScore, HeldOutScore, ModelComparison, ModelOutcome, ModelScore,
    compare_camera_models,
};
mod focus;
pub use focus::{
    DepthOfField, FocusDiagnostic, FocusFit, FocusImageLine, FocusJackknife,
    FocusJackknifeCovariance, FocusLens, FocusOptions, FocusTilt, FocusTiltEstimate,
    FocusViewStats, fit_focus,
};
mod laser_snap;
#[doc(hidden)]
pub use laser_snap::LaserScene;
pub use laser_snap::{
    CrossingOptions, LaserCrossing, LaserLine, LaserSnap, LaserSnapLine, LineShape,
    laser_crossings, laser_snap,
};
mod next_view;
pub use next_view::{
    CandidateGrid, PredictedRigUncertainty, PredictedUncertainty, RankedCandidate, RankedRobotPose,
    candidate_poses, predict_with_robot_poses, predict_with_views, rank_candidates,
    rank_robot_poses,
};
mod report;
pub use report::{ReportOptions, html_report};
mod residual_map;
pub use residual_map::{
    Bandwidth, BandwidthSelection, ResidualMap, ResidualMapOptions, residual_map,
};
mod snap_check;
pub use snap_check::{CameraOffset, NoOffset, SnapCamera, SnapCheck, SnapCheckOptions, check_snap};
mod quality;
pub use quality::{
    CheckKind, CheckStatus, Measurement, QualityCheck, QualityReport, QualityThresholds, Unit,
    Verdict, assess,
};

use crate::Error;
use crate::common::apply_blur_shift;
use crate::planar_intrinsics::PlanarIntrinsicsExport;
use crate::rig_extrinsics::RigExtrinsicsExport;
use crate::rig_family::rig_camera_models;
use crate::rig_handeye::{RigHandeyeExport, RigHandeyeProblem};
use crate::session::CalibrationSession;
use crate::single_cam_handeye::{SingleCamHandeyeExport, SingleCamHandeyeView};

// ─────────────────────────────────────────────────────────────────────────────
// Data model
// ─────────────────────────────────────────────────────────────────────────────

// The multi-level reprojection reports below are workspace-internal (the
// benchmark crate reads them): `#[doc(hidden)]` and outside the semver
// promise. The facade does not re-export them.

/// Constraint level at which a board pose is determined before reprojection.
///
/// Ordered from least to most constrained: an `Intrinsic`-level pose is free per
/// `(camera, view)`; a `Handeye`-level pose is fully determined by the robot pose
/// and the calibrated hand-eye chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[doc(hidden)]
pub enum ReprojLevel {
    /// Board pose free per `(camera, view)` (PnP + per-view refinement).
    Intrinsic,
    /// Board pose shared across cameras per view via the rig extrinsics.
    RigExtrinsic,
    /// Board pose from the robot pose composed with the hand-eye chain.
    Handeye,
}

/// Aggregate statistics over the finite `error_px` values of a residual slice.
///
/// All fields are in pixels except `count`. When `count == 0` every numeric
/// field is `0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[doc(hidden)]
pub struct LevelStats {
    /// Arithmetic mean of the finite errors.
    pub mean: f64,
    /// Median (50th percentile, linear interpolation).
    pub median: f64,
    /// Root-mean-square: `sqrt(mean(error^2))`.
    pub rms: f64,
    /// 95th percentile (linear interpolation).
    pub p95: f64,
    /// Maximum finite error.
    pub max: f64,
    /// Number of finite errors included.
    pub count: usize,
}

impl LevelStats {
    /// Compute statistics over the finite `error_px` values of a residual slice.
    ///
    /// Non-finite errors and `None` errors are ignored. An empty (or all-`None`)
    /// slice yields the all-zero `LevelStats` with `count == 0`.
    pub fn from_residuals(residuals: &[TargetFeatureResidual]) -> Self {
        let mut errs: Vec<f64> = residuals
            .iter()
            .filter_map(|r| r.error_px)
            .filter(|e| e.is_finite())
            .collect();
        Self::from_errors(&mut errs)
    }

    /// Compute statistics from a mutable error buffer (sorted in place).
    fn from_errors(errs: &mut [f64]) -> Self {
        let count = errs.len();
        if count == 0 {
            return Self {
                mean: 0.0,
                median: 0.0,
                rms: 0.0,
                p95: 0.0,
                max: 0.0,
                count: 0,
            };
        }
        let n = count as f64;
        let sum: f64 = errs.iter().sum();
        let sum_sq: f64 = errs.iter().map(|e| e * e).sum();
        // The percentiles of the public statistics: one definition.
        let stats = ReprojectionStats::from_errors(errs);
        errs.sort_by(|a, b| a.partial_cmp(b).expect("finite errors are comparable"));
        Self {
            mean: sum / n,
            median: stats.median.unwrap_or_default(),
            rms: (sum_sq / n).sqrt(),
            p95: stats.p95.unwrap_or_default(),
            max: errs[count - 1],
            count,
        }
    }
}

/// One constraint level of a [`ReprojReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
#[doc(hidden)]
pub struct LevelReport {
    /// Which constraint level produced these residuals.
    pub level: ReprojLevel,
    /// Aggregate over all finite residuals of this level.
    pub overall: LevelStats,
    /// Per-camera aggregates, indexed by camera index.
    pub per_camera: Vec<LevelStats>,
    /// Per-view aggregates, indexed by view / snap index, pooled over cameras
    /// and corners.
    pub per_view: Vec<LevelStats>,
    /// Per-corner residual records for this level.
    pub residuals: Vec<TargetFeatureResidual>,
}
impl LevelReport {
    /// A [`LevelReport`] with the given fields.
    pub fn new(
        level: ReprojLevel,
        overall: LevelStats,
        per_camera: Vec<LevelStats>,
        per_view: Vec<LevelStats>,
        residuals: Vec<TargetFeatureResidual>,
    ) -> Self {
        Self {
            level,
            overall,
            per_camera,
            per_view,
            residuals,
        }
    }
}

impl LevelReport {
    /// Build a [`LevelReport`] from a residual vector, partitioning aggregates by
    /// the `camera` and `pose` indices carried on each record.
    ///
    /// `num_cameras` and `num_views` size the per-camera / per-view vectors so
    /// that empty slots (a camera or view with no finite residuals) still appear
    /// with `count == 0`.
    fn from_residuals(
        level: ReprojLevel,
        residuals: Vec<TargetFeatureResidual>,
        num_cameras: usize,
        num_views: usize,
    ) -> Self {
        let overall = LevelStats::from_residuals(&residuals);

        let mut per_camera_buf: Vec<Vec<f64>> = vec![Vec::new(); num_cameras];
        let mut per_view_buf: Vec<Vec<f64>> = vec![Vec::new(); num_views];
        for r in &residuals {
            let Some(e) = r.error_px.filter(|e| e.is_finite()) else {
                continue;
            };
            if let Some(slot) = per_camera_buf.get_mut(r.camera) {
                slot.push(e);
            }
            if let Some(slot) = per_view_buf.get_mut(r.view) {
                slot.push(e);
            }
        }
        let per_camera = per_camera_buf
            .iter_mut()
            .map(|b| LevelStats::from_errors(b))
            .collect();
        let per_view = per_view_buf
            .iter_mut()
            .map(|b| LevelStats::from_errors(b))
            .collect();

        Self {
            level,
            overall,
            per_camera,
            per_view,
            residuals,
        }
    }
}

/// A hierarchical reprojection-error report: one [`LevelReport`] per constraint
/// level, plus a single headline number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
#[doc(hidden)]
pub struct ReprojReport {
    /// The most-constrained level's `overall.mean` (pixels): `Handeye` if
    /// present, else `RigExtrinsic`, else `Intrinsic`. Equals the calibration's
    /// authoritative `mean_reproj_error`.
    pub headline_px: f64,
    /// Levels, ordered least-constrained first.
    pub levels: Vec<LevelReport>,
}
impl ReprojReport {
    /// A [`ReprojReport`] with the given fields.
    pub fn new(headline_px: f64, levels: Vec<LevelReport>) -> Self {
        Self {
            headline_px,
            levels,
        }
    }
}

/// The rig stage of a rig-hand-eye solve, used to evaluate it before the
/// robot / hand-eye chain constrains the target pose.
///
/// All three parts come from the rig bundle adjustment: the hand-eye BA may
/// refine the cameras further, and the rig-stage target poses are consistent
/// only with the rig stage's own cameras.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
#[doc(hidden)]
pub struct RigStageReprojection {
    /// Per-camera parameters from rig BA, each in its camera's model.
    pub cameras: Vec<CameraParams>,
    /// Per-camera extrinsics `cam_se3_rig` (`T_C_R`) from rig BA.
    pub cam_se3_rig: Vec<Iso3>,
    /// Per-view target poses `rig_se3_target` (`T_R_T`) from rig BA.
    pub rig_se3_target: Vec<Iso3>,
    /// The target's cover after the rig BA; `None` without a cover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_cover: Option<TargetCover>,
    /// Each camera's blur shift after the rig BA; `None` without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blur_shifts: Option<Vec<BlurShift>>,
}
impl RigStageReprojection {
    /// A [`RigStageReprojection`] with the given fields.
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

    /// This rig stage with each camera's features shifted by its blur
    /// shift.
    pub fn with_blur_shifts(mut self, blur_shifts: Option<Vec<BlurShift>>) -> Self {
        self.blur_shifts = blur_shifts;
        self
    }

    /// This rig stage with the target seen through `target_cover`.
    pub fn with_target_cover(mut self, target_cover: Option<TargetCover>) -> Self {
        self.target_cover = target_cover;
        self
    }

    /// The rig stage a rig-hand-eye session holds once `step_rig_optimize`
    /// has run: the cameras, rig extrinsics and target poses of its rig BA.
    /// The hand-eye stage leaves them in place, so this reads the same before
    /// and after `step_handeye_optimize`.
    ///
    /// # Errors
    ///
    /// [`Error::NotAvailable`] before `step_rig_optimize`.
    pub fn from_session(session: &CalibrationSession<RigHandeyeProblem>) -> Result<Self, Error> {
        let state = &session.state;
        let missing = || Error::not_available("rig BA results (call step_rig_optimize first)");
        Ok(Self::new(
            state.rig.cameras.clone().ok_or_else(missing)?,
            state.rig_ba_cam_se3_rig.clone().ok_or_else(missing)?,
            state.rig_ba_rig_se3_target.clone().ok_or_else(missing)?,
        )
        .with_target_cover(state.rig.rig_ba_target_cover)
        .with_blur_shifts(state.rig.rig_ba_blur_shifts.clone()))
    }
}

impl ReprojReport {
    /// Assemble a report from an ordered list of levels and set `headline_px`
    /// from the most-constrained available level.
    fn from_levels(levels: Vec<LevelReport>) -> Self {
        let headline_px = levels
            .iter()
            .max_by_key(|l| level_rank(l.level))
            .map(|l| l.overall.mean)
            .unwrap_or(0.0);
        Self {
            headline_px,
            levels,
        }
    }

    /// Borrow the [`LevelReport`] for a given level, if present.
    pub fn level(&self, level: ReprojLevel) -> Option<&LevelReport> {
        self.levels.iter().find(|l| l.level == level)
    }
}

/// Constraint precedence: higher means more constrained.
fn level_rank(level: ReprojLevel) -> u8 {
    match level {
        ReprojLevel::Intrinsic => 0,
        ReprojLevel::RigExtrinsic => 1,
        ReprojLevel::Handeye => 2,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public builders
// ─────────────────────────────────────────────────────────────────────────────

/// Build a [`ReprojReport`] for a planar-intrinsics calibration.
///
/// Single level (`Intrinsic`): the export already optimized one free pose per
/// view, so the floor *is* the headline. Uses the export's own
/// `per_feature_residuals` when present (they match the calibrated solution),
/// else recomputes the floor from `views`.
#[doc(hidden)]
pub fn planar_intrinsics_report<M>(
    export: &PlanarIntrinsicsExport,
    views: &[View<M>],
) -> Result<ReprojReport, Error> {
    let cam = export.camera.build()?;
    let k = export.camera.intrinsics;
    let residuals = if !export.diagnostics.per_feature_residuals.target.is_empty() {
        export.diagnostics.per_feature_residuals.target.clone()
    } else {
        intrinsic_floor_single_cam(&cam, &k, views, 0)
    };
    let num_views = views.len().max(max_pose(&residuals) + 1);
    let level = LevelReport::from_residuals(ReprojLevel::Intrinsic, residuals, 1, num_views);
    Ok(ReprojReport::from_levels(vec![level]))
}

/// Build a [`ReprojReport`] for a single-camera hand-eye calibration.
///
/// Two levels: the `Intrinsic` floor (free per-view pose via PnP) and the
/// `Handeye` level (the export's own residuals, board pose from the robot +
/// hand-eye chain). The gap between them is the error the robot / hand-eye chain
/// adds on top of the camera-only floor.
#[doc(hidden)]
pub fn single_cam_handeye_report(
    export: &SingleCamHandeyeExport,
    views: &[SingleCamHandeyeView],
) -> Result<ReprojReport, Error> {
    let cam = export.camera.build()?;
    let k = export.camera.intrinsics;

    let intrinsic = intrinsic_floor_handeye(&cam, &k, views, 0);
    let intrinsic_level =
        LevelReport::from_residuals(ReprojLevel::Intrinsic, intrinsic, 1, views.len());

    let handeye_residuals = export.diagnostics.per_feature_residuals.target.clone();
    let handeye_views = views.len().max(max_pose(&handeye_residuals) + 1);
    let handeye_level =
        LevelReport::from_residuals(ReprojLevel::Handeye, handeye_residuals, 1, handeye_views);

    Ok(ReprojReport::from_levels(vec![
        intrinsic_level,
        handeye_level,
    ]))
}

/// Build a [`ReprojReport`] for a multi-camera rig-extrinsics calibration.
///
/// Two levels: the `Intrinsic` floor (free per-view pose **per camera**) and the
/// `RigExtrinsic` level (board pose shared across cameras via the rig
/// extrinsics). Uses the export's own residuals for the constrained level when
/// present, else recomputes from the dataset.
#[doc(hidden)]
pub fn rig_extrinsics_report<M>(
    export: &RigExtrinsicsExport,
    dataset: &RigDataset<M>,
) -> Result<ReprojReport, Error> {
    let ncam = export.cameras.len();
    let num_views = dataset.views.len();
    let intrinsic = intrinsic_floor_rig_from_export(&export.cameras, dataset)?;
    let intrinsic_level =
        LevelReport::from_residuals(ReprojLevel::Intrinsic, intrinsic, ncam, num_views);

    let rig_residuals = if !export.diagnostics.per_feature_residuals.target.is_empty() {
        export.diagnostics.per_feature_residuals.target.clone()
    } else {
        rig_constrained_residuals(export, dataset)?
    };
    let rig_level = LevelReport::from_residuals(
        ReprojLevel::RigExtrinsic,
        rig_residuals.clone(),
        ncam,
        num_views.max(max_pose(&rig_residuals) + 1),
    );
    Ok(ReprojReport::from_levels(vec![intrinsic_level, rig_level]))
}

/// Build a [`ReprojReport`] for a multi-camera rig hand-eye calibration,
/// including the rig-BA constrained level before the robot / hand-eye chain is
/// applied. That level is evaluated wholly from `rig_stage` — its cameras, rig
/// extrinsics and target poses — so it reads the rig stage's own fit even when
/// the hand-eye BA refined the cameras further.
#[doc(hidden)]
pub fn rig_handeye_report_with_rig_stage<M>(
    export: &RigHandeyeExport,
    dataset: &RigDataset<M>,
    rig_stage: &RigStageReprojection,
) -> Result<ReprojReport, Error> {
    let ncam = export.cameras.len();
    let num_views = dataset.views.len();

    let intrinsic = intrinsic_floor_rig_from_export(&export.cameras, dataset)?;
    let intrinsic_level =
        LevelReport::from_residuals(ReprojLevel::Intrinsic, intrinsic, ncam, num_views);

    let rig_residuals = rig_stage_residuals(dataset, rig_stage)?;
    let rig_level = LevelReport::from_residuals(
        ReprojLevel::RigExtrinsic,
        rig_residuals.clone(),
        ncam,
        num_views.max(max_pose(&rig_residuals) + 1),
    );

    let handeye_residuals = export.diagnostics.per_feature_residuals.target.clone();
    let handeye_level = LevelReport::from_residuals(
        ReprojLevel::Handeye,
        handeye_residuals.clone(),
        ncam,
        num_views.max(max_pose(&handeye_residuals) + 1),
    );
    Ok(ReprojReport::from_levels(vec![
        intrinsic_level,
        rig_level,
        handeye_level,
    ]))
}

/// Intrinsic floor for a rig dataset: a free per-`(camera, view)` board pose
/// recovered by PnP (homography seed for planar targets, EPnP fallback) +
/// pose-only refinement, using each camera's final calibrated intrinsics. Shared
/// by [`rig_extrinsics_report`] and [`rig_handeye_report_with_rig_stage`].
fn intrinsic_floor_rig_from_export<M>(
    cameras: &[CameraParams],
    dataset: &RigDataset<M>,
) -> Result<Vec<TargetFeatureResidual>, Error> {
    let camera_ks: Vec<_> = cameras.iter().map(|camera| camera.intrinsics).collect();
    Ok(intrinsic_floor_rig(
        &rig_camera_models(cameras)?,
        &camera_ks,
        dataset,
    ))
}

fn intrinsic_floor_rig<C, M>(
    cameras: &[C],
    camera_ks: &[FxFyCxCy<f64>],
    dataset: &RigDataset<M>,
) -> Vec<TargetFeatureResidual>
where
    C: FloorCamera,
{
    let mut out = Vec::new();
    for (cam_idx, cam) in cameras.iter().enumerate() {
        let Some(k) = camera_ks.get(cam_idx) else {
            continue;
        };
        for (view_idx, view) in dataset.views.iter().enumerate() {
            let Some(obs) = view.obs.cameras.get(cam_idx).and_then(|c| c.as_ref()) else {
                continue;
            };
            let Some(pose) = intrinsic_floor_view(cam, k, &obs.points_3d, &obs.points_2d) else {
                continue;
            };
            push_view_residuals(
                &mut out,
                cam,
                &pose,
                &obs.points_3d,
                &obs.points_2d,
                view_idx,
                cam_idx,
                // A free per-camera pose absorbs a cover's refraction.
                None,
            );
        }
    }
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// Intrinsic floor (the only genuinely new computation)
// ─────────────────────────────────────────────────────────────────────────────

/// Solve the per-view board pose `cam_se3_target` (`T_C_W`) for one
/// `(camera, view)`: a linear seed (from bearings for a planar target, EPnP
/// otherwise) refined by a pose-only Gauss-Newton minimization of reprojection
/// error through the *full* calibrated camera model, so the intrinsic level is
/// a genuine per-view reprojection minimum rather than the looser linear
/// solution.
///
/// Returns `None` when there are fewer than four corners or the seed fails.
fn intrinsic_floor_view<C>(
    camera: &C,
    k: &FxFyCxCy<f64>,
    obs_3d: &[Pt3],
    obs_2d: &[Pt2],
) -> Option<Iso3>
where
    C: FloorCamera,
{
    let seed = seed_view_pose(camera, k, obs_3d, obs_2d)?;
    Some(refine_pose_only(camera, &seed, obs_3d, obs_2d))
}

/// A linear seed of the board pose `cam_se3_target` (`T_C_W`) of one view,
/// from `camera` alone: no other pose enters it.
///
/// Calibration targets are planar (Z = 0 in the board frame), and for
/// coplanar points EPnP's control-point construction is degenerate — so for
/// a planar target the seed comes from the bearings of the pixels
/// back-projected through the full camera (any central projection, rays
/// beyond 90° included). EPnP with the pinhole intrinsics `k` is kept as the
/// fallback for a rare non-planar target.
///
/// Returns `None` when there are fewer than four corners or the seed fails.
fn seed_view_pose<C>(camera: &C, k: &FxFyCxCy<f64>, obs_3d: &[Pt3], obs_2d: &[Pt2]) -> Option<Iso3>
where
    C: FloorCamera,
{
    if obs_3d.len() < 4 || obs_3d.len() != obs_2d.len() {
        return None;
    }
    let max_z = obs_3d.iter().fold(0.0_f64, |m, p| m.max(p.z.abs()));
    if max_z < 1e-6 {
        let world2d: Vec<Pt2> = obs_3d.iter().map(|p| Pt2::new(p.x, p.y)).collect();
        let bearings: Vec<Vector3<f64>> = obs_2d.iter().map(|p| camera.bearing(p)).collect();
        estimate_planar_pose_from_bearings(&world2d, &bearings).ok()
    } else {
        pnp::epnp(obs_3d, obs_2d, k).ok()
    }
}

/// A camera the intrinsic floor can seed a pose with: it projects and
/// back-projects.
trait FloorCamera: CameraProject {
    /// The direction of the ray through `pixel`, camera frame.
    fn bearing(&self, pixel: &Pt2) -> Vector3<f64>;
}

impl<P, D, Sm, K> FloorCamera for Camera<f64, P, D, Sm, K>
where
    P: ProjectionModel<f64>,
    D: DistortionModel<f64>,
    Sm: SensorModel<f64>,
    K: IntrinsicsModel<f64>,
{
    fn bearing(&self, pixel: &Pt2) -> Vector3<f64> {
        self.backproject_pixel(pixel).direction
    }
}

/// Pose-only Gauss-Newton refinement of `cam_se3_target` (`T_C_W`).
///
/// Minimizes `Σ‖project(camera, pose·p3d) − p2d‖²` over the 6-DOF pose with a
/// numeric Jacobian on the left se(3) tangent (rotation first, then translation),
/// seeded from `seed`. A fixed small iteration count with a step-improvement
/// guard; returns the best pose seen. The EPnP seed is already close, so this
/// only polishes it to the reprojection minimum.
fn refine_pose_only<C>(camera: &C, seed: &Iso3, obs_3d: &[Pt3], obs_2d: &[Pt2]) -> Iso3
where
    C: CameraProject,
{
    const MAX_ITERS: usize = 10;
    const EPS: f64 = 1e-6;

    let cost = |pose: &Iso3| -> f64 {
        let mut s = 0.0;
        for (p3d, p2d) in obs_3d.iter().zip(obs_2d.iter()) {
            let p_cam = pose * p3d;
            if let Some(proj) = camera.project_camera_point(&p_cam.coords) {
                s += (proj.coords - p2d.coords).norm_squared();
            }
        }
        s
    };

    let residual_at = |pose: &Iso3, idx: usize| -> Option<Vector2<f64>> {
        let p_cam = pose * obs_3d[idx];
        camera
            .project_camera_point(&p_cam.coords)
            .map(|proj| proj.coords - obs_2d[idx].coords)
    };

    let mut pose = *seed;
    let mut best_pose = pose;
    let mut best_cost = cost(&pose);

    for _ in 0..MAX_ITERS {
        // Normal equations H = JᵀJ, g = Jᵀr via numeric Jacobian on the left
        // tangent δ ∈ se(3): pose(δ) = exp(δ) * pose.
        let mut h = Matrix6::<f64>::zeros();
        let mut g = Vector6::<f64>::zeros();

        for i in 0..obs_3d.len() {
            let Some(r_i) = residual_at(&pose, i) else {
                continue;
            };
            let mut j_i = Matrix2x6::<f64>::zeros();
            let mut ok = true;
            for c in 0..6 {
                let mut delta = Vector6::zeros();
                delta[c] = EPS;
                let perturbed = apply_left_tangent(&pose, &delta);
                let Some(r_p) = residual_at(&perturbed, i) else {
                    ok = false;
                    break;
                };
                let col = (r_p - r_i) / EPS;
                j_i[(0, c)] = col[0];
                j_i[(1, c)] = col[1];
            }
            if !ok {
                continue;
            }
            h += j_i.transpose() * j_i;
            g += j_i.transpose() * r_i;
        }

        let h_damped = h + Matrix6::from_diagonal_element(1e-9);
        let Some(step) = h_damped.lu().solve(&(-g)) else {
            break;
        };
        let candidate = apply_left_tangent(&pose, &step);
        let candidate_cost = cost(&candidate);
        if candidate_cost < best_cost {
            best_cost = candidate_cost;
            best_pose = candidate;
            pose = candidate;
        } else {
            break;
        }
    }

    best_pose
}

/// Apply a left se(3) tangent increment to a pose: `exp(δ) * pose`.
///
/// `delta` is `[ωx, ωy, ωz, vx, vy, vz]` (rotation first).
fn apply_left_tangent(pose: &Iso3, delta: &SVector<f64, 6>) -> Iso3 {
    use nalgebra::{Translation3, UnitQuaternion, Vector3};
    let omega = Vector3::new(delta[0], delta[1], delta[2]);
    let v = Vector3::new(delta[3], delta[4], delta[5]);
    let rot = UnitQuaternion::from_scaled_axis(omega);
    let trans = Translation3::from(v);
    Iso3::from_parts(trans, rot) * pose
}

// ─────────────────────────────────────────────────────────────────────────────
// Internal helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Largest `pose` index across a residual slice, or 0 if empty.
fn max_pose(residuals: &[TargetFeatureResidual]) -> usize {
    residuals.iter().map(|r| r.view).max().unwrap_or(0)
}

/// Intrinsic floor for a generic single-camera view slice.
fn intrinsic_floor_single_cam<C, M>(
    camera: &C,
    k: &FxFyCxCy<f64>,
    views: &[View<M>],
    cam_idx: usize,
) -> Vec<TargetFeatureResidual>
where
    C: FloorCamera,
{
    let mut out = Vec::new();
    for (view_idx, view) in views.iter().enumerate() {
        let p3d = &view.obs.points_3d;
        let p2d = &view.obs.points_2d;
        let Some(pose) = intrinsic_floor_view(camera, k, p3d, p2d) else {
            continue;
        };
        push_view_residuals(&mut out, camera, &pose, p3d, p2d, view_idx, cam_idx, None);
    }
    out
}

/// Intrinsic floor over hand-eye views (single camera).
fn intrinsic_floor_handeye<C>(
    camera: &C,
    k: &FxFyCxCy<f64>,
    views: &[SingleCamHandeyeView],
    cam_idx: usize,
) -> Vec<TargetFeatureResidual>
where
    C: FloorCamera,
{
    let mut out = Vec::new();
    for (view_idx, view) in views.iter().enumerate() {
        let p3d = &view.obs.points_3d;
        let p2d = &view.obs.points_2d;
        let Some(pose) = intrinsic_floor_view(camera, k, p3d, p2d) else {
            continue;
        };
        push_view_residuals(&mut out, camera, &pose, p3d, p2d, view_idx, cam_idx, None);
    }
    out
}

/// The distance of each feature of `obs` from its prediction with the target
/// at `cam_se3_target`, seen through `cover` and moved by its blur as
/// `blur_shift` says when there are such; `None` where a point does not
/// project to a finite pixel.
fn prediction_errors(
    camera: &impl CameraProject,
    cam_se3_target: &Iso3,
    obs: &CorrespondenceView,
    cover: Option<&TargetCover>,
    blur_shift: Option<&BlurShift>,
) -> Vec<Option<f64>> {
    obs.iter()
        .enumerate()
        .map(|(i, (p3d, p2d))| {
            let seen = cover.map_or(*p3d, |c| c.exit_point_in_view(cam_se3_target, p3d));
            let [du, dv] = match (blur_shift, obs.blur(i)) {
                (Some(shift), Some(blur)) => shift.shift_px(blur.sigma_px()),
                _ => [0.0, 0.0],
            };
            camera
                .project_camera_point(&(cam_se3_target * seen).coords)
                .map(|projected| {
                    let e = projected.coords - p2d.coords;
                    (e.x + du).hypot(e.y + dv)
                })
                .filter(|e| e.is_finite())
        })
        .collect()
}

/// Reproject one view's corners under `cam_se3_target`, seen through
/// `cover` when there is one, and push one [`TargetFeatureResidual`] per
/// corner with the given `pose` / `camera` index.
///
/// `TargetFeatureResidual` is `#[non_exhaustive]` in the core crate, so it cannot
/// be built with a struct literal from here; we default-construct then assign the
/// public fields.
#[allow(clippy::field_reassign_with_default)]
#[allow(clippy::too_many_arguments)] // one view's data and its indices
fn push_view_residuals(
    out: &mut Vec<TargetFeatureResidual>,
    camera: &impl CameraProject,
    cam_se3_target: &Iso3,
    obs_3d: &[Pt3],
    obs_2d: &[Pt2],
    view_idx: usize,
    cam_idx: usize,
    cover: Option<&TargetCover>,
) {
    for (feature, (p3d, p2d)) in obs_3d.iter().zip(obs_2d.iter()).enumerate() {
        let seen = cover.map_or(*p3d, |c| c.exit_point_in_view(cam_se3_target, p3d));
        let p_cam = cam_se3_target * seen;
        let (projected_px, error_px) = match camera.project_camera_point(&p_cam.coords) {
            Some(proj) => (
                Some([proj.x, proj.y]),
                Some((proj.coords - p2d.coords).norm()),
            ),
            None => (None, None),
        };
        let mut r = TargetFeatureResidual::default();
        r.view = view_idx;
        r.camera = cam_idx;
        r.feature = feature;
        r.target_xyz_m = [p3d.x, p3d.y, p3d.z];
        r.observed_px = [p2d.x, p2d.y];
        r.projected_px = projected_px;
        r.error_px = error_px;
        out.push(r);
    }
}

/// Recompute the rig-extrinsic constrained residuals from the export's cameras
/// and the `cam_se3_rig * rig_se3_target` chain, for the rare case the export
/// does not carry its own `per_feature_residuals.target`.
///
/// Iterates view-major, camera-inner (skipping camera-`None` slots), matching the
/// workspace indexing convention.
fn rig_constrained_residuals<M>(
    export: &RigExtrinsicsExport,
    dataset: &RigDataset<M>,
) -> Result<Vec<TargetFeatureResidual>, Error> {
    let models = rig_camera_models(&export.cameras)?;
    let mut out = Vec::new();
    for (view_idx, view) in dataset.views.iter().enumerate() {
        let Some(rig_se3_target) = export.rig_se3_target.get(view_idx) else {
            continue;
        };
        for (cam_idx, camera) in models.iter().enumerate() {
            let Some(obs) = view.obs.cameras.get(cam_idx).and_then(|c| c.as_ref()) else {
                continue;
            };
            let cam_se3_target = export.cam_se3_rig[cam_idx] * rig_se3_target;
            push_view_residuals(
                &mut out,
                camera,
                &cam_se3_target,
                &obs.points_3d,
                &obs.points_2d,
                view_idx,
                cam_idx,
                export.target_cover.as_ref(),
            );
        }
    }
    if let Some(shifts) = &export.blur_shifts {
        apply_blur_shift(&mut out, shifts, |view, camera| {
            rig_obs(dataset, view, camera)
        });
    }
    Ok(out)
}

/// The rig stage's own residuals: its target poses through its rig
/// extrinsics and its cameras.
fn rig_stage_residuals<M>(
    dataset: &RigDataset<M>,
    rig_stage: &RigStageReprojection,
) -> Result<Vec<TargetFeatureResidual>, Error> {
    let mut out = compute_rig_target_residuals(
        &rig_camera_models(&rig_stage.cameras)?,
        dataset,
        &rig_stage.cam_se3_rig,
        &rig_stage.rig_se3_target,
        rig_stage.target_cover.as_ref(),
    )?;
    if let Some(shifts) = &rig_stage.blur_shifts {
        apply_blur_shift(&mut out, shifts, |view, camera| {
            rig_obs(dataset, view, camera)
        });
    }
    Ok(out)
}

/// The observations of `camera` in `view` of `dataset`, if it saw the
/// target there.
fn rig_obs<M>(dataset: &RigDataset<M>, view: usize, camera: usize) -> Option<&CorrespondenceView> {
    dataset
        .views
        .get(view)
        .and_then(|v| v.obs.cameras.get(camera))
        .and_then(Option::as_ref)
}

#[cfg(test)]
mod tests;
