//! Non-linear least-squares refinement for camera calibration: the
//! optimization engine behind the `vision-calibration` sessions.
//!
//! Each calibration problem is lowered to a backend-agnostic
//! intermediate representation (parameter blocks on their manifolds,
//! autodiff residual factors, robust losses) and solved by one
//! Levenberg–Marquardt loop over two linearization engines, the crate's own
//! (the default) and factrs (the only one in a WebAssembly build), selected by
//! [`SolverBackend`].
//!
//! # Public surface
//!
//! This crate's documented items are the vocabulary and results the
//! pipeline's sessions hand to callers:
//!
//! - the solve vocabulary: [`RobustLoss`], [`SolverBackend`], [`HandeyeMode`],
//!   [`LaserlineResidualType`];
//! - each problem's estimate and parameters ([`PlanarIntrinsicsEstimate`],
//!   [`HandeyeEstimate`], [`LaserlineEstimate`], …) with their
//!   [`SolveReport`];
//! - the input types of the laser and hand-eye problems ([`RobotPoseMeta`],
//!   [`LaserlineView`], [`RigLaserlineView`], …) and the laser plane ([`vision_calibration_core::LaserPlane`]);
//! - projection uncertainty ([`projection_uncertainty`]) and the residual
//!   helpers the analysis reports use;
//! - [`problem`]: a least-squares problem of your own, with residuals you
//!   write and the library's reprojection residual, solved with its
//!   covariance.
//!
//! The solve entry points (`optimize_*`) and their option structs are public
//! for the workspace's own crates but hidden from these docs and outside the
//! semver promise: they change whenever a pipeline step does. Calibrate
//! through the step functions of `vision-calibration` instead.
//!
//! # Example
//!
//! A parameter covariance labels its rows by parameter name;
//! [`camera_parameters`] lists a camera's parameters in that order:
//!
//! ```
//! use vision_calibration_core::{
//!     BrownConrady5, CameraParams, DistortionParams, FxFyCxCy, ProjectionParams, SensorParams,
//! };
//! use vision_calibration_optim::camera_parameters;
//!
//! let camera = CameraParams::new(
//!     ProjectionParams::Pinhole,
//!     DistortionParams::BrownConrady5 { params: BrownConrady5::default() },
//!     SensorParams::Identity,
//!     FxFyCxCy { fx: 800.0, fy: 780.0, cx: 640.0, cy: 360.0 },
//! );
//! let labels: Vec<&str> = camera_parameters(&camera)?.iter().map(|(label, _)| *label).collect();
//! assert_eq!(labels[..4], ["fx", "fy", "cx", "cy"]);
//! assert!(labels.contains(&"k1"));
//! # Ok::<(), vision_calibration_optim::Error>(())
//! ```

mod backend;
mod error;
mod factors;
mod information;
mod ir;
mod params;
pub mod problem;
mod problems;
mod projection;
mod uncertainty;

pub use error::Error;

// The IR (`ProblemIR` and its factor/parameter/manifold vocabulary), the
// backend dispatch, and the parameter-packing helpers are *implementation*.
// They are how a problem is lowered to a solver, not something a caller
// assembles: the factor kernels `expect` invariants that only this crate's
// builders establish, so a hand-built IR panics inside the solve loop rather
// than failing to compile. Callers reach for the `optimize_*` entry points
// below, which is what every consumer in this workspace does.
pub use crate::backend::{SolveReport, SolveTermination, SolverBackend};
pub use crate::ir::{DistortionKind, HandeyeMode, RobustLoss};
pub use crate::problems::{RobotPoseSigma, RobotRefinement, RobotSigmaParts};
pub use crate::projection::{ProjectionUncertainty, camera_parameters, projection_uncertainty};

// The results of each problem: its estimate, parameters and input types.
pub use crate::problems::handeye::{
    HandeyeEstimate, HandeyeParams, HandeyeSolution, RobotPoseMeta, handeye_observer_se3_target,
};
pub use crate::problems::laserline_bundle::{
    LaserlineDataset, LaserlineEstimate, LaserlineMeta, LaserlineParams, LaserlineResidualType,
    LaserlineStats, LaserlineView,
};
// Workspace-internal: the statistics the laser problem types fill their
// exports with. Hidden from the docs and outside the semver promise.
#[doc(hidden)]
pub use crate::problems::laserline_bundle::compute_laserline_stats;
pub use crate::problems::laserline_rig_bundle::{
    RigLaserlineDataset, RigLaserlineEstimate, RigLaserlineView,
};
pub use crate::problems::planar_intrinsics::{PlanarIntrinsicsEstimate, PlanarIntrinsicsParams};
pub use crate::problems::rig_extrinsics::{RigExtrinsicsEstimate, RigExtrinsicsParams};
pub use crate::problems::rig_handeye_laserline_bundle::{
    RigHandeyeLaserlineEstimate, RigHandeyeLaserlineParams, RigHandeyeLaserlinePerCamStats,
    RigHandeyeLaserlineView,
};

// Workspace-internal: the solve entry points and their options, and the
// helpers the pipeline crate builds its steps from. They are public so the
// pipeline (and the workspace's benchmarks) can call them, hidden from the
// documentation, and outside the semver promise: they change whenever a
// pipeline step does. Calibrate through the pipeline's step functions.
#[doc(hidden)]
pub use crate::backend::BackendSolveOptions;
#[doc(hidden)]
pub use crate::information::{
    RigHandeyeGeometry, RigViewInformation, RobotPose, ViewInformation, ViewPose,
    rig_handeye_view_information, view_information,
};
#[doc(hidden)]
pub use crate::params::camera::CameraBounds;
#[doc(hidden)]
pub use crate::params::distortion::with_leading_radial;
#[doc(hidden)]
pub use crate::problems::handeye::{
    HandeyeDataset, HandeyeSolveOptions, apply_robot_delta, optimize_handeye,
};
#[doc(hidden)]
pub use crate::problems::laserline_bundle::{
    LaserResidualRecords, LaserlineSolveOptions, compute_laserline_feature_residuals,
    optimize_laserline,
};
#[doc(hidden)]
pub use crate::problems::laserline_rig_bundle::{
    RigLaserlineSolveOptions, RigLaserlineUpstream, compute_rig_laserline_feature_residuals,
    handeye_upstream_uncertainty, optimize_rig_laserline,
};
#[doc(hidden)]
pub use crate::problems::planar_intrinsics::{
    DeferredPlanarEstimate, PlanarIntrinsicsSolveOptions, optimize_planar_intrinsics,
    optimize_planar_intrinsics_deferred, optimize_planar_intrinsics_warm_start,
};
#[doc(hidden)]
pub use crate::problems::rig_extrinsics::{
    RigExtrinsicsDataset, RigExtrinsicsSolveOptions, optimize_rig_extrinsics,
    optimize_rig_extrinsics_warm_start,
};
#[doc(hidden)]
pub use crate::problems::rig_handeye_laserline_bundle::{
    RigHandeyeLaserlineDataset, RigHandeyeLaserlineSolveOptions, evaluate_rig_handeye_laserline,
    optimize_rig_handeye_laserline,
};
#[doc(hidden)]
pub use crate::problems::scheimpflug_intrinsics::{
    ScheimpflugStagedInitOptions, optimize_scheimpflug_intrinsics_staged,
    optimize_scheimpflug_intrinsics_staged_deferred,
};
#[doc(hidden)]
pub use crate::projection::{CameraJacobian, ProjectedPoint, projection_covariance_at};

#[cfg(test)]
mod tests;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
