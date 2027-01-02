//! Step-option types shared across problem modules.
//!
//! Each calibration problem exposes step functions (`step_init`, `step_optimize`,
//! …) that accept an optional per-invocation options struct overriding session
//! config. Several of these option structs are identical across problems — the
//! intrinsics init/optimize options are common to every intrinsics-bearing
//! problem, the rig init/optimize options to the two rig problems, and the
//! hand-eye init/optimize options to the two hand-eye problems.
//!
//! This module holds the single canonical definition of each shared struct.
//! Problem modules re-export the types they use (e.g.
//! `planar_intrinsics::IntrinsicsInitOptions`), so existing paths keep
//! resolving — they now all point at one type, and the contract cannot
//! silently diverge per problem.
//!
//! The [`config`] submodule holds the sibling set of shared **config**
//! sub-structs — the grouped building blocks that top-level
//! `*Config` types embed (`intrinsics_init: IntrinsicsInitConfig`, `solver:
//! SolverConfig`, ...). Those are persisted configuration; the types at this
//! module's top level are ephemeral per-call step overrides. Keeping them in
//! separate modules avoids confusing the two.
//!
//! [`CalibratedCameras`] reads any export's cameras and their projection
//! uncertainty. Every `*Export` carries its problem kind, the manifest
//! crate's `ProblemKind`, in its `kind` field.

/// Shared config sub-structs embedded by grouped top-level `*Config` types.
pub mod config;

mod cameras;
mod diagnostics;
mod export_version;
pub(crate) mod former_backend;
pub(crate) use cameras::split_camera_label;
pub use cameras::{CalibratedCameras, calibrated_cameras};
pub use diagnostics::ExportDiagnostics;
pub(crate) use diagnostics::{apply_blur_shift, one_camera_target_residuals};
pub(crate) use export_version::read_export;
pub(crate) use export_version::read_export_value;
pub(crate) use export_version::read_schema_version;
pub use export_version::{VersionedExport, check_export_version};
// The manual seed and the results of the one-camera intrinsics stages
// (planar intrinsics, single-camera hand-eye).
pub use crate::planar_family::{
    IntrinsicsInitResult, IntrinsicsManualInit, IntrinsicsOptimizeResult,
};
// The seeds and results of the stages the rig problems share (rig
// extrinsics, rig hand-eye), and the hand-eye refinement result both hand-eye
// problems share.
pub use crate::rig_family::{
    HandeyeOptimizeResult, RigInitResult, RigIntrinsicsInitResult, RigIntrinsicsManualInit,
    RigIntrinsicsOptimizeResult, RigManualInit, RigOptimizeResult, RigPoses,
};
pub(crate) use vision_calibration_dataset::ProblemKind;
// Input and output types shared by several problem types: the robot pose of
// a hand-eye view, a rig view with laser pixels, the hand-eye estimate and
// the hand-eye solution its parameters and the rig hand-eye exports carry.
pub use vision_calibration_optim::{
    HandeyeEstimate, HandeyeParams, HandeyeSolution, RigLaserlineView, RobotPoseMeta,
    RobotPoseSigma, RobotRefinement, RobotSigmaParts,
};

/// The supertrait that seals [`CalibratedCameras`]: the exports of this crate
/// implement it, so a method added to the trait later is not a breaking change.
pub(crate) mod sealed {
    pub trait Sealed {}
}

use serde::{Deserialize, Serialize};

/// Options for an intrinsics initialization step.
///
/// These options override session config for a single step invocation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct IntrinsicsInitOptions {
    /// Override the number of iterations for iterative estimation.
    pub iterations: Option<usize>,
}

impl IntrinsicsInitOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Options for an intrinsics optimization step.
///
/// These options override session config for a single step invocation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct IntrinsicsOptimizeOptions {
    /// Override the maximum number of iterations.
    pub max_iters: Option<usize>,
    /// Override verbosity level.
    pub verbosity: Option<usize>,
}

impl IntrinsicsOptimizeOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Options for a hand-eye initialization step.
///
/// These options override session config for a single step invocation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct HandeyeInitOptions {
    /// Override the closed-form solver.
    pub method: Option<vision_calibration_linear::handeye::HandeyeMethod>,
    /// Override minimum motion angle (degrees).
    pub min_motion_angle_deg: Option<f64>,
}

impl HandeyeInitOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Options for a hand-eye optimization step.
///
/// These options override session config for a single step invocation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct HandeyeOptimizeOptions {
    /// Override the maximum number of iterations.
    pub max_iters: Option<usize>,
    /// Override verbosity level.
    pub verbosity: Option<usize>,
}

impl HandeyeOptimizeOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Options for a rig initialization step.
///
/// These options override session config for a single step invocation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct RigInitOptions {
    /// Override `rig.pose_averaging`, how the linear rig fit averages the
    /// per-camera target poses. A seeded rig skips the fit and ignores it.
    pub pose_averaging: Option<config::PoseAveraging>,
}

impl RigInitOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Options for a rig optimization step.
///
/// These options override session config for a single step invocation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct RigOptimizeOptions {
    /// Override the maximum number of iterations.
    pub max_iters: Option<usize>,
    /// Override verbosity level.
    pub verbosity: Option<usize>,
}

impl RigOptimizeOptions {
    /// Construct empty step overrides.
    pub fn new() -> Self {
        Self::default()
    }
}
