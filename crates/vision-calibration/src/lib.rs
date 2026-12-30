//! High-level entry crate for the `calibration-rs` camera calibration library.
//!
//! This crate provides a unified API for camera calibration workflows:
//! - Single-camera intrinsics calibration (Zhang's method with distortion), for
//!   a straight or tilted (Scheimpflug) sensor
//! - Single-camera hand-eye calibration (camera on robot arm)
//! - Laserline device calibration (camera + laser plane)
//! - Multi-camera rig extrinsics calibration
//! - Multi-camera rig + hand-eye calibration
//! - Rig laserline device calibration (frozen rig hand-eye as input)
//! - Joint rig + hand-eye + laserline calibration
//!
//! Alongside the workflows it exposes dataset manifests ([`dataset`]), target
//! detection ([`detect`]) and multiple-view geometry ([`mvg`]).
//!
//! # Quick Start
//!
//! Eight synthetic views of an 8×6 board (40 mm pitch) calibrate a camera
//! (the `synthetic` module needs the `synthetic` feature):
//!
//! ```
//! use vision_calibration::planar_intrinsics::{step_init, step_optimize};
//! use vision_calibration::session::CalibrationSession;
//! use vision_calibration::planar_intrinsics::PlanarIntrinsicsProblem;
//! use vision_calibration::core::{BrownConrady5, FxFyCxCy, PlanarDataset, View, make_pinhole_camera};
//! use vision_calibration::synthetic::{planar, poses};
//! # fn main() -> anyhow::Result<()> {
//!
//! let truth = make_pinhole_camera(
//!     FxFyCxCy { fx: 800.0, fy: 780.0, cx: 640.0, cy: 360.0 },
//!     BrownConrady5 { k1: 0.05, k2: -0.02, ..BrownConrady5::default() },
//! );
//! let board = planar::grid_points(8, 6, 0.04);
//! let specs = poses::seeded_board_pose_specs(8, 0.35, 3);
//! let poses = poses::centered_board_poses(&specs, (0.14, 0.10), 0.6);
//! let views = planar::project_views_all(&truth, &board, &poses)?;
//! let dataset = PlanarDataset::new(views.into_iter().map(View::without_meta).collect())?;
//!
//! let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
//! session.set_input(dataset)?;
//! step_init(&mut session, None)?; // Zhang's method, closed form
//! step_optimize(&mut session, None)?; // non-linear refinement
//! // or both at once: vision_calibration::planar_intrinsics::run_calibration
//!
//! let export = session.export()?;
//! assert!((export.camera.intrinsics.fx - 800.0).abs() < 1e-3);
//! # Ok(())
//! # }
//! ```
//!
//! On real images, a [`dataset::DatasetSpec`] manifest names the images, the
//! target and the workflow, and
//! [`DatasetRun`](dataset_runner::DatasetRun) detects the target and runs the
//! workflow; [`dataset::samples`] lists sample datasets with
//! ready manifests. Each problem type below has a runnable example.
//!
//! # Module Organization
//!
//! ## High-Level Calibration Workflows
//!
//! - [`session`] - Session framework (`CalibrationSession`, `ProblemType`)
//! - [`control`] - Progress reports and cancellation of a long-running call
//! - [`planar_intrinsics`] - Single-camera intrinsics (Zhang's method), any camera model
//! - [`single_cam_handeye`] - Single camera + hand-eye calibration
//! - [`rig_extrinsics`] - Multi-camera rig extrinsics
//! - [`rig_handeye`] - Multi-camera rig + hand-eye
//! - [`laserline_device`] - Single camera + laser plane device
//! - [`rig_laserline_device`] - Multi-camera rig + laser plane device
//! - [`rig_handeye_laserline`] - Joint rig + hand-eye + laser plane calibration
//!
//! ## Data, Detection and Geometry
//!
//! - [`dataset`] / [`dataset_runner`] - Dataset manifests and manifest-driven runs
//! - [`project`] - Calibration projects: a dataset, its configuration changes,
//!   exclusions and run history, and the library of projects
//! - [`detect`] - Calibration-target detection
//! - [`interchange`] - Calibrations as OpenCV, ROS and Kalibr files, written
//!   and read
//! - [`mvg`] - Two-view solvers and N-view MVG (bundle adjustment,
//!   rectification, dense stereo)
//!
//! ## Foundation Crates (Advanced Users)
//!
//! - [`core`] - Math types and camera models
//! - [`optim`] - Non-linear least-squares optimization, and
//!   [`optim::problem`] for a problem of your own
//! - [`init`] - Closed-form initial values (Zhang, fisheye, PnP, hand-eye, planes)
//! - `synthetic` (feature `synthetic`) - Synthetic data generation for tests
//!   and examples
//!
//! # Session API
//!
//! All calibration workflows use the [`session::CalibrationSession`] state container.
//! Each problem type has its own set of step functions — see the table below
//! and the per-module documentation for details.
//!
//! The common pattern is:
//! 1. Create a session for the problem type
//! 2. Set input data with `set_input`
//! 3. Optionally configure with `update_config`
//! 4. Run the problem-specific step functions (or a convenience `run_calibration`)
//! 5. Export results with `export`
//!
//! # Available Problem Types
//!
//! | Problem Type | Input | Steps |
//! |--------------|-------|-------|
//! | [`PlanarIntrinsicsProblem`](planar_intrinsics) | `PlanarIntrinsicsInput` | `step_init` → `step_optimize` |
//! | [`SingleCamHandeyeProblem`](single_cam_handeye) | `SingleCamHandeyeInput` | `step_intrinsics_init` → `step_intrinsics_optimize` → `step_handeye_init` → `step_handeye_optimize` |
//! | [`RigExtrinsicsProblem`](rig_extrinsics) | `RigExtrinsicsInput` | `step_intrinsics_init_all` → `step_intrinsics_optimize_all` → `step_rig_init` → `step_rig_optimize` |
//! | [`RigHandeyeProblem`](rig_handeye) | `RigHandeyeInput` | `step_intrinsics_init_all` → `step_intrinsics_optimize_all` → `step_rig_init` → `step_rig_optimize` → `step_handeye_init` → `step_handeye_optimize` |
//! | [`LaserlineDeviceProblem`](laserline_device) | `LaserlineDeviceInput` | `step_init` → `step_optimize` |
//! | [`RigLaserlineDeviceProblem`](rig_laserline_device) | `RigLaserlineDeviceInput` | `step_init` → `step_optimize` |
//! | [`RigHandeyeLaserlineProblem`](rig_handeye_laserline) | `RigHandeyeLaserlineInput` | `run_calibration` (joint solve), or `run_calibration_with_seed` from an earlier rig hand-eye result or given laser planes |
//!
//! # WebAssembly
//!
//! The crate builds for `wasm32-unknown-unknown` with a JavaScript host (a
//! browser, Node) and nothing to add, the `fetch` feature aside. Every workflow runs there, on the
//! [`Factrs`](optim::SolverBackend::Factrs) backend, the default of that
//! target. A config that names `TinySolver`, a residual of your own and the
//! [`mvg`] functions that need that backend return an error, and so does
//! everything that reads files; [`detect`] takes an image in memory.

#![deny(missing_docs)]

/// Typed error returned by all public calibration step functions.
pub use vision_calibration_pipeline::Error;

/// The linear-algebra crate the math types are built on (`Iso3`, `Pt2`, …
/// are nalgebra types). Use this re-export to name nalgebra types in the
/// version this library was built with.
pub use nalgebra;

// ═══════════════════════════════════════════════════════════════════════════════
// Session Framework
// ═══════════════════════════════════════════════════════════════════════════════

/// Session framework for structured calibration workflows.
///
/// Provides mutable state containers, step functions, and JSON checkpointing.
pub mod session {
    pub use vision_calibration_pipeline::session::{
        CalibrationSession, ExportRecord, InvalidationPolicy, LogEntry, ProblemType,
        SessionMetadata,
    };
}

/// Progress reports and cooperative cancellation of a long-running call.
///
/// A [`RunControl`](control::RunControl) carries an optional
/// [`CancelToken`](control::CancelToken) and observers. Hand it to a
/// session ([`CalibrationSession::set_control`](session::CalibrationSession::set_control)),
/// to a [`dataset_runner::DatasetRun`] and the `build_*_input`
/// converters, or to [`optim::problem::solve`] through its options: the call
/// reports each image read, each step of `run_calibration` and each solver
/// iteration as a [`Progress`](control::Progress), and stops with a
/// `Cancelled` error at the next of those points once the token is
/// cancelled. Progress is a side channel: a run with an observer returns
/// exactly what it returns without one.
///
/// ```
/// use vision_calibration::control::{CancelToken, Progress, RunControl};
///
/// let token = CancelToken::new();
/// let control = RunControl::new()
///     .with_cancel(token.clone())
///     .with_observer(|progress| {
///         if let Progress::Iteration { iter, cost, .. } = progress {
///             eprintln!("iteration {iter}: cost {cost:.3e}");
///         }
///     });
/// // Hand `token` to whatever stops the run: a Ctrl-C handler, a button.
/// # let _ = (control, token);
/// ```
pub mod control {
    pub use vision_calibration_core::{CancelToken, Cancelled, Progress, RunControl};
}

/// Types shared by several problem modules, defined once here.
///
/// - The step options of the stages several problems share: intrinsics,
///   rig and hand-eye init and optimize (`IntrinsicsInitOptions`, …).
/// - The seed and results of the one-camera intrinsics stages (planar
///   intrinsics, single-camera hand-eye):
///   [`IntrinsicsManualInit`](common::IntrinsicsManualInit),
///   [`IntrinsicsInitResult`](common::IntrinsicsInitResult) and
///   [`IntrinsicsOptimizeResult`](common::IntrinsicsOptimizeResult).
/// - The seeds and results of the stages both rig problems (rig extrinsics,
///   rig hand-eye) run: [`RigIntrinsicsManualInit`](common::RigIntrinsicsManualInit),
///   [`RigIntrinsicsInitResult`](common::RigIntrinsicsInitResult) and
///   [`RigIntrinsicsOptimizeResult`](common::RigIntrinsicsOptimizeResult) of
///   the per-camera intrinsics stages, [`RigManualInit`](common::RigManualInit)
///   (with its [`RigPoses`](common::RigPoses)) and
///   [`RigInitResult`](common::RigInitResult) of the rig init,
///   [`RigOptimizeResult`](common::RigOptimizeResult) of the rig bundle
///   adjustment, and [`HandeyeOptimizeResult`](common::HandeyeOptimizeResult)
///   of the hand-eye refinement both hand-eye problems run.
/// - The shared input parts: [`RobotPoseMeta`](common::RobotPoseMeta) (a
///   view's robot pose) and [`RigLaserlineView`](common::RigLaserlineView)
///   (a rig view with laser pixels).
/// - The hand-eye estimate ([`HandeyeEstimate`](common::HandeyeEstimate),
///   [`HandeyeParams`](common::HandeyeParams)), the mode-tagged
///   [`HandeyeSolution`](common::HandeyeSolution) that its parameters and the
///   rig hand-eye exports carry, and the robot-pose
///   correction a refining solve reports
///   ([`RobotRefinement`](common::RobotRefinement), with
///   [`RobotSigmaParts`](common::RobotSigmaParts) naming the parts of an
///   estimated robot error that are upper bounds).
/// - [`CalibratedCameras`](common::CalibratedCameras), every export's camera
///   view.
///
/// The nested [`common::config`] module holds the sibling set of shared
/// **config** sub-structs — the grouped building blocks embedded
/// by top-level `*Config` types (`intrinsics_init: IntrinsicsInitConfig`,
/// `solver: SolverConfig`, ...).
pub mod common {
    pub use vision_calibration_pipeline::common::{
        CalibratedCameras, ExportDiagnostics, HandeyeEstimate, HandeyeInitOptions,
        HandeyeOptimizeOptions, HandeyeOptimizeResult, HandeyeParams, HandeyeSolution,
        IntrinsicsInitOptions, IntrinsicsInitResult, IntrinsicsManualInit,
        IntrinsicsOptimizeOptions, IntrinsicsOptimizeResult, RigInitOptions, RigInitResult,
        RigIntrinsicsInitResult, RigIntrinsicsManualInit, RigIntrinsicsOptimizeResult,
        RigLaserlineView, RigManualInit, RigOptimizeOptions, RigOptimizeResult, RigPoses,
        RobotPoseMeta, RobotPoseSigma, RobotRefinement, RobotSigmaParts, VersionedExport,
        calibrated_cameras, check_export_version,
    };

    /// Shared config sub-structs embedded by grouped top-level `*Config`
    /// types: the camera model, per-camera linear init and refinement, the
    /// solver engine, robot-pose refinement, hand-eye linear init, the rig
    /// stage, and the target beyond its points (a cover, whose
    /// [`TargetCoverSpec`](crate::dataset::TargetCoverSpec) is the
    /// manifest's).
    pub mod config {
        pub use vision_calibration_pipeline::common::config::{
            BlurShiftConfig, CameraConfig, CameraOverride, HandeyeInitConfig, IntrinsicsInitConfig,
            IntrinsicsOptimizeConfig, PoseAveraging, RigConfig, RobotPoseConfig, RobotPosePrior,
            SolverConfig, TargetConfig,
        };
    }
}

/// Seeds: the device quantities a calibration starts from.
///
/// A [`DeviceSeed`](device_seed::DeviceSeed) holds a device's lenses,
/// camera mounts, laser planes and hand-eye by camera id, from a datasheet
/// ([`DeviceSpec`](device_seed::DeviceSpec), the sidecar `spec.json` schema
/// describing the capture hardware: lens focal, pixel pitch, Scheimpflug
/// mount tilt, nominal rig layout) or from a previous calibration (any
/// export, or a project's run). Its derivations, and the free functions for
/// a `DeviceSpec`, give the manual-init seeds the workflows' seeded steps
/// take. [`DeviceSeed::aggregate`](device_seed::DeviceSeed::aggregate) makes
/// a seed for a device type from several units' seeds
/// ([`SeedAggregate`](device_seed::SeedAggregate)).
pub mod device_seed {
    pub use vision_calibration_pipeline::device_seed::{
        // Schema types (from `vision-calibration-dataset`)
        CameraDeviceSpec,
        CameraMountSpec,
        DEVICE_SEED_VERSION,
        DEVICE_SPEC_FILENAME,
        DEVICE_SPEC_VERSION,
        // The seed value
        DeviceSeed,
        // Derivation
        DeviceSeedError,
        DeviceSpec,
        DeviceSpecError,
        HandeyeMountSpec,
        InvalidDeviceSpec,
        LaserPlaneSpec,
        NominalPoseSpec,
        RigLayoutSpec,
        ScheimpflugMountSpec,
        SeedAggregate,
        SeedCamera,
        SeedHandeye,
        SeedLens,
        SeedSpread,
        handeye_seed,
        nominal_cam_se3_rig,
        rig_intrinsics_seed,
        rig_layout_seed,
        scheimpflug_seed,
    };
}

/// Calibrations as the files of other tools: OpenCV's `FileStorage` YAML,
/// ROS `camera_info` and Kalibr's `camchain.yaml`.
///
/// [`export_calibration`](interchange::export_calibration) writes a
/// calibration export's cameras and
/// [`export_run`](interchange::export_run) a project run's;
/// [`import_seed`](interchange::import_seed) reads files of the same formats
/// as a [`DeviceSeed`](device_seed::DeviceSeed). The file's camera is exactly
/// ours: a coefficient the format has no place for is a typed error, and what
/// else it does not hold is listed.
///
/// # Example
///
/// ```no_run
/// use vision_calibration::interchange::{
///     InterchangeExportOptions, InterchangeFormat, export_run,
/// };
///
/// let files = export_run(
///     "stereo/runs/run-003",
///     InterchangeFormat::OpencvYaml,
///     &InterchangeExportOptions::new(),
/// )?;
/// for file in &files.files {
///     std::fs::write(&file.file_name, &file.text)?;
/// }
/// println!("not in the files: {}", files.omitted.join(", "));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod interchange {
    pub use vision_calibration_pipeline::interchange::{
        ImportedSeed, InterchangeError, InterchangeExportOptions, InterchangeFile,
        InterchangeFiles, InterchangeFormat, InterchangeImportOptions, TranslationUnit,
        export_calibration, export_run, import_seed,
    };
}

// ═══════════════════════════════════════════════════════════════════════════════
// Problem-Specific Modules
// ═══════════════════════════════════════════════════════════════════════════════

/// Planar intrinsics calibration (Zhang's method with distortion) for any
/// camera model in the config's `camera` group, including a tilted
/// (Scheimpflug) sensor.
///
/// # Steps
/// 1. `step_init` - Zhang's method with iterative distortion estimation (and,
///    for a Scheimpflug sensor, the tilt); `step_init_with_seed` takes seeds
/// 2. `step_optimize` - Non-linear refinement (a staged solve for a tilted
///    sensor)
/// 3. `step_filter` (optional) - Remove outliers by reprojection error
///
/// [`PlanarIntrinsicsProblem`](crate::planar_intrinsics::PlanarIntrinsicsProblem) has a runnable example.
pub mod planar_intrinsics {
    // Problem, input, config, output (the solve's estimate) and export
    pub use vision_calibration_pipeline::planar_intrinsics::{
        PlanarIntrinsicsConfig, PlanarIntrinsicsEstimate, PlanarIntrinsicsExport,
        PlanarIntrinsicsInput, PlanarIntrinsicsProblem, PlanarOptimizeConfig,
    };

    // Step options and step results (the init and optimize results are in
    // `common`)
    pub use vision_calibration_pipeline::planar_intrinsics::{
        IntrinsicsFilterOptions, IntrinsicsFilterResult,
    };

    // Parameters of the estimate
    pub use vision_calibration_pipeline::planar_intrinsics::PlanarIntrinsicsParams;

    // Step functions
    pub use vision_calibration_pipeline::planar_intrinsics::{
        run_calibration, run_calibration_with_filtering, step_filter, step_init,
        step_init_with_seed, step_optimize,
    };
}

/// Single-camera hand-eye calibration (intrinsics + hand-eye transform).
///
/// For calibrating a camera mounted on a robot arm.
///
/// # Steps
/// 1. `step_intrinsics_init` - Zhang's method
/// 2. `step_intrinsics_optimize` - Non-linear intrinsics refinement
/// 3. `step_handeye_init` - Tsai-Lenz linear estimation
/// 4. `step_handeye_optimize` - Bundle adjustment
///
/// The intrinsics steps return the shared
/// [`common::IntrinsicsInitResult`] and [`common::IntrinsicsOptimizeResult`],
/// `step_handeye_optimize` the shared [`common::HandeyeOptimizeResult`].
///
/// [`SingleCamHandeyeProblem`](crate::single_cam_handeye::SingleCamHandeyeProblem) has a runnable example.
pub mod single_cam_handeye {
    // Problem, input, config, output (the solve's estimate) and export
    pub use vision_calibration_pipeline::single_cam_handeye::{
        SingleCamHandeyeConfig, SingleCamHandeyeExport, SingleCamHandeyeInput,
        SingleCamHandeyeOptimizeConfig, SingleCamHandeyeProblem, SingleCamHandeyeSolution,
    };

    // Input views
    pub use vision_calibration_pipeline::single_cam_handeye::SingleCamHandeyeView;

    // Step options, manual seeds and step results
    pub use vision_calibration_pipeline::single_cam_handeye::{
        HandeyeInitResult, HandeyeManualInit,
    };

    // Step functions
    pub use vision_calibration_pipeline::single_cam_handeye::{
        run_calibration, step_handeye_init, step_handeye_init_with_seed, step_handeye_optimize,
        step_intrinsics_init, step_intrinsics_init_with_seed, step_intrinsics_optimize,
    };
}

/// Single laserline device calibration (camera + laser plane).
///
/// # Steps
/// 1. `step_init` - Iterative intrinsics + linear laser plane init
/// 2. `step_optimize` - Joint bundle adjustment
///
/// [`LaserlineDeviceProblem`](crate::laserline_device::LaserlineDeviceProblem) has a runnable example.
pub mod laserline_device {
    // Problem, input, config, output (the solve's estimate) and export
    pub use vision_calibration_pipeline::laserline_device::{
        LaserlineDeviceConfig, LaserlineDeviceEstimate, LaserlineDeviceExport,
        LaserlineDeviceInput, LaserlineDeviceProblem,
    };

    // Config groups
    pub use vision_calibration_pipeline::laserline_device::DeviceOptimizeConfig;

    // The input dataset and its views
    pub use vision_calibration_pipeline::laserline_device::{
        LaserlineDataset, LaserlineMeta, LaserlineView,
    };

    // Step options, manual seeds and step results
    pub use vision_calibration_pipeline::laserline_device::{
        DeviceInitOptions, DeviceInitResult, DeviceManualInit, DeviceOptimizeOptions,
        DeviceOptimizeResult,
    };

    // Parameters and statistics of the estimate; the rig laser problems
    // report `LaserlineStats` per camera.
    pub use vision_calibration_optim::{LaserlineEstimate, LaserlineParams, LaserlineStats};

    // Step functions
    pub use vision_calibration_pipeline::laserline_device::{
        run_calibration, step_init, step_init_with_seed, step_optimize,
    };
}

/// Multi-camera rig extrinsics calibration.
///
/// For calibrating a multi-camera rig, estimating per-camera intrinsics
/// and camera-to-rig transforms.
///
/// # Steps
/// 1. `step_intrinsics_init_all` - Per-camera Zhang's method
/// 2. `step_intrinsics_optimize_all` - Per-camera non-linear refinement
/// 3. `step_rig_init` - Linear estimation of camera-to-rig transforms
/// 4. `step_rig_optimize` - Joint bundle adjustment
///
/// The seeds and results of the stages both rig problems run
/// (`RigIntrinsicsManualInit`, `RigIntrinsicsInitResult`,
/// `RigIntrinsicsOptimizeResult`, `RigManualInit`, `RigPoses`,
/// `RigInitResult`, `RigOptimizeResult`) are in [`common`].
///
/// [`RigExtrinsicsProblem`](crate::rig_extrinsics::RigExtrinsicsProblem) has a runnable example.
pub mod rig_extrinsics {
    // Problem, input, config, output (the solve's estimate) and export
    pub use vision_calibration_pipeline::rig_extrinsics::{
        RigExtrinsicsConfig, RigExtrinsicsEstimate, RigExtrinsicsExport, RigExtrinsicsInput,
        RigExtrinsicsProblem,
    };

    // Parameters of the estimate
    pub use vision_calibration_pipeline::rig_extrinsics::RigExtrinsicsParams;

    // Step functions
    pub use vision_calibration_pipeline::rig_extrinsics::{
        run_calibration, step_intrinsics_init_all, step_intrinsics_init_all_with_seed,
        step_intrinsics_optimize_all, step_rig_init, step_rig_init_with_seed, step_rig_optimize,
    };
}

/// Multi-camera rig hand-eye calibration.
///
/// For calibrating a multi-camera rig mounted on a robot arm, including
/// per-camera intrinsics, rig extrinsics, and hand-eye transform.
///
/// # Steps (6 total)
/// 1. `step_intrinsics_init_all` - Per-camera Zhang's method
/// 2. `step_intrinsics_optimize_all` - Per-camera non-linear refinement
/// 3. `step_rig_init` - Linear estimation of camera-to-rig transforms
/// 4. `step_rig_optimize` - Rig bundle adjustment
/// 5. `step_handeye_init` - Tsai-Lenz linear estimation
/// 6. `step_handeye_optimize` - Hand-eye bundle adjustment
///
/// The seeds and results of the stages shared with [`rig_extrinsics`] and
/// [`single_cam_handeye`] (`RigIntrinsicsManualInit`,
/// `RigIntrinsicsInitResult`, `RigIntrinsicsOptimizeResult`, `RigManualInit`,
/// `RigPoses`, `RigInitResult`, `RigOptimizeResult`,
/// `HandeyeOptimizeResult`) are in [`common`].
///
/// [`RigHandeyeProblem`](crate::rig_handeye::RigHandeyeProblem) has a runnable example.
pub mod rig_handeye {
    // Problem, input, config, output (the solve's estimate) and export
    pub use vision_calibration_pipeline::rig_handeye::{
        RigHandeyeConfig, RigHandeyeExport, RigHandeyeInput, RigHandeyeProblem,
    };

    // Config groups
    pub use vision_calibration_pipeline::rig_handeye::HandeyeOptimizeConfig;

    // Step options, manual seeds and step results
    pub use vision_calibration_pipeline::rig_handeye::{HandeyeInitResult, HandeyeManualInit};

    // Step functions
    pub use vision_calibration_pipeline::rig_handeye::{
        run_calibration, step_handeye_init, step_handeye_init_with_seed, step_handeye_optimize,
        step_intrinsics_init_all, step_intrinsics_init_all_with_seed, step_intrinsics_optimize_all,
        step_rig_init, step_rig_init_with_seed, step_rig_optimize,
    };
}

/// Rig-level laserline calibration.
///
/// Given an upstream rig hand-eye calibration ([`rig_handeye`]; Brown-Conrady
/// cameras with untilted or Scheimpflug sensors), fits one laser plane per
/// camera and reports each plane in the rig frame.
pub mod rig_laserline_device {
    // Problem, input, config, output (the solve's estimate) and export
    pub use vision_calibration_pipeline::rig_laserline_device::{
        PlaneOptimizeConfig, RigLaserlineDeviceConfig, RigLaserlineDeviceExport,
        RigLaserlineDeviceInput, RigLaserlineDeviceProblem, RigLaserlineEstimate,
    };

    // Input parts
    pub use vision_calibration_pipeline::rig_laserline_device::{
        RigLaserlineDataset, RigUpstreamCalibration,
    };

    // Step options, manual seeds and step results
    pub use vision_calibration_pipeline::rig_laserline_device::{
        PlaneInitOptions, PlaneInitResult, PlaneManualInit, PlaneOptimizeOptions,
        PlaneOptimizeResult,
    };

    // Step functions
    pub use vision_calibration_pipeline::rig_laserline_device::{
        run_calibration, step_init, step_init_with_seed, step_optimize,
    };
}

/// Joint rig hand-eye + laserline calibration.
pub mod rig_handeye_laserline {
    // Problem, input, config, output (the solve's estimate) and export
    pub use vision_calibration_pipeline::rig_handeye_laserline::{
        RigHandeyeLaserlineConfig, RigHandeyeLaserlineEstimate, RigHandeyeLaserlineExport,
        RigHandeyeLaserlineInput, RigHandeyeLaserlineProblem,
    };

    // Config groups
    pub use vision_calibration_pipeline::rig_handeye_laserline::JointOptimizeConfig;

    // Input view
    pub use vision_calibration_pipeline::rig_handeye_laserline::RigHandeyeLaserlineView;

    // Manual seeds
    pub use vision_calibration_pipeline::rig_handeye_laserline::JointManualInit;

    // Parameters and per-camera statistics of the estimate
    pub use vision_calibration_optim::{RigHandeyeLaserlineParams, RigHandeyeLaserlinePerCamStats};

    // Pipeline functions
    pub use vision_calibration_pipeline::rig_handeye_laserline::{
        run_calibration, run_calibration_with_seed,
    };
}

// ═══════════════════════════════════════════════════════════════════════════════
// Foundation Crates (Advanced Users)
// ═══════════════════════════════════════════════════════════════════════════════

/// Core math types and camera models.
///
/// Re-exports selected foundational types from `vision_calibration_core`. The
/// per-feature residual types (`ReprojectionStats`, `PerFeatureResiduals`, …)
/// live in [`analysis`], not here.
pub mod core {
    pub use vision_calibration_core::{
        AnyDistortion, AnyProjection, AnySensor, BlurShift, BrownConrady5, CalibratedRig, Camera,
        CameraFix, CameraModel, CameraModelSpec, CameraParams, CameraProject, CombinationTerm,
        CorrespondenceView, DistortionKind, DistortionModel, DistortionParams, Division,
        Equidistant, FixedParams, FrameKind, FrameRef, FxFyCxCy, GroupScatter, Handeye,
        HomographySensor, IdentitySensor, ImageManifest, IntrinsicsModel, Iso3, KannalaBrandt4,
        LaserBend, LaserPlane, LaserShape, Mat3, NoDistortion, NoMeta, NoiseLevel,
        ParameterCovariance, ParameterGroup, Pinhole, PinholeCamera, PixelRect, PlanarDataset,
        PointBlur, PointCovariance, ProjectionKind, ProjectionModel, ProjectionParams, Pt2, Pt3,
        RationalPolynomial, Ray, Real, ResidualKind, ResidualNoise, RigDataset, RigView,
        RigViewObs, RobotFrame, RobotPose, ScheimpflugParams, SecondOrderError, SensorKind,
        SensorModel, SensorParams, TargetCover, ThinPrism, Uncertainty, UncertaintyUnavailable,
        Vec2, Vec3, View, ViewCovariance, distort_to_pixel, make_pinhole_camera,
        pinhole_camera_params, pixel_to_normalized,
    };

    /// The error type carried by [`crate::Error::Core`].
    ///
    /// Exported so a facade-only consumer can inspect the payload, not just
    /// match the variant.
    pub use vision_calibration_core::Error;
}

/// Canonical input-data manifest (`DatasetSpec` and friends).
///
/// Re-exported from `vision-calibration-dataset`. [`DatasetSpec`](dataset::DatasetSpec)
/// is the on-disk manifest describing where images, robot poses, and target
/// metadata live for a calibration run; see [`dataset_runner`] for the
/// converters that turn a manifest into the per-problem `*Input` types.
/// [`sniff_folder`](dataset::sniff_folder) infers a draft `DatasetSpec`
/// from a dataset folder's file names (used by `vcal init` and the desktop
/// app's "Sniff folder" command), and
/// [`sniff_folder_report`](dataset::sniff_folder_report) adds the other
/// readings an ambiguous layout allows and notes. [`samples`](dataset::samples)
/// lists real sample datasets with ready manifests and, with the `fetch`
/// feature, downloads them.
pub mod dataset {
    pub use vision_calibration_dataset::{
        CameraSource, CenterOfMassRefinerSpec, ChessCornersDetectorSpec, CornerCovarianceSpec,
        CornerRefinerSpec, CornerStrategySpec, CoverThickness, DATASET_SPEC_VERSION, DatasetSpec,
        DetectorSpec, ImageNoiseSpec, ImagePattern, LaserExtractionSpec, LaserScanAxis,
        LaserScatter, ManifestError, PoseColumnMap, PoseConvention, PosePairing, ProblemKind,
        RadonLocatorSpec, RinggridCenterSpec, RinggridCodingSpec, RinggridCovarianceSpec,
        RinggridDetectorSpec, RinggridDistortionAwareSpec, RinggridLatticeSpec, RobotPoseFormat,
        RobotPoseSource, RotationFormat, SaddlePointRefinerSpec, SniffAlternative, SniffError,
        SniffReport, TargetCoverSpec, TargetSpec, TransformConvention, TranslationUnits,
        UnmatchedCornerSpec, ValidationError, sniff_folder, sniff_folder_report, validate,
    };

    /// Sample datasets: real calibration images with a ready manifest.
    ///
    /// [`catalogue`](samples::catalogue) lists the samples and
    /// [`sample`](samples::sample) finds one by id. With the `fetch` feature,
    /// `fetch` downloads one from its publisher at a pinned revision,
    /// verifies every file against its SHA-256 and writes the sample's
    /// manifest next to the files, so the returned path runs as is;
    /// `default_cache_dir` is where it goes unless the caller names a
    /// directory.
    pub mod samples {
        pub use vision_calibration_dataset::samples::{
            CACHE_DIR_ENV, FetchError, Sample, catalogue, sample, sample_dir,
        };
        #[cfg(feature = "fetch")]
        pub use vision_calibration_dataset::samples::{default_cache_dir, fetch};
    }
}

/// Dataset-driven runner: turns a [`dataset::DatasetSpec`] manifest plus a
/// per-problem config into the existing `*Input` IR by running (cached)
/// detection on the per-camera images.
///
/// [`DatasetRun`](dataset_runner::DatasetRun) runs a manifest end to end,
/// whatever its topology, optionally starting from a
/// [`DeviceSeed`](device_seed::DeviceSeed).
///
/// Re-exported from the pipeline crate's `dataset_runner` module — see that
/// module's doc comment for the full list of `build_*_input` converters and
/// the ask-user-on-ambiguity contract that
/// [`RunError::AskUser`](dataset_runner::RunError::AskUser) implements.
pub mod dataset_runner {
    pub use vision_calibration_pipeline::dataset_runner::{
        CachedDetection, CalibrateDatasetError, CalibrationConfig, CalibrationExport, ConfigPatch,
        CovarianceFault, DatasetCalibration, DatasetRun, Detection, FirstPass, FirstPassCamera,
        HandeyeRunResult, LaserPixelExtractor, LaserlineRunResult, LensFallback, PairedViews,
        PlanarRunResult, PoseRow, RejectReason, RejectedDetection, RigHandeyeLaserlineRunResult,
        RigLaserlineRunResult, RigRunResult, RunError, UnpairedLaserFrame, ViewLaserFrames,
        ViewPoses, build_laserline_device_input, build_planar_input, build_rig_extrinsics_input,
        build_rig_handeye_input, build_rig_handeye_laserline_input,
        build_rig_laserline_device_input, build_single_cam_handeye_input, cached_detection,
        cached_detection_through, camera_image_sizes, correct_pattern_shift, detect_target,
        detect_target_detail, detection_detail, detection_detail_through, input_files,
    };
}

/// Calibration projects: one dataset with the changes to its workflow's
/// configuration, what to leave out of it and every run calibrated from it,
/// in a folder the library alone reads and writes.
///
/// [`Project`](project::Project) opens, creates, edits and saves a project and
/// runs it ([`calibrate`](project::Project::calibrate)) into `runs/run-NNN/`
/// with an immutable [`RunRecord`](project::RunRecord);
/// [`scan_library`](project::scan_library) finds the projects under a set of
/// folders and groups their runs by device;
/// [`Project::compare_runs`](project::Project::compare_runs) and
/// [`compare_recorded_runs`](project::compare_recorded_runs) compare runs
/// with the data relation their records establish (each run's
/// [`UsedImage`](project::UsedImage)s). Re-exported from the pipeline
/// crate's `project` module.
pub mod project {
    pub use vision_calibration_pipeline::project::{
        CalibratedRun, CameraSummary, DETECTIONS_DIR, DatasetSource, DeviceHistory, DeviceIdentity,
        DeviceRun, EXPORT_FILE, ExclusionFault, Exclusions, FeatureExclusion, ImageExclusion,
        InputDigest, LeftOutImage, LibraryScan, LibraryScanOptions, PROJECT_FILE,
        PROJECT_FILE_JSON, PROJECT_VERSION, Project, ProjectDigest, ProjectEntry, ProjectError,
        ProjectRunOptions, ProjectSpec, QUALITY_FILE, REPORT_FILE, RUN_NOTES_FILE, RUN_RECORD_FILE,
        RUN_RECORD_VERSION, RUNS_DIR, RunInfo, RunInputs, RunNotes, RunRecord, RunSeed, RunSource,
        RunState, RunSummary, ScanFailure, SeedSource, UnrecordedRun, UsedImage, ViewExclusion,
        ViewRef, compare_recorded_runs, scan_library,
    };
}

/// Feature-detection cache primitives.
///
/// Re-exported from `vision-calibration-detect`. [`dataset_runner`] uses
/// these to avoid re-detecting corners/markers on repeated runs over the
/// same images; [`FsDetectionCache`](detect::FsDetectionCache) is the
/// filesystem-backed implementation of the [`DetectionCache`](detect::DetectionCache)
/// trait. [`DetectorConfig::detect_detailed`](detect::DetectorConfig::detect_detailed)
/// returns a detection with what an overlay needs to judge it
/// ([`DetectionDetail`](detect::DetectionDetail)).
pub mod detect {
    pub use vision_calibration_detect::{
        CacheError, CacheKey, CachedFeatures, CenterOfMassRefiner, CharucoConfig, CharucoDetail,
        ChessCornersConfig, ChessboardConfig, ChessboardDetail, CornerCovariance, CornerDetail,
        CornerQuality, CornerRefiner, CornerStrategy, DetectError, DetectionCache, DetectionDetail,
        DetectionOutcome, DetectorConfig, EdgeBitDetail, EllipseDetail, Feature, FeatureBlur,
        FsDetectionCache, GrayImageView, ImageNoise, MarkerDetail, PointRejection,
        PuzzleboardConfig, PuzzleboardDecode, PuzzleboardDetail, RadonLocator, RejectedMarker,
        RejectedPoint, RingCenter, RingDetail, RinggridCenterMethod, RinggridCoding,
        RinggridConfig, RinggridCovariance, RinggridDetail, RinggridLattice, SaddlePointRefiner,
        TargetDetail, UnmatchedCorner, reject_ambiguous_detection,
    };
}

/// Multiple-view geometry, re-exported from `vision_mvg`: the deterministic
/// closed-form solvers in [`solvers`](mvg::solvers) (essential and fundamental
/// matrix, homography DLT, camera-matrix DLT, linear triangulation), plus
/// calibrated relative-pose recovery, robust (RANSAC) estimation with scene
/// diagnostics, N-view triangulation, laser points on a known plane, bundle
/// adjustment from a calibration,
/// measurements with joint σ (distance, angle, plane fit),
/// homography decomposition, stereo rectification from a calibration (any camera
/// model, with the disparity-to-depth matrix and the uncertainty of the points),
/// and pure-Rust dense stereo matching — reached via the owning module, e.g.
/// `vision_calibration::mvg::rectification::rectify` or
/// `vision_calibration::mvg::dense::match_block`.
pub mod mvg {
    /// RANSAC settings taken by the robust estimators in [`robust`] and
    /// [`solvers`], by the PnP of [`init::pnp`](crate::init::pnp) and by the
    /// robust laser-plane fits of
    /// [`LaserlinePlaneSolver`](crate::init::LaserlinePlaneSolver).
    pub use vision_calibration_core::RansacOptions;
    pub use vision_mvg::{
        Error, bundle_adjust, dense, homography, laser, metrology, pose, pose_recovery,
        rectification, refine, residuals, robust, triangulation, types,
    };

    /// Deterministic closed-form solvers, on normalized or pixel coordinates.
    ///
    /// Every solver here, and the PnP solvers of [`init::pnp`](crate::init::pnp),
    /// returns [`GeometryError`](solvers::GeometryError) on invalid or
    /// degenerate input. The robust homography estimate is
    /// [`robust::estimate_homography`].
    pub mod solvers {
        /// The error of the closed-form solvers.
        pub use vision_geometry::GeometryError;
        pub use vision_geometry::camera_matrix::{
            CameraMatrixDecomposition, Mat34, decompose_camera_matrix, dlt_camera_matrix,
            rq_decompose,
        };
        pub use vision_geometry::epipolar::{
            FundamentalEstimate, PoseCandidate, decompose_essential, essential_5point,
            essential_linear, fundamental_7point, fundamental_8point, fundamental_8point_ransac,
        };
        pub use vision_geometry::homography::dlt_homography;
        pub use vision_geometry::triangulation::triangulate_point_linear;
    }
}

/// Non-linear optimization vocabulary.
///
/// `vision-calibration-optim` is the optimization-backend implementation
/// crate; the typical consumer never touches it directly — they go through
/// the per-problem `step_*` functions, which wrap it. This module re-exports
/// only the small value/enum vocabulary a facade consumer legitimately names:
/// the robust-loss and solver-backend selectors, the laser-plane parameter
/// type, the hand-eye mode enum and projection uncertainty.
pub mod optim {
    /// The error type carried by [`crate::Error::Optim`].
    pub use vision_calibration_optim::Error;
    /// Hand-eye configuration mode (eye-in-hand vs eye-to-hand).
    pub use vision_calibration_optim::HandeyeMode;
    /// The laser residual of the laser workflows' configs
    /// (`laser_residual_type`): a fisheye camera takes `point_to_plane`.
    pub use vision_calibration_optim::LaserlineResidualType;
    /// Robust loss (M-estimator) selector for optimization.
    pub use vision_calibration_optim::RobustLoss;
    /// A solve's final cost, iteration count and why it stopped.
    pub use vision_calibration_optim::SolveReport;
    /// Why a solve stopped: the stopping rule that ended it, its iteration
    /// budget, or nothing to solve.
    pub use vision_calibration_optim::SolveTermination;
    /// Solver backend selector — the `backend` field of
    /// [`common::config::SolverConfig`](crate::common::config::SolverConfig).
    pub use vision_calibration_optim::SolverBackend;
    /// Your own least-squares problem: parameter blocks, residuals you
    /// write (generic over the scalar type, for exact Jacobians) and the
    /// library's reprojection and laser residuals, solved with the
    /// covariance of the result.
    pub use vision_calibration_optim::problem;
    /// Projection uncertainty of a calibrated camera: the type and the
    /// function that computes it from a camera and its parameter covariance
    /// (every export offers it through
    /// [`common::CalibratedCameras`](crate::common::CalibratedCameras)).
    pub use vision_calibration_optim::{
        ProjectionUncertainty, camera_parameters, projection_uncertainty,
    };
}

/// Closed-form initial values, to start a problem of your own from (see
/// [`optim::problem`]); the calibration workflows run them in their `init`
/// steps.
///
/// Each returns this module's [`Error`](init::Error), which `?` converts
/// into [`crate::Error`]; the [`pnp`](init::pnp) solvers return
/// [`mvg::solvers::GeometryError`]. Plane homographies come from
/// [`mvg::solvers::dlt_homography`].
pub mod init {
    /// The error the initializers return.
    pub use vision_calibration_linear::Error;
    /// Brown-Conrady distortion from homographies and known intrinsics (the
    /// step [`estimate_intrinsics_iterative`] repeats).
    pub use vision_calibration_linear::distortion_fit::{
        DistortionFitOptions, DistortionView, MetaHomography, estimate_distortion_from_homographies,
    };
    /// Fisheye (equidistant projection, Kannala-Brandt) intrinsics from bearings,
    /// where Zhang's homography does not hold.
    pub use vision_calibration_linear::equidistant_init::{
        EquidistantInitOptions, EquidistantIntrinsicsLinearInit, estimate_equidistant_intrinsics,
        estimate_equidistant_intrinsics_with_held,
    };
    /// Rig extrinsics from each camera's pose of the same target.
    pub use vision_calibration_linear::extrinsics::{
        ExtrinsicPoses, RobustMeanOptions, average_isometries_robust,
        estimate_extrinsics_from_cam_target_poses,
        estimate_extrinsics_from_cam_target_poses_robust,
    };
    /// Hand-eye from robot poses and target poses, eye-in-hand or
    /// eye-to-hand, by one of four closed-form methods (Tsai–Lenz,
    /// Park–Martin, Daniilidis, Shah); [`HandeyeMethod`]
    /// is also the `method` of the workflows' `handeye_init` config.
    pub use vision_calibration_linear::handeye::{
        EyeInHandEstimate, EyeToHandEstimate, HandeyeMethod, estimate_eye_in_hand,
        estimate_eye_to_hand,
    };
    /// Pinhole intrinsics and Brown–Conrady distortion from three or more
    /// views of a plane: Zhang's method alternated with a distortion fit.
    pub use vision_calibration_linear::iterative_intrinsics::{
        IterativeIntrinsicsOptions, estimate_intrinsics_iterative,
        estimate_intrinsics_iterative_with_seed,
    };
    /// A plane through 3D points, such as laser points in the camera frame:
    /// closed-form, or by seeded RANSAC for points with outliers.
    pub use vision_calibration_linear::laserline::{
        LaserlinePlaneSolver, LinearPlaneEstimate, PlaneFitView,
    };
    /// A target's pose from its plane homography and the intrinsics, or from the
    /// pixels' bearings where there is no homography.
    pub use vision_calibration_linear::planar_pose::{
        estimate_planar_pose_from_bearings, estimate_planar_pose_from_h,
    };
    /// Pinhole intrinsics, distortion and a Scheimpflug sensor tilt from three
    /// or more views of a plane, by a bounded search over the tilt.
    pub use vision_calibration_linear::scheimpflug_init::{
        ScheimpflugIntrinsicsInitOptions, ScheimpflugIntrinsicsLinearInit,
        estimate_scheimpflug_intrinsics_iterative,
        estimate_scheimpflug_intrinsics_iterative_with_seed,
    };
    /// Zhang's pinhole intrinsics from three or more plane homographies.
    pub use vision_calibration_linear::zhang_intrinsics::estimate_intrinsics_from_homographies;
    /// Camera pose from 3D–2D correspondences: DLT, P3P, EPnP, and DLT in
    /// RANSAC.
    pub use vision_geometry::pnp;
}

/// Deterministic synthetic data generation for testing (feature `synthetic`).
///
/// Provides builders for creating synthetic calibration datasets. The surface
/// is a hand-picked subset of `vision_calibration_core::synthetic`: only the
/// generator submodules genuinely useful to consumers are re-exported, not the
/// whole module (which is primarily a test/example helper).
#[cfg(feature = "synthetic")]
pub mod synthetic {
    /// Laser-stripe pixels on a planar target for a camera model.
    pub use vision_calibration_core::synthetic::laser;
    /// Deterministic noise helpers (e.g. [`noise::UniformPixelNoise`]).
    pub use vision_calibration_core::synthetic::noise;
    /// Planar target generators: point grids, pose ramps, and projection helpers.
    pub use vision_calibration_core::synthetic::planar;
    /// Board poses, robot stations, rig layouts, and the pose-error metric.
    pub use vision_calibration_core::synthetic::poses;
}

/// Result analysis: a quality verdict, an HTML report, next-view planning and
/// the per-feature residual types the exports carry.
///
/// - The quality verdict:
///   [`assess`](analysis::assess) judges any
///   calibration export against [`QualityThresholds`](analysis::QualityThresholds)
///   and returns a [`QualityReport`](analysis::QualityReport).
/// - [`html_report`](analysis::html_report) renders a result as one
///   self-contained HTML page.
/// - Next-view planning: [`candidate_poses`](analysis::candidate_poses),
///   [`predict_with_views`](analysis::predict_with_views),
///   [`predict_with_robot_poses`](analysis::predict_with_robot_poses),
///   [`rank_candidates`](analysis::rank_candidates) and
///   [`rank_robot_poses`](analysis::rank_robot_poses).
/// - Camera-model comparison on held-out views:
///   [`compare_camera_models`](analysis::compare_camera_models) with
///   [`CrossValidationOptions`](analysis::CrossValidationOptions), returning
///   a [`ModelComparison`](analysis::ModelComparison) of
///   [`ModelScore`](analysis::ModelScore)s
///   ([`ModelOutcome`](analysis::ModelOutcome),
///   [`HeldOutScore`](analysis::HeldOutScore),
///   [`FoldScore`](analysis::FoldScore)).
/// - The plane of sharp focus and the depth of field from the points' blur:
///   [`fit_focus`](analysis::fit_focus) with
///   [`FocusOptions`](analysis::FocusOptions), returning a
///   [`FocusDiagnostic`](analysis::FocusDiagnostic) (a
///   [`FocusFit`](analysis::FocusFit) with its
///   [`FocusImageLine`](analysis::FocusImageLine),
///   [`DepthOfField`](analysis::DepthOfField),
///   [`FocusViewStats`](analysis::FocusViewStats) and, on request, a
///   [`FocusJackknife`](analysis::FocusJackknife)
///   ([`FocusJackknifeCovariance`](analysis::FocusJackknifeCovariance)) and,
///   given a [`FocusLens`](analysis::FocusLens), the sensor tilt the plane
///   implies, a [`FocusTilt`](analysis::FocusTilt)
///   ([`FocusTiltEstimate`](analysis::FocusTiltEstimate)); or why there is
///   none).
/// - The laser lines of a rig where they cross on a surface, two
///   camera-laser pairs measuring one point:
///   [`laser_crossings`](analysis::laser_crossings) takes the points of each
///   [`LaserLine`](analysis::LaserLine), fitted as
///   [`CrossingOptions`](analysis::CrossingOptions) says (a
///   [`LineShape`](analysis::LineShape)), and returns each
///   [`LaserCrossing`](analysis::LaserCrossing);
///   [`laser_snap`](analysis::laser_snap) measures a view of a calibration's
///   own target, returning a [`LaserSnap`](analysis::LaserSnap) of
///   [`LaserSnapLine`](analysis::LaserSnapLine)s with their crossings.
/// - Whether a rig calibration still holds:
///   [`check_snap`](analysis::check_snap) takes the target features of one new
///   image per camera, and the laser pixels if there are any, with
///   [`SnapCheckOptions`](analysis::SnapCheckOptions), and returns a
///   [`SnapCheck`](analysis::SnapCheck): for each
///   [`SnapCamera`](analysis::SnapCamera) how far its own pose of the target
///   is from the pose all cameras share, a
///   [`CameraOffset`](analysis::CameraOffset), or why it has none
///   ([`NoOffset`](analysis::NoOffset)).
/// - Dense diagnostic maps over an [`ImageGrid`](analysis::ImageGrid): the
///   lens and sensor displacement of a camera,
///   [`distortion_map`](analysis::distortion_map) (a
///   [`DistortionMap`](analysis::DistortionMap) of
///   [`DisplacementPlane`](analysis::DisplacementPlane)s), and the systematic
///   part of its reprojection residuals,
///   [`residual_map`](analysis::residual_map) with
///   [`ResidualMapOptions`](analysis::ResidualMapOptions) and
///   [`Bandwidth`](analysis::Bandwidth), returning a
///   [`ResidualMap`](analysis::ResidualMap) and its
///   [`BandwidthSelection`](analysis::BandwidthSelection).
/// - Two calibrations of one camera compared through their projections,
///   whatever their models: [`projection_difference`](analysis::projection_difference)
///   with [`ProjectionDifferenceOptions`](analysis::ProjectionDifferenceOptions)
///   ([`Compensation`](analysis::Compensation),
///   [`FitRegion`](analysis::FitRegion)), returning a
///   [`ProjectionDifference`](analysis::ProjectionDifference).
/// - Calibrations of one rig side by side:
///   [`compare_runs`](analysis::compare_runs) over
///   [`ComparedRun`](analysis::ComparedRun)s with
///   [`CompareRunsOptions`](analysis::CompareRunsOptions) (each run's
///   [`DataRelation`](analysis::DataRelation) to the reference, a
///   [`RunSide`](analysis::RunSide)), returning a
///   [`RunComparison`](analysis::RunComparison): each run's
///   [`RunEvidence`](analysis::RunEvidence)
///   ([`CovarianceStatus`](analysis::CovarianceStatus),
///   [`CameraEvidence`](analysis::CameraEvidence)) and each
///   [`RunDifference`](analysis::RunDifference)
///   ([`ConfigChange`](analysis::ConfigChange),
///   [`CameraDifference`](analysis::CameraDifference),
///   [`ParameterComparison`](analysis::ParameterComparison),
///   [`ParameterDifference`](analysis::ParameterDifference),
///   [`ProjectionComparison`](analysis::ProjectionComparison),
///   [`PoseDifference`](analysis::PoseDifference),
///   [`PlaneDifference`](analysis::PlaneDifference),
///   [`DataOverlap`](analysis::DataOverlap),
///   [`RelationRefusal`](analysis::RelationRefusal),
///   [`RefusalReason`](analysis::RefusalReason),
///   [`ProjectionUnavailable`](analysis::ProjectionUnavailable),
///   [`ExclusionChanges`](analysis::ExclusionChanges)) with its
///   [`DifferenceTest`](analysis::DifferenceTest) or
///   [`JointTest`](analysis::JointTest), or why there is none
///   ([`NoTest`](analysis::NoTest)); one camera's projection difference
///   between two runs with its planes,
///   [`run_projection_difference`](analysis::run_projection_difference).
/// - The per-feature residual types of the `*Export` types'
///   `per_feature_residuals` field:
///   [`ReprojectionStats`](analysis::ReprojectionStats),
///   [`PerFeatureResiduals`](analysis::PerFeatureResiduals),
///   [`TargetFeatureResidual`](analysis::TargetFeatureResidual),
///   [`LaserFeatureResidual`](analysis::LaserFeatureResidual),
///   [`LaserLineTrace`](analysis::LaserLineTrace) and
///   [`FeatureResidualHistogram`](analysis::FeatureResidualHistogram).
pub mod analysis {
    pub use vision_calibration_pipeline::analysis::{
        Bandwidth, BandwidthSelection, BendDifference, CameraDifference, CameraEvidence,
        CameraOffset, CandidateGrid, CheckKind, CheckStatus, CompareRunsOptions, ComparedRun,
        ConfigChange, CovarianceStatus, CrossValidationOptions, CrossingOptions, DataOverlap,
        DataRelation, DepthOfField, DifferenceTest, ExclusionChanges, FocusDiagnostic, FocusFit,
        FocusImageLine, FocusJackknife, FocusJackknifeCovariance, FocusLens, FocusOptions,
        FocusTilt, FocusTiltEstimate, FocusViewStats, FoldScore, HeldOutScore, JointTest,
        LaserCrossing, LaserLine, LaserSnap, LaserSnapLine, LineShape, Measurement,
        ModelComparison, ModelOutcome, ModelScore, NoOffset, NoTest, ParameterComparison,
        ParameterDifference, PlaneDifference, PoseDifference, PredictedRigUncertainty,
        PredictedUncertainty, ProjectionComparison, ProjectionUnavailable, QualityCheck,
        QualityReport, QualityThresholds, RankedCandidate, RankedRobotPose, RefusalReason,
        RelationRefusal, ReportOptions, ResidualMap, ResidualMapOptions, RunComparison,
        RunDifference, RunEvidence, RunSide, ShapeDifference, SnapCamera, SnapCheck,
        SnapCheckOptions, Unit, Verdict, assess, candidate_poses, check_snap,
        compare_camera_models, compare_runs, fit_focus, html_report, laser_crossings, laser_snap,
        predict_with_robot_poses, predict_with_views, rank_candidates, rank_robot_poses,
        residual_map, run_projection_difference,
    };

    pub use vision_calibration_core::{
        Compensation, DisplacementPlane, DistortionMap, FeatureResidualHistogram, FitRegion,
        ImageGrid, LaserFeatureResidual, LaserLineTrace, PerFeatureResiduals, ProjectionDifference,
        ProjectionDifferenceOptions, REPROJECTION_HISTOGRAM_EDGES_PX, ReprojectionStats,
        TargetFeatureResidual, distortion_map, projection_difference,
    };
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct RepositoryReadmeDoctests;

#[cfg(doctest)]
mod book_doctests;
