# ADR 0024: One API Vocabulary

## Context

Seven problem types expose the same concepts: inputs, configs, outputs,
exports, step options and results, manual seeds, init iterations, parameter
fixing, the pose gauge, the solver budget, robust losses, robot-pose priors.
Spelled differently per problem, every consumer (JSON, the schema-driven
forms, Python, the docs) needs per-problem special cases, and readers cannot
scan the API.

## Decision

Each concept has one name and one shape across the workspace, identical in
Rust, Python, the JSON schemas and the app.

### Problem types

Every problem module exports `<Name>Problem` and its four associated types
under fixed names:

- **Input** is `<Name>Input`. When the data is a shared type the name is a
  type alias (`PlanarIntrinsicsInput = PlanarDataset`,
  `RigHandeyeInput = RigDataset<RobotPoseMeta>`); otherwise it is a struct.
  Aliases cost nothing and let every problem be used from its own module
  without knowing which shared type backs it.
- **Config** is `<Name>Config`; **Export** is `<Name>Export`.
- **Output** (`ProblemType::Output`) is an *estimate*: the final solve's
  `<Solve>Estimate` from `vision-calibration-optim`, re-exported by the
  module (`PlanarIntrinsicsEstimate`, `RigLaserlineEstimate`; the
  `HandeyeEstimate` both hand-eye problems share is in `common`). Only when the export needs more than
  the solve returns does the problem wrap it in its own `<Name>Estimate`
  (`LaserlineDeviceEstimate` adds the residual statistics). Anything the
  config determines is read from the config at export time, not copied into
  the output; a config change clears the output. What names the output's
  own values is part of them: a hand-eye estimate's
  [`HandeyeSolution`](#poses-in-results) carries its mode.

### Suffixes

One suffix per role, never shared:

| Suffix | Role | Example |
|---|---|---|
| `Estimate` | result of a solve; a problem's output | `RigExtrinsicsEstimate` |
| `Export` | the stable result a caller keeps | `RigHandeyeExport` |
| `Result` | what a step returns | `IntrinsicsInitResult` |
| `Options` | per-call step overrides; solver options | `RigOptimizeOptions` |
| `Config` | persisted configuration | `HandeyeInitConfig` |
| `ManualInit` | the seed of a `step_*_with_seed` | `RigManualInit` |

`Output` names only the trait's associated type. `dataset_runner` builders
return `<Family>RunResult` (the input plus image paths), with the input in
an `input` field.

### Steps

- A step is `step_<stage>_<action>` (or `step_<action>` in a single-stage
  problem). It takes `opts: Option<<Stage><Action>Options>`, where `None`
  keeps the session config, and returns `Result<<Stage><Action>Result,
  Error>` when it reports values. Its seeded variant
  `step_<stage>_<action>_with_seed(session, manual: <Stage>ManualInit,
  opts)` takes the seed before the options. The pair stays: the shared
  option types cannot hold per-problem seeds, and `step_<…>` is literally
  the seeded variant with the default seed.
- The stage is mandatory in every type name and the action is a full word:
  `IntrinsicsInitOptions`, `RigOptimizeResult`, never a bare `InitOptions`,
  never `Optim` or `Ba`. Single-stage problems name theirs: `Intrinsics`
  (planar), `Device` (camera and laser plane, `laserline_device`), `Plane`
  (the laser planes, `rig_laserline_device`).
- Every step takes options, even when none exist yet: the type is an empty
  `#[non_exhaustive]` struct (`RigInitOptions`, `PlaneInitOptions`), so a
  later override is not a breaking signature change.
- **One path per type.** A type several problems share — step options
  (`IntrinsicsInitOptions`, `RigOptimizeOptions`, `HandeyeInitOptions`, …),
  input parts (`RobotPoseMeta`, `RigLaserlineView`), the hand-eye
  estimate, the seed and results of the one-camera intrinsics stages
  (`IntrinsicsManualInit`, `IntrinsicsInitResult`,
  `IntrinsicsOptimizeResult`: planar intrinsics, single-camera hand-eye),
  the seeds and results of the stages the rig problems share
  (`RigIntrinsicsManualInit`, `RigIntrinsicsInitResult`,
  `RigIntrinsicsOptimizeResult`, `RigManualInit`, `RigPoses`,
  `RigInitResult`, `RigOptimizeResult`) and of the hand-eye refinement
  (`HandeyeOptimizeResult`) — is defined once, in the family module that
  runs the stage (`planar_family`, `rig_family`), and reached only through
  `common`; a problem module exports only its own types. Two names for one
  shape are merged.
- **One stage, one result.** A stage several problems run returns one type
  with one set of fields, the union of what the stage knows: the estimate,
  its poses and the solve's cost, iterations and termination. A one-camera
  result and a per-camera (rig) result of the same stage are different
  shapes, so they are different types, and the rig one takes the `Rig`
  prefix (`RigIntrinsicsOptimizeResult` beside the one-camera
  `IntrinsicsOptimizeResult`). Growing a shared result is additive (its
  type is `#[non_exhaustive]`). `HandeyeInitResult` stays per problem by
  design: the single-camera one holds the `SingleCamHandeyeSolution` its
  export names for the camera, the rig one the `HandeyeSolution`. Every
  other result and seed belongs to one problem and its module.
- `run_calibration(session: &mut CalibrationSession<P>) -> Result<(), Error>`
  has this signature in every problem and runs with the session's config.
  Other convenience runners take `session` first and options as
  `Option<…Options>` (`run_calibration_with_filtering`).

### Casing

`handeye` is one word: modules (`single_cam_handeye`), JSON kinds
(`rig_handeye`), config groups (`handeye_init`) and fields (`handeye_mode`)
all spell it so, and CamelCase is `Handeye` everywhere (`HandeyeMode`,
`HandeyeEstimate`, `ReprojLevel::Handeye`).

### Python

Python names are the Rust names: the workflow types are `<Name>Input`,
`<Name>Config` and `<Name>Export`, and every `*Config`, `*Input`, `*Export`,
`*Estimate`, `*Params` or `*Result` class names a Rust type.
`scripts/check_binding_parity.py` enforces both. Python-only classes exist
only for what Rust spells generically (`PlanarView` for `View<NoMeta>`) or
models natively (the camera classes).

### Config shape

- Configs are grouped by stage, in the order the steps run, never flat
  boolean bags; a problem has no top-level stage fields. A stage has one
  group name in every problem: `camera`, `camera_overrides`,
  `intrinsics_init`, `intrinsics_optimize`, `rig`, `handeye_init`,
  `handeye_optimize`, `optimize` (a problem's single refinement step,
  `step_optimize`), `joint_optimize`, `solver`. A group that pairs a stage
  with an action spells it `<stage>_<action>`, matching the step and its
  options (`handeye_optimize` ↔ `step_handeye_optimize` ↔
  `HandeyeOptimizeOptions`).
- A group's type is `<Stage><Action>Config` (`IntrinsicsOptimizeConfig`,
  `HandeyeOptimizeConfig`, `DeviceOptimizeConfig`, `PlaneOptimizeConfig`,
  `JointOptimizeConfig`; the joint rig laser solve is the `Joint` stage).
  Where two problems' groups of one stage differ in content, the problem
  names the type (`PlanarOptimizeConfig`, `SingleCamHandeyeOptimizeConfig`).
- A field does not repeat its group's stage: `rig.refine_intrinsics`,
  `rig.refine_sensor`, `intrinsics_init.iterations` (the same name as
  `IntrinsicsInitOptions::iterations`, which overrides it). One name per
  concept wins over this rule: `handeye_init.handeye_mode` keeps the name
  the mode has in every input and export.
- Shared stages are defined once in
  `vision_calibration_pipeline::common::config` and reused:
  `IntrinsicsInitConfig`, `IntrinsicsOptimizeConfig`, `SolverConfig`,
  `RobotPoseConfig`, `HandeyeInitConfig`, `RigConfig`.
- `solver` is the solver engine only: `max_iters`, `verbosity`, `backend`.
  What a stage minimizes is the stage's own: each refinement stage carries
  the robust loss (and, in a stage that solves two families, the weight) of
  each residual family it solves, named by the family —
  `reprojection_loss`, `reprojection_weight` for the target corners,
  `laser_loss`, `laser_weight` for the laser residuals. A loss scale is in
  its residual's unit.
- One loss per refinement stage, not one per problem. A problem's stages
  are a continuation toward one estimate, and the final stage's loss is the
  estimator; a loss per stage lets a convex loss (`huber`) bring the early
  stages into the basin a redescending one (`cauchy`, `arctan`) needs at
  the end, which one loss per problem cannot say. It also composes: a
  problem that nests another's config (`rig_handeye_laserline.handeye`)
  keeps that problem's losses for its warm start and has its own for the
  joint stage. The price is that a robust problem sets the loss in every
  stage that solves the corners; each problem's rustdoc lists them. Internal
  sub-solves that only start a stage (a tilt sweep, the laserline device's
  camera-only tilt start) run plain least squares.
- A config field is read for its problem, or it does not exist: no field
  is documented as "not consulted".
- A problem that runs another problem as a warm start nests that problem's
  whole config (`handeye: RigHandeyeConfig`); its own stages are configured
  beside it in the same grammar, with its own top-level `solver`.
- A camera is configured by one `camera: CameraConfig { model, fix }`
  group (ADR 0005). Its parameters are fixed by name, per slot
  (`fix.distortion: ["k3"]`), validated against the chosen model. Per-view
  poses are fixed with `fix_poses: Vec<usize>`.
- A rig's gauge is removed by fixing the reference camera
  (`reference_camera_idx`) only; fixing a view pose as well is redundant.
- Iteration counts and verbosity are plain values with concrete
  per-problem defaults, documented on the field; never `Option`.
- Every problem type accepts every camera model; rigs add per-camera
  overrides of `camera`.

### Results use one name per statistic

A statistic, a laser plane and a problem kind have one name in every
export, estimate, parameter set and seed: `mean_reproj_error` (pixels, no
unit suffix), `per_cam_stats`, `per_cam_reproj_errors`,
`target_hist_per_cam`, `laser_planes_rig`, `laser_planes_cam`,
`laser_plane`. A unit suffix appears only where one statistic is reported
in two units (`mean_laser_error_m`, `mean_laser_error_px`). The manifest's
`topology` and an export's `kind` are one enum,
`vision_calibration_dataset::ProblemKind`, in the manifest crate because it
is a leaf the pipeline depends on. A stated noise level is `Stated` wherever
it appears (`Noise::Stated`, `ImageNoiseSpec::Stated`).

### Poses in results

A pose has one name and one direction in every estimate, parameter set,
export and seed, named `<to>_se3_<from>` (ADR 0009):

- A camera's extrinsics are `cam_se3_rig` (rig frame → camera frame),
  in the session outputs (`RigExtrinsicsParams`, `HandeyeParams`,
  `RigHandeyeLaserlineParams`) as in the exports, the upstream calibration
  of the rig laser problem, the step results and the seeds. A solver may
  hold the inverse internally (the IR's `extr/<i>` blocks are
  `rig_se3_cam`); it converts at its parameter boundary, once, so a result
  is not inverted twice on its way to an export.
- A pose whose frames depend on the hand-eye mode is never a bare `Iso3`
  beside a mode flag. The hand-eye and the static target's pose are one
  value, `HandeyeSolution`, an enum with a variant per mode that holds
  exactly that mode's two poses (`gripper_se3_rig` and `base_se3_target`
  eye-in-hand, `rig_se3_base` and `gripper_se3_target` eye-to-hand). It is
  defined once, in `vision-calibration-optim` (the lowest crate whose
  results carry it), reached through the facade at `common::HandeyeSolution`
  only, and shared by the hand-eye estimates' parameters and the rig
  hand-eye exports; a result that carries it carries its mode, so no
  estimate has a separate `mode` field. A single camera solved as a rig of
  one has the camera's frame as its rig frame; its export names the poses
  for the camera (`SingleCamHandeyeSolution`).
- A config that fixes or frees one of these poses names it by the same
  word: `joint_optimize.fix_handeye` and `joint_optimize.fix_target_pose`
  (the solution's `target_pose()`), not a solver-internal name.

One public `rig_se3_cam` remains, by design: a device spec's mount pose
(`spec.json`), which states the drawing's direction (ADR 0011) and is
inverted when it becomes a seed. The closed-form initializer
`init::estimate_extrinsics_from_cam_target_poses` returns
`ExtrinsicPoses.cam_se3_rig` like every other result.

### Renames are hard

Pre-1.0, a vocabulary fix is a hard rename with no compatibility aliases,
recorded in the CHANGELOG with migration notes.

## Consequences

- Adding a problem means choosing its stages; every type name follows from
  them. Adding a config field means choosing its stage and reusing the
  shared structs, not inventing a spelling.
- `crates/vision-calibration/tests/facade_compile_surface.rs` locks the
  shape: each problem's associated types, the `run_calibration` signature,
  and every step's options, seed and result types.
- The wire shape of every config is visible in its emitted schema
  (ADR 0014), which is the reference for field-level detail.
- Each rename breaks downstream code once.
