# Step Functions vs Pipeline Functions

calibration-rs offers two ways to run calibration workflows: **step functions** for granular control and **pipeline functions** for convenience.

## Step Functions

Step functions are free functions that operate on a mutable session reference:

```rust,ignore
pub fn step_init(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<IntrinsicsInitResult, Error>
```

Each step:
1. Reads the input, config, and the results of earlier steps from the session
2. Performs one phase of the calibration (e.g., initialization or optimization)
3. Updates the session (and possibly its output)
4. Logs the operation
5. Returns a typed result value summarizing what it computed

### Advantages

**Intermediate inspection**: Examine the typed result of each step.

```rust,no_run
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, step_init, step_optimize};
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
# let expected_fx = 800.0;
let init = step_init(&mut session, None)?;

// Inspect initialization quality before committing to optimization
if (init.camera.intrinsics.fx - expected_fx).abs() / expected_fx > 0.5 {
    eprintln!("Warning: init fx={:.0} is far from expected {:.0}",
              init.camera.intrinsics.fx, expected_fx);
}

let opt = step_optimize(&mut session, None)?;
println!("{:.3} px after {} iterations", opt.mean_reproj_error, opt.iterations);
# Ok(())
# }
```

**Per-step configuration**: Override options for individual steps.

```rust,no_run
use vision_calibration::common::IntrinsicsOptimizeOptions;
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, step_optimize};
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
// Use more iterations for optimization
let mut opts = IntrinsicsOptimizeOptions::default();
opts.max_iters = Some(200);
step_optimize(&mut session, Some(opts))?;
# Ok(())
# }
```

**Selective execution**: Skip steps or re-run specific steps.

```rust,no_run
use vision_calibration::optim::RobustLoss;
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, step_optimize};
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
// Re-run optimization with different settings (without re-initializing)
session.update_config(|c| c.optimize.reprojection_loss = RobustLoss::Cauchy { scale: 3.0 })?;
step_optimize(&mut session, None)?;
# Ok(())
# }
```

**Checkpointing**: Save and restore between steps.

```rust,no_run
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, step_init, step_optimize};
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
step_init(&mut session, None)?;
let checkpoint = session.to_json()?;
std::fs::write("after_init.json", &checkpoint)?;

step_optimize(&mut session, None)?;
# Ok(())
# }
```

## Manual Seeds

Every problem with an initialization step also has a `*_with_seed` variant (for example `step_init_with_seed` taking an `IntrinsicsManualInit`) that accepts a coarse prior for some parameters and auto-estimates the rest. The plain `step_init` is the same call with an empty seed. [Seeding with Prior Knowledge](manual_init.md) walks through the seed types with a runnable example.

## Names

Every problem module uses the same names, so code written against one problem reads the same against another:

- The problem is `<Name>Problem`, with `<Name>Input`, `<Name>Config` and `<Name>Export` (`PlanarIntrinsicsInput`, `RigHandeyeConfig`, …). An input that is a shared data type is a type alias (`PlanarIntrinsicsInput = PlanarDataset`).
- The problem's output is the final solve's estimate, `*Estimate` (`PlanarIntrinsicsEstimate`, `HandeyeEstimate`, …). The hand-eye estimate is shared by the single-camera and rig workflows and lives in `vision_calibration::common`. An estimate names its poses as the export does: each camera's extrinsics are `cam_se3_rig` (`params.cam_se3_rig`), and a hand-eye estimate's `params.handeye` is the `HandeyeSolution` of its mode, the hand-eye and the target's pose together (a single camera is a rig of one camera, so its estimate says `gripper_se3_rig` for the camera's `gripper_se3_cam`).
- A step of stage `<Stage>` and action `<Action>` takes `Option<<Stage><Action>Options>` (`None` keeps the session config) and returns `<Stage><Action>Result`; its `_with_seed` variant takes a `<Stage>ManualInit` before the options (the per-camera intrinsics stage of a rig takes `RigIntrinsicsManualInit`). The stages are `Intrinsics`, `Rig` and `Handeye`; the single-stage laser problems use `Device` (camera and laser plane, `laserline_device`) and `Plane` (the laser planes, `rig_laserline_device`); the joint rig laser solve is the `Joint` stage (`JointOptimizeConfig`, `JointManualInit`).
- A stage several problems run has one result type with one set of fields, and a type several problems share is one type, imported from `vision_calibration::common`: the step options (`IntrinsicsInitOptions`, `RigOptimizeOptions`, `HandeyeInitOptions`, …), the seed and results of the one-camera intrinsics stages (`IntrinsicsManualInit`, `IntrinsicsInitResult`, `IntrinsicsOptimizeResult`: planar intrinsics and single-camera hand-eye), the seeds and results of the stages both rig problems run (`RigIntrinsicsManualInit`, `RigIntrinsicsInitResult`, `RigIntrinsicsOptimizeResult`, `RigManualInit`, `RigInitResult`, `RigOptimizeResult`) and of the hand-eye refinement (`HandeyeOptimizeResult`). The rig's per-camera stages take a `Rig` prefix because their results hold one value per camera. Every other step result and manual seed belongs to one problem, and each problem module exports only its own (`planar_intrinsics::IntrinsicsFilterResult`, `single_cam_handeye::HandeyeInitResult`, …).
- `run_calibration(session)` has the same signature in every problem and runs with the session's config.

## Pipeline Functions

Pipeline functions chain all steps into a single call:

```rust
use vision_calibration::Error;
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, step_init, step_optimize};
use vision_calibration::session::CalibrationSession;

pub fn run_calibration(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
) -> Result<(), Error> {
    step_init(session, None)?;
    step_optimize(session, None)?;
    Ok(())
}
# fn main() {}
```

### When to Use

- **Quick prototyping**: Get results with minimal code
- **Default settings**: When the defaults work and you don't need inspection
- **Scripts and automation**: When human inspection is not needed

```rust,no_run
use vision_calibration::core::PlanarDataset;
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, run_calibration};
use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let dataset: PlanarDataset = unimplemented!("the observed views");
let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
session.set_input(dataset)?;
run_calibration(&mut session)?;
let export = session.export()?;
# Ok(())
# }
```

## Available Steps and Pipeline Functions

Paths are relative to the facade module named after the problem (`vision_calibration::<module>`).

| Problem | Module | Steps | Pipeline function |
|---------|--------|-------|-------------------|
| `PlanarIntrinsicsProblem` | `planar_intrinsics` | `step_init`, `step_optimize`, `step_filter` | `run_calibration(session)`, `run_calibration_with_filtering(session, opts)` |
| `SingleCamHandeyeProblem` | `single_cam_handeye` | `step_intrinsics_init`, `step_intrinsics_optimize`, `step_handeye_init`, `step_handeye_optimize` | `run_calibration(session)` |
| `LaserlineDeviceProblem` | `laserline_device` | `step_init`, `step_optimize` | `run_calibration(session)` |
| `RigExtrinsicsProblem` | `rig_extrinsics` | `step_intrinsics_init_all`, `step_intrinsics_optimize_all`, `step_rig_init`, `step_rig_optimize` | `run_calibration(session)` |
| `RigHandeyeProblem` | `rig_handeye` | the four rig steps above plus `step_handeye_init`, `step_handeye_optimize` | `run_calibration(session)` |
| `RigLaserlineDeviceProblem` | `rig_laserline_device` | `step_init`, `step_optimize` | `run_calibration(session)` |
| `RigHandeyeLaserlineProblem` | `rig_handeye_laserline` | (none; the pipeline is a single joint solve) | `run_calibration(session)`, `run_calibration_with_seed(session, manual)` |

The `*_with_seed` variants exist for `step_init` / `step_intrinsics_init` / `step_intrinsics_init_all` / `step_rig_init` / `step_handeye_init` of the problems above. `RigHandeyeLaserlineProblem` has no steps; `run_calibration_with_seed` takes a `JointManualInit` that replaces its rig hand-eye warm start, its starting laser planes, or both.

`step_filter` removes high-residual points from the session input, which invalidates the computed state; run `step_init` and `step_optimize` again afterwards. `run_calibration_with_filtering` does exactly that: solve, filter, solve.

## In Python

The steps are methods of the problem's session class, with the same names. Options are dataclasses whose `None` fields keep the session config; results are dataclasses. The shared option types, seeds and results (the Rust `common` types) are importable from the package root and from `vision_calibration.common`; each problem's own seeds and results live in the problem's module, which mirrors the Rust module of the same name:

```python
import vision_calibration as vc

session = vc.RigExtrinsicsSession()
session.set_input(dataset)
init = session.step_intrinsics_init_all()           # vc.RigIntrinsicsInitResult
session.step_intrinsics_optimize_all(vc.IntrinsicsOptimizeOptions(max_iters=200))  # vc.RigIntrinsicsOptimizeResult
rig = session.step_rig_init()
session.step_rig_optimize()

# Re-run the rig stage from its own estimate
session.step_rig_init_with_seed(
    vc.RigManualInit(
        poses=vc.RigPoses(
            cam_se3_rig=rig.initial_cam_se3_rig,
            rig_se3_target=rig.initial_rig_se3_target,
        )
    )
)
```

The one-shot `run_calibration` of each problem (in Python `planar_intrinsics.run_calibration`, `rig_extrinsics.run_calibration`, ...) is the pipeline function: a session, its `run_calibration` and `export` in one call.

## Recommendation

**Use step functions** for production calibration where you need to:
- Verify initialization quality
- Adjust parameters between steps
- Handle failures gracefully
- Log and audit the process

**Use pipeline functions** for:
- Examples and tutorials
- Batch processing with known-good settings
- Quick experiments
