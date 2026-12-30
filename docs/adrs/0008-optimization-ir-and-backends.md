# ADR 0008: Optimization IR and Solver Backends

## Context

Non-linear least-squares solvers have incompatible APIs, and a problem
written against one cannot be benchmarked on another. Within a problem, a
residual depends on three independent axes: the **camera model**
(projection × distortion × sensor), the **pose chain** that carries a target
point into the camera (single pose, rig, hand-eye, hand-eye with robot-pose
correction, the laser chains) and the **residual family** (point
reprojection, laser point-to-plane, laser line distance). Encoding the
camera model and chain in factor *names* multiplies variants with every new
model and makes new camera models unaffordable.

## Decision

### A solver-independent IR

Problems are built as a `ProblemIR`, pure data with no derivative concepts:

- `ParamBlock` — a named variable with dimension, `ManifoldKind`
  (Euclidean, SE3, SO3, S2), fixed mask and bounds.
- `ResidualBlock` — references parameter blocks, a `FactorKind` and an
  optional `RobustLoss` (Huber, Cauchy, Arctan).

### One factor variant per residual family; model and chain as data

```rust
pub enum FactorKind {
    ReprojPoint       { model: CameraModelSpec, chain: ReprojChain, pw, uv, sqrt_info },
    LaserPointToPlane { model: CameraModelSpec, chain: LaserChain, laser_pixel, w },
    LaserLineDistance { model: CameraModelSpec, chain: LaserChain, laser_pixel, w },
    Se3TangentPrior   { sqrt_info, residual_sigma },
    Custom(CustomResidual),
}
```

`CameraModelSpec { projection, distortion, sensor }` names each stage's kind;
every kind reports its parameter `dim()`. A factor's parameter layout is
derived from the descriptor and chain (`FactorKind::param_layout`), never
hand-listed, and `ProblemIR::validate` checks blocks against it. Fix masks
stay on parameter blocks.

### Residuals from outside the crate

`Custom` carries a residual written against the public `Residual` trait
(ADR 0027) as an `Arc<dyn CustomFactor>`: the trait's generic `eval`,
monomorphized in the user's crate behind an object-safe form that evaluates
at `f64` and at the default backend's dual numbers. Its layout is the block
dimensions it declares, on any manifold (it reads stored values), and it
carries its noise model: a named family, estimated as the built-in families
are, or whitened known information, counted as a prior. `PartialEq`
compares the factor by pointer. Only the default backend evaluates it; the
factrs backend rejects an IR that holds one before any work.

### Monomorphized kernels

Residual kernels are generic over `T: RealField` so dual-number autodiff
gives exact Jacobians; the camera model therefore cannot be a `dyn` object.
Each descriptor kind maps to a kernel that adapts the core model of that
kind (ADR 0005) to parameter blocks, and one shared residual per family
composes them. Dispatch is **per slot**: projection, distortion and sensor
are each selected by their own match, so the source grows with the number
of kinds, never with their product. The chain is a small data match inside
the residual.

Adding a camera model is: a core model with its metadata, a descriptor
variant, and one arm in its slot's dispatch. No new factor variants,
validation arms, per-chain code or config types.

### One Levenberg–Marquardt loop, pluggable linearization engines

`backend/lm.rs` holds the only LM loop (Jacobi column scaling, clamped
Marquardt diagonal, gain ratio on the robust cost `Σρ`, damping retries,
and the stops: on the distance to the minimum in the solution's own
standard deviations, `SigmaStep`, the Gauss–Newton step left within 0.01σ
in the Mahalanobis norm, which the decrease rules (1e-5 of the cost,
whose reach in σ grows as `√(m − n)`) gave way to; a stall, `StalledStep`,
for progress under 0.001σ a step; and the step, error and retry stops;
`docs/notes/lm-stopping.md` has the evidence) and assembles the normal
equations once per solve (`backend/normal_equations.rs`). A backend
implements the private `LinearizationEngine` (`free_dim`, `cost`,
`linearize`, `retract` with bounds, `norm`, and `on_bounds`, the bounded
coordinates on their bound, which the distance measure holds)
and is selected by `SolverBackend` (`TinySolver` default, `Factrs`) in
`SolverConfig.backend`. `TinySolver` is our own engine under a frozen name
(renaming it is a break, backlog API-2-BREAKS): it keeps the conventions of
the tiny-solver crate. A WebAssembly build has both, and factrs is its default (ADR 0040).

A backend must allocate one parameter per block keyed by name, apply its
manifold, fixed mask and bounds, evaluate every residual through the shared
kernel set with its loss, drive the shared loop, and report `final_cost = ½
Σ ρ(‖r‖²)` with the loop's `SolveTermination`; the covariance is estimated
only when that is a stopping rule, not the iteration budget. `free_dim`
counts free coordinates only, so a problem with nothing free returns before
the first iteration on every engine. The kernel set is `backend/kernels.rs`:
per built-in factor, generic over the scalar type, a `Frame` (what factors
over the same parameter blocks and chain share: the camera and the pose its
chain composes) and the factor's own arithmetic in it. The default backend
is `backend/linearizer.rs`: consecutive residual blocks with one frame form
a run, a run's frame is evaluated once per pass of eight derivative
directions, each block is retracted once per linearization, and only free
coordinates get a direction. A chain reaches the residuals only through the
pose it composes, so where that saves passes a run is differentiated by that
pose's six coordinates, and the chain rule gives the columns of the chain's
blocks. But for its rounding the results are the bits of a block-by-block
evaluation. A step has one definition, `backend/retraction.rs`, generic over
the scalar: at `f64` it moves a block, at a dual number it gives the block's
retraction Jacobian. The column order, the retractions of SE(3) and SO(3)
and the loss correction are tiny-solver's, and tiny-solver, a
dev-dependency, is the independent reference: the tests build the same
problem in it and compare cost, residual, Jacobian and step to the last bit
(the columns from the chain rule to 1e-13 of the largest entry). factrs
adapts `Kernel`, which evaluates a single factor (a corner without a cover
goes through the chain itself, for one point cheaper than composing the
pose), with one residual type per variable layout, since it sizes its duals
at compile time. The solve itself is shared too: `solve_on` runs the loop on
a backend's engine, reads the solution back and estimates its covariance. It
is accepted when every factor kind linearizes like the existing backend
(`backend/parity_tests.rs`) and it reproduces the optim problem tests from
the same initial values.

The factrs backend adapts the IR to factrs' limits: a camera's
intrinsics, projection, distortion and sensor blocks fuse into one vector
variable, and
a plane's normal and distance into one S²×ℝ variable, so the widest factor
fits factrs' six-variable limit; fixed components are held by zeroed
Jacobian columns; bounds are clamped after each step. Losses come from the
single `RobustLoss::rho` / `rho_prime` definition on both backends.

## Consequences

- Both backends reach the same minimizer: factors agree to 1e-12 (residual)
  and 1e-9 (Jacobian), solves to 1e-6.
- The default backend changes only on a measured comparison and the
  maintainer's decision.
- A new factor kind needs an arm in the shared kernel, its factrs variable
  layout and a parity case. The `FactorKind` enum grows per residual family, not per model; a
  residual a user needs comes through `Custom` and adds no variant.
- nalgebra and faer versions are pinned by factrs; an upgrade waits for it
  (and, for the tests, for tiny-solver).
- About 70 residual monomorphizations make the optim crate's debug build
  large and slower to compile.

## Alternatives rejected

- **Factor variants per model and chain**, hand-written or macro-generated —
  the variants, validation and backend arms multiply with every model.
- **`dyn CameraProject` in factors** — `f64`-only, so no autodiff.
- **Matching the model enum per residual evaluation** — puts a growing
  branch inside the autodiff hot loop.
- **Const-generic dimensions** — fight variable-size distortion blocks.
- **Leaving the hot loop where rustc puts it, or a dual type of our own** —
  num-dual's operators on a derivative are generic and not `#[inline]`, so
  in a crate of several codegen units a loop in another unit calls each of
  them, which multiplies the cycles of a covered rig's calibration. The
  linearizer runs a run's evaluation in the operators' own unit
  (`beside_dual_ops`), and what it reaches in core and optim is `#[inline]`;
  that is as fast as one codegen unit. A dual type of our own would need all
  of `RealField` for the same result, and `codegen-units = 1` in this
  workspace does not reach a user of the crates.
- **Running on tiny-solver's `Problem`** — it looks each block up by name,
  clones it and repeats the pose chain per residual block and pass, and does
  not build for WebAssembly. What was left of the dependency, two manifolds
  and a dual-number width, did not justify pinning nalgebra and faer to a
  second crate's releases.
- **Each backend's own optimizer** — factrs' LM panics on rank-deficient
  systems and has no bounds, and two loops would make a backend comparison
  measure LM flavours instead of engines.
- **A solver crate of its own** — the abstraction is `LinearizationEngine`,
  private to optim, with one loop behind it. What a crate could take is that
  loop and the normal equations, about 1,000 lines. What makes a solve fast,
  the linearizer that shares a view's camera and pose chain, reads our factor
  kinds and would stay. A public trait would freeze faer's sparse matrices
  into an API (AGENTS.md §7 allows nalgebra alone), and it has no second user:
  the optimizers in our other projects fit a few parameters with small dense
  matrices. A user's own residual already has a public way in (ADR 0027). A
  second project with a large sparse problem would reopen this.
