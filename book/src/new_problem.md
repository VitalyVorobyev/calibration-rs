# Adding a New Optimization Problem

This chapter is for contributors working inside `vision-calibration-optim`: it walks through adding a new optimization problem to the crate, following the pattern established by the planar intrinsics implementation. To solve a problem of your own from your own crate, see [Your Own Residual](custom_residual.md) and [Compose Your Own Pipeline](compose_pipeline.md).

## Overview

Most new problems compose the **existing** factor families (`ReprojPoint`,
`ReprojFreePoint`, `LaserPointToPlane`, `LaserLineDistance`,
`Se3TangentPrior`) with a `CameraModelSpec` and a chain — in that case skip
straight to Step 3 and emit the existing factors from your builder. The steps
below cover the rarer case of a genuinely **new residual family**:

1. Define the generic residual function in `factors/`
2. Add a `FactorKind` variant in `ir/types.rs`
3. Create a problem builder in `problems/`
4. Add its arm to the shared kernel set (`backend/kernels.rs`), its variable layout to the factrs backend (`backend/factrs_backend/residuals.rs`) and its arm to the covariance family map (`backend/covariance.rs`)
5. Write tests with synthetic ground truth

(Adding a new **camera model** is a different, smaller recipe: a variant of
the relevant kind enum in `vision-calibration-core` with its parameter names
and its evaluation method; no optimizer change. See the
[Factor Catalog](factor_catalog.md).)

## Step 1: Generic Residual Function

Create a new file or add to an existing file in `crates/vision-calibration-optim/src/factors/`:

```rust,ignore
pub fn my_residual_generic<T: RealField>(
    param_a: DVectorView<'_, T>,  // optimizable parameters
    param_b: DVectorView<'_, T>,
    constant_data: [f64; 3],      // per-residual constants (f64, not T)
    w: f64,                        // square-root weight
) -> SVector<T, 2> {              // residual dimension
    // Convert constants to T
    let cx = T::from_f64(constant_data[0]).unwrap();

    // Compute residual using param_a, param_b, cx
    // (RealField is not Copy: clone a value you use twice)
    let r_x = /* ... */;
    let r_y = /* ... */;

    let wt = T::from_f64(w).unwrap();
    SVector::<T, 2>::new(r_x * wt.clone(), r_y * wt)
}
```

**Key rules**:
- Generic over `T: RealField` for autodiff
- Optimizable parameters as `DVectorView<'_, T>`
- Constants as `f64` (converted inside)
- `.clone()` a value used more than once
- Return `SVector<T, N>` for fixed residual dimension

## Step 2: FactorKind Variant

Add a new variant to `FactorKind` in `crates/vision-calibration-optim/src/ir/types.rs`:

```rust,ignore
pub enum FactorKind {
    // ... existing variants ...
    MyNewFactor {
        constant_data: [f64; 3],
        w: f64,
    },
}
```

Describe its parameter layout in `param_layout()` — validation is derived
from the layout, so there is no separate validation arm to write:

```rust,ignore
FactorKind::MyNewFactor { .. } => vec![
    ParamSlotSpec { dim: 4, manifold: ManifoldKind::Euclidean, role: "param_a" },
    ParamSlotSpec { dim: 7, manifold: ManifoldKind::SE3, role: "param_b" },
],
```

Update the `residual_dim()` and `name()` methods:

```rust,ignore
FactorKind::MyNewFactor { .. } => 2,
```

## Step 3: Problem Builder

Create `crates/vision-calibration-optim/src/problems/my_problem.rs`:

```rust,ignore
pub struct MyProblemParams {
    pub param_a: DVector<f64>,
    pub param_b: Iso3,
}

pub struct MySolveOptions {
    pub fix_param_a: FixedMask,
    pub robust_loss: RobustLoss,
}

pub fn build_my_problem_ir(
    data: &MyDataset,
    initial: &MyProblemParams,
    opts: &MySolveOptions,
) -> Result<(ProblemIR, HashMap<String, DVector<f64>>)> {
    let mut ir = ProblemIR::new();
    let mut initial_values = HashMap::new();

    // Add parameter blocks via the builder API
    let param_a_id = ir.add_param_block(
        "param_a", 4, ManifoldKind::Euclidean,
        opts.fix_param_a.clone(), None,
    );
    initial_values.insert("param_a".to_string(), initial.param_a.clone());

    let param_b_id = ir.add_param_block(
        "param_b", 7, ManifoldKind::SE3,
        FixedMask::all_free(), None,
    );
    initial_values.insert(
        "param_b".to_string(), iso3_to_se3_dvec(&initial.param_b),
    );

    // Add residual blocks
    for obs in &data.observations {
        ir.add_residual_block(ResidualBlock {
            params: vec![param_a_id, param_b_id],
            loss: opts.robust_loss,
            factor: FactorKind::MyNewFactor {
                constant_data: obs.constant_data,
                w: obs.weight,
            },
            residual_dim: 2,
        });
    }

    Ok((ir, initial_values))
}
```

## Step 4: Backend Integration

Both backends evaluate the same kernel set, in
`crates/vision-calibration-optim/src/backend/kernels.rs`. A `Frame` holds
what the residuals over the same parameter blocks share, and `Frame::eval`
appends one factor's residual, generic over the scalar type. A kind with
nothing to share takes `Frame::Blocks`, the parameter blocks in slot order:
add it to that arm of `Frame::new`, and its own arm to `Frame::eval`:

```rust,ignore
(Self::Blocks(params), FactorKind::MyNewFactor { constant_data, w }) => {
    let r = my_residual_generic(
        params[0].as_view(),
        params[1].as_view(),
        *constant_data,
        *w,
    );
    residual.extend(r.iter().cloned());
}
```

and, if it reads a camera, to `Kernel::camera`. If the new family is
camera-model-aware, carry a `CameraModelSpec` in the factor and evaluate the
camera through `CameraBlocks`, the way the reprojection kernels do.

The `tiny_solver` backend needs nothing more: it evaluates every kind through
the same kernels. If the residuals of one view share work (a pose chain),
give the kind a `Frame` variant that holds it, evaluated once for all of
them, and an arm in `share_frame`, which says when two factors share one. factrs fixes each variable's size and
each residual's tangent dimension at compile time, so its adapter in
`backend/factrs_backend/residuals.rs` has one residual type per variable
layout. Declare the new layout with the `camera_residual!` macro (or by hand,
as `TangentPrior` is, for a factor without a camera), whose `residualN`
unpacks the factrs variables into the IR's parameter blocks and calls
`Kernel::eval`, and add its arm to `build_factor()`. Then add the new kind to
the cross-backend parity cases in `backend/parity_tests.rs`, which check that
both backends produce the same residual and Jacobian.

## Step 5: Tests

The IR, the builder and `backend::solve` are crate-private, so the test is a
unit test inside the crate: add a module under
`crates/vision-calibration-optim/src/tests/` (next to `ir_scheimpflug.rs` and
`ir_distortion_models.rs`) and run it on both backends:

```rust,ignore
#[test]
fn my_problem_converges() {
    // 1. Define ground truth parameters
    let gt_param_a = /* ... */;
    let gt_param_b = /* ... */;

    // 2. Generate synthetic observations
    let data = generate_synthetic_data(&gt_param_a, &gt_param_b);

    // 3. Create perturbed initial values
    let initial = perturb(&gt_param_a, &gt_param_b);

    // 4. Build and solve
    let (ir, init_vals) = build_my_problem_ir(&data, &initial, &opts)?;
    let solution = backend::solve(&ir, &init_vals, &backend_opts)?;

    // 5. Verify convergence
    let solved_a = &solution.params["param_a"];
    assert!((solved_a[0] - gt_param_a[0]).abs() < tolerance);
}
```

## Checklist

- [ ] Generic residual function with `T: RealField`
- [ ] `FactorKind` variant with its `param_layout()`, `residual_dim()` and `name()` arms
- [ ] Problem builder producing `ProblemIR` + initial values
- [ ] The `Frame::new` and `Frame::eval` arms, the factrs variable layout, the cross-backend parity case and the covariance family arm
- [ ] Synthetic ground truth test verifying convergence
- [ ] (Optional) Pipeline integration with session framework
