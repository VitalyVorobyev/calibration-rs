# Iterative Intrinsics + Distortion

Zhang's method assumes distortion-free observations. When applied to images from a camera with significant distortion, the estimated intrinsics are biased because the distorted pixels violate the linear homography model. The iterative intrinsics solver addresses this by alternating between intrinsics estimation and distortion correction.

## Problem Statement

**Given**: $M$ views of a planar calibration board, with observed (distorted) pixel coordinates.

**Find**: Camera intrinsics $K$ and distortion coefficients $(k_1, k_2, k_3, p_1, p_2)$ jointly.

**Assumptions**:
- The observations are distorted (raw detector output)
- Distortion is moderate enough that Zhang's method on distorted pixels gives a usable initial $K$
- A non-linear refinement follows, so the alternation needs to give only a
  start, not a converged estimate

## Why Alternation Works

The joint estimation of $K$ and distortion is a non-convex problem. However, it decomposes naturally:

- **Given $K$**: Distortion estimation is a linear problem (see [Distortion Fit](distortion_fit.md))
- **Given distortion**: Undistorting the pixels and re-estimating $K$ is a linear problem (Zhang's method)

Each step solves a convex subproblem. The alternation converges because:

1. The initial Zhang estimate (ignoring distortion) is typically within the basin where the alternation contracts
2. Each step reduces the residual between the model and observations
3. The coupling between $K$ and distortion is relatively weak for moderate distortion

## Algorithm

$$\boxed{\text{Iterative Intrinsics Estimation}}$$

**Input**: Views $\{(\mathbf{P}_j, \mathbf{p}_{kj})\}$ with distorted observations $\mathbf{p}_{kj}$

**Output**: Intrinsics $K$, distortion $\mathbf{d}$

1. Compute homographies $\{H_k\}$ from distorted pixels via DLT
2. Estimate initial $K^{(0)}$ from $\{H_k\}$ via Zhang's method

3. **For** $i = 1, \ldots, n_{\text{iter}}$:

   a. Estimate distortion $\mathbf{d}^{(i)}$ from homography residuals using $K^{(i-1)}$

   b. Undistort all observed pixels: $\hat{\mathbf{p}}_{kj} = \text{undistort}(\mathbf{p}_{kj}, K^{(i-1)}, \mathbf{d}^{(i)})$

   c. Recompute homographies $\{H_k^{(i)}\}$ from undistorted pixels

   d. Re-estimate $K^{(i)}$ from $\{H_k^{(i)}\}$ via Zhang's method

   e. Drop the skew term of the estimate: $K^{(i)}_{12} = 0$

4. **Return** $K^{(n_{\text{iter}})}, \mathbf{d}^{(n_{\text{iter}})}$

## Convergence

The alternation is an initializer: its result starts the non-linear
refinement, which brings the estimate to the optimum. The default is 2
iterations, enough for that start.

It is not a fast fixed-point iteration. Each homography is fitted to pixels
that are only partly undistorted, so it absorbs much of the remaining radial
error, and a round removes only a small part of it. On a synthetic test
with one radial coefficient held at its true value and a seed 2 % off in
focal length and 15 % and 40 % off in `k1` and `k2`, about 400 rounds bring
the other coefficient to within 1 % of the truth. More iterations are safe, but they are not the route to accuracy;
the refinement is.

## Configuration

```rust,ignore
pub struct IterativeIntrinsicsOptions {
    pub iterations: usize,                    // default: 2
    pub distortion_opts: DistortionFitOptions, // fix_k3, fix_tangential, fixed_k1, fixed_k2, iters
}
```

## Fixed Radial Coefficients and Seeding

When a radial coefficient is already known, for example from the lens
datasheet or an earlier calibration of the same lens, hold it with
`distortion_opts.fixed_k1` or `distortion_opts.fixed_k2` (dimensionless, in
normalized camera coordinates; `None`, the default, estimates it). A held
coefficient takes part in every undistortion step, its term is subtracted
from each residual of the distortion fit, and only the free coefficients are
solved for. The returned camera carries the held value exactly, also with
zero iterations or when a later iteration fails.

`estimate_intrinsics_iterative_with_seed` starts the iterations from a given
camera instead of Zhang's estimate on the distorted pixels: its intrinsics
and distortion are the first estimate, and with `iterations = 0` they come
back as they are, with any held coefficient in place. The alternation
converges slowly from a start away from the truth (each homography absorbs
much of the remaining radial error), so a seed is most useful when it is
already close, such as a previous calibration of the same camera.

```rust,no_run
use vision_calibration::core::{PinholeCamera, PlanarDataset};
use vision_calibration::init::{
    IterativeIntrinsicsOptions, estimate_intrinsics_iterative_with_seed,
};
# fn main() -> anyhow::Result<()> {
# let dataset: PlanarDataset = unimplemented!("the observed views");
# let previous: PinholeCamera = unimplemented!("an earlier calibration");

let mut opts = IterativeIntrinsicsOptions::default();
opts.distortion_opts.fixed_k1 = Some(previous.dist.k1); // k2, p1, p2 are fitted
let camera = estimate_intrinsics_iterative_with_seed(&dataset, opts, &previous)?;
assert_eq!(camera.dist.k1, previous.dist.k1);
# Ok(())
# }
```

For a camera with a tilted (Scheimpflug) sensor,
`estimate_scheimpflug_intrinsics_iterative` searches a bounded grid of sensor
tilts, runs this initializer on each candidate with the tilt removed, and
keeps the candidate with the lowest reprojection error through the full
model. It honours the same held coefficients. Without them, each candidate's
radial distortion is set to zero, since the linear fit trades it against the
tilt; with a held coefficient or a seed, the fitted distortion is kept.
`estimate_scheimpflug_intrinsics_iterative_with_seed` adds a known camera and
tilt to the search: the tilt is a candidate, not a constraint.

```rust,no_run
use vision_calibration::core::{PinholeCamera, PlanarDataset, ScheimpflugParams};
use vision_calibration::init::{
    ScheimpflugIntrinsicsInitOptions, estimate_scheimpflug_intrinsics_iterative_with_seed,
};
# fn main() -> anyhow::Result<()> {
# let dataset: PlanarDataset = unimplemented!("the observed views");
# let camera: PinholeCamera = unimplemented!("an earlier calibration");
# let sensor: ScheimpflugParams = unimplemented!("its sensor tilt");

let mut opts = ScheimpflugIntrinsicsInitOptions::default();
opts.distortion_opts.fixed_k1 = Some(camera.dist.k1);
opts.distortion_opts.fixed_k2 = Some(camera.dist.k2);
let init = estimate_scheimpflug_intrinsics_iterative_with_seed(&dataset, opts, &camera, sensor)?;
println!(
    "tilt ({:.4}, {:.4}) rad, {:.3} px",
    init.sensor.tilt_x, init.sensor.tilt_y, init.mean_reproj_error
);
# Ok(())
# }
```

## The Undistortion Step

Step 3b converts distorted pixels back to "ideal" pixels by inverting the distortion model:

1. Convert distorted pixel to normalized coordinates: $\mathbf{n}_d = K^{-1} [\mathbf{p}, 1]^T$
2. Undistort using the current distortion estimate: $\mathbf{n}_u = D^{-1}(\mathbf{n}_d)$ (iterative fixed-point, see [Brown-Conrady Distortion](distortion.md))
3. Convert back to pixel: $\hat{\mathbf{p}} = K \cdot [\mathbf{n}_u, 1]^T$

Note that this uses $K$ both for normalization and for converting back — the undistorted pixels are in the same coordinate system as the original distorted pixels, just without the distortion effect.

## Accuracy Expectations

| Stage | Typical intrinsics error |
|-------|------------------------|
| Zhang on distorted pixels | 10-40% |
| After 1 iteration | 5-20% |
| After 2 iterations | 5-15% |
| After non-linear refinement | <2% |

The iterative linear estimate is not meant to be highly accurate. Its purpose is to provide a starting point good enough for the non-linear optimizer to converge.

## API

```rust,no_run
use vision_calibration::core::PlanarDataset;
use vision_calibration::init::{
    DistortionFitOptions, IterativeIntrinsicsOptions, estimate_intrinsics_iterative,
};
# fn main() -> anyhow::Result<()> {
# let dataset: PlanarDataset = unimplemented!("the observed views");

let mut distortion_opts = DistortionFitOptions::default();
distortion_opts.fix_k3 = true;
distortion_opts.fix_tangential = false;
distortion_opts.iters = 8;
let mut opts = IterativeIntrinsicsOptions::default();
opts.iterations = 2;
opts.distortion_opts = distortion_opts;

let camera = estimate_intrinsics_iterative(&dataset, opts)?;
// camera is PinholeCamera = Camera<f64, Pinhole, BrownConrady5, IdentitySensor, FxFyCxCy>
// camera.k: FxFyCxCy (intrinsics)
// camera.dist: BrownConrady5 (distortion)
# Ok(())
# }
```
