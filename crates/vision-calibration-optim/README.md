# vision-calibration-optim

Non-linear least-squares refinement for camera calibration: the optimization
engine behind the [`vision-calibration`](https://crates.io/crates/vision-calibration)
sessions.

Most users want [`vision-calibration`](https://crates.io/crates/vision-calibration) instead: its step functions drive this
engine, and it re-exports the vocabulary below as `vision_calibration::optim`.

Each calibration problem (planar intrinsics, rig extrinsics, hand-eye, laser
plane, joint rig + hand-eye + laser) is lowered to a backend-agnostic
intermediate representation: parameter blocks on their manifolds (SE(3)
poses, the unit sphere for a plane normal), residual factors generic over
`RealField` for automatic differentiation, and robust losses (`Huber`,
`Cauchy`, `Arctan`). One Levenberg–Marquardt loop solves it over two
linearization engines, its own (`TinySolver`, the default) and factrs, solving
the damped normal equations by sparse Cholesky.

## Public surface

The documented items are the vocabulary and results the sessions hand to
callers: `RobustLoss`, `SolverBackend`, `HandeyeMode`, each problem's
`*Estimate` and `*Params` with its `SolveReport`, the laser and hand-eye input
types, and projection uncertainty. The laser plane they use is
`vision_calibration_core::LaserPlane`.

The `problem` module builds a least-squares problem of your own: parameter
blocks, residuals you write once for every scalar type (exact Jacobians by
dual numbers), and the library's reprojection residual through a camera. It
solves with the same loop and returns the covariance of the result,
labelled as the workflows' results are.

The solve entry points (`optimize_*`) and their option structs are
workspace-internal: public so the pipeline crate can call them, but hidden
from the docs and outside the semver promise. Calibrate through the step
functions of `vision-calibration`.

## See Also

- [vision-calibration](https://crates.io/crates/vision-calibration): the calibration workflows
- [Book: Your Own Residual](https://vitalyvorobyev.github.io/calibration-rs/book/custom_residual.html)
- [Book: Non-linear Optimization](https://vitalyvorobyev.github.io/calibration-rs/book/nlls_overview.html), [robust losses](https://vitalyvorobyev.github.io/calibration-rs/book/robust_loss.html), [solver backends](https://vitalyvorobyev.github.io/calibration-rs/book/solver_backends.html)
