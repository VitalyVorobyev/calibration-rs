# Serialization and Runtime-Dynamic Types

The generic `Camera<S, P, D, Sm, K>` type provides compile-time composition of camera stages. However, for JSON serialization (session checkpointing, data exchange) and runtime-dynamic camera construction, calibration-rs provides an enum-based parameter system.

## CameraParams

The `CameraParams` struct holds camera parameters as serializable enums:

```rust,ignore
pub struct CameraParams {
    pub projection: ProjectionParams,
    pub distortion: DistortionParams,
    pub sensor: SensorParams,
    pub intrinsics: FxFyCxCy<Real>,   // fx, fy, cx, cy
}
```

The projection, distortion and sensor components are enums of supported variants (serialized with a `"type"` tag in snake_case); the intrinsics are the plain `{fx, fy, cx, cy}` struct:

```rust,ignore
pub enum ProjectionParams { Pinhole, Equidistant }

pub enum DistortionParams {
    None,
    BrownConrady5 { params: BrownConrady5<Real> },        // k1, k2, k3, p1, p2, iters
    Rational { params: RationalPolynomial<Real> },        // k1..k6, p1, p2, iters
    ThinPrism { params: ThinPrism<Real> },                // Brown-Conrady + s1..s4
    Division { lambda: Real },                            // Fitzgibbon division model
    KannalaBrandt4 { params: KannalaBrandt4<Real> },      // k1..k4, for the equidistant projection
}

pub enum SensorParams {
    Identity,
    Homography { h: [[Real; 3]; 3] },
    Scheimpflug { params: ScheimpflugParams },            // tilt_x, tilt_y
}
```

The `params` payloads are flattened in JSON, so a Brown-Conrady camera serializes as `{"type": "brown_conrady5", "k1": ..., "k2": ..., ...}`.

The enums are `#[non_exhaustive]`: new models arrive in non-breaking releases, so a `match` on one needs a wildcard arm. Code that should work for every model reads the values instead, in the order the model's kind names them:

```rust,no_run
use vision_calibration::core::{CameraParams, DistortionKind, DistortionParams};
# fn main() -> anyhow::Result<()> {
# let camera: CameraParams = unimplemented!("a calibrated camera");
# let new_values: Vec<f64> = unimplemented!("coefficients");
# let values: Vec<f64> = unimplemented!("eight coefficients");

let d = &camera.distortion;
for (name, value) in d.kind().param_names().iter().zip(d.values()) {
    println!("{name} = {value}");
}
let adjusted = d.with_values(&new_values)?;                          // same model, new coefficients
let fresh = DistortionParams::from_values(DistortionKind::Rational8, &values)?;
# Ok(())
# }
```

`ProjectionParams` and `SensorParams` have the same `kind()`, `values()` and `from_values()`, and `DistortionKind::ALL` (likewise for projections and sensors) lists the supported models.

## Building a Camera from Parameters

The `build()` method constructs a concrete `CameraModel` from serialized parameters. It returns an error if a `SensorParams::Homography` matrix is not invertible (reachable with hand-edited or corrupted files):

```rust,no_run
use vision_calibration::core::CameraParams;
# fn main() -> anyhow::Result<()> {
# let params: CameraParams = unimplemented!("a calibrated camera");

let camera = params.build()?;
# Ok(())
# }
```

This is used internally by the session framework to reconstruct cameras from JSON-checkpointed state.

### In Python

`vc.CameraModel` is the built model, made from a result's camera (a `vc.CameraParams`: intrinsics plus `projection`, `distortion` and `sensor`) or a `CameraParams` payload, with any model in each slot. Its methods are vectorized over numpy arrays and release the GIL for large ones:

```python
import numpy as np
import vision_calibration as vc

cam = vc.CameraModel(result.camera)
pixels = cam.project(points_cam)                # (N, 3) camera-frame points -> (N, 2)
origins, directions = cam.unproject(pixels)     # (N, 3) rays; pinhole directions have z = 1
ideal = cam.undistort(pixels)                   # (N, 2) in a distortion-free pinhole image, same K
```

`undistort` removes the distortion and the sensor tilt, so the output is where each pixel lands in an ideal pinhole image with the same intrinsics. A point behind the camera projects to NaN.

## Reading the Result

The planar-intrinsics export holds the calibrated camera in its `camera` field and the per-view target poses in `cam_se3_target`:

```rust,no_run
use vision_calibration::planar_intrinsics::PlanarIntrinsicsExport;
# fn main() -> anyhow::Result<()> {
# let export: PlanarIntrinsicsExport = unimplemented!("a calibration's export");

export.camera.intrinsics        // FxFyCxCy<f64>
# ;
export.camera.distortion        // DistortionParams: match on the model
# ;
export.camera.build()?          // CameraModel, ready to project
# ;
# Ok(())
# }
```

## Use in Session Framework

`CameraParams` appears throughout the pipeline:

- **Export records** store calibrated parameters as `CameraParams`
- **Session JSON** serializes intermediate and final camera parameters

This provides a stable, version-safe serialization format decoupled from the generic type system.
