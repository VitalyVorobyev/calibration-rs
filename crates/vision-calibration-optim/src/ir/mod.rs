//! Backend-independent intermediate representation of optimization problems.

mod custom;
mod types;

#[cfg(not(target_family = "wasm"))]
pub(crate) use custom::{CUSTOM_LANES, CustomDual};
pub(crate) use custom::{CustomFactor, CustomNoise, CustomResidual};

pub(crate) use types::{
    BlurCoupling, Bound, CoverRefraction, FactorKind, LaserChain, LaserSurface, ManifoldKind,
    ProblemIR, ReprojChain, ReprojSqrtInfo, ResidualBlock, SheetBend, SheetFan,
};
pub use types::{CameraModelSpec, DistortionKind, FixedMask, HandeyeMode, RobustLoss, SensorKind};

pub(crate) use types::{CameraSpecLayout, ParamBlock, ParamId};
