//! Common types shared across the calibration workspace.
//!
//! This module provides canonical data structures for observations and
//! results used throughout the calibration pipeline.

mod calibrated_rig;
mod handeye;
mod image_manifest;
mod laser_plane;
mod observation;
mod residual;
mod target_cover;
mod uncertainty;

pub use calibrated_rig::*;
pub use handeye::*;
pub use image_manifest::*;
pub use laser_plane::*;
pub use observation::*;
pub use residual::*;
pub use target_cover::TargetCover;
#[doc(hidden)]
pub use target_cover::cover_exit_point;
pub use uncertainty::*;
