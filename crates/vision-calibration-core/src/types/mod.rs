//! Common types shared across the calibration workspace.
//!
//! This module provides canonical data structures for observations and
//! results used throughout the calibration pipeline.

mod blur_shift;
mod calibrated_rig;
mod handeye;
mod image_manifest;
mod laser_plane;
mod observation;
mod residual;
mod target_cover;
mod uncertainty;

pub use blur_shift::BlurShift;
#[doc(hidden)]
pub use blur_shift::{
    BlurSpread, MIN_BLUR_SPREAD, blur_shifted_residual, blur_shifted_view, blur_sigmas,
};
pub use calibrated_rig::*;
pub use handeye::*;
pub use image_manifest::*;
pub use laser_plane::*;
pub use observation::*;
pub use residual::*;
pub use target_cover::TargetCover;
#[doc(hidden)]
pub use target_cover::{
    cover_exit_point, cover_laser_entry_point, cover_refract_to_pattern, cover_top_surface_z,
};
pub use uncertainty::*;
