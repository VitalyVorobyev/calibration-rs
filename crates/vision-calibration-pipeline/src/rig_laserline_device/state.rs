//! Intermediate state for rig laserline calibration.

use serde::{Deserialize, Serialize};
use vision_calibration_core::LaserPlane;

/// Intermediate state for rig laserline calibration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct RigLaserlineDeviceState {
    /// Per-camera initial plane estimates in camera frame.
    pub initial_planes_cam: Option<Vec<LaserPlane>>,
}
