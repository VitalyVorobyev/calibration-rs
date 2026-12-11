//! Intermediate state for single-camera hand-eye calibration.
//!
//! This module defines `SingleCamHandeyeState`, which holds intermediate results
//! computed during the calibration pipeline.

use serde::{Deserialize, Serialize};
use vision_calibration_core::{CameraParams, Iso3};

use super::problem::SingleCamHandeyeSolution;

/// Intermediate state for single-camera hand-eye calibration.
///
/// Stores by-products of the calibration pipeline including:
/// - Initial intrinsics from linear estimation
/// - Optimized camera parameters
/// - Hand-eye initialization
/// - Optimization metrics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct SingleCamHandeyeState {
    // ─────────────────────────────────────────────────────────────────────────
    // From intrinsics initialization
    // ─────────────────────────────────────────────────────────────────────────
    /// Initial camera estimate, in the configured model.
    pub initial_camera: Option<CameraParams>,

    /// Initial target poses (cam_se3_target) per view from PnP.
    pub initial_cam_se3_target: Option<Vec<Iso3>>,

    /// Whether the initial tilt of a Scheimpflug camera was a seed. When
    /// `true`, the intrinsics optimization starts the tilted solve from that
    /// tilt instead of running the staged tilt multi-start. Absent from the
    /// session JSON when `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub initial_sensor_manual: bool,

    // ─────────────────────────────────────────────────────────────────────────
    // From intrinsics optimization
    // ─────────────────────────────────────────────────────────────────────────
    /// Optimized camera, in the configured model.
    pub optimized_camera: Option<CameraParams>,

    /// Optimized target poses (cam_se3_target) per view.
    pub optimized_cam_se3_target: Option<Vec<Iso3>>,

    /// Mean reprojection error after intrinsics optimization.
    pub intrinsics_reproj_error: Option<f64>,

    // ─────────────────────────────────────────────────────────────────────────
    // From hand-eye initialization
    // ─────────────────────────────────────────────────────────────────────────
    /// Initial hand-eye and target pose of the configured mode.
    pub initial_handeye: Option<SingleCamHandeyeSolution>,

    // ─────────────────────────────────────────────────────────────────────────
    // From hand-eye optimization (metrics only; result in output)
    // ─────────────────────────────────────────────────────────────────────────
    /// Final cost from hand-eye BA.
    pub handeye_final_cost: Option<f64>,

    /// Mean reprojection error after hand-eye BA.
    pub handeye_reproj_error: Option<f64>,
}

impl SingleCamHandeyeState {
    /// Check if intrinsics initialization has been run.
    pub fn has_intrinsics_init(&self) -> bool {
        self.initial_camera.is_some() && self.initial_cam_se3_target.is_some()
    }

    /// Check if intrinsics optimization has been run.
    pub fn has_intrinsics_optimized(&self) -> bool {
        self.optimized_camera.is_some() && self.optimized_cam_se3_target.is_some()
    }

    /// Check if hand-eye initialization has been run.
    #[cfg(test)]
    pub fn has_handeye_init(&self) -> bool {
        self.initial_handeye.is_some()
    }

    /// Check if hand-eye optimization has been run.
    #[cfg(test)]
    pub fn has_handeye_optimized(&self) -> bool {
        self.handeye_final_cost.is_some()
    }

    /// Clear hand-eye results, keeping intrinsics.
    #[cfg(test)]
    pub fn clear_handeye(&mut self) {
        self.initial_handeye = None;
        self.handeye_final_cost = None;
        self.handeye_reproj_error = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::{
        BrownConrady5, FxFyCxCy, make_pinhole_camera, pinhole_camera_params,
    };

    fn camera(k: FxFyCxCy<f64>, d: BrownConrady5<f64>) -> CameraParams {
        pinhole_camera_params(&make_pinhole_camera(k, d))
    }

    #[test]
    fn default_state_not_initialized() {
        let state = SingleCamHandeyeState::default();
        assert!(!state.has_intrinsics_init());
        assert!(!state.has_intrinsics_optimized());
        assert!(!state.has_handeye_init());
        assert!(!state.has_handeye_optimized());
    }

    #[test]
    fn has_intrinsics_init_requires_both() {
        let camera = camera(
            FxFyCxCy {
                fx: 800.0,
                fy: 800.0,
                cx: 320.0,
                cy: 240.0,
            },
            BrownConrady5::default(),
        );

        let state = SingleCamHandeyeState {
            initial_camera: Some(camera.clone()),
            ..Default::default()
        };
        assert!(!state.has_intrinsics_init()); // missing poses

        let state = SingleCamHandeyeState {
            initial_camera: Some(camera),
            initial_cam_se3_target: Some(vec![Iso3::identity()]),
            ..Default::default()
        };
        assert!(state.has_intrinsics_init());
    }

    #[test]
    fn clear_handeye_keeps_intrinsics() {
        let camera = camera(
            FxFyCxCy {
                fx: 800.0,
                fy: 800.0,
                cx: 320.0,
                cy: 240.0,
            },
            BrownConrady5::default(),
        );

        let mut state = SingleCamHandeyeState {
            initial_camera: Some(camera),
            initial_cam_se3_target: Some(vec![Iso3::identity()]),
            initial_handeye: Some(SingleCamHandeyeSolution::EyeInHand {
                gripper_se3_cam: Iso3::identity(),
                base_se3_target: Iso3::identity(),
            }),
            handeye_final_cost: Some(0.001),
            ..Default::default()
        };

        state.clear_handeye();

        assert!(state.has_intrinsics_init()); // Kept
        assert!(!state.has_handeye_init()); // Cleared
        assert!(!state.has_handeye_optimized()); // Cleared
    }

    #[test]
    fn json_roundtrip() {
        let state = SingleCamHandeyeState {
            initial_camera: Some(camera(
                FxFyCxCy {
                    fx: 800.0,
                    fy: 780.0,
                    cx: 320.0,
                    cy: 240.0,
                },
                BrownConrady5 {
                    k1: -0.1,
                    k2: 0.05,
                    k3: 0.0,
                    p1: 0.001,
                    p2: -0.001,
                    iters: 8,
                },
            )),
            initial_cam_se3_target: Some(vec![Iso3::identity()]),
            handeye_final_cost: Some(0.001),
            handeye_reproj_error: Some(0.5),
            initial_handeye: Some(SingleCamHandeyeSolution::EyeInHand {
                gripper_se3_cam: Iso3::identity(),
                base_se3_target: Iso3::identity(),
            }),
            ..Default::default()
        };

        let json = serde_json::to_string_pretty(&state).unwrap();
        let restored: SingleCamHandeyeState = serde_json::from_str(&json).unwrap();

        assert!(restored.has_intrinsics_init());
        assert!(restored.has_handeye_optimized());
        assert_eq!(restored.initial_camera.unwrap().intrinsics.fx, 800.0);
    }
}
