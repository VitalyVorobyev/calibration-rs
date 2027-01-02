//! Every built-in factor kind × camera model × chain, and parameter values to
//! evaluate them at, for the tests of this module.

use crate::ir::{DistortionKind, LaserSurface, SensorKind};
use std::collections::HashMap;

use nalgebra::{DVector, UnitQuaternion, Vector3};

use crate::ir::{
    CameraModelSpec, FactorKind, FixedMask, HandeyeMode, LaserChain, ProblemIR, ReprojChain,
    ReprojSqrtInfo, ResidualBlock, RobustLoss, SheetBend, SheetFan,
};

const MODELS: [CameraModelSpec; 10] = [
    CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity),
    CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
    CameraModelSpec::pinhole(DistortionKind::Rational8, SensorKind::Identity),
    CameraModelSpec::pinhole(DistortionKind::ThinPrism9, SensorKind::Identity),
    CameraModelSpec::pinhole(DistortionKind::Division1, SensorKind::Identity),
    CameraModelSpec::pinhole(DistortionKind::None, crate::ir::SensorKind::Scheimpflug),
    CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug),
    CameraModelSpec::pinhole(DistortionKind::Rational8, SensorKind::Scheimpflug),
    CameraModelSpec::pinhole(DistortionKind::ThinPrism9, SensorKind::Scheimpflug),
    CameraModelSpec::pinhole(DistortionKind::Division1, SensorKind::Scheimpflug),
];

/// An SE3 block `[qx, qy, qz, qw, tx, ty, tz]` from a rotation vector and a
/// translation (a unit quaternion, so nothing renormalizes it).
fn se3(rotvec: [f64; 3], t: [f64; 3]) -> DVector<f64> {
    let q = UnitQuaternion::from_scaled_axis(Vector3::from(rotvec));
    DVector::from_row_slice(&[q.i, q.j, q.k, q.w, t[0], t[1], t[2]])
}

/// Fixture values for a slot, chosen so every chain puts the target point in
/// front of the camera.
pub(super) fn fixture(role: &str, dim: usize) -> DVector<f64> {
    match (role, dim) {
        ("intrinsics", 4) => DVector::from_row_slice(&[812.3, 798.7, 645.2, 357.9]),
        ("distortion", 1) => DVector::from_row_slice(&[-0.21]),
        ("distortion", 5) => DVector::from_row_slice(&[-0.11, 0.07, 0.012, 0.0015, -0.0023]),
        ("distortion", 8) => {
            DVector::from_row_slice(&[-0.11, 0.07, 0.012, 0.004, -0.002, 0.001, 0.0015, -0.0023])
        }
        ("distortion", 9) => DVector::from_row_slice(&[
            -0.11, 0.07, 0.012, 0.0015, -0.0023, 0.0007, -0.0004, 0.0003, 0.0002,
        ]),
        ("sensor", 2) => DVector::from_row_slice(&[0.021, -0.013]),
        ("cam_se3_target" | "pose" | "rig_se3_target", 7) => {
            se3([0.10, -0.04, 0.08], [0.04, 0.02, 0.92])
        }
        ("extrinsics" | "cam_se3_rig" | "rig_se3_cam", 7) => {
            se3([0.04, 0.07, -0.02], [0.08, -0.03, 0.05])
        }
        ("handeye", 7) => se3([-0.06, 0.04, 0.02], [0.03, -0.02, 0.10]),
        ("target" | "target_ref", 7) => se3([0.08, 0.10, -0.04], [0.10, 0.05, 0.85]),
        ("robot_delta", 6) => {
            DVector::from_row_slice(&[0.0012, -0.0021, 0.0033, 0.0006, -0.0011, 0.0024])
        }
        ("plane_normal", 3) => {
            let n = Vector3::new(0.09, 0.17, 1.0).normalize();
            DVector::from_row_slice(&[n.x, n.y, n.z])
        }
        ("plane_distance", 1) => DVector::from_row_slice(&[-0.33]),
        ("cover_thickness", 1) => DVector::from_row_slice(&[0.0015]),
        ("laser_bend", 1) => DVector::from_row_slice(&[0.012]),
        ("laser_shape", 4) => DVector::from_row_slice(&[1.1e-3, -0.6e-3, 0.4e-3, 0.9e-3]),
        other => panic!("no fixture for {other:?}"),
    }
}

/// A one-residual IR for `factor` plus its initial values.
pub(super) fn one_residual_ir(factor: FactorKind) -> (ProblemIR, HashMap<String, DVector<f64>>) {
    let mut ir = ProblemIR::new();
    let mut initial = HashMap::new();
    let params = factor
        .param_layout()
        .iter()
        .enumerate()
        .map(|(i, slot)| {
            let name = format!("{}_{i}", slot.role);
            initial.insert(name.clone(), fixture(slot.role, slot.dim));
            ir.add_param_block(name, slot.dim, slot.manifold, FixedMask::all_free(), None)
        })
        .collect();
    ir.add_residual_block(ResidualBlock {
        params,
        loss: RobustLoss::None,
        residual_dim: factor.residual_dim(),
        factor,
    });
    (ir, initial)
}

/// Every factor kind × camera model × chain.
pub(super) fn all_factors() -> Vec<FactorKind> {
    let robot = [0.024, 0.011, 0.032, 0.999_15, 0.08, -0.04, 0.06];
    let norm = (robot[..4].iter().map(|v| v * v).sum::<f64>()).sqrt();
    let robot = [
        robot[0] / norm,
        robot[1] / norm,
        robot[2] / norm,
        robot[3] / norm,
        robot[4],
        robot[5],
        robot[6],
    ];
    let mut out = vec![FactorKind::Se3TangentPrior {
        sqrt_info: [1.0, 2.0, 0.5, 3.0, 1.5, 0.7],
        residual_sigma: 1.0,
    }];
    for model in MODELS {
        for chain in [
            ReprojChain::SinglePose,
            ReprojChain::TwoSe3,
            ReprojChain::Handeye {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeToHand,
            },
            ReprojChain::HandeyeRobotDelta {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeInHand,
            },
        ] {
            for sqrt_info in [
                ReprojSqrtInfo::Isotropic { scale: 1.7 },
                ReprojSqrtInfo::Whitened {
                    upper: [1.3, -0.4, 0.9],
                },
            ] {
                out.push(FactorKind::ReprojPoint {
                    model,
                    chain,
                    pw: [0.113, -0.072, 0.004],
                    uv: [684.2, 341.7],
                    sqrt_info,
                    cover: None,
                    blur: None,
                });
            }
        }
        for chain in [
            LaserChain::SinglePose,
            LaserChain::Rig,
            LaserChain::RigHandeye {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeInHand,
            },
            LaserChain::RigHandeyeRobotDelta {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeToHand,
            },
        ] {
            let (laser_pixel, w) = ([702.0, 391.0], 1.3);
            out.push(FactorKind::LaserPointToPlane {
                model,
                chain,
                laser_pixel,
                w,
                surface: LaserSurface::Target,
                bend: None,
            });
            out.push(FactorKind::LaserLineDistance {
                model,
                chain,
                laser_pixel,
                w,
                surface: LaserSurface::Target,
                bend: None,
            });
        }
    }
    out
}

/// Every laser factor on a cover, with the line on its top surface and on
/// the pattern under it.
pub(super) fn covered_laser_factors() -> Vec<FactorKind> {
    let robot = [0.0, 0.0, 0.0, 1.0, 0.08, -0.04, 0.06];
    let mut out = Vec::new();
    for model in MODELS {
        for chain in [
            LaserChain::SinglePose,
            LaserChain::Rig,
            LaserChain::RigHandeye {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeToHand,
            },
            LaserChain::RigHandeyeRobotDelta {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeInHand,
            },
        ] {
            for surface in [
                LaserSurface::CoverTop,
                LaserSurface::CoverPattern {
                    refractive_index: 1.5,
                    apex: [0.04, -0.02, 0.01],
                },
            ] {
                let (laser_pixel, w) = ([702.0, 391.0], 1.3);
                out.push(FactorKind::LaserPointToPlane {
                    model,
                    chain,
                    laser_pixel,
                    w,
                    surface,
                    bend: None,
                });
                out.push(FactorKind::LaserLineDistance {
                    model,
                    chain,
                    laser_pixel,
                    w,
                    surface,
                    bend: None,
                });
            }
        }
    }
    out
}

/// Every laser factor of a bent sheet: the single-pose ones, with the line
/// on the target, on its cover's top surface and on the pattern under it,
/// each with the bend alone, with a shape over a fan around the pixel's point
/// and with one over a fan that ends before it.
pub(super) fn bent_laser_factors() -> Vec<FactorKind> {
    let sheet = SheetBend {
        apex: [0.04, -0.02, 0.01],
        gradient: [0.6, 0.5, 0.0],
        shape: None,
    };
    let shaped = |half_angle_rad: f64| SheetBend {
        shape: Some(SheetFan {
            middle: [0.8, 0.6, 0.0],
            half_angle_rad,
        }),
        ..sheet
    };
    let sheets = [sheet, shaped(3.1), shaped(1e-3)];
    all_factors()
        .into_iter()
        .chain(covered_laser_factors())
        .flat_map(|factor| {
            sheets.into_iter().filter_map(move |sheet| {
                let mut factor = factor.clone();
                match &mut factor {
                    FactorKind::LaserPointToPlane {
                        chain: LaserChain::SinglePose,
                        bend,
                        ..
                    }
                    | FactorKind::LaserLineDistance {
                        chain: LaserChain::SinglePose,
                        bend,
                        ..
                    } => {
                        *bend = Some(sheet);
                        Some(factor)
                    }
                    _ => None,
                }
            })
        })
        .collect()
}
