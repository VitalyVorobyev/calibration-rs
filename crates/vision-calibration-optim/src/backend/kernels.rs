//! The residual of each built-in IR factor, generic over the scalar type:
//! the one kernel set both backends evaluate.
//!
//! Factors over the same parameter blocks and chain share a [`Frame`]: the
//! camera and the composed pose, evaluated once. The default backend
//! evaluates a run of factors in one frame; factrs adapts [`Kernel`], one
//! factor in a frame of its own, at its static-size dual after unpacking its
//! fused variables into the IR's parameter blocks. A new built-in factor adds
//! its arms to [`cam_se3_target`], [`Frame::new`] and [`Frame::eval`] here, its
//! variable layout to the factrs adapter and, if it has work to share, an arm
//! to `share_frame` in the linearizer.

use nalgebra::{DVector, RealField};

use crate::factors::chain::Pose;
use crate::factors::laserline::{LaserFrame, laser_pose};
use crate::factors::reprojection_model::{
    ReprojFrame, reproj_free_point_residual, reproj_pose, reproj_residual,
};
use crate::ir::{CameraModelSpec, FactorKind};

/// A built-in IR factor, ready to evaluate.
///
/// It is never [`FactorKind::Custom`]: a residual defined outside the crate
/// is evaluated through its own object-safe form, not a generic kernel.
#[derive(Debug, Clone)]
pub(super) struct Kernel(FactorKind);

impl Kernel {
    /// The kernel of `factor`; `None` for a custom residual.
    pub(super) fn new(factor: &FactorKind) -> Option<Self> {
        (!matches!(factor, FactorKind::Custom(_))).then(|| Self(factor.clone()))
    }

    /// The factor this kernel evaluates.
    pub(super) fn factor(&self) -> &FactorKind {
        &self.0
    }

    /// The camera at the head of the parameter blocks; `None` for a factor
    /// without one.
    pub(super) fn camera(&self) -> Option<CameraModelSpec> {
        match &self.0 {
            FactorKind::ReprojPoint { model, .. }
            | FactorKind::ReprojFreePoint { model, .. }
            | FactorKind::LaserPointToPlane { model, .. }
            | FactorKind::LaserLineDistance { model, .. } => Some(*model),
            FactorKind::Se3TangentPrior { .. } => None,
            FactorKind::Custom(_) => unreachable!("Kernel::new rejects custom residuals"),
        }
    }

    /// The residual vector at `params`, the factor's parameter blocks in
    /// slot order ([`FactorKind::param_layout`]).
    #[inline]
    pub(super) fn eval<T: RealField>(&self, params: &[DVector<T>]) -> DVector<T> {
        let mut residual = Vec::with_capacity(self.0.residual_dim());
        if let FactorKind::ReprojPoint {
            model,
            chain,
            pw,
            uv,
            sqrt_info,
            cover: None,
            blur,
        } = &self.0
        {
            // For one point a frame costs more than it saves.
            let sigma = blur.map(|b| b.sigma_px);
            let r = reproj_residual(*model, chain, params, *pw, *uv, sqrt_info, sigma);
            residual.extend(r.data.0.into_iter().flatten());
        } else {
            let pose = cam_se3_target(&self.0, params);
            Frame::new(&self.0, params, pose).eval(&self.0, &mut residual);
        }
        DVector::from_vec(residual)
    }
}

/// The pose `cam_se3_target` that the chain of `factor` composes at its
/// parameter blocks: all that a [`Frame`] takes from them. `None` for a factor
/// that has nothing to share in one.
#[inline]
pub(super) fn cam_se3_target<T: RealField>(
    factor: &FactorKind,
    params: &[DVector<T>],
) -> Option<Pose<T>> {
    match factor {
        FactorKind::ReprojPoint {
            model,
            chain,
            cover,
            blur,
            ..
        } => {
            let (covered, blurred) = (cover.is_some(), blur.is_some());
            Some(reproj_pose(*model, chain, covered, blurred, params))
        }
        FactorKind::LaserPointToPlane { model, chain, .. }
        | FactorKind::LaserLineDistance { model, chain, .. } => {
            Some(laser_pose(*model, chain, params))
        }
        FactorKind::ReprojFreePoint { .. }
        | FactorKind::Se3TangentPrior { .. }
        | FactorKind::Custom(_) => None,
    }
}

/// What built-in factors that read the same parameter blocks through the
/// same model and chain share, evaluated once at those blocks: a camera and
/// the pose its chain composes. Each factor's own data (its point, pixel and
/// weight) then costs only its own arithmetic.
pub(super) enum Frame<'a, T: RealField> {
    Reproj(ReprojFrame<'a, T>),
    Laser(LaserFrame<'a, T>),
    /// Nothing to share.
    Blocks(&'a [DVector<T>]),
}

impl<'a, T: RealField> Frame<'a, T> {
    /// The frame of `factor`, a built-in one, at its parameter blocks and at
    /// `pose`, its [`cam_se3_target`]: the chain's blocks themselves are not
    /// read again.
    #[inline]
    pub(super) fn new(
        factor: &FactorKind,
        params: &'a [DVector<T>],
        pose: Option<Pose<T>>,
    ) -> Self {
        match (factor, pose) {
            (
                FactorKind::ReprojPoint {
                    model, cover, blur, ..
                },
                Some(pose),
            ) => {
                let index = cover.map(|c| c.refractive_index);
                let blurred = blur.is_some();
                Self::Reproj(ReprojFrame::new(*model, index, blurred, params, pose))
            }
            (
                FactorKind::LaserPointToPlane {
                    model,
                    chain,
                    surface,
                    bend,
                    ..
                }
                | FactorKind::LaserLineDistance {
                    model,
                    chain,
                    surface,
                    bend,
                    ..
                },
                Some(pose),
            ) => {
                let bend = bend.as_ref();
                let frame = LaserFrame::at_pose(*model, chain, params, surface, bend, pose);
                Self::Laser(frame)
            }
            (FactorKind::Custom(_), _) => unreachable!("a custom residual has no kernel"),
            _ => Self::Blocks(params),
        }
    }

    /// Append the residual of `factor`, whose frame this is, to `residual`.
    #[inline]
    pub(super) fn eval(&self, factor: &FactorKind, residual: &mut Vec<T>) {
        match (self, factor) {
            (
                Self::Reproj(frame),
                FactorKind::ReprojPoint {
                    pw,
                    uv,
                    sqrt_info,
                    blur,
                    ..
                },
            ) => {
                let r = frame.residual(*pw, *uv, sqrt_info, blur.map(|b| b.sigma_px));
                residual.extend(r.data.0.into_iter().flatten());
            }
            (Self::Laser(frame), FactorKind::LaserPointToPlane { laser_pixel, w, .. }) => {
                let [[r]] = frame.point_to_plane(*laser_pixel, *w).data.0;
                residual.push(r);
            }
            (Self::Laser(frame), FactorKind::LaserLineDistance { laser_pixel, w, .. }) => {
                let [[r]] = frame.line_distance(*laser_pixel, *w).data.0;
                residual.push(r);
            }
            (
                Self::Blocks(params),
                FactorKind::ReprojFreePoint {
                    model,
                    chain,
                    uv,
                    sqrt_info,
                },
            ) => {
                let r = reproj_free_point_residual(*model, chain, params, *uv, sqrt_info);
                residual.extend(r.data.0.into_iter().flatten());
            }
            (Self::Blocks(params), FactorKind::Se3TangentPrior { sqrt_info, .. }) => {
                debug_assert_eq!(params.len(), 1, "expected [robot_delta] parameter blocks");
                residual.extend(
                    sqrt_info
                        .iter()
                        .zip(params[0].iter())
                        .map(|(&l, v)| v.clone() * T::from_f64(l).unwrap()),
                );
            }
            _ => unreachable!("a factor is evaluated in its own frame"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        DistortionKind, HandeyeMode, LaserChain, LaserSurface, ReprojChain, ReprojSqrtInfo,
        SensorKind,
    };

    fn values_for_role(role: &str) -> DVector<f64> {
        match role {
            "intrinsics" => DVector::from_row_slice(&[812.3, 798.7, 645.2, 357.9]),
            "distortion" => DVector::from_row_slice(&[-0.11, 0.07, 0.012, 0.0015, -0.0023]),
            "sensor" => DVector::from_row_slice(&[0.021, -0.013]),
            "cam_se3_target" | "pose" => {
                DVector::from_row_slice(&[0.051, -0.022, 0.041, 0.997_55, 0.41, 0.21, 0.92])
            }
            "extrinsics" | "cam_se3_rig" | "rig_se3_cam" => {
                DVector::from_row_slice(&[0.021, 0.034, -0.012, 0.999_03, 0.12, -0.05, 0.83])
            }
            "handeye" => {
                DVector::from_row_slice(&[-0.031, 0.018, 0.009, 0.999_24, 0.08, -0.04, 1.12])
            }
            "target" | "target_ref" => {
                DVector::from_row_slice(&[0.04, 0.05, -0.02, 0.997_7, 0.3, 0.4, 0.7])
            }
            "robot_delta" => {
                DVector::from_row_slice(&[0.0012, -0.0021, 0.0033, 0.0006, -0.0011, 0.0024])
            }
            "plane_normal" => {
                let n = nalgebra::Vector3::new(0.09, 0.17, 1.0).normalize();
                DVector::from_row_slice(&[n.x, n.y, n.z])
            }
            "plane_distance" => DVector::from_row_slice(&[-0.33]),
            other => panic!("no fixture value for role {other}"),
        }
    }

    /// Golden-value pins, to rounding, for every camera-model combo and chain
    /// through the kernels. The expected values were captured from the enumerated factor
    /// kernels before their removal (bit-identical to the descriptor kernels
    /// on every production path; the no-distortion case differs from the old
    /// z+1e-9 guard by <1e-5 px and was re-captured from the unified kernel).
    #[test]
    fn descriptor_factors_match_golden_values() {
        let pw = [0.113, -0.072, 0.004];
        let uv = [684.2, 341.7];
        let w = 1.7;
        let laser_pixel = [702.0, 391.0];
        let robot_se3 = [0.024, 0.011, 0.032, 0.999_15, 0.51, -0.22, 0.78];
        let mode = HandeyeMode::EyeToHand;

        let p4 = CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity);
        let d5 = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity);
        let d5s2 = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug);

        let reproj = |model, chain| FactorKind::ReprojPoint {
            model,
            chain,
            pw,
            uv,
            sqrt_info: ReprojSqrtInfo::IDENTITY.weighted(w),
            cover: None,
            blur: None,
        };
        let he = ReprojChain::Handeye {
            base_se3_gripper: robot_se3,
            mode,
        };
        let hed = ReprojChain::HandeyeRobotDelta {
            base_se3_gripper: robot_se3,
            mode,
        };
        let laser_he = LaserChain::RigHandeye {
            base_se3_gripper: robot_se3,
            mode,
        };
        let laser_hed = LaserChain::RigHandeyeRobotDelta {
            base_se3_gripper: robot_se3,
            mode,
        };
        let p2p = |chain| FactorKind::LaserPointToPlane {
            model: d5s2,
            chain,
            laser_pixel,
            w,
            surface: LaserSurface::Target,
            bend: None,
        };
        let line = |chain| FactorKind::LaserLineDistance {
            model: d5s2,
            chain,
            laser_pixel,
            w,
            surface: LaserSurface::Target,
            bend: None,
        };

        let cases: Vec<(FactorKind, Vec<f64>)> = vec![
            (
                reproj(p4, ReprojChain::SinglePose),
                vec![-555.9931118393514, -187.33549025211838],
            ),
            (
                reproj(d5, ReprojChain::SinglePose),
                vec![-535.8459867248937, -182.60588526685396],
            ),
            (
                reproj(d5s2, ReprojChain::SinglePose),
                vec![-542.0979548239526, -184.50807626154352],
            ),
            (
                reproj(d5, ReprojChain::TwoSe3),
                vec![-267220.3026198549, -139976.51715243037],
            ),
            (
                reproj(d5s2, ReprojChain::TwoSe3),
                vec![-2.6721222127527805e17, -1.4001530498032622e17],
            ),
            (
                reproj(d5, he),
                vec![-416.00573485171145, -198.5803973626507],
            ),
            (
                reproj(d5s2, he),
                vec![-420.4333338843965, -200.4142770137691],
            ),
            (
                reproj(d5, hed),
                vec![-414.0226723312016, -197.9186695815422],
            ),
            (
                reproj(d5s2, hed),
                vec![-418.41360965271605, -199.73884917208755],
            ),
            (p2p(LaserChain::SinglePose), vec![0.721897348979456]),
            (line(LaserChain::SinglePose), vec![-2841.74611718797]),
            (p2p(laser_he), vec![1.9389626687488233]),
            (line(laser_he), vec![-4657.542541258954]),
            (p2p(laser_hed), vec![1.9416558566988162]),
            (line(laser_hed), vec![-4651.171929495054]),
        ];

        for (factor, expected) in cases {
            let params: Vec<_> = factor
                .param_layout()
                .iter()
                .map(|slot| values_for_role(slot.role))
                .collect();
            let r = Kernel::new(&factor)
                .expect("a built-in factor")
                .eval(&params);
            assert_eq!(r.len(), expected.len());
            for (value, expected) in r.iter().zip(&expected) {
                assert!(
                    (value - expected).abs() <= 1e-13 * expected.abs(),
                    "golden residual mismatch for {factor:?}: {value} {expected}"
                );
            }
        }
    }
}
