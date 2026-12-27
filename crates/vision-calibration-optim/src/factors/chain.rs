//! The chains of poses between a target and a camera: the one place that
//! knows their conventions.
//!
//! A chain is a walk from the target frame to the camera frame, and carries
//! either a pose or a point ([`Carried`]). Every residual with a chain reads
//! its pose blocks through the pose `cam_se3_target` alone, so a frame
//! composes that once for all the points or pixels of a view, and the
//! linearizer can differentiate them by its six coordinates instead of by
//! every pose block's. For a single point, carrying the point costs less.

use nalgebra::{DVector, DVectorView, Quaternion, RealField, UnitQuaternion, Vector3};

use crate::factors::reprojection_model::se3_exp;
use crate::ir::{HandeyeMode, LaserChain, ReprojChain};

/// A pose: rotation, then translation.
pub(crate) type Pose<T> = (UnitQuaternion<T>, Vector3<T>);

/// The pose of an SE3 block `[qx, qy, qz, qw, tx, ty, tz]`.
#[inline]
pub(crate) fn se3_from_block<T: RealField>(v: &DVector<T>) -> Pose<T> {
    se3_from_view(v.as_view())
}

/// [`se3_from_block`] of a view.
#[inline]
pub(crate) fn se3_from_view<T: RealField>(v: DVectorView<'_, T>) -> Pose<T> {
    debug_assert!(v.len() == 7, "SE3 block must have 7 params");
    let q = UnitQuaternion::from_quaternion(Quaternion::new(
        v[3].clone(),
        v[0].clone(),
        v[1].clone(),
        v[2].clone(),
    ));
    let t = Vector3::new(v[4].clone(), v[5].clone(), v[6].clone());
    (q, t)
}

/// Lift a measured SE3 `[qx, qy, qz, qw, tx, ty, tz]` into the scalar type.
#[inline]
fn se3_from_f64_array<T: RealField>(a: &[f64; 7]) -> Pose<T> {
    let [qx, qy, qz, qw, tx, ty, tz] = a.map(|v| T::from_f64(v).unwrap());
    let q = UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz));
    (q, Vector3::new(tx, ty, tz))
}

/// What a chain carries from frame to frame.
trait Carried<T: RealField> {
    /// `pose · self`.
    fn by(&self, pose: &Pose<T>) -> Self;
    /// `pose⁻¹ · self`.
    fn by_inverse(&self, pose: &Pose<T>) -> Self;
}

impl<T: RealField> Carried<T> for Pose<T> {
    #[inline]
    fn by(&self, (q, t): &Pose<T>) -> Self {
        (q * &self.0, q.transform_vector(&self.1) + t)
    }

    #[inline]
    fn by_inverse(&self, (q, t): &Pose<T>) -> Self {
        (
            q.inverse() * &self.0,
            q.inverse_transform_vector(&(&self.1 - t)),
        )
    }
}

impl<T: RealField> Carried<T> for Vector3<T> {
    #[inline]
    fn by(&self, (q, t): &Pose<T>) -> Self {
        q.transform_vector(self) + t
    }

    #[inline]
    fn by_inverse(&self, (q, t): &Pose<T>) -> Self {
        q.inverse_transform_vector(&(self - t))
    }
}

/// The hand-eye chain, for the corners and for the laser alike: `start` of
/// the target's pose, carried on to the camera frame.
///
/// - `blocks`: the SE3 blocks `[rig_se3_cam, handeye, target_ref, ..]`, with
///   `handeye` = `gripper_se3_rig` and `target_ref` = `base_se3_target` for a
///   camera in hand, `rig_se3_base` and `gripper_se3_target` for a camera
///   that looks at the hand.
/// - `base_se3_gripper`: the view's robot pose.
/// - `robot_delta`: its correction, an se(3) tangent `δ` in the gripper
///   frame: the robot pose is `base_se3_gripper · exp(δ)`.
#[inline]
fn handeye<T: RealField, C: Carried<T>>(
    blocks: &[DVector<T>],
    base_se3_gripper: &[f64; 7],
    robot_delta: Option<&DVector<T>>,
    mode: HandeyeMode,
    start: impl FnOnce(Pose<T>) -> C,
) -> C {
    let [rig_se3_cam, handeye, target] = [0, 1, 2].map(|i| se3_from_block(&blocks[i]));
    let mut robot = se3_from_f64_array(base_se3_gripper);
    if let Some(delta) = robot_delta {
        robot = se3_exp(delta.as_view()).by(&robot);
    }
    let in_rig = match mode {
        // target -> robot base -> gripper -> rig
        HandeyeMode::EyeInHand => start(target).by_inverse(&robot).by_inverse(&handeye),
        // target -> gripper -> robot base -> rig
        HandeyeMode::EyeToHand => start(target).by(&robot).by(&handeye),
    };
    in_rig.by_inverse(&rig_se3_cam)
}

/// The reprojection chain of `blocks`: `start` of the target's pose in the
/// first frame, carried on to the camera frame.
#[inline]
fn reproj_chain<T: RealField, C: Carried<T>>(
    chain: &ReprojChain,
    blocks: &[DVector<T>],
    start: impl FnOnce(Pose<T>) -> C,
) -> C {
    let expect = |n: usize| debug_assert_eq!(blocks.len(), n, "blocks of {chain:?}");
    match chain {
        ReprojChain::SinglePose => {
            expect(1);
            start(se3_from_block(&blocks[0]))
        }
        // [rig_se3_cam, rig_se3_target]
        ReprojChain::TwoSe3 => {
            expect(2);
            start(se3_from_block(&blocks[1])).by_inverse(&se3_from_block(&blocks[0]))
        }
        // [cam_se3_rig, rig_se3_target]
        ReprojChain::Rig => {
            expect(2);
            start(se3_from_block(&blocks[1])).by(&se3_from_block(&blocks[0]))
        }
        ReprojChain::Handeye {
            base_se3_gripper,
            mode,
        } => {
            expect(3);
            handeye(blocks, base_se3_gripper, None, *mode, start)
        }
        ReprojChain::HandeyeRobotDelta {
            base_se3_gripper,
            mode,
        } => {
            expect(4);
            handeye(blocks, base_se3_gripper, Some(&blocks[3]), *mode, start)
        }
    }
}

/// `cam_se3_target` of a reprojection chain at its blocks.
#[inline]
pub(crate) fn reproj_chain_pose<T: RealField>(
    chain: &ReprojChain,
    blocks: &[DVector<T>],
) -> Pose<T> {
    reproj_chain(chain, blocks, |pose| pose)
}

/// The target point `point` in the camera frame of a reprojection chain.
#[inline]
pub(crate) fn reproj_chain_point<T: RealField>(
    chain: &ReprojChain,
    blocks: &[DVector<T>],
    point: &Vector3<T>,
) -> Vector3<T> {
    reproj_chain(chain, blocks, |pose| point.by(&pose))
}

/// `cam_se3_target` of a laser chain at its blocks, the laser plane's two
/// ([`laser_plane_slots`]) among them.
#[inline]
pub(crate) fn laser_chain_pose<T: RealField>(chain: &LaserChain, blocks: &[DVector<T>]) -> Pose<T> {
    match chain {
        LaserChain::SinglePose => se3_from_block(&blocks[0]),
        // [cam_se3_rig, rig_se3_target, ..]
        LaserChain::Rig => se3_from_block(&blocks[1]).by(&se3_from_block(&blocks[0])),
        LaserChain::RigHandeye {
            base_se3_gripper,
            mode,
        } => handeye(blocks, base_se3_gripper, None, *mode, |pose| pose),
        LaserChain::RigHandeyeRobotDelta {
            base_se3_gripper,
            mode,
        } => handeye(blocks, base_se3_gripper, Some(&blocks[5]), *mode, |pose| {
            pose
        }),
    }
}

/// Where a laser chain's blocks hold the plane's normal and its distance.
#[inline]
pub(crate) fn laser_plane_slots(chain: &LaserChain) -> [usize; 2] {
    match chain {
        LaserChain::SinglePose => [1, 2],
        LaserChain::Rig => [2, 3],
        LaserChain::RigHandeye { .. } | LaserChain::RigHandeyeRobotDelta { .. } => [3, 4],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, Translation3, UnitQuaternion as UQ};

    fn pack(iso: &Isometry3<f64>) -> [f64; 7] {
        let ([i, j, k, w], [x, y, z]): ([f64; 4], [f64; 3]) =
            (iso.rotation.coords.into(), iso.translation.vector.into());
        [i, j, k, w, x, y, z]
    }

    /// Compose ground-truth `cam_se3_target` via the hand-eye chain in each
    /// mode and check that [`handeye`] produces the same transform. This pins
    /// down chain semantics and guards against flipped inverses.
    ///
    /// Conventions (mirror the hand-eye reprojection chains):
    /// - `rig_se3_cam` param ≡ T_rig_from_cam (forward maps cam→rig).
    /// - EyeInHand: `handeye` = T_gripper_from_rig; `target_ref` = T_base_from_target.
    /// - EyeToHand: `handeye` = T_rig_from_base;    `target_ref` = T_gripper_from_target.
    /// - Robot data: `robot_se3` = T_base_from_gripper (as published by the robot).
    #[test]
    fn handeye_matches_the_explicit_chain() {
        use nalgebra::Vector3 as V3;

        let rot_xyz = |rx: f64, ry: f64, rz: f64| -> UQ<f64> {
            UQ::from_axis_angle(&Vector3::x_axis(), rx)
                * UQ::from_axis_angle(&Vector3::y_axis(), ry)
                * UQ::from_axis_angle(&Vector3::z_axis(), rz)
        };

        let t_rig_from_cam: Isometry3<f64> = Isometry3::from_parts(
            Translation3::new(0.10, -0.05, 0.20),
            rot_xyz(0.1, -0.2, 0.3),
        );
        let handeye_iso: Isometry3<f64> = Isometry3::from_parts(
            Translation3::new(-0.02, 0.03, 0.15),
            rot_xyz(-0.05, 0.04, 0.08),
        );
        let target_ref_iso: Isometry3<f64> =
            Isometry3::from_parts(Translation3::new(0.30, 0.20, 0.40), rot_xyz(0.3, 0.0, -0.1));
        let t_base_from_gripper: Isometry3<f64> =
            Isometry3::from_parts(Translation3::new(0.50, 0.10, 0.20), rot_xyz(0.2, 0.2, 0.2));

        let blocks = [t_rig_from_cam, handeye_iso, target_ref_iso]
            .map(|pose| DVector::from_row_slice(&pack(&pose)));
        let robot_arr = pack(&t_base_from_gripper);

        // --- EyeInHand --- T_C_T = T_C_R * T_R_G * T_G_B * T_B_T
        let t_ct_eih: Isometry3<f64> = t_rig_from_cam.inverse()
            * handeye_iso.inverse()
            * t_base_from_gripper.inverse()
            * target_ref_iso;
        let (r, t) = handeye(&blocks, &robot_arr, None, HandeyeMode::EyeInHand, |pose| {
            pose
        });
        for pw in [[0.01, 0.02, 0.0], [-0.03, 0.04, 0.1], [0.0, 0.0, 0.0]] {
            let p = V3::new(pw[0], pw[1], pw[2]);
            let expected = t_ct_eih * nalgebra::Point3::from(p);
            let actual = r.transform_vector(&p) + t;
            assert!(
                (expected.coords - actual).norm() < 1e-12,
                "EyeInHand chain mismatch: expected={:?} actual={:?}",
                expected.coords,
                actual
            );
        }

        // --- EyeToHand --- T_C_T = T_C_R * T_R_B * T_B_G * T_G_T
        let t_ct_eth: Isometry3<f64> =
            t_rig_from_cam.inverse() * handeye_iso * t_base_from_gripper * target_ref_iso;
        let (r2, t2) = handeye(&blocks, &robot_arr, None, HandeyeMode::EyeToHand, |pose| {
            pose
        });
        for pw in [[0.01, 0.02, 0.0], [-0.03, 0.04, 0.1], [0.0, 0.0, 0.0]] {
            let p = V3::new(pw[0], pw[1], pw[2]);
            let expected = t_ct_eth * nalgebra::Point3::from(p);
            let actual = r2.transform_vector(&p) + t2;
            assert!(
                (expected.coords - actual).norm() < 1e-12,
                "EyeToHand chain mismatch: expected={:?} actual={:?}",
                expected.coords,
                actual
            );
        }
    }
}
