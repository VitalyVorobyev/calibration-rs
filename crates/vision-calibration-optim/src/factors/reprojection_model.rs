//! Backend-independent reprojection residual models.

use crate::factors::camera_blocks::CameraBlocks;
use crate::ir::{CameraModelSpec, HandeyeMode, ReprojChain, ReprojSqrtInfo};
use nalgebra::{
    DVector, DVectorView, Matrix3, Quaternion, RealField, SVector, UnitQuaternion, Vector3,
};
use vision_calibration_core::cover_exit_point;

/// `exp` of an se(3) tangent `[ω, v]`: the rotation `Exp(ω)` and the
/// translation `V(ω) v`.
///
/// Below [`SE3_EXP_SERIES_ANGLE`] the rotation and the `V` coefficients are
/// their Taylor series, which are exact to working precision there and
/// differentiable at zero. The closed forms are not: `UnitQuaternion::
/// from_scaled_axis` returns the identity for a zero vector, so its
/// derivative there is zero, and an optimizer starting from `xi = 0` (every
/// robot-pose correction does) would see no rotation Jacobian.
pub(crate) fn se3_exp<T: RealField>(xi: DVectorView<'_, T>) -> (UnitQuaternion<T>, Vector3<T>) {
    debug_assert!(xi.len() == 6, "se3 tangent must have 6 params");
    let w = Vector3::new(xi[0].clone(), xi[1].clone(), xi[2].clone());
    let v = Vector3::new(xi[3].clone(), xi[4].clone(), xi[5].clone());

    let theta2 = w.norm_squared();
    let series =
        theta2.clone() <= T::from_f64(SE3_EXP_SERIES_ANGLE * SE3_EXP_SERIES_ANGLE).unwrap();

    let w_hat = w.cross_matrix();
    let w_hat2 = w_hat.clone() * w_hat.clone();

    let (b, c, rot) = if series {
        // b = (1 − cos θ)/θ², c = (θ − sin θ)/θ³, q = (cos θ/2, w sin(θ/2)/θ),
        // each to O(θ²); the next terms are below 1e-19 for θ ≤ 1e-4.
        let f = |a: f64, k: f64| T::from_f64(a).unwrap() - theta2.clone() * T::from_f64(k).unwrap();
        let b = f(0.5, 1.0 / 24.0);
        let c = f(1.0 / 6.0, 1.0 / 120.0);
        let q = Quaternion::from_parts(f(1.0, 1.0 / 8.0), w.clone() * f(0.5, 1.0 / 48.0));
        (b, c, UnitQuaternion::new_normalize(q))
    } else {
        let theta = theta2.clone().sqrt();
        let theta3 = theta2.clone() * theta.clone();
        let b = (T::one() - theta.clone().cos()) / theta2;
        let c = (theta.clone() - theta.sin()) / theta3;
        (b, c, UnitQuaternion::from_scaled_axis(w))
    };

    let v_mat = Matrix3::identity() + w_hat * b + w_hat2 * c;
    let t = v_mat * v;
    (rot, t)
}

/// Rotation angle (radians) below which [`se3_exp`] uses its series.
const SE3_EXP_SERIES_ANGLE: f64 = 1e-4;

/// Extract `(rotation, translation)` from an SE3 parameter block
/// `[qx, qy, qz, qw, tx, ty, tz]`.
pub(crate) fn se3_from_block<T: RealField>(v: &DVector<T>) -> (UnitQuaternion<T>, Vector3<T>) {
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
pub(crate) fn se3_from_f64_array<T: RealField>(a: &[f64; 7]) -> (UnitQuaternion<T>, Vector3<T>) {
    let q = UnitQuaternion::from_quaternion(Quaternion::new(
        T::from_f64(a[3]).unwrap(),
        T::from_f64(a[0]).unwrap(),
        T::from_f64(a[1]).unwrap(),
        T::from_f64(a[2]).unwrap(),
    ));
    let t = Vector3::new(
        T::from_f64(a[4]).unwrap(),
        T::from_f64(a[5]).unwrap(),
        T::from_f64(a[6]).unwrap(),
    );
    (q, t)
}

/// Transform a target-frame point into the camera frame through a
/// [`ReprojChain`].
///
/// `blocks` are the chain's parameter blocks in IR order (camera blocks
/// already stripped).
pub(crate) fn reproj_chain_transform<T: RealField>(
    chain: &ReprojChain,
    blocks: &[DVector<T>],
    pw: [f64; 3],
) -> Vector3<T> {
    let pw_t = Vector3::new(
        T::from_f64(pw[0]).unwrap(),
        T::from_f64(pw[1]).unwrap(),
        T::from_f64(pw[2]).unwrap(),
    );
    ChainPoses::new(chain, blocks).transform(&pw_t)
}

/// A pose: rotation, then translation.
type Pose<T> = (UnitQuaternion<T>, Vector3<T>);

/// The poses of a [`ReprojChain`], read once from its parameter blocks: a
/// residual that maps several points through one chain normalizes the
/// quaternions and applies the robot-pose correction once.
enum ChainPoses<T: RealField> {
    /// `cam_se3_target`.
    SinglePose(Pose<T>),
    /// `rig_se3_cam`, `rig_se3_target`.
    TwoSe3 { extr: Pose<T>, pose: Pose<T> },
    /// `cam_se3_rig`, `rig_se3_target`.
    Rig { cam: Pose<T>, rig: Pose<T> },
    /// The hand-eye chain, `robot` with its correction applied.
    Handeye {
        extr: Pose<T>,
        handeye: Pose<T>,
        target: Pose<T>,
        robot: Pose<T>,
        mode: HandeyeMode,
    },
}

impl<T: RealField> ChainPoses<T> {
    fn new(chain: &ReprojChain, blocks: &[DVector<T>]) -> Self {
        match chain {
            ReprojChain::SinglePose => {
                debug_assert!(blocks.len() == 1, "SinglePose chain expects 1 block");
                Self::SinglePose(se3_from_block(&blocks[0]))
            }
            ReprojChain::TwoSe3 => {
                debug_assert!(blocks.len() == 2, "TwoSe3 chain expects 2 blocks");
                Self::TwoSe3 {
                    extr: se3_from_block(&blocks[0]),
                    pose: se3_from_block(&blocks[1]),
                }
            }
            ReprojChain::Rig => {
                debug_assert!(blocks.len() == 2, "Rig chain expects 2 blocks");
                Self::Rig {
                    cam: se3_from_block(&blocks[0]),
                    rig: se3_from_block(&blocks[1]),
                }
            }
            ReprojChain::Handeye {
                base_se3_gripper,
                mode,
            } => {
                debug_assert!(blocks.len() == 3, "Handeye chain expects 3 blocks");
                Self::handeye(blocks, se3_from_f64_array(base_se3_gripper), *mode)
            }
            ReprojChain::HandeyeRobotDelta {
                base_se3_gripper,
                mode,
            } => {
                debug_assert!(
                    blocks.len() == 4,
                    "HandeyeRobotDelta chain expects 4 blocks"
                );
                let (robot_q, robot_t) = se3_from_f64_array::<T>(base_se3_gripper);
                // Gripper-frame correction: T_B_G · exp(δ).
                let (delta_q, delta_t) = se3_exp(blocks[3].as_view());
                let robot_t = robot_q.transform_vector(&delta_t) + robot_t;
                let robot_q = robot_q * delta_q;
                Self::handeye(blocks, (robot_q, robot_t), *mode)
            }
        }
    }

    /// The hand-eye chain of the blocks `[rig_se3_cam, handeye, target, ..]`.
    fn handeye(blocks: &[DVector<T>], robot: Pose<T>, mode: HandeyeMode) -> Self {
        Self::Handeye {
            extr: se3_from_block(&blocks[0]),
            handeye: se3_from_block(&blocks[1]),
            target: se3_from_block(&blocks[2]),
            robot,
            mode,
        }
    }

    /// `pw`, in the target frame, pushed through the chain step by step into
    /// the camera frame.
    fn transform(&self, pw: &Vector3<T>) -> Vector3<T> {
        match self {
            Self::SinglePose(pose) => forward(pose, pw),
            Self::TwoSe3 { extr, pose } => inverse(extr, forward(pose, pw)),
            Self::Rig { cam, rig } => forward(cam, &forward(rig, pw)),
            Self::Handeye {
                extr,
                handeye,
                target,
                robot,
                mode,
            } => match mode {
                // target -> robot_base -> gripper -> rig -> camera
                HandeyeMode::EyeInHand => {
                    let p_base = forward(target, pw);
                    inverse(extr, inverse(handeye, inverse(robot, p_base)))
                }
                // target -> gripper -> robot_base -> rig -> camera
                HandeyeMode::EyeToHand => {
                    let p_gripper = forward(target, pw);
                    inverse(extr, forward(handeye, &forward(robot, &p_gripper)))
                }
            },
        }
    }
}

/// `T p`.
fn forward<T: RealField>((q, t): &Pose<T>, p: &Vector3<T>) -> Vector3<T> {
    q.transform_vector(p) + t.clone()
}

/// `T⁻¹ p`.
fn inverse<T: RealField>((q, t): &Pose<T>, p: Vector3<T>) -> Vector3<T> {
    q.inverse_transform_vector(&(p - t.clone()))
}

/// Reprojection residual of a camera model and pose chain.
///
/// `params` is the full IR-ordered block list: the camera blocks of `model`
/// (`[intrinsics, projection?, distortion?, sensor?]`), the camera's blur
/// shift `[u, v]` when `blur_sigma` is given, then the chain blocks.
///
/// With `blur_sigma = Some(σ)` the prediction is the projection plus
/// `σ·(u, v)`; without it the residual is the plain reprojection, the same
/// arithmetic as before the shift existed.
pub(crate) fn reproj_residual<T: RealField>(
    model: CameraModelSpec,
    chain: &ReprojChain,
    params: &[DVector<T>],
    pw: [f64; 3],
    uv: [f64; 2],
    sqrt_info: &ReprojSqrtInfo,
    blur_sigma: Option<f64>,
) -> SVector<T, 2> {
    let (camera, blocks) = CameraBlocks::split(model, params);
    let (shift, chain_blocks) = split_blur_shift(blocks, blur_sigma);
    let p_camera = reproj_chain_transform(chain, chain_blocks, pw);
    let (u_proj, v_proj) = camera.project(&p_camera);
    let (u_proj, v_proj) = add_blur_shift(u_proj, v_proj, shift);

    let u_meas = T::from_f64(uv[0]).unwrap();
    let v_meas = T::from_f64(uv[1]).unwrap();
    let [r0, r1] = sqrt_info.apply(u_meas - u_proj, v_meas - v_proj);
    SVector::<T, 2>::new(r0, r1)
}

/// A blur-shift block with its feature's blur width, px.
type BlurShiftTerm<'a, T> = Option<(&'a DVector<T>, f64)>;

/// The blur shift block and its feature's width, split off the blocks after
/// the camera's when the factor has one.
fn split_blur_shift<T: RealField>(
    blocks: &[DVector<T>],
    blur_sigma: Option<f64>,
) -> (BlurShiftTerm<'_, T>, &[DVector<T>]) {
    match blur_sigma {
        None => (None, blocks),
        Some(sigma) => {
            let (shift, rest) = blocks
                .split_first()
                .expect("a blur-shifted reprojection has its shift block after the camera");
            (Some((shift, sigma)), rest)
        }
    }
}

/// The projection moved by `σ·(u, v)`; unchanged without a shift.
fn add_blur_shift<T: RealField>(u: T, v: T, shift: BlurShiftTerm<'_, T>) -> (T, T) {
    match shift {
        None => (u, v),
        Some((c, sigma)) => {
            let sigma = T::from_f64(sigma).unwrap();
            (u + c[0].clone() * sigma.clone(), v + c[1].clone() * sigma)
        }
    }
}

/// Reprojection residual of a target point seen through a transparent
/// cover: `params` is the camera blocks of `model`, the blur shift when
/// `blur_sigma` is given, the chain blocks, then the cover's thickness (a
/// 1-D block, metres).
///
/// The camera centre in the target frame comes from the chain at the
/// current parameters, so the refraction is evaluated at the model's own
/// geometry and every pose block reaches the residual through it as well as
/// through the transform. The chain is affine (`p ↦ R p + o`), so it is
/// read once at the origin and the three unit vectors. The blur shift moves
/// the projection of the exit point.
#[allow(clippy::too_many_arguments)] // the factor's data, each one value
pub(crate) fn reproj_covered_residual<T: RealField>(
    model: CameraModelSpec,
    chain: &ReprojChain,
    params: &[DVector<T>],
    pw: [f64; 3],
    uv: [f64; 2],
    sqrt_info: &ReprojSqrtInfo,
    refractive_index: f64,
    blur_sigma: Option<f64>,
) -> SVector<T, 2> {
    let (camera, blocks) = CameraBlocks::split(model, params);
    let (shift, blocks) = split_blur_shift(blocks, blur_sigma);
    let (thickness, chain_blocks) = blocks
        .split_last()
        .expect("a covered reprojection ends with its cover-thickness block");
    let poses = ChainPoses::new(chain, chain_blocks);
    let origin = poses.transform(&Vector3::zeros());
    let column = |i: usize| {
        let mut e = Vector3::zeros();
        e[i] = T::one();
        poses.transform(&e) - origin.clone()
    };
    let rotation = Matrix3::from_columns(&[column(0), column(1), column(2)]);
    let centre = -(rotation.transpose() * origin.clone());
    let pw_t = Vector3::new(
        T::from_f64(pw[0]).unwrap(),
        T::from_f64(pw[1]).unwrap(),
        T::from_f64(pw[2]).unwrap(),
    );
    let exit = cover_exit_point(&pw_t, &centre, thickness[0].clone(), refractive_index);
    let p_camera = rotation * exit + origin;
    let (u_proj, v_proj) = camera.project(&p_camera);
    let (u_proj, v_proj) = add_blur_shift(u_proj, v_proj, shift);
    let u_meas = T::from_f64(uv[0]).unwrap();
    let v_meas = T::from_f64(uv[1]).unwrap();
    let [r0, r1] = sqrt_info.apply(u_meas - u_proj, v_meas - v_proj);
    SVector::<T, 2>::new(r0, r1)
}

/// Reprojection residual of a point that is a parameter block: `params` is
/// the camera blocks of `model`, the chain blocks, then the point
/// `[x, y, z]` in the target frame.
pub(crate) fn reproj_free_point_residual<T: RealField>(
    model: CameraModelSpec,
    chain: &ReprojChain,
    params: &[DVector<T>],
    uv: [f64; 2],
    sqrt_info: &ReprojSqrtInfo,
) -> SVector<T, 2> {
    let (camera, blocks) = CameraBlocks::split(model, params);
    let (point, chain_blocks) = blocks
        .split_last()
        .expect("a free-point reprojection ends with its point block");
    let pw_t = Vector3::new(point[0].clone(), point[1].clone(), point[2].clone());
    let p_camera = ChainPoses::new(chain, chain_blocks).transform(&pw_t);
    let (u_proj, v_proj) = camera.project(&p_camera);
    let u_meas = T::from_f64(uv[0]).unwrap();
    let v_meas = T::from_f64(uv[1]).unwrap();
    let [r0, r1] = sqrt_info.apply(u_meas - u_proj, v_meas - v_proj);
    SVector::<T, 2>::new(r0, r1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DistortionKind, SensorKind};
    use nalgebra::DVector;

    /// At `xi = 0` (where every robot-pose correction starts) the rotation
    /// has its exact Jacobian, `∂q_xyz/∂ω = I/2`, and across the series
    /// threshold the two forms agree to working precision.
    #[test]
    fn se3_exp_is_differentiable_at_zero_and_continuous() {
        use num_dual::Dual64;
        for axis in 0..3 {
            let mut xi = DVector::from_element(6, Dual64::from(0.0));
            xi[axis] = Dual64::new(0.0, 1.0);
            let (q, t) = se3_exp(xi.as_view());
            let imag = q.as_ref().imag();
            for k in 0..3 {
                let expected = if k == axis { 0.5 } else { 0.0 };
                assert!((imag[k].eps - expected).abs() < 1e-15, "∂q{k}/∂ω{axis}");
                assert_eq!(t[k].eps, 0.0);
            }
        }
        let axis = nalgebra::Vector3::new(0.3, -0.5, 0.8).normalize();
        let at = |angle: f64| {
            let w = axis * angle;
            let xi = DVector::from_row_slice(&[w.x, w.y, w.z, 0.01, -0.02, 0.03]);
            se3_exp(xi.as_view())
        };
        let (below, above) = (
            at(SE3_EXP_SERIES_ANGLE * (1.0 - 1e-9)),
            at(SE3_EXP_SERIES_ANGLE),
        );
        assert!(below.0.angle_to(&above.0) < 1e-12);
        assert!((below.1 - above.1).norm() < 1e-15);
    }

    fn fixture_blocks() -> (DVector<f64>, DVector<f64>, Vec<DVector<f64>>) {
        let intr = DVector::from_row_slice(&[812.3, 798.7, 645.2, 357.9]);
        let dist = DVector::from_row_slice(&[-0.11, 0.07, 0.012, 0.0015, -0.0023]);
        let poses = vec![
            DVector::from_row_slice(&[0.021, 0.034, -0.012, 0.999_03, 0.12, -0.05, 0.83]),
            DVector::from_row_slice(&[0.051, -0.022, 0.041, 0.997_55, 0.41, 0.21, 0.92]),
            DVector::from_row_slice(&[-0.031, 0.018, 0.009, 0.999_24, 0.08, -0.04, 1.12]),
        ];
        (intr, dist, poses)
    }

    const PW: [f64; 3] = [0.113, -0.072, 0.004];
    const UV: [f64; 2] = [684.2, 341.7];
    const W: ReprojSqrtInfo = ReprojSqrtInfo::Isotropic { scale: 1.7 };

    #[test]
    fn distortion_changes_projection() {
        let intr = DVector::from_row_slice(&[800.0_f64, 800.0, 640.0, 360.0]);
        let dist_zero = DVector::from_row_slice(&[0.0, 0.0, 0.0, 0.0, 0.0]);
        let dist_barrel = DVector::from_row_slice(&[-0.3, 0.1, 0.0, 0.0, 0.0]);
        let pose = DVector::from_row_slice(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        let pw = [0.5, 0.5, 1.0];
        let uv = [1000.0, 700.0];

        let r1 = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr.clone(), dist_zero, pose.clone()],
            pw,
            uv,
            &ReprojSqrtInfo::IDENTITY,
            None,
        );
        let r2 = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr, dist_barrel, pose],
            pw,
            uv,
            &ReprojSqrtInfo::IDENTITY,
            None,
        );

        let diff = (r1[0] - r2[0]).abs();
        assert!(
            diff > 1.0,
            "Expected residuals to differ by >1.0, got diff={diff}"
        );
    }

    #[test]
    fn zero_distortion_matches_no_distortion() {
        let (intr, _, poses) = fixture_blocks();
        let dist_zero = DVector::from_row_slice(&[0.0; 5]);
        let pose = &poses[0];

        let r_nodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr.clone(), pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        let r_zerodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr, dist_zero, pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        assert_eq!(
            r_nodist, r_zerodist,
            "zero Brown-Conrady coefficients must be an exact identity"
        );
    }

    /// Zero rational polynomial coefficients must produce the same result as no distortion.
    #[test]
    fn zero_rational_matches_no_distortion() {
        let (intr, _, poses) = fixture_blocks();
        let dist_zero = DVector::from_row_slice(&[0.0; 8]);
        let pose = &poses[0];

        let r_nodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr.clone(), pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        let r_zerodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::Rational8, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr, dist_zero, pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        assert_eq!(
            r_nodist, r_zerodist,
            "zero rational coefficients must be an exact identity"
        );
    }

    /// Zero thin-prism coefficients must produce the same result as no distortion.
    #[test]
    fn zero_thin_prism_matches_no_distortion() {
        let (intr, _, poses) = fixture_blocks();
        let dist_zero = DVector::from_row_slice(&[0.0; 9]);
        let pose = &poses[0];

        let r_nodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr.clone(), pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        let r_zerodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::ThinPrism9, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr, dist_zero, pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        assert_eq!(
            r_nodist, r_zerodist,
            "zero thin-prism coefficients must be an exact identity"
        );
    }

    /// Zero division lambda must produce the same result as no distortion.
    #[test]
    fn zero_division_matches_no_distortion() {
        let (intr, _, poses) = fixture_blocks();
        let dist_zero = DVector::from_row_slice(&[0.0_f64]);
        let pose = &poses[0];

        let r_nodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr.clone(), pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        let r_zerodist = reproj_residual(
            CameraModelSpec::pinhole(DistortionKind::Division1, SensorKind::Identity),
            &ReprojChain::SinglePose,
            &[intr, dist_zero, pose.clone()],
            PW,
            UV,
            &W,
            None,
        );
        assert_eq!(
            r_nodist, r_zerodist,
            "zero division lambda must be an exact identity"
        );
    }

    /// Zero Scheimpflug tilt is an exact identity, so the Scheimpflug2 kernel
    /// with a zero sensor block must reproduce the identity-sensor kernel for
    /// every chain.
    #[test]
    fn zero_tilt_scheimpflug_matches_identity_sensor_for_all_chains() {
        let (intr, dist, poses) = fixture_blocks();
        let sensor_zero = DVector::from_row_slice(&[0.0, 0.0]);
        let robot_se3 = [0.024, 0.011, 0.032, 0.999_15, 0.51, -0.22, 0.78];
        let delta = DVector::from_row_slice(&[0.0012, -0.0021, 0.0033, 0.0006, -0.0011, 0.0024]);

        let chains: Vec<(ReprojChain, Vec<DVector<f64>>)> = vec![
            (ReprojChain::SinglePose, vec![poses[0].clone()]),
            (
                ReprojChain::TwoSe3,
                vec![poses[0].clone(), poses[1].clone()],
            ),
            (
                ReprojChain::Handeye {
                    base_se3_gripper: robot_se3,
                    mode: HandeyeMode::EyeInHand,
                },
                vec![poses[0].clone(), poses[1].clone(), poses[2].clone()],
            ),
            (
                ReprojChain::HandeyeRobotDelta {
                    base_se3_gripper: robot_se3,
                    mode: HandeyeMode::EyeToHand,
                },
                vec![
                    poses[0].clone(),
                    poses[1].clone(),
                    poses[2].clone(),
                    delta.clone(),
                ],
            ),
        ];

        for (chain, chain_blocks) in chains {
            let mut params_pin = vec![intr.clone(), dist.clone()];
            params_pin.extend(chain_blocks.iter().cloned());
            let mut params_sch = vec![intr.clone(), dist.clone(), sensor_zero.clone()];
            params_sch.extend(chain_blocks.iter().cloned());

            let r_pin = reproj_residual(
                CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
                &chain,
                &params_pin,
                PW,
                UV,
                &W,
                None,
            );
            let r_sch = reproj_residual(
                CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug),
                &chain,
                &params_sch,
                PW,
                UV,
                &W,
                None,
            );
            assert!(
                (r_pin[0] - r_sch[0]).abs() < 1e-10 && (r_pin[1] - r_sch[1]).abs() < 1e-10,
                "zero-tilt mismatch for {chain:?}: pin={r_pin:?} sch={r_sch:?}"
            );
        }
    }

    /// The robot-delta chain with a zero delta must reproduce the plain
    /// hand-eye chain exactly (se3_exp(0) is the identity).
    #[test]
    fn zero_robot_delta_matches_handeye_chain() {
        let (intr, dist, poses) = fixture_blocks();
        let robot_se3 = [0.024, 0.011, 0.032, 0.999_15, 0.51, -0.22, 0.78];
        let zero_delta = DVector::from_element(6, 0.0);

        for mode in [HandeyeMode::EyeInHand, HandeyeMode::EyeToHand] {
            let r_he = reproj_residual(
                CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
                &ReprojChain::Handeye {
                    base_se3_gripper: robot_se3,
                    mode,
                },
                &[
                    intr.clone(),
                    dist.clone(),
                    poses[0].clone(),
                    poses[1].clone(),
                    poses[2].clone(),
                ],
                PW,
                UV,
                &W,
                None,
            );
            let r_delta = reproj_residual(
                CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
                &ReprojChain::HandeyeRobotDelta {
                    base_se3_gripper: robot_se3,
                    mode,
                },
                &[
                    intr.clone(),
                    dist.clone(),
                    poses[0].clone(),
                    poses[1].clone(),
                    poses[2].clone(),
                    zero_delta.clone(),
                ],
                PW,
                UV,
                &W,
                None,
            );
            assert!(
                (r_he[0] - r_delta[0]).abs() < 1e-12 && (r_he[1] - r_delta[1]).abs() < 1e-12,
                "zero-delta mismatch {mode:?}: he={r_he:?} delta={r_delta:?}"
            );
        }
    }

    /// The isotropic path is the plain pixel error `uv − proj` times its
    /// scale, bit for bit: `IDENTITY` leaves it unchanged.
    #[test]
    fn isotropic_sqrt_info_is_the_scaled_pixel_error() {
        let (intr, dist, poses) = fixture_blocks();
        let spec = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity);
        let params = [intr, dist, poses[0].clone()];
        let at = |uv, sqrt_info: &ReprojSqrtInfo| {
            reproj_residual(
                spec,
                &ReprojChain::SinglePose,
                &params,
                PW,
                uv,
                sqrt_info,
                None,
            )
        };
        // At uv = 0 the residual is −proj, so uv − proj is reconstructed
        // exactly.
        let neg_proj = at([0.0, 0.0], &ReprojSqrtInfo::IDENTITY);
        let e = [UV[0] + neg_proj[0], UV[1] + neg_proj[1]];
        let r = at(UV, &ReprojSqrtInfo::IDENTITY);
        assert_eq!([r[0], r[1]], e);
        let s = 1.7_f64.sqrt();
        let r = at(UV, &ReprojSqrtInfo::IDENTITY.weighted(1.7));
        assert_eq!([r[0], r[1]], [e[0] * s, e[1] * s]);
    }

    /// The whitened residual and its Jacobian are `L` times the pixel ones,
    /// for `L` the upper Cholesky factor of a hand-computed `Σ⁻¹`; an
    /// isotropic covariance `σ² I` whitens to the scale `1/σ`.
    #[test]
    fn whitened_residual_and_jacobian_are_l_times_the_pixel_ones() {
        use num_dual::Dual64;
        use vision_calibration_core::PointCovariance;

        // Σ = [[0.5, 0.2], [0.2, 0.3]] px²: det = 0.11, Σ⁻¹ = [[0.3, −0.2],
        // [−0.2, 0.5]] / 0.11, upper Cholesky factor
        // L = [[√(0.3/0.11), −0.2/√(0.3·0.11)], [0, 1/√0.3]].
        let cov = PointCovariance::new(0.5, 0.2, 0.3).unwrap();
        let l = [
            (0.3_f64 / 0.11).sqrt(),
            -0.2 / (0.3_f64 * 0.11).sqrt(),
            1.0 / 0.3_f64.sqrt(),
        ];
        let whitened = ReprojSqrtInfo::from_covariance(&cov);
        let ReprojSqrtInfo::Whitened { upper } = whitened else {
            panic!("a stated covariance whitens");
        };
        for (a, b) in upper.iter().zip(l) {
            assert!((a - b).abs() < 1e-12, "{upper:?} vs {l:?}");
        }

        let (intr, dist, poses) = fixture_blocks();
        let spec = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity);
        // Differentiate along fx and along the pose's tz together.
        let dual = |v: &DVector<f64>, seed: Option<usize>| {
            DVector::from_iterator(
                v.len(),
                v.iter()
                    .enumerate()
                    .map(|(i, &x)| Dual64::new(x, if Some(i) == seed { 1.0 } else { 0.0 })),
            )
        };
        let params = [
            dual(&intr, Some(0)),
            dual(&dist, None),
            dual(&poses[0], Some(6)),
        ];
        let at = |sqrt_info: &ReprojSqrtInfo| {
            reproj_residual(
                spec,
                &ReprojChain::SinglePose,
                &params,
                PW,
                UV,
                sqrt_info,
                None,
            )
        };
        let e = at(&ReprojSqrtInfo::IDENTITY);
        let r = at(&whitened);
        let expected = [
            (
                l[0] * e[0].re + l[1] * e[1].re,
                l[0] * e[0].eps + l[1] * e[1].eps,
            ),
            (l[2] * e[1].re, l[2] * e[1].eps),
        ];
        for (k, (value, derivative)) in expected.into_iter().enumerate() {
            assert!((r[k].re - value).abs() < 1e-9 * value.abs().max(1.0));
            assert!((r[k].eps - derivative).abs() < 1e-9 * derivative.abs().max(1.0));
        }
        assert!(e[0].eps.abs() > 1e-3, "the Jacobian is not trivial");

        let iso = ReprojSqrtInfo::from_covariance(&PointCovariance::new(0.04, 0.0, 0.04).unwrap());
        let r_iso = at(&iso);
        let r_scale = at(&ReprojSqrtInfo::Isotropic { scale: 5.0 });
        for k in 0..2 {
            assert!((r_iso[k].re - r_scale[k].re).abs() < 1e-9);
            assert!((r_iso[k].eps - r_scale[k].eps).abs() < 1e-9);
        }
    }
}
