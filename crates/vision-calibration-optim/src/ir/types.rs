use crate::Error;
use crate::ir::custom::CustomResidual;
use nalgebra::{DVector, RealField};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
pub use vision_calibration_core::{
    CameraModelSpec, DistortionKind, INTRINSICS_PARAM_NAMES, SensorKind,
};
use vision_calibration_core::{CorrespondenceView, ParameterGroup, PointCovariance};

/// Identifier for a parameter block in the IR.
///
/// This is stable within a `ProblemIR` instance and is used by residual blocks
/// to reference their parameter dependencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParamId(pub usize);

/// Supported manifold types for parameter blocks.
///
/// Each variant implies an expected ambient parameter dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ManifoldKind {
    /// Standard Euclidean vector space.
    Euclidean,
    /// SE(3) pose stored as `[qx, qy, qz, qw, tx, ty, tz]`.
    SE3,
    /// SO(3) rotation stored as quaternion `[qx, qy, qz, qw]`.
    SO3,
    /// S2 unit sphere stored as `[x, y, z]`.
    S2,
}

impl ManifoldKind {
    /// Returns `true` if the given ambient dimension matches the manifold storage.
    pub fn compatible_dim(self, dim: usize) -> bool {
        match self {
            ManifoldKind::Euclidean => true,
            ManifoldKind::SE3 => dim == 7,
            ManifoldKind::SO3 => dim == 4,
            ManifoldKind::S2 => dim == 3,
        }
    }
}

/// Bounds for a single parameter index.
///
/// Bounds are applied after each update in backends that support them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bound {
    pub idx: usize,
    pub lower: f64,
    pub upper: f64,
}

/// Fixed parameter mask for a block.
///
/// Backends interpret this as per-index fixing for Euclidean blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedMask {
    fixed_indices: HashSet<usize>,
}

impl FixedMask {
    /// Creates a mask with no fixed indices.
    pub fn all_free() -> Self {
        Self {
            fixed_indices: HashSet::new(),
        }
    }

    /// Creates a mask with all indices fixed.
    pub fn all_fixed(dim: usize) -> Self {
        Self {
            fixed_indices: (0..dim).collect(),
        }
    }

    /// Creates a mask from an explicit list of indices.
    pub fn fix_indices(indices: &[usize]) -> Self {
        Self {
            fixed_indices: indices.iter().copied().collect(),
        }
    }

    /// Returns `true` if all indices `[0, dim)` are fixed.
    pub fn is_all_fixed(&self, dim: usize) -> bool {
        self.fixed_indices.len() == dim
    }

    /// Iterates over fixed indices.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.fixed_indices.iter().copied()
    }

    /// Returns `true` if no indices are fixed.
    pub fn is_empty(&self) -> bool {
        self.fixed_indices.is_empty()
    }

    /// Returns `true` if index `idx` is fixed.
    pub fn contains(&self, idx: usize) -> bool {
        self.fixed_indices.contains(&idx)
    }
}

/// Robust loss applied to a residual block.
///
/// Each residual block has its own loss; per-point robustification is achieved
/// by using one residual block per observation.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RobustLoss {
    /// No robustification (plain squared residual).
    #[default]
    None,
    /// Huber loss: quadratic up to `‖r‖ = scale`, linear beyond.
    Huber {
        /// Transition residual norm, in residual units (pixels for
        /// reprojection).
        scale: f64,
    },
    /// Cauchy loss: logarithmic growth, influence decreasing beyond
    /// `‖r‖ ≈ scale`.
    Cauchy {
        /// Residual norm where down-weighting sets in, in residual units.
        scale: f64,
    },
    /// Arctangent loss: bounded, influence vanishing for large residuals.
    Arctan {
        /// Transition in squared-residual units: down-weighting sets in near
        /// `‖r‖ ≈ √scale`.
        scale: f64,
    },
}

impl RobustLoss {
    /// The loss `ρ(s)` at a squared residual norm `s = ‖r‖²`, in the Ceres
    /// convention: `ρ(s) = s` without a loss; Huber `2k√s − k²` beyond
    /// `s = k²`; Cauchy `k² ln(1 + s/k²)`; Arctan `k·atan(s/k)`. A residual
    /// block contributes `½ ρ(‖r‖²)` to the objective.
    pub fn rho(self, s: f64) -> f64 {
        match self {
            RobustLoss::None => s,
            RobustLoss::Huber { scale: k } => {
                if s > k * k {
                    2.0 * k * s.sqrt() - k * k
                } else {
                    s
                }
            }
            RobustLoss::Cauchy { scale: k } => {
                let k2 = k * k;
                k2 * (1.0 + s * (1.0 / k2)).ln()
            }
            RobustLoss::Arctan { scale: k } => k * s.atan2(k),
        }
    }

    /// `ρ′(s)`, the derivative of [`rho`](Self::rho): a block's weight in
    /// an iteratively reweighted linearization.
    pub(crate) fn rho_prime(self, s: f64) -> f64 {
        match self {
            RobustLoss::None => 1.0,
            RobustLoss::Huber { scale: k } => {
                if s > k * k {
                    (k / s.sqrt()).max(f64::MIN_POSITIVE)
                } else {
                    1.0
                }
            }
            RobustLoss::Cauchy { scale: k } => {
                (1.0 / (1.0 + s * (1.0 / (k * k)))).max(f64::MIN_POSITIVE)
            }
            RobustLoss::Arctan { scale: k } => {
                (1.0 / (1.0 + s * s * (1.0 / (k * k)))).max(f64::MIN_POSITIVE)
            }
        }
    }

    /// `ρ″(s)`: with [`rho_prime`](Self::rho_prime), the exact second-order
    /// term of a block's contribution to the objective's Hessian,
    /// `Jᵀ(ρ′ I + 2ρ″ r rᵀ)J`.
    pub(crate) fn rho_second(self, s: f64) -> f64 {
        match self {
            RobustLoss::None => 0.0,
            RobustLoss::Huber { scale: k } => {
                if s > k * k {
                    -0.5 * k / (s * s.sqrt())
                } else {
                    0.0
                }
            }
            RobustLoss::Cauchy { scale: k } => {
                let k2 = k * k;
                let a = 1.0 + s / k2;
                -1.0 / (k2 * a * a)
            }
            RobustLoss::Arctan { scale: k } => {
                let a = 1.0 + s * s / (k * k);
                -2.0 * s / (k * k * a * a)
            }
        }
    }

    /// Rejects a non-positive or NaN scale.
    pub(crate) fn validate(self) -> Result<(), Error> {
        let (name, scale) = match self {
            RobustLoss::None => return Ok(()),
            RobustLoss::Huber { scale } => ("Huber", scale),
            RobustLoss::Cauchy { scale } => ("Cauchy", scale),
            RobustLoss::Arctan { scale } => ("Arctan", scale),
        };
        if scale.is_nan() || scale <= 0.0 {
            return Err(Error::invalid_input(format!(
                "{name} scale must be positive"
            )));
        }
        Ok(())
    }
}

/// Hand-eye calibration mode.
///
/// Specifies the transform chain used for hand-eye calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum HandeyeMode {
    /// Camera mounted on robot end-effector (gripper).
    ///
    /// Transform chain: P_camera = extr^-1 * handeye^-1 * robot^-1 * target * P_world
    EyeInHand,
    /// Camera fixed in workspace, observes robot end-effector.
    ///
    /// Transform chain: P_camera = extr^-1 * handeye * robot * target * P_world
    EyeToHand,
}

/// Camera-block layout of a [`CameraModelSpec`] in the IR: intrinsics, then
/// the projection, distortion and sensor blocks whose dimension is non-zero.
pub(crate) trait CameraSpecLayout {
    /// Number of leading camera parameter blocks implied by the spec.
    fn num_cam_blocks(self) -> usize;
    /// Expected camera parameter slots, in IR order.
    fn param_slots(self) -> Vec<ParamSlotSpec>;
}

impl CameraSpecLayout for CameraModelSpec {
    fn num_cam_blocks(self) -> usize {
        1 + usize::from(self.projection.dim() > 0)
            + usize::from(self.distortion.dim() > 0)
            + usize::from(self.sensor.dim() > 0)
    }

    fn param_slots(self) -> Vec<ParamSlotSpec> {
        let mut slots = vec![ParamSlotSpec {
            dim: INTRINSICS_PARAM_NAMES.len(),
            manifold: ManifoldKind::Euclidean,
            role: "intrinsics",
        }];
        for (dim, role) in [
            (self.projection.dim(), "projection"),
            (self.distortion.dim(), "distortion"),
            (self.sensor.dim(), "sensor"),
        ] {
            if dim > 0 {
                slots.push(ParamSlotSpec {
                    dim,
                    manifold: ManifoldKind::Euclidean,
                    role,
                });
            }
        }
        slots
    }
}

/// Pose chain of a [`FactorKind::ReprojPoint`] or
/// [`FactorKind::ReprojFreePoint`] factor, carried as data.
///
/// The chain selects how the target-frame point reaches the camera frame and
/// which parameter blocks follow the camera blocks. Per-view measured robot
/// poses are chain data, not parameter blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ReprojChain {
    /// Blocks: `[cam_se3_target]`. `P_camera = pose * P_target`.
    SinglePose,
    /// Blocks: `[extrinsics, pose]` (rig extrinsics).
    /// `P_camera = extr^-1 * pose * P_target`.
    TwoSe3,
    /// Blocks: `[cam_se3_rig, rig_se3_target]`.
    /// `P_camera = cam_se3_rig * rig_se3_target * P_target`.
    Rig,
    /// Blocks: `[extrinsics, handeye, target]` (hand-eye).
    ///
    /// The measured robot pose enters as data; the transform chain depends on
    /// [`HandeyeMode`].
    Handeye {
        /// Measured robot pose `T_B_G` packed as `[qx,qy,qz,qw,tx,ty,tz]`.
        base_se3_gripper: [f64; 7],
        /// Hand-eye mode defining the transform chain.
        mode: HandeyeMode,
    },
    /// Blocks: `[extrinsics, handeye, target, robot_delta]` (hand-eye with a
    /// per-view robot pose correction).
    ///
    /// `robot_delta` is a 6D se(3) tangent correction applied as
    /// `T_B_G * exp(delta)` (in the gripper frame).
    HandeyeRobotDelta {
        /// Measured robot pose `T_B_G` packed as `[qx,qy,qz,qw,tx,ty,tz]`.
        base_se3_gripper: [f64; 7],
        /// Hand-eye mode defining the transform chain.
        mode: HandeyeMode,
    },
}

impl ReprojChain {
    /// Expected chain parameter slots, in IR order (after the camera blocks).
    fn param_slots(self) -> Vec<ParamSlotSpec> {
        let se3 = |role| ParamSlotSpec {
            dim: 7,
            manifold: ManifoldKind::SE3,
            role,
        };
        match self {
            ReprojChain::SinglePose => vec![se3("cam_se3_target")],
            ReprojChain::TwoSe3 => vec![se3("extrinsics"), se3("pose")],
            ReprojChain::Rig => vec![se3("cam_se3_rig"), se3("rig_se3_target")],
            ReprojChain::Handeye { .. } => {
                vec![se3("extrinsics"), se3("handeye"), se3("target")]
            }
            ReprojChain::HandeyeRobotDelta { .. } => vec![
                se3("extrinsics"),
                se3("handeye"),
                se3("target"),
                ParamSlotSpec {
                    dim: 6,
                    manifold: ManifoldKind::Euclidean,
                    role: "robot_delta",
                },
            ],
        }
    }
}

/// Pose chain of a laser factor ([`FactorKind::LaserPointToPlane`] /
/// [`FactorKind::LaserLineDistance`]), carried as data.
///
/// Every laser chain ends with the laser-plane blocks
/// `[plane_normal (S2), plane_distance (1D)]`; the robot-delta correction, if
/// present, comes last.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LaserChain {
    /// Blocks: `[cam_se3_target, plane_normal, plane_distance]`.
    SinglePose,
    /// Blocks: `[cam_se3_rig, rig_se3_target, plane_normal,
    /// plane_distance]` (a camera of a rig, as [`ReprojChain::Rig`]).
    ///
    /// The target pose in the camera frame is `cam_se3_rig ·
    /// rig_se3_target`.
    Rig,
    /// Blocks: `[rig_se3_cam, handeye, target_ref, plane_normal,
    /// plane_distance]` (rig + hand-eye).
    ///
    /// The target pose in the camera frame is composed from `rig_se3_cam`,
    /// `handeye`, `target_ref`, and the measured robot pose according to
    /// [`HandeyeMode`].
    RigHandeye {
        /// Measured robot pose `T_B_G` packed as `[qx,qy,qz,qw,tx,ty,tz]`.
        base_se3_gripper: [f64; 7],
        /// Hand-eye mode defining the transform chain.
        mode: HandeyeMode,
    },
    /// Blocks: `[rig_se3_cam, handeye, target_ref, plane_normal,
    /// plane_distance, robot_delta]`.
    ///
    /// `robot_delta` is a 6D se(3) tangent correction applied as
    /// `T_B_G * exp(delta)` (in the gripper frame).
    RigHandeyeRobotDelta {
        /// Measured robot pose `T_B_G` packed as `[qx,qy,qz,qw,tx,ty,tz]`.
        base_se3_gripper: [f64; 7],
        /// Hand-eye mode defining the transform chain.
        mode: HandeyeMode,
    },
}

impl LaserChain {
    /// Expected chain parameter slots, in IR order (after the camera blocks).
    fn param_slots(self) -> Vec<ParamSlotSpec> {
        let se3 = |role| ParamSlotSpec {
            dim: 7,
            manifold: ManifoldKind::SE3,
            role,
        };
        let plane = [
            ParamSlotSpec {
                dim: 3,
                manifold: ManifoldKind::S2,
                role: "plane_normal",
            },
            ParamSlotSpec {
                dim: 1,
                manifold: ManifoldKind::Euclidean,
                role: "plane_distance",
            },
        ];
        let robot_delta = ParamSlotSpec {
            dim: 6,
            manifold: ManifoldKind::Euclidean,
            role: "robot_delta",
        };
        match self {
            LaserChain::SinglePose => {
                let mut v = vec![se3("cam_se3_target")];
                v.extend(plane);
                v
            }
            LaserChain::Rig => {
                let mut v = vec![se3("cam_se3_rig"), se3("rig_se3_target")];
                v.extend(plane);
                v
            }
            LaserChain::RigHandeye { .. } => {
                let mut v = vec![se3("rig_se3_cam"), se3("handeye"), se3("target_ref")];
                v.extend(plane);
                v
            }
            LaserChain::RigHandeyeRobotDelta { .. } => {
                let mut v = vec![se3("rig_se3_cam"), se3("handeye"), se3("target_ref")];
                v.extend(plane);
                v.push(robot_delta);
                v
            }
        }
    }
}

/// The square-root information `L` of a [`FactorKind::ReprojPoint`]
/// residual: upper triangular, the residual is `L e` for the pixel error
/// `e = u_obs − u_proj`, and `LᵀL` is the information the objective gives
/// the point.
///
/// Within one problem every reprojection factor of estimated noise is
/// isotropic or every one is whitened ([`ProblemIR::validate`]): the two are
/// different noise families, pixels and dimensionless. A
/// [`Stated`](Self::Stated) residual is in neither family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ReprojSqrtInfo {
    /// No stated covariance: `L = scale · I`, a residual in pixels (times
    /// `scale`).
    Isotropic {
        /// The scale of `L`, `√w` for an information weight `w`.
        scale: f64,
    },
    /// `L` from the point's stated covariance, `LᵀL = Σ⁻¹`, times `√w` for
    /// any family weight `w`: a whitened, dimensionless residual.
    Whitened {
        /// `[l₀₀, l₀₁, l₁₁]` of `L = [[l₀₀, l₀₁], [0, l₁₁]]`, px⁻¹.
        upper: [f64; 3],
    },
    /// `L` from a stated covariance taken as exact, `LᵀL = Σ⁻¹`: a whitened
    /// residual of unit variance, which the covariance counts as known
    /// information rather than pooling it into a family whose noise level
    /// is estimated.
    Stated {
        /// `[l₀₀, l₀₁, l₁₁]` of `L = [[l₀₀, l₀₁], [0, l₁₁]]`, px⁻¹.
        upper: [f64; 3],
    },
}

impl ReprojSqrtInfo {
    /// `L = I`: an unweighted pixel residual.
    pub const IDENTITY: Self = Self::Isotropic { scale: 1.0 };

    /// The whitening `L` of a stated point covariance.
    pub fn from_covariance(cov: &PointCovariance) -> Self {
        Self::Whitened {
            upper: cov.sqrt_information(),
        }
    }

    /// Point `idx` of `obs`: whitened by its covariance when the view states
    /// one, else [`IDENTITY`](Self::IDENTITY).
    pub fn for_point(obs: &CorrespondenceView, idx: usize) -> Self {
        obs.covariance(idx)
            .map_or(Self::IDENTITY, |cov| Self::from_covariance(&cov))
    }

    /// The information multiplied by `w`: `L` scaled by `√w`.
    pub fn weighted(self, w: f64) -> Self {
        let s = w.sqrt();
        match self {
            Self::Isotropic { scale } => Self::Isotropic { scale: scale * s },
            Self::Whitened { upper } => Self::Whitened {
                upper: upper.map(|l| l * s),
            },
            Self::Stated { upper } => Self::Stated {
                upper: upper.map(|l| l * s),
            },
        }
    }

    /// Whether the residual is in the whitened family: whitened by a
    /// stated covariance known up to a common factor the solve estimates.
    pub fn is_whitened(&self) -> bool {
        matches!(self, Self::Whitened { .. })
    }

    /// `L e` for the pixel error `e = [e₀, e₁]`.
    #[inline]
    pub(crate) fn apply<T: RealField>(&self, e0: T, e1: T) -> [T; 2] {
        match *self {
            Self::Isotropic { scale } => {
                let s = T::from_f64(scale).unwrap();
                [e0 * s.clone(), e1 * s]
            }
            Self::Whitened {
                upper: [l00, l01, l11],
            }
            | Self::Stated {
                upper: [l00, l01, l11],
            } => {
                let l00 = T::from_f64(l00).unwrap();
                let l01 = T::from_f64(l01).unwrap();
                let l11 = T::from_f64(l11).unwrap();
                [e0 * l00 + e1.clone() * l01, e1 * l11]
            }
        }
    }

    fn is_finite(&self) -> bool {
        match self {
            Self::Isotropic { scale } => scale.is_finite() && *scale >= 0.0,
            Self::Whitened { upper } | Self::Stated { upper } => {
                upper.iter().all(|l| l.is_finite())
            }
        }
    }
}

/// A target point seen through a transparent cover over the pattern: the
/// reprojection projects the point where the refracted ray leaves the
/// cover ([`vision_calibration_core::TargetCover`]), not the pattern point.
///
/// The cover's thickness (metres) is the factor's last parameter block, a
/// 1-D Euclidean block shared by every covered point of the problem; its
/// refractive index is data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CoverRefraction {
    /// Refractive index of the cover, finite and at least 1.
    pub refractive_index: f64,
}

/// The surface a laser line is modelled on.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum LaserSurface {
    /// The target's own plane, `z = 0` of the target frame.
    #[default]
    Target,
    /// The top surface of a transparent cover over the pattern, where the
    /// light scatters: the pixel's ray meets the plane `z = ±t` on the
    /// camera's side, seen directly.
    CoverTop,
    /// The pattern under a transparent cover: the laser's fan refracts
    /// entering the cover, scatters on the pattern, and is seen through
    /// the cover. The pixel's ray is refracted to the pattern and the light
    /// traced back to where it entered the cover
    /// ([`vision_calibration_core::cover_laser_entry_point`]); that point
    /// is the one constrained to the laser plane.
    CoverPattern {
        /// Refractive index of the cover, finite and at least 1.
        refractive_index: f64,
        /// The apex of the laser's fan in the camera frame, metres. The
        /// residual uses its foot on the current plane, so only its
        /// position within the plane matters.
        apex: [f64; 3],
    },
}

impl LaserSurface {
    /// Whether the factor ends with the cover's thickness block.
    pub fn on_cover(&self) -> bool {
        !matches!(self, Self::Target)
    }
}

/// The bend of a laser's sheet, as factor data: the sheet leaves the plane
/// by `κ (|q| − g · q)`, `q` from the apex's foot on the plane
/// ([`vision_calibration_core::LaserBend`]). The bend `κ` (radians) is the
/// factor's last parameter block, a 1-D Euclidean block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SheetBend {
    /// The laser's apex in the camera frame, metres; its foot on the
    /// current plane is the tip of the cone.
    pub apex: [f64; 3],
    /// The gradient `g` of `|q|` that the plane carries: a constant of the
    /// solve, which fixes the plane the bend is given with.
    pub gradient: [f64; 3],
    /// The fan of the sheet's shape, if that is modelled too: its
    /// coefficients are one more parameter block, 4-D Euclidean, after the
    /// bend's.
    pub shape: Option<SheetFan>,
}

/// The fan a shape of a laser's sheet is given over, as factor data: the
/// sheet leaves its bent plane by `|q| Σ cₖ Pₖ(t)`
/// ([`vision_calibration_core::LaserShape`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SheetFan {
    /// The fan's middle, a unit vector in the plane: a constant of the
    /// solve, as the gradient of the bend is.
    pub middle: [f64; 3],
    /// Half the fan's angle, radians.
    pub half_angle_rad: f64,
}

/// A feature whose observed centre is shifted by its blur: the
/// reprojection predicts `π(…) + σ·c`, with `σ` the feature's blur width
/// (data) and `c` the camera's blur shift (a 2-D Euclidean block placed
/// right after the camera blocks, shared by every point of that camera).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BlurCoupling {
    /// The feature's blur width, px, finite and non-negative.
    pub sigma_px: f64,
}

/// One expected parameter slot of a factor: dimension, manifold, and a
/// diagnostic role name used in validation error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParamSlotSpec {
    /// Exact ambient dimension expected for the block.
    pub dim: usize,
    /// Manifold expected for the block.
    pub manifold: ManifoldKind,
    /// Diagnostic role name (e.g. `"intrinsics"`, `"plane_normal"`).
    pub role: &'static str,
}

/// Backend-agnostic factor kinds.
///
/// Each factor kind implies its parameter layout and residual dimension.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FactorKind {
    /// Reprojection residual generic over camera model and pose chain.
    ///
    /// Parameters: the camera blocks implied by `model` (intrinsics,
    /// then distortion / sensor blocks if their dimensions are non-zero),
    /// followed by the chain blocks implied by `chain`.
    ///
    /// With a [`cover`](CoverRefraction), the point is seen through it and
    /// the cover's thickness is a last parameter block. With a
    /// [`blur`](BlurCoupling), the camera's blur shift is a block right
    /// after the camera blocks and the prediction moves by `σ·c`.
    ///
    /// Residual: `L (u_obs − u_proj)`, the 2D pixel error weighed by
    /// `sqrt_info`.
    ReprojPoint {
        /// Camera model descriptor (selects the projection kernel and the
        /// leading parameter blocks).
        model: CameraModelSpec,
        /// Pose chain (selects the trailing parameter blocks and how the
        /// point reaches the camera frame).
        chain: ReprojChain,
        /// Target-frame point coordinates.
        pw: [f64; 3],
        /// Observed pixel coordinates.
        uv: [f64; 2],
        /// Square-root information of the pixel error.
        sqrt_info: ReprojSqrtInfo,
        /// The transparent cover the point is seen through, if any.
        cover: Option<CoverRefraction>,
        /// The feature's blur, when its centre is modelled as shifted by it.
        blur: Option<BlurCoupling>,
    },
    /// Reprojection of a point that is estimated: as
    /// [`ReprojPoint`](Self::ReprojPoint), with the target-frame point the
    /// last parameter block (a Euclidean 3-vector) instead of data.
    ///
    /// Parameters: the camera blocks implied by `model`, the chain blocks
    /// of `chain` ([`ReprojChain::SinglePose`] or [`ReprojChain::Rig`]),
    /// then the point.
    ReprojFreePoint {
        /// Camera model descriptor.
        model: CameraModelSpec,
        /// Pose chain from the point's frame to the camera.
        chain: ReprojChain,
        /// Observed pixel coordinates.
        uv: [f64; 2],
        /// Square-root information of the pixel error.
        sqrt_info: ReprojSqrtInfo,
    },
    /// Point-to-plane laser residual generic over camera model and chain.
    ///
    /// The observed laser pixel is back-projected through the camera model,
    /// intersected with the planar target (Z=0 in the target frame), and the
    /// resulting 3D point is constrained to the laser plane.
    ///
    /// Parameters: the camera blocks implied by `model`, then the chain
    /// blocks implied by `chain` (which include the laser-plane blocks),
    /// then, on a cover, the cover's thickness, then, with a
    /// [`bend`](SheetBend), the bend and, with its
    /// [`shape`](SheetBend::shape), the shape.
    ///
    /// Residual: 1D signed distance in meters, scaled by `√w`.
    LaserPointToPlane {
        /// Camera model descriptor.
        model: CameraModelSpec,
        /// Pose chain including the laser-plane blocks.
        chain: LaserChain,
        /// Observed laser pixel coordinates.
        laser_pixel: [f64; 2],
        /// Residual weight.
        w: f64,
        /// The surface the line lies on. On a cover
        /// ([`LaserSurface::on_cover`]) the cover's thickness `t` is a
        /// parameter block after the chain's, the 1-D block the covered
        /// reprojections share.
        surface: LaserSurface,
        /// The bend of the laser's sheet, if any; only with
        /// [`LaserChain::SinglePose`].
        bend: Option<SheetBend>,
    },
    /// Line-distance laser residual generic over camera model and chain.
    ///
    /// Measures the perpendicular distance in the normalized image plane
    /// between the undistorted laser pixel and the projected laser-target
    /// intersection line, scaled by `sqrt(fx*fy)` to pixel units.
    ///
    /// Parameters: identical layout to [`FactorKind::LaserPointToPlane`].
    ///
    /// Residual: 1D distance in pixels, scaled by `√w`.
    LaserLineDistance {
        /// Camera model descriptor.
        model: CameraModelSpec,
        /// Pose chain including the laser-plane blocks.
        chain: LaserChain,
        /// Observed laser pixel coordinates.
        laser_pixel: [f64; 2],
        /// Residual weight.
        w: f64,
        /// The surface the line lies on, as
        /// [`LaserPointToPlane`](Self::LaserPointToPlane)'s `surface`.
        surface: LaserSurface,
        /// The bend of the laser's sheet, as
        /// [`LaserPointToPlane`](Self::LaserPointToPlane)'s `bend`.
        bend: Option<SheetBend>,
    },
    /// Zero-mean prior on a 6D se(3) tangent vector: the residual
    /// `sqrt_info ⊙ δ`.
    ///
    /// Parameters: \[se3_delta\] (6D Euclidean).
    Se3TangentPrior {
        /// Diagonal square-root weight of `[rx, ry, rz, tx, ty, tz]` in the
        /// objective.
        sqrt_info: [f64; 6],
        /// Standard deviation of each residual component under the prior,
        /// so the prior's own standard deviation is `residual_sigma /
        /// sqrt_info`. `1` for a prior weighed in its own unit; a prior
        /// weighed against pixel residuals carries their noise level, which
        /// the covariance needs to count the prior's scatter.
        residual_sigma: f64,
    },
    /// A residual defined outside this crate, through the public problem
    /// builder.
    ///
    /// Parameters: the blocks its `block_dims` declare, on any manifold
    /// (it reads their stored values).
    Custom(CustomResidual),
}

impl FactorKind {
    /// Residual dimension implied by the factor.
    pub fn residual_dim(&self) -> usize {
        match self {
            FactorKind::ReprojPoint { .. } | FactorKind::ReprojFreePoint { .. } => 2,
            FactorKind::LaserPointToPlane { .. } | FactorKind::LaserLineDistance { .. } => 1,
            FactorKind::Se3TangentPrior { .. } => 6,
            FactorKind::Custom(custom) => custom.factor.dim(),
        }
    }

    /// Short factor name used in validation error messages.
    pub fn name(&self) -> &'static str {
        match self {
            FactorKind::ReprojPoint { .. } => "ReprojPoint",
            FactorKind::ReprojFreePoint { .. } => "ReprojFreePoint",
            FactorKind::LaserPointToPlane { .. } => "LaserPointToPlane",
            FactorKind::LaserLineDistance { .. } => "LaserLineDistance",
            FactorKind::Se3TangentPrior { .. } => "Se3TangentPrior",
            FactorKind::Custom(_) => "Custom",
        }
    }

    /// Full expected parameter layout, in IR order: camera blocks first,
    /// then chain blocks.
    pub fn param_layout(&self) -> Vec<ParamSlotSpec> {
        match self {
            FactorKind::ReprojPoint {
                model,
                chain,
                cover,
                blur,
                ..
            } => {
                let mut slots = model.param_slots();
                if blur.is_some() {
                    slots.push(ParamSlotSpec {
                        dim: 2,
                        manifold: ManifoldKind::Euclidean,
                        role: "blur_shift",
                    });
                }
                slots.extend(chain.param_slots());
                if cover.is_some() {
                    slots.push(ParamSlotSpec {
                        dim: 1,
                        manifold: ManifoldKind::Euclidean,
                        role: "cover_thickness",
                    });
                }
                slots
            }
            FactorKind::ReprojFreePoint { model, chain, .. } => {
                let mut slots = model.param_slots();
                slots.extend(chain.param_slots());
                slots.push(ParamSlotSpec {
                    dim: 3,
                    manifold: ManifoldKind::Euclidean,
                    role: "point",
                });
                slots
            }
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
            } => {
                let mut slots = model.param_slots();
                slots.extend(chain.param_slots());
                if surface.on_cover() {
                    slots.push(ParamSlotSpec {
                        dim: 1,
                        manifold: ManifoldKind::Euclidean,
                        role: "cover_thickness",
                    });
                }
                if let Some(bend) = bend {
                    slots.push(ParamSlotSpec {
                        dim: 1,
                        manifold: ManifoldKind::Euclidean,
                        role: "laser_bend",
                    });
                    if bend.shape.is_some() {
                        slots.push(ParamSlotSpec {
                            dim: 4,
                            manifold: ManifoldKind::Euclidean,
                            role: "laser_shape",
                        });
                    }
                }
                slots
            }
            FactorKind::Se3TangentPrior { .. } => vec![ParamSlotSpec {
                dim: 6,
                manifold: ManifoldKind::Euclidean,
                role: "robot_delta",
            }],
            // A custom residual reads a block's stored values whatever its
            // manifold; `manifold` is not checked for it.
            FactorKind::Custom(custom) => custom
                .factor
                .block_dims()
                .iter()
                .map(|&dim| ParamSlotSpec {
                    dim,
                    manifold: ManifoldKind::Euclidean,
                    role: "block",
                })
                .collect(),
        }
    }
}

/// Parameter block definition in the IR.
///
/// This describes the storage layout and constraints for a single variable.
#[derive(Debug, Clone)]
pub(crate) struct ParamBlock {
    /// Stable parameter block ID within this IR.
    pub id: ParamId,
    /// Human-readable parameter block name.
    pub name: String,
    /// Ambient parameter dimension.
    pub dim: usize,
    /// Manifold type for updates/projection.
    pub manifold: ManifoldKind,
    /// Per-index fixed mask.
    pub fixed: FixedMask,
    /// Optional per-index bounds.
    pub bounds: Option<Vec<Bound>>,
}

impl ParamBlock {
    /// The view this block belongs to: `<view>` of a per-view block
    /// (`pose/<view>`, `target/<view>`, `rig_pose/<view>`,
    /// `robot_delta/<view>`); `None` for a block shared across views.
    pub fn view(&self) -> Option<usize> {
        let (kind, index) = self.name.split_once('/')?;
        if matches!(kind, "pose" | "target" | "rig_pose" | "robot_delta") {
            index.parse().ok()
        } else {
            None
        }
    }

    /// The group of parameters a shared block belongs to: a camera's blocks
    /// with what else bends its rays (`cam`, `proj`, `dist`, `sensor`,
    /// `blur_shift`, the target's `cover`), the rig's extrinsics (`extr`),
    /// the hand-eye with the target pose it is chained to (`handeye`,
    /// `target`, `target_ref`), or a laser's sheet (`plane_…`). `None` for a
    /// per-view block, and for a block of a problem built outside the
    /// library, whose names say nothing.
    pub fn group(&self) -> Option<ParameterGroup> {
        if self.view().is_some() {
            return None;
        }
        let kind = self.name.split('/').next().unwrap_or_default();
        match kind {
            "cam" | "proj" | "dist" | "sensor" | "blur_shift" | "cover" => {
                Some(ParameterGroup::Camera)
            }
            "extr" => Some(ParameterGroup::RigExtrinsics),
            "handeye" | "target" | "target_ref" => Some(ParameterGroup::HandEye),
            _ if kind.starts_with("plane_") => Some(ParameterGroup::LaserPlane),
            _ => None,
        }
    }
}

/// Residual block definition in the IR.
///
/// The order of `params` must match the factor's expected parameter order.
#[derive(Debug, Clone)]
pub(crate) struct ResidualBlock {
    /// Parameter block IDs used by this residual (factor-dependent order).
    pub params: Vec<ParamId>,
    /// Robust loss applied to this residual block.
    pub loss: RobustLoss,
    /// Residual factor model.
    pub factor: FactorKind,
    /// Residual vector dimension.
    pub residual_dim: usize,
}

/// Backend-agnostic optimization problem representation.
///
/// Backends compile this IR into solver-specific problems.
#[derive(Debug, Default, Clone)]
pub(crate) struct ProblemIR {
    /// Parameter blocks in this optimization problem.
    pub params: Vec<ParamBlock>,
    /// Residual blocks in this optimization problem.
    pub residuals: Vec<ResidualBlock>,
}

impl ProblemIR {
    /// Creates an empty IR.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether any residual block has a robust loss.
    pub(crate) fn has_robust_loss(&self) -> bool {
        self.residuals.iter().any(|r| r.loss != RobustLoss::None)
    }

    /// The same problem with every robust loss removed.
    pub(crate) fn without_losses(&self) -> Self {
        let mut ir = self.clone();
        for residual in &mut ir.residuals {
            residual.loss = RobustLoss::None;
        }
        ir
    }

    /// Checks that `initial` holds a value of the right dimension for every
    /// parameter block.
    pub(crate) fn check_initial(
        &self,
        initial: &HashMap<String, DVector<f64>>,
    ) -> Result<(), Error> {
        for param in &self.params {
            let init = initial.get(&param.name).ok_or_else(|| {
                Error::invalid_input(format!(
                    "initial values missing parameter {} (id {:?})",
                    param.name, param.id
                ))
            })?;
            if init.len() != param.dim {
                return Err(Error::invalid_input(format!(
                    "initial dimension mismatch for {}: expected {}, got {}",
                    param.name,
                    param.dim,
                    init.len()
                )));
            }
        }
        Ok(())
    }

    /// Adds a parameter block and returns its `ParamId`.
    pub fn add_param_block(
        &mut self,
        name: impl Into<String>,
        dim: usize,
        manifold: ManifoldKind,
        fixed: FixedMask,
        bounds: Option<Vec<Bound>>,
    ) -> ParamId {
        let id = ParamId(self.params.len());
        self.params.push(ParamBlock {
            id,
            name: name.into(),
            dim,
            manifold,
            fixed,
            bounds,
        });
        id
    }

    /// Adds a residual block to the IR.
    pub fn add_residual_block(&mut self, residual: ResidualBlock) {
        self.residuals.push(residual);
    }

    /// Finds a parameter by name.
    #[cfg(test)]
    pub fn param_by_name(&self, name: &str) -> Option<ParamId> {
        self.params.iter().find(|p| p.name == name).map(|p| p.id)
    }

    /// Validates internal consistency and factor expectations.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidInput`] if the IR has inconsistent
    /// parameter indices, malformed factor blocks, or residual-dimension
    /// mismatches.
    pub fn validate(&self) -> std::result::Result<(), crate::Error> {
        self.validate_inner()
    }

    fn validate_inner(&self) -> Result<(), Error> {
        for (idx, param) in self.params.iter().enumerate() {
            if param.id.0 != idx {
                return Err(Error::invalid_input(format!(
                    "param id mismatch: expected {idx}, got {:?}",
                    param.id
                )));
            }
            if !param.manifold.compatible_dim(param.dim) {
                return Err(Error::invalid_input(format!(
                    "param {} manifold {:?} incompatible with dim {}",
                    param.name, param.manifold, param.dim
                )));
            }
            for fixed_idx in param.fixed.iter() {
                if fixed_idx >= param.dim {
                    return Err(Error::invalid_input(format!(
                        "param {} fixed index {} out of range",
                        param.name, fixed_idx
                    )));
                }
            }
            if let Some(bounds) = &param.bounds {
                for bound in bounds {
                    if bound.idx >= param.dim {
                        return Err(Error::invalid_input(format!(
                            "param {} bound index {} out of range",
                            param.name, bound.idx
                        )));
                    }
                    if bound.lower.is_nan() || bound.upper.is_nan() || bound.lower > bound.upper {
                        return Err(Error::invalid_input(format!(
                            "param {} bound lower {} > upper {}",
                            param.name, bound.lower, bound.upper
                        )));
                    }
                }
            }
        }

        let (mut whitened, mut isotropic) = (0usize, 0usize);
        for (r_idx, residual) in self.residuals.iter().enumerate() {
            residual.loss.validate()?;
            if let FactorKind::ReprojFreePoint { chain, .. } = &residual.factor
                && !matches!(chain, ReprojChain::SinglePose | ReprojChain::Rig)
            {
                return Err(Error::invalid_input(format!(
                    "residual {r_idx}: a free point reprojects through a single pose or a \
                     rig chain, not {chain:?}"
                )));
            }
            if let FactorKind::ReprojPoint { sqrt_info, .. }
            | FactorKind::ReprojFreePoint { sqrt_info, .. } = &residual.factor
            {
                if !sqrt_info.is_finite() {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: reprojection sqrt_info {sqrt_info:?} is not finite \
                         (or has a negative scale)"
                    )));
                }
                match sqrt_info {
                    ReprojSqrtInfo::Whitened { .. } => whitened += 1,
                    ReprojSqrtInfo::Isotropic { .. } => isotropic += 1,
                    ReprojSqrtInfo::Stated { .. } => {}
                }
            }
            if let FactorKind::ReprojPoint {
                cover: Some(cover), ..
            } = &residual.factor
                && !(cover.refractive_index.is_finite() && cover.refractive_index >= 1.0)
            {
                return Err(Error::invalid_input(format!(
                    "residual {r_idx}: a cover's refractive index must be finite and at least \
                     1, got {}",
                    cover.refractive_index
                )));
            }
            if let FactorKind::LaserPointToPlane {
                surface:
                    LaserSurface::CoverPattern {
                        refractive_index,
                        apex,
                    },
                ..
            }
            | FactorKind::LaserLineDistance {
                surface:
                    LaserSurface::CoverPattern {
                        refractive_index,
                        apex,
                    },
                ..
            } = &residual.factor
            {
                if !(refractive_index.is_finite() && *refractive_index >= 1.0) {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: a cover's refractive index must be finite and at \
                         least 1, got {refractive_index}"
                    )));
                }
                if !apex.iter().all(|v| v.is_finite()) {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: a laser's apex must be finite, got {apex:?}"
                    )));
                }
            }
            if let FactorKind::LaserPointToPlane {
                chain,
                bend: Some(bend),
                ..
            }
            | FactorKind::LaserLineDistance {
                chain,
                bend: Some(bend),
                ..
            } = &residual.factor
            {
                if !bend
                    .apex
                    .iter()
                    .chain(&bend.gradient)
                    .all(|v| v.is_finite())
                {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: a laser's bend needs a finite apex and gradient, \
                         got {bend:?}"
                    )));
                }
                if let Some(fan) = &bend.shape
                    && !(fan.middle.iter().all(|v| v.is_finite())
                        && fan.half_angle_rad > 0.0
                        && fan.half_angle_rad.is_finite())
                {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: the shape of a laser's sheet needs a finite middle \
                         of its fan and a positive half angle, got {fan:?}"
                    )));
                }
                if *chain != LaserChain::SinglePose {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: a laser's bend is estimated against a single pose \
                         only"
                    )));
                }
            }
            if let FactorKind::ReprojPoint {
                blur: Some(blur), ..
            } = &residual.factor
                && !(blur.sigma_px.is_finite() && blur.sigma_px >= 0.0)
            {
                return Err(Error::invalid_input(format!(
                    "residual {r_idx}: a feature's blur width must be finite and \
                     non-negative, got {}",
                    blur.sigma_px
                )));
            }
            if residual.residual_dim != residual.factor.residual_dim() {
                return Err(Error::invalid_input(format!(
                    "residual {} dim {} does not match factor expectation {}",
                    r_idx,
                    residual.residual_dim,
                    residual.factor.residual_dim()
                )));
            }
            if let FactorKind::LaserPointToPlane { w, .. } | FactorKind::LaserLineDistance { w, .. } =
                &residual.factor
                && !(w.is_finite() && *w >= 0.0)
            {
                return Err(Error::invalid_input(format!(
                    "residual {r_idx}: laser weight {w} must be finite and non-negative"
                )));
            }
            if let FactorKind::Se3TangentPrior {
                sqrt_info,
                residual_sigma,
            } = &residual.factor
            {
                if !(residual_sigma.is_finite() && *residual_sigma > 0.0) {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: prior residual_sigma {residual_sigma} must be finite and positive"
                    )));
                }
                if !sqrt_info.iter().all(|v| v.is_finite() && *v >= 0.0) {
                    return Err(Error::invalid_input(format!(
                        "residual {r_idx}: prior sqrt_info must be finite and non-negative"
                    )));
                }
            }
            if let FactorKind::LaserLineDistance { model, .. } = &residual.factor
                && !model.projection.preserves_lines()
            {
                return Err(Error::invalid_input(format!(
                    "residual {r_idx}: the laser line-distance residual needs a projection \
                     that images lines as lines; {:?} does not (use point-to-plane)",
                    model.projection
                )));
            }
            for param in &residual.params {
                if param.0 >= self.params.len() {
                    return Err(Error::invalid_input(format!(
                        "residual {} references missing param {:?}",
                        r_idx, param
                    )));
                }
            }

            let layout = residual.factor.param_layout();
            if residual.params.len() != layout.len() {
                return Err(Error::invalid_input(format!(
                    "{} factor requires {} params [{}], got {}",
                    residual.factor.name(),
                    layout.len(),
                    layout.iter().map(|s| s.role).collect::<Vec<_>>().join(", "),
                    residual.params.len()
                )));
            }
            let any_manifold = matches!(residual.factor, FactorKind::Custom(_));
            for (slot, pid) in layout.iter().zip(&residual.params) {
                let block = &self.params[pid.0];
                if block.dim != slot.dim || (!any_manifold && block.manifold != slot.manifold) {
                    return Err(Error::invalid_input(format!(
                        "{} factor expects {}D {:?} {}, got dim={} manifold={:?}",
                        residual.factor.name(),
                        slot.dim,
                        slot.manifold,
                        slot.role,
                        block.dim,
                        block.manifold
                    )));
                }
            }
        }
        if whitened > 0 && isotropic > 0 {
            return Err(Error::invalid_input(format!(
                "reprojection residuals must all be whitened by stated covariances or none: \
                 {whitened} are, {isotropic} are not"
            )));
        }

        Ok(())
    }

    /// Whether the reprojection residuals are whitened by stated
    /// covariances (all or none of them are, by [`validate`](Self::validate)).
    pub(crate) fn reprojection_whitened(&self) -> bool {
        self.residuals.iter().any(|r| {
            matches!(
                r.factor,
                FactorKind::ReprojPoint { sqrt_info, .. }
                | FactorKind::ReprojFreePoint { sqrt_info, .. } if sqrt_info.is_whitened()
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ρ` and `ρ′` are the tiny-solver losses' values bit for bit, and `ρ′`
    /// is the derivative of `ρ`.
    #[test]
    fn robust_loss_matches_tiny_solver_and_differentiates() {
        use tiny_solver::loss_functions::{ArctanLoss, CauchyLoss, HuberLoss, Loss};
        let k = 1.7;
        let cases: [(RobustLoss, Option<Box<dyn Loss>>); 4] = [
            (RobustLoss::None, None),
            (
                RobustLoss::Huber { scale: k },
                Some(Box::new(HuberLoss::new(k))),
            ),
            (
                RobustLoss::Cauchy { scale: k },
                Some(Box::new(CauchyLoss::new(k))),
            ),
            (
                RobustLoss::Arctan { scale: k },
                Some(Box::new(ArctanLoss::new(k))),
            ),
        ];
        for (loss, tiny) in cases {
            for s in [0.0, 1e-6, 0.3, 2.0, k * k, 7.5, 400.0] {
                let [rho, rho1, rho2] = tiny.as_ref().map_or([s, 1.0, 0.0], |l| l.evaluate(s));
                assert_eq!(loss.rho(s), rho, "{loss:?} rho({s})");
                assert_eq!(loss.rho_prime(s), rho1, "{loss:?} rho'({s})");
                if s > 0.0 && s != k * k {
                    assert!(
                        (loss.rho_second(s) - rho2).abs() <= 1e-12 * rho2.abs().max(1e-12),
                        "{loss:?} rho''({s}) = {} vs {rho2}",
                        loss.rho_second(s)
                    );
                }
                if s > 0.0 && s != k * k {
                    let h = 1e-6 * s.max(1e-3);
                    let fd = (loss.rho(s + h) - loss.rho(s - h)) / (2.0 * h);
                    assert!(
                        (fd - loss.rho_prime(s)).abs() < 1e-6,
                        "{loss:?} rho'({s}) = {} vs finite difference {fd}",
                        loss.rho_prime(s)
                    );
                }
            }
        }
    }

    #[test]
    fn validate_rejects_non_positive_loss_scales() {
        for loss in [
            RobustLoss::Huber { scale: 0.0 },
            RobustLoss::Cauchy { scale: -1.0 },
            RobustLoss::Arctan { scale: f64::NAN },
        ] {
            assert!(loss.validate().is_err(), "{loss:?}");
        }
        assert!(RobustLoss::Huber { scale: 1.0 }.validate().is_ok());
    }

    const MODELS: [CameraModelSpec; 3] = [
        CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity),
        CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
        CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug),
    ];

    fn reproj_chains() -> Vec<ReprojChain> {
        let robot = [0.0, 0.0, 0.0, 1.0, 0.1, 0.2, 0.3];
        vec![
            ReprojChain::SinglePose,
            ReprojChain::TwoSe3,
            ReprojChain::Rig,
            ReprojChain::Handeye {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeInHand,
            },
            ReprojChain::HandeyeRobotDelta {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeToHand,
            },
        ]
    }

    fn laser_chains() -> Vec<LaserChain> {
        let robot = [0.0, 0.0, 0.0, 1.0, 0.1, 0.2, 0.3];
        vec![
            LaserChain::SinglePose,
            LaserChain::Rig,
            LaserChain::RigHandeye {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeToHand,
            },
            LaserChain::RigHandeyeRobotDelta {
                base_se3_gripper: robot,
                mode: HandeyeMode::EyeToHand,
            },
        ]
    }

    /// Adds the param blocks for `layout` to `ir` and returns their ids.
    fn add_blocks_for_layout(ir: &mut ProblemIR, layout: &[ParamSlotSpec]) -> Vec<ParamId> {
        layout
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                ir.add_param_block(
                    format!("{}_{i}", slot.role),
                    slot.dim,
                    slot.manifold,
                    FixedMask::all_free(),
                    None,
                )
            })
            .collect()
    }

    #[test]
    fn camera_model_desc_block_counts() {
        assert_eq!(
            CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity).num_cam_blocks(),
            1
        );
        assert_eq!(
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity)
                .num_cam_blocks(),
            2
        );
        assert_eq!(
            CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug)
                .num_cam_blocks(),
            3
        );
    }

    #[test]
    fn reproj_layout_dims_cover_all_models_and_chains() {
        for model in MODELS {
            for chain in reproj_chains() {
                let factor = FactorKind::ReprojPoint {
                    model,
                    chain,
                    pw: [0.0; 3],
                    uv: [0.0; 2],
                    sqrt_info: ReprojSqrtInfo::IDENTITY,
                    cover: None,
                    blur: None,
                };
                let layout = factor.param_layout();
                let chain_blocks = match chain {
                    ReprojChain::SinglePose => 1,
                    ReprojChain::TwoSe3 | ReprojChain::Rig => 2,
                    ReprojChain::Handeye { .. } => 3,
                    ReprojChain::HandeyeRobotDelta { .. } => 4,
                };
                assert_eq!(layout.len(), model.num_cam_blocks() + chain_blocks);
                // Camera slots lead with the intrinsics block.
                assert_eq!(layout[0].role, "intrinsics");
                assert_eq!(layout[0].dim, 4);
                assert_eq!(factor.residual_dim(), 2);
            }
        }
    }

    #[test]
    fn laser_layout_ends_with_plane_then_optional_delta() {
        for model in MODELS {
            for chain in laser_chains() {
                let factor = FactorKind::LaserPointToPlane {
                    model,
                    chain,
                    laser_pixel: [0.0; 2],
                    w: 1.0,
                    surface: LaserSurface::Target,
                    bend: None,
                };
                let layout = factor.param_layout();
                let roles: Vec<_> = layout.iter().map(|s| s.role).collect();
                match chain {
                    LaserChain::RigHandeyeRobotDelta { .. } => {
                        assert_eq!(roles[roles.len() - 1], "robot_delta");
                        assert_eq!(roles[roles.len() - 2], "plane_distance");
                        assert_eq!(roles[roles.len() - 3], "plane_normal");
                    }
                    _ => {
                        assert_eq!(roles[roles.len() - 1], "plane_distance");
                        assert_eq!(roles[roles.len() - 2], "plane_normal");
                    }
                }
                assert_eq!(factor.residual_dim(), 1);
            }
        }
    }

    #[test]
    fn validate_accepts_descriptor_factors_for_every_model_chain_combo() {
        for model in MODELS {
            for chain in reproj_chains() {
                let factor = FactorKind::ReprojPoint {
                    model,
                    chain,
                    pw: [0.1, 0.2, 0.0],
                    uv: [320.0, 240.0],
                    sqrt_info: ReprojSqrtInfo::IDENTITY,
                    cover: None,
                    blur: None,
                };
                let mut ir = ProblemIR::new();
                let params = add_blocks_for_layout(&mut ir, &factor.param_layout());
                ir.add_residual_block(ResidualBlock {
                    params,
                    loss: RobustLoss::None,
                    residual_dim: factor.residual_dim(),
                    factor,
                });
                ir.validate().expect("well-formed descriptor IR validates");
            }
            for chain in laser_chains() {
                for laser_factor in [
                    FactorKind::LaserPointToPlane {
                        model,
                        chain,
                        laser_pixel: [100.0, 200.0],
                        w: 1.0,
                        surface: LaserSurface::Target,
                        bend: None,
                    },
                    FactorKind::LaserLineDistance {
                        model,
                        chain,
                        laser_pixel: [100.0, 200.0],
                        w: 1.0,
                        surface: LaserSurface::Target,
                        bend: None,
                    },
                ] {
                    let mut ir = ProblemIR::new();
                    let params = add_blocks_for_layout(&mut ir, &laser_factor.param_layout());
                    ir.add_residual_block(ResidualBlock {
                        params,
                        loss: RobustLoss::None,
                        residual_dim: laser_factor.residual_dim(),
                        factor: laser_factor,
                    });
                    ir.validate().expect("well-formed laser IR validates");
                }
            }
        }
    }

    /// Whitened and isotropic reprojection residuals are separate noise
    /// families, so one IR may not mix them; a non-finite `L` is rejected.
    #[test]
    fn validate_rejects_mixed_or_non_finite_reprojection_weights() {
        let ir_with = |infos: &[ReprojSqrtInfo]| {
            let mut ir = ProblemIR::new();
            for &sqrt_info in infos {
                let factor = FactorKind::ReprojPoint {
                    model: CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity),
                    chain: ReprojChain::SinglePose,
                    pw: [0.0; 3],
                    uv: [0.0; 2],
                    sqrt_info,
                    cover: None,
                    blur: None,
                };
                let params = add_blocks_for_layout(&mut ir, &factor.param_layout());
                ir.add_residual_block(ResidualBlock {
                    params,
                    loss: RobustLoss::None,
                    residual_dim: factor.residual_dim(),
                    factor,
                });
            }
            ir
        };
        let whitened = ReprojSqrtInfo::Whitened {
            upper: [2.0, 0.5, 1.0],
        };
        let ok = ir_with(&[whitened, whitened.weighted(4.0)]);
        ok.validate().unwrap();
        assert!(ok.reprojection_whitened());
        let ok = ir_with(&[ReprojSqrtInfo::IDENTITY, ReprojSqrtInfo::IDENTITY]);
        ok.validate().unwrap();
        assert!(!ok.reprojection_whitened());

        let err = ir_with(&[whitened, ReprojSqrtInfo::IDENTITY])
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("1 are, 1 are not"), "{err}");
        let err = ir_with(&[ReprojSqrtInfo::Whitened {
            upper: [f64::NAN, 0.0, 1.0],
        }])
        .validate()
        .unwrap_err()
        .to_string();
        assert!(err.contains("not finite"), "{err}");
    }

    #[test]
    fn validate_rejects_wrong_block_count() {
        let factor = FactorKind::ReprojPoint {
            model: CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
            chain: ReprojChain::SinglePose,
            pw: [0.0; 3],
            uv: [0.0; 2],
            sqrt_info: ReprojSqrtInfo::IDENTITY,
            cover: None,
            blur: None,
        };
        let mut ir = ProblemIR::new();
        let mut params = add_blocks_for_layout(&mut ir, &factor.param_layout());
        params.pop();
        ir.add_residual_block(ResidualBlock {
            params,
            loss: RobustLoss::None,
            residual_dim: factor.residual_dim(),
            factor,
        });
        let err = ir.validate().unwrap_err().to_string();
        assert!(err.contains("requires 3 params"), "unexpected error: {err}");
        assert!(
            err.contains("intrinsics, distortion"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_rejects_wrong_dim_and_manifold() {
        // Wrong distortion dim (4 instead of 5).
        let factor = FactorKind::ReprojPoint {
            model: CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity),
            chain: ReprojChain::SinglePose,
            pw: [0.0; 3],
            uv: [0.0; 2],
            sqrt_info: ReprojSqrtInfo::IDENTITY,
            cover: None,
            blur: None,
        };
        let mut ir = ProblemIR::new();
        let cam = ir.add_param_block("k", 4, ManifoldKind::Euclidean, FixedMask::all_free(), None);
        let dist = ir.add_param_block("d", 4, ManifoldKind::Euclidean, FixedMask::all_free(), None);
        let pose = ir.add_param_block("p", 7, ManifoldKind::SE3, FixedMask::all_free(), None);
        ir.add_residual_block(ResidualBlock {
            params: vec![cam, dist, pose],
            loss: RobustLoss::None,
            residual_dim: factor.residual_dim(),
            factor,
        });
        let err = ir.validate().unwrap_err().to_string();
        assert!(err.contains("distortion"), "unexpected error: {err}");

        // Wrong plane-normal manifold (Euclidean instead of S2).
        let factor = FactorKind::LaserPointToPlane {
            model: CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug),
            chain: LaserChain::SinglePose,
            laser_pixel: [0.0; 2],
            w: 1.0,
            surface: LaserSurface::Target,
            bend: None,
        };
        let mut ir = ProblemIR::new();
        let layout = factor.param_layout();
        let params: Vec<_> = layout
            .iter()
            .map(|slot| {
                let manifold = if slot.role == "plane_normal" {
                    ManifoldKind::Euclidean
                } else {
                    slot.manifold
                };
                ir.add_param_block(slot.role, slot.dim, manifold, FixedMask::all_free(), None)
            })
            .collect();
        ir.add_residual_block(ResidualBlock {
            params,
            loss: RobustLoss::None,
            residual_dim: factor.residual_dim(),
            factor,
        });
        let err = ir.validate().unwrap_err().to_string();
        assert!(err.contains("plane_normal"), "unexpected error: {err}");
    }

    #[test]
    fn validate_rejects_nan_bound() {
        // A NaN bound must be rejected: `NaN <= upper` and `lower <= NaN` are
        // both false, so a naive `lower > upper` guard would silently accept it
        // and feed NaN limits into the solver. The validator explicitly rejects
        // NaN (regression for the `ensure!` → typed-error migration).
        for (lower, upper) in [(f64::NAN, 1.0), (0.0, f64::NAN)] {
            let mut ir = ProblemIR::new();
            ir.add_param_block(
                "k",
                4,
                ManifoldKind::Euclidean,
                FixedMask::all_free(),
                Some(vec![Bound {
                    idx: 0,
                    lower,
                    upper,
                }]),
            );
            let err = ir.validate().unwrap_err().to_string();
            assert!(
                err.contains("bound"),
                "NaN bound ({lower}, {upper}) not rejected: {err}"
            );
        }
    }
}
