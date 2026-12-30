//! The uncertainty of a calibration result's estimated parameters.
//!
//! A result's [`Uncertainty`] is the first-order covariance of the parameters
//! the final solve estimated, evaluated at the solution. Parameters are named
//! by labels such as `fx`, `k1`, `tilt_x` or, in multi-camera results,
//! `cam1.fx`. A pose's six labels end in `rx, ry, rz` (rotation, radians) and
//! `tx, ty, tz` (translation, metres): the right perturbation `T · Exp(δ)`,
//! so both are expressed in the pose's source frame (the target frame for
//! `cam_se3_target`).
//!
//! The covariance is conditional on every parameter the solve held fixed
//! ([`ParameterCovariance::fixed`]): it does not include their uncertainty.
//! Per-view parameters (a view's target pose, its robot-pose correction) are
//! reported as one block per view, without their correlation with the
//! shared parameters.

use serde::{Deserialize, Serialize};

/// The uncertainty of a result's estimated parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Uncertainty {
    /// The covariance of the estimated parameters.
    Available(ParameterCovariance),
    /// No covariance, for the reason given.
    Unavailable {
        /// Why the covariance is not available.
        reason: UncertaintyUnavailable,
    },
}

impl Default for Uncertainty {
    /// Unavailable, not computed: the state of a result loaded from a file
    /// written without uncertainty.
    fn default() -> Self {
        Self::Unavailable {
            reason: UncertaintyUnavailable::NotComputed,
        }
    }
}

impl Uncertainty {
    /// The covariance, if available.
    pub fn covariance(&self) -> Option<&ParameterCovariance> {
        match self {
            Self::Available(covariance) => Some(covariance),
            Self::Unavailable { .. } => None,
        }
    }
}

/// Why a result has no covariance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum UncertaintyUnavailable {
    /// The solve stopped on its iteration budget, short of a minimum.
    NotConverged,
    /// The data does not determine these parameters (or combinations of
    /// them): too few or too similar views, or a free gauge.
    RankDeficient {
        /// Labels of the parameters involved.
        unobservable: Vec<String>,
    },
    /// These parameters ended on a bound, where a Gaussian covariance does
    /// not describe them.
    AtBound {
        /// Labels of the parameters on a bound.
        labels: Vec<String>,
    },
    /// No more observations than estimated parameters.
    NoRedundancy,
    /// The result was produced or stored without uncertainty.
    NotComputed,
    /// The result depends on a calibration that has no covariance, or none
    /// for the cameras it uses (a laser calibration that held the cameras'
    /// intrinsics fixed), so a covariance from the result's own observations
    /// would leave out the calibration's share.
    CalibrationWithoutCovariance,
}

/// The covariance of a result's estimated parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct ParameterCovariance {
    /// Labels of the shared parameters, in the order of `covariance`.
    pub labels: Vec<String>,
    /// Covariance of the shared parameters: one row per label, symmetric.
    pub covariance: Vec<Vec<f64>>,
    /// Per-view parameters, one block per view that has free ones.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<ViewCovariance>,
    /// Labels of the parameters held fixed. The covariance is conditional on
    /// them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fixed: Vec<String>,
    /// The noise level of each kind of residual, estimated from the
    /// residuals at the solution.
    pub noise: Vec<ResidualNoise>,
    /// Number of scalar residuals, priors included.
    pub num_residuals: usize,
    /// Residuals minus estimated parameters.
    pub dof: usize,
    /// How many times the variance of the shared parameters across views
    /// exceeds what the residual noise predicts, measured by leaving out one
    /// view at a time. The residual noise model takes every corner's error
    /// as independent; errors shared by a view's corners (a lens model or
    /// target that does not fit exactly, a detector bias) are not in it, and
    /// on real images make the estimate vary between view sets several
    /// times more than predicted. `covariance` and `views` are already
    /// scaled by it. `None` when the views scatter no more than the noise
    /// predicts (within the scatter's own sampling noise, at 97.5 %), and
    /// below six views.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_scatter: Option<f64>,
    /// The view scatter of each group of parameters (the cameras, the rig's
    /// extrinsics, the hand-eye, the laser planes): which of them scatter,
    /// where `view_scatter` is one mean over all. A diagnostic:
    /// `covariance` is scaled by `view_scatter` alone. Empty when the result
    /// has fewer than two groups, below six views, and for a covariance
    /// derived from several solves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub view_scatter_groups: Vec<GroupScatter>,
    /// The a-posteriori variance factor `c` of a covariance from one
    /// residual family with an estimated noise level and no prior:
    /// `covariance = view_scatter · c · (JᵀJ)⁻¹`, `J` the Jacobian of the
    /// residuals (whitened by their stated covariances, when they have
    /// them). Under least squares `c` is `σ̂²`, the residuals' sum of squares
    /// per degree of freedom (px², or dimensionless for whitened residuals);
    /// under a robust loss, the sandwich's `E[ψ²] · m/(m − n) / E[ψ′]²`
    /// (`m` residuals, `n` estimated parameters). It puts two
    /// solves of nested data on one noise level. `None` when the covariance
    /// combines residual families, stated priors or another calibration's
    /// share, or was derived from several solves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_factor: Option<f64>,
    /// How far the error of the shared parameters is predicted to depart
    /// from `covariance` once its second-order term is counted. `None` when
    /// the result has no shared parameters or more than 64 (the prediction
    /// costs `s (s + 1)` residual evaluations for `s` of them), its data is
    /// noise-free, or the covariance was derived from others rather than
    /// from one solve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_order: Option<SecondOrderError>,
}

/// The error of a result's shared parameters at second order, against
/// their covariance.
///
/// The covariance is the first-order error: linear in the noise. Where the
/// views pin a combination of parameters down only through large errors of
/// others that cancel in it (centred, mildly tilted views leave a camera's
/// rotation and its principal point to trade off this way), the error's
/// second-order term, quadratic in the noise, can exceed the first along
/// that combination while every parameter's own σ still holds. A consumer
/// that takes the whole covariance as a Gaussian (a prior, a test of two
/// calibrations against each other) then trusts the combination too much.
///
/// The prediction comes from the residuals' curvature along simulated
/// first-order errors, at the result's own noise level; it grows with the
/// noise's variance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct SecondOrderError {
    /// The predicted scatter of the worst combination of the shared
    /// parameters, over the σ the covariance states for it: 1 when the
    /// first order describes the error, 3 when the error there is three
    /// times its stated σ.
    pub max_scatter_ratio: f64,
    /// The predicted mean normalized estimation error squared of the shared
    /// parameters (`eᵀ Σ⁻¹ e`), per parameter: 1 when the first order
    /// describes the error.
    pub nees_ratio: f64,
    /// The worst combination, `Σ wᵢ pᵢ / σᵢ` over the shared parameters
    /// `pᵢ`: its largest terms, by decreasing magnitude of the weight `wᵢ`
    /// (the largest +1, the others down to a quarter of it, at most six).
    pub combination: Vec<CombinationTerm>,
}

impl SecondOrderError {
    /// A second-order prediction from its scatter ratio, NEES ratio and worst
    /// combination.
    pub fn new(max_scatter_ratio: f64, nees_ratio: f64, combination: Vec<CombinationTerm>) -> Self {
        Self {
            max_scatter_ratio,
            nees_ratio,
            combination,
        }
    }
}

/// One term of a combination of parameters: a parameter and its weight, in
/// units of the parameter's σ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct CombinationTerm {
    /// The parameter's label.
    pub label: String,
    /// The weight of `parameter / σ(parameter)` in the combination, in
    /// `[-1, 1]` with the largest term at +1. Terms of equal weight and
    /// opposite sign are a difference the combination measures.
    pub weight: f64,
}

impl CombinationTerm {
    /// The term `weight · label / σ(label)`.
    pub fn new(label: impl Into<String>, weight: f64) -> Self {
        Self {
            label: label.into(),
            weight,
        }
    }
}

/// A group of a result's shared parameters that is likely to scatter alike.
/// Its order is the order of the groups in
/// [`ParameterCovariance::view_scatter_groups`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ParameterGroup {
    /// The cameras' own parameters, all cameras together: intrinsics,
    /// distortion and sensor tilt, with a blur shift or a target cover's
    /// thickness where they are estimated.
    Camera,
    /// The cameras' poses in the rig.
    RigExtrinsics,
    /// The hand-eye and the target's pose on the robot's side. They are one
    /// group: a robot pose sees only their product, so their errors nearly
    /// cancel there.
    HandEye,
    /// The laser planes, with their bend or shape.
    LaserPlane,
}

/// The view scatter of one group of parameters.
///
/// The covariance is scaled by one factor for all parameters, so where the
/// groups scatter differently it overstates the σ of some and understates
/// others': by `√(view_scatter / total)`, averaged over the group (a `None`
/// counts as 1). The ratios are not factors to rescale the
/// covariance with. Errors of different groups cancel in the quantities a
/// calibration is used for (a principal point's against a camera's rotation
/// in the rig), and scaling each group's rows and columns by its own factor
/// undoes that.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct GroupScatter {
    /// The group.
    pub group: ParameterGroup,
    /// Labels of its parameters.
    pub labels: Vec<String>,
    /// How many times the variance of the group's parameters across views
    /// exceeds what the residual noise predicts, as
    /// [`ParameterCovariance::view_scatter`] measures it for all of them.
    /// `None` when not significantly more (at 97.5 %).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<f64>,
    /// The same for the part of the group's error that does not follow from
    /// the groups listed before it. A hand-eye with a `total` of 7 and no
    /// `added` scatters only because the cameras' parameters do. `None` when
    /// not significantly more than predicted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub added: Option<f64>,
}

impl GroupScatter {
    /// The scatter of the parameters `labels` of `group`.
    pub fn new(
        group: ParameterGroup,
        labels: Vec<String>,
        total: Option<f64>,
        added: Option<f64>,
    ) -> Self {
        Self {
            group,
            labels,
            total,
            added,
        }
    }
}

impl ParameterCovariance {
    /// The covariance `covariance` of the shared parameters `labels`, with
    /// the residual noise `noise`, `num_residuals` scalar residuals and `dof`
    /// degrees of freedom. No per-view blocks, no fixed parameters, no view
    /// scatter, no variance factor and no second-order prediction; set those
    /// fields to add them.
    pub fn new(
        labels: Vec<String>,
        covariance: Vec<Vec<f64>>,
        noise: Vec<ResidualNoise>,
        num_residuals: usize,
        dof: usize,
    ) -> Self {
        Self {
            labels,
            covariance,
            views: Vec::new(),
            fixed: Vec::new(),
            noise,
            num_residuals,
            dof,
            view_scatter: None,
            view_scatter_groups: Vec::new(),
            variance_factor: None,
            second_order: None,
        }
    }

    /// Position of `label` among the shared parameters.
    pub fn index(&self, label: &str) -> Option<usize> {
        self.labels.iter().position(|l| l == label)
    }

    /// Standard deviation of a shared parameter.
    pub fn std_dev(&self, label: &str) -> Option<f64> {
        let i = self.index(label)?;
        let var = self.covariance.get(i)?.get(i).copied()?;
        Some(var.max(0.0).sqrt())
    }

    /// Correlation coefficient of two shared parameters, in `[-1, 1]`.
    pub fn correlation(&self, a: &str, b: &str) -> Option<f64> {
        let (i, j) = (self.index(a)?, self.index(b)?);
        let vii = self.covariance.get(i)?.get(i).copied()?;
        let vjj = self.covariance.get(j)?.get(j).copied()?;
        let vij = self.covariance.get(i)?.get(j).copied()?;
        let denom = (vii * vjj).sqrt();
        (denom > 0.0).then(|| (vij / denom).clamp(-1.0, 1.0))
    }
}

/// The covariance of one view's own parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct ViewCovariance {
    /// View index, as in the result's per-view lists.
    pub view: usize,
    /// Labels of the view's parameters, e.g. `cam_se3_target.rx`.
    pub labels: Vec<String>,
    /// Their covariance: one row per label, symmetric.
    pub covariance: Vec<Vec<f64>>,
}

impl ViewCovariance {
    /// The covariance `covariance` of view `view`'s parameters `labels`.
    pub fn new(view: usize, labels: Vec<String>, covariance: Vec<Vec<f64>>) -> Self {
        Self {
            view,
            labels,
            covariance,
        }
    }
}

/// The estimated noise level of one kind of residual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct ResidualNoise {
    /// The kind of residual.
    pub kind: ResidualKind,
    /// The noise level, in the residual kind's unit or, for residuals
    /// whitened by stated per-point covariances, as the dimensionless
    /// `σ̂₀`.
    #[serde(flatten)]
    pub level: NoiseLevel,
    /// Number of scalar residuals of this kind.
    pub count: usize,
    /// The camera, for a result that estimates each camera's noise apart
    /// (the rig laserline, which solves each camera's plane on its own);
    /// `None` for one level shared by every camera.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<usize>,
}

impl ResidualNoise {
    /// The noise level `level` of `count` scalar residuals of kind `kind`,
    /// shared by every camera; set [`camera`](Self::camera) for a per-camera
    /// level.
    pub fn new(kind: ResidualKind, level: NoiseLevel, count: usize) -> Self {
        Self {
            kind,
            level,
            count,
            camera: None,
        }
    }
}

/// The estimated noise level of one kind of residual: the
/// Gaussian-equivalent standard deviation of one scalar residual (one pixel
/// axis for reprojection), from the median absolute residual so that
/// outliers do not inflate it.
///
/// In JSON it is one key of the [`ResidualNoise`] entry: `sigma` or
/// `sigma0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub enum NoiseLevel {
    /// `σ̂` in the residual kind's unit: pixels for reprojection and the
    /// laser line, metres for the laser plane.
    #[serde(rename = "sigma")]
    Sigma(f64),
    /// `σ̂₀` of residuals whitened by their stated per-point covariances:
    /// dimensionless, the square root of the a-posteriori variance factor.
    /// About 1 when the stated covariances describe the noise; 2 means the
    /// actual noise is twice what they state.
    #[serde(rename = "sigma0")]
    Sigma0(f64),
}

impl NoiseLevel {
    /// The value, in whichever unit the variant states.
    pub fn value(&self) -> f64 {
        match *self {
            NoiseLevel::Sigma(v) | NoiseLevel::Sigma0(v) => v,
        }
    }

    /// Whether the residuals were whitened by stated covariances.
    pub fn is_whitened(&self) -> bool {
        matches!(self, NoiseLevel::Sigma0(_))
    }
}

/// A kind of residual, which sets its unit.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ResidualKind {
    /// Target reprojection error, pixels.
    Reprojection,
    /// Laser point-to-plane distance, metres.
    LaserPlane,
    /// Laser line distance in the image, pixels.
    LaserLine,
    /// A residual family of a problem built with the optimization crate's
    /// `problem` builder, by its name; its unit is that of the residual.
    Custom(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ParameterCovariance {
        ParameterCovariance {
            labels: vec!["fx".into(), "cx".into()],
            covariance: vec![vec![4.0, -1.2], vec![-1.2, 1.0]],
            views: vec![ViewCovariance {
                view: 0,
                labels: vec!["cam_se3_target.tz".into()],
                covariance: vec![vec![1e-8]],
            }],
            fixed: vec!["k3".into()],
            noise: vec![ResidualNoise {
                kind: ResidualKind::Reprojection,
                level: NoiseLevel::Sigma(0.2),
                count: 400,
                camera: None,
            }],
            num_residuals: 400,
            dof: 380,
            view_scatter: Some(3.5),
            view_scatter_groups: Vec::new(),
            variance_factor: None,
            second_order: Some(SecondOrderError {
                max_scatter_ratio: 2.1,
                nees_ratio: 1.3,
                combination: vec![CombinationTerm {
                    label: "cx".into(),
                    weight: 1.0,
                }],
            }),
        }
    }

    #[test]
    fn std_dev_and_correlation_read_the_matrix() {
        let c = sample();
        assert_eq!(c.std_dev("fx"), Some(2.0));
        assert!((c.correlation("fx", "cx").unwrap() + 0.6).abs() < 1e-12);
        assert_eq!(c.std_dev("fy"), None);
    }

    #[test]
    fn serializes_with_a_status_tag() {
        let json = serde_json::to_value(Uncertainty::Available(sample())).unwrap();
        assert_eq!(json["status"], "available");
        assert_eq!(json["labels"][0], "fx");
        let back: Uncertainty = serde_json::from_value(json).unwrap();
        assert_eq!(back, Uncertainty::Available(sample()));

        let unavailable = Uncertainty::Unavailable {
            reason: UncertaintyUnavailable::RankDeficient {
                unobservable: vec!["cx".into()],
            },
        };
        let json = serde_json::to_value(&unavailable).unwrap();
        assert_eq!(json["status"], "unavailable");
        assert_eq!(json["reason"]["kind"], "rank_deficient");
        assert_eq!(
            serde_json::from_value::<Uncertainty>(json).unwrap(),
            unavailable
        );
    }

    #[test]
    fn group_scatter_roundtrips_and_is_absent_when_empty() {
        let mut c = sample();
        c.view_scatter_groups = vec![
            GroupScatter::new(
                ParameterGroup::Camera,
                vec!["fx".into()],
                Some(9.0),
                Some(9.0),
            ),
            GroupScatter::new(
                ParameterGroup::HandEye,
                vec!["gripper_se3_cam.tz".into()],
                Some(2.0),
                None,
            ),
        ];
        let json = serde_json::to_value(&c).unwrap();
        assert_eq!(
            json["view_scatter_groups"][1],
            serde_json::json!({
                "group": "hand_eye",
                "labels": ["gripper_se3_cam.tz"],
                "total": 2.0
            })
        );
        assert_eq!(
            serde_json::from_value::<ParameterCovariance>(json).unwrap(),
            c
        );
        let json = serde_json::to_value(sample()).unwrap();
        assert!(json.get("view_scatter_groups").is_none());
    }

    /// A pixel level keeps its `sigma` key; a whitened one is `sigma0`, so a
    /// reader cannot take one for the other.
    #[test]
    fn noise_level_is_keyed_by_its_unit() {
        let pixel = ResidualNoise {
            kind: ResidualKind::Reprojection,
            level: NoiseLevel::Sigma(0.25),
            count: 10,
            camera: None,
        };
        let json = serde_json::to_value(&pixel).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"kind": "reprojection", "sigma": 0.25, "count": 10})
        );
        assert_eq!(
            serde_json::from_value::<ResidualNoise>(json).unwrap(),
            pixel
        );

        let whitened = ResidualNoise {
            level: NoiseLevel::Sigma0(1.04),
            camera: Some(1),
            ..pixel
        };
        let json = serde_json::to_value(&whitened).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"kind": "reprojection", "sigma0": 1.04, "count": 10, "camera": 1})
        );
        let back = serde_json::from_value::<ResidualNoise>(json).unwrap();
        assert_eq!(back, whitened);
        assert!(back.level.is_whitened());
        assert_eq!(back.level.value(), 1.04);
    }

    #[test]
    fn default_is_not_computed() {
        assert_eq!(
            Uncertainty::default(),
            Uncertainty::Unavailable {
                reason: UncertaintyUnavailable::NotComputed
            }
        );
    }
}
