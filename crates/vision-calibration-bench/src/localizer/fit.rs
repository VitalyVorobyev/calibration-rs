//! Calibrate a subset of a dataset's views the way the bench calibrates the
//! entry, and keep what the held-out tests need.

use anyhow::{Context, Result};
use vision_calibration::common::{HandeyeSolution, IntrinsicsManualInit, RigIntrinsicsManualInit};
use vision_calibration::device_seed::{DeviceSpec, scheimpflug_seed};
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, step_init, step_optimize};
use vision_calibration::rig_extrinsics::{
    RigExtrinsicsProblem, step_intrinsics_init_all, step_intrinsics_optimize_all, step_rig_init,
    step_rig_optimize,
};
use vision_calibration::rig_handeye::{
    RigHandeyeProblem, step_handeye_init as rh_handeye_init,
    step_handeye_optimize as rh_handeye_optimize,
    step_intrinsics_init_all_with_seed as rh_intrinsics_init_all_with_seed,
    step_intrinsics_optimize_all as rh_intrinsics_optimize_all, step_rig_init as rh_rig_init,
    step_rig_optimize as rh_rig_optimize,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration::single_cam_handeye::{
    SingleCamHandeyeInput, SingleCamHandeyeProblem, SingleCamHandeyeSolution, step_handeye_init,
    step_handeye_optimize, step_intrinsics_init, step_intrinsics_optimize,
};
use vision_calibration_core::{
    CameraModel, CameraParams, Iso3, NoMeta, PlanarDataset, RigDataset, RigView, RigViewObs,
    Uncertainty, View,
};
use vision_calibration_dataset::{DatasetSpec, ProblemKind};
use vision_calibration_optim::RobotPoseMeta;

use super::data::StudyView;
use crate::manifest::resolve_against;
use crate::registry::BenchEntry;
use crate::run::solve_scheimpflug_seeded;
use crate::run::tier_b::{
    planar_intrinsics_config, rig_extrinsics_config, rig_handeye_config,
    rig_handeye_intrinsics_seed, single_cam_handeye_config,
};

/// What an entry's calibration needs besides the views: its seeds.
pub struct FitContext<'a> {
    entry: &'a BenchEntry,
    planar_seed: Option<IntrinsicsManualInit>,
    rig_seed: RigIntrinsicsManualInit,
}

impl<'a> FitContext<'a> {
    /// The seeds of `entry` (manifest `spec`): a Scheimpflug planar entry's
    /// device-spec seed, a rig hand-eye entry's intrinsics seed.
    pub fn new(entry: &'a BenchEntry, spec: &DatasetSpec) -> Result<Self> {
        // The held-out scoring (`pose`) predicts each corner where its
        // point projects: a cover's refraction or a blur-coupled shift
        // would be scored as error.
        let target = match entry.problem {
            ProblemKind::PlanarIntrinsics => planar_intrinsics_config(entry).target,
            ProblemKind::RigExtrinsics => rig_extrinsics_config(entry).target,
            ProblemKind::RigHandeye => rig_handeye_config(entry).target,
            _ => Default::default(),
        };
        let planar_target = entry
            .planar_intrinsics
            .as_ref()
            .and_then(|o| o.target.as_ref());
        if spec.target_cover.is_some()
            || !target.is_default()
            || planar_target.is_some_and(|t| !t.is_default())
        {
            anyhow::bail!(
                "entry `{}`: the localizer study does not model a target cover or a blur shift",
                entry.id
            );
        }
        let planar_seed = if entry.is_scheimpflug_planar() {
            let rel = entry
                .device_spec
                .as_ref()
                .context("a Scheimpflug planar entry needs `device_spec`")?;
            let device = DeviceSpec::from_path(&resolve_against(&entry.data_root, rel))
                .context("load device spec")?;
            let camera = &spec.cameras.first().context("no camera")?.id;
            Some(scheimpflug_seed(&device, camera).context("device-spec seed")?)
        } else {
            None
        };
        let rig_seed = if entry.problem == ProblemKind::RigHandeye {
            rig_handeye_intrinsics_seed(entry, spec)?
        } else {
            RigIntrinsicsManualInit::default()
        };
        Ok(Self {
            entry,
            planar_seed,
            rig_seed,
        })
    }
}

/// How a robot dataset's hand-eye places the rig at a gripper pose.
#[derive(Debug, Clone, Copy)]
pub enum RobotChain {
    /// The rig on the gripper, the target in the base frame.
    EyeInHand {
        /// `gripper_se3_rig`.
        gripper_se3_rig: Iso3,
        /// `base_se3_target`.
        base_se3_target: Iso3,
    },
    /// The rig in the base frame, the target on the gripper.
    EyeToHand {
        /// `rig_se3_base`.
        rig_se3_base: Iso3,
        /// `gripper_se3_target`.
        gripper_se3_target: Iso3,
    },
}

impl RobotChain {
    /// The target's pose in the rig at gripper pose `base_se3_gripper`.
    pub fn rig_se3_target(&self, base_se3_gripper: &Iso3) -> Iso3 {
        match self {
            Self::EyeInHand {
                gripper_se3_rig,
                base_se3_target,
            } => (base_se3_gripper * gripper_se3_rig).inverse() * base_se3_target,
            Self::EyeToHand {
                rig_se3_base,
                gripper_se3_target,
            } => rig_se3_base * base_se3_gripper * gripper_se3_target,
        }
    }

    /// The hand-eye transform itself (`gripper_se3_rig` or `rig_se3_base`).
    pub fn handeye(&self) -> Iso3 {
        match self {
            Self::EyeInHand {
                gripper_se3_rig, ..
            } => *gripper_se3_rig,
            Self::EyeToHand { rig_se3_base, .. } => *rig_se3_base,
        }
    }
}

/// A calibration: the cameras, where they sit in the rig, the hand-eye.
pub struct Fitted {
    /// Per camera, its parameters.
    pub cameras: Vec<CameraParams>,
    /// Per camera, its built model.
    pub models: Vec<CameraModel>,
    /// Per camera, `cam_se3_rig` (identity for a single camera).
    pub cam_se3_rig: Vec<Iso3>,
    /// The hand-eye of a robot dataset.
    pub robot: Option<RobotChain>,
    /// The estimate's covariance, as the calibration reports it.
    pub uncertainty: Uncertainty,
}

impl Fitted {
    /// Standard deviation of camera `c`'s `name` (`fx`, `cx`, ...) from the
    /// reported covariance (labels `name` for one camera, `cam{c}.name` for
    /// several).
    pub fn sigma(&self, c: usize, name: &str) -> Option<f64> {
        let Uncertainty::Available(cov) = &self.uncertainty else {
            return None;
        };
        cov.std_dev(&format!("cam{c}.{name}")).or_else(|| {
            (self.cameras.len() == 1)
                .then(|| cov.std_dev(name))
                .flatten()
        })
    }
}

/// Calibrate `views` of a `problem` dataset with `num_cameras` cameras.
pub fn fit(
    ctx: &FitContext<'_>,
    problem: ProblemKind,
    num_cameras: usize,
    views: &[&StudyView],
) -> Result<Fitted> {
    let entry = ctx.entry;
    let (cameras, cam_se3_rig, robot, uncertainty) = match problem {
        ProblemKind::PlanarIntrinsics => {
            let dataset = PlanarDataset::new(
                views
                    .iter()
                    .filter_map(|v| v.cameras[0].clone())
                    .map(|obs| View::new(obs, NoMeta))
                    .collect(),
            )?;
            let camera = if let Some(seed) = &ctx.planar_seed {
                let target = entry
                    .planar_intrinsics
                    .as_ref()
                    .and_then(|o| o.target.clone())
                    .unwrap_or_default();
                solve_scheimpflug_seeded(
                    dataset,
                    seed.clone(),
                    &entry.id,
                    entry.solver_backend(),
                    target,
                )?
                .export
            } else {
                let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
                session.set_config(planar_intrinsics_config(entry))?;
                session.set_input(dataset)?;
                step_init(&mut session, None)?;
                step_optimize(&mut session, None)?;
                session.export()?
            };
            (
                vec![camera.camera],
                vec![Iso3::identity()],
                None,
                camera.uncertainty,
            )
        }
        ProblemKind::SingleCamHandeye => {
            let input = SingleCamHandeyeInput::new(
                views
                    .iter()
                    .filter_map(|v| {
                        let obs = v.cameras[0].clone()?;
                        Some(View::new(obs, RobotPoseMeta::new(v.robot?)))
                    })
                    .collect(),
            )?;
            let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
            session.set_config(single_cam_handeye_config(entry))?;
            session.set_input(input)?;
            step_intrinsics_init(&mut session, None)?;
            step_intrinsics_optimize(&mut session, None)?;
            step_handeye_init(&mut session, None)?;
            step_handeye_optimize(&mut session, None)?;
            let export = session.export()?;
            let chain = match export.handeye {
                SingleCamHandeyeSolution::EyeInHand {
                    gripper_se3_cam,
                    base_se3_target,
                } => RobotChain::EyeInHand {
                    gripper_se3_rig: gripper_se3_cam,
                    base_se3_target,
                },
                SingleCamHandeyeSolution::EyeToHand {
                    cam_se3_base,
                    gripper_se3_target,
                } => RobotChain::EyeToHand {
                    rig_se3_base: cam_se3_base,
                    gripper_se3_target,
                },
            };
            (
                vec![export.camera],
                vec![Iso3::identity()],
                Some(chain),
                export.uncertainty,
            )
        }
        ProblemKind::RigExtrinsics => {
            let dataset = RigDataset::new(
                views
                    .iter()
                    .map(|v| RigView::new(RigViewObs::new(v.cameras.clone()), NoMeta))
                    .collect(),
                num_cameras,
            )?;
            let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
            session.set_config(rig_extrinsics_config(entry))?;
            session.set_input(dataset)?;
            step_intrinsics_init_all(&mut session, None)?;
            step_intrinsics_optimize_all(&mut session, None)?;
            step_rig_init(&mut session, None)?;
            step_rig_optimize(&mut session, None)?;
            let export = session.export()?;
            (export.cameras, export.cam_se3_rig, None, export.uncertainty)
        }
        ProblemKind::RigHandeye => {
            let dataset = RigDataset::new(
                views
                    .iter()
                    .filter_map(|v| {
                        Some(RigView::new(
                            RigViewObs::new(v.cameras.clone()),
                            RobotPoseMeta::new(v.robot?),
                        ))
                    })
                    .collect(),
                num_cameras,
            )?;
            let mut session = CalibrationSession::<RigHandeyeProblem>::new();
            session.set_config(rig_handeye_config(entry))?;
            session.set_input(dataset)?;
            rh_intrinsics_init_all_with_seed(&mut session, ctx.rig_seed.clone(), None)?;
            rh_intrinsics_optimize_all(&mut session, None)?;
            rh_rig_init(&mut session, None)?;
            rh_rig_optimize(&mut session, None)?;
            rh_handeye_init(&mut session, None)?;
            rh_handeye_optimize(&mut session, None)?;
            let export = session.export()?;
            let chain = match export.handeye {
                HandeyeSolution::EyeInHand {
                    gripper_se3_rig,
                    base_se3_target,
                } => RobotChain::EyeInHand {
                    gripper_se3_rig,
                    base_se3_target,
                },
                HandeyeSolution::EyeToHand {
                    rig_se3_base,
                    gripper_se3_target,
                } => RobotChain::EyeToHand {
                    rig_se3_base,
                    gripper_se3_target,
                },
            };
            (
                export.cameras,
                export.cam_se3_rig,
                Some(chain),
                export.uncertainty,
            )
        }
        other => anyhow::bail!("the localizer study does not cover {other:?}"),
    };
    let models = cameras
        .iter()
        .map(CameraParams::build)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Fitted {
        cameras,
        models,
        cam_se3_rig,
        robot,
        uncertainty,
    })
}
