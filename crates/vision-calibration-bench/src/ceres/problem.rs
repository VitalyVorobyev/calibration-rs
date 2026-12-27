//! The bundle adjustments the comparison solves, and the file that hands one
//! to the Ceres program.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use nalgebra::{Translation3, UnitQuaternion, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::sync::{Arc, Mutex};
use vision_calibration::core::{
    CameraParams, CorrespondenceView, Iso3, NoMeta, PlanarDataset, RigDataset, RigView, RigViewObs,
    ScheimpflugParams, SensorKind, SensorParams,
};
use vision_calibration::planar_intrinsics as planar;
use vision_calibration::rig_extrinsics as rig;
use vision_calibration::rig_handeye as rig_he;
use vision_calibration::session::{CalibrationSession, ProblemType};
use vision_calibration::single_cam_handeye as cam_he;
use vision_calibration::synthetic::noise::UniformPixelNoise;
use vision_calibration::synthetic::planar::{grid_points, project_views_noisy};
use vision_calibration::synthetic::poses::{
    centered_board_poses, make_iso, rig_layout, seeded_board_pose_specs,
};
use vision_calibration_core::{
    BrownConrady5, DistortionParams, FxFyCxCy, ProjectionParams, RunControl, Uncertainty,
};
use vision_calibration_optim::{
    BackendSolveOptions, HandeyeDataset, HandeyeMode, HandeyeParams, HandeyeSolution,
    HandeyeSolveOptions, PlanarIntrinsicsParams, PlanarIntrinsicsSolveOptions, RigExtrinsicsParams,
    RigExtrinsicsSolveOptions, RobotPoseMeta, SolveReport, SolveTermination, optimize_handeye,
    optimize_planar_intrinsics, optimize_planar_intrinsics_warm_start, optimize_rig_extrinsics,
    optimize_rig_extrinsics_warm_start,
};

use crate::suite::{ProblemInput, Suite, load_observations};

/// The free parameters of a camera with a straight sensor, in the order of
/// the Ceres program's camera block; `k3` is held at zero.
const BROWN_CONRADY: [&str; 8] = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"];
/// The same for a tilted sensor; `k3`, `p1` and `p2` are held at zero.
const TILTED: [&str; 8] = ["fx", "fy", "cx", "cy", "k1", "k2", "tilt_x", "tilt_y"];

/// One problem of the comparison.
pub(super) struct Case {
    /// The suite entry, or the synthetic scene's name.
    pub id: &'static str,
    /// What is adjusted.
    pub description: &'static str,
    pub problem: BundleAdjustment,
}

/// A bundle adjustment: its observations and initial values. Plain least
/// squares without bounds; the camera parameters held are the library's
/// defaults, and camera 0's frame is the rig's.
#[derive(Clone)]
pub(super) enum BundleAdjustment {
    /// One camera and its pose in every view.
    Camera(PlanarDataset, PlanarIntrinsicsParams),
    /// A rig's cameras, their poses in it and its pose in every view.
    Rig(RigDataset<NoMeta>, RigExtrinsicsParams),
    /// The cameras of a rig on a robot, their poses in it, the hand-eye
    /// transform and the target's pose.
    Handeye(HandeyeDataset, HandeyeParams),
}

/// A solve by the library.
pub(super) struct Solved {
    /// From the call to the end of the last iteration.
    pub time: Duration,
    pub report: SolveReport,
    cameras: Vec<CameraParams>,
    /// The uncertainty, when asked for.
    uncertainty: Uncertainty,
}

/// The comparison's problems, smallest camera setup first.
///
/// The suite entries start where the calibration workflow starts its last
/// solve, from the stages before it.
pub(super) fn cases(suite: &Suite) -> Result<Vec<Case>> {
    let input = |id: &str| load_observations(suite, id).map(|set| set.input);
    Ok(vec![
        Case {
            id: "stereo_left",
            description: "One camera",
            problem: camera(input("stereo_left")?)?,
        },
        Case {
            id: "stereo_rig",
            description: "Two-camera rig",
            problem: stereo(input("stereo_rig")?)?,
        },
        Case {
            id: "kuka_1",
            description: "One camera on a robot",
            problem: camera_on_robot(input("kuka_1")?)?,
        },
        Case {
            id: "ds8",
            description: "Three-camera rig on a robot",
            problem: rig_on_robot(input("ds8")?)?,
        },
        Case {
            id: "synthetic",
            description: "Six-camera rig, tilted sensors (synthetic)",
            problem: synthetic_rig()?,
        },
    ])
}

/// A value of the session's state, by its name in the session file.
fn state<P: ProblemType, T: DeserializeOwned>(
    session: &CalibrationSession<P>,
    name: &str,
) -> Result<T> {
    let mut json: Value = serde_json::from_str(&session.to_json()?)?;
    serde_json::from_value(json["state"][name].take()).with_context(|| format!("state.{name}"))
}

fn camera(input: ProblemInput) -> Result<BundleAdjustment> {
    let ProblemInput::PlanarIntrinsics(dataset) = input else {
        bail!("not one camera's intrinsics");
    };
    let mut s = CalibrationSession::<planar::PlanarIntrinsicsProblem>::new();
    s.set_input(dataset.clone())?;
    planar::step_init(&mut s, None)?;
    let initial =
        PlanarIntrinsicsParams::new(state(&s, "initial_camera")?, state(&s, "initial_poses")?)?;
    Ok(BundleAdjustment::Camera(dataset, initial))
}

fn stereo(input: ProblemInput) -> Result<BundleAdjustment> {
    let ProblemInput::RigExtrinsics(dataset) = input else {
        bail!("not rig extrinsics");
    };
    let mut s = CalibrationSession::<rig::RigExtrinsicsProblem>::new();
    s.set_input(dataset.clone())?;
    rig::step_intrinsics_init_all(&mut s, None)?;
    rig::step_intrinsics_optimize_all(&mut s, None)?;
    rig::step_rig_init(&mut s, None)?;
    let initial = RigExtrinsicsParams::new(
        state(&s, "cameras")?,
        state(&s, "initial_cam_se3_rig")?,
        state(&s, "initial_rig_se3_target")?,
    );
    Ok(BundleAdjustment::Rig(dataset, initial))
}

fn camera_on_robot(input: ProblemInput) -> Result<BundleAdjustment> {
    let ProblemInput::SingleCamHandeye(input) = input else {
        bail!("not a single-camera hand-eye");
    };
    let mut s = CalibrationSession::<cam_he::SingleCamHandeyeProblem>::new();
    s.set_input(input.clone())?;
    cam_he::step_intrinsics_init(&mut s, None)?;
    cam_he::step_intrinsics_optimize(&mut s, None)?;
    cam_he::step_handeye_init(&mut s, None)?;
    let cam_he::SingleCamHandeyeSolution::EyeInHand {
        gripper_se3_cam,
        base_se3_target,
    } = state(&s, "initial_handeye")?
    else {
        bail!("not an eye-in-hand calibration");
    };
    let views = input
        .views
        .into_iter()
        .map(|v| {
            RigView::new(
                RigViewObs::new(vec![Some(v.obs)]),
                RobotPoseMeta::new(v.meta.base_se3_gripper),
            )
        })
        .collect();
    let initial = HandeyeParams::new(
        vec![state(&s, "optimized_camera")?],
        vec![Iso3::identity()],
        HandeyeSolution::new(HandeyeMode::EyeInHand, gripper_se3_cam, base_se3_target),
    );
    let dataset = HandeyeDataset::new(views, 1, HandeyeMode::EyeInHand)?;
    Ok(BundleAdjustment::Handeye(dataset, initial))
}

fn rig_on_robot(input: ProblemInput) -> Result<BundleAdjustment> {
    let ProblemInput::RigHandeye(input) = input else {
        bail!("not a rig hand-eye");
    };
    let mut s = CalibrationSession::<rig_he::RigHandeyeProblem>::new();
    s.set_input(input.clone())?;
    rig_he::step_intrinsics_init_all(&mut s, None)?;
    rig_he::step_intrinsics_optimize_all(&mut s, None)?;
    rig_he::step_rig_init(&mut s, None)?;
    rig_he::step_rig_optimize(&mut s, None)?;
    rig_he::step_handeye_init(&mut s, None)?;
    let initial = HandeyeParams::new(
        state(&s, "cameras")?,
        state(&s, "rig_ba_cam_se3_rig")?,
        state(&s, "initial_handeye")?,
    );
    let dataset = HandeyeDataset::new(input.views, input.num_cameras, HandeyeMode::EyeInHand)?;
    Ok(BundleAdjustment::Handeye(dataset, initial))
}

/// Six tilted cameras in a row, turned towards a board of 20 × 15 corners
/// in 60 poses, with noise of 0.2 px. It starts from the nominal cameras,
/// without distortion, and poses about 1° and 10 mm off.
fn synthetic_rig() -> Result<BundleAdjustment> {
    const CAMERAS: usize = 6;
    const VIEWS: usize = 60;
    const SEED: u64 = 1;
    let camera = |focal: f64, centre: [f64; 2], k1: f64, k2: f64, tilt: [f64; 2]| {
        CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 {
                params: BrownConrady5 {
                    k1,
                    k2,
                    ..BrownConrady5::default()
                },
            },
            SensorParams::Scheimpflug {
                params: ScheimpflugParams {
                    tilt_x: tilt[0],
                    tilt_y: tilt[1],
                },
            },
            FxFyCxCy {
                fx: focal,
                fy: focal,
                cx: centre[0],
                cy: centre[1],
            },
        )
    };
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut within = |limit: f64| rng.random_range(-limit..=limit);

    let board = grid_points(20, 15, 0.025);
    let cam_se3_rig = rig_layout(CAMERAS, 0.08, 0.1);
    let rig_se3_target: Vec<Iso3> = centered_board_poses(
        &seeded_board_pose_specs(VIEWS, 0.5, SEED),
        (0.2375, 0.175),
        0.8,
    )
    .into_iter()
    .map(|pose| Translation3::new(within(0.12), within(0.12), within(0.15)) * pose)
    .collect();

    let mut views = vec![Vec::new(); VIEWS];
    let mut cameras = Vec::with_capacity(CAMERAS);
    for (i, cam_se3_rig) in cam_se3_rig.iter().enumerate() {
        let centre = [640.0 + within(15.0), 480.0 + within(15.0)];
        let tilt = [within(0.01), 0.09 + within(0.01)];
        let truth = camera(1200.0 + within(20.0), centre, -0.12, 0.05, tilt).build()?;
        let poses: Vec<Iso3> = rig_se3_target.iter().map(|p| cam_se3_rig * p).collect();
        // Uniform noise of this half-width has a standard deviation of 0.2 px.
        let noise = UniformPixelNoise {
            seed: SEED + i as u64,
            max_abs_px: 0.2 * 3f64.sqrt(),
        };
        let seen = project_views_noisy(&truth, &board, &poses, &noise)?;
        for (view, obs) in views.iter_mut().zip(seen) {
            view.push(Some(obs));
        }
        cameras.push(camera(1200.0, [640.0, 480.0], 0.0, 0.0, [0.0, 0.09]));
    }
    let views = views
        .into_iter()
        .map(|cameras| RigView::new(RigViewObs::new(cameras), NoMeta))
        .collect();

    let mut nudged = |pose: &Iso3| {
        let mut three = |limit| (within(limit), within(limit), within(limit));
        pose * make_iso(three(0.02), three(0.01))
    };
    let start = RigExtrinsicsParams::new(
        cameras,
        (cam_se3_rig.iter().enumerate())
            .map(|(i, pose)| if i == 0 { *pose } else { nudged(pose) })
            .collect(),
        rig_se3_target.iter().map(&mut nudged).collect(),
    );
    Ok(BundleAdjustment::Rig(
        RigDataset::new(views, CAMERAS)?,
        start,
    ))
}

/// Every camera's free parameters, and their names.
fn camera_values(cameras: &[CameraParams]) -> Result<(Vec<f64>, [&'static str; 8])> {
    let names = match cameras[0].sensor.kind() {
        Some(SensorKind::Identity) => BROWN_CONRADY,
        Some(SensorKind::Scheimpflug) => TILTED,
        kind => bail!("no Ceres model of a {kind:?} sensor"),
    };
    let mut values = Vec::with_capacity(names.len() * cameras.len());
    for camera in cameras {
        let all = vision_calibration_optim::camera_parameters(camera)?;
        for name in names {
            let (_, value) = (all.iter().find(|(label, _)| *label == name))
                .with_context(|| format!("the camera has no {name}"))?;
            values.push(*value);
        }
        for (name, value) in all {
            ensure!(names.contains(&name) || value == 0.0, "{name} is not zero");
        }
    }
    Ok((values, names))
}

impl Solved {
    /// The largest difference between a camera parameter here and in `other`
    /// (each camera's eight, camera by camera), in units of its standard
    /// deviation.
    pub(super) fn largest_camera_difference_sigma(&self, other: &[f64]) -> Result<f64> {
        let (values, names) = camera_values(&self.cameras)?;
        ensure!(values.len() == other.len(), "other cameras");
        let covariance = self.uncertainty.covariance().context("no covariance")?;
        let mut largest = 0.0_f64;
        for (i, (a, b)) in values.iter().zip(other).enumerate() {
            let (camera, name) = (i / names.len(), names[i % names.len()]);
            let label = match self.cameras.len() {
                1 => name.to_string(),
                _ => format!("cam{camera}.{name}"),
            };
            let sigma = covariance.std_dev(&label).context(label)?;
            largest = largest.max((a - b).abs() / sigma);
        }
        Ok(largest)
    }
}

impl BundleAdjustment {
    /// Solve with the library's default settings, which allow 100 iterations.
    /// Without `covariance` none is computed where the library lets a caller
    /// skip it; the time never includes it.
    pub(super) fn solve(&self, covariance: bool) -> Result<Solved> {
        let last_iteration = Arc::new(Mutex::new(None));
        let seen = Arc::clone(&last_iteration);
        let options = BackendSolveOptions {
            control: RunControl::new().with_observer(move |_| {
                *seen.lock().expect("the observer does not panic") = Some(Instant::now());
            }),
            ..BackendSolveOptions::default()
        };
        let (start, report, cameras, uncertainty) = self.clone().optimize(options, covariance)?;
        ensure!(
            report
                .termination
                .is_some_and(SolveTermination::is_converged),
            "the library's solve did not converge: {report:?}"
        );
        let end = last_iteration.lock().expect("as above").take();
        Ok(Solved {
            time: end.context("no iteration ran")? - start,
            report,
            cameras,
            uncertainty,
        })
    }

    /// The library's cost at the initial values, `½ Σ r²`.
    pub(super) fn initial_cost(&self) -> Result<f64> {
        let options = BackendSolveOptions {
            max_iters: 0,
            ..BackendSolveOptions::default()
        };
        Ok(self.clone().optimize(options, false)?.1.final_cost)
    }

    /// Solve, returning when the call started.
    fn optimize(
        self,
        options: BackendSolveOptions,
        covariance: bool,
    ) -> Result<(Instant, SolveReport, Vec<CameraParams>, Uncertainty)> {
        let start = Instant::now();
        Ok(match self {
            Self::Camera(dataset, initial) => {
                let opts = PlanarIntrinsicsSolveOptions::default();
                let optimize = match covariance {
                    true => optimize_planar_intrinsics,
                    false => optimize_planar_intrinsics_warm_start,
                };
                let e = optimize(&dataset, &initial, opts, options)?;
                (start, e.report, vec![e.params.camera], e.uncertainty)
            }
            Self::Rig(dataset, initial) => {
                let opts = RigExtrinsicsSolveOptions {
                    fix_extrinsics: hold_first(dataset.num_cameras),
                    ..Default::default()
                };
                let optimize = match covariance {
                    true => optimize_rig_extrinsics,
                    false => optimize_rig_extrinsics_warm_start,
                };
                let e = optimize(dataset, initial, opts, options)?;
                (start, e.report, e.params.cameras, e.uncertainty)
            }
            Self::Handeye(dataset, initial) => {
                let opts = HandeyeSolveOptions {
                    fix_extrinsics: hold_first(dataset.data.num_cameras),
                    ..Default::default()
                };
                let e = optimize_handeye(dataset, initial, opts, options)?;
                (start, e.report, e.params.cameras, e.uncertainty)
            }
        })
    }

    /// Each view's observations by camera, in the library's residual order.
    fn views(&self) -> Vec<Vec<Option<&CorrespondenceView>>> {
        fn rig<M>(dataset: &RigDataset<M>) -> Vec<Vec<Option<&CorrespondenceView>>> {
            let views = dataset.views.iter();
            views
                .map(|v| v.obs.cameras.iter().map(Option::as_ref).collect())
                .collect()
        }
        match self {
            Self::Camera(dataset, _) => dataset.views.iter().map(|v| vec![Some(&v.obs)]).collect(),
            Self::Rig(dataset, _) => rig(dataset),
            Self::Handeye(dataset, _) => rig(&dataset.data),
        }
    }

    pub(super) fn num_views(&self) -> usize {
        self.views().len()
    }

    pub(super) fn num_corners(&self) -> usize {
        self.views()
            .iter()
            .flatten()
            .flatten()
            .map(|obs| obs.points_2d.len())
            .sum()
    }

    /// The number of free parameters.
    pub(super) fn num_parameters(&self) -> usize {
        let cameras = |n: usize| 8 * n + 6 * (n - 1);
        match self {
            Self::Camera(_, initial) => cameras(1) + 6 * initial.cam_se3_target.len(),
            Self::Rig(_, initial) => {
                cameras(initial.cameras.len()) + 6 * initial.rig_se3_target.len()
            }
            Self::Handeye(_, initial) => cameras(initial.cameras.len()) + 12,
        }
    }

    /// The problem as the text the Ceres program reads, every number to full
    /// precision.
    ///
    /// # Errors
    ///
    /// Fails for a problem that program does not model: weighted
    /// observations, a camera with other parameters than its eight, a rig
    /// frame that is not camera 0's.
    pub(super) fn to_text(&self) -> Result<String> {
        let (cameras, cam_se3_rig, rig_se3_target, handeye, robot) = match self {
            Self::Camera(_, p) => (
                std::slice::from_ref(&p.camera),
                &[Iso3::identity()][..],
                &p.cam_se3_target[..],
                None,
                Vec::new(),
            ),
            Self::Rig(_, p) => (
                &p.cameras[..],
                &p.cam_se3_rig[..],
                &p.rig_se3_target[..],
                None,
                Vec::new(),
            ),
            Self::Handeye(dataset, p) => {
                ensure!(dataset.mode == HandeyeMode::EyeInHand, "eye-to-hand");
                let views = dataset.data.views.iter();
                (
                    &p.cameras[..],
                    &p.cam_se3_rig[..],
                    &[][..],
                    Some([*p.handeye.handeye_pose(), *p.handeye.target_pose()]),
                    views.map(|v| v.meta.base_se3_gripper).collect(),
                )
            }
        };
        ensure!(
            pose(&cam_se3_rig[0]) == pose(&Iso3::identity()),
            "the rig's frame is not camera 0's"
        );
        let rig_se3_cam: Vec<Iso3> = cam_se3_rig.iter().map(Iso3::inverse).collect();
        let (values, names) = camera_values(cameras)?;
        let model = if names == TILTED {
            "tilted"
        } else {
            "brown_conrady"
        };

        let mut out = format!("model {model}\n");
        block(&mut out, "cameras", values.chunks(names.len()));
        for (name, poses) in [
            ("rig_se3_cam", &rig_se3_cam[..]),
            ("rig_se3_target", rig_se3_target),
            ("handeye", handeye.as_ref().map_or(&[][..], |h| &h[..])),
            ("base_se3_gripper", &robot[..]),
        ] {
            let poses: Vec<_> = poses.iter().map(pose).collect();
            block(&mut out, name, poses.iter().map(|p| &p[..]));
        }
        let _ = writeln!(out, "observations {}", self.num_corners());
        for (v, view) in self.views().iter().enumerate() {
            for (c, obs) in view.iter().enumerate() {
                let Some(obs) = obs else { continue };
                ensure!(obs.covariances().is_none(), "weighted observations");
                for (p, uv) in obs.points_3d.iter().zip(&obs.points_2d) {
                    // `{:?}` prints the shortest text that reads back exactly.
                    let _ = writeln!(
                        out,
                        "{c} {v} {:?} {:?} {:?} {:?} {:?}",
                        p.x, p.y, p.z, uv.x, uv.y
                    );
                }
            }
        }
        Ok(out)
    }
}

/// Holds the pose of the first of `n` cameras: its frame is the rig's.
fn hold_first(n: usize) -> Vec<bool> {
    (0..n).map(|i| i == 0).collect()
}

/// `[qx, qy, qz, qw, tx, ty, tz]`, the rotation normalized as the library's
/// residuals do it: a recorded robot pose is a unit quaternion to its digits.
fn pose(pose: &Iso3) -> [f64; 7] {
    let q = UnitQuaternion::new_normalize(pose.rotation.into_inner());
    let Vector3 { data, .. } = pose.translation.vector;
    let [x, y, z] = data.0[0];
    [q.i, q.j, q.k, q.w, x, y, z]
}

fn block<'a>(out: &mut String, name: &str, rows: impl ExactSizeIterator<Item = &'a [f64]>) {
    let _ = writeln!(out, "{name} {}", rows.len());
    for row in rows {
        for value in row {
            let _ = write!(out, "{value:?} ");
        }
        out.push('\n');
    }
}
