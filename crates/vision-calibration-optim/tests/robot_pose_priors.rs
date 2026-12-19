//! Robot-pose refinement against exact robot poses on a synthetic
//! eye-in-hand scene shaped like `kuka_1`: accuracy against the truth and
//! whether the reported σ is honest (normalized errors `|err|/σ` with an RMS
//! near 1 and about 95 % of them within 2σ).
//!
//! Two studies print tables (the Monte-Carlo gates are in `uncertainty.rs`),
//! and the `estimated_robot_sigma_*` tests are gates:
//! `cargo test --release -p vision-calibration-optim --test robot_pose_priors -- --ignored --nocapture`
//!
//! `robot_pose_prior_study`: `STUDY_RUNS` (default 30) sets the seeds per
//! cell, `STUDY_PX` the pixel noise levels (comma-separated, default
//! `0.1,0.3,1.0`), and `STUDY_NOISE_FRAME` the frame of the simulated robot
//! error: `gripper` (default; the tool's orientation and position error) or
//! `base`. `view_correlated_noise_study` sweeps corner noise correlated
//! within views against the robot error (see its docs).

#![allow(missing_docs)]

use nalgebra::{Translation3, UnitQuaternion};
use vision_calibration_core::{
    BrownConrady5, CorrespondenceView, FxFyCxCy, Iso3, PinholeCamera, Pt2, Pt3, RigView,
    RigViewObs, Uncertainty, make_pinhole_camera, pinhole_camera_params,
};
use vision_calibration_optim::{
    BackendSolveOptions, HandeyeDataset, HandeyeEstimate, HandeyeMode, HandeyeParams,
    HandeyeSolution, HandeyeSolveOptions, RobotPoseMeta, RobotSigmaParts, apply_robot_delta,
    handeye_observer_se3_target, optimize_handeye,
};

/// SplitMix64 with Box–Muller Gaussians.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// The chessboard's inner corners, row-major.
const BOARD_ROWS: usize = 17;
const BOARD_COLS: usize = 28;

/// `kuka_1`'s geometry: a 1928 × 1208 camera (fx 2060 px), a 17 × 28
/// chessboard of 20 mm 1–1.3 m away, the board 2.8 m from the robot base,
/// 30 robot stations.
struct Scene {
    camera: PinholeCamera,
    gripper_se3_cam: Iso3,
    base_se3_target: Iso3,
    cam_se3_target: Vec<Iso3>,
    base_se3_gripper: Vec<Iso3>,
    board: Vec<Pt3>,
}

impl Scene {
    fn new() -> Self {
        let camera = make_pinhole_camera(
            FxFyCxCy {
                fx: 2060.0,
                fy: 2060.0,
                cx: 962.0,
                cy: 610.0,
            },
            BrownConrady5 {
                k1: -0.11,
                k2: 0.14,
                k3: 0.0,
                p1: 0.0003,
                p2: 0.0002,
                iters: 8,
            },
        );
        let gripper_se3_cam = Iso3::from_parts(
            Translation3::new(0.26, 0.034, -0.10),
            UnitQuaternion::from_euler_angles(1.55, 0.02, 1.6),
        );
        let base_se3_target = Iso3::from_parts(
            Translation3::new(2.75, -0.27, 0.69),
            UnitQuaternion::from_euler_angles(-1.6, 0.03, -1.55),
        );
        let mut rng = Rng(0xC0FFEE);
        let cam_se3_target: Vec<Iso3> = (0..30)
            .map(|_| {
                let rx = 0.45 * (rng.uniform() - 0.5);
                let ry = 0.45 * (rng.uniform() - 0.5);
                let rz = 0.6 * (rng.uniform() - 0.5);
                let tx = 0.10 * (rng.uniform() - 0.5);
                let ty = 0.08 * (rng.uniform() - 0.5);
                let tz = 0.9 + 0.4 * rng.uniform();
                Iso3::from_parts(
                    Translation3::new(tx, ty, tz),
                    UnitQuaternion::from_euler_angles(rx, ry, rz),
                )
            })
            .collect();
        let base_se3_gripper = cam_se3_target
            .iter()
            .map(|c| base_se3_target * c.inverse() * gripper_se3_cam.inverse())
            .collect();
        let board = (0..BOARD_ROWS * BOARD_COLS)
            .map(|i| {
                Pt3::new(
                    (i % BOARD_COLS) as f64 * 0.02 - 0.27,
                    (i / BOARD_COLS) as f64 * 0.02 - 0.16,
                    0.0,
                )
            })
            .collect();
        Self {
            camera,
            gripper_se3_cam,
            base_se3_target,
            cam_se3_target,
            base_se3_gripper,
            board,
        }
    }

    fn initial(&self) -> HandeyeParams {
        HandeyeParams::new(
            vec![pinhole_camera_params(&self.camera)],
            vec![Iso3::identity()],
            HandeyeSolution::new(
                HandeyeMode::EyeInHand,
                self.gripper_se3_cam,
                self.base_se3_target,
            ),
        )
    }

    /// Gaussian pixel noise `px` and robot poses perturbed on every view by
    /// Gaussian `(rotation rad, translation m)` noise in the gripper frame
    /// (`T_B_G · exp(ε)`), or with `base_frame` in the base frame
    /// (`exp(ε) · T_B_G`).
    fn dataset(&self, seed: u64, px: f64, robot: (f64, f64), base_frame: bool) -> HandeyeDataset {
        self.correlated(seed, px, None, robot, base_frame)
    }

    /// [`Self::dataset`] with pixel noise correlated within views: with
    /// `tiles = Some((n, tau))` the board is cut into `n × n`-corner tiles
    /// and every corner of a tile, in each view, shares a Gaussian offset of
    /// `tau` px per axis on top of its own `px`. The offsets are fresh per
    /// view and per tile, so they do not look like a pose.
    fn correlated(
        &self,
        seed: u64,
        px: f64,
        tiles: Option<(usize, f64)>,
        robot: (f64, f64),
        base_frame: bool,
    ) -> HandeyeDataset {
        self.noisy(seed, px, tiles, 0.0, robot, base_frame)
    }

    /// [`Self::correlated`] plus, with `radial > 0`, a per-view radial
    /// field `a (x² + y²) (x, y)` on the normalized image plane, `a`
    /// Gaussian with standard deviation `radial`, fresh per view: an error
    /// that the shared distortion scatters with far more than the poses.
    fn noisy(
        &self,
        seed: u64,
        px: f64,
        tiles: Option<(usize, f64)>,
        radial: f64,
        robot: (f64, f64),
        base_frame: bool,
    ) -> HandeyeDataset {
        let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0xABCD);
        let k = self.camera.k;
        let views = self
            .cam_se3_target
            .iter()
            .zip(&self.base_se3_gripper)
            .map(|(c, b)| {
                let offsets: Vec<[f64; 2]> = tiles.map_or_else(Vec::new, |(n, tau)| {
                    (0..BOARD_ROWS.div_ceil(n) * BOARD_COLS.div_ceil(n))
                        .map(|_| [tau * rng.gauss(), tau * rng.gauss()])
                        .collect()
                });
                let a = if radial > 0.0 {
                    radial * rng.gauss()
                } else {
                    0.0
                };
                let (p3, p2): (Vec<Pt3>, Vec<Pt2>) = self
                    .board
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| {
                        let uv = self.camera.project_point(&c.transform_point(p))?;
                        let [ox, oy] = tiles.map_or([0.0; 2], |(n, _)| {
                            let (row, col) = (i / BOARD_COLS, i % BOARD_COLS);
                            offsets[row / n * BOARD_COLS.div_ceil(n) + col / n]
                        });
                        let (x, y) = ((uv.x - k.cx) / k.fx, (uv.y - k.cy) / k.fy);
                        let r2 = a * (x * x + y * y);
                        let (ox, oy) = (ox + r2 * x * k.fx, oy + r2 * y * k.fy);
                        Some((
                            *p,
                            Pt2::new(uv.x + ox + px * rng.gauss(), uv.y + oy + px * rng.gauss()),
                        ))
                    })
                    .unzip();
                let eps: [f64; 6] =
                    std::array::from_fn(|i| if i < 3 { robot.0 } else { robot.1 } * rng.gauss());
                let error = apply_robot_delta(&Iso3::identity(), &eps);
                RigView::new(
                    RigViewObs::new(vec![Some(CorrespondenceView::new(p3, p2).unwrap())]),
                    RobotPoseMeta::new(if base_frame { error * b } else { b * error }),
                )
            })
            .collect();
        HandeyeDataset::new(views, 1, HandeyeMode::EyeInHand).unwrap()
    }
}

/// The right-perturbation coordinates `[ω, v]` of `estimate = truth·Exp(δ)`.
fn pose_error(truth: &Iso3, estimate: &Iso3) -> [f64; 6] {
    let rel = truth.inverse() * estimate;
    let w = rel.rotation.scaled_axis();
    let v = rel.translation.vector;
    [w.x, w.y, w.z, v.x, v.y, v.z]
}

/// Errors, predicted variances and normalized errors over the seeds of a
/// cell.
#[derive(Default)]
struct Cell {
    runs: f64,
    /// Σ‖e‖² and Σ tr(σ²) of the hand-eye rotation, hand-eye translation,
    /// target translation (base frame) and `fx`.
    err2: [f64; 4],
    var: [f64; 4],
    /// Σ z² and the count of |z| < 2 over the 10 coordinates (hand-eye,
    /// target translation, `fx`).
    z2: f64,
    within_2: f64,
    sigma_px: f64,
    /// Σ of the robot error the corrections were weighed with
    /// (rotation rad, translation m).
    robot_sigma: [f64; 2],
}

impl Cell {
    fn push(&mut self, scene: &Scene, est: &HandeyeEstimate) {
        let Uncertainty::Available(cov) = &est.uncertainty else {
            panic!("no covariance: {:?}", est.uncertainty);
        };
        let he = pose_error(&scene.gripper_se3_cam, est.params.handeye.handeye_pose());
        let target = pose_error(&scene.base_se3_target, est.params.handeye.target_pose());
        let fx = est.params.cameras[0].intrinsics.fx - scene.camera.k.fx;
        let coords = ["rx", "ry", "rz", "tx", "ty", "tz"];
        let mut add = |group: usize, label: &str, e: f64| {
            let s = cov.std_dev(label).unwrap();
            self.err2[group] += e * e;
            self.var[group] += s * s;
            let z = e / s;
            self.z2 += z * z;
            self.within_2 += f64::from(u8::from(z.abs() < 2.0));
        };
        for (i, c) in coords.iter().enumerate() {
            add(i / 3, &format!("gripper_se3_cam.{c}"), he[i]);
        }
        for (i, c) in coords.iter().enumerate().skip(3) {
            add(2, &format!("base_se3_target.{c}"), target[i]);
        }
        add(3, "fx", fx);
        self.sigma_px += cov.noise[0].level.value();
        if let Some(robot) = est.robot_refinement.as_ref().map(|r| r.sigma) {
            self.robot_sigma[0] += robot.rot_sigma;
            self.robot_sigma[1] += robot.trans_sigma;
        }
        self.runs += 1.0;
    }

    fn row(&self, label: &str) -> String {
        let rms = |g: usize| (self.err2[g] / self.runs).sqrt();
        let sd = |g: usize| (self.var[g] / self.runs).sqrt();
        format!(
            "| {label} | {:.4} / {:.4} | {:.3} / {:.3} | {:.2} / {:.2} | {:.3} / {:.3} | {:.2} | {:.0} % | {:.3} | {:.3}° / {:.2} mm |",
            rms(0).to_degrees(),
            sd(0).to_degrees(),
            rms(1) * 1e3,
            sd(1) * 1e3,
            rms(2) * 1e3,
            sd(2) * 1e3,
            rms(3),
            sd(3),
            (self.z2 / (10.0 * self.runs)).sqrt(),
            100.0 * self.within_2 / (10.0 * self.runs),
            self.sigma_px / self.runs,
            (self.robot_sigma[0] / self.runs).to_degrees(),
            self.robot_sigma[1] / self.runs * 1e3,
        )
    }
}

/// The corrected robot poses a refining solve reports are the measured
/// ones with the solved deltas applied by `apply_robot_delta`, so the
/// hand-eye chain through them, uncorrected, is the chain through the
/// measured poses and the deltas. On robot poses off by 0.1° and 1 mm per
/// axis and view (0.3 px corner noise, the robot error estimated), they are
/// closer to the true poses than the measured ones: over
/// seeds 1–8 the RMS rotation error fell to 0.15–0.33 of the measured
/// poses' and the translation error to 0.34–0.50 (the rest is the hand-eye
/// estimate's error, which the corrected poses carry by construction: the
/// chain through them is consistent with the estimated hand-eye).
#[test]
fn corrected_robot_poses_are_the_chains_and_closer_to_the_truth() {
    let deg = std::f64::consts::PI / 180.0;
    let scene = Scene::new();
    let dataset = scene.dataset(1, 0.3, (0.1 * deg, 1e-3), false);
    let measured: Vec<Iso3> = dataset
        .data
        .views
        .iter()
        .map(|v| v.meta.base_se3_gripper)
        .collect();
    let rms = |poses: &[Iso3]| {
        let (mut rot, mut trans) = (0.0, 0.0);
        for (truth, pose) in scene.base_se3_gripper.iter().zip(poses) {
            let e = pose_error(truth, pose);
            rot += e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
            trans += e[3] * e[3] + e[4] * e[4] + e[5] * e[5];
        }
        let n = poses.len() as f64;
        ((rot / n).sqrt(), (trans / n).sqrt())
    };
    let (rot_measured, trans_measured) = rms(&measured);
    // TinySolver; Factrs gives the same corrected poses to the printed
    // digits (0.0426°, 0.788 mm) at about 15 times the time. The corrected
    // poses are computed after the solve, from its deltas, whichever
    // backend ran it.
    let est = optimize_handeye(
        dataset,
        scene.initial(),
        HandeyeSolveOptions {
            fix_extrinsics: vec![true],
            refine_robot_poses: true,
            estimate_robot_sigma: true,
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .unwrap();
    let refinement = est.robot_refinement.as_ref().unwrap();
    let corrected = refinement.corrected_base_se3_gripper.as_ref().unwrap();
    assert_eq!(corrected.len(), measured.len());
    for ((pose, delta), c) in measured.iter().zip(&refinement.deltas).zip(corrected) {
        assert_eq!(*c, apply_robot_delta(pose, delta));
    }
    let handeye = &est.params.handeye;
    let chain = |poses: &[Iso3], deltas: Option<&[[f64; 6]]>| {
        handeye_observer_se3_target(
            handeye.mode(),
            handeye.handeye_pose(),
            handeye.target_pose(),
            poses,
            deltas,
        )
    };
    assert_eq!(
        chain(&measured, Some(&refinement.deltas)),
        chain(corrected, None)
    );

    let (rot, trans) = rms(corrected);
    eprintln!(
        "robot pose RMS error: measured {:.4}° {:.3} mm, corrected {:.4}° {:.3} mm",
        rot_measured.to_degrees(),
        trans_measured * 1e3,
        rot.to_degrees(),
        trans * 1e3
    );
    assert!(rot < 0.4 * rot_measured, "rotation {rot} vs {rot_measured}");
    assert!(
        trans < 0.6 * trans_measured,
        "translation {trans} vs {trans_measured}"
    );
}

#[test]
#[ignore = "study; run in release with --ignored --nocapture"]
fn robot_pose_prior_study() {
    let env = |key: &str| std::env::var(key).ok();
    let runs: u64 = env("STUDY_RUNS").map_or(30, |v| v.parse().unwrap());
    let pixel_levels: Vec<f64> = env("STUDY_PX").map_or(vec![0.1, 0.3, 1.0], |v| {
        v.split(',').map(|x| x.parse().unwrap()).collect()
    });
    let base_frame = match env("STUDY_NOISE_FRAME").as_deref() {
        None | Some("gripper") => false,
        Some("base") => true,
        Some(other) => panic!("STUDY_NOISE_FRAME must be `gripper` or `base`, not {other:?}"),
    };
    let deg = std::f64::consts::PI / 180.0;
    // (label, the robot's pose noise, the priors' σ)
    let robot_cases = [
        (
            "0.01°/0.1 mm, priors matched",
            (0.01 * deg, 1e-4),
            (0.01 * deg, 1e-4),
        ),
        (
            "0.1°/1 mm, priors matched",
            (0.1 * deg, 1e-3),
            (0.1 * deg, 1e-3),
        ),
        (
            "0.05°/0.2 mm, default priors 0.5°/1 mm",
            (0.05 * deg, 2e-4),
            (0.5 * deg, 1e-3),
        ),
        (
            "0.1°/1 mm, priors 0.01°/0.1 mm",
            (0.1 * deg, 1e-3),
            (0.01 * deg, 1e-4),
        ),
    ];
    let scene = Scene::new();
    println!(
        "| σ_px | robot | scheme | hand-eye rot err / σ (°) | hand-eye trans err / σ (mm) | target trans err / σ (mm) | fx err / σ (px) | z RMS | within 2σ | σ̂ (px) | robot σ used |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for &px in &pixel_levels {
        for (label, robot, prior) in &robot_cases {
            let refine = HandeyeSolveOptions {
                fix_extrinsics: vec![true],
                refine_robot_poses: true,
                robot_rot_sigma: prior.0,
                robot_trans_sigma: prior.1,
                ..Default::default()
            };
            let exact = HandeyeSolveOptions {
                refine_robot_poses: false,
                ..refine.clone()
            };
            let estimated = HandeyeSolveOptions {
                estimate_robot_sigma: true,
                ..refine.clone()
            };
            let mut cells = [
                ("refined", Cell::default()),
                ("estimated", Cell::default()),
                ("exact poses", Cell::default()),
            ];
            for seed in 0..runs {
                for ((_, cell), opts) in cells.iter_mut().zip([&refine, &estimated, &exact]) {
                    let est = optimize_handeye(
                        scene.dataset(seed, px, *robot, base_frame),
                        scene.initial(),
                        opts.clone(),
                        BackendSolveOptions::default(),
                    )
                    .unwrap();
                    cell.push(&scene, &est);
                }
            }
            for (scheme, cell) in &cells {
                println!("{}", cell.row(&format!("{px} | {label} | {scheme}")));
            }
        }
    }
}

/// From a prior ten times too tight or too loose, the estimated robot error
/// lands near the simulated one (0.1°, 1 mm in the gripper frame), and the
/// hand-eye beats the fixed tight prior's. A gate, run in release by CI's
/// uncertainty job.
#[test]
#[ignore = "gate; run in release with --ignored"]
fn estimated_robot_sigma_recovers_the_robot_error() {
    let deg = std::f64::consts::PI / 180.0;
    let robot = (0.1 * deg, 1e-3);
    let scene = Scene::new();
    let solve = |seed: u64, prior: (f64, f64), estimate: bool| {
        optimize_handeye(
            scene.dataset(seed, 0.3, robot, false),
            scene.initial(),
            HandeyeSolveOptions {
                fix_extrinsics: vec![true],
                refine_robot_poses: true,
                robot_rot_sigma: prior.0,
                robot_trans_sigma: prior.1,
                estimate_robot_sigma: estimate,
                ..Default::default()
            },
            BackendSolveOptions::default(),
        )
        .unwrap()
    };
    let handeye_trans_err = |est: &HandeyeEstimate| {
        (est.params.handeye.handeye_pose().translation.vector
            - scene.gripper_se3_cam.translation.vector)
            .norm()
    };
    let seeds = 0..4;
    for start in [(0.01 * deg, 1e-4), (1.0 * deg, 1e-2)] {
        let (mut rot, mut trans) = (0.0, 0.0);
        for seed in seeds.clone() {
            let sigma = solve(seed, start, true).robot_refinement.unwrap().sigma;
            rot += sigma.rot_sigma / 4.0;
            trans += sigma.trans_sigma / 4.0;
        }
        assert!(
            (rot / robot.0 - 1.0).abs() < 0.2,
            "rotation σ {rot} from {start:?}"
        );
        assert!(
            (trans / robot.1 - 1.0).abs() < 0.2,
            "translation σ {trans} from {start:?}"
        );
    }
    let (mut estimated, mut fixed) = (0.0, 0.0);
    for seed in seeds {
        estimated += handeye_trans_err(&solve(seed, (0.01 * deg, 1e-4), true));
        fixed += handeye_trans_err(&solve(seed, (0.01 * deg, 1e-4), false));
    }
    assert!(
        estimated < 0.7 * fixed,
        "hand-eye error {estimated} vs {fixed}"
    );
}

/// Pixel noise correlated within views, which is not the robot's: on 0.05 px
/// of white noise, every 4 × 4-corner tile of a view shares an offset of
/// 0.1 px (a view scatter of 6–9). With `discount_view_scatter` the
/// estimated robot error lands near the
/// simulated 1e-4 rad and 0.05 mm (0.95 and 1.19 times them over four
/// seeds); counting the tiles' noise as the robot's, it was 2.4 and 6.1
/// times them. With white noise of about the same size the view scatter is
/// not significant, nothing is taken out, and the estimate is the
/// variance-component one, every part resolved. A gate, run in release by
/// CI's uncertainty job.
#[test]
#[ignore = "gate; run in release with --ignored"]
fn estimated_robot_sigma_leaves_out_view_correlated_pixel_error() {
    let robot = (1e-4, 5e-5);
    let scene = Scene::new();
    let solve = |seed: u64, px: f64, tiles: Option<(usize, f64)>| {
        optimize_handeye(
            scene.correlated(seed, px, tiles, robot, false),
            scene.initial(),
            HandeyeSolveOptions {
                fix_extrinsics: vec![true],
                refine_robot_poses: true,
                estimate_robot_sigma: true,
                discount_view_scatter: true,
                ..Default::default()
            },
            BackendSolveOptions::default(),
        )
        .unwrap()
    };
    let seeds = 0..4_u64;
    for (label, px, tiles) in [("tiled", 0.05, Some((4, 0.1))), ("white", 0.1, None)] {
        let (mut rot, mut trans) = (0.0, 0.0);
        for seed in seeds.clone() {
            let est = solve(seed, px, tiles);
            let Uncertainty::Available(cov) = &est.uncertainty else {
                panic!("no covariance: {:?}", est.uncertainty);
            };
            match (tiles, cov.view_scatter) {
                (Some(_), Some(k)) => assert!(k > 3.0, "{label} seed {seed}: view scatter {k}"),
                (None, None) => {}
                (_, k) => panic!("{label} seed {seed}: view scatter {k:?}"),
            }
            let refinement = est.robot_refinement.unwrap();
            if tiles.is_none() {
                assert_eq!(refinement.unresolved, None, "{label} seed {seed}");
            }
            rot += refinement.sigma.rot_sigma / 4.0;
            trans += refinement.sigma.trans_sigma / 4.0;
        }
        assert!(
            (rot / robot.0 - 1.0).abs() < 0.25,
            "{label}: rotation σ {rot} for {}",
            robot.0
        );
        assert!(
            (trans / robot.1 - 1.0).abs() < 0.25,
            "{label}: translation σ {trans} for {}",
            robot.1
        );
    }
}

/// A pixel-noise structure: label, white px, tiles, radial.
type NoiseStructure = (&'static str, f64, Option<(usize, f64)>, f64);

/// The pixel-noise structures of [`view_correlated_noise_study`]:
/// `(label, white px, tiles (corners per side, px), radial)` (see
/// [`Scene::noisy`]). Tiles shift a pose about as much as the shared
/// parameters; the radial field scatters the distortion far more than the
/// poses, the regime where the view scatter overstates the corrections'
/// share of the corner noise.
const NOISE_STRUCTURES: [NoiseStructure; 8] = [
    ("white", 0.1, None, 0.0),
    ("tiles-weak", 0.05, Some((4, 0.03)), 0.0),
    ("tiles", 0.05, Some((4, 0.1)), 0.0),
    ("tiles-strong", 0.05, Some((4, 0.3)), 0.0),
    ("radial", 0.05, None, 0.01),
    ("radial-strong", 0.05, None, 0.03),
    ("mixed", 0.05, Some((4, 0.1)), 0.02),
    ("quadrants", 0.05, Some((10, 0.1)), 0.0),
];

/// A solve with the robot error estimated (the default priors as the start)
/// and the view-correlated corner noise left out of it.
fn estimated(scene: &Scene, dataset: HandeyeDataset) -> HandeyeEstimate {
    optimize_handeye(
        dataset,
        scene.initial(),
        HandeyeSolveOptions {
            fix_extrinsics: vec![true],
            refine_robot_poses: true,
            estimate_robot_sigma: true,
            discount_view_scatter: true,
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .unwrap()
}

/// The estimated robot error against the truth over pixel-noise structures
/// and robot errors from none to well above the corner noise's share of the
/// corrections: per cell the mean view scatter, the estimate over the truth
/// (absolute where the truth is zero), the parts reported as upper bounds,
/// and the hand-eye and target errors with their normalized RMS.
/// `STUDY_RUNS` (default 4) sets the seeds per cell, `STUDY_NOISE` a
/// comma-separated subset of the structures.
#[test]
#[ignore = "study; run in release with --ignored --nocapture"]
fn view_correlated_noise_study() {
    let env = |key: &str| std::env::var(key).ok();
    let runs: u64 = env("STUDY_RUNS").map_or(4, |v| v.parse().unwrap());
    let pick: Option<Vec<String>> =
        env("STUDY_NOISE").map(|v| v.split(',').map(str::to_owned).collect());
    let robots = [(0.0, 0.0), (2e-5, 1e-5), (1e-4, 5e-5), (1e-3, 5e-4)];
    let scene = Scene::new();
    let coords = ["rx", "ry", "rz", "tx", "ty", "tz"];
    println!(
        "| noise | robot (rad / m) | view scatter | rot σ̂ / truth | trans σ̂ / truth | upper bounds | hand-eye rot err (µrad) | hand-eye trans err (mm) | hand-eye z RMS | target trans err (mm) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for (label, px, tiles, radial) in NOISE_STRUCTURES {
        if pick.as_ref().is_some_and(|p| !p.iter().any(|x| x == label)) {
            continue;
        }
        for robot in robots {
            let (mut k, mut scattered, mut bounds) = (0.0, 0, 0);
            let (mut rot, mut trans) = (0.0, 0.0);
            let (mut he_rot, mut he_trans, mut he_z, mut target) = (0.0, 0.0, 0.0, 0.0);
            for seed in 0..runs {
                let est = estimated(&scene, scene.noisy(seed, px, tiles, radial, robot, false));
                let Uncertainty::Available(cov) = &est.uncertainty else {
                    panic!("no covariance: {:?}", est.uncertainty);
                };
                if let Some(scatter) = cov.view_scatter {
                    k += scatter;
                    scattered += 1;
                }
                let refinement = est.robot_refinement.as_ref().unwrap();
                rot += refinement.sigma.rot_sigma;
                trans += refinement.sigma.trans_sigma;
                bounds += usize::from(refinement.unresolved.is_some());
                let he = pose_error(&scene.gripper_se3_cam, est.params.handeye.handeye_pose());
                let tg = pose_error(&scene.base_se3_target, est.params.handeye.target_pose());
                for (i, c) in coords.iter().enumerate() {
                    let sd = cov.std_dev(&format!("gripper_se3_cam.{c}")).unwrap();
                    if i < 3 {
                        he_rot += he[i] * he[i];
                    } else {
                        he_trans += he[i] * he[i];
                        target += tg[i] * tg[i];
                    }
                    he_z += (he[i] / sd).powi(2);
                }
            }
            let n = runs as f64;
            let ratio = |sum: f64, truth: f64| {
                if truth > 0.0 {
                    format!("{:.2}", sum / n / truth)
                } else {
                    format!("{:.1e} (abs)", sum / n)
                }
            };
            println!(
                "| {label} | {:.0e} / {:.0e} | {} | {} | {} | {bounds}/{runs} | {:.0} | {:.3} | {:.2} | {:.3} |",
                robot.0,
                robot.1,
                if scattered > 0 {
                    format!("{:.1} ({scattered}/{runs})", k / f64::from(scattered))
                } else {
                    "-".into()
                },
                ratio(rot, robot.0),
                ratio(trans, robot.1),
                (he_rot / (3.0 * n)).sqrt() * 1e6,
                (he_trans / (3.0 * n)).sqrt() * 1e3,
                (he_z / (6.0 * n)).sqrt(),
                (target / (3.0 * n)).sqrt() * 1e3,
            );
        }
    }
}

/// Corner noise the view scatter overstates in the pose directions: a
/// per-view radial field the distortion scatters with far more than the
/// poses, alone and on 4 × 4-corner tiles, with `discount_view_scatter`.
/// Taking out the view scatter's
/// share of every correction then claims more corner noise than the
/// corrections hold, and drove the translation σ to its 1 µm floor (0.002
/// and 0.02 times the simulated robot error), the radial case's hand-eye
/// 3.2 times further from the truth than the uncorrected estimate's (4.0
/// against 1.26 mm per axis). The subtraction is now rejected there: the
/// estimate keeps the uncorrected σ (1.1 and 3.1, 7.0 and 22 times the
/// truth over these two seeds), reports both parts as upper bounds, and the
/// hand-eye stays where the uncorrected estimate puts it (2.5 and 2.9 mm
/// from the truth). A gate, run in release by CI's uncertainty job.
#[test]
#[ignore = "gate; run in release with --ignored"]
fn estimated_robot_sigma_is_not_driven_below_the_robot_error() {
    let scene = Scene::new();
    // (radial, tiles, robot error)
    for (radial, tiles, robot) in [
        (0.03, None, (1e-3, 5e-4)),
        (0.02, Some((4, 0.1)), (1e-4, 5e-5)),
    ] {
        let (mut rot, mut trans, mut he) = (0.0, 0.0, 0.0);
        for seed in 0..2_u64 {
            let est = estimated(&scene, scene.noisy(seed, 0.05, tiles, radial, robot, false));
            let refinement = est.robot_refinement.as_ref().unwrap();
            assert_eq!(
                refinement.unresolved,
                Some(RobotSigmaParts::Both),
                "radial {radial} seed {seed}"
            );
            rot += refinement.sigma.rot_sigma / 2.0;
            trans += refinement.sigma.trans_sigma / 2.0;
            he += (est.params.handeye.handeye_pose().translation.vector
                - scene.gripper_se3_cam.translation.vector)
                .norm()
                / 2.0;
        }
        assert!(rot > 0.8 * robot.0, "radial {radial}: rotation σ {rot}");
        assert!(
            trans > 0.8 * robot.1,
            "radial {radial}: translation σ {trans}"
        );
        assert!(he < 4e-3, "radial {radial}: hand-eye error {he}");
    }
}
