//! A blur-coupled centre shift: synthetic ground truth for the planar solve.
//!
//! The scene: a Scheimpflug camera (radial distortion, sensor tilted) over a
//! 9 × 7 board turned up to ±0.5 rad, 0.45–0.6 m away. Each feature's blur
//! width is its defocus, `σ = 0.6 + 8·|z − z_f|/z_f` px around a focus
//! distance `z_f`, so it varies across a tilted board as it does on a real
//! one; the observed centre sits at `π(θ; T·P) + σ·c` plus Gaussian noise.

#![allow(missing_docs)]

use nalgebra::{Translation3, UnitQuaternion};
use vision_calibration_core::synthetic::planar::grid_points;
use vision_calibration_core::synthetic::poses::{seeded_tilts, tilted_board_poses};
use vision_calibration_core::{
    BlurShift, BrownConrady5, CameraFix, CameraParams, CorrespondenceView, DistortionParams,
    FxFyCxCy, Iso3, NoMeta, PlanarDataset, PointBlur, ProjectionParams, Pt2, RigDataset, RigView,
    RigViewObs, ScheimpflugParams, SensorParams, TargetCover, View,
};
use vision_calibration_optim::{
    BackendSolveOptions, HandeyeDataset, HandeyeMode, HandeyeParams, HandeyeSolution,
    HandeyeSolveOptions, PlanarIntrinsicsEstimate, PlanarIntrinsicsParams,
    PlanarIntrinsicsSolveOptions, RigExtrinsicsEstimate, RigExtrinsicsParams,
    RigExtrinsicsSolveOptions, RobotPoseMeta, SolverBackend, optimize_handeye,
    optimize_planar_intrinsics, optimize_rig_extrinsics,
};

const FOCUS_M: f64 = 0.52;
const NOISE_PX: f64 = 0.1;

/// SplitMix64, for seeded Gaussian noise without a dependency.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn camera() -> CameraParams {
    CameraParams::new(
        ProjectionParams::Pinhole,
        DistortionParams::BrownConrady5 {
            params: BrownConrady5 {
                k1: -0.15,
                k2: 0.08,
                iters: 8,
                ..BrownConrady5::default()
            },
        },
        SensorParams::Scheimpflug {
            params: ScheimpflugParams {
                tilt_x: 0.04,
                tilt_y: -0.025,
            },
        },
        FxFyCxCy {
            fx: 1200.0,
            fy: 1190.0,
            cx: 640.0,
            cy: 480.0,
        },
    )
}

/// The radial terms and the tilt free, `k3` and the tangential terms held.
fn fix() -> CameraFix {
    let mut fix = CameraFix::default();
    fix.distortion = Some(vec!["k3".into(), "p1".into(), "p2".into()]);
    fix
}

fn poses(views: usize, seed: u64) -> Vec<Iso3> {
    tilted_board_poses(&seeded_tilts(views, 0.5, seed), (0.12, 0.09), 0.45, 0.012)
}

/// Views of the board at `poses`, each point blurred by its defocus and
/// observed at its projection plus `σ·shift` and noise from `seed`.
fn dataset(poses: &[Iso3], shift: BlurShift, seed: u64) -> PlanarDataset {
    dataset_with_noise(poses, shift, seed, NOISE_PX)
}

fn dataset_with_noise(poses: &[Iso3], shift: BlurShift, seed: u64, noise_px: f64) -> PlanarDataset {
    let mut noise = Rng(seed);
    let views = poses
        .iter()
        .map(|pose| View::without_meta(observe(pose, shift, None, noise_px, &mut noise)))
        .collect();
    PlanarDataset::new(views).unwrap()
}

/// The board seen at `cam_se3_target` through `cover`, each point blurred
/// by its defocus and observed at its projection plus `σ·shift` and noise.
fn observe(
    cam_se3_target: &Iso3,
    shift: BlurShift,
    cover: Option<&TargetCover>,
    noise_px: f64,
    noise: &mut Rng,
) -> CorrespondenceView {
    let model = camera().build().unwrap();
    let board = grid_points(9, 7, 0.03);
    {
        {
            let pose = cam_se3_target;
            let (mut p3, mut p2, mut blur) = (Vec::new(), Vec::new(), Vec::new());
            for point in &board {
                let seen = cover.map_or(*point, |c| c.exit_point_in_view(pose, point));
                let in_camera = pose.transform_point(&seen);
                let Some(uv) = model.project_point(&in_camera) else {
                    continue;
                };
                let sigma = 0.6 + 8.0 * (in_camera.z - FOCUS_M).abs() / FOCUS_M;
                let [du, dv] = shift.shift_px(sigma);
                p3.push(*point);
                p2.push(Pt2::new(
                    uv.x + du + noise_px * noise.gauss(),
                    uv.y + dv + noise_px * noise.gauss(),
                ));
                blur.push(Some(
                    PointBlur::new([sigma * sigma, 0.0, sigma * sigma], [[0.0; 3]; 3]).unwrap(),
                ));
            }
            CorrespondenceView::new(p3, p2)
                .unwrap()
                .with_blur(blur)
                .unwrap()
        }
    }
}

/// The truth with the intrinsics off by 0.4 % and the tilt by 5 mrad.
fn start(poses: &[Iso3]) -> PlanarIntrinsicsParams {
    let mut camera = camera();
    camera.intrinsics.fx *= 1.004;
    camera.intrinsics.fy *= 0.997;
    camera.intrinsics.cx += 2.0;
    camera.intrinsics.cy -= 1.5;
    if let SensorParams::Scheimpflug { params } = &mut camera.sensor {
        params.tilt_x += 0.005;
        params.tilt_y -= 0.005;
    }
    PlanarIntrinsicsParams::new(camera, poses.to_vec()).unwrap()
}

fn solve(
    dataset: &PlanarDataset,
    initial: PlanarIntrinsicsParams,
    estimate_blur_shift: bool,
    backend: SolverBackend,
) -> PlanarIntrinsicsEstimate {
    let opts = PlanarIntrinsicsSolveOptions {
        fix: fix(),
        estimate_blur_shift,
        ..Default::default()
    };
    let initial = if estimate_blur_shift {
        initial.with_blur_shift(Some(BlurShift::ZERO))
    } else {
        initial
    };
    optimize_planar_intrinsics(
        dataset,
        &initial,
        opts,
        BackendSolveOptions {
            backend,
            max_iters: 200,
            ..Default::default()
        },
    )
    .expect("planar solve")
}

fn std_dev(estimate: &PlanarIntrinsicsEstimate, label: &str) -> f64 {
    estimate
        .uncertainty
        .covariance()
        .and_then(|c| c.std_dev(label))
        .unwrap_or_else(|| panic!("no σ for {label}"))
}

fn tilt(camera: &CameraParams) -> (f64, f64) {
    match camera.sensor {
        SensorParams::Scheimpflug { params } => (params.tilt_x, params.tilt_y),
        _ => panic!("not tilted"),
    }
}

/// The camera's principal point and tilt, each in units of its stated σ
/// away from the truth: `[cx, cy, tilt_x, tilt_y]`.
fn z_scores(estimate: &PlanarIntrinsicsEstimate) -> [f64; 4] {
    let truth = camera();
    let (tx, ty) = tilt(&estimate.params.camera);
    let (tx0, ty0) = tilt(&truth);
    let k = estimate.params.camera.intrinsics;
    [
        (k.cx - truth.intrinsics.cx) / std_dev(estimate, "cx"),
        (k.cy - truth.intrinsics.cy) / std_dev(estimate, "cy"),
        (tx - tx0) / std_dev(estimate, "tilt_x"),
        (ty - ty0) / std_dev(estimate, "tilt_y"),
    ]
}

/// RMS pixel error on `held_out` views of the camera and shift of
/// `estimate`, each view's pose solved with both held.
fn held_out_rms(
    estimate: &PlanarIntrinsicsEstimate,
    held_out: &PlanarDataset,
    poses: &[Iso3],
) -> f64 {
    let camera = estimate.params.camera.clone();
    let spec = camera.spec().unwrap();
    let initial = PlanarIntrinsicsParams::new(camera, poses.to_vec())
        .unwrap()
        .with_blur_shift(estimate.params.blur_shift);
    let fit = optimize_planar_intrinsics(
        held_out,
        &initial,
        PlanarIntrinsicsSolveOptions {
            fix: CameraFix::all(spec),
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .expect("held-out pose solve");
    let points: usize = held_out.views.iter().map(|v| v.obs.len()).sum();
    (2.0 * fit.report.final_cost / points as f64).sqrt()
}

/// An injected shift is recovered within its stated σ on both backends, and
/// the backends agree; the camera's principal point and tilt land within
/// their σ of the truth.
#[test]
fn shift_is_recovered_on_both_backends() {
    let truth = BlurShift::new(0.12, -0.2).unwrap();
    let poses = poses(14, 3);
    let data = dataset(&poses, truth, 7);
    let tiny = solve(&data, start(&poses), true, SolverBackend::TinySolver);
    let factrs = solve(&data, start(&poses), true, SolverBackend::Factrs);
    let c = tiny.params.blur_shift.unwrap();
    let (su, sv) = (
        std_dev(&tiny, "blur_shift.u"),
        std_dev(&tiny, "blur_shift.v"),
    );
    eprintln!(
        "c = ({:.4} ± {su:.4}, {:.4} ± {sv:.4}), z [cx, cy, tx, ty] = {:.2?}",
        c.u(),
        c.v(),
        z_scores(&tiny)
    );
    assert!((c.u() - truth.u()).abs() < 3.0 * su, "u {} ± {su}", c.u());
    assert!((c.v() - truth.v()).abs() < 3.0 * sv, "v {} ± {sv}", c.v());
    assert!(su < 0.03 && sv < 0.03, "σ(c) ({su}, {sv})");
    for z in z_scores(&tiny) {
        assert!(z.abs() < 3.0, "{:?}", z_scores(&tiny));
    }
    let cf = factrs.params.blur_shift.unwrap();
    assert!((c.u() - cf.u()).abs() < 1e-6 && (c.v() - cf.v()).abs() < 1e-6);
    let sf = std_dev(&factrs, "blur_shift.u");
    assert!((su - sf).abs() < 1e-3 * su, "σ {su} vs {sf}");
}

/// On data without a shift the term finds none, moves the camera by a
/// fraction of its σ and does not fit held-out views better than the
/// injected noise.
#[test]
fn no_shift_is_invented_on_plain_data() {
    let poses = poses(14, 3);
    let data = dataset(&poses, BlurShift::ZERO, 11);
    let held_poses = tilted_board_poses(&seeded_tilts(6, 0.5, 91), (0.12, 0.09), 0.47, 0.015);
    let held = dataset(&held_poses, BlurShift::ZERO, 12);
    for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
        let without = solve(&data, start(&poses), false, backend);
        let with = solve(&data, start(&poses), true, backend);
        let c = with.params.blur_shift.unwrap();
        let (su, sv) = (
            std_dev(&with, "blur_shift.u"),
            std_dev(&with, "blur_shift.v"),
        );
        assert!(
            c.u().abs() < 3.0 * su && c.v().abs() < 3.0 * sv,
            "{c:?} ± ({su}, {sv})"
        );
        let (k0, k1) = (
            without.params.camera.intrinsics,
            with.params.camera.intrinsics,
        );
        let moved = [
            (k1.cx - k0.cx) / std_dev(&without, "cx"),
            (k1.cy - k0.cy) / std_dev(&without, "cy"),
            (k1.fx - k0.fx) / std_dev(&without, "fx"),
            (tilt(&with.params.camera).0 - tilt(&without.params.camera).0)
                / std_dev(&without, "tilt_x"),
            (tilt(&with.params.camera).1 - tilt(&without.params.camera).1)
                / std_dev(&without, "tilt_y"),
        ];
        let (rms_without, rms_with) = (
            held_out_rms(&without, &held, &held_poses),
            held_out_rms(&with, &held, &held_poses),
        );
        eprintln!(
            "{backend:?}: c = ({:.4} ± {su:.4}, {:.4} ± {sv:.4}); camera moved {moved:.2?} σ; \
             held-out {rms_without:.4} → {rms_with:.4} px",
            c.u(),
            c.v()
        );
        // The shift's own scatter moves the camera along their correlation;
        // with it 3σ from zero at most, the camera stays within its σ.
        for m in moved {
            assert!(m.abs() < 3.0, "{moved:?}");
        }
        // The RMS of the 2-D error of a point is `√2·NOISE_PX`.
        assert!(
            rms_with > 0.95 * 2f64.sqrt() * NOISE_PX,
            "held-out {rms_with}"
        );
        assert!(
            rms_with > rms_without - 0.002,
            "{rms_with} vs {rms_without}"
        );
    }
}

/// Without the term a shift biases the principal point and the tilt: on
/// noiseless data the fit without it lands off the truth, the fit with it
/// on it. The bias is the same at any noise and any number of views; it is
/// set against the σ of this design at 0.1 px.
#[test]
fn shift_biases_tilt_and_principal_point_unless_modelled() {
    let truth = BlurShift::new(0.12, -0.2).unwrap();
    let poses = poses(14, 3);
    let exact = dataset_with_noise(&poses, truth, 5, 0.0);
    let noisy = dataset(&poses, truth, 5);
    let sigma = solve(&noisy, start(&poses), true, SolverBackend::TinySolver);
    let without = solve(&exact, start(&poses), false, SolverBackend::TinySolver);
    let with = solve(&exact, start(&poses), true, SolverBackend::TinySolver);
    let truth_camera = camera();
    let offsets = |e: &PlanarIntrinsicsEstimate| {
        let k = e.params.camera.intrinsics;
        let (tx, ty) = tilt(&e.params.camera);
        let (tx0, ty0) = tilt(&truth_camera);
        [
            k.cx - truth_camera.intrinsics.cx,
            k.cy - truth_camera.intrinsics.cy,
            (tx - tx0).to_degrees(),
            (ty - ty0).to_degrees(),
        ]
    };
    let sigmas = [
        std_dev(&sigma, "cx"),
        std_dev(&sigma, "cy"),
        std_dev(&sigma, "tilt_x").to_degrees(),
        std_dev(&sigma, "tilt_y").to_degrees(),
    ];
    let (d0, d1) = (offsets(&without), offsets(&with));
    eprintln!(
        "[cx px, cy px, tilt_x °, tilt_y °]: bias without {d0:.4?}, with {d1:?}; \
         σ at {NOISE_PX} px {sigmas:.4?}; rms without {:.4}, with {:.2e}",
        without.mean_reproj_error, with.mean_reproj_error
    );
    for d in d1 {
        assert!(d.abs() < 1e-4, "{d1:?}");
    }
    assert!(with.mean_reproj_error < 1e-6);
    // Measured: tilt_x off by 1.5 σ and cy by 1.2 σ of this design (14
    // views of 63 points); the bias stays as σ shrinks with more data.
    assert!(
        d0.iter().zip(&sigmas).any(|(d, s)| d.abs() > 1.0 * s),
        "no bias without the term: {d0:?} vs σ {sigmas:?}"
    );
}

/// Features all equally blurred leave the shift a principal-point shift:
/// estimating it is refused, holding it is not.
#[test]
fn equal_blur_is_refused_and_missing_blur_is_refused() {
    let poses = poses(8, 3);
    let mut data = dataset(&poses, BlurShift::ZERO, 1);
    for view in &mut data.views {
        let n = view.obs.len();
        let flat = vec![Some(PointBlur::new([1.0, 0.0, 1.0], [[0.0; 3]; 3]).unwrap()); n];
        view.obs = view.obs.clone().with_blur(flat).unwrap();
    }
    let initial = start(&poses).with_blur_shift(Some(BlurShift::ZERO));
    let run = |estimate_blur_shift| {
        optimize_planar_intrinsics(
            &data,
            &initial,
            PlanarIntrinsicsSolveOptions {
                fix: fix(),
                estimate_blur_shift,
                ..Default::default()
            },
            BackendSolveOptions::default(),
        )
    };
    let err = run(true).unwrap_err().to_string();
    assert!(err.contains("principal-point shift"), "{err}");
    assert!(run(false).is_ok());

    let mut missing = dataset(&poses, BlurShift::ZERO, 1);
    let n = missing.views[2].obs.len();
    missing.views[2].obs = missing.views[2]
        .obs
        .clone()
        .with_blur(vec![None; n])
        .unwrap();
    let err = optimize_planar_intrinsics(
        &missing,
        &initial,
        PlanarIntrinsicsSolveOptions {
            fix: fix(),
            estimate_blur_shift: true,
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("have none"), "{err}");
}

const SHIFTS: [(f64, f64); 2] = [(0.12, -0.2), (-0.1, 0.06)];

/// A two-camera rig 8 cm apart, both cameras the tilted one, over the
/// planar test's board poses (rig frame = camera 0), each camera with its
/// own shift from `SHIFTS`, the board under `cover` when there is one.
fn rig_scene(cover: Option<TargetCover>, seed: u64) -> (Vec<Iso3>, Vec<Iso3>, RigDataset<NoMeta>) {
    let cam_se3_rig = vec![
        Iso3::identity(),
        Iso3::from_parts(
            Translation3::new(-0.08, 0.004, 0.01),
            UnitQuaternion::from_euler_angles(0.01, 0.12, -0.02),
        ),
    ];
    let rig_se3_target = poses(14, 3);
    let mut noise = Rng(seed);
    let views = rig_se3_target
        .iter()
        .map(|rig_se3_target| {
            let cameras = cam_se3_rig
                .iter()
                .zip(SHIFTS)
                .map(|(cam_se3_rig, (u, v))| {
                    let shift = BlurShift::new(u, v).unwrap();
                    let pose = cam_se3_rig * rig_se3_target;
                    Some(observe(&pose, shift, cover.as_ref(), NOISE_PX, &mut noise))
                })
                .collect();
            RigView::new(RigViewObs::new(cameras), NoMeta)
        })
        .collect();
    (
        cam_se3_rig,
        rig_se3_target,
        RigDataset::new(views, 2).unwrap(),
    )
}

fn rig_start(cam_se3_rig: &[Iso3], rig_se3_target: &[Iso3]) -> RigExtrinsicsParams {
    let camera = start(rig_se3_target).camera;
    let nudge = Iso3::from_parts(
        Translation3::new(0.001, -0.0007, 0.0005),
        UnitQuaternion::from_euler_angles(0.002, -0.0015, 0.001),
    );
    RigExtrinsicsParams::new(
        vec![camera; 2],
        vec![cam_se3_rig[0], nudge * cam_se3_rig[1]],
        rig_se3_target.to_vec(),
    )
    .with_blur_shifts(Some(vec![BlurShift::ZERO; 2]))
}

fn rig_std_dev(estimate: &RigExtrinsicsEstimate, label: &str) -> f64 {
    estimate
        .uncertainty
        .covariance()
        .and_then(|c| c.std_dev(label))
        .unwrap_or_else(|| panic!("no σ for {label}"))
}

/// Each rig camera's shift is recovered within its σ on both backends, alone
/// and with the board under a given cover; the backends agree.
#[test]
fn rig_recovers_each_cameras_shift() {
    let cover = TargetCover::new(0.0015, 1.5).unwrap();
    for given_cover in [None, Some(cover)] {
        let (cam_se3_rig, rig_se3_target, dataset) = rig_scene(given_cover, 17);
        let solve = |backend| {
            optimize_rig_extrinsics(
                dataset.clone(),
                rig_start(&cam_se3_rig, &rig_se3_target).with_target_cover(given_cover),
                RigExtrinsicsSolveOptions {
                    fix: vec![fix(); 2],
                    fix_extrinsics: vec![true, false],
                    estimate_blur_shift: true,
                    ..Default::default()
                },
                BackendSolveOptions {
                    backend,
                    max_iters: 200,
                    ..Default::default()
                },
            )
            .expect("rig solve")
        };
        let (tiny, factrs) = (
            solve(SolverBackend::TinySolver),
            solve(SolverBackend::Factrs),
        );
        let shifts = tiny.params.blur_shifts.clone().unwrap();
        for (cam, (truth, c)) in SHIFTS.iter().zip(&shifts).enumerate() {
            let su = rig_std_dev(&tiny, &format!("cam{cam}.blur_shift.u"));
            let sv = rig_std_dev(&tiny, &format!("cam{cam}.blur_shift.v"));
            eprintln!(
                "cover {:?}, camera {cam}: c = ({:.4} ± {su:.4}, {:.4} ± {sv:.4})",
                given_cover.map(|c| c.thickness_m()),
                c.u(),
                c.v()
            );
            assert!(
                (c.u() - truth.0).abs() < 3.0 * su,
                "cam {cam} u {} ± {su}",
                c.u()
            );
            assert!(
                (c.v() - truth.1).abs() < 3.0 * sv,
                "cam {cam} v {} ± {sv}",
                c.v()
            );
        }
        for (a, b) in shifts.iter().zip(factrs.params.blur_shifts.unwrap()) {
            assert!((a.u() - b.u()).abs() < 1e-6 && (a.v() - b.v()).abs() < 1e-6);
        }
    }
}

/// A held shift is applied exactly and listed as fixed: on noiseless data
/// with the true shifts held, the rig solve fits to zero residual.
#[test]
fn rig_holds_given_shifts() {
    let (cam_se3_rig, rig_se3_target, mut dataset) = rig_scene(None, 3);
    // The same scene without noise: regenerate with the noise scaled out.
    let mut exact = Rng(3);
    for (view, rig_se3_target) in dataset.views.iter_mut().zip(&rig_se3_target) {
        for (cam, slot) in view.obs.cameras.iter_mut().enumerate() {
            let pose = cam_se3_rig[cam] * rig_se3_target;
            let shift = BlurShift::new(SHIFTS[cam].0, SHIFTS[cam].1).unwrap();
            *slot = Some(observe(&pose, shift, None, 0.0, &mut exact));
        }
    }
    let shifts: Vec<BlurShift> = SHIFTS
        .iter()
        .map(|&(u, v)| BlurShift::new(u, v).unwrap())
        .collect();
    let held = optimize_rig_extrinsics(
        dataset.clone(),
        rig_start(&cam_se3_rig, &rig_se3_target).with_blur_shifts(Some(shifts.clone())),
        RigExtrinsicsSolveOptions {
            fix: vec![fix(); 2],
            fix_extrinsics: vec![true, false],
            ..Default::default()
        },
        BackendSolveOptions {
            max_iters: 200,
            ..Default::default()
        },
    )
    .expect("rig solve");
    assert!(held.mean_reproj_error < 1e-6, "{}", held.mean_reproj_error);
    assert_eq!(held.params.blur_shifts, Some(shifts));
    let fixed = held.uncertainty.covariance().unwrap().fixed.clone();
    for label in ["cam0.blur_shift.u", "cam1.blur_shift.v"] {
        assert!(fixed.iter().any(|l| l == label), "{fixed:?}");
    }
}

/// The hand-eye solve recovers each camera's shift as the rig solve does,
/// eye-in-hand with exact robot poses, on both backends.
#[test]
fn handeye_recovers_each_cameras_shift() {
    let (cam_se3_rig, rig_se3_target, dataset) = rig_scene(None, 29);
    let gripper_se3_rig = Iso3::from_parts(
        Translation3::new(0.02, -0.01, 0.15),
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
    );
    let base_se3_target = Iso3::from_parts(
        Translation3::new(0.5, 0.1, 0.02),
        UnitQuaternion::from_euler_angles(3.1, 0.05, -0.4),
    );
    let views = dataset
        .views
        .iter()
        .zip(&rig_se3_target)
        .map(|(v, rig_se3_target)| {
            let base_se3_gripper =
                base_se3_target * rig_se3_target.inverse() * gripper_se3_rig.inverse();
            RigView::new(v.obs.clone(), RobotPoseMeta::new(base_se3_gripper))
        })
        .collect();
    let dataset = HandeyeDataset::new(views, 2, HandeyeMode::EyeInHand).unwrap();
    let start = rig_start(&cam_se3_rig, &rig_se3_target);
    let params = HandeyeParams::new(
        start.cameras,
        start.cam_se3_rig,
        HandeyeSolution::new(HandeyeMode::EyeInHand, gripper_se3_rig, base_se3_target),
    )
    .with_blur_shifts(start.blur_shifts);
    let solve = |backend| {
        optimize_handeye(
            dataset.clone(),
            params.clone(),
            HandeyeSolveOptions {
                fix: vec![fix(); 2],
                fix_extrinsics: vec![true, false],
                estimate_blur_shift: true,
                ..Default::default()
            },
            BackendSolveOptions {
                backend,
                max_iters: 200,
                ..Default::default()
            },
        )
        .expect("hand-eye solve")
    };
    let (tiny, factrs) = (
        solve(SolverBackend::TinySolver),
        solve(SolverBackend::Factrs),
    );
    let shifts = tiny.params.blur_shifts.clone().unwrap();
    let cov = tiny.uncertainty.covariance().unwrap();
    for (cam, (truth, c)) in SHIFTS.iter().zip(&shifts).enumerate() {
        let su = cov.std_dev(&format!("cam{cam}.blur_shift.u")).unwrap();
        let sv = cov.std_dev(&format!("cam{cam}.blur_shift.v")).unwrap();
        eprintln!(
            "hand-eye camera {cam}: c = ({:.4} ± {su:.4}, {:.4} ± {sv:.4})",
            c.u(),
            c.v()
        );
        assert!((c.u() - truth.0).abs() < 3.0 * su);
        assert!((c.v() - truth.1).abs() < 3.0 * sv);
    }
    for (a, b) in shifts.iter().zip(factrs.params.blur_shifts.unwrap()) {
        assert!((a.u() - b.u()).abs() < 1e-6 && (a.v() - b.v()).abs() < 1e-6);
    }
}

/// Monte-Carlo agreement of the stated σ(c): over seeded noise draws the
/// scatter of each component matches its mean stated standard deviation.
#[test]
#[ignore = "Monte-Carlo gate; run with --ignored (scripts/uncertainty_gates.py)"]
fn blur_shift_sigma_matches_monte_carlo() {
    let truth = BlurShift::new(0.12, -0.2).unwrap();
    let poses = poses(14, 3);
    let trials: u64 = 200;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let trial = |seed: u64| {
        let data = dataset(&poses, truth, 5000 + seed);
        let e = solve(&data, start(&poses), true, SolverBackend::TinySolver);
        let c = e.params.blur_shift.unwrap();
        (
            [c.u(), c.v()],
            [std_dev(&e, "blur_shift.u"), std_dev(&e, "blur_shift.v")],
        )
    };
    let results: Vec<([f64; 2], [f64; 2])> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads as u64)
            .map(|k| {
                let trial = &trial;
                scope.spawn(move || {
                    (k..trials)
                        .step_by(threads)
                        .map(|seed| (seed, trial(seed)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<_> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        all.sort_by_key(|(seed, _)| *seed);
        all.into_iter().map(|(_, r)| r).collect()
    });
    let n = results.len() as f64;
    for (axis, name, true_value) in [(0, "u", truth.u()), (1, "v", truth.v())] {
        let values: Vec<f64> = results.iter().map(|r| r.0[axis]).collect();
        let mean = values.iter().sum::<f64>() / n;
        let scatter = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let stated = (results.iter().map(|r| r.1[axis].powi(2)).sum::<f64>() / n).sqrt();
        let ratio = scatter / stated;
        eprintln!(
            "{trials} trials, {name}: mean {mean:.5}, scatter {scatter:.5}, stated {stated:.5}, \
             ratio {ratio:.3}"
        );
        // 200 draws put the scatter's own relative standard error at 5 %.
        assert!(
            (0.85..1.15).contains(&ratio),
            "{name}: scatter/stated = {ratio}"
        );
        assert!(
            (mean - true_value).abs() < 3.0 * scatter / n.sqrt(),
            "{name} biased: {mean}"
        );
    }
}
