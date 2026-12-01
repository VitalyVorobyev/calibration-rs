//! Synthetic-GT matrix test for the single-camera hand-eye family
//! (math note: `docs/notes/hand-eye.md`).
//!
//! Ground-truth grid × noise levels: every cell builds an exact synthetic
//! dataset via `vision_calibration::synthetic`, runs the *standard*
//! `step_intrinsics_init → step_intrinsics_optimize → step_handeye_init →
//! step_handeye_optimize` pipeline, and asserts hand-eye rotation/translation
//! recovery plus a reprojection error consistent with the injected noise
//! floor. It also covers the EyeToHand convention and the base-frame gauge
//! invariance of the recovered hand-eye transform.

#![allow(missing_docs)]

use vision_calibration::common::RobotPoseMeta;
use vision_calibration::common::config::RobotPoseConfig;
use vision_calibration::core::{
    BrownConrady5, FxFyCxCy, Iso3, PinholeCamera, Pt3, Uncertainty, make_pinhole_camera,
};
use vision_calibration::optim::{HandeyeMode, SolverBackend};
use vision_calibration::session::CalibrationSession;
use vision_calibration::single_cam_handeye::{
    SingleCamHandeyeConfig, SingleCamHandeyeExport, SingleCamHandeyeInput, SingleCamHandeyeProblem,
    SingleCamHandeyeSolution, SingleCamHandeyeView, step_handeye_init, step_handeye_optimize,
    step_intrinsics_init, step_intrinsics_optimize,
};
use vision_calibration::synthetic::poses::make_iso;
use vision_calibration::synthetic::{noise::UniformPixelNoise, planar, poses};

/// One cell of the ground-truth grid: a focal regime and a hand-eye transform.
struct GtCell {
    fx: f64,
    fy: f64,
    /// Hand-eye ground truth (`gripper_se3_cam`, `T_G_C`) for EyeInHand.
    handeye: Iso3,
    label: &'static str,
}

/// Board shared by every cell: a 9×7 grid of 30 mm cells (63 points).
fn board() -> Vec<Pt3> {
    planar::grid_points(9, 7, 0.03)
}

/// Robot stations (`base_se3_gripper`, `T_B_G`) with strongly diverse rotation
/// axes. Hand-eye identifiability *requires* ≥ 2 relative motions with
/// non-parallel rotation axes (see the math note, §identifiability): the
/// roll/pitch/yaw mix of the shared station table supplies that, and its
/// translation ramp spreads the target distance so Zhang's intrinsics init is
/// well posed too.
fn robot_poses() -> Vec<Iso3> {
    poses::robot_stations(9, 0)
}

fn camera(fx: f64, fy: f64) -> PinholeCamera {
    make_pinhole_camera(
        FxFyCxCy {
            fx,
            fy,
            cx: 512.0,
            cy: 384.0,
        },
        // Zero distortion: this family's proof pack isolates the hand-eye
        // geometry; the distortion sub-model is covered by the planar pack.
        BrownConrady5::default(),
    )
}

/// (Δtranslation in metres, Δrotation angle in radians) between two poses.
fn pose_error(a: &Iso3, b: &Iso3) -> (f64, f64) {
    let e = poses::pose_error(a, b);
    (e.trans, e.rot_rad())
}

/// Build the per-view EyeInHand observations for a ground-truth
/// `(camera, handeye X = T_G_C, target Y = T_B_T)`, with deterministic pixel
/// noise. The camera pose per view is `T_C_T_i = (T_B_G_i · X)^-1 · Y`.
fn eye_in_hand_views(
    camera: &PinholeCamera,
    board: &[Pt3],
    robot_poses: &[Iso3],
    handeye: &Iso3,
    target_in_base: &Iso3,
    noise: &UniformPixelNoise,
) -> Vec<SingleCamHandeyeView> {
    let cam_poses: Vec<Iso3> = robot_poses
        .iter()
        .map(|tbg| (tbg * handeye).inverse() * target_in_base)
        .collect();
    let obs = planar::project_views_noisy(camera, board, &cam_poses, noise)
        .expect("all board points projectable in every view");
    obs.into_iter()
        .zip(robot_poses.iter())
        .map(|(obs, tbg)| SingleCamHandeyeView::new(obs, RobotPoseMeta::new(*tbg)))
        .collect()
}

/// Run the standard four-step single-cam hand-eye pipeline and export.
fn solve(input: SingleCamHandeyeInput, mode: HandeyeMode) -> SingleCamHandeyeExport {
    solve_with(input, mode, true)
}

/// Same, with control over robot-pose refinement (the default is `true`):
/// both solver backends, checked to agree; the default backend's export.
fn solve_with(
    input: SingleCamHandeyeInput,
    mode: HandeyeMode,
    refine_robot_poses: bool,
) -> SingleCamHandeyeExport {
    let tiny = solve_on(
        input.clone(),
        mode,
        refine_robot_poses,
        SolverBackend::TinySolver,
    );
    let factrs = solve_on(input, mode, refine_robot_poses, SolverBackend::Factrs);
    // In units of the result's own σ: each backend stops on its own path to
    // the same minimum, and with refined robot poses the hand-eye is
    // determined by their priors, to millimetres here.
    let Uncertainty::Available(cov) = &tiny.uncertainty else {
        panic!("no covariance: {:?}", tiny.uncertainty);
    };
    let sd = |label: &str| cov.std_dev(label).expect("estimated parameter");
    let (a, b) = (&tiny.camera.intrinsics, &factrs.camera.intrinsics);
    for (name, x, y) in [
        ("fx", a.fx, b.fx),
        ("fy", a.fy, b.fy),
        ("cx", a.cx, b.cx),
        ("cy", a.cy, b.cy),
    ] {
        assert!(
            (x - y).abs() <= 0.05 * sd(name),
            "backends disagree on {name}: {x} vs {y} (σ {})",
            sd(name)
        );
    }
    if let (
        SingleCamHandeyeSolution::EyeInHand {
            gripper_se3_cam: a, ..
        },
        SingleCamHandeyeSolution::EyeInHand {
            gripper_se3_cam: b, ..
        },
    ) = (tiny.handeye, factrs.handeye)
    {
        let (dt, dr) = pose_error(&a, &b);
        let min_sd = |axes: [&str; 3]| {
            axes.iter()
                .map(|c| sd(&format!("gripper_se3_cam.{c}")))
                .fold(f64::INFINITY, f64::min)
        };
        let (st, sr) = (min_sd(["tx", "ty", "tz"]), min_sd(["rx", "ry", "rz"]));
        assert!(
            dt <= 0.05 * st && dr <= 0.05 * sr,
            "hand-eye {dt} m / {dr} rad apart (σ {st} m / {sr} rad)"
        );
    }
    tiny
}

fn solve_on(
    input: SingleCamHandeyeInput,
    mode: HandeyeMode,
    refine_robot_poses: bool,
    backend: SolverBackend,
) -> SingleCamHandeyeExport {
    let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
    let mut config = SingleCamHandeyeConfig::default();
    config.handeye_init.handeye_mode = mode;
    if !refine_robot_poses {
        config.handeye_optimize.robot_poses = RobotPoseConfig::Exact;
    }
    config.solver.backend = backend;
    session.set_config(config).expect("config");
    session.set_input(input).expect("input");
    step_intrinsics_init(&mut session, None).expect("intrinsics init");
    step_intrinsics_optimize(&mut session, None).expect("intrinsics optimize");
    step_handeye_init(&mut session, None).expect("handeye init");
    step_handeye_optimize(&mut session, None).expect("handeye optimize");
    session.export().expect("export")
}

#[test]
fn single_cam_handeye_recovers_gt_across_grid_and_noise() {
    // Two hand-eye regimes: a modest offset and a larger rotated/translated one.
    let x_small = make_iso((0.10, -0.05, 0.02), (0.05, -0.03, 0.08));
    let x_large = make_iso((0.25, 0.18, -0.12), (-0.09, 0.06, 0.12));

    let grid = [
        GtCell {
            fx: 800.0,
            fy: 780.0,
            handeye: x_small,
            label: "f800/X_small",
        },
        GtCell {
            fx: 800.0,
            fy: 780.0,
            handeye: x_large,
            label: "f800/X_large",
        },
        GtCell {
            fx: 1200.0,
            fy: 1200.0,
            handeye: x_small,
            label: "f1200/X_small",
        },
    ];
    let noise_levels = [0.0, 0.15, 0.30];

    // Target fixed in the base frame, ~1 m in front, mildly tilted so the
    // near-identity robot station is not degenerately fronto-parallel.
    let target_in_base = make_iso((0.05, -0.08, 0.0), (-0.10, -0.08, 1.0));

    let board = board();
    let robot_poses = robot_poses();

    for cell in &grid {
        let cam_gt = camera(cell.fx, cell.fy);
        for &noise_px in &noise_levels {
            let noise = UniformPixelNoise {
                seed: 7,
                max_abs_px: noise_px,
            };
            let views = eye_in_hand_views(
                &cam_gt,
                &board,
                &robot_poses,
                &cell.handeye,
                &target_in_base,
                &noise,
            );
            let input = SingleCamHandeyeInput::new(views).expect("input");
            let export = solve(input, HandeyeMode::EyeInHand);

            let SingleCamHandeyeSolution::EyeInHand {
                gripper_se3_cam: x_est,
                ..
            } = export.handeye
            else {
                panic!("an eye-in-hand export");
            };
            let (dt, dang) = pose_error(&x_est, &cell.handeye);
            let label = format!("{} noise={noise_px}px", cell.label);

            // Focal recovery (relative). Exact data must be tight; noisy cells
            // scale with the injected amplitude.
            let focal_tol = if noise_px == 0.0 { 0.003 } else { 0.03 };
            assert!(
                (export.camera.intrinsics.fx - cell.fx).abs() / cell.fx < focal_tol
                    && (export.camera.intrinsics.fy - cell.fy).abs() / cell.fy < focal_tol,
                "{label}: focal ({}, {}) vs gt ({}, {})",
                export.camera.intrinsics.fx,
                export.camera.intrinsics.fy,
                cell.fx,
                cell.fy
            );

            // Hand-eye rotation recovery (radians). 1e-3 rad ≈ 0.057°.
            let ang_tol = if noise_px == 0.0 { 2.0e-3 } else { 0.02 };
            assert!(
                dang < ang_tol,
                "{label}: hand-eye rotation err {dang} rad > {ang_tol}"
            );

            // Hand-eye translation recovery (metres). The translation DOF is
            // the most noise-sensitive part of the chain (see the math note,
            // §noise sensitivity): it is the ratio of pose residuals to the
            // rank-deficient (R_A − I) blocks. The robot poses here are
            // exact, but the default priors (0.5°, 1 mm) trust them far less,
            // so with noise the hand-eye is determined to about 3 mm per
            // axis: each coordinate must also be within 4σ.
            let trans_tol = if noise_px == 0.0 { 2.0e-3 } else { 1.2e-2 };
            assert!(
                dt < trans_tol,
                "{label}: hand-eye translation err {dt} m > {trans_tol}"
            );
            // The export's per-view target poses follow the hand-eye chain.
            assert_eq!(export.cam_se3_target.len(), robot_poses.len(), "{label}");
            for (i, (got, base_se3_gripper)) in
                export.cam_se3_target.iter().zip(&robot_poses).enumerate()
            {
                let gt = (base_se3_gripper * cell.handeye).inverse() * target_in_base;
                let (dt, dang) = pose_error(got, &gt);
                assert!(
                    dt < 2.0 * trans_tol && dang < 2.0 * ang_tol,
                    "{label}: view {i} cam_se3_target err {dt} m, {dang} rad"
                );
            }
            let Uncertainty::Available(cov) = &export.uncertainty else {
                panic!("{label}: no covariance");
            };
            let rel = cell.handeye.inverse() * x_est;
            let w = rel.rotation.scaled_axis();
            let v = rel.translation.vector;
            for (axis, e) in ["rx", "ry", "rz", "tx", "ty", "tz"]
                .iter()
                .zip([w.x, w.y, w.z, v.x, v.y, v.z])
            {
                let sd = cov
                    .std_dev(&format!("gripper_se3_cam.{axis}"))
                    .expect("hand-eye σ");
                assert!(
                    e.abs() <= 4.0 * sd,
                    "{label}: hand-eye {axis} err {e} > 4σ ({sd})"
                );
            }

            // Residual floor: uniform noise in [−a, a] per axis has expected
            // error-norm mean ≈ 0.765·a; near-zero on exact data.
            let reproj_bound = if noise_px == 0.0 {
                1e-3
            } else {
                noise_px * 0.9 + 0.05
            };
            assert!(
                export.mean_reproj_error <= reproj_bound,
                "{label}: mean reproj {} > bound {reproj_bound}",
                export.mean_reproj_error
            );
        }
    }
}

#[test]
fn single_cam_handeye_eye_to_hand_recovers_gt() {
    // EyeToHand: a scene-fixed camera observes a gripper-mounted target.
    //   handeye = cam_se3_base (T_C_B), target = gripper_se3_target (T_G_T)
    //   T_C_T_i = T_C_B · T_B_G_i · T_G_T
    let cam_gt = camera(950.0, 940.0);
    let cam_se3_base = make_iso((0.08, -0.06, 0.03), (0.02, 0.04, 1.2));
    let gripper_se3_target = make_iso((0.03, 0.05, -0.02), (0.03, -0.02, 0.02));

    let board = board();
    let robot_poses = robot_poses();

    for &noise_px in &[0.0, 0.2] {
        let noise = UniformPixelNoise {
            seed: 11,
            max_abs_px: noise_px,
        };
        let cam_poses: Vec<Iso3> = robot_poses
            .iter()
            .map(|tbg| cam_se3_base * tbg * gripper_se3_target)
            .collect();
        let obs =
            planar::project_views_noisy(&cam_gt, &board, &cam_poses, &noise).expect("projectable");
        let views: Vec<SingleCamHandeyeView> = obs
            .into_iter()
            .zip(robot_poses.iter())
            .map(|(obs, tbg)| SingleCamHandeyeView::new(obs, RobotPoseMeta::new(*tbg)))
            .collect();
        let input = SingleCamHandeyeInput::new(views).expect("input");
        let export = solve(input, HandeyeMode::EyeToHand);

        let SingleCamHandeyeSolution::EyeToHand {
            cam_se3_base: x_est,
            gripper_se3_target: g_est,
        } = export.handeye
        else {
            panic!("an eye-to-hand export");
        };
        let (dt_x, dang_x) = pose_error(&x_est, &cam_se3_base);
        let (dt_g, dang_g) = pose_error(&g_est, &gripper_se3_target);

        // `cam_se3_base` is a *derived*, distant pose (target ~1.2 m away),
        // so its translation is the least-constrained DOF; allow it a little
        // more headroom than the direct DLT output `gripper_se3_target`.
        let (ang_tol, trans_tol, reproj_bound) = if noise_px == 0.0 {
            (3.0e-3, 3.0e-3, 1e-3)
        } else {
            (0.02, 1.2e-2, noise_px * 0.9 + 0.05)
        };
        assert!(
            dang_x < ang_tol && dang_g < ang_tol,
            "noise={noise_px}px: rotation err cam_se3_base={dang_x} gripper_se3_target={dang_g} > {ang_tol}"
        );
        assert!(
            dt_x < trans_tol && dt_g < trans_tol,
            "noise={noise_px}px: translation err cam_se3_base={dt_x} gripper_se3_target={dt_g} > {trans_tol}"
        );
        assert!(
            export.mean_reproj_error <= reproj_bound,
            "noise={noise_px}px: mean reproj {} > {reproj_bound}",
            export.mean_reproj_error
        );

        // The export's rig stands in the base through its hand-eye, which the
        // covariance lists under the labels the rig names it by.
        use vision_calibration::common::CalibratedCameras;
        let rig = export.calibrated_rig().expect("rig");
        assert!(matches!(
            rig.handeye(),
            Some(vision_calibration::core::Handeye::EyeToHand { .. })
        ));
        if noise_px > 0.0 {
            let covariance = export.uncertainty.covariance().expect("covariance");
            for label in rig.handeye_labels().unwrap() {
                assert!(covariance.index(&label).is_some(), "{label} not listed");
            }
        }
    }
}

#[test]
fn single_cam_handeye_base_frame_gauge_invariance() {
    // Rebasing the robot base frame (T_B_G_i → G · T_B_G_i, T_B_T → G · T_B_T)
    // leaves every camera-frame observation identical:
    //   (G·T_B_G · X)^-1 · (G·T_B_T) = X^-1 · T_B_G^-1 · T_B_T.
    // So the recovered hand-eye X and the reprojection error must be invariant
    // to G, while only the fixed target pose absorbs it. This is a genuine
    // gauge of the joint reprojection cost (see the math note, §gauge).
    //
    // Robot-pose refinement is disabled here: the zero-mean se(3) priors are
    // written in the base frame via a left-multiplicative correction, so under
    // rebasing the penalty transforms by Ad_G and is *not* invariant (it mildly
    // breaks this gauge — a real, documented subtlety). With the priors off the
    // reprojection cost is exactly gauge-invariant.
    let cam_gt = camera(880.0, 870.0);
    let handeye = make_iso((0.12, -0.07, 0.04), (0.06, -0.02, 0.09));
    let target_in_base = make_iso((0.04, -0.06, 0.0), (-0.08, -0.05, 1.0));
    let board = board();
    let robot_poses = robot_poses();
    let noise = UniformPixelNoise {
        seed: 5,
        max_abs_px: 0.1,
    };

    let solve_for = |poses: &[Iso3], target: &Iso3| -> SingleCamHandeyeExport {
        let views = eye_in_hand_views(&cam_gt, &board, poses, &handeye, target, &noise);
        let input = SingleCamHandeyeInput::new(views).expect("input");
        solve_with(input, HandeyeMode::EyeInHand, false)
    };

    let base = solve_for(&robot_poses, &target_in_base);

    // Arbitrary rigid rebasing of the base frame.
    let g = make_iso((0.20, -0.35, 0.15), (0.3, -0.4, 0.2));
    let rebased_poses: Vec<Iso3> = robot_poses.iter().map(|p| g * p).collect();
    let rebased_target = g * target_in_base;
    let rebased = solve_for(&rebased_poses, &rebased_target);

    let x_base = *base.handeye.handeye().pose();
    let x_rebased = *rebased.handeye.handeye().pose();
    let (dt, dang) = pose_error(&x_base, &x_rebased);

    // The hand-eye X is gauge-invariant; both solves converge from the same
    // noisy pixels to the same X up to solver tolerance.
    assert!(
        dt < 1e-6 && dang < 1e-6,
        "hand-eye not gauge-invariant under base rebasing: dt={dt} m, dang={dang} rad"
    );
    assert!(
        (base.mean_reproj_error - rebased.mean_reproj_error).abs() < 1e-9,
        "reprojection error not gauge-invariant: {} vs {}",
        base.mean_reproj_error,
        rebased.mean_reproj_error
    );
}
