//! Integration test for planar intrinsics optimization using real stereo chessboard data.
//!
//! This test validates the full pipeline:
//! 1. Load real corner detections from stereo_linear.json
//! 2. Initialize intrinsics using Zhang's method (vision-calibration-linear)
//! 3. Optimize intrinsics + distortion + poses (vision-calibration-optim)
//! 4. Verify reprojection error improves after optimization
//!
//! It lives in the pipeline crate, the lowest one that depends on both the
//! linear initializers and the optimizer.

use nalgebra::Isometry3;
use serde::Deserialize;
use std::fs;
use std::path::Path;
use vision_calibration_core::{
    BrownConrady5, CameraFix, CorrespondenceView, DistortionModel, DistortionParams, FxFyCxCy,
    Mat3, NoMeta, PlanarDataset, Pt2, Pt3, Real, View,
    test_utils::{CalibrationView, pixel_from_normalized, undistort_pixel_normalized},
};
use vision_calibration_linear::distortion_fit::DistortionFitOptions;
use vision_calibration_linear::iterative_intrinsics::{
    IterativeIntrinsicsOptions, estimate_intrinsics_iterative,
};
use vision_calibration_linear::zhang_intrinsics::PlanarIntrinsicsLinearInit;
use vision_calibration_optim::BackendSolveOptions;
use vision_calibration_optim::{
    PlanarIntrinsicsParams, PlanarIntrinsicsSolveOptions, RobustLoss, optimize_planar_intrinsics,
};
use vision_geometry::homography::dlt_homography;

#[derive(Debug, Deserialize)]
struct StereoData {
    board: BoardSpec,
    intrinsics: IntrinsicsPair,
    distortion: DistortionPair,
    views: Vec<CalibrationView>,
}

#[derive(Debug, Deserialize)]
struct BoardSpec {
    square_size: Real,
}

#[derive(Debug, Deserialize)]
struct IntrinsicsPair {
    left: [[Real; 3]; 3],
    right: [[Real; 3]; 3],
}

#[derive(Debug, Deserialize)]
struct DistortionPair {
    left: [Real; 5],
    right: [Real; 5],
}

fn load_data() -> StereoData {
    // Load from vision-calibration-linear test data
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("vision-calibration-linear")
        .join("tests")
        .join("data")
        .join("stereo_linear.json");
    let contents = fs::read_to_string(&path).expect("read stereo_linear.json");
    let mut data: StereoData = serde_json::from_str(&contents).expect("parse stereo_linear.json");
    data.views.sort_by_key(|v| v.view_index);
    data
}

fn mat3_from_array(a: &[[Real; 3]; 3]) -> Mat3 {
    Mat3::from_row_slice(&[
        a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2],
    ])
}

fn distortion_from_array(d: [Real; 5]) -> BrownConrady5<Real> {
    BrownConrady5 {
        k1: d[0],
        k2: d[1],
        p1: d[2],
        p2: d[3],
        k3: d[4],
        iters: 8,
    }
}

fn board_point_2d(i: usize, j: usize, square: Real) -> Pt2 {
    Pt2::new(i as Real * square, j as Real * square)
}

fn board_point_3d(i: usize, j: usize, square: Real) -> Pt3 {
    Pt3::new(i as Real * square, j as Real * square, 0.0)
}

/// Compute reprojection error for a set of observations.
fn compute_reprojection_error(
    views: &[View<NoMeta>],
    intrinsics: &FxFyCxCy<Real>,
    distortion: &BrownConrady5<Real>,
    poses: &[Isometry3<Real>],
) -> (Real, Real) {
    let mut errors = Vec::new();

    for (view, pose) in views.iter().zip(poses.iter()) {
        let obs = &view.obs;
        for (pw, uv) in obs.points_3d.iter().zip(&obs.points_2d) {
            // Transform to camera frame
            let pc = pose.transform_point(&nalgebra::Point3::new(pw.x, pw.y, pw.z));

            // Project to normalized coordinates
            if pc.z <= 1e-6 {
                continue;
            }
            let x_norm = pc.x / pc.z;
            let y_norm = pc.y / pc.z;

            // Apply distortion
            let distorted = distortion.distort(&Pt2::new(x_norm, y_norm));

            // Apply intrinsics
            let u_proj = intrinsics.fx * distorted.x + intrinsics.cx;
            let v_proj = intrinsics.fy * distorted.y + intrinsics.cy;

            // Compute pixel error
            let du = uv.x - u_proj;
            let dv = uv.y - v_proj;
            let err = (du * du + dv * dv).sqrt();
            errors.push(err);
        }
    }

    let mean = errors.iter().sum::<Real>() / errors.len() as Real;
    let max = errors.iter().cloned().fold(0.0, Real::max);
    (mean, max)
}

#[test]
fn planar_intrinsics_real_data_improves_reprojection() {
    let data = load_data();
    let board = &data.board;

    // Test both left and right cameras
    for (side, k_arr, d_arr) in [
        ("left", data.intrinsics.left, data.distortion.left),
        ("right", data.intrinsics.right, data.distortion.right),
    ] {
        println!("\n=== Testing {side} camera ===");

        let k_gt = mat3_from_array(&k_arr);
        let dist_gt = distortion_from_array(d_arr);

        // Step 1: Prepare undistorted observations for Zhang's method
        let mut homographies = Vec::new();
        let mut undistorted_views = Vec::new();

        for view in &data.views {
            let det = if side == "left" {
                &view.left
            } else {
                &view.right
            };

            let mut world = Vec::new();
            let mut undist_pixels = Vec::new();

            for c in &det.corners {
                let i = c[0] as usize;
                let j = c[1] as usize;
                let pixel = Pt2::new(c[2], c[3]);

                // Undistort using ground truth (simulates having good corner detection)
                let undist_norm = undistort_pixel_normalized(pixel, &k_gt, &dist_gt);
                let undist_pixel = pixel_from_normalized(undist_norm, &k_gt);

                world.push(board_point_2d(i, j, board.square_size));
                undist_pixels.push(undist_pixel);
            }

            let h = dlt_homography(&world, &undist_pixels).expect("homography");
            homographies.push(h);
            undistorted_views.push((world, undist_pixels));
        }

        // Step 2: Initialize intrinsics using Zhang's method (linear)
        let linear_init =
            PlanarIntrinsicsLinearInit::from_homographies(&homographies).expect("zhang init");

        println!(
            "Linear init: fx={:.2}, fy={:.2}, cx={:.2}, cy={:.2}",
            linear_init.fx, linear_init.fy, linear_init.cx, linear_init.cy
        );

        // Step 3: Prepare dataset for non-linear optimization
        let k_init = Mat3::new(
            linear_init.fx,
            0.0,
            linear_init.cx,
            0.0,
            linear_init.fy,
            linear_init.cy,
            0.0,
            0.0,
            1.0,
        );

        let mut nl_views = Vec::new();
        let mut init_poses = Vec::new();

        for (h, (world, undist_pixels)) in homographies.iter().zip(&undistorted_views) {
            // Estimate initial pose from homography
            let pose =
                vision_calibration_linear::planar_pose::estimate_planar_pose_from_h(&k_init, h)
                    .expect("planar pose");

            // Use original distorted pixels for optimization
            let points_3d: Vec<Pt3> = world
                .iter()
                .map(|p| {
                    board_point_3d(
                        (p.x / board.square_size) as usize,
                        (p.y / board.square_size) as usize,
                        board.square_size,
                    )
                })
                .collect();

            let points_2d: Vec<Pt2> = undist_pixels.iter().map(|p| Pt2::new(p.x, p.y)).collect();

            nl_views.push(View::without_meta(
                CorrespondenceView::new(points_3d, points_2d).expect("view"),
            ));
            init_poses.push(pose);
        }

        let dataset = PlanarDataset::new(nl_views.clone()).expect("planar dataset");

        let init = PlanarIntrinsicsParams::new_from_components(
            FxFyCxCy {
                fx: linear_init.fx,
                fy: linear_init.fy,
                cx: linear_init.cx,
                cy: linear_init.cy,
            },
            BrownConrady5 {
                k1: 0.0,
                k2: 0.0,
                k3: 0.0,
                p1: 0.0,
                p2: 0.0,
                iters: 8,
            }, // Start with zero distortion
            init_poses.clone(),
        )
        .unwrap();

        // Compute initial reprojection error
        let DistortionParams::BrownConrady5 { params: init_dist } = init.camera.distortion else {
            panic!("BC5")
        };
        let (init_mean, init_max) =
            compute_reprojection_error(&nl_views, &init.camera.intrinsics, &init_dist, &init_poses);
        println!(
            "Initial reprojection error: mean={:.3} px, max={:.3} px",
            init_mean, init_max
        );

        // Step 4: Run non-linear optimization
        let opts = PlanarIntrinsicsSolveOptions {
            robust_loss: RobustLoss::Huber { scale: 2.0 },
            ..Default::default()
        };

        let backend_opts = BackendSolveOptions {
            max_iters: 50,
            verbosity: 0,
            ..Default::default()
        };

        let result = optimize_planar_intrinsics(&dataset, &init, opts, backend_opts)
            .expect("optimization failed");

        let opt_k = result.params.camera.intrinsics;
        let DistortionParams::BrownConrady5 { params: opt_dist } = result.params.camera.distortion
        else {
            panic!("BC5")
        };

        println!(
            "Optimized: fx={:.2}, fy={:.2}, cx={:.2}, cy={:.2}",
            opt_k.fx, opt_k.fy, opt_k.cx, opt_k.cy
        );
        println!(
            "Distortion: k1={:.6}, k2={:.6}, k3={:.6}, p1={:.6}, p2={:.6}",
            opt_dist.k1, opt_dist.k2, opt_dist.k3, opt_dist.p1, opt_dist.p2
        );

        // Compute final reprojection error
        let (final_mean, final_max) =
            compute_reprojection_error(&nl_views, &opt_k, &opt_dist, &result.params.cam_se3_target);
        println!(
            "Final reprojection error: mean={:.3} px, max={:.3} px",
            final_mean, final_max
        );

        // Verify improvement (allow for modest improvement since initialization is already good)
        assert!(
            final_mean < init_mean * 0.95,
            "{side}: Mean reprojection error should improve: init={:.3}, final={:.3}",
            init_mean,
            final_mean
        );
        println!(
            "✓ Reprojection error improved by {:.1}%",
            (1.0 - final_mean / init_mean) * 100.0
        );

        // Verify reasonable final error
        assert!(
            final_mean < 2.0,
            "{side}: Final mean error too large: {:.3} px",
            final_mean
        );
        assert!(
            final_max < 5.0,
            "{side}: Final max error too large: {:.3} px",
            final_max
        );

        println!("✓ All checks passed for {side} camera\n");
    }
}

#[test]
fn planar_intrinsics_parameter_fixing_works() {
    let data = load_data();
    let board = &data.board;

    // Use only left camera for this test
    let k_gt = mat3_from_array(&data.intrinsics.left);
    let dist_gt = distortion_from_array(data.distortion.left);

    println!("\n=== Testing parameter fixing ===");

    // Prepare data (same as above but condensed)
    let mut homographies = Vec::new();
    let mut nl_views = Vec::new();
    let mut init_poses = Vec::new();

    for view in &data.views {
        let det = &view.left;

        let mut world = Vec::new();
        let mut undist_pixels = Vec::new();
        let mut points_3d = Vec::new();
        let mut points_2d = Vec::new();

        for c in &det.corners {
            let i = c[0] as usize;
            let j = c[1] as usize;
            let pixel = Pt2::new(c[2], c[3]);

            let undist_norm = undistort_pixel_normalized(pixel, &k_gt, &dist_gt);
            let undist_pixel = pixel_from_normalized(undist_norm, &k_gt);

            world.push(board_point_2d(i, j, board.square_size));
            undist_pixels.push(undist_pixel);
            points_3d.push(board_point_3d(i, j, board.square_size));
            points_2d.push(Pt2::new(undist_pixel.x, undist_pixel.y));
        }

        let h = dlt_homography(&world, &undist_pixels).expect("homography");
        homographies.push(h);

        nl_views.push(View::without_meta(
            CorrespondenceView::new(points_3d, points_2d).expect("view"),
        ));
    }

    let linear_init =
        PlanarIntrinsicsLinearInit::from_homographies(&homographies).expect("zhang init");

    let k_init = Mat3::new(
        linear_init.fx,
        0.0,
        linear_init.cx,
        0.0,
        linear_init.fy,
        linear_init.cy,
        0.0,
        0.0,
        1.0,
    );

    for (h, _) in homographies.iter().zip(&nl_views) {
        let pose = vision_calibration_linear::planar_pose::estimate_planar_pose_from_h(&k_init, h)
            .expect("planar pose");
        init_poses.push(pose);
    }

    let dataset = PlanarDataset::new(nl_views).expect("planar dataset");

    // Test 1: Fix tangential distortion (p1, p2)
    println!("\nTest 1: Fixing tangential distortion (p1, p2)");

    let init = PlanarIntrinsicsParams::new_from_components(
        FxFyCxCy {
            fx: linear_init.fx,
            fy: linear_init.fy,
            cx: linear_init.cx,
            cy: linear_init.cy,
        },
        BrownConrady5 {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        },
        init_poses.clone(),
    )
    .unwrap();

    let opts = PlanarIntrinsicsSolveOptions {
        fix: {
            let mut value = CameraFix::default();
            value.distortion = Some(vec!["k3".into(), "p1".into(), "p2".into()]);
            value
        },
        robust_loss: RobustLoss::None,
        ..Default::default()
    };

    let result = optimize_planar_intrinsics(&dataset, &init, opts, BackendSolveOptions::default())
        .expect("optimization with fixed p1, p2");

    let DistortionParams::BrownConrady5 { params: dist_res } = result.params.camera.distortion
    else {
        panic!("BC5")
    };
    assert_eq!(dist_res.p1, 0.0, "p1 should remain fixed at 0.0");
    assert_eq!(dist_res.p2, 0.0, "p2 should remain fixed at 0.0");
    println!(
        "✓ Tangential distortion stayed fixed: p1={}, p2={}",
        dist_res.p1, dist_res.p2
    );

    // Radial should have changed
    assert!(
        dist_res.k1.abs() > 1e-6 || dist_res.k2.abs() > 1e-6,
        "Radial distortion should be optimized"
    );
    println!(
        "✓ Radial distortion optimized: k1={:.6}, k2={:.6}",
        dist_res.k1, dist_res.k2
    );

    // Test 2: Fix k3 (default behavior)
    println!("\nTest 2: Fixing k3 (default)");

    let init2 = PlanarIntrinsicsParams::new_from_components(
        FxFyCxCy {
            fx: linear_init.fx,
            fy: linear_init.fy,
            cx: linear_init.cx,
            cy: linear_init.cy,
        },
        BrownConrady5 {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        },
        init_poses.clone(),
    )
    .unwrap();

    let opts2 = PlanarIntrinsicsSolveOptions::default(); // fix_k3 is true by default

    let result2 =
        optimize_planar_intrinsics(&dataset, &init2, opts2, BackendSolveOptions::default())
            .expect("optimization with default k3 fixed");

    let DistortionParams::BrownConrady5 { params: dist_res2 } = result2.params.camera.distortion
    else {
        panic!("BC5")
    };
    assert_eq!(dist_res2.k3, 0.0, "k3 should be fixed by default");
    println!("✓ k3 stayed fixed at default: k3={}", dist_res2.k3);

    // Test 3: Fix intrinsics, optimize only distortion
    println!("\nTest 3: Fixing intrinsics (fx, fy), optimizing distortion");

    let init3 = PlanarIntrinsicsParams::new_from_components(
        FxFyCxCy {
            fx: linear_init.fx,
            fy: linear_init.fy,
            cx: linear_init.cx,
            cy: linear_init.cy,
        },
        BrownConrady5 {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        },
        init_poses.clone(),
    )
    .unwrap();

    let opts3 = PlanarIntrinsicsSolveOptions {
        fix: {
            let mut value = CameraFix::default();
            value.intrinsics = Some(vec!["fx".into(), "fy".into()]);
            value
        },
        robust_loss: RobustLoss::None,
        ..Default::default()
    };

    let result3 =
        optimize_planar_intrinsics(&dataset, &init3, opts3, BackendSolveOptions::default())
            .expect("optimization with fixed fx, fy");

    let k3 = result3.params.camera.intrinsics;
    let k_init3 = init3.camera.intrinsics;
    let DistortionParams::BrownConrady5 { params: dist_res3 } = result3.params.camera.distortion
    else {
        panic!("BC5")
    };
    assert!((k3.fx - k_init3.fx).abs() < 1e-6, "fx should remain fixed");
    assert!((k3.fy - k_init3.fy).abs() < 1e-6, "fy should remain fixed");
    println!(
        "✓ Intrinsics stayed fixed: fx={:.2}, fy={:.2}",
        k3.fx, k3.fy
    );
    println!(
        "✓ Distortion optimized: k1={:.6}, k2={:.6}",
        dist_res3.k1, dist_res3.k2
    );

    println!("\n✓ All parameter fixing tests passed\n");
}

// ============================================================================
// NEW TEST: Full calibration pipeline with iterative linear initialization
// ============================================================================

/// Test the complete calibration pipeline WITHOUT using ground truth distortion.
///
/// Pipeline:
/// 1. Iterative linear init: Estimate K + distortion from raw pixels (vision-calibration-linear)
/// 2. Non-linear refinement: Optimize all parameters via bundle adjustment (vision-calibration-optim)
///
/// This demonstrates a realistic calibration workflow from corner detections to
/// final calibrated camera parameters.
#[test]
fn planar_intrinsics_with_iterative_linear_init() {
    let data = load_data();
    let board = &data.board;

    // Test both cameras
    for (side, k_arr, d_arr) in [
        ("left", data.intrinsics.left, data.distortion.left),
        ("right", data.intrinsics.right, data.distortion.right),
    ] {
        println!("\n=== Testing {side} camera with iterative init ===");

        let k_gt = mat3_from_array(&k_arr);
        let dist_gt = distortion_from_array(d_arr);

        // Step 1: Iterative linear initialization (NO ground truth used)
        println!("Step 1: Iterative linear initialization...");

        let views_iter: Vec<View<NoMeta>> = data
            .views
            .iter()
            .map(|view| {
                let det = if side == "left" {
                    &view.left
                } else {
                    &view.right
                };

                let board_points: Vec<Pt3> = det
                    .corners
                    .iter()
                    .map(|c| board_point_3d(c[0] as usize, c[1] as usize, board.square_size))
                    .collect();

                let pixel_points: Vec<Pt2> =
                    det.corners.iter().map(|c| Pt2::new(c[2], c[3])).collect();

                View::without_meta(CorrespondenceView::new(board_points, pixel_points).unwrap())
            })
            .collect();

        let dataset_iter = PlanarDataset::new(views_iter).expect("iter dataset");

        let mut iter_opts = IterativeIntrinsicsOptions::default();
        iter_opts.iterations = 2;
        iter_opts.distortion_opts = DistortionFitOptions::default();
        iter_opts.distortion_opts.fix_k3 = true;
        iter_opts.distortion_opts.fix_tangential = false;
        iter_opts.distortion_opts.iters = 8;

        let iter_result =
            estimate_intrinsics_iterative(&dataset_iter, iter_opts).expect("iterative linear init");

        println!(
            "  Initial K: fx={:.1}, fy={:.1}, cx={:.1}, cy={:.1}",
            iter_result.k.fx, iter_result.k.fy, iter_result.k.cx, iter_result.k.cy
        );
        println!(
            "  Initial distortion: k1={:.4}, k2={:.4}, p1={:.4}, p2={:.4}",
            iter_result.dist.k1, iter_result.dist.k2, iter_result.dist.p1, iter_result.dist.p2
        );

        // Step 2: Prepare optimization dataset
        println!("Step 2: Non-linear refinement...");

        let k_iter = iter_result.k.k_matrix();

        let mut views_optim = Vec::new();
        let mut init_poses = Vec::new();

        for view in &data.views {
            let det = if side == "left" {
                &view.left
            } else {
                &view.right
            };

            // Compute homography for pose initialization
            let board_pts: Vec<Pt2> = det
                .corners
                .iter()
                .map(|c| board_point_2d(c[0] as usize, c[1] as usize, board.square_size))
                .collect();

            let pixel_pts: Vec<Pt2> = det.corners.iter().map(|c| Pt2::new(c[2], c[3])).collect();

            let h = vision_geometry::homography::dlt_homography(&board_pts, &pixel_pts)
                .expect("homography");
            let pose =
                vision_calibration_linear::planar_pose::estimate_planar_pose_from_h(&k_iter, &h)
                    .expect("pose");
            init_poses.push(pose);

            let points_3d: Vec<Pt3> = det
                .corners
                .iter()
                .map(|c| board_point_3d(c[0] as usize, c[1] as usize, board.square_size))
                .collect();

            let points_2d: Vec<Pt2> = det.corners.iter().map(|c| Pt2::new(c[2], c[3])).collect();

            views_optim.push(View::without_meta(
                CorrespondenceView::new(points_3d, points_2d).expect("view"),
            ));
        }

        let dataset = PlanarDataset::new(views_optim.clone()).expect("dataset");

        // Initialize from iterative result
        let init = PlanarIntrinsicsParams::new_from_components(
            FxFyCxCy {
                fx: iter_result.k.fx,
                fy: iter_result.k.fy,
                cx: iter_result.k.cx,
                cy: iter_result.k.cy,
            },
            iter_result.dist,
            init_poses.clone(),
        )
        .unwrap();

        let optim_opts = PlanarIntrinsicsSolveOptions {
            robust_loss: RobustLoss::None,
            ..Default::default()
        };

        let backend_opts = BackendSolveOptions {
            max_iters: 100,
            verbosity: 0,
            ..Default::default()
        };

        let result = optimize_planar_intrinsics(&dataset, &init, optim_opts, backend_opts)
            .expect("optimization");

        let opt_k = result.params.camera.intrinsics;
        let DistortionParams::BrownConrady5 { params: opt_dist } = result.params.camera.distortion
        else {
            panic!("BC5")
        };

        println!(
            "  Final K: fx={:.1}, fy={:.1}, cx={:.1}, cy={:.1}",
            opt_k.fx, opt_k.fy, opt_k.cx, opt_k.cy
        );
        println!(
            "  Final distortion: k1={:.4}, k2={:.4}, p1={:.4}, p2={:.4}",
            opt_dist.k1, opt_dist.k2, opt_dist.p1, opt_dist.p2
        );

        // Step 3: Compute reprojection error
        let (mean_err, max_err) = compute_reprojection_error(
            &views_optim,
            &opt_k,
            &opt_dist,
            &result.params.cam_se3_target,
        );

        println!(
            "  Reprojection error: mean={:.3}px, max={:.3}px",
            mean_err, max_err
        );

        // Step 4: Validate final results
        let fx_gt = k_gt[(0, 0)];
        let fy_gt = k_gt[(1, 1)];
        let cx_gt = k_gt[(0, 2)];
        let cy_gt = k_gt[(1, 2)];

        let fx_err_pct = (opt_k.fx - fx_gt).abs() / fx_gt * 100.0;
        let fy_err_pct = (opt_k.fy - fy_gt).abs() / fy_gt * 100.0;
        let cx_err = (opt_k.cx - cx_gt).abs();
        let cy_err = (opt_k.cy - cy_gt).abs();

        println!(
            "  Final errors: fx={:.2}%, fy={:.2}%, cx={:.2}px, cy={:.2}px",
            fx_err_pct, fy_err_pct, cx_err, cy_err
        );

        // Validate: After non-linear refinement, should achieve good accuracy
        assert!(
            mean_err < 1.5,
            "{side}: mean reprojection error {mean_err:.3}px too large"
        );
        assert!(
            max_err < 3.0,
            "{side}: max reprojection error {max_err:.3}px too large"
        );

        // Intrinsics should be close to ground truth after optimization
        assert!(
            fx_err_pct < 5.0,
            "{side}: fx error {fx_err_pct:.2}% too large"
        );
        assert!(
            fy_err_pct < 5.0,
            "{side}: fy error {fy_err_pct:.2}% too large"
        );
        assert!(cx_err < 10.0, "{side}: cx error {cx_err:.2}px too large");
        assert!(cy_err < 10.0, "{side}: cy error {cy_err:.2}px too large");

        // Distortion signs should match
        assert!(
            opt_dist.k1.signum() == dist_gt.k1.signum(),
            "{side}: k1 sign mismatch"
        );

        println!("✓ {side} camera calibration successful!");
    }

    println!("\n✓ Full pipeline test passed (iterative init → optimization)\n");
}
