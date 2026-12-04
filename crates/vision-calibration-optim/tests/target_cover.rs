//! A transparent cover over the target: synthetic ground truth for the
//! refraction term of the rig and hand-eye solves.
//!
//! The scene: four cameras in a ring around a 120 × 90 mm board, each
//! looking at it 35° off its normal from 0.2 m (about 6 px/mm, the regime the
//! term was measured in), the board moved and turned between views. The
//! cameras see the pattern through a cover of thickness `t` (0 for a plain
//! board), so every camera sees each point displaced toward its own foot
//! point; a shared rig pose per view is what makes `t` observable.

use nalgebra::{Rotation3, Translation3, UnitQuaternion, Vector3};
use vision_calibration_core::{
    BrownConrady5, CameraFix, CameraParams, CorrespondenceView, FxFyCxCy, Iso3, NoMeta, Pt2, Pt3,
    RigDataset, RigView, RigViewObs, TargetCover, make_pinhole_camera, pinhole_camera_params,
};
use vision_calibration_optim::{
    BackendSolveOptions, HandeyeDataset, HandeyeMode, HandeyeParams, HandeyeSolution,
    HandeyeSolveOptions, RigExtrinsicsEstimate, RigExtrinsicsParams, RigExtrinsicsSolveOptions,
    RobotPoseMeta, SolverBackend, optimize_handeye, optimize_rig_extrinsics,
};

const WIDTH: f64 = 720.0;
const HEIGHT: f64 = 540.0;
const INDEX: f64 = 1.5;
const COVER_LABEL: &str = "target.cover_thickness";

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

    fn range(&mut self, half: f64) -> f64 {
        (2.0 * self.uniform() - 1.0) * half
    }
}

fn camera() -> CameraParams {
    pinhole_camera_params(&make_pinhole_camera(
        FxFyCxCy {
            fx: 1150.0,
            fy: 1148.0,
            cx: 362.0,
            cy: 268.0,
        },
        BrownConrady5 {
            k1: -0.12,
            k2: 0.05,
            k3: 0.0,
            p1: 0.0005,
            p2: -0.0003,
            iters: 8,
        },
    ))
}

fn board() -> Vec<Pt3> {
    let mut points = Vec::new();
    for j in 0..16 {
        for i in 0..21 {
            points.push(Pt3::new(
                -0.06 + 0.006 * i as f64,
                -0.045 + 0.006 * j as f64,
                0.0,
            ));
        }
    }
    points
}

/// `cam_se3_nominal` of a camera `distance` from the nominal board frame's
/// origin, `polar` off its normal (on the `−z` side), at `azimuth`, looking
/// at the origin.
fn look_at(distance: f64, polar: f64, azimuth: f64) -> Iso3 {
    let centre = Vector3::new(
        polar.sin() * azimuth.cos(),
        polar.sin() * azimuth.sin(),
        -polar.cos(),
    ) * distance;
    let z = (-centre).normalize();
    let x = Vector3::y().cross(&z).normalize();
    let y = z.cross(&x);
    let rotation = Rotation3::from_basis_unchecked(&[x, y, z]);
    let nominal_se3_cam = Iso3::from_parts(
        Translation3::from(centre),
        UnitQuaternion::from_rotation_matrix(&rotation),
    );
    nominal_se3_cam.inverse()
}

/// The ground truth of a scene.
struct Scene {
    cameras: Vec<CameraParams>,
    cam_se3_rig: Vec<Iso3>,
    rig_se3_target: Vec<Iso3>,
    dataset: RigDataset<NoMeta>,
}

/// A ring of `num_cameras` cameras over `num_views` board poses, the board
/// under a cover of `thickness` (none at 0), corners with Gaussian noise of
/// `sigma_px` per axis from `seed`.
fn scene(num_cameras: usize, num_views: usize, thickness: f64, sigma_px: f64, seed: u64) -> Scene {
    scene_with(num_cameras, num_views, thickness, sigma_px, seed, &board())
}

fn scene_with(
    num_cameras: usize,
    num_views: usize,
    thickness: f64,
    sigma_px: f64,
    seed: u64,
    board: &[Pt3],
) -> Scene {
    let cover = TargetCover::new(thickness, INDEX).unwrap();
    let cam_se3_nominal: Vec<Iso3> = (0..num_cameras)
        .map(|i| {
            let azimuth = 2.0 * std::f64::consts::PI * i as f64 / num_cameras as f64 + 0.3;
            look_at(0.2, 35f64.to_radians(), azimuth)
        })
        .collect();
    let nominal_se3_rig = cam_se3_nominal[0].inverse();
    let cam_se3_rig: Vec<Iso3> = cam_se3_nominal
        .iter()
        .map(|c| c * nominal_se3_rig)
        .collect();
    let mut poses = Rng(0xC0FFEE);
    let rig_se3_target: Vec<Iso3> = (0..num_views)
        .map(|_| {
            let nominal_se3_target = Iso3::from_parts(
                Translation3::new(poses.range(0.012), poses.range(0.010), poses.range(0.02)),
                UnitQuaternion::from_euler_angles(
                    poses.range(12f64.to_radians()),
                    poses.range(12f64.to_radians()),
                    poses.range(25f64.to_radians()),
                ),
            );
            cam_se3_nominal[0] * nominal_se3_target
        })
        .collect();
    let model = camera().build().unwrap();
    let mut noise = Rng(seed);
    let views = rig_se3_target
        .iter()
        .map(|rig_se3_target| {
            let cameras = cam_se3_rig
                .iter()
                .map(|cam_se3_rig| {
                    let cam_se3_target = cam_se3_rig * rig_se3_target;
                    let (mut p3, mut p2) = (Vec::new(), Vec::new());
                    for p in board {
                        let seen = cam_se3_target * cover.exit_point_in_view(&cam_se3_target, p);
                        let Some(uv) = model.project_point(&seen) else {
                            continue;
                        };
                        if !(10.0..WIDTH - 10.0).contains(&uv.x)
                            || !(10.0..HEIGHT - 10.0).contains(&uv.y)
                        {
                            continue;
                        }
                        p3.push(*p);
                        p2.push(Pt2::new(
                            uv.x + sigma_px * noise.gauss(),
                            uv.y + sigma_px * noise.gauss(),
                        ));
                    }
                    (p3.len() >= 20).then(|| CorrespondenceView::new(p3, p2).unwrap())
                })
                .collect();
            RigView::new(RigViewObs::new(cameras), NoMeta)
        })
        .collect();
    Scene {
        cameras: vec![camera(); num_cameras],
        cam_se3_rig,
        rig_se3_target,
        dataset: RigDataset::new(views, num_cameras).unwrap(),
    }
}

/// The initial values of a rig solve: the truth, intrinsics off by 0.5 %,
/// each non-reference camera off by ~2 mrad and 1 mm, and `cover`.
fn initial(scene: &Scene, cover: Option<TargetCover>) -> RigExtrinsicsParams {
    let mut cameras = scene.cameras.clone();
    for camera in &mut cameras {
        let mut k = camera.intrinsics;
        k.fx *= 1.005;
        k.fy *= 0.996;
        camera.intrinsics = k;
    }
    let nudge = Iso3::from_parts(
        Translation3::new(0.001, -0.0007, 0.0005),
        UnitQuaternion::from_euler_angles(0.002, -0.0015, 0.001),
    );
    let cam_se3_rig = scene
        .cam_se3_rig
        .iter()
        .enumerate()
        .map(|(i, p)| if i == 0 { *p } else { nudge * p })
        .collect();
    RigExtrinsicsParams::new(cameras, cam_se3_rig, scene.rig_se3_target.clone())
        .with_target_cover(cover)
}

fn solve_rig(
    dataset: &RigDataset<NoMeta>,
    initial: RigExtrinsicsParams,
    estimate: bool,
    backend: SolverBackend,
) -> RigExtrinsicsEstimate {
    let num_cameras = dataset.num_cameras;
    optimize_rig_extrinsics(
        dataset.clone(),
        initial,
        RigExtrinsicsSolveOptions {
            fix_extrinsics: (0..num_cameras).map(|i| i == 0).collect(),
            estimate_cover_thickness: estimate,
            ..Default::default()
        },
        BackendSolveOptions {
            backend,
            max_iters: 200,
            ..Default::default()
        },
    )
    .expect("rig solve")
}

fn thickness_and_sigma(estimate: &RigExtrinsicsEstimate) -> (f64, f64) {
    let t = estimate.params.target_cover.unwrap().thickness_m();
    let sigma = estimate
        .uncertainty
        .covariance()
        .and_then(|c| c.std_dev(COVER_LABEL))
        .expect("the estimated thickness has a standard deviation");
    (t, sigma)
}

/// Largest rotation (rad) and translation (m) between two sets of camera
/// extrinsics.
fn extrinsics_change(a: &[Iso3], b: &[Iso3]) -> (f64, f64) {
    a.iter().zip(b).fold((0.0, 0.0), |(r, t), (a, b)| {
        let d = a.inverse() * b;
        (
            f64::max(r, d.rotation.angle()),
            f64::max(t, d.translation.vector.norm()),
        )
    })
}

/// The held-out residual RMS (px per axis) of `views` under a solved rig:
/// each view's rig pose re-solved with every camera, extrinsic and the
/// cover held.
fn held_out_rms(scene: &Scene, views: &[usize], solved: &RigExtrinsicsParams) -> f64 {
    let held = RigDataset::new(
        views
            .iter()
            .map(|&v| scene.dataset.views[v].clone())
            .collect(),
        scene.dataset.num_cameras,
    )
    .unwrap();
    let initial = RigExtrinsicsParams::new(
        solved.cameras.clone(),
        solved.cam_se3_rig.clone(),
        views.iter().map(|&v| scene.rig_se3_target[v]).collect(),
    )
    .with_target_cover(solved.target_cover);
    let estimate = optimize_rig_extrinsics(
        held,
        initial,
        RigExtrinsicsSolveOptions {
            fix: solved
                .cameras
                .iter()
                .map(|c| CameraFix::all(c.spec().unwrap()))
                .collect(),
            fix_extrinsics: vec![true; scene.dataset.num_cameras],
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .expect("held-out pose solve");
    let n: usize = views
        .iter()
        .flat_map(|&v| scene.dataset.views[v].obs.cameras.iter().flatten())
        .map(|o| o.points_2d.len())
        .sum();
    (2.0 * estimate.report.final_cost / (2 * n) as f64).sqrt()
}

/// From data made with a 1.5 mm cover the rig recovers the thickness within
/// its stated standard deviation, from a start at zero, on both backends
/// alike; and leaving the cover out turns the rig's cameras by more than the
/// noise does.
#[test]
fn rig_recovers_cover_thickness_on_both_backends() {
    let truth = 0.0015;
    let scene = scene(4, 12, truth, 0.1, 7);
    let start = Some(TargetCover::new(0.0, INDEX).unwrap());
    let tiny = solve_rig(
        &scene.dataset,
        initial(&scene, start),
        true,
        SolverBackend::TinySolver,
    );
    let factrs = solve_rig(
        &scene.dataset,
        initial(&scene, start),
        true,
        SolverBackend::Factrs,
    );
    let (t, sigma) = thickness_and_sigma(&tiny);
    let (t_factrs, sigma_factrs) = thickness_and_sigma(&factrs);
    eprintln!(
        "t = {:.4} ± {:.4} mm (factrs {:.4} ± {:.4})",
        t * 1e3,
        sigma * 1e3,
        t_factrs * 1e3,
        sigma_factrs * 1e3
    );
    assert!((t - truth).abs() < 3.0 * sigma, "t {t} ± {sigma}");
    assert!(sigma < 0.2e-3, "σ(t) {sigma}");
    assert!(
        (t - t_factrs).abs() < 1e-8,
        "backends differ: {t} vs {t_factrs}"
    );
    assert!((sigma - sigma_factrs).abs() < 1e-3 * sigma);
    let (rot, trans) = extrinsics_change(&tiny.params.cam_se3_rig, &scene.cam_se3_rig);
    eprintln!("extrinsics off by {rot:.2e} rad, {trans:.2e} m");

    // Without the term the same data bend the rig.
    let plain = solve_rig(
        &scene.dataset,
        initial(&scene, None),
        false,
        SolverBackend::TinySolver,
    );
    let (rot_plain, _) = extrinsics_change(&plain.params.cam_se3_rig, &scene.cam_se3_rig);
    eprintln!("extrinsic rotation error: {rot:.2e} with the cover, {rot_plain:.2e} without");
    assert!(rot_plain > 2.0 * rot, "{rot_plain} vs {rot}");
    assert!(tiny.report.final_cost < plain.report.final_cost);
}

/// No cover is invented: on data made without one, the estimated thickness
/// is zero within its standard deviation, the extrinsics stay where the
/// plain solve puts them, and the held-out residual does not fall below
/// the injected noise.
#[test]
fn no_cover_is_invented_on_plain_data() {
    let sigma_px = 0.1;
    let scene = scene(4, 16, 0.0, sigma_px, 11);
    let training: Vec<usize> = (0..12).collect();
    let held: Vec<usize> = (12..16).collect();
    let train = RigDataset::new(
        training
            .iter()
            .map(|&v| scene.dataset.views[v].clone())
            .collect(),
        4,
    )
    .unwrap();
    let mut start = initial(&scene, Some(TargetCover::new(0.001, INDEX).unwrap()));
    start.rig_se3_target.truncate(12);
    let fitted = solve_rig(&train, start.clone(), true, SolverBackend::TinySolver);
    let (t, sigma) = thickness_and_sigma(&fitted);
    eprintln!("plain data: t = {:.4} ± {:.4} mm", t * 1e3, sigma * 1e3);
    assert!(t.abs() < 3.0 * sigma, "invented cover {t} ± {sigma}");

    let plain = solve_rig(
        &train,
        start.with_target_cover(None),
        false,
        SolverBackend::TinySolver,
    );
    let (rot, trans) = extrinsics_change(&fitted.params.cam_se3_rig, &plain.params.cam_se3_rig);
    assert!(
        rot < 1e-4 && trans < 1e-4,
        "the cover term moved the rig: {rot} rad, {trans} m"
    );
    for (a, b) in fitted.params.cameras.iter().zip(&plain.params.cameras) {
        assert!((a.intrinsics.fx - b.intrinsics.fx).abs() < 0.5);
    }

    let with = held_out_rms(&scene, &held, &fitted.params);
    let without = held_out_rms(&scene, &held, &plain.params);
    eprintln!("held-out rms {with:.4} px with the term, {without:.4} without, noise {sigma_px}");
    assert!(
        with > 0.97 * sigma_px,
        "held-out {with} below the noise {sigma_px}"
    );
    assert!(
        (with - without).abs() < 0.01 * sigma_px,
        "{with} vs {without}"
    );
}

/// The thickness is not observable from one camera: a rig solve of one
/// camera, or of cameras that never share a view, refuses to estimate it,
/// and so does a hand-eye solve.
#[test]
fn single_camera_estimation_is_rejected() {
    let scene = scene(1, 6, 0.0015, 0.0, 3);
    let cover = Some(TargetCover::new(0.0015, INDEX).unwrap());
    let err = optimize_rig_extrinsics(
        scene.dataset.clone(),
        initial(&scene, cover),
        RigExtrinsicsSolveOptions {
            estimate_cover_thickness: true,
            fix_extrinsics: vec![true],
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("two or more cameras"), "{err}");

    // Estimating without a cover is refused too.
    let err = optimize_rig_extrinsics(
        scene.dataset.clone(),
        initial(&scene, None),
        RigExtrinsicsSolveOptions {
            estimate_cover_thickness: true,
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("needs a cover"), "{err}");

    let views = scene
        .dataset
        .views
        .iter()
        .map(|v| RigView::new(v.obs.clone(), RobotPoseMeta::new(Iso3::identity())))
        .collect();
    let dataset = HandeyeDataset::new(views, 1, HandeyeMode::EyeInHand).unwrap();
    let params = HandeyeParams::new(
        scene.cameras.clone(),
        vec![Iso3::identity()],
        HandeyeSolution::new(HandeyeMode::EyeInHand, Iso3::identity(), Iso3::identity()),
    )
    .with_target_cover(cover);
    let err = optimize_handeye(
        dataset,
        params,
        HandeyeSolveOptions {
            estimate_cover_thickness: true,
            ..Default::default()
        },
        BackendSolveOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("two or more cameras"), "{err}");
}

/// The gauges: the board moved along its normal, or the board scaled with
/// the cover (every length of the scene scaled), leaves the solved cost
/// unchanged; the thickness rides along (unchanged by the offset, scaled
/// by the scale).
#[test]
fn plane_offset_and_global_scale_are_gauges() {
    let truth = 0.0015;
    let base = scene(4, 10, truth, 0.1, 5);
    let start = Some(TargetCover::new(0.0, INDEX).unwrap());
    let reference = solve_rig(
        &base.dataset,
        initial(&base, start),
        true,
        SolverBackend::TinySolver,
    );
    let (t_ref, _) = thickness_and_sigma(&reference);

    let transform = |f: &dyn Fn(&Pt3) -> Pt3| {
        let views = base
            .dataset
            .views
            .iter()
            .map(|v| {
                let cameras = v
                    .obs
                    .cameras
                    .iter()
                    .map(|o| {
                        o.as_ref().map(|o| {
                            CorrespondenceView::new(
                                o.points_3d.iter().map(f).collect(),
                                o.points_2d.clone(),
                            )
                            .unwrap()
                        })
                    })
                    .collect();
                RigView::new(RigViewObs::new(cameras), NoMeta)
            })
            .collect();
        RigDataset::new(views, 4).unwrap()
    };

    // An offset of the pattern plane along its normal.
    let offset = 0.003;
    let moved = transform(&|p| Pt3::new(p.x, p.y, p.z + offset));
    let mut start_moved = initial(&base, start);
    for pose in &mut start_moved.rig_se3_target {
        *pose *= Iso3::translation(0.0, 0.0, -offset);
    }
    let solved = solve_rig(&moved, start_moved, true, SolverBackend::TinySolver);
    let (t, _) = thickness_and_sigma(&solved);
    let rel = (solved.report.final_cost - reference.report.final_cost).abs()
        / reference.report.final_cost;
    assert!(rel < 1e-6, "offset changed the cost by {rel:e}");
    assert!((t - t_ref).abs() < 1e-8, "offset changed t: {t} vs {t_ref}");

    // A global scale: the board and every translation scaled by `k`.
    let k = 1.25;
    let scaled = transform(&|p| Pt3::from(p.coords * k));
    let scale_pose =
        |p: &Iso3| Iso3::from_parts(Translation3::from(p.translation.vector * k), p.rotation);
    let mut start_scaled = initial(&base, Some(TargetCover::new(0.0, INDEX).unwrap()));
    start_scaled.cam_se3_rig = start_scaled.cam_se3_rig.iter().map(scale_pose).collect();
    start_scaled.rig_se3_target = start_scaled.rig_se3_target.iter().map(scale_pose).collect();
    let solved = solve_rig(&scaled, start_scaled, true, SolverBackend::TinySolver);
    let (t, _) = thickness_and_sigma(&solved);
    let rel = (solved.report.final_cost - reference.report.final_cost).abs()
        / reference.report.final_cost;
    assert!(rel < 1e-6, "scale changed the cost by {rel:e}");
    assert!(
        (t - k * t_ref).abs() < 1e-8,
        "t did not scale: {t} vs {}",
        k * t_ref
    );
}

/// The refractive index is not identifiable in practice: fits at
/// `n = 1.33` and `n = 2` of data made at `n = 1.5` reach a residual RMS
/// within 0.001 px of the true index's (the bound measured on real rigs),
/// and the thickness they find differs by little (the angle-dependent part
/// of the refraction is nearly the same function of the thickness for every
/// index).
#[test]
fn refractive_index_is_not_identifiable() {
    let scene = scene(4, 12, 0.0015, 0.1, 9);
    let n_points: usize = scene
        .dataset
        .views
        .iter()
        .flat_map(|v| v.obs.cameras.iter().flatten())
        .map(|o| o.points_2d.len())
        .sum();
    let rms = |e: &RigExtrinsicsEstimate| (e.report.final_cost / n_points as f64).sqrt();
    let fit = |n: f64| {
        let start = Some(TargetCover::new(0.0, n).unwrap());
        solve_rig(
            &scene.dataset,
            initial(&scene, start),
            true,
            SolverBackend::TinySolver,
        )
    };
    let (a, b, c) = (fit(1.33), fit(1.5), fit(2.0));
    let (t_b, _) = thickness_and_sigma(&b);
    for other in [&a, &c] {
        let (t, _) = thickness_and_sigma(other);
        eprintln!(
            "rms {:.6} vs {:.6} px at n = 1.5; t {:.4} vs {:.4} mm",
            rms(other),
            rms(&b),
            t * 1e3,
            t_b * 1e3
        );
        assert!((rms(other) - rms(&b)).abs() < 1e-3, "rms differs");
        assert!((t - t_b).abs() < 0.2 * t_b, "t {t} vs {t_b}");
    }
}

/// A given cover is applied exactly: on noiseless covered data the rig fit
/// with the true thickness held reaches zero residual; without it it does
/// not.
#[test]
fn given_cover_fits_noiseless_data_exactly() {
    let scene = scene(4, 8, 0.0015, 0.0, 1);
    let given = Some(TargetCover::new(0.0015, INDEX).unwrap());
    let held = solve_rig(
        &scene.dataset,
        initial(&scene, given),
        false,
        SolverBackend::TinySolver,
    );
    assert!(held.mean_reproj_error < 1e-6, "{}", held.mean_reproj_error);
    assert_eq!(held.params.target_cover, given);
    let fixed = held
        .uncertainty
        .covariance()
        .map(|c| c.fixed.clone())
        .unwrap_or_default();
    assert!(fixed.iter().any(|l| l == COVER_LABEL), "{fixed:?}");
    let plain = solve_rig(
        &scene.dataset,
        initial(&scene, None),
        false,
        SolverBackend::TinySolver,
    );
    assert!(plain.mean_reproj_error > 100.0 * held.mean_reproj_error.max(1e-9));
}

/// The hand-eye solve recovers the cover's thickness as the rig solve does,
/// eye-in-hand with exact robot poses, on both backends.
#[test]
fn handeye_recovers_cover_thickness() {
    let truth = 0.0015;
    let scene = scene(4, 12, truth, 0.1, 21);
    let gripper_se3_rig = Iso3::from_parts(
        Translation3::new(0.02, -0.01, 0.15),
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
    );
    let base_se3_target = Iso3::from_parts(
        Translation3::new(0.5, 0.1, 0.02),
        UnitQuaternion::from_euler_angles(3.1, 0.05, -0.4),
    );
    let views = scene
        .dataset
        .views
        .iter()
        .zip(&scene.rig_se3_target)
        .map(|(v, rig_se3_target)| {
            let base_se3_gripper =
                base_se3_target * rig_se3_target.inverse() * gripper_se3_rig.inverse();
            RigView::new(v.obs.clone(), RobotPoseMeta::new(base_se3_gripper))
        })
        .collect();
    let dataset = HandeyeDataset::new(views, 4, HandeyeMode::EyeInHand).unwrap();
    let start = initial(&scene, Some(TargetCover::new(0.0, INDEX).unwrap()));
    let params = HandeyeParams::new(
        start.cameras,
        start.cam_se3_rig,
        HandeyeSolution::new(HandeyeMode::EyeInHand, gripper_se3_rig, base_se3_target),
    )
    .with_target_cover(start.target_cover);
    let solve = |backend| {
        optimize_handeye(
            dataset.clone(),
            params.clone(),
            HandeyeSolveOptions {
                fix_extrinsics: (0..4).map(|i| i == 0).collect(),
                estimate_cover_thickness: true,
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
    let t = tiny.params.target_cover.unwrap().thickness_m();
    let sigma = tiny
        .uncertainty
        .covariance()
        .and_then(|c| c.std_dev(COVER_LABEL))
        .unwrap();
    eprintln!("hand-eye: t = {:.4} ± {:.4} mm", t * 1e3, sigma * 1e3);
    assert!((t - truth).abs() < 3.0 * sigma, "t {t} ± {sigma}");
    let t_factrs = factrs.params.target_cover.unwrap().thickness_m();
    assert!((t - t_factrs).abs() < 1e-8, "{t} vs {t_factrs}");
}

/// Monte-Carlo agreement of the stated σ(t): over seeded noise draws the
/// scatter of the estimated thickness matches the mean stated standard
/// deviation.
#[test]
#[ignore = "Monte-Carlo gate; run with --ignored (scripts/uncertainty_gates.py)"]
fn cover_thickness_sigma_matches_monte_carlo() {
    let truth = 0.0015;
    let trials: u64 = 200;
    let start_cover = Some(TargetCover::new(0.0, INDEX).unwrap());
    // The trials on every core, each from its own seed, collected in seed
    // order.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let trial = |seed: u64| {
        let scene = scene(4, 12, truth, 0.1, 1000 + seed);
        let estimate = solve_rig(
            &scene.dataset,
            initial(&scene, start_cover),
            true,
            SolverBackend::TinySolver,
        );
        thickness_and_sigma(&estimate)
    };
    let results: Vec<(f64, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads as u64)
            .map(|k| {
                scope.spawn(move || {
                    (k..trials)
                        .step_by(threads)
                        .map(|seed| (seed, trial(seed)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<(u64, (f64, f64))> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        all.sort_by_key(|(seed, _)| *seed);
        all.into_iter().map(|(_, r)| r).collect()
    });
    let (ts, sigmas): (Vec<f64>, Vec<f64>) = results.into_iter().unzip();
    let n = ts.len() as f64;
    let mean = ts.iter().sum::<f64>() / n;
    let scatter = (ts.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let stated = (sigmas.iter().map(|s| s * s).sum::<f64>() / n).sqrt();
    let ratio = scatter / stated;
    eprintln!(
        "{trials} trials: mean t {:.4} mm, scatter {:.4} mm, stated {:.4} mm, ratio {ratio:.3}",
        mean * 1e3,
        scatter * 1e3,
        stated * 1e3
    );
    // 200 draws put the scatter's own relative standard error at 5 %.
    assert!((0.85..1.15).contains(&ratio), "scatter/stated = {ratio}");
    assert!(
        (mean - truth).abs() < 3.0 * scatter / n.sqrt(),
        "biased: {mean}"
    );
}
