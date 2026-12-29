//! A transparent cover over the target in the laser workflows. The corners
//! are seen through the cover; the laser line scatters on its top surface,
//! the thickness above the pattern toward the cameras, and is seen
//! directly, or on the pattern under it, refracted on the way in and seen
//! through the cover (the last tests). The joint rig hand-eye laser calibration estimates the
//! thickness from scratch and recovers the planes and cameras on both
//! backends; without the cover term the planes are biased; on plain data
//! the term invents no cover; a laserline device applies a stated cover; a
//! rig laserline device takes the upstream calibration's.

use nalgebra::{Rotation3, Translation3, UnitQuaternion, Vector3};
use vision_calibration_core::{
    BrownConrady5, Camera, CorrespondenceView, FxFyCxCy, Iso3, LaserPlane, Pt2, Pt3, RigDataset,
    RigView, RigViewObs, TargetCover, View, make_pinhole_camera, pinhole_camera_params,
};
use vision_calibration_dataset::{LaserScatter, TargetCoverSpec};
use vision_calibration_optim::{
    HandeyeMode, RigLaserlineDataset, RigLaserlineView, RobotPoseMeta, SolverBackend,
};
use vision_calibration_pipeline::common::config::{BlurShiftConfig, RobotPoseConfig};
use vision_calibration_pipeline::laserline_device::{
    LaserlineDataset, LaserlineDeviceConfig, LaserlineDeviceProblem, LaserlineMeta,
};
use vision_calibration_pipeline::rig_handeye::RigHandeyeProblem;
use vision_calibration_pipeline::rig_handeye_laserline::{
    RigHandeyeLaserlineConfig, RigHandeyeLaserlineExport, RigHandeyeLaserlineInput,
    RigHandeyeLaserlineProblem, RigHandeyeLaserlineView,
};
use vision_calibration_pipeline::rig_laserline_device::{
    RigLaserlineDeviceInput, RigLaserlineDeviceProblem, RigUpstreamCalibration,
};
use vision_calibration_pipeline::session::CalibrationSession;

const TRUTH_M: f64 = 0.0015;
const INDEX: f64 = 1.5;
const LABEL: &str = "target.cover_thickness";
const CAMERAS: usize = 3;
const VIEWS: usize = 12;
const WIDTH: f64 = 720.0;
const HEIGHT: f64 = 540.0;

/// SplitMix64 with Box-Muller, for seeded noise without a dependency.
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
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }

    fn range(&mut self, half: f64) -> f64 {
        (2.0 * self.uniform() - 1.0) * half
    }
}

type PinholeCamera = Camera<
    f64,
    vision_calibration_core::Pinhole,
    BrownConrady5<f64>,
    vision_calibration_core::IdentitySensor,
    FxFyCxCy<f64>,
>;

fn camera() -> PinholeCamera {
    make_pinhole_camera(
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
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        },
    )
}

/// The azimuth of camera `c` around the board normal.
fn azimuth(c: usize) -> f64 {
    2.0 * std::f64::consts::PI * c as f64 / CAMERAS as f64 + 0.3
}

/// `cam_se3_nominal` of a camera 0.2 m from the nominal board origin, 35°
/// off its normal at `azimuth`, looking at the origin.
fn look_at(azimuth: f64) -> Iso3 {
    let polar = 35f64.to_radians();
    let centre = Vector3::new(
        polar.sin() * azimuth.cos(),
        polar.sin() * azimuth.sin(),
        -polar.cos(),
    ) * 0.2;
    let z = (-centre).normalize();
    let x = Vector3::y().cross(&z).normalize();
    let y = z.cross(&x);
    let rotation = Rotation3::from_basis_unchecked(&[x, y, z]);
    Iso3::from_parts(
        Translation3::from(centre),
        UnitQuaternion::from_rotation_matrix(&rotation),
    )
    .inverse()
}

/// The board, 120 × 90 mm around its origin, at a pitch of `6 · stride`
/// mm.
fn board(stride: usize) -> Vec<Pt3> {
    (0..16)
        .step_by(stride)
        .flat_map(|j| {
            (0..21)
                .step_by(stride)
                .map(move |i| Pt3::new(-0.06 + 0.006 * i as f64, -0.045 + 0.006 * j as f64, 0.0))
        })
        .collect()
}

fn in_image(uv: &Pt2) -> bool {
    (10.0..WIDTH - 10.0).contains(&uv.x) && (10.0..HEIGHT - 10.0).contains(&uv.y)
}

/// The laser plane of camera `c` in the nominal board frame: a sheet
/// through the board's centre line, tilted toward the camera.
fn plane_nominal(c: usize) -> LaserPlane {
    let a = azimuth(c) + 0.5;
    let n = Vector3::new(a.cos(), a.sin(), 0.35).normalize();
    LaserPlane::new(n, 0.0).unwrap()
}

/// The synthetic truth of a rig of three cameras with a laser each, on a
/// robot over a static board under a cover.
struct Scene {
    input: RigHandeyeLaserlineInput,
    /// Each camera's laser plane in its frame.
    planes_cam: Vec<LaserPlane>,
    cam_se3_rig: Vec<Iso3>,
    rig_se3_target: Vec<Iso3>,
    /// Per camera, the true laser points (camera frame) of every view.
    laser_points: Vec<Vec<Pt3>>,
}

/// `VIEWS` views of the board under a cover of `thickness` (none at zero),
/// 0.1 px of noise on the corners and on the laser pixels; every other row
/// and column of the board (11 × 8 corners at 12 mm) keeps the debug-build
/// test fast.
fn scene(thickness: f64) -> Scene {
    scene_with_noise(thickness, 17, 2, 0.1)
}

/// [`scene`] with `noise_px` of pixel noise drawn from `seed` and every
/// `stride`-th row and column of the board; the geometry is the same for
/// every seed.
fn scene_with_noise(thickness: f64, seed: u64, stride: usize, noise_px: f64) -> Scene {
    scene_with(thickness, seed, stride, noise_px, Scatter::CoverTop)
}

/// Where the synthetic laser line scatters.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Scatter {
    /// On the cover's top surface, seen directly.
    CoverTop,
    /// On the pattern under the cover, exactly ray-traced: a fan from an
    /// apex on the laser plane (the foot of the camera centre on it)
    /// refracts entering the cover, and the line is seen through it.
    Pattern,
}

/// The point `P` on the pattern (`z = 0`, target frame) lit through the
/// cover by the fan from `apex`: the ray from the apex to `P` enters the
/// cover at `Q = exit_point(apex, P)`, which lies on the laser plane
/// `(n, d)`. Solved by the secant method along `across`, from `start`.
fn lit_on_pattern(
    cover: &TargetCover,
    apex: &Pt3,
    n: &Vector3<f64>,
    d: f64,
    start: Pt3,
    across: &Vector3<f64>,
) -> (Pt3, Pt3) {
    let f = |y: f64| {
        let p = start + across * y;
        n.dot(&cover.exit_point(apex, &p).coords) + d
    };
    let (mut y0, mut y1) = (0.0, 1e-3);
    let (mut f0, mut f1) = (f(y0), f(y1));
    for _ in 0..50 {
        if f1 == f0 || f1.abs() < 1e-15 {
            break;
        }
        let y2 = y1 - f1 * (y1 - y0) / (f1 - f0);
        (y0, f0, y1) = (y1, f1, y2);
        f1 = f(y1);
    }
    let p = start + across * y1;
    (p, cover.exit_point(apex, &p))
}

/// [`scene_with_noise`] with the laser line scattering at `scatter`.
fn scene_with(thickness: f64, seed: u64, stride: usize, noise_px: f64, scatter: Scatter) -> Scene {
    let camera = camera();
    let cover = (thickness != 0.0).then(|| TargetCover::new(thickness, INDEX).unwrap());
    let board = board(stride);
    let cam_se3_nominal: Vec<Iso3> = (0..CAMERAS).map(|c| look_at(azimuth(c))).collect();
    let cam_se3_rig: Vec<Iso3> = cam_se3_nominal
        .iter()
        .map(|c| c * cam_se3_nominal[0].inverse())
        .collect();
    let planes_cam: Vec<LaserPlane> = (0..CAMERAS)
        .map(|c| plane_nominal(c).transform_by(&cam_se3_nominal[c]))
        .collect();
    let gripper_se3_rig = Iso3::from_parts(
        Translation3::new(0.02, -0.01, 0.15),
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
    );
    let base_se3_target = Iso3::from_parts(
        Translation3::new(0.5, 0.1, 0.02),
        UnitQuaternion::from_euler_angles(3.1, 0.05, -0.4),
    );
    let mut poses = Rng(0xC0FFEE);
    let mut noise = Rng(seed);
    let mut views = Vec::new();
    let mut rig_se3_target = Vec::new();
    let mut laser_points = vec![Vec::new(); CAMERAS];
    for _ in 0..VIEWS {
        let nominal_se3_target = Iso3::from_parts(
            Translation3::new(poses.range(0.012), poses.range(0.010), poses.range(0.02)),
            UnitQuaternion::from_euler_angles(
                poses.range(15f64.to_radians()),
                poses.range(15f64.to_radians()),
                poses.range(25f64.to_radians()),
            ),
        );
        let rig_target = cam_se3_nominal[0] * nominal_se3_target;
        rig_se3_target.push(rig_target);
        let mut cameras = Vec::new();
        let mut lasers = Vec::new();
        for c in 0..CAMERAS {
            let cam_se3_target = cam_se3_rig[c] * rig_target;
            let (mut p3, mut p2) = (Vec::new(), Vec::new());
            for p in &board {
                let seen = cover.map_or(*p, |cover| cover.exit_point_in_view(&cam_se3_target, p));
                let Some(uv) = camera.project_point(&(cam_se3_target * seen)) else {
                    continue;
                };
                if !in_image(&uv) {
                    continue;
                }
                p3.push(*p);
                p2.push(Pt2::new(
                    uv.x + noise_px * noise.gauss(),
                    uv.y + noise_px * noise.gauss(),
                ));
            }
            cameras.push(
                (p3.len() >= 40 / (stride * stride))
                    .then(|| CorrespondenceView::new(p3, p2).unwrap()),
            );
            if scatter == Scatter::Pattern
                && let Some(cover) = cover
            {
                let (points, pixels) =
                    pattern_stripe(&camera, &cover, &cam_se3_target, &planes_cam[c]);
                laser_points[c].extend(points);
                let pixels: Vec<Pt2> = pixels
                    .iter()
                    .map(|uv| {
                        Pt2::new(
                            uv.x + noise_px * noise.gauss(),
                            uv.y + noise_px * noise.gauss(),
                        )
                    })
                    .collect();
                lasers.push((pixels.len() >= 10).then_some(pixels));
                continue;
            }
            // The line on the surface it scatters on, seen directly.
            let surface = cover.map_or(cam_se3_target, |cover| {
                cover.top_surface_in_view(&cam_se3_target)
            });
            let n = surface.rotation.inverse() * planes_cam[c].normal().into_inner();
            let d =
                planes_cam[c].normal().dot(&surface.translation.vector) + planes_cam[c].distance();
            let mut pixels = Vec::new();
            for k in 0..41 {
                // Along x when the line crosses the board's width, else y.
                let s = -1.0 + 2.0 * k as f64 / 40.0;
                let local = if n.y.abs() > n.x.abs() {
                    let x = 0.055 * s;
                    Pt3::new(x, -(n.x * x + d) / n.y, 0.0)
                } else {
                    let y = 0.042 * s;
                    Pt3::new(-(n.y * y + d) / n.x, y, 0.0)
                };
                if local.x.abs() > 0.06 || local.y.abs() > 0.045 {
                    continue;
                }
                let point = surface * local;
                let Some(uv) = camera.project_point(&point) else {
                    continue;
                };
                if !in_image(&uv) {
                    continue;
                }
                laser_points[c].push(point);
                pixels.push(Pt2::new(
                    uv.x + noise_px * noise.gauss(),
                    uv.y + noise_px * noise.gauss(),
                ));
            }
            lasers.push((pixels.len() >= 10).then_some(pixels));
        }
        let base_se3_gripper = base_se3_target * rig_target.inverse() * gripper_se3_rig.inverse();
        views.push(RigHandeyeLaserlineView::new(
            RigLaserlineView::new(cameras, lasers),
            RobotPoseMeta::new(base_se3_gripper),
        ));
    }
    Scene {
        input: RigHandeyeLaserlineInput::new(views, CAMERAS),
        planes_cam,
        cam_se3_rig,
        rig_se3_target,
        laser_points,
    }
}

/// The exact stripe of a laser plane (camera frame) scattering on the
/// pattern under `cover`: for samples along the line, the lit pattern point
/// seen through the cover, and the point where its light entered the cover
/// (on the laser plane, camera frame) as the plane's reference point.
fn pattern_stripe(
    camera: &PinholeCamera,
    cover: &TargetCover,
    cam_se3_target: &Iso3,
    plane: &LaserPlane,
) -> (Vec<Pt3>, Vec<Pt2>) {
    let target_se3_cam = cam_se3_target.inverse();
    let n_cam = plane.normal().into_inner();
    // The apex: the foot of the camera centre on the plane.
    let apex = target_se3_cam * Pt3::from(-plane.distance() * n_cam);
    let n = target_se3_cam.rotation * n_cam;
    let d = plane.distance() - n.dot(&target_se3_cam.translation.vector);
    // The line where the plane meets z = 0, and the direction across it.
    let along = Vector3::z().cross(&n).normalize();
    let across = Vector3::new(n.x, n.y, 0.0).normalize();
    let foot = Pt3::from(across * (-d / Vector3::new(n.x, n.y, 0.0).norm()));
    let (mut points, mut pixels) = (Vec::new(), Vec::new());
    for k in 0..41 {
        let start = foot + along * (-0.08 + 0.16 * k as f64 / 40.0);
        let (p, q) = lit_on_pattern(cover, &apex, &n, d, start, &across);
        if p.x.abs() > 0.06 || p.y.abs() > 0.045 {
            continue;
        }
        let seen = cover.exit_point_in_view(cam_se3_target, &p);
        let Some(uv) = camera.project_point(&(cam_se3_target * seen)) else {
            continue;
        };
        if !in_image(&uv) {
            continue;
        }
        points.push(cam_se3_target * q);
        pixels.push(uv);
    }
    (points, pixels)
}

/// The RMS and mean signed distance (µm) of camera `c`'s true laser points
/// from `plane`: how far the fitted plane is from the light where it was
/// measured.
fn plane_error_um(scene: &Scene, c: usize, plane: &LaserPlane) -> (f64, f64) {
    let points = &scene.laser_points[c];
    let s = plane.normal().dot(&scene.planes_cam[c].normal()).signum();
    let d: Vec<f64> = points.iter().map(|p| s * plane.point_distance(p)).collect();
    let n = d.len() as f64;
    (
        (d.iter().map(|v| v * v).sum::<f64>() / n).sqrt() * 1e6,
        d.iter().sum::<f64>() / n * 1e6,
    )
}

/// `cover` with the laser line on its top surface.
fn on_top(cover: TargetCoverSpec) -> TargetCoverSpec {
    cover.with_laser_scatter(LaserScatter::CoverTop)
}

fn joint_config(
    cover: Option<TargetCoverSpec>,
    backend: SolverBackend,
) -> RigHandeyeLaserlineConfig {
    let mut config = RigHandeyeLaserlineConfig::default();
    config.handeye.target.cover = cover.map(on_top);
    config.handeye.handeye_init.handeye_mode = HandeyeMode::EyeInHand;
    config.handeye.solver.backend = backend;
    config.laserline.solver.backend = backend;
    config.solver.backend = backend;
    // The robot poses are exact here; refining them with a cover takes the
    // tiny-solver backend (seven variables per covered laser residual).
    config.joint_optimize.robot_poses = RobotPoseConfig::Exact;
    config
}

fn run_joint(scene: &Scene, config: RigHandeyeLaserlineConfig) -> RigHandeyeLaserlineExport {
    let mut session = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(scene.input.clone()).unwrap();
    vision_calibration_pipeline::rig_handeye_laserline::run_calibration(&mut session).unwrap();
    session.export().unwrap()
}

/// The stated σ (µm) of camera `c`'s plane offset at the centroid of its
/// true laser points: `[p; 1]ᵀ Σ [p; 1]` over the plane's `nx, ny, nz, d`.
fn centroid_sigma_um(scene: &Scene, c: usize, export: &RigHandeyeLaserlineExport) -> f64 {
    let cov = export.uncertainty.covariance().unwrap();
    let points = &scene.laser_points[c];
    let centroid = points.iter().map(|p| p.coords).sum::<Vector3<f64>>() / points.len() as f64;
    let at: Vec<usize> = ["nx", "ny", "nz", "d"]
        .iter()
        .map(|a| cov.index(&format!("cam{c}.plane.{a}")).unwrap())
        .collect();
    let g = [centroid.x, centroid.y, centroid.z, 1.0];
    let mut var = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            var += g[i] * g[j] * cov.covariance[at[i]][at[j]];
        }
    }
    var.sqrt() * 1e6
}

/// Per camera `(RMS, mean)` plane error in µm.
fn plane_errors(scene: &Scene, planes: &[LaserPlane]) -> Vec<(f64, f64)> {
    planes
        .iter()
        .enumerate()
        .map(|(c, p)| plane_error_um(scene, c, p))
        .collect()
}

/// The largest error over the cameras' `fx` and their extrinsic rotations
/// (camera 0 is the rig frame), each in units of its stated σ.
fn camera_z(scene: &Scene, export: &RigHandeyeLaserlineExport) -> f64 {
    let cov = export.uncertainty.covariance().unwrap();
    let mut worst: f64 = 0.0;
    for (c, camera) in export.cameras.iter().enumerate() {
        let sd = cov.std_dev(&format!("cam{c}.fx")).unwrap();
        worst = worst.max((camera.intrinsics.fx - 1150.0).abs() / sd);
        if c == 0 {
            continue;
        }
        let truth = scene.cam_se3_rig[c] * scene.cam_se3_rig[0].inverse();
        let estimate = export.cam_se3_rig[c] * export.cam_se3_rig[0].inverse();
        let w = (truth.rotation.inverse() * estimate.rotation).scaled_axis();
        for (k, axis) in ["rx", "ry", "rz"].iter().enumerate() {
            let sd = cov.std_dev(&format!("cam{c}.cam_se3_rig.{axis}")).unwrap();
            worst = worst.max(w[k].abs() / sd);
        }
    }
    worst
}

/// The joint calibration estimates a 1.5 mm cover from scratch within its
/// stated σ, recovers the planes and cameras on both backends (which
/// agree), and lists the thickness in the covariance; the same data solved
/// without the cover term leave the planes biased.
#[test]
fn joint_laser_calibration_estimates_the_cover() {
    let scene = scene(TRUTH_M);
    let mut tiny: Option<RigHandeyeLaserlineExport> = None;
    for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
        let export = run_joint(
            &scene,
            joint_config(Some(TargetCoverSpec::estimated(0.0)), backend),
        );
        let t = export.target_cover.unwrap().thickness_m();
        assert_eq!(export.laser_scatter, Some(LaserScatter::CoverTop));
        let cov = export.uncertainty.covariance().unwrap();
        let s = cov.std_dev(LABEL).unwrap();
        let errors = plane_errors(&scene, &export.laser_planes_cam);
        let sd: Vec<f64> = (0..CAMERAS)
            .map(|c| centroid_sigma_um(&scene, c, &export))
            .collect();
        let cameras = camera_z(&scene, &export);
        eprintln!(
            "{backend:?}: t = {:.4} ± {:.4} mm; plane error RMS/mean µm {errors:.1?} \
             (σ at the stripe {sd:.1?} µm); fx and extrinsic rotations within {cameras:.2} σ",
            t * 1e3,
            s * 1e3
        );
        assert!((t - TRUTH_M).abs() < 3.0 * s && s < 0.05e-3, "{t} ± {s}");
        for (c, (_, mean)) in errors.iter().enumerate() {
            assert!(
                mean.abs() < 3.0 * sd[c],
                "camera {c}: {mean} µm, σ_d {} µm",
                sd[c]
            );
        }
        assert!(cameras < 4.0, "the cameras are {cameras} σ off");
        match &tiny {
            None => tiny = Some(export),
            Some(tiny) => {
                let t0 = tiny.target_cover.unwrap().thickness_m();
                assert!((t - t0).abs() < 1e-3 * s, "{t} vs {t0}");
            }
        }
    }

    // The bias, from noise-free data: with the term the planes are exact,
    // without it they are off by the part of the cover the poses do not
    // absorb, which depends on the plane's tilt against the board. Scored
    // against the σ the noisy scene states at each stripe.
    let covered = tiny.unwrap();
    let exact = scene_with_noise(TRUTH_M, 17, 2, 0.0);
    let with = run_joint(
        &exact,
        joint_config(
            Some(TargetCoverSpec::estimated(0.0)),
            SolverBackend::TinySolver,
        ),
    );
    let without = run_joint(&exact, joint_config(None, SolverBackend::TinySolver));
    assert!(without.target_cover.is_none());
    let (with, without) = (
        plane_errors(&exact, &with.laser_planes_cam),
        plane_errors(&exact, &without.laser_planes_cam),
    );
    let z: Vec<f64> = (0..CAMERAS)
        .map(|c| without[c].1 / centroid_sigma_um(&scene, c, &covered))
        .collect();
    eprintln!(
        "noise-free: plane error RMS/mean µm {with:.2?} with the term, {without:.1?} without \
         (bias / σ {z:.2?})"
    );
    for (c, (rms, _)) in with.iter().enumerate() {
        assert!(*rms < 1.0, "camera {c}: {rms} µm");
    }
    assert!(
        z.iter().fold(0.0, |m: f64, v| m.max(v.abs())) > 3.0,
        "the bias is {z:?} σ"
    );
}

/// On data without a cover, estimating one invents none: the thickness is
/// zero within its σ, the planes stay where the plain fit puts them, and
/// the residuals do not fall below the plain fit's.
#[test]
fn the_cover_term_has_no_gain_on_plain_data() {
    let scene = scene(0.0);
    let plain = run_joint(&scene, joint_config(None, SolverBackend::TinySolver));
    eprintln!(
        "plain data, plain fit: plane error RMS/mean µm {:.1?}, σ at the stripe {:.1?} µm",
        plane_errors(&scene, &plain.laser_planes_cam),
        (0..CAMERAS)
            .map(|c| centroid_sigma_um(&scene, c, &plain))
            .collect::<Vec<_>>()
    );
    let with = run_joint(
        &scene,
        joint_config(
            Some(TargetCoverSpec::estimated(0.0)),
            SolverBackend::TinySolver,
        ),
    );
    let t = with.target_cover.unwrap().thickness_m();
    let cov = with.uncertainty.covariance().unwrap();
    let s = cov.std_dev(LABEL).unwrap();
    let mut worst: f64 = 0.0;
    for c in 0..CAMERAS {
        let a = &plain.laser_planes_cam[c];
        let b = &with.laser_planes_cam[c];
        let sign = a.normal().dot(&b.normal()).signum();
        let sd = cov.std_dev(&format!("cam{c}.plane.d")).unwrap();
        worst = worst.max((a.distance() - sign * b.distance()).abs() / sd);
    }
    let laser = |e: &RigHandeyeLaserlineExport| {
        e.per_cam_stats
            .iter()
            .map(|s| s.mean_laser_error_m)
            .sum::<f64>()
    };
    eprintln!(
        "plain data: t = {:.4} ± {:.4} mm; plane d moved {worst:.2} σ; reprojection {:.5} vs \
         {:.5} px; laser {:.3e} vs {:.3e} m",
        t * 1e3,
        s * 1e3,
        with.mean_reproj_error,
        plain.mean_reproj_error,
        laser(&with),
        laser(&plain)
    );
    assert!(t.abs() < 3.0 * s, "{t} ± {s}");
    assert!(worst < 1.0, "the planes moved {worst} σ");
    assert!(with.mean_reproj_error > 0.99 * plain.mean_reproj_error);
    assert!(laser(&with) > 0.99 * laser(&plain));
}

/// Camera 0 of the scene as a laserline device.
fn device_input(scene: &Scene) -> LaserlineDataset {
    let views = scene
        .input
        .views
        .iter()
        .filter_map(|v| {
            let obs = v.obs.cameras[0].clone()?;
            let pixels = v.obs.laser_pixels[0].clone()?;
            Some(View::new(obs, LaserlineMeta::new(pixels)))
        })
        .collect();
    LaserlineDataset::new(views).unwrap()
}

/// A laserline device applies a stated cover and fits its plane to the line
/// on the cover; without it the plane is biased. It refuses to estimate the
/// thickness and a blur shift, at `set_config`, and its config round-trips
/// with the cover.
#[test]
fn laserline_device_applies_a_stated_cover() {
    // One camera: the full board, so the camera is as well determined as
    // in the joint solve.
    let scene = scene_with_noise(TRUTH_M, 17, 1, 0.1);
    let run = |cover: Option<TargetCoverSpec>| {
        let mut config = LaserlineDeviceConfig::default();
        config.target.cover = cover.map(on_top);
        let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(device_input(&scene)).unwrap();
        vision_calibration_pipeline::laserline_device::run_calibration(&mut session).unwrap();
        session.export().unwrap()
    };
    let covered = run(Some(TargetCoverSpec::stated(TRUTH_M)));
    let plain = run(None);
    let (with, _) = plane_error_um(&scene, 0, &covered.laser_plane);
    let (without, mean) = plane_error_um(&scene, 0, &plain.laser_plane);
    eprintln!(
        "laserline device: plane error RMS {with:.1} µm with the cover, {without:.1} µm \
         (mean {mean:.1}) without; reprojection {:.4} vs {:.4} px",
        covered.mean_reproj_error, plain.mean_reproj_error
    );
    assert_eq!(
        covered.target_cover,
        Some(TargetCover::new(TRUTH_M, INDEX).unwrap())
    );
    assert!(plain.target_cover.is_none());
    assert!(
        without > 3.0 * with && without > 20.0,
        "{without} vs {with}"
    );
    let cov = covered.uncertainty.covariance().unwrap();
    assert!(cov.fixed.iter().any(|l| l == LABEL), "{:?}", cov.fixed);

    let mut config = LaserlineDeviceConfig::default();
    config.target.cover = Some(on_top(TargetCoverSpec::estimated(0.0)));
    let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
    let err = session.set_config(config.clone()).unwrap_err();
    assert!(err.to_string().contains("cannot estimate"), "{err}");
    // Where the line scatters has no default.
    config.target.cover = Some(TargetCoverSpec::stated(TRUTH_M));
    let err = session.set_config(config.clone()).unwrap_err();
    assert!(err.to_string().contains("laser_scatter"), "{err}");
    config.target.cover = Some(on_top(TargetCoverSpec::stated(TRUTH_M)));
    config.target.blur_shift = Some(BlurShiftConfig::new());
    let err = session.set_config(config.clone()).unwrap_err();
    assert!(err.to_string().contains("blur shift"), "{err}");

    config.target.blur_shift = None;
    let json = serde_json::to_value(&config).unwrap();
    assert_eq!(
        json["target"],
        serde_json::json!({ "cover": {
            "thickness": { "kind": "stated", "thickness_m": TRUTH_M },
            "refractive_index": 1.5,
            "laser_scatter": "cover_top",
        }})
    );
    let back: LaserlineDeviceConfig = serde_json::from_value(json).unwrap();
    assert_eq!(back.target, config.target);
    let default = serde_json::to_value(LaserlineDeviceConfig::default()).unwrap();
    assert!(default.get("target").is_none());
}

/// A rig laserline device fits the planes to the lines on the upstream
/// calibration's cover; without it they are biased. The upstream's cover
/// round-trips through JSON and is absent without one.
#[test]
fn rig_laserline_device_takes_the_cover_from_the_upstream() {
    let scene = scene(TRUTH_M);
    let cameras = vec![pinhole_camera_params(&camera()); CAMERAS];
    let dataset = RigLaserlineDataset::new(
        scene.input.views.iter().map(|v| v.obs.clone()).collect(),
        CAMERAS,
    )
    .unwrap();
    let run = |cover: Option<TargetCover>| {
        let upstream = RigUpstreamCalibration::new(
            cameras.clone(),
            scene.cam_se3_rig.clone(),
            scene.rig_se3_target.clone(),
        )
        .with_target_cover(cover)
        .with_laser_scatter(cover.map(|_| LaserScatter::CoverTop));
        let mut session = CalibrationSession::<RigLaserlineDeviceProblem>::new();
        session
            .set_input(RigLaserlineDeviceInput::new(dataset.clone(), upstream))
            .unwrap();
        vision_calibration_pipeline::rig_laserline_device::run_calibration(&mut session).unwrap();
        session.export().unwrap()
    };
    let cover = TargetCover::new(TRUTH_M, INDEX).unwrap();
    let covered = run(Some(cover));
    let plain = run(None);
    let with = plane_errors(&scene, &covered.laser_planes_cam);
    let without = plane_errors(&scene, &plain.laser_planes_cam);
    eprintln!(
        "rig laserline device: plane error RMS/mean µm {with:.1?} with, {without:.1?} without"
    );
    assert_eq!(covered.target_cover, Some(cover));
    for c in 0..CAMERAS {
        assert!(with[c].0 < 10.0, "camera {c}: {} µm", with[c].0);
        assert!(without[c].0 > 100.0, "camera {c}: {} µm", without[c].0);
    }

    assert_eq!(covered.laser_scatter, Some(LaserScatter::CoverTop));

    // A cover without where the line scatters, or the reverse, is refused
    // with the input, before any work.
    let upstream = RigUpstreamCalibration::new(
        cameras.clone(),
        scene.cam_se3_rig.clone(),
        scene.rig_se3_target.clone(),
    );
    for (cover, scatter) in [(Some(cover), None), (None, Some(LaserScatter::CoverTop))] {
        let mut session = CalibrationSession::<RigLaserlineDeviceProblem>::new();
        let input = RigLaserlineDeviceInput::new(
            dataset.clone(),
            upstream
                .clone()
                .with_target_cover(cover)
                .with_laser_scatter(scatter),
        );
        let err = session.set_input(input).unwrap_err();
        assert!(err.to_string().contains("laser_scatter"), "{err}");
    }

    let upstream = RigUpstreamCalibration::new(cameras, Vec::new(), Vec::new())
        .with_target_cover(Some(cover))
        .with_laser_scatter(Some(LaserScatter::CoverTop));
    let json = serde_json::to_value(&upstream).unwrap();
    assert_eq!(json["target_cover"]["thickness_m"], TRUTH_M);
    assert_eq!(json["laser_scatter"], "cover_top");
    let back: RigUpstreamCalibration = serde_json::from_value(json).unwrap();
    assert_eq!(back.target_cover, Some(cover));
    assert_eq!(back.laser_scatter, Some(LaserScatter::CoverTop));
    let plain =
        serde_json::to_value(upstream.with_target_cover(None).with_laser_scatter(None)).unwrap();
    assert!(plain.get("target_cover").is_none() && plain.get("laser_scatter").is_none());
}

/// The joint calibration refuses, at `set_config`, a cover with refined
/// robot poses on the factrs backend (a covered laser residual with a
/// robot-pose correction has seven variables), and a cover that does not
/// say where the laser line scatters; tiny-solver takes the first.
#[test]
fn factrs_refuses_a_cover_with_refined_robot_poses() {
    let mut config = joint_config(
        Some(TargetCoverSpec::stated(TRUTH_M)),
        SolverBackend::Factrs,
    );
    config.joint_optimize.robot_poses = RobotPoseConfig::default();
    let mut session = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
    let err = session.set_config(config.clone()).unwrap_err();
    assert!(err.to_string().contains("tiny-solver"), "{err}");
    config.solver.backend = SolverBackend::TinySolver;
    session.set_config(config.clone()).unwrap();

    // Where the line scatters has no default.
    config.handeye.target.cover = Some(TargetCoverSpec::stated(TRUTH_M));
    let err = session.set_config(config).unwrap_err();
    assert!(err.to_string().contains("laser_scatter"), "{err}");
}

/// Each camera's laser apex in its frame, as the pattern scene traces the
/// fan: the foot of the camera centre on the laser plane.
fn apexes(scene: &Scene) -> Vec<[f64; 3]> {
    scene
        .planes_cam
        .iter()
        .map(|plane| (-plane.distance() * plane.normal().into_inner()).into())
        .collect()
}

/// `cover` with the laser line on the pattern under it.
fn on_pattern(cover: TargetCoverSpec) -> TargetCoverSpec {
    cover.with_laser_scatter(LaserScatter::Pattern)
}

/// [`joint_config`] for a line on the pattern, the fans starting at `apexes`.
fn pattern_joint_config(
    cover: TargetCoverSpec,
    apexes: Vec<[f64; 3]>,
    backend: SolverBackend,
) -> RigHandeyeLaserlineConfig {
    let mut config = joint_config(None, backend);
    config.handeye.target.cover = Some(on_pattern(cover));
    config.laserline.laser_apexes_cam = apexes;
    config
}

/// An export states the apexes it was fitted with, and reads back with and
/// without them: an export written before the field has none.
fn assert_apexes_round_trip<E>(export: &E, apexes: &[[f64; 3]], read: fn(&E) -> &Vec<[f64; 3]>)
where
    E: serde::Serialize + serde::de::DeserializeOwned,
{
    assert_eq!(read(export), apexes);
    let mut json = serde_json::to_value(export).unwrap();
    let back: E = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(read(&back), apexes);
    let field = json.as_object_mut().unwrap().remove("laser_apexes_cam");
    assert_eq!(field.is_some(), !apexes.is_empty(), "left out when empty");
    let old: E = serde_json::from_value(json).unwrap();
    assert!(read(&old).is_empty());
    let rewritten = serde_json::to_value(&old).unwrap();
    assert!(rewritten.get("laser_apexes_cam").is_none());
}

/// The mean offset (µm) of each camera's true laser points from its fitted
/// plane, positive on the side of the plane the camera is on: a positive
/// value says the fitted plane lies beyond the light, seen from the camera.
fn offsets_toward_camera(scene: &Scene, planes: &[LaserPlane]) -> Vec<f64> {
    planes
        .iter()
        .enumerate()
        .map(|(c, plane)| {
            // The camera centre is the origin: its signed distance is `d`.
            let side = plane.distance().signum();
            let points = &scene.laser_points[c];
            side * points.iter().map(|p| plane.point_distance(p)).sum::<f64>() / points.len() as f64
                * 1e6
        })
        .collect()
}

/// A rig laserline device on a line that scatters on the pattern under a
/// 1.5 mm cover, exactly ray-traced and without noise, the upstream held at
/// the truth. Declared on the pattern, with the lasers' apexes, the planes
/// are recovered to solver precision with either residual, and apexes 5 mm
/// off along the line cost a few µm. Declared on the cover's top, or with
/// no cover at all, the planes are biased by a fraction of the thickness,
/// in opposite directions. The pattern needs the apexes, one per camera.
#[test]
fn rig_laserline_device_fits_a_line_on_the_pattern() {
    use vision_calibration_optim::LaserlineResidualType;
    use vision_calibration_pipeline::rig_laserline_device::RigLaserlineDeviceConfig;

    let scene = scene_with(TRUTH_M, 17, 2, 0.0, Scatter::Pattern);
    let cameras = vec![pinhole_camera_params(&camera()); CAMERAS];
    let dataset = RigLaserlineDataset::new(
        scene.input.views.iter().map(|v| v.obs.clone()).collect(),
        CAMERAS,
    )
    .unwrap();
    let cover = TargetCover::new(TRUTH_M, INDEX).unwrap();
    let session_with = |scatter: Option<LaserScatter>, config: RigLaserlineDeviceConfig| {
        let upstream = RigUpstreamCalibration::new(
            cameras.clone(),
            scene.cam_se3_rig.clone(),
            scene.rig_se3_target.clone(),
        )
        .with_target_cover(scatter.map(|_| cover))
        .with_laser_scatter(scatter);
        let mut session = CalibrationSession::<RigLaserlineDeviceProblem>::new();
        session.set_config(config).unwrap();
        session
            .set_input(RigLaserlineDeviceInput::new(dataset.clone(), upstream))
            .unwrap();
        session
    };
    let run = |scatter: Option<LaserScatter>, config: RigLaserlineDeviceConfig| {
        let mut session = session_with(scatter, config);
        vision_calibration_pipeline::rig_laserline_device::run_calibration(&mut session).unwrap();
        session.export().unwrap()
    };
    let pattern_config = |apexes: Vec<[f64; 3]>, residual: LaserlineResidualType| {
        let mut config = RigLaserlineDeviceConfig::default();
        config.laser_apexes_cam = apexes;
        config.optimize.laser_residual_type = residual;
        config
    };

    // The right surface: exact, with the residual in metres or in pixels.
    for residual in [
        LaserlineResidualType::PointToPlane,
        LaserlineResidualType::LineDistNormalized,
    ] {
        let export = run(
            Some(LaserScatter::Pattern),
            pattern_config(apexes(&scene), residual),
        );
        assert_eq!(export.laser_scatter, Some(LaserScatter::Pattern));
        assert_apexes_round_trip(&export, &apexes(&scene), |e| &e.laser_apexes_cam);
        let errors = plane_errors(&scene, &export.laser_planes_cam);
        let residuals: Vec<f64> = export
            .per_cam_stats
            .iter()
            .map(|s| s.mean_laser_error)
            .collect();
        eprintln!(
            "pattern, {residual:?}: plane error RMS/mean µm {errors:.4?}; mean laser residual \
             {residuals:?}"
        );
        // The floor is the camera's iterative undistortion, 10 nm here.
        for (c, (rms, _)) in errors.iter().enumerate() {
            assert!(*rms < 0.05, "{residual:?}, camera {c}: {rms} µm");
        }
        // The records and the traced line are the pattern model's.
        let laser = &export.diagnostics.per_feature_residuals.laser;
        assert!(!laser.is_empty());
        for r in laser {
            assert!(r.residual_m.unwrap().abs() < 1e-7, "{r:?}");
            assert!(r.residual_px.unwrap() < 1e-3, "{r:?}");
        }
    }

    // The apex enters weakly: 5 mm along the line, at about 0.2 m.
    let moved: Vec<[f64; 3]> = apexes(&scene)
        .iter()
        .zip(&scene.planes_cam)
        .map(|(apex, plane)| {
            let along = plane.normal().cross(&Vector3::z()).normalize();
            (Vector3::from(*apex) + along * 0.005).into()
        })
        .collect();
    let export = run(
        Some(LaserScatter::Pattern),
        pattern_config(moved, LaserlineResidualType::PointToPlane),
    );
    let shifted = plane_errors(&scene, &export.laser_planes_cam);
    eprintln!("pattern, apexes 5 mm off: plane error RMS/mean µm {shifted:.2?}");
    for (c, (rms, _)) in shifted.iter().enumerate() {
        assert!(*rms < 10.0, "camera {c}: {rms} µm");
    }

    // The wrong surface, and no cover: biased, in opposite directions.
    let top = run(
        Some(LaserScatter::CoverTop),
        RigLaserlineDeviceConfig::default(),
    );
    let none = run(None, RigLaserlineDeviceConfig::default());
    assert_apexes_round_trip(&none, &[], |e| &e.laser_apexes_cam);
    let top_offsets = offsets_toward_camera(&scene, &top.laser_planes_cam);
    let none_offsets = offsets_toward_camera(&scene, &none.laser_planes_cam);
    eprintln!(
        "pattern truth, plane offset at the stripe µm: fitted on the cover top \
         {top_offsets:.1?}, with no cover {none_offsets:.1?}"
    );
    for c in 0..CAMERAS {
        // Measured: -204, -199, -204 µm and +170, +214, +188 µm.
        assert!(
            (-300.0..-120.0).contains(&top_offsets[c]),
            "cover top, camera {c}: {} µm",
            top_offsets[c]
        );
        assert!(
            (100.0..300.0).contains(&none_offsets[c]),
            "no cover, camera {c}: {} µm",
            none_offsets[c]
        );
    }

    // The pattern needs the apexes, one per camera; stated apexes are not
    // used on another surface.
    let mut session = session_with(Some(LaserScatter::Pattern), Default::default());
    let err = vision_calibration_pipeline::rig_laserline_device::run_calibration(&mut session)
        .unwrap_err();
    assert!(err.to_string().contains("laser_apexes_cam"), "{err}");
    let mut session = session_with(
        Some(LaserScatter::Pattern),
        pattern_config(
            apexes(&scene)[..2].to_vec(),
            LaserlineResidualType::PointToPlane,
        ),
    );
    let err = vision_calibration_pipeline::rig_laserline_device::run_calibration(&mut session)
        .unwrap_err();
    assert!(err.to_string().contains("one per camera"), "{err}");
    let mut unused = RigLaserlineDeviceConfig::default();
    unused.laser_apexes_cam = apexes(&scene);
    let with_unused = run(Some(LaserScatter::CoverTop), unused);
    for (a, b) in with_unused
        .laser_planes_cam
        .iter()
        .zip(&top.laser_planes_cam)
    {
        assert_eq!(a.distance(), b.distance());
        assert_eq!(a.normal(), b.normal());
    }

    // The config round-trips with the apexes and omits them by default.
    let config = pattern_config(apexes(&scene), LaserlineResidualType::PointToPlane);
    let json = serde_json::to_value(&config).unwrap();
    assert_eq!(json["laser_apexes_cam"].as_array().unwrap().len(), CAMERAS);
    let back: RigLaserlineDeviceConfig = serde_json::from_value(json).unwrap();
    assert_eq!(back.laser_apexes_cam, config.laser_apexes_cam);
    let default = serde_json::to_value(RigLaserlineDeviceConfig::default()).unwrap();
    assert!(default.get("laser_apexes_cam").is_none());
    let upstream = RigUpstreamCalibration::new(cameras.clone(), Vec::new(), Vec::new())
        .with_target_cover(Some(cover))
        .with_laser_scatter(Some(LaserScatter::Pattern));
    assert_eq!(
        serde_json::to_value(&upstream).unwrap()["laser_scatter"],
        "pattern"
    );
}

/// A laserline device (one camera, its own pose per view) on a line that
/// scatters on the pattern under a stated cover: declared on the pattern
/// the plane is recovered, without noise to solver precision; declared on
/// the cover's top it is biased. The pattern needs the laser's apex, and
/// the config round-trips with it.
#[test]
fn laserline_device_fits_a_line_on_the_pattern() {
    let exact = scene_with(TRUTH_M, 17, 1, 0.0, Scatter::Pattern);
    let apex = apexes(&exact)[0];
    let config = |scatter: LaserScatter, apex: Option<[f64; 3]>| {
        let mut config = LaserlineDeviceConfig::default();
        config.target.cover = Some(TargetCoverSpec::stated(TRUTH_M).with_laser_scatter(scatter));
        config.laser_apex = apex;
        config
    };
    let run = |scene: &Scene, config: LaserlineDeviceConfig| {
        let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(device_input(scene)).unwrap();
        vision_calibration_pipeline::laserline_device::run_calibration(&mut session).unwrap();
        session.export().unwrap()
    };
    let pattern = run(&exact, config(LaserScatter::Pattern, Some(apex)));
    let top = run(&exact, config(LaserScatter::CoverTop, None));
    let (rms, _) = plane_error_um(&exact, 0, &pattern.laser_plane);
    let top_offset = offsets_toward_camera(&exact, std::slice::from_ref(&top.laser_plane))[0];
    eprintln!(
        "laserline device, pattern truth: plane error RMS {rms:.2e} µm on the pattern, offset \
         {top_offset:.1} µm on the cover top"
    );
    assert_eq!(pattern.laser_scatter, Some(LaserScatter::Pattern));
    assert!(rms < 0.05, "{rms} µm");
    // One camera's own poses take up little of it: measured -246 µm.
    assert!((-350.0..-150.0).contains(&top_offset), "{top_offset} µm");

    // With noise the plane stays within its stated σ, which is finite.
    let noisy = scene_with(TRUTH_M, 17, 1, 0.1, Scatter::Pattern);
    let export = run(&noisy, config(LaserScatter::Pattern, Some(apex)));
    let (_, mean) = plane_error_um(&noisy, 0, &export.laser_plane);
    let cov = export.uncertainty.covariance().unwrap();
    let points = &noisy.laser_points[0];
    let centroid = points.iter().map(|p| p.coords).sum::<Vector3<f64>>() / points.len() as f64;
    let at: Vec<usize> = ["nx", "ny", "nz", "d"]
        .iter()
        .map(|a| cov.index(&format!("plane.{a}")).unwrap())
        .collect();
    let g = [centroid.x, centroid.y, centroid.z, 1.0];
    let mut var = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            var += g[i] * g[j] * cov.covariance[at[i]][at[j]];
        }
    }
    let sd = var.sqrt() * 1e6;
    eprintln!("laserline device, pattern, 0.1 px: plane offset {mean:.1} µm, σ {sd:.1} µm");
    assert!(sd.is_finite() && sd > 0.0 && sd < 200.0, "σ {sd} µm");
    assert!(mean.abs() < 3.0 * sd, "{mean} µm, σ {sd} µm");

    // The pattern has no default apex.
    let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
    let err = session
        .set_config(config(LaserScatter::Pattern, None))
        .unwrap_err();
    assert!(err.to_string().contains("laser_apex"), "{err}");
    let err = session
        .set_config(config(LaserScatter::Pattern, Some([f64::NAN, 0.0, 0.0])))
        .unwrap_err();
    assert!(err.to_string().contains("finite"), "{err}");

    let config = config(LaserScatter::Pattern, Some([0.01, -0.02, 0.03]));
    let json = serde_json::to_value(&config).unwrap();
    assert_eq!(json["target"]["cover"]["laser_scatter"], "pattern");
    assert_eq!(json["laser_apex"], serde_json::json!([0.01, -0.02, 0.03]));
    let back: LaserlineDeviceConfig = serde_json::from_value(json).unwrap();
    assert_eq!(back.laser_apex, config.laser_apex);
    assert_eq!(back.target, config.target);
    let default = serde_json::to_value(LaserlineDeviceConfig::default()).unwrap();
    assert!(default.get("laser_apex").is_none());
}

/// The joint calibration on a line that scatters on the pattern, declared
/// so: without noise the planes are exact and the thickness, estimated from
/// zero, is the truth; with 0.1 px of noise the thickness and the planes
/// are within their stated σ, the laser lines informing the thickness as
/// on the cover's top. The apexes are required, at `set_config`.
#[test]
fn joint_laser_calibration_fits_a_line_on_the_pattern() {
    let exact = scene_with(TRUTH_M, 17, 2, 0.0, Scatter::Pattern);
    let config = |scene: &Scene| {
        pattern_joint_config(
            TargetCoverSpec::estimated(0.0),
            apexes(scene),
            SolverBackend::TinySolver,
        )
    };
    let export = run_joint(&exact, config(&exact));
    let t = export.target_cover.unwrap().thickness_m();
    let errors = plane_errors(&exact, &export.laser_planes_cam);
    eprintln!(
        "pattern, noise-free: t = {:.6} mm; plane error RMS/mean µm {errors:.4?}",
        t * 1e3
    );
    assert_eq!(export.laser_scatter, Some(LaserScatter::Pattern));
    assert_apexes_round_trip(&export, &apexes(&exact), |e| &e.laser_apexes_cam);
    assert!((t - TRUTH_M).abs() < 1e-8, "{t}");
    for (c, (rms, _)) in errors.iter().enumerate() {
        assert!(*rms < 0.05, "camera {c}: {rms} µm");
    }

    let scene = scene_with(TRUTH_M, 17, 2, 0.1, Scatter::Pattern);
    let export = run_joint(&scene, config(&scene));
    let t = export.target_cover.unwrap().thickness_m();
    let cov = export.uncertainty.covariance().unwrap();
    let s = cov.std_dev(LABEL).unwrap();
    let errors = plane_errors(&scene, &export.laser_planes_cam);
    let sd: Vec<f64> = (0..CAMERAS)
        .map(|c| centroid_sigma_um(&scene, c, &export))
        .collect();
    let cameras = camera_z(&scene, &export);
    eprintln!(
        "pattern, 0.1 px: t = {:.4} ± {:.4} mm; plane error RMS/mean µm {errors:.1?} (σ at \
         the stripe {sd:.1?} µm); fx and extrinsic rotations within {cameras:.2} σ",
        t * 1e3,
        s * 1e3
    );
    assert!((t - TRUTH_M).abs() < 3.0 * s && s < 0.05e-3, "{t} ± {s}");
    for (c, (_, mean)) in errors.iter().enumerate() {
        assert!(sd[c].is_finite() && sd[c] > 0.0);
        assert!(
            mean.abs() < 3.0 * sd[c],
            "camera {c}: {mean} µm, σ {} µm",
            sd[c]
        );
    }
    assert!(cameras < 4.0, "the cameras are {cameras} σ off");

    let mut session = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
    let err = session
        .set_config(pattern_joint_config(
            TargetCoverSpec::estimated(0.0),
            Vec::new(),
            SolverBackend::TinySolver,
        ))
        .unwrap_err();
    assert!(
        err.to_string().contains("laserline.laser_apexes_cam"),
        "{err}"
    );
}

/// The corner-only thickness of `scene`: the rig hand-eye calibration the
/// joint one warm-starts from, alone.
fn corner_thickness(scene: &Scene) -> (f64, f64) {
    let views = scene
        .input
        .views
        .iter()
        .map(|v| RigView::new(RigViewObs::new(v.obs.cameras.clone()), v.meta.clone()))
        .collect();
    let config = joint_config(
        Some(TargetCoverSpec::estimated(0.0)),
        SolverBackend::TinySolver,
    );
    let mut session = CalibrationSession::<RigHandeyeProblem>::new();
    session.set_config(config.handeye).unwrap();
    session
        .set_input(RigDataset::new(views, CAMERAS).unwrap())
        .unwrap();
    vision_calibration_pipeline::rig_handeye::run_calibration(&mut session).unwrap();
    let export = session.export().unwrap();
    let cov = export.uncertainty.covariance().unwrap();
    (
        export.target_cover.unwrap().thickness_m(),
        cov.std_dev(LABEL).unwrap(),
    )
}

/// A laser line that scatters on the pattern under the cover (exact ray
/// tracing: a fan from an apex near each camera refracts entering the
/// cover, the line is seen through it), fitted as if it lay on the cover's
/// top surface, against the same fit of a line that does scatter on the
/// top. Declaring the wrong surface biases the planes beyond their σ; the
/// joint thickness does not show it (it stays the corners'), and the laser
/// residual grows only by the misfit, a few µm against the noise.
#[test]
#[ignore = "release-only: sixteen calibrations; run in release with --ignored"]
fn a_line_on_the_pattern_fitted_on_the_cover_top() {
    let mut rows = Vec::new();
    for scatter in [Scatter::CoverTop, Scatter::Pattern] {
        let scene = scene_with(TRUTH_M, 17, 2, 0.1, scatter);
        let joint = run_joint(
            &scene,
            joint_config(
                Some(TargetCoverSpec::estimated(0.0)),
                SolverBackend::TinySolver,
            ),
        );
        let cov = joint.uncertainty.covariance().unwrap();
        let t = joint.target_cover.unwrap().thickness_m();
        let s = cov.std_dev(LABEL).unwrap();
        let (tc, sc) = corner_thickness(&scene);
        let errors = plane_errors(&scene, &joint.laser_planes_cam);
        let z: Vec<f64> = (0..CAMERAS)
            .map(|c| errors[c].1 / centroid_sigma_um(&scene, c, &joint))
            .collect();
        let laser_rms: Vec<f64> = joint
            .per_cam_stats
            .iter()
            .map(|s| s.mean_laser_error_m * 1e6)
            .collect();
        let stated = run_joint(
            &scene,
            joint_config(
                Some(TargetCoverSpec::stated(TRUTH_M)),
                SolverBackend::TinySolver,
            ),
        );
        let stated_errors = plane_errors(&scene, &stated.laser_planes_cam);
        // The misfit alone: the same scene without noise, the thickness
        // stated.
        let exact = scene_with(TRUTH_M, 17, 2, 0.0, scatter);
        let misfit: Vec<f64> = run_joint(
            &exact,
            joint_config(
                Some(TargetCoverSpec::stated(TRUTH_M)),
                SolverBackend::TinySolver,
            ),
        )
        .per_cam_stats
        .iter()
        .map(|s| s.mean_laser_error_m * 1e6)
        .collect();
        let uncovered = plane_errors(
            &scene,
            &run_joint(&scene, joint_config(None, SolverBackend::TinySolver)).laser_planes_cam,
        );
        eprintln!(
            "{scatter:?} truth, cover-top fit: joint t = {:.4} ± {:.4} mm, corners alone {:.4} \
             ± {:.4} mm; plane offset at the stripe µm {:.1?} (z {z:.2?}); mean laser \
             residual µm {laser_rms:.1?}; with t stated: plane offset µm {:.1?}, noise-free \
             mean laser residual µm {misfit:.2?}; no cover term: plane offset µm {:.1?}",
            t * 1e3,
            s * 1e3,
            tc * 1e3,
            sc * 1e3,
            errors.iter().map(|e| e.1).collect::<Vec<_>>(),
            stated_errors.iter().map(|e| e.1).collect::<Vec<_>>(),
            uncovered.iter().map(|e| e.1).collect::<Vec<_>>(),
        );
        rows.push((t, s, tc, sc, z));
    }
    // The right surface: the planes within their σ, the joint thickness
    // the corners'.
    let (t, s, tc, sc, z) = &rows[0];
    assert!(
        (t - tc).abs() < 3.0 * s.hypot(*sc),
        "cover top: {t} vs {tc}"
    );
    assert!(z.iter().all(|v| v.abs() < 3.0), "cover top: {z:?}");
    // The wrong one: the planes biased beyond their σ, while the thickness
    // still agrees with the corners', so it does not reveal the mistake.
    let (t, s, tc, sc, z) = &rows[1];
    assert!(
        z.iter().fold(0.0, |m: f64, v| m.max(v.abs())) > 3.0,
        "pattern: {z:?}"
    );
    assert!((t - tc).abs() < 3.0 * s.hypot(*sc), "pattern: {t} vs {tc}");

    // Declared on the pattern, the same data put the planes within their σ.
    let scene = scene_with(TRUTH_M, 17, 2, 0.1, Scatter::Pattern);
    let joint = run_joint(
        &scene,
        pattern_joint_config(
            TargetCoverSpec::estimated(0.0),
            apexes(&scene),
            SolverBackend::TinySolver,
        ),
    );
    let errors = plane_errors(&scene, &joint.laser_planes_cam);
    let z: Vec<f64> = (0..CAMERAS)
        .map(|c| errors[c].1 / centroid_sigma_um(&scene, c, &joint))
        .collect();
    eprintln!(
        "Pattern truth, pattern fit: plane offset at the stripe µm {:.1?} (z {z:.2?}); mean \
         laser residual µm {:.1?}",
        errors.iter().map(|e| e.1).collect::<Vec<_>>(),
        joint
            .per_cam_stats
            .iter()
            .map(|s| s.mean_laser_error_m * 1e6)
            .collect::<Vec<_>>(),
    );
    assert!(z.iter().all(|v| v.abs() < 3.0), "pattern fit: {z:?}");
}

/// Noise redraws of the Monte-Carlo gate. A single label's RMS z from `n`
/// trials has a relative error of `1/sqrt(2n)`: 300 trials resolve the
/// thickness to 4.1 %, so the ±0.15 band is 3.7 of them; the plane groups
/// pool three cameras.
const TRIALS: u64 = 300;
/// Allowed departure of a group's RMS z from 1.
const TOLERANCE: f64 = 0.15;

/// The scored errors of one trial, the line scattering at `scatter` and
/// declared there: `(group, error / stated σ)`.
fn trial_z(seed: u64, scatter: Scatter) -> Vec<(&'static str, f64)> {
    let scene = scene_with(TRUTH_M, seed, 2, 0.1, scatter);
    let config = match scatter {
        Scatter::CoverTop => joint_config(
            Some(TargetCoverSpec::estimated(0.0)),
            SolverBackend::TinySolver,
        ),
        Scatter::Pattern => pattern_joint_config(
            TargetCoverSpec::estimated(0.0),
            apexes(&scene),
            SolverBackend::TinySolver,
        ),
    };
    let export = run_joint(&scene, config);
    let cov = export.uncertainty.covariance().unwrap();
    let mut out = vec![(
        "cover thickness",
        (export.target_cover.unwrap().thickness_m() - TRUTH_M) / cov.std_dev(LABEL).unwrap(),
    )];
    for c in 0..CAMERAS {
        let truth = &scene.planes_cam[c];
        let estimate = &export.laser_planes_cam[c];
        let s = truth.normal().dot(&estimate.normal()).signum();
        let dn = s * estimate.normal().into_inner() - truth.normal().into_inner();
        let at: Vec<usize> = ["nx", "ny", "nz"]
            .iter()
            .map(|a| cov.index(&format!("cam{c}.plane.{a}")).unwrap())
            .collect();
        // The normal's two degrees of freedom, along two directions
        // orthogonal to the true normal.
        let n = truth.normal().into_inner();
        let u1 = n
            .cross(&Vector3::x())
            .try_normalize(1e-6)
            .unwrap_or_else(|| n.cross(&Vector3::y()).normalize());
        let u2 = n.cross(&u1);
        for u in [u1, u2] {
            let mut var = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    var += u[i] * u[j] * cov.covariance[at[i]][at[j]];
                }
            }
            out.push(("plane normal", u.dot(&dn) / var.sqrt()));
        }
        let sd = cov.std_dev(&format!("cam{c}.plane.d")).unwrap();
        out.push(("plane d", (s * estimate.distance() - truth.distance()) / sd));
        out.push(("plane at the stripe", {
            let (_, mean) = plane_error_um(&scene, c, estimate);
            mean / centroid_sigma_um(&scene, c, &export)
        }));
    }
    out
}

/// The joint calibration's stated σ of the cover thickness and of the
/// planes matches the Monte-Carlo scatter of noise redraws of the covered
/// scene: per group, the RMS of error / σ about the truth is about 1.
/// `LASER_COVER_TRIALS` overrides the count for a quick local look.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn cover_and_plane_sigma_match_monte_carlo() {
    sigma_matches_monte_carlo(Scatter::CoverTop);
}

/// The same gate for a line that scatters on the pattern under the cover,
/// declared so: the refraction of the sheet and of the view enter the laser
/// residual, and the stated σ of the thickness and of the planes still
/// match the scatter of noise redraws.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn pattern_sigma_matches_noise_redraws() {
    sigma_matches_monte_carlo(Scatter::Pattern);
}

/// Per group, the RMS of error / σ about the truth over [`TRIALS`] noise
/// redraws of the scene whose line scatters at `scatter` is about 1.
fn sigma_matches_monte_carlo(scatter: Scatter) {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    let trials = std::env::var("LASER_COVER_TRIALS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(TRIALS);
    let next = AtomicU64::new(0);
    let results = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                // The trials keep every core busy: each solves on a
                // one-thread pool, whose result is the same as on any pool.
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("a one-thread pool");
                loop {
                    let trial = next.fetch_add(1, Ordering::Relaxed);
                    if trial >= trials {
                        break;
                    }
                    let z = pool.install(|| trial_z(1000 + trial, scatter));
                    results.lock().unwrap().push((trial, z));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(t, _)| *t);
    let mut groups: Vec<(&str, f64, f64)> = Vec::new();
    for (_, z) in &results {
        for (group, value) in z {
            match groups.iter_mut().find(|(g, _, _)| g == group) {
                Some(entry) => {
                    entry.1 += value * value;
                    entry.2 += 1.0;
                }
                None => groups.push((group, value * value, 1.0)),
            }
        }
    }
    eprintln!("{scatter:?}: {trials} trials, RMS z about the truth");
    for (group, sum, count) in &groups {
        eprintln!("  {group:<20} {:.3}", (sum / count).sqrt());
    }
    for (group, sum, count) in &groups {
        let rms = (sum / count).sqrt();
        assert!((rms - 1.0).abs() < TOLERANCE, "{group}: RMS z {rms:.3}");
    }
}
