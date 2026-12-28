//! The bend of a laser's sheet, estimated against its true shape.
//!
//! The data come from the light itself: a fan of rays from the laser's apex
//! on a circular cone, each traced to the target (through a cover, refracted
//! by Snell's law, where there is one) and seen by the camera. Nothing of it
//! uses the library's own form of the bent sheet.

#![allow(missing_docs)]

mod common;

use common::{gauss, scatter_over_stated};
use nalgebra::{Rotation3, Translation3, UnitQuaternion, Vector3};
use vision_calibration::common::{CalibratedCameras, RigLaserlineView};
use vision_calibration::core::{
    BrownConrady5, CameraParams, CorrespondenceView, FxFyCxCy, Iso3, LaserBend, LaserPlane,
    ParameterCovariance, PointCovariance, Pt2, Pt3, ScheimpflugParams, SensorParams, TargetCover,
    Uncertainty, View, make_pinhole_camera, pinhole_camera_params,
};
use vision_calibration::dataset::LaserScatter;
use vision_calibration::laserline_device::{
    LaserlineDataset, LaserlineDeviceConfig, LaserlineDeviceExport, LaserlineDeviceProblem,
    LaserlineMeta,
};
use vision_calibration::mvg::laser::{LaserObservation, triangulate_laser};
use vision_calibration::mvg::types::Captures;
use vision_calibration::optim::{LaserlineResidualType, RobustLoss, SolverBackend};
use vision_calibration::rig_handeye_laserline::{
    RigHandeyeLaserlineConfig, RigHandeyeLaserlineProblem,
};
use vision_calibration::rig_laserline_device::{
    RigLaserlineDataset, RigLaserlineDeviceConfig, RigLaserlineDeviceExport,
    RigLaserlineDeviceInput, RigLaserlineDeviceProblem, RigUpstreamCalibration,
};
use vision_calibration::session::CalibrationSession;

const CAMERAS: usize = 2;
const VIEWS: usize = 10;
/// The laser pixels of a view.
const SAMPLES: usize = 41;
/// Each laser's apex in its own camera's frame, metres. They differ by more
/// than a centimetre: the fit of one camera from the other's apex shows.
const APEXES: [[f64; 3]; CAMERAS] = [[0.0002, -0.032, 0.008], [0.012, -0.046, -0.006]];
/// Half the fan's angle: past the image's sides at the target's distance.
const HALF_FAN: f64 = 0.33;

/// Where the synthetic light scatters.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Surface {
    Target,
    CoverTop,
    Pattern,
}

const SURFACES: [Surface; 3] = [Surface::Target, Surface::CoverTop, Surface::Pattern];

impl Surface {
    fn cover(self) -> Option<TargetCover> {
        (self != Self::Target).then(|| TargetCover::new(0.0015, 1.5).unwrap())
    }

    fn scatter(self) -> Option<LaserScatter> {
        match self {
            Self::Target => None,
            Self::CoverTop => Some(LaserScatter::CoverTop),
            Self::Pattern => Some(LaserScatter::Pattern),
        }
    }
}

/// Camera 0 with a straight sensor, camera 1 with a tilted one.
fn cameras() -> Vec<CameraParams> {
    let camera = |fx: f64, k1: f64| {
        pinhole_camera_params(&make_pinhole_camera(
            FxFyCxCy {
                fx,
                fy: fx,
                cx: 362.0,
                cy: 268.0,
            },
            BrownConrady5 {
                k1,
                k2: 0.03,
                k3: 0.0,
                p1: 0.0,
                p2: 0.0,
                iters: 8,
            },
        ))
    };
    let mut tilted = camera(1080.0, -0.06);
    tilted.sensor = SensorParams::Scheimpflug {
        params: ScheimpflugParams {
            tilt_x: 0.09,
            tilt_y: -0.02,
        },
    };
    vec![camera(1050.0, -0.10), tilted]
}

fn cam_se3_rig() -> Vec<Iso3> {
    vec![
        Iso3::identity(),
        Iso3::from_parts(
            Translation3::new(-0.012, 0.004, 0.003),
            UnitQuaternion::from_euler_angles(0.03, -0.05, 0.4),
        ),
    ]
}

/// The target 0.15 to 0.2 m ahead, tilted by up to 20°.
fn rig_se3_target() -> Vec<Iso3> {
    (0..VIEWS)
        .map(|v| {
            let draw = |k: u64| gauss(0xBE4D + 7 * v as u64 + k).clamp(-1.6, 1.6) / 1.6;
            Iso3::from_parts(
                Translation3::new(
                    0.006 * draw(0),
                    0.006 * draw(1),
                    0.150 + 0.05 * v as f64 / (VIEWS - 1) as f64,
                ),
                UnitQuaternion::from_euler_angles(0.35 * draw(2), 0.35 * draw(3), 0.5 * draw(4)),
            )
        })
        .collect()
}

/// A laser's light: rays from its apex on a circular cone.
#[derive(Debug, Clone, Copy)]
struct Fan {
    /// The apex, in the camera's frame.
    apex: [f64; 3],
    /// Half the angle of the fan the camera's lines cover.
    half: f64,
    /// The cone's axis: the normal of the plane at no bend.
    axis: Vector3<f64>,
    /// The fan's middle, across the axis.
    middle: Vector3<f64>,
    /// The angle of the rays from the plane across the axis, toward it.
    coning: f64,
}

impl Fan {
    fn new(apex: [f64; 3], coning: f64) -> Self {
        let middle = Vector3::new(0.01, 0.20, 0.98).normalize();
        let axis = middle.cross(&Vector3::x()).normalize();
        Self {
            apex,
            half: HALF_FAN,
            axis,
            middle,
            coning,
        }
    }

    fn ray(&self, phi: f64) -> Vector3<f64> {
        let side = self.axis.cross(&self.middle);
        self.axis * self.coning.sin()
            + (self.middle * phi.cos() + side * phi.sin()) * self.coning.cos()
    }

    /// The bend of this fan's sheet as `plane` states it: a ray `d` of the
    /// cone has `axis · d = sin(coning)`, and `axis` is `n + κ g` to unit
    /// length.
    fn bend_of(&self, plane: &LaserPlane) -> f64 {
        self.coning.sin() / plane.normal().dot(&self.axis)
    }

    /// The light at angle `phi` over the target at `cam_se3_target`: the
    /// point where it leaves the air, on the sheet (camera frame), and the
    /// pixel that shows it.
    fn lit(
        &self,
        camera: &CameraParams,
        cam_se3_target: &Iso3,
        surface: Surface,
        phi: f64,
    ) -> (Pt3, Pt2) {
        let origin = cam_se3_target.inverse_transform_point(&Pt3::from(self.apex));
        let ray = cam_se3_target.inverse_transform_vector(&self.ray(phi));
        let side = origin.z.signum();
        let thickness = surface.cover().map_or(0.0, |c| c.thickness_m());
        let entry = origin + ray * ((side * thickness - origin.z) / ray.z);
        let seen = if surface == Surface::Pattern {
            // Snell: the lateral part of the unit ray shrinks by the index.
            let (x, y) = (ray.x / 1.5, ray.y / 1.5);
            let down = (1.0 - x * x - y * y).sqrt();
            let lit = entry + Vector3::new(x, y, -side * down) * (thickness / down);
            surface
                .cover()
                .unwrap()
                .exit_point_in_view(cam_se3_target, &Pt3::new(lit.x, lit.y, 0.0))
        } else {
            entry
        };
        let pixel = camera
            .build()
            .unwrap()
            .project_point(&(cam_se3_target * seen))
            .unwrap();
        (cam_se3_target * entry, pixel)
    }
}

/// The lasers of the rig's cameras: opposite bends.
fn fans(coning: f64) -> Vec<Fan> {
    vec![Fan::new(APEXES[0], coning), Fan::new(APEXES[1], -coning)]
}

/// The noise-free laser of camera `c` at view `v`, those in its 720 × 540 image.
fn laser_line(fan: &Fan, c: usize, v: usize, surface: Surface) -> (Vec<Pt3>, Vec<Pt2>) {
    let camera = &cameras()[c];
    let pose = cam_se3_rig()[c] * rig_se3_target()[v];
    (0..SAMPLES)
        .map(|i| {
            let phi = fan.half * (2.0 * i as f64 / (SAMPLES - 1) as f64 - 1.0);
            fan.lit(camera, &pose, surface, phi)
        })
        .filter(|(_, px)| (0.0..720.0).contains(&px.x) && (0.0..540.0).contains(&px.y))
        .unzip()
}

fn noisy(pixels: Vec<Pt2>, sigma: f64, key: u64) -> Vec<Pt2> {
    pixels
        .into_iter()
        .enumerate()
        .map(|(i, px)| {
            let at = key + 2 * i as u64;
            Pt2::new(px.x + sigma * gauss(at), px.y + sigma * gauss(at + 1))
        })
        .collect()
}

/// The target's corners of view `v` in camera `c`, 11 × 9 at 11 mm.
fn corners(c: usize, v: usize, surface: Surface, sigma: f64, key: u64) -> CorrespondenceView {
    let model = cameras()[c].build().unwrap();
    let pose = cam_se3_rig()[c] * rig_se3_target()[v];
    let board: Vec<Pt3> = (0..99)
        .map(|i| {
            Pt3::new(
                0.011 * ((i % 11) as f64 - 5.0),
                0.011 * ((i / 11) as f64 - 4.0),
                0.0,
            )
        })
        .collect();
    let pixels = board
        .iter()
        .map(|p| {
            let seen = surface
                .cover()
                .map_or(*p, |cover| cover.exit_point_in_view(&pose, p));
            model.project_point(&(pose * seen)).unwrap()
        })
        .collect();
    CorrespondenceView::new(board, noisy(pixels, sigma, key)).unwrap()
}

/// The rig's laser views `views`, with `sigma` pixels of noise from `seed`.
fn rig_dataset(
    fans: &[Fan],
    surface: Surface,
    views: std::ops::Range<usize>,
    sigma: f64,
    seed: u64,
) -> RigLaserlineDataset {
    let views = views
        .map(|v| {
            let mut view = RigLaserlineView::new(Vec::new(), Vec::new());
            for (c, fan) in fans.iter().enumerate() {
                let key = (seed << 32) + 20_000 * (v * CAMERAS + c) as u64;
                view.cameras
                    .push(Some(corners(c, v, surface, sigma, key + 10_000)));
                let (_, pixels) = laser_line(fan, c, v, surface);
                view.laser_pixels.push(Some(noisy(pixels, sigma, key)));
            }
            view
        })
        .collect();
    RigLaserlineDataset::new(views, CAMERAS).unwrap()
}

/// The exact calibration of the rig over the views `views`.
fn upstream(surface: Surface, views: std::ops::Range<usize>) -> RigUpstreamCalibration {
    RigUpstreamCalibration::new(cameras(), cam_se3_rig(), rig_se3_target()[views].to_vec())
        .with_target_cover(surface.cover())
        .with_laser_scatter(surface.scatter())
}

fn rig_config(bend: bool) -> RigLaserlineDeviceConfig {
    let mut config = RigLaserlineDeviceConfig::default();
    config.laser_apexes_cam = APEXES.to_vec();
    config.optimize.estimate_bend = bend;
    config
}

fn calibrate_rig(
    dataset: RigLaserlineDataset,
    upstream: RigUpstreamCalibration,
    config: RigLaserlineDeviceConfig,
) -> Result<RigLaserlineDeviceExport, String> {
    let mut session = CalibrationSession::<RigLaserlineDeviceProblem>::new();
    session.set_config(config).map_err(|e| e.to_string())?;
    session
        .set_input(RigLaserlineDeviceInput::new(dataset, upstream))
        .map_err(|e| e.to_string())?;
    vision_calibration::rig_laserline_device::run_calibration(&mut session)
        .map_err(|e| e.to_string())?;
    session.export().map_err(|e| e.to_string())
}

/// The true points of the sheet of camera `c`, over every view.
fn sheet_points(fan: &Fan, c: usize, surface: Surface) -> Vec<Pt3> {
    (0..VIEWS)
        .flat_map(|v| laser_line(fan, c, v, surface).0)
        .collect()
}

fn rms(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0), |(s, n), v| (s + v * v, n + 1));
    (sum / n as f64).sqrt()
}

fn distance_rms(plane: &LaserPlane, points: &[Pt3]) -> f64 {
    rms(points.iter().map(|p| plane.point_distance(p)))
}

/// On noise-free data the fit finds the bent sheet to within 50 nanometres, for
/// both signs, a small and a large bend, the line on the target, on its
/// cover and on the pattern under it, both laser residuals and both solver
/// backends; a plane leaves tens of micrometres.
#[test]
fn the_fit_recovers_a_bent_sheet() {
    for surface in SURFACES {
        for coning in [0.005, -0.020] {
            let fans = fans(coning);
            let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
            let flat = calibrate_rig(
                dataset.clone(),
                upstream(surface, 0..VIEWS),
                rig_config(false),
            )
            .unwrap();
            assert!(flat.laser_planes_cam.iter().all(|p| p.bend().is_none()));
            for residual in [
                LaserlineResidualType::LineDistNormalized,
                LaserlineResidualType::PointToPlane,
            ] {
                for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
                    let case = format!("{surface:?} {coning} {residual:?} {backend:?}");
                    let mut config = rig_config(true);
                    config.optimize.laser_residual_type = residual;
                    config.solver.backend = backend;
                    let export =
                        calibrate_rig(dataset.clone(), upstream(surface, 0..VIEWS), config)
                            .unwrap();
                    let covariance = export.uncertainty.covariance().expect("covariance");
                    for (c, fan) in fans.iter().enumerate() {
                        let plane = &export.laser_planes_cam[c];
                        let points = sheet_points(fan, c, surface);
                        let off = distance_rms(plane, &points);
                        let plane_off = distance_rms(&flat.laser_planes_cam[c], &points);
                        assert!(off < 5e-8, "{case} cam{c}: {off} m off the sheet");
                        assert!(
                            plane_off > 2e-3 * coning.abs() * 0.15 && plane_off > 1e3 * off,
                            "{case} cam{c}: a plane is {plane_off} m off"
                        );
                        let bend = plane.bend().expect("a bend");
                        let truth = fan.bend_of(plane);
                        assert!(
                            (bend.bend_rad() - truth).abs() < 2e-4 * truth.abs(),
                            "{case} cam{c}: {} for {truth}",
                            bend.bend_rad()
                        );
                        assert_eq!(bend.apex(), fan.apex);
                        let label = format!("cam{c}.plane.bend");
                        assert!(covariance.std_dev(&label).is_some(), "{label}");
                        // The rig-frame plane is the same sheet.
                        let rig_se3_cam = export.cam_se3_rig[c].inverse();
                        let in_rig: Vec<Pt3> = points.iter().map(|p| rig_se3_cam * p).collect();
                        let off = distance_rms(&export.laser_planes_rig[c], &in_rig);
                        assert!(off < 5e-8, "{case} cam{c}: {off} m off in the rig frame");
                    }
                }
            }
        }
    }
}

/// The export's diagnostics follow the bent sheet: no residual on
/// noise-free data, and the traced laser line runs through the pixels.
#[test]
fn the_residuals_and_the_traced_line_follow_the_bend() {
    for surface in SURFACES {
        let fans = fans(0.02);
        let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
        let export = calibrate_rig(dataset, upstream(surface, 0..VIEWS), rig_config(true)).unwrap();
        for stats in &export.per_cam_stats {
            assert!(stats.mean_laser_error < 1e-5, "{}", stats.mean_laser_error);
        }
        let residuals = &export.diagnostics.per_feature_residuals;
        assert_eq!(residuals.laser_lines.len(), VIEWS * CAMERAS);
        for r in &residuals.laser {
            assert!(r.residual_m.unwrap().abs() < 1e-8, "{r:?}");
            assert!(r.residual_px.unwrap().abs() < 1e-4, "{r:?}");
            let line = residuals
                .laser_lines
                .iter()
                .find(|l| l.view == r.view && l.camera == r.camera)
                .unwrap();
            let [u, v] = r.observed_px;
            // The line runs along the image's columns or rows; interpolate
            // its samples at the pixel.
            let nearest = line
                .points_px
                .windows(2)
                .map(|s| {
                    let (a, b) = (s[0], s[1]);
                    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                    let t = ((u - a[0]) * dx + (v - a[1]) * dy) / (dx * dx + dy * dy);
                    let t = t.clamp(0.0, 1.0);
                    (u - a[0] - t * dx).hypot(v - a[1] - t * dy)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(nearest < 0.02, "{surface:?} {r:?}: {nearest} px off");
        }
    }
}

/// Laser points measured with the calibration lie on the lit points.
#[test]
fn triangulation_measures_on_the_bent_sheet() {
    let fans = fans(0.02);
    let surface = Surface::Target;
    let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
    let export = calibrate_rig(dataset, upstream(surface, 0..VIEWS), rig_config(true)).unwrap();
    let rig = export.calibrated_rig().unwrap();
    let noise = PointCovariance::isotropic(0.1).unwrap();
    for (c, fan) in fans.iter().enumerate() {
        let (points, pixels) = laser_line(fan, c, 3, surface);
        let observations: Vec<LaserObservation> = pixels
            .iter()
            .map(|px| LaserObservation::new(0, c, *px, noise))
            .collect();
        let found = triangulate_laser(&rig, Captures::Rig, &observations).unwrap();
        for (p, truth) in found.points.iter().zip(&points) {
            let truth = cam_se3_rig()[c].inverse() * truth;
            let off = (p.point - truth).norm();
            assert!(off < 1e-8, "camera {c}: {off} m");
        }
    }
}

/// The camera, the poses and the bent sheet of a single camera's
/// calibration, on both backends.
#[test]
fn a_laserline_device_estimates_the_bend_with_its_camera() {
    let surface = Surface::Target;
    let fan = Fan::new(APEXES[0], 0.01);
    for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
        let mut config = device_config(true);
        config.solver.backend = backend;
        let export = calibrate_device(device_dataset(&fan, surface, 0.0, 0), config);
        let points = sheet_points(&fan, 0, surface);
        let off = distance_rms(&export.laser_plane, &points);
        assert!(off < 1e-7, "{backend:?}: {off} m off the sheet");
        assert!((export.camera.intrinsics.fx - 1050.0).abs() < 1e-2);
        let covariance = export.uncertainty.covariance().unwrap();
        assert!(covariance.std_dev("plane.bend").unwrap() > 0.0);
        assert!(export.calibrated_rig().is_ok());
    }
}

fn device_config(bend: bool) -> LaserlineDeviceConfig {
    let mut config = LaserlineDeviceConfig::default();
    config.laser_apex = Some(APEXES[0]);
    config.optimize.estimate_bend = bend;
    config
}

fn device_dataset(fan: &Fan, surface: Surface, sigma: f64, seed: u64) -> LaserlineDataset {
    let views = (0..VIEWS)
        .map(|v| {
            let key = (seed << 32) + 20_000 * v as u64;
            let (_, pixels) = laser_line(fan, 0, v, surface);
            View::new(
                corners(0, v, surface, sigma, key + 10_000),
                LaserlineMeta::new(noisy(pixels, sigma, key)),
            )
        })
        .collect();
    LaserlineDataset::new(views).unwrap()
}

fn calibrate_device(
    dataset: LaserlineDataset,
    config: LaserlineDeviceConfig,
) -> LaserlineDeviceExport {
    let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(dataset).unwrap();
    vision_calibration::laserline_device::run_calibration(&mut session).unwrap();
    session.export().unwrap()
}

/// On data of a true plane the bend is zero within its σ, the plane stays
/// where the plane-only fit puts it, and pixels the fit did not use are not
/// closer to the bent sheet than to the true plane: the bend takes up no
/// noise that a held-out check would credit it for.
#[test]
fn the_bend_has_no_gain_on_a_plane() {
    const SIGMA: f64 = 0.3;
    let fans = fans(0.0);
    let train = 0..7;
    for surface in SURFACES {
        for seed in 1..=3 {
            let run = |bend| {
                calibrate_rig(
                    rig_dataset(&fans, surface, train.clone(), SIGMA, seed),
                    upstream(surface, train.clone()),
                    rig_config(bend),
                )
                .unwrap()
            };
            let (plain, bent) = (run(false), run(true));
            let covariance = bent.uncertainty.covariance().unwrap();
            for (c, fan) in fans.iter().enumerate() {
                let plane = &bent.laser_planes_cam[c];
                let kappa = plane.bend().unwrap().bend_rad();
                let sigma = covariance.std_dev(&format!("cam{c}.plane.bend")).unwrap();
                assert!(kappa.abs() < 3.5 * sigma, "{surface:?}: {kappa} ± {sigma}");
                // Held-out light, moved off the sheet as a pixel's noise
                // moves it.
                let mut light = Vec::new();
                for v in train.end..VIEWS {
                    for (i, p) in laser_line(fan, c, v, surface).0.iter().enumerate() {
                        let key = (seed << 40) + (v * 1000 + i) as u64;
                        light.push(p + fan.axis * (SIGMA * 6e-5 * gauss(key)));
                    }
                }
                let truth = rms(light.iter().map(|p| {
                    let q = p.coords - Vector3::from(fan.apex);
                    fan.axis.dot(&q)
                }));
                let held_out = distance_rms(plane, &light);
                assert!(
                    held_out > 0.99 * truth,
                    "{surface:?} cam{c}: {held_out} below the noise's {truth}"
                );
                let points = sheet_points(fan, c, surface);
                let moved = distance_rms(&plane.clone().without_bend(), &points);
                let plain = distance_rms(&plain.laser_planes_cam[c], &points);
                assert!(
                    moved < plain + 1.5e-6,
                    "{surface:?} cam{c}: the plane is {moved} m off, was {plain}"
                );
            }
        }
    }
}

/// A reader that knows only the plane measures as well with a bent
/// calibration's plane as with a plane-only one: the bend is given with the
/// plane closest to the sheet, and its estimate barely moves with the
/// plane's.
#[test]
fn the_plane_beside_a_bend_is_the_plane_only_fit() {
    for surface in SURFACES {
        let fans = fans(0.02);
        let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.05, 5);
        let run = |bend| {
            calibrate_rig(
                dataset.clone(),
                upstream(surface, 0..VIEWS),
                rig_config(bend),
            )
            .unwrap()
        };
        let (flat, bent) = (run(false), run(true));
        let covariance = bent.uncertainty.covariance().unwrap();
        for (c, fan) in fans.iter().enumerate() {
            let points = sheet_points(fan, c, surface);
            let stripped = bent.laser_planes_cam[c].clone().without_bend();
            let best = distance_rms(&flat.laser_planes_cam[c], &points);
            let beside = distance_rms(&stripped, &points);
            let apart = rms(points
                .iter()
                .map(|p| stripped.point_distance(p) - flat.laser_planes_cam[c].point_distance(p)));
            let at = |name: &str| covariance.index(&format!("cam{c}.plane.{name}")).unwrap();
            let bend = at("bend");
            let correlation = ["nx", "ny", "nz", "d"]
                .iter()
                .map(|name| {
                    let i = at(name);
                    let cov = &covariance.covariance;
                    (cov[i][bend] / (cov[i][i] * cov[bend][bend]).sqrt()).abs()
                })
                .fold(0.0, f64::max);
            eprintln!(
                "{surface:?} cam{c}: plane-only fit {:.1} µm off the sheet, the bend's plane \
                 {:.1} µm, {:.1} µm apart; largest correlation {correlation:.2}",
                best * 1e6,
                beside * 1e6,
                apart * 1e6
            );
            assert!(beside < 1.05 * best, "{beside} vs {best}");
            assert!(apart < 0.3 * best, "{apart} vs {best}");
            assert!(correlation < 0.5, "{correlation}");
        }
    }
}

/// A third of the line in three of ten views is a mix of the pattern's line and
/// the one on the cover's top. The default Huber loss is pulled along; an
/// arctan loss that turns at 0.3 px (its scale is squared) is not, once the bend
/// is estimated.
#[test]
fn an_arctan_loss_leaves_out_a_section_on_another_surface() {
    let fans = fans(0.012);
    let mut data = rig_dataset(&fans, Surface::Pattern, 0..VIEWS, 0.1, 5);
    for v in [1, 4, 7] {
        for (c, fan) in fans.iter().enumerate() {
            let (_, pattern) = laser_line(fan, c, v, Surface::Pattern);
            let (_, top) = laser_line(fan, c, v, Surface::CoverTop);
            assert_eq!(pattern.len(), top.len());
            let pixels = data.views[v].laser_pixels[c].as_mut().unwrap();
            for i in 0..pixels.len() / 3 {
                pixels[i] += (top[i] - pattern[i]) * 0.6;
            }
        }
    }
    let error = |loss: Option<RobustLoss>| {
        let mut config = rig_config(true);
        if let Some(loss) = loss {
            config.optimize.laser_loss = loss;
        }
        let views = upstream(Surface::Pattern, 0..VIEWS);
        let export = calibrate_rig(data.clone(), views, config).unwrap();
        [0, 1].map(|c| {
            let points = sheet_points(&fans[c], c, Surface::Pattern);
            distance_rms(&export.laser_planes_cam[c], &points)
        })
    };
    let huber = error(None);
    let arctan = error(Some(RobustLoss::Arctan { scale: 0.09 }));
    for c in 0..CAMERAS {
        assert!(arctan[c] < 12e-6, "camera {c}: {:e}", arctan[c]);
        assert!(huber[c] > 3.0 * arctan[c], "camera {c}: {:e}", huber[c]);
    }
}

/// An apex wrong by 5 mm in any direction moves the measured points by
/// micrometres.
#[test]
fn a_roughly_known_apex_serves() {
    let fans = fans(0.01);
    let surface = Surface::Target;
    let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
    for axis in 0..3 {
        let mut config = rig_config(true);
        for apex in &mut config.laser_apexes_cam {
            apex[axis] += 0.005;
        }
        let export = calibrate_rig(dataset.clone(), upstream(surface, 0..VIEWS), config).unwrap();
        for (c, fan) in fans.iter().enumerate() {
            let points = sheet_points(fan, c, surface);
            let off = distance_rms(&export.laser_planes_cam[c], &points);
            eprintln!("apex 5 mm off along {axis}, cam{c}: {:.2} µm", off * 1e6);
            assert!(off < 3e-6, "axis {axis}, cam{c}: {off} m");
        }
    }
}

/// What the option needs and where it does not apply is an error, before any
/// solve where the config decides it.
#[test]
fn a_bend_is_refused_where_it_cannot_be_estimated() {
    let mut config = rig_config(true);
    config.laser_apexes_cam.clear();
    let mut session = CalibrationSession::<RigLaserlineDeviceProblem>::new();
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(
        err.contains("laser_apexes_cam") && err.contains("estimate_bend"),
        "{err}"
    );

    let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
    let mut config = device_config(true);
    config.laser_apex = None;
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(
        err.contains("laser_apex") && err.contains("estimate_bend"),
        "{err}"
    );
    let mut config = device_config(true);
    config.optimize.fix_plane = true;
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(err.contains("fix_plane"), "{err}");

    let mut config = RigHandeyeLaserlineConfig::default();
    config.laserline.laser_apexes_cam = APEXES.to_vec();
    config.laserline.optimize.estimate_bend = true;
    let mut session = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(err.contains("laserline.optimize.estimate_bend"), "{err}");

    // A fan 8° wide: the bend is not told from none, and the error names the
    // camera it is of. 14° serves.
    let (narrow, wide) = (4.0_f64.to_radians(), 7.0_f64.to_radians());
    let surface = Surface::Target;
    let run = |halves: [f64; CAMERAS]| {
        let mut fans = fans(0.01);
        for (fan, half) in fans.iter_mut().zip(halves) {
            fan.half = half;
        }
        calibrate_rig(
            rig_dataset(&fans, surface, 0..VIEWS, 0.3, 1),
            upstream(surface, 0..VIEWS),
            rig_config(true),
        )
    };
    for (halves, camera) in [([narrow, wide], "camera 0:"), ([wide, narrow], "camera 1:")] {
        let err = run(halves).unwrap_err();
        assert!(
            err.contains(camera) && err.contains("do not determine a bend"),
            "{err}"
        );
    }
    run([wide; CAMERAS]).unwrap();
}

/// The flag is absent from a config that does not set it, and a bent
/// calibration survives JSON.
#[test]
fn the_wire_format_has_a_bend_only_when_there_is_one() {
    let default = serde_json::to_value(RigLaserlineDeviceConfig::default()).unwrap();
    assert!(default["optimize"].get("estimate_bend").is_none());
    let config = serde_json::to_value(rig_config(true)).unwrap();
    assert_eq!(config["optimize"]["estimate_bend"], true);
    let back: RigLaserlineDeviceConfig = serde_json::from_value(config).unwrap();
    assert!(back.optimize.estimate_bend);

    let surface = Surface::Target;
    let run = |bend| {
        let dataset = rig_dataset(&fans(0.01), surface, 0..VIEWS, 0.1, 1);
        let export = calibrate_rig(dataset, upstream(surface, 0..VIEWS), rig_config(bend)).unwrap();
        serde_json::to_value(export).unwrap()
    };
    assert!(run(false)["laser_planes_cam"][0].get("bend").is_none());
    let bent = run(true);
    assert_eq!(bent["laser_planes_cam"][1]["bend"]["apex"][1], APEXES[1][1]);
    let back: RigLaserlineDeviceExport = serde_json::from_value(bent.clone()).unwrap();
    assert_eq!(serde_json::to_value(back).unwrap(), bent);
}

/// A seeded plane is only a start: its bend is estimated anew, or dropped
/// when the fit is of a plane. A held plane keeps its bend.
#[test]
fn a_seeds_bend_is_held_with_its_plane() {
    use vision_calibration::laserline_device::{DeviceManualInit, step_init_with_seed};
    let fan = Fan::new(APEXES[0], 0.01);
    let surface = Surface::Target;
    let dataset = device_dataset(&fan, surface, 0.0, 0);
    let bent = calibrate_device(dataset.clone(), device_config(true));
    let run = |fix_plane: bool| {
        let mut config = device_config(false);
        config.optimize.fix_plane = fix_plane;
        let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(dataset.clone()).unwrap();
        let mut seed = DeviceManualInit::default();
        seed.laser_plane = Some(bent.laser_plane.clone());
        step_init_with_seed(&mut session, seed, None).unwrap();
        vision_calibration::laserline_device::step_optimize(&mut session, None).unwrap();
        session.export().unwrap()
    };
    let held = run(true);
    let (a, b) = (
        held.laser_plane.bend().unwrap(),
        bent.laser_plane.bend().unwrap(),
    );
    assert_eq!(a.bend_rad(), b.bend_rad());
    let covariance = held.uncertainty.covariance().unwrap();
    assert!(covariance.fixed.iter().any(|l| l == "plane.bend"));
    assert!(run(false).laser_plane.bend().is_none());
}

/// The stated σ of the bend, of the plane and of measured points match
/// their scatter over 300 calibrations of the rig, whose upstream
/// calibration is itself off by its stated σ.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn the_bends_sigma_matches_monte_carlo() {
    const TRIALS: u64 = 300;
    const SIGMA: f64 = 0.3;
    // The upstream's σ: focal lengths and principal points, pixels.
    const UPSTREAM: [(&str, f64); 3] = [("fx", 0.6), ("cx", 0.5), ("cy", 0.5)];
    for (surface, coning) in [(Surface::Target, 0.01), (Surface::Pattern, -0.005)] {
        let fans = fans(coning);
        let labels: Vec<String> = (0..CAMERAS)
            .flat_map(|c| UPSTREAM.map(|(name, _)| format!("cam{c}.{name}")))
            .collect();
        let n = labels.len();
        let sigma_of = |i: usize| UPSTREAM[i % 3].1;
        let covariance = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { sigma_of(i).powi(2) } else { 0.0 })
                    .collect()
            })
            .collect();
        let uncertainty = Uncertainty::Available(ParameterCovariance::new(
            labels,
            covariance,
            Vec::new(),
            0,
            0,
        ));
        // Points along the line of a view: the middle, and both ends, where
        // the bend weighs most.
        let places = [2usize, 10, 20, 30, 38];
        let mut kappa = vec![(Vec::new(), Vec::new()); CAMERAS];
        let mut offset = vec![(Vec::new(), Vec::new()); CAMERAS];
        let mut depth = vec![(Vec::new(), Vec::new()); CAMERAS * places.len()];
        for trial in 0..TRIALS {
            let mut upstream = upstream(surface, 0..VIEWS);
            upstream.uncertainty = uncertainty.clone();
            for (c, camera) in upstream.cameras.iter_mut().enumerate() {
                let draw =
                    |k: usize| UPSTREAM[k].1 * gauss((1 << 61) + 16 * trial + (3 * c + k) as u64);
                camera.intrinsics.fx += draw(0);
                camera.intrinsics.cx += draw(1);
                camera.intrinsics.cy += draw(2);
            }
            let mut config = rig_config(true);
            // The stated σ is the least-squares one.
            config.optimize.laser_loss = RobustLoss::None;
            let export = calibrate_rig(
                rig_dataset(&fans, surface, 0..VIEWS, SIGMA, trial + 1),
                upstream,
                config,
            )
            .unwrap();
            let covariance = export.uncertainty.covariance().unwrap();
            let rig = export.calibrated_rig().unwrap();
            for (c, fan) in fans.iter().enumerate() {
                let plane = &export.laser_planes_cam[c];
                let sign = plane.normal().dot(&fan.axis).signum();
                let var = |l: &str| {
                    covariance
                        .std_dev(&format!("cam{c}.plane.{l}"))
                        .unwrap()
                        .powi(2)
                };
                kappa[c].0.push(sign * plane.bend().unwrap().bend_rad());
                kappa[c].1.push(var("bend"));
                offset[c].0.push(sign * plane.distance());
                offset[c].1.push(var("d"));
                // Pixels of the bare target at view 4, exact: the scatter is
                // the calibration's share.
                let noise = PointCovariance::isotropic(1e-9).unwrap();
                for (i, place) in places.iter().enumerate() {
                    let phi = HALF_FAN * (*place as f64 / 20.0 - 1.0);
                    let pose = cam_se3_rig()[c] * rig_se3_target()[4];
                    let (_, px) = fan.lit(&cameras()[c], &pose, Surface::Target, phi);
                    let observation = [LaserObservation::new(0, c, px, noise)];
                    let found = triangulate_laser(&rig, Captures::Rig, &observation).unwrap();
                    let slot = &mut depth[c * places.len() + i];
                    slot.0.push(found.points[0].point.z);
                    slot.1.push(found.point_covariance(0).unwrap()[(2, 2)]);
                }
            }
        }
        let ratios = |slots: &[(Vec<f64>, Vec<f64>)]| -> Vec<f64> {
            slots
                .iter()
                .map(|(v, s)| scatter_over_stated(v, s))
                .collect()
        };
        let (k, d, z) = (ratios(&kappa), ratios(&offset), ratios(&depth));
        eprintln!(
            "{surface:?}, {TRIALS} calibrations: scatter over stated σ of the bend {k:.3?}, of \
             the plane's distance {d:.3?}, of the depth along the line {z:.3?}; σ of the bend \
             {:.3} mrad, of the depth {:.1} µm",
            1e3 * (kappa[0].1.iter().sum::<f64>() / TRIALS as f64).sqrt(),
            1e6 * (depth[0].1.iter().sum::<f64>() / TRIALS as f64).sqrt(),
        );
        // 300 trials resolve a ratio to 4 %: three of that.
        for ratio in k.iter().chain(&d).chain(&z) {
            assert!((0.88..1.12).contains(ratio), "{surface:?}: {ratio}");
        }
        for (c, fan) in fans.iter().enumerate() {
            let mean = kappa[c].0.iter().sum::<f64>() / TRIALS as f64;
            let sigma = (kappa[c].1.iter().sum::<f64>() / TRIALS as f64).sqrt();
            let truth = fan.coning.sin();
            assert!(
                (mean - truth).abs() < 0.25 * sigma + 1e-3 * truth.abs(),
                "{surface:?} cam{c}: mean {mean}, true {truth}, σ {sigma}"
            );
        }
    }
}

/// A bend is measured from the wire format alone.
#[test]
fn a_plane_read_from_json_measures_the_bent_sheet() {
    let bend = LaserBend::new(APEXES[0], [0.0, 0.0, 0.97], 0.01).unwrap();
    let plane = LaserPlane::new(Vector3::y(), -0.1)
        .unwrap()
        .with_bend(bend)
        .unwrap();
    let back: LaserPlane = serde_json::from_str(&serde_json::to_string(&plane).unwrap()).unwrap();
    let ray = Rotation3::from_euler_angles(0.0, 0.3, 0.0) * Vector3::new(0.0, 0.5, 1.0);
    let p = back.intersect(&Pt3::origin(), &ray).unwrap();
    assert!((p.y - 0.1).abs() > 1e-5);
    assert_eq!(plane.intersect(&Pt3::origin(), &ray), Some(p));
}
