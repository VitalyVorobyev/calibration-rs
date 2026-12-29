//! The light of a rig's lasers and of a single camera's, made without the
//! library's own form of the sheet, and the calibrations that fit it.
//!
//! A fan of rays from the laser's apex on a circular cone, or on any smooth
//! sheet about it, each traced to the target (through a cover, refracted by
//! Snell's law, where there is one) and seen by the camera.

use super::gauss;
use nalgebra::{Translation3, UnitQuaternion, Vector3};
use vision_calibration::common::RigLaserlineView;
use vision_calibration::core::{
    BrownConrady5, CameraParams, CorrespondenceView, FxFyCxCy, Iso3, LaserPlane,
    ParameterCovariance, Pt2, Pt3, ScheimpflugParams, SensorParams, TargetCover, Uncertainty, View,
    make_pinhole_camera, pinhole_camera_params,
};
use vision_calibration::dataset::LaserScatter;
use vision_calibration::laserline_device::{
    LaserlineDataset, LaserlineDeviceConfig, LaserlineDeviceExport, LaserlineDeviceProblem,
    LaserlineMeta,
};
use vision_calibration::rig_laserline_device::{
    RigLaserlineDataset, RigLaserlineDeviceConfig, RigLaserlineDeviceExport,
    RigLaserlineDeviceInput, RigLaserlineDeviceProblem, RigUpstreamCalibration,
};
use vision_calibration::session::CalibrationSession;

pub const CAMERAS: usize = 2;
pub const VIEWS: usize = 10;
/// The laser pixels of a view.
pub const SAMPLES: usize = 41;
/// Each laser's apex in its own camera's frame, metres. They differ by more
/// than a centimetre: the fit of one camera from the other's apex shows.
pub const APEXES: [[f64; 3]; CAMERAS] = [[0.0002, -0.032, 0.008], [0.012, -0.046, -0.006]];
/// Half the fan's angle: past the image's sides at the target's distance.
pub const HALF_FAN: f64 = 0.33;

/// Where the synthetic light scatters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Surface {
    Target,
    CoverTop,
    Pattern,
}

pub const SURFACES: [Surface; 3] = [Surface::Target, Surface::CoverTop, Surface::Pattern];

impl Surface {
    pub fn cover(self) -> Option<TargetCover> {
        (self != Self::Target).then(|| TargetCover::new(0.0015, 1.5).unwrap())
    }

    pub fn scatter(self) -> Option<LaserScatter> {
        match self {
            Self::Target => None,
            Self::CoverTop => Some(LaserScatter::CoverTop),
            Self::Pattern => Some(LaserScatter::Pattern),
        }
    }
}

/// Camera 0 with a straight sensor, camera 1 with a tilted one.
pub fn cameras() -> Vec<CameraParams> {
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

pub fn cam_se3_rig() -> Vec<Iso3> {
    vec![
        Iso3::identity(),
        Iso3::from_parts(
            Translation3::new(-0.012, 0.004, 0.003),
            UnitQuaternion::from_euler_angles(0.03, -0.05, 0.4),
        ),
    ]
}

/// The target 0.15 to 0.2 m ahead, tilted by up to 20°.
pub fn rig_se3_target() -> Vec<Iso3> {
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
#[derive(Debug, Clone)]
pub struct Fan {
    /// The apex, in the camera's frame.
    pub apex: [f64; 3],
    /// Half the angle of the fan the camera's lines cover.
    pub half: f64,
    /// The cone's axis: the normal of the plane at no bend.
    pub axis: Vector3<f64>,
    /// The fan's middle, across the axis.
    pub middle: Vector3<f64>,
    /// The angle of the rays from the plane across the axis, toward it.
    pub coning: f64,
    /// What the rays rise beyond that, radians: coefficients of the Legendre
    /// polynomials of order 0, 1, 2 … over the fan.
    pub shape: Vec<f64>,
}

impl Fan {
    pub fn new(apex: [f64; 3], coning: f64) -> Self {
        let middle = Vector3::new(0.01, 0.20, 0.98).normalize();
        let axis = middle.cross(&Vector3::x()).normalize();
        Self {
            apex,
            half: HALF_FAN,
            axis,
            middle,
            coning,
            shape: Vec::new(),
        }
    }

    /// The angle of the ray at `phi` from the plane across the axis.
    pub fn rise(&self, phi: f64) -> f64 {
        // A smooth end: the slope falls to nothing from 95 to 105 % of the fan.
        let past = phi.abs() / self.half - 0.95;
        let t = phi.signum()
            * match past {
                _ if past <= 0.0 => 0.95 + past,
                _ if past >= 0.1 => 1.0,
                _ => 0.95 + past - 5.0 * past * past,
            };
        // Legendre's recurrence, from P₋₁ = 0 and P₀ = 1.
        let (mut before, mut now, mut rise) = (0.0, 1.0, self.coning);
        for (k, c) in self.shape.iter().enumerate() {
            rise += c * now;
            let n = k as f64;
            (before, now) = (now, ((2.0 * n + 1.0) * t * now - n * before) / (n + 1.0));
        }
        rise
    }

    pub fn ray(&self, phi: f64) -> Vector3<f64> {
        let side = self.axis.cross(&self.middle);
        let rise = self.rise(phi);
        self.axis * rise.sin() + (self.middle * phi.cos() + side * phi.sin()) * rise.cos()
    }

    /// The bend of this fan's sheet as `plane` states it: a ray `d` of the
    /// cone has `axis · d = sin(coning)`, and `axis` is `n + κ g` to unit
    /// length.
    pub fn bend_of(&self, plane: &LaserPlane) -> f64 {
        self.coning.sin() / plane.normal().dot(&self.axis)
    }

    /// The light at angle `phi` over the target at `cam_se3_target`: the
    /// point where it leaves the air, on the sheet (camera frame), and the
    /// pixel that shows it.
    pub fn lit(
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
pub fn fans(coning: f64) -> Vec<Fan> {
    vec![Fan::new(APEXES[0], coning), Fan::new(APEXES[1], -coning)]
}

/// The noise-free laser of camera `c` at view `v`, those in its 720 × 540 image.
pub fn laser_line(fan: &Fan, c: usize, v: usize, surface: Surface) -> (Vec<Pt3>, Vec<Pt2>) {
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

pub fn noisy(pixels: Vec<Pt2>, sigma: f64, key: u64) -> Vec<Pt2> {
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
pub fn corners(c: usize, v: usize, surface: Surface, sigma: f64, key: u64) -> CorrespondenceView {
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
pub fn rig_dataset(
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
pub fn upstream(surface: Surface, views: std::ops::Range<usize>) -> RigUpstreamCalibration {
    RigUpstreamCalibration::new(cameras(), cam_se3_rig(), rig_se3_target()[views].to_vec())
        .with_target_cover(surface.cover())
        .with_laser_scatter(surface.scatter())
}

pub fn rig_config(bend: bool) -> RigLaserlineDeviceConfig {
    let mut config = RigLaserlineDeviceConfig::default();
    config.laser_apexes_cam = APEXES.to_vec();
    config.optimize.estimate_bend = bend;
    config
}

pub fn calibrate_rig(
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
pub fn sheet_points(fan: &Fan, c: usize, surface: Surface) -> Vec<Pt3> {
    (0..VIEWS)
        .flat_map(|v| laser_line(fan, c, v, surface).0)
        .collect()
}

pub fn rms(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0), |(s, n), v| (s + v * v, n + 1));
    (sum / n as f64).sqrt()
}

pub fn distance_rms(plane: &LaserPlane, points: &[Pt3]) -> f64 {
    rms(points.iter().map(|p| plane.point_distance(p)))
}

pub fn device_config(bend: bool) -> LaserlineDeviceConfig {
    let mut config = LaserlineDeviceConfig::default();
    config.laser_apex = Some(APEXES[0]);
    config.optimize.estimate_bend = bend;
    config
}

pub fn device_dataset(fan: &Fan, surface: Surface, sigma: f64, seed: u64) -> LaserlineDataset {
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

pub fn calibrate_device(
    dataset: LaserlineDataset,
    config: LaserlineDeviceConfig,
) -> LaserlineDeviceExport {
    let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
    session.set_config(config).unwrap();
    session.set_input(dataset).unwrap();
    vision_calibration::laserline_device::run_calibration(&mut session).unwrap();
    session.export().unwrap()
}

/// An upstream calibration that is off by its stated σ: focal lengths and
/// principal points, pixels.
pub struct UncertainUpstream {
    uncertainty: Uncertainty,
}

impl UncertainUpstream {
    const SIGMAS: [(&'static str, f64); 3] = [("fx", 0.6), ("cx", 0.5), ("cy", 0.5)];

    pub fn new() -> Self {
        let labels: Vec<String> = (0..CAMERAS)
            .flat_map(|c| Self::SIGMAS.map(|(name, _)| format!("cam{c}.{name}")))
            .collect();
        let n = labels.len();
        let variance = |i: usize| Self::SIGMAS[i % 3].1.powi(2);
        let covariance = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { variance(i) } else { 0.0 })
                    .collect()
            })
            .collect();
        let covariance = ParameterCovariance::new(labels, covariance, Vec::new(), 0, 0);
        Self {
            uncertainty: Uncertainty::Available(covariance),
        }
    }

    /// `exact` with this covariance and the errors of trial `trial`.
    pub fn draw(&self, mut exact: RigUpstreamCalibration, trial: u64) -> RigUpstreamCalibration {
        exact.uncertainty = self.uncertainty.clone();
        for (c, camera) in exact.cameras.iter_mut().enumerate() {
            let draw =
                |k: usize| Self::SIGMAS[k].1 * gauss((1 << 61) + 16 * trial + (3 * c + k) as u64);
            camera.intrinsics.fx += draw(0);
            camera.intrinsics.cx += draw(1);
            camera.intrinsics.cy += draw(2);
        }
        exact
    }
}
