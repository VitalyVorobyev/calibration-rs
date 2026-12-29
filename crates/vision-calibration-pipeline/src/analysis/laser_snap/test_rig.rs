//! A synthetic rig for the tests: six cameras on a ring, each with a laser,
//! over a flat target. The lines form a hexagram on it: neighbours and second
//! neighbours cross at about 60°, opposite lines are parallel, so twelve
//! pairs cross. Every pixel is traced forward through the library's camera,
//! cover and sheet models; nothing here uses the code under test.

use nalgebra::{Rotation3, Translation3, UnitQuaternion, Vector3};
use vision_calibration_core::{
    BrownConrady5, CameraParams, FxFyCxCy, Iso3, LaserBend, LaserFeatureResidual, LaserPlane, Pt3,
    TargetCover, make_pinhole_camera, pinhole_camera_params,
};
use vision_calibration_dataset::LaserScatter;

use crate::common::{ExportDiagnostics, ProblemKind, VersionedExport};
use crate::rig_laserline_device::RigLaserlineDeviceExport;

pub(crate) const CAMERAS: usize = 6;

/// The target's distance from the ring's plane, metres.
const DISTANCE: f64 = 0.2;

/// How far each line passes from the ring's axis on the nominal target,
/// metres: neighbours cross 5.8 mm and second neighbours 17.3 mm along it.
const OFFSET: f64 = 0.01;

/// Points along each line, 0.15 mm apart.
const POINTS: usize = 500;
const SPACING: f64 = 0.000_15;

/// The scene to build. The default: planes, no cover, the lasers beside
/// their cameras, three views.
#[derive(Clone, Copy)]
pub(crate) struct Rig {
    /// The cover, and where the lines scatter on it.
    pub(crate) cover: Option<(TargetCover, LaserScatter)>,
    /// The bend of every sheet, radians.
    pub(crate) bend_rad: f64,
    /// The apexes across the ring from their cameras, so that the cameras
    /// look into the lasers' reflections.
    pub(crate) mirrored: bool,
    pub(crate) views: usize,
}

impl Default for Rig {
    fn default() -> Self {
        Self {
            cover: None,
            bend_rad: 0.0,
            mirrored: false,
            views: 3,
        }
    }
}

/// A 1.5 mm glass cover.
pub(crate) fn glass() -> TargetCover {
    TargetCover::new(0.0015, 1.5).unwrap()
}

fn azimuth(c: usize) -> f64 {
    std::f64::consts::TAU * c as f64 / CAMERAS as f64
}

fn radial(c: usize) -> Vector3<f64> {
    Vector3::new(azimuth(c).cos(), azimuth(c).sin(), 0.0)
}

/// `cam_se3_rig` of camera `c`: on a ring of 0.14 m radius in the plane
/// `z = 0` of the rig frame, looking at the nominal target's centre.
fn cam_se3_rig(c: usize) -> Iso3 {
    let centre = radial(c) * 0.14;
    let z = (Vector3::z() * DISTANCE - centre).normalize();
    let x = Vector3::z().cross(&radial(c));
    let rotation = Rotation3::from_basis_unchecked(&[x, z.cross(&x), z]);
    Iso3::from_parts(
        Translation3::from(centre),
        UnitQuaternion::from_rotation_matrix(&rotation),
    )
    .inverse()
}

/// The target in the rig frame: tilted by up to about 10° and moved by up to
/// 15 mm in height; every other view shows it turned over, its frame's `z`
/// axis toward the cameras.
fn rig_se3_target(view: usize) -> Iso3 {
    let k = view as f64;
    let (roll, pitch) = (0.17 * (2.1 * k + 0.4).sin(), 0.17 * (1.3 * k).cos());
    let turned = if view % 2 == 1 {
        std::f64::consts::PI
    } else {
        0.0
    };
    Iso3::from_parts(
        Translation3::new(0.001 * k, -0.002, DISTANCE + 0.015 * (1.7 * k).sin()),
        UnitQuaternion::from_euler_angles(roll, pitch, 0.3 * k)
            * UnitQuaternion::from_euler_angles(turned, 0.0, 0.0),
    )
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
            k1: -0.08,
            k2: 0.03,
            k3: 0.0,
            p1: 0.0003,
            p2: -0.0002,
            iters: 30,
        },
    ))
}

impl Rig {
    /// The apex and the sheet of laser `c`, rig frame.
    fn laser(&self, c: usize) -> (Pt3, LaserPlane) {
        let side = if self.mirrored { -0.14 } else { 0.06 };
        let apex = radial(c) * side;
        let middle = radial(c) * OFFSET + Vector3::z() * DISTANCE;
        let along = Vector3::z().cross(&radial(c));
        let fan = (middle - apex).normalize();
        let normal = along.cross(&fan).normalize();
        let mut sheet = LaserPlane::new(normal, -normal.dot(&apex)).unwrap();
        if self.bend_rad != 0.0 {
            let bend = LaserBend::new(apex.into(), fan.into(), self.bend_rad).unwrap();
            sheet = sheet.with_bend(bend).unwrap();
        }
        (apex.into(), sheet)
    }

    /// The exact pixels of laser `c`'s line on the target at `pose`, along
    /// the line.
    fn pixels(&self, c: usize, pose: &Iso3) -> Vec<[f64; 2]> {
        let model = camera().build().unwrap();
        let cam_se3_target = cam_se3_rig(c) * pose;
        let target_se3_rig = pose.inverse();
        let (apex, sheet) = self.laser(c);
        let (apex, sheet) = (target_se3_rig * apex, sheet.transform_by(&target_se3_rig));
        let camera_z = cam_se3_target.inverse_transform_point(&Pt3::origin()).z;
        let z = match self.cover {
            Some((cover, LaserScatter::CoverTop)) => cover.thickness_m() * camera_z.signum(),
            _ => 0.0,
        };
        // The light at a point of the surface came through this point of
        // the sheet, and leaves toward the camera at this one.
        let refracted = self.cover.filter(|c| c.1 == LaserScatter::Pattern);
        let entry = |p: &Pt3| refracted.map_or(*p, |(cover, _)| cover.exit_point(&apex, p));
        let exit = |p: &Pt3| {
            refracted.map_or(*p, |(cover, _)| {
                cover.exit_point_in_view(&cam_se3_target, p)
            })
        };

        let n = sheet.normal().into_inner();
        let across = Vector3::new(n.x, n.y, 0.0).normalize();
        let along = Vector3::z().cross(&across);
        let middle = target_se3_rig * Pt3::from(radial(c) * OFFSET + Vector3::z() * DISTANCE);
        (0..POINTS)
            .map(|i| {
                let s = SPACING * (i as f64 - 0.5 * (POINTS - 1) as f64);
                let start = Pt3::new(middle.x, middle.y, z) + along * s;
                let f = |y: f64| sheet.point_distance(&entry(&(start + across * y)));
                let (mut y0, mut y1) = (0.0, 1e-3);
                for _ in 0..50 {
                    let (f0, f1) = (f(y0), f(y1));
                    if f1.abs() < 1e-16 || f1 == f0 {
                        break;
                    }
                    (y0, y1) = (y1, y1 - f1 * (y1 - y0) / (f1 - f0));
                }
                let seen = cam_se3_target * exit(&(start + across * y1));
                let pixel = model.project_point(&seen).expect("in front of the camera");
                [pixel.x, pixel.y]
            })
            .collect()
    }

    /// An exact calibration's export: the true cameras, sheets and poses,
    /// with the laser pixels, and the apexes stated.
    pub(crate) fn export(&self) -> RigLaserlineDeviceExport {
        let poses: Vec<Iso3> = (0..self.views).map(rig_se3_target).collect();
        let planes: Vec<LaserPlane> = (0..CAMERAS).map(|c| self.laser(c).1).collect();
        let mut diagnostics = ExportDiagnostics::default();
        let laser = &mut diagnostics.per_feature_residuals.laser;
        for (view, pose) in poses.iter().enumerate() {
            for camera in 0..CAMERAS {
                for (feature, observed_px) in self.pixels(camera, pose).into_iter().enumerate() {
                    let mut record = LaserFeatureResidual::default();
                    (record.view, record.camera, record.feature) = (view, camera, feature);
                    record.observed_px = observed_px;
                    laser.push(record);
                }
            }
        }
        RigLaserlineDeviceExport {
            kind: ProblemKind::RigLaserlineDevice,
            schema_version: RigLaserlineDeviceExport::SCHEMA_VERSION,
            laser_planes_cam: (0..CAMERAS)
                .map(|c| planes[c].transform_by(&cam_se3_rig(c)))
                .collect(),
            laser_planes_rig: planes,
            target_cover: self.cover.map(|c| c.0),
            laser_scatter: self.cover.map(|c| c.1),
            laser_apexes_cam: (0..CAMERAS)
                .map(|c| (cam_se3_rig(c) * self.laser(c).0).into())
                .collect(),
            per_cam_stats: Vec::new(),
            laser_residual_type: None,
            cameras: vec![camera(); CAMERAS],
            cam_se3_rig: (0..CAMERAS).map(cam_se3_rig).collect(),
            rig_se3_target: poses,
            mean_reproj_error: 0.0,
            per_cam_reproj_errors: Vec::new(),
            diagnostics,
            uncertainty: Default::default(),
        }
    }
}

/// `export` with laser `camera`'s sheet moved by `by` metres along its
/// normal.
pub(crate) fn move_sheet(export: &mut RigLaserlineDeviceExport, camera: usize, by: f64) {
    let plane = &mut export.laser_planes_cam[camera];
    let n = plane.normal().into_inner();
    let shift = Iso3::from_parts(Translation3::from(n * by), UnitQuaternion::identity());
    *plane = plane.transform_by(&shift);
}
