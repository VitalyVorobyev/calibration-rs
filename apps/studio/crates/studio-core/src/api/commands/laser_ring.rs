//! A synthetic run for the laser tests and the e2e fixture `laser-ring`: six
//! cameras on a ring, each with a line laser, over a flat target. The lines
//! make a hexagram on it, so neighbours and second neighbours cross at about
//! 60° (twelve pairs) and opposite lines are parallel. The export and the
//! images are made from the geometry alone.

use std::path::Path;

use nalgebra::{Isometry3, Matrix3, Point3, Rotation3, Translation3, UnitQuaternion, Vector3};
use serde_json::{Value, json};
use vision_calibration::core::{
    BrownConrady5, CameraParams, FxFyCxCy, LaserPlane, Pt2, make_pinhole_camera,
    pinhole_camera_params,
};

use super::test_support::slash;
use crate::api::{Api, Setup};
use crate::scope::RootScope;

pub const CAMERAS: usize = 6;
pub const VIEWS: usize = 3;
/// Each camera's image size, pixels.
pub const SIZE: [u32; 2] = [360, 270];
/// The distance of the nominal target, and of the object's lower face, from
/// the ring's plane, metres.
pub const DISTANCE: f64 = 0.2;
/// The object's step: past `STEP_X` (rig frame) its face lies `STEP` nearer
/// to the ring, metres.
pub const STEP_X: f64 = 0.034;
pub const STEP: f64 = 0.006;
/// The laser whose apex is across the ring from its camera, which so looks
/// into its reflection.
pub const MIRRORED: usize = 4;
/// How far each line passes from the ring's axis on the nominal target.
const OFFSET: f64 = 0.01;

/// How far each laser's calibrated sheet lies from the true one along its
/// normal, metres.
#[derive(Clone, Copy)]
pub struct Ring {
    pub moved: [f64; CAMERAS],
}

impl Ring {
    pub const EXACT: Self = Self {
        moved: [0.0; CAMERAS],
    };
    /// Laser 1 off by enough for a warning, laser 3 for a failure.
    pub const OFF: Self = Self {
        moved: [0.0, 45e-6, 0.0, 85e-6, 0.0, 0.0],
    };
}

fn radial(c: usize) -> Vector3<f64> {
    let azimuth = std::f64::consts::TAU * c as f64 / CAMERAS as f64;
    Vector3::new(azimuth.cos(), azimuth.sin(), 0.0)
}

/// `cam_se3_rig` of camera `c`, looking at the nominal target's centre.
pub fn cam_se3_rig(c: usize) -> Isometry3<f64> {
    let centre = radial(c) * 0.14;
    let z = (Vector3::z() * DISTANCE - centre).normalize();
    let x = Vector3::z().cross(&radial(c));
    let rotation = Rotation3::from_basis_unchecked(&[x, z.cross(&x), z]);
    Isometry3::from_parts(
        Translation3::from(centre),
        UnitQuaternion::from_rotation_matrix(&rotation),
    )
    .inverse()
}

fn camera() -> CameraParams {
    pinhole_camera_params(&make_pinhole_camera(
        FxFyCxCy {
            fx: 575.0,
            fy: 574.0,
            cx: 181.0,
            cy: 134.0,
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

/// The apex of laser `c` and its true sheet `(n, d)`, rig frame.
fn laser(c: usize) -> (Point3<f64>, Vector3<f64>, f64) {
    let side = if c == MIRRORED { -0.14 } else { 0.06 };
    let apex = radial(c) * side;
    let middle = radial(c) * OFFSET + Vector3::z() * DISTANCE;
    let along = Vector3::z().cross(&radial(c));
    let normal = along.cross(&(middle - apex)).normalize();
    (apex.into(), normal, -normal.dot(&apex))
}

/// The target in view `view`: tilted by a few degrees; view 1 shows it
/// turned over, its frame's `z` toward the cameras.
pub fn rig_se3_target(view: usize) -> Isometry3<f64> {
    let (tilt, lift) = [
        ((0.06, 0.02), 0.0),
        ((-0.05, 0.08), 0.003),
        ((0.1, -0.07), -0.003),
    ][view];
    let turned = if view == 1 { std::f64::consts::PI } else { 0.0 };
    Isometry3::from_parts(
        Translation3::new(0.001, -0.002, DISTANCE + lift),
        UnitQuaternion::from_euler_angles(tilt.0, tilt.1, 0.3 * view as f64)
            * UnitQuaternion::from_euler_angles(turned, 0.0, 0.0),
    )
}

/// The pixels of laser `c`'s line on the target at `pose`, 0.7 mm apart.
fn line(c: usize, pose: &Isometry3<f64>) -> Vec<Pt2> {
    let model = camera().build().unwrap();
    let (_, n, d) = laser(c);
    let face = pose.rotation * Vector3::z();
    let along = n.cross(&face).normalize();
    let middle = radial(c) * OFFSET + Vector3::z() * DISTANCE;
    let rows = Matrix3::from_rows(&[n.transpose(), face.transpose(), along.transpose()]);
    let sides = Vector3::new(-d, face.dot(&pose.translation.vector), along.dot(&middle));
    let start = Point3::from(rows.try_inverse().unwrap() * sides);
    (-38..=38)
        .filter_map(|i| {
            let point = start + along * (f64::from(i) * 0.0007);
            model.project_point(&(cam_se3_rig(c) * point))
        })
        .collect()
}

impl Ring {
    /// The calibrated sheet of laser `c`, rig frame.
    fn sheet(&self, c: usize) -> LaserPlane {
        let (_, n, d) = laser(c);
        LaserPlane::new(n, d - self.moved[c]).unwrap()
    }

    /// The export of the calibration, with its lasers' pixels.
    pub fn export(&self) -> Value {
        let round = |v: f64| (v * 1e3).round() / 1e3;
        let mut lasers = Vec::new();
        let mut targets = Vec::new();
        for view in 0..VIEWS {
            let pose = rig_se3_target(view);
            for c in 0..CAMERAS {
                for (feature, p) in line(c, &pose).iter().enumerate() {
                    lasers.push(json!({
                        "view": view, "camera": c, "feature": feature,
                        "observed_px": [round(p.x), round(p.y)],
                    }));
                }
            }
            // The target's extent, which the scene draws it by.
            let model = camera().build().unwrap();
            for (feature, (x, y)) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
                .iter()
                .enumerate()
            {
                let at = Point3::new(x * 0.035, y * 0.035, 0.0);
                let p = model.project_point(&(cam_se3_rig(0) * pose * at)).unwrap();
                let px = [round(p.x), round(p.y)];
                targets.push(json!({
                    "view": view, "camera": 0, "feature": feature,
                    "target_xyz_m": [at.x, at.y, at.z],
                    "observed_px": px, "projected_px": px, "error_px": 0.0,
                }));
            }
        }
        let frames: Vec<Value> = (0..VIEWS)
            .flat_map(|view| (0..CAMERAS).map(move |c| (view, c)))
            .map(|(view, c)| {
                json!({
                    "view": view, "camera": c, "path": format!("target/cam{c}_{view}.png"),
                    "roi": { "x": 0, "y": 0, "w": SIZE[0], "h": SIZE[1] },
                })
            })
            .collect();
        let per_camera = |f: &dyn Fn(usize) -> Value| (0..CAMERAS).map(f).collect::<Vec<_>>();
        json!({
            "kind": "rig_laserline_device",
            "schema_version": 1,
            "laser_planes_rig": per_camera(&|c| json!(self.sheet(c))),
            "laser_planes_cam":
                per_camera(&|c| json!(self.sheet(c).transform_by(&cam_se3_rig(c)))),
            "laser_apexes_cam": per_camera(&|c| {
                let apex = cam_se3_rig(c) * laser(c).0;
                json!([apex.x, apex.y, apex.z])
            }),
            "per_cam_stats": [],
            "cameras": per_camera(&|_| json!(camera())),
            "cam_se3_rig": per_camera(&|c| json!(cam_se3_rig(c))),
            "rig_se3_target": (0..VIEWS).map(|v| json!(rig_se3_target(v))).collect::<Vec<_>>(),
            "diagnostics": {
                "per_feature_residuals": { "target": targets, "laser": lasers },
                "image_manifest": { "root": ".", "frames": frames },
            },
        })
    }
}

/// Camera `c`'s laser image of the stepped object: each pixel as bright as
/// the surface it sees is near its laser's sheet.
pub fn object_image(c: usize) -> image::GrayImage {
    let model = camera().build().unwrap();
    let rig_se3_cam = cam_se3_rig(c).inverse();
    let centre = rig_se3_cam * Point3::origin();
    let (_, n, d) = laser(c);
    image::GrayImage::from_fn(SIZE[0], SIZE[1], |u, v| {
        let pixel = Pt2::new(f64::from(u), f64::from(v));
        let ray = rig_se3_cam.rotation * model.backproject_pixel(&pixel).direction;
        let on = |z: f64| centre + ray * ((z - centre.z) / ray.z);
        let near = on(DISTANCE - STEP);
        let seen = if near.x > STEP_X { near } else { on(DISTANCE) };
        let off = (n.dot(&seen.coords) + d) / 0.0005;
        image::Luma([(12.0 + 190.0 * (-0.5 * off * off).exp()).round() as u8])
    })
}

/// The six images side by side, as one sensor that sees all six delivers
/// them.
pub fn tiled_object_image() -> image::GrayImage {
    let mut tiled = image::GrayImage::new(SIZE[0] * CAMERAS as u32, SIZE[1]);
    for c in 0..CAMERAS {
        image::imageops::replace(
            &mut tiled,
            &object_image(c),
            i64::from(SIZE[0]) * c as i64,
            0,
        );
    }
    tiled
}

/// The project `laser-ring` in the folder `project`, the ring's export its
/// `run-001`, and the object's images in `snap/cam<c>.png` (`tiled`: in
/// `snap/all.png`, each camera a region of it).
pub fn write_project(api: &Api, project: &Path, ring: Ring, tiled: bool) {
    let snap = project.join("snap");
    std::fs::create_dir_all(&snap).unwrap();
    if tiled {
        tiled_object_image().save(snap.join("all.png")).unwrap();
    } else {
        for c in 0..CAMERAS {
            object_image(c)
                .save(snap.join(format!("cam{c}.png")))
                .unwrap();
        }
    }
    let cameras: Vec<Value> = (0..CAMERAS)
        .map(|c| {
            let glob = |name: &str| match tiled {
                true => json!({ "kind": "glob", "pattern": format!("{name}/*.png") }),
                false => json!({ "kind": "glob", "pattern": format!("{name}/cam{c}_*.png") }),
            };
            let mut camera = json!({
                "id": format!("cam{c}"),
                "images": glob("target"),
                "laser_images": glob("laser"),
            });
            if tiled {
                camera["roi_xywh"] = json!([SIZE[0] * c as u32, 0, SIZE[0], SIZE[1]]);
            }
            camera
        })
        .collect();
    let spec = json!({
        "version": 2,
        "name": "laser-ring",
        "dataset": { "root": ".", "manifest": {
            "version": 1,
            "topology": "rig_laserline_device",
            "cameras": cameras,
            "target": { "kind": "chessboard", "rows": 8, "cols": 8, "square_size_m": 0.01 },
        }},
        "quality": { "laser_crossing_warn_m": 1e-4, "laser_crossing_fail_m": 2e-4 },
    });
    let dir = slash(project);
    api.invoke("create_project", json!({ "dir": dir, "spec": spec }))
        .unwrap();
    let export = project.join("export.json");
    std::fs::write(&export, ring.export().to_string()).unwrap();
    api.invoke(
        "import_export",
        json!({ "dir": dir, "export": slash(&export) }),
    )
    .unwrap();
    std::fs::remove_file(export).unwrap();
}

/// A project of the ring in a temporary root `lib`.
pub struct RingProject {
    _tmp: tempfile::TempDir,
    pub api: Api,
    pub root: std::path::PathBuf,
    pub project: std::path::PathBuf,
}

impl RingProject {
    pub fn new(ring: Ring, tiled: bool) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let base = dunce::canonicalize(tmp.path()).unwrap();
        let root = base.join("lib");
        let project = root.join("laser-ring");
        std::fs::create_dir_all(&project).unwrap();
        let api = Api::with_scope(
            RootScope::fixed([root.clone()]),
            Setup::for_tests(Some(base.join("cache"))),
        );
        write_project(&api, &project, ring, tiled);
        Self {
            _tmp: tmp,
            api,
            root,
            project,
        }
    }

    pub fn run(&self) -> Value {
        json!({ "dir": slash(&self.project), "id": "run-001" })
    }
}

/// Write `e2e/fixtures/library/laser-ring/` (`cargo test -p studio-core
/// write_laser_ring -- --ignored`).
#[test]
#[ignore = "writes the committed e2e fixture"]
fn write_laser_ring() {
    let made = RingProject::new(Ring::OFF, false);
    let to = super::test_support::fixture("laser-ring");
    let _ = std::fs::remove_dir_all(&to);
    super::test_support::copy_dir(&made.project, &to);
    // On one line: a third of the size.
    let file = to.join("runs/run-001/export.json");
    let export: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    std::fs::write(&file, export.to_string() + "\n").unwrap();
}
