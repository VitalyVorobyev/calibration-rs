//! `laser_snap` and `object_snap` on the synthetic ring of six lasers, whose
//! geometry says where every point lies.

use nalgebra::{Point3, Vector3};
use serde_json::{Value, json};

use super::laser_ring::{
    CAMERAS, DISTANCE, MIRRORED, Ring, RingProject, STEP, STEP_X, VIEWS, cam_se3_rig,
    rig_se3_target,
};
use super::test_support::{copy_dir, fixture, golden, slash};
use crate::api::{Conditions, ErrorKind, StudioError};

impl RingProject {
    fn laser_snap(&self, view: usize) -> Result<Value, StudioError> {
        self.api
            .invoke("laser_snap", json!({ "run": self.run(), "view": view }))
    }

    fn object_snap(&self, images: Value) -> Result<Value, StudioError> {
        self.api.invoke(
            "object_snap",
            json!({ "run": self.run(), "images": images }),
        )
    }

    /// One image per camera from `snap/`.
    fn images(&self) -> Value {
        (0..CAMERAS)
            .map(|c| json!({ "camera": c, "path": self.snap(&format!("cam{c}.png")) }))
            .collect()
    }

    fn snap(&self, name: &str) -> String {
        slash(&self.project.join("snap").join(name))
    }

    fn floats(&self, blob: &Value) -> Vec<f64> {
        assert_eq!(blob["media_type"], "application/x-f32");
        let bytes = self
            .api
            .resource("blob", json!({ "id": blob["id"] }), &Conditions::default())
            .unwrap()
            .read_body()
            .unwrap();
        assert_eq!(blob["len"], bytes.len());
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect()
    }

    /// Each line of `reply` with its camera and points.
    fn lines(&self, reply: &Value) -> Vec<(usize, Vec<Point3<f64>>)> {
        let positions = self.floats(&reply["positions"]);
        let mut points = positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| Point3::new(p[0], p[1], p[2]));
        let lines = reply["lines"].as_array().unwrap();
        let of = |line: &Value, key: &str| line[key].as_u64().unwrap() as usize;
        let split = lines
            .iter()
            .map(|line| {
                let own = points.by_ref().take(of(line, "points")).collect();
                (of(line, "camera"), own)
            })
            .collect();
        assert_eq!(points.next(), None, "every point belongs to a line");
        split
    }
}

fn pairs(reply: &Value) -> Vec<[u64; 2]> {
    let crossings = reply["crossings"].as_array().unwrap();
    let pair = |c: &Value| [0, 1].map(|i| c["cameras"][i].as_u64().unwrap());
    crossings.iter().map(pair).collect()
}

fn ring_pairs() -> Vec<[u64; 2]> {
    let all = (0..6).flat_map(|a| (a + 1..6).map(move |b| [a, b]));
    all.filter(|[a, b]| b - a != 3).collect()
}

fn distance(crossing: &Value) -> f64 {
    crossing["distance_m"].as_f64().unwrap()
}

#[test]
fn a_view_gives_every_line_its_height_and_the_twelve_crossings() {
    let made = RingProject::new(Ring::OFF, false);
    for view in 0..VIEWS {
        let reply = made.laser_snap(view).unwrap();
        let lines = made.lines(&reply);
        assert_eq!(lines.len(), CAMERAS);
        let mut heights = made.floats(&reply["heights"]).into_iter();
        for (camera, points) in &lines {
            assert_eq!(points.len(), 77, "camera {camera}");
            // An exact laser reads the target where it is, a moved one a
            // height all along its line.
            let read: Vec<f64> = heights.by_ref().take(points.len()).collect();
            // Each is its point's distance from the target, toward the ring.
            let to_target = rig_se3_target(view).inverse();
            let side = (to_target * Point3::origin()).z.signum();
            for (point, height) in points.iter().zip(&read) {
                let off = side * (to_target * point).z;
                assert!((off - height).abs() < 1e-7, "{off} {height}");
            }
            let highest = read.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
            match Ring::OFF.moved[*camera] {
                0.0 => assert!(highest < 1e-6, "camera {camera}: {highest}"),
                by => assert!(read.iter().all(|h| h.abs() > by), "camera {camera}"),
            }
        }
        assert_eq!(heights.next(), None);
        assert_eq!(pairs(&reply), ring_pairs());
        for crossing in reply["crossings"].as_array().unwrap() {
            let moved =
                [0, 1].map(|i| Ring::OFF.moved[crossing["cameras"][i].as_u64().unwrap() as usize]);
            let gap = distance(crossing).abs();
            if moved == [0.0, 0.0] {
                assert!(gap < 1e-6, "{crossing}");
            } else {
                assert!(gap > 45e-6, "{crossing}");
            }
        }
        assert_eq!(
            reply["limits"],
            json!({ "warn_m": 1e-4, "fail_m": 2e-4, "min_mirror_angle_deg": 20.0 })
        );
        golden("laser_snap", &reply);
    }
}

#[test]
fn a_camera_that_looks_into_its_lasers_reflection_shows_in_the_mirror_angle() {
    let made = RingProject::new(Ring::EXACT, false);
    let reply = made.laser_snap(0).unwrap();
    for crossing in reply["crossings"].as_array().unwrap() {
        let mirrored = crossing["cameras"]
            .as_array()
            .unwrap()
            .contains(&json!(MIRRORED));
        let angle = crossing["mirror_angle_deg"].as_f64().unwrap();
        assert_eq!(angle < 20.0, mirrored, "{crossing}");
    }
}

#[test]
fn a_run_without_lasers_and_an_old_export_are_refused_in_the_librarys_words() {
    let made = RingProject::new(Ring::EXACT, false);
    let err = made.laser_snap(VIEWS).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("view 3 out of range"), "{err:?}");

    // A cover whose lines scatter on the pattern needs the apexes, which an
    // earlier version did not write.
    let file = made.project.join("runs/run-001/export.json");
    let mut export: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    export.as_object_mut().unwrap().remove("laser_apexes_cam");
    export["target_cover"] = json!({ "thickness_m": 0.0015, "refractive_index": 1.5 });
    export["laser_scatter"] = json!("pattern");
    std::fs::write(&file, export.to_string()).unwrap();
    let err = made.laser_snap(0).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("calibrate again"), "{err:?}");

    let stereo = made.root.join("rig-demo");
    copy_dir(&fixture("rig-demo"), &stereo);
    let run = json!({ "dir": slash(&stereo), "id": "run-001" });
    let err = made
        .api
        .invoke("laser_snap", json!({ "run": run, "view": 0 }))
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("no laser lines"), "{err:?}");
    let err = made
        .api
        .invoke("object_snap", json!({ "run": run, "images": [] }))
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("no laser planes"), "{err:?}");
}

/// The object's points lie on its two faces, and its lines meet where they
/// cross.
fn check_object(made: &RingProject, reply: &Value) {
    let lines = made.lines(reply);
    assert_eq!(lines.len(), CAMERAS);
    let mut upper = 0;
    for (camera, points) in &lines {
        assert!(points.len() > 200, "camera {camera}: {}", points.len());
        // Off the edge of the step, where the light is cut.
        let clear = points.iter().filter(|p| (p.x - STEP_X).abs() > 0.004);
        let mut errors: Vec<f64> = clear
            .map(|p| {
                let raised = p.x > STEP_X;
                upper += usize::from(raised);
                (p.z - if raised { DISTANCE - STEP } else { DISTANCE }).abs()
            })
            .collect();
        errors.sort_by(f64::total_cmp);
        let at = |share: f64| errors[(share * (errors.len() - 1) as f64) as usize];
        assert!(at(0.5) < 30e-6, "camera {camera}: median {}", at(0.5));
        assert!(at(0.98) < 150e-6, "camera {camera}: 98 % {}", at(0.98));
    }
    assert!(upper > 100, "{upper} points on the raised face");
    assert_eq!(pairs(reply), ring_pairs());
    for crossing in reply["crossings"].as_array().unwrap() {
        assert!(distance(crossing).abs() < 40e-6, "{crossing}");
        assert!(crossing.get("mirror_angle_deg").is_none(), "{crossing}");
    }
}

#[test]
fn an_object_of_two_faces_is_measured_from_its_laser_images() {
    let made = RingProject::new(Ring::EXACT, false);
    let before = std::fs::read_dir(&made.project).unwrap().count();
    let reply = made.object_snap(made.images()).unwrap();
    check_object(&made, &reply);
    golden("object_snap", &reply);
    assert_eq!(std::fs::read_dir(&made.project).unwrap().count(), before);

    // Sheets calibrated 45 and 85 µm off: the crossings of their lines say so.
    let made = RingProject::new(Ring::OFF, false);
    let reply = made.object_snap(made.images()).unwrap();
    for crossing in reply["crossings"].as_array().unwrap() {
        let cameras = crossing["cameras"].as_array().unwrap();
        let involved = cameras.contains(&json!(1)) || cameras.contains(&json!(3));
        assert_eq!(distance(crossing).abs() > 60e-6, involved, "{crossing}");
    }
}

#[test]
fn cameras_that_are_regions_of_one_image_are_read_from_their_regions() {
    let made = RingProject::new(Ring::EXACT, true);
    let all = made.snap("all.png");
    let images: Value = (0..CAMERAS)
        .map(|c| json!({ "camera": c, "path": all }))
        .collect();
    check_object(&made, &made.object_snap(images).unwrap());

    // An image without room for the last camera's region.
    let small = made.snap("small.png");
    image::GrayImage::new(400, 270).save(&small).unwrap();
    let err = made
        .object_snap(json!([{ "camera": 1, "path": small }]))
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("camera 1's region"), "{err:?}");
}

#[test]
fn an_image_without_a_line_or_a_camera_without_an_image_leaves_the_others() {
    let made = RingProject::new(Ring::EXACT, false);
    let dark = made.snap("dark.png");
    image::GrayImage::from_pixel(360, 270, image::Luma([12]))
        .save(&dark)
        .unwrap();
    let reply = made
        .object_snap(json!([
            { "camera": 2, "path": dark },
            { "camera": 1, "path": made.snap("cam1.png") },
            { "camera": 0, "path": made.snap("cam0.png") },
        ]))
        .unwrap();
    let lines = made.lines(&reply);
    let cameras: Vec<usize> = lines.iter().map(|l| l.0).collect();
    assert_eq!(cameras, [0, 1, 2]);
    assert!(lines[2].1.is_empty());
    assert_eq!(pairs(&reply), [[0, 1]]);
}

#[test]
fn images_that_cannot_be_measured_are_refused() {
    let made = RingProject::new(Ring::EXACT, false);
    let one = |camera: usize, path: String| json!([{ "camera": camera, "path": path }]);
    let missing = made.object_snap(one(0, made.snap("none.png"))).unwrap_err();
    assert_eq!(missing.kind, ErrorKind::Io);

    let outside = made.root.parent().unwrap().join("elsewhere.png");
    image::GrayImage::new(360, 270).save(&outside).unwrap();
    let err = made.object_snap(one(0, slash(&outside))).unwrap_err();
    assert_eq!(err.kind, ErrorKind::ForbiddenPath);

    let err = made
        .object_snap(one(CAMERAS, made.snap("cam0.png")))
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert_eq!(err.field.as_deref(), Some("images[0].camera"));

    let twice = json!([
        { "camera": 0, "path": made.snap("cam0.png") },
        { "camera": 0, "path": made.snap("cam1.png") },
    ]);
    let err = made.object_snap(twice).unwrap_err();
    assert!(err.message.contains("two images"), "{err:?}");
}

/// The kit is what it says: a camera sees the ring's axis at its centre.
#[test]
fn the_rings_cameras_look_at_the_target() {
    for c in 0..CAMERAS {
        let seen = cam_se3_rig(c) * Point3::from(Vector3::z() * DISTANCE);
        assert!(seen.x.abs() < 1e-12 && seen.y.abs() < 1e-12 && seen.z > 0.2);
    }
}
