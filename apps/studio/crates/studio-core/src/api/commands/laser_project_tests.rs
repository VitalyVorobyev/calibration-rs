//! `draft_laser_project` on a synthetic two-camera rig: the detections are
//! in the project's cache (the board's corners projected by ideal cameras)
//! and the laser frames are drawn, so both stages run in a test.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use nalgebra::{Isometry3, Vector3};
use serde_json::{Value, json};
use vision_calibration::core::{BrownConrady5, FxFyCxCy, PinholeCamera, Pt2, make_pinhole_camera};
use vision_calibration::dataset::{
    CameraSource, DatasetSpec, ImagePattern, ProblemKind, TargetSpec,
};
use vision_calibration::detect::{
    CacheKey, CachedFeatures, ChessboardConfig, DetectionCache, DetectorConfig, Feature,
    FsDetectionCache,
};
use vision_calibration::synthetic::laser::{BoardExtent, laser_stripe_pixels};
use vision_calibration::synthetic::noise::UniformPixelNoise;
use vision_calibration::synthetic::{planar, poses};

use super::laser_images;
use super::test_support::{copy_dir, finish, slash};
use crate::api::{Api, ErrorKind, Setup, StudioError};
use crate::scope::RootScope;

const VIEWS: usize = 9;
const SIZE: (u32, u32) = (640, 480);
/// The board's columns, rows and spacing (metres).
const BOARD: (usize, usize, f64) = (8, 6, 0.03);
/// Each laser's apex in its camera's frame, metres.
const APEX: [f64; 3] = [0.0, 0.06, 0.0];
/// Where each laser's sheet crosses the optical axis, metres.
const CROSSING: f64 = 0.7;

/// A root `lib` holding the project `rig` beside a folder outside it.
struct Rig {
    _tmp: tempfile::TempDir,
    api: Api,
    root: PathBuf,
    project: PathBuf,
}

/// A laser frame: a horizontal line of light through `points`.
fn laser_frame(points: &[Pt2]) -> image::GrayImage {
    let mut points: Vec<(f64, f64)> = points.iter().map(|p| (p.x, p.y)).collect();
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    image::GrayImage::from_fn(SIZE.0, SIZE.1, |x, y| {
        let x = f64::from(x);
        let line = points.windows(2).find_map(|w| {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            (x0 <= x && x <= x1).then_some(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
        });
        let light = line.map_or(0.0, |line| {
            200.0 * (-0.5 * ((f64::from(y) - line) / 1.5).powi(2)).exp()
        });
        image::Luma([(10.0 + light).round() as u8])
    })
}

/// A calibrated rig project in the folder `rig` of a root `lib`.
struct Calibrated {
    _tmp: tempfile::TempDir,
    root: PathBuf,
}

/// The project most tests start from: calibrated once, then copied.
static CALIBRATED: LazyLock<Calibrated> = LazyLock::new(|| Calibrated::new(None));

impl Calibrated {
    /// Two cameras under `rig/data`, camera `i`'s target images
    /// `cam<i>/target_<view>.png` and laser frames `cam<i>/laser_<view>.png`,
    /// the target under `cover`; `run-001` calibrated from them.
    fn new(cover: Option<Value>) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let base = dunce::canonicalize(tmp.path()).unwrap();
        let root = base.join("lib");
        let project = root.join("rig");
        let data = project.join("data");
        let (nx, ny, spacing) = BOARD;
        let board = planar::grid_points(nx, ny, spacing);
        let camera: PinholeCamera = make_pinhole_camera(
            FxFyCxCy {
                fx: 800.0,
                fy: 800.0,
                cx: 320.0,
                cy: 240.0,
            },
            BrownConrady5::default(),
        );
        let normal = Vector3::new(0.0, CROSSING, APEX[1]).normalize();
        let distance = -normal.y * APEX[1];
        let cam_se3_rig = poses::rig_layout(2, 0.1, 0.1);
        let handeye = poses::make_iso((0.05, -0.03, 0.1), (0.02, -0.01, 0.05));
        let base_se3_target = handeye * Isometry3::translation(-0.06, -0.075, CROSSING);
        let detector =
            DetectorConfig::Chessboard(ChessboardConfig::new(ny as u32, nx as u32, spacing));
        let cache = FsDetectionCache::new(project.join(".detections"));
        let mut robot = String::new();
        for (view, station) in poses::robot_stations(VIEWS, 3).iter().enumerate() {
            let m = station.to_homogeneous().transpose();
            let row: Vec<String> = m.iter().map(|v| format!("{v:.12}")).collect();
            robot += &(row.join(" ") + "\n");
            let rig_se3_target = (station * handeye).inverse() * base_se3_target;
            for (cam, cam_se3_rig) in cam_se3_rig.iter().enumerate() {
                let folder = data.join(format!("cam{cam}"));
                std::fs::create_dir_all(&folder).unwrap();
                let pose = cam_se3_rig * rig_se3_target;
                let seen = planar::project_view_all(&camera, &pose, &board).unwrap();
                let mut image = image::GrayImage::new(SIZE.0, SIZE.1);
                image.put_pixel(view as u32, cam as u32, image::Luma([255]));
                let target = folder.join(format!("target_{view:02}.png"));
                image.save(&target).unwrap();
                let features = seen
                    .points_3d
                    .iter()
                    .zip(&seen.points_2d)
                    .map(|(p, q)| Feature::new([q.x, q.y], [p.x, p.y, p.z]))
                    .collect();
                let key =
                    CacheKey::for_detection(&std::fs::read(&target).unwrap(), &detector, None);
                cache.put(&key, &CachedFeatures::new(features)).unwrap();
                let line = laser_stripe_pixels(
                    &camera,
                    &pose,
                    &normal,
                    distance,
                    &BoardExtent::from_grid(nx, ny, spacing),
                    view,
                    &UniformPixelNoise::default(),
                );
                laser_frame(&line)
                    .save(folder.join(format!("laser_{view:02}.png")))
                    .unwrap();
            }
        }
        std::fs::write(data.join("poses.txt"), robot).unwrap();
        let cameras = [0, 1].map(|cam| {
            json!({
                "id": format!("cam{cam}"),
                "images": { "kind": "glob", "pattern": format!("cam{cam}/target_*.png") }
            })
        });
        let mut manifest = json!({
            "version": 1,
            "topology": "rig_handeye",
            "cameras": cameras,
            "target": { "kind": "chessboard", "rows": ny, "cols": nx, "square_size_m": spacing },
            "robot_poses": { "path": "poses.txt", "format": "rowmajor4x4" },
            "pose_pairing": { "kind": "by_index" },
            "pose_convention": {
                "transform": "t_base_tcp",
                "rotation_format": "matrix4x4_row_major",
                "translation_units": "m"
            }
        });
        if let Some(cover) = cover {
            manifest["target_cover"] = cover;
        }
        let spec = json!({
            "version": 2,
            "name": "Bench rig",
            "device": { "product": "scanner", "id": "SN-1" },
            "dataset": { "root": "data", "manifest": manifest },
            "exclude": { "images": [{ "camera": "cam1", "image": "cam1/target_08.png" }] }
        });
        let api = api_over(&root, &base);
        api.invoke(
            "create_project",
            json!({ "dir": slash(&project), "spec": spec }),
        )
        .unwrap();
        calibrate(&api, &project);
        Self { _tmp: tmp, root }
    }

    /// A copy of the project in a root of its own, with the API over it.
    fn copy(&self) -> Rig {
        let tmp = tempfile::tempdir().unwrap();
        let base = dunce::canonicalize(tmp.path()).unwrap();
        let root = base.join("lib");
        copy_dir(&self.root, &root);
        Rig {
            api: api_over(&root, &base),
            project: root.join("rig"),
            root,
            _tmp: tmp,
        }
    }
}

fn api_over(root: &Path, base: &Path) -> Api {
    Api::with_scope(
        RootScope::fixed([root.to_path_buf()]),
        Setup::for_tests(Some(base.join("cache"))),
    )
}

/// Calibrate `project`; the run.
fn calibrate(api: &Api, project: &Path) -> Value {
    let job = api
        .invoke("calibrate", json!({ "dir": slash(project) }))
        .unwrap();
    let state = finish(api, &job["id"]);
    assert_eq!(state["kind"], "done", "{state}");
    state["output"].clone()
}

impl Rig {
    fn new() -> Self {
        CALIBRATED.copy()
    }

    fn draft(&self) -> Result<Value, StudioError> {
        self.draft_of(&self.project, "run-001")
    }

    fn draft_of(&self, project: &Path, run: &str) -> Result<Value, StudioError> {
        self.api.invoke(
            "draft_laser_project",
            json!({ "dir": slash(project), "run": run }),
        )
    }
}

/// The draft's spec with the lasers' apexes filled in, and without the shape
/// of their sheets: this rig's few short lines determine a bend and not a
/// shape, which the library refuses.
fn with_apexes(draft: &Value) -> Value {
    let mut spec = draft["spec"].clone();
    spec["config"]["laser_apexes_cam"] = json!([APEX, APEX]);
    spec["config"]["optimize"]["estimate_shape"] = json!(false);
    spec
}

/// The file `relative` names against the draft's data folder.
fn on_disk(draft: &Value, relative: &Value) -> PathBuf {
    let root = Path::new(draft["data_root"].as_str().unwrap());
    dunce::canonicalize(root.join(relative.as_str().unwrap())).unwrap()
}

#[test]
fn a_rig_handeye_run_drafts_the_project_of_its_lasers_and_that_calibrates() {
    let rig = Rig::new();
    let draft = rig.draft().unwrap();

    let dir = rig.root.join("rig-lasers");
    assert_eq!(draft["dir"], slash(&dir));
    assert!(!dir.exists(), "a draft writes nothing");
    assert_eq!(draft["data_root"], slash(&rig.project.join("data")));
    assert_eq!(
        draft["cameras"],
        json!([
            { "id": "cam0", "target_frames": VIEWS, "laser_frames": VIEWS },
            { "id": "cam1", "target_frames": VIEWS, "laser_frames": VIEWS },
        ])
    );
    assert!(draft.get("laser_scatter").is_none(), "{draft}");
    assert!(draft.get("refused").is_none(), "{draft}");

    let spec = &draft["spec"];
    assert_eq!(spec["name"], "Bench rig lasers");
    assert_eq!(
        spec["device"],
        json!({ "product": "scanner", "id": "SN-1" })
    );
    assert_eq!(spec["dataset"]["root"], "../rig/data");
    assert_eq!(spec["exclude"]["images"][0]["image"], "cam1/target_08.png");
    assert_eq!(
        spec["config"]["optimize"],
        json!({
            "laser_residual_type": "line_dist_normalized",
            "estimate_bend": true,
            "estimate_shape": true,
            "laser_loss": { "kind": "arctan", "scale": 0.09 }
        })
    );
    assert_eq!(spec["quality"]["laser_crossing_warn_m"], 1e-4);
    assert_eq!(spec["quality"]["laser_crossing_fail_m"], 2e-4);
    let manifest = &spec["dataset"]["manifest"];
    assert_eq!(manifest["topology"], "rig_laserline_device");
    assert_eq!(manifest["laser"]["target_margin_m"], 0.003);
    assert_eq!(
        manifest["cameras"][1]["laser_images"],
        json!({ "kind": "glob", "pattern": "cam1/laser_*.png" })
    );
    assert_eq!(
        manifest["upstream_calibration"],
        "../runs/run-001/export.json"
    );
    assert_eq!(
        on_disk(&draft, &manifest["upstream_calibration"]),
        rig.project.join("runs/run-001/export.json")
    );

    // Without the apexes the library refuses the bend; with them it finds
    // nothing wrong with the manifest or the configuration.
    let created = rig
        .api
        .invoke(
            "create_project",
            json!({ "dir": draft["dir"], "spec": spec }),
        )
        .unwrap();
    assert_eq!(created["config"]["kind"], "invalid", "{created}");
    let saved = rig
        .api
        .invoke(
            "save_project",
            json!({
                "dir": draft["dir"],
                "revision": created["revision"],
                "spec": with_apexes(&draft)
            }),
        )
        .unwrap();
    assert_eq!(saved["config"]["kind"], "ok", "{saved}");
    let views = rig
        .api
        .invoke("project_views", json!({ "dir": draft["dir"] }))
        .unwrap();
    assert_eq!(views["messages"], json!([]));
    assert_eq!(views["laser_frames"], json!({ "unpaired": [] }));

    // The next draft does not name a folder that is taken.
    assert_eq!(
        rig.draft().unwrap()["dir"],
        slash(&rig.root.join("rig-lasers-2"))
    );

    // And it calibrates to the lasers' planes, from the target detections it
    // took over from the first project: its images show no target.
    let run = calibrate(&rig.api, &dir);
    let export = rig
        .api
        .invoke(
            "run_export",
            json!({ "run": { "dir": draft["dir"], "id": run["id"] } }),
        )
        .unwrap();
    for plane in export["export"]["laser_planes_cam"].as_array().unwrap() {
        let n: Vec<f64> = serde_json::from_value(plane["normal"].clone()).unwrap();
        let d = plane["distance"].as_f64().unwrap();
        let crossing = -d / n[2];
        assert!((crossing - CROSSING).abs() < 1e-3, "{plane}");
    }

    // Its snaps are held to the limits it ran with, whatever the project
    // says since, and its own laser frames are images it measures.
    let mut changed = with_apexes(&draft);
    changed["quality"]["laser_crossing_warn_m"] = json!(1.5e-4);
    let save = json!({
        "dir": draft["dir"], "revision": saved["revision"], "spec": changed,
    });
    rig.api.invoke("save_project", save).unwrap();
    let run = json!({ "dir": draft["dir"], "id": run["id"] });
    let snap = rig
        .api
        .invoke("laser_snap", json!({ "run": run, "view": 0 }))
        .unwrap();
    assert_eq!(snap["limits"]["warn_m"], 1e-4);
    assert_eq!(snap["limits"]["fail_m"], 2e-4);
    let images: Value = (0..2)
        .map(|c| {
            let path = rig.project.join(format!("data/cam{c}/laser_00.png"));
            json!({ "camera": c, "path": slash(&path) })
        })
        .collect();
    let object = rig
        .api
        .invoke("object_snap", json!({ "run": run, "images": images }))
        .unwrap();
    for lines in [&snap["lines"], &object["lines"]] {
        assert_eq!(lines.as_array().unwrap().len(), 2);
        for line in lines.as_array().unwrap() {
            assert!(line["points"].as_u64().unwrap() > 50, "{line}");
        }
    }
}

#[test]
fn a_camera_without_laser_frames_is_left_for_the_user() {
    let rig = Rig::new();
    let data = rig.project.join("data");
    let remove = |cam: &str| {
        for view in 0..VIEWS {
            std::fs::remove_file(data.join(format!("{cam}/laser_{view:02}.png"))).unwrap();
        }
    };
    remove("cam1");
    let draft = rig.draft().unwrap();
    assert_eq!(draft["cameras"][0]["laser_frames"], VIEWS);
    assert_eq!(
        draft["cameras"][1],
        json!({ "id": "cam1", "target_frames": VIEWS, "laser_frames": 0 })
    );
    let cameras = &draft["spec"]["dataset"]["manifest"]["cameras"];
    assert!(cameras[0]["laser_images"].is_object());
    assert!(cameras[1].get("laser_images").is_none(), "{cameras}");

    // One laser folder beside both cameras' does not say whose frames it
    // holds; a folder in each camera's does.
    let fill = |folder: &str, views: usize| {
        std::fs::create_dir_all(data.join(folder)).unwrap();
        for view in 0..views {
            std::fs::write(data.join(format!("{folder}/target_{view:02}.png")), b"").unwrap();
        }
    };
    remove("cam0");
    fill("laser", VIEWS);
    let draft = rig.draft().unwrap();
    assert_eq!(draft["cameras"][0]["laser_frames"], 0, "{draft}");
    assert_eq!(draft["cameras"][1]["laser_frames"], 0, "{draft}");
    fill("cam0/laser", VIEWS);
    fill("cam1/laser", 5);
    let draft = rig.draft().unwrap();
    assert_eq!(draft["cameras"][0]["laser_frames"], VIEWS);
    assert_eq!(draft["cameras"][1]["laser_frames"], 5);
    assert_eq!(
        draft["spec"]["dataset"]["manifest"]["cameras"][1]["laser_images"]["pattern"],
        "cam1/laser/target_*.png"
    );
}

#[test]
fn a_list_of_target_images_finds_the_laser_frames_that_exist() {
    let rig = Rig::new();
    let data = rig.project.join("data");
    std::fs::remove_file(data.join("cam1/laser_03.png")).unwrap();
    let images = |cam: usize| ImagePattern::List {
        paths: (0..VIEWS)
            .map(|view| format!("cam{cam}/target_{view:02}.png").into())
            .collect(),
    };
    let dataset = DatasetSpec::new(
        vec![
            CameraSource::new("cam0", images(0)),
            CameraSource::new("cam1", images(1)),
        ],
        TargetSpec::chessboard(6, 8, 0.03),
        ProblemKind::RigHandeye,
    );
    let found = laser_images::find(rig.api.ctx(), &dataset, &data).unwrap();
    assert_eq!(found[0].laser.as_ref().unwrap().1, VIEWS);
    let (source, frames) = found[1].laser.as_ref().unwrap();
    assert_eq!(*frames, VIEWS - 1);
    let ImagePattern::List { paths } = source else {
        panic!("{source:?}");
    };
    assert_eq!(paths[3], Path::new("cam1/laser_04.png"));
}

#[test]
fn another_cameras_target_images_are_not_laser_frames() {
    let rig = Rig::new();
    let data = rig.project.join("data");
    let glob = |pattern: &str| ImagePattern::Glob {
        pattern: pattern.into(),
    };
    // The second camera is called what the first one's laser would be.
    let dataset = DatasetSpec::new(
        vec![
            CameraSource::new("front", glob("cam0/target_*.png")),
            CameraSource::new("back", glob("cam0/laser_*.png")),
        ],
        TargetSpec::chessboard(6, 8, 0.03),
        ProblemKind::RigHandeye,
    );
    let found = laser_images::find(rig.api.ctx(), &dataset, &data).unwrap();
    assert_eq!(found[1].target_frames, VIEWS);
    assert!(found[0].laser.is_none(), "{:?}", found[0].laser);
}

#[test]
fn a_draft_describes_the_run_not_what_the_project_became_since() {
    let rig = Rig::new();
    let dir = slash(&rig.project);
    let opened = rig
        .api
        .invoke("open_project", json!({ "dir": dir }))
        .unwrap();
    let mut edited = opened["spec"].clone();
    edited["dataset"]["manifest"]["target"]["square_size_m"] = json!(0.05);
    edited["exclude"] = json!({});
    rig.api
        .invoke(
            "save_project",
            json!({ "dir": dir, "revision": opened["revision"], "spec": edited }),
        )
        .unwrap();
    let spec = &rig.draft().unwrap()["spec"];
    assert_eq!(spec["dataset"]["manifest"]["target"]["square_size_m"], 0.03);
    assert_eq!(spec["exclude"]["images"][0]["camera"], "cam1");
}

#[test]
fn a_cover_comes_from_the_run_and_must_say_where_the_line_scatters() {
    let stated = Calibrated::new(Some(json!({
        "thickness": { "kind": "stated", "thickness_m": 0.0015 },
        "laser_scatter": "pattern"
    })))
    .copy();
    let draft = stated.draft().unwrap();
    assert_eq!(draft["laser_scatter"], "pattern");
    assert!(draft.get("refused").is_none(), "{draft}");
    // The second stage takes the cover from the run and refuses its own.
    let manifest = &draft["spec"]["dataset"]["manifest"];
    assert!(manifest.get("target_cover").is_none(), "{manifest}");
    let views = |spec: Value| {
        stated
            .api
            .invoke(
                "project_views",
                json!({ "dir": draft["data_root"], "spec": spec }),
            )
            .unwrap()
    };
    let mut spec = with_apexes(&draft);
    spec["dataset"]["root"] = json!(".");
    assert_eq!(views(spec)["messages"], json!([]));

    // The export of a run whose cover did not say.
    let file = stated.project.join("runs/run-001/export.json");
    let mut export: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    let said = export.as_object_mut().unwrap().remove("laser_scatter");
    assert_eq!(said, Some(json!("pattern")));
    std::fs::write(&file, export.to_string()).unwrap();
    let draft = stated.draft().unwrap();
    assert!(draft.get("laser_scatter").is_none(), "{draft}");
    let refused = draft["refused"].as_str().unwrap();
    assert!(refused.contains("laser_scatter"), "{refused}");
    assert!(refused.contains("cover_top"), "{refused}");
}

#[test]
fn only_a_rig_handeye_run_of_the_project_with_its_export_drafts() {
    let rig = Rig::new();
    let err = rig.draft_of(&rig.project, "run-009").unwrap_err();
    assert_eq!(err.kind, ErrorKind::RunNotFound);

    // An export calibrated elsewhere has no record of what it was made from.
    let dir = slash(&rig.project);
    let export = rig.project.join("runs/run-001/export.json");
    rig.api
        .invoke(
            "import_export",
            json!({ "dir": dir, "export": slash(&export) }),
        )
        .unwrap();
    let err = rig.draft_of(&rig.project, "run-002").unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert_eq!(err.field.as_deref(), Some("run"));
    assert!(err.message.contains("not calibrated in this project"));

    // Another workflow's run.
    let stereo = rig.root.join("rig-demo");
    copy_dir(&super::test_support::fixture("rig-demo"), &stereo);
    let err = rig.draft_of(&stereo, "run-001").unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("not a rig hand-eye"), "{err:?}");

    std::fs::remove_file(&export).unwrap();
    let err = rig.draft().unwrap_err();
    assert_eq!(err.kind, ErrorKind::Io);
    assert!(err.path.unwrap().ends_with("run-001/export.json"));
}

#[test]
fn a_draft_reads_and_names_only_what_lies_inside_the_roots() {
    let rig = Rig::new();
    let outside = rig.root.parent().unwrap().join("elsewhere");
    copy_dir(&rig.project, &outside);
    let err = rig.draft_of(&outside, "run-001").unwrap_err();
    assert_eq!(err.kind, ErrorKind::ForbiddenPath);

    // Served alone, the project has no folder beside it to offer.
    let alone = Api::with_scope(
        RootScope::fixed([rig.project.clone()]),
        Setup::for_tests(Some(rig.root.join("cache"))),
    );
    let draft = alone
        .invoke(
            "draft_laser_project",
            json!({ "dir": slash(&rig.project), "run": "run-001" }),
        )
        .unwrap();
    assert_eq!(draft["dir"], slash(&rig.project.join("rig-lasers")));

    // Laser frames that a link leads out of the roots are not offered.
    #[cfg(unix)]
    {
        let data = rig.project.join("data");
        for view in 0..VIEWS {
            let frame = data.join(format!("cam0/laser_{view:02}.png"));
            let moved = outside.join(format!("{view}.png"));
            std::fs::rename(&frame, &moved).unwrap();
            std::os::unix::fs::symlink(&moved, &frame).unwrap();
        }
        let draft = rig.draft().unwrap();
        assert_eq!(draft["cameras"][0]["laser_frames"], 0, "{draft}");
        assert_eq!(draft["cameras"][1]["laser_frames"], VIEWS);
    }
}
