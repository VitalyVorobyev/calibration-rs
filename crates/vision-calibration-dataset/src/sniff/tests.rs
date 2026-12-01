use super::*;
use crate::spec::{ImagePattern, PoseColumnMap, PosePairing};
use std::sync::atomic::{AtomicU32, Ordering};

/// Minimal self-cleaning temp directory (avoids a `tempfile` dep).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("vc_sniff_{}_{}_{}", std::process::id(), tag, n));
        std::fs::create_dir_all(&path).unwrap();
        TempDir { path }
    }

    fn touch(&self, rel: &str) {
        let p = self.path.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"").unwrap();
    }

    fn write(&self, rel: &str, contents: &str) {
        let p = self.path.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, contents).unwrap();
    }

    fn write_bytes(&self, rel: &str, bytes: &[u8]) {
        let p = self.path.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, bytes).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn cam_glob<'a>(spec: &'a DatasetSpec, id: &str) -> &'a str {
    let cam = spec.cameras.iter().find(|c| c.id == id).unwrap();
    match &cam.images {
        ImagePattern::Glob { pattern } => pattern.as_str(),
        ImagePattern::List { .. } => panic!("expected glob"),
    }
}

#[test]
fn single_camera_with_counted_poses() {
    let dir = TempDir::new("counted");
    for i in 0..2 {
        dir.touch(&format!("image{i}.png"));
    }
    let matrix = "1 0 0 1.2\n0 1 0 -0.8\n0 0 1 0.5\n0 0 0 1\n\n";
    dir.write("robot_poses.txt", &format!("2\n{}", matrix.repeat(2)));

    let spec = sniff_folder(&dir.path).unwrap();

    let poses = spec.robot_poses.as_ref().expect("poses detected");
    assert_eq!(poses.format, RobotPoseFormat::Counted4x4);
    assert!(matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));
    let conv = spec.pose_convention.as_ref().unwrap();
    assert_eq!(conv.rotation_format, RotationFormat::Matrix4x4RowMajor);
}

#[test]
fn counted4x4_count_requires_exact_matrix_values() {
    assert_eq!(counted4x4_count(&format!("1 {}", "0 ".repeat(16))), Some(1));
    assert_eq!(counted4x4_count(&format!("2 {}", "0 ".repeat(16))), None);
    assert_eq!(counted4x4_count("0"), None);
    assert_eq!(counted4x4_count("x 1 2"), None);
}

#[test]
fn single_camera_with_rowmajor_poses() {
    let dir = TempDir::new("kuka");
    for i in 1..=3 {
        dir.touch(&format!("{i:02}.png"));
    }
    let row = "1 0 0 1.2\t0 1 0 -0.8\t0 0 1 0.5\t0 0 0 1\n";
    dir.write("RobotPosesVec.txt", &row.repeat(3));

    let spec = sniff_folder(&dir.path).unwrap();

    assert_eq!(spec.cameras.len(), 1);
    assert_eq!(spec.cameras[0].id, "cam0");
    assert_eq!(cam_glob(&spec, "cam0"), "*.png");
    assert_eq!(spec.topology, ProblemKind::SingleCamHandeye);
    assert!(matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));

    let poses = spec.robot_poses.as_ref().expect("poses detected");
    assert_eq!(poses.format, RobotPoseFormat::Rowmajor4x4);
    assert_eq!(poses.path, PathBuf::from("RobotPosesVec.txt"));

    let conv = spec.pose_convention.as_ref().unwrap();
    assert_eq!(conv.rotation_format, RotationFormat::Matrix4x4RowMajor);

    // ProblemKind is unambiguous (1 cam + poses); geometry + convention
    // direction/units are not.
    assert!(!spec.unresolved.contains(&"topology".to_string()));
    assert!(spec.unresolved.contains(&"target".to_string()));
    assert!(
        spec.unresolved
            .contains(&"pose_convention.transform".to_string())
    );
    assert!(
        spec.unresolved
            .contains(&"pose_convention.translation_units".to_string())
    );
}

#[test]
fn two_cameras_no_poses_flags_topology() {
    let dir = TempDir::new("stereo");
    for i in 1..=4 {
        dir.touch(&format!("imgs/leftcamera/Im_L_{i}.png"));
        dir.touch(&format!("imgs/rightcamera/Im_R_{i}.png"));
    }
    // Decoy files that must NOT be read as poses.
    dir.write("viewer_export.json", "{}");
    dir.write("dataset_rig.toml", "version = 1\n");

    let spec = sniff_folder(&dir.path).unwrap();

    assert_eq!(spec.cameras.len(), 2);
    let ids: Vec<&str> = spec.cameras.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec!["leftcamera", "rightcamera"]);
    assert_eq!(cam_glob(&spec, "leftcamera"), "imgs/leftcamera/*.png");
    assert_eq!(cam_glob(&spec, "rightcamera"), "imgs/rightcamera/*.png");

    assert_eq!(spec.topology, ProblemKind::RigExtrinsics);
    assert!(spec.robot_poses.is_none());
    assert!(matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert!(spec.unresolved.contains(&"topology".to_string()));
    assert!(spec.unresolved.contains(&"target".to_string()));
}

#[test]
fn single_camera_no_poses_is_planar_intrinsics() {
    let dir = TempDir::new("planar");
    for i in 0..5 {
        dir.touch(&format!("frame_{i}.jpg"));
    }
    let spec = sniff_folder(&dir.path).unwrap();

    assert_eq!(spec.cameras.len(), 1);
    assert_eq!(cam_glob(&spec, "cam0"), "*.jpg");
    assert_eq!(spec.topology, ProblemKind::PlanarIntrinsics);
    // The sensor (straight or tilted) is a config choice, so the
    // topology itself is settled.
    assert!(!spec.unresolved.contains(&"topology".to_string()));
    // No pose pairing is relevant for single-cam intrinsics.
    assert!(spec.pose_pairing.is_none());
}

#[test]
fn mixed_extension_counts_by_dominant_glob() {
    // camA mixes 3 PNG + 1 stray JPG; the glob is `*.png` so the pairing
    // count must be 3 (PNG only), matching camB's 3 — otherwise the count
    // would be 4 and pairing would (wrongly) be flagged inconsistent.
    let dir = TempDir::new("mixedext");
    for i in 0..3 {
        dir.touch(&format!("a/{i}.png"));
    }
    dir.touch("a/stray.jpg");
    for i in 0..3 {
        dir.touch(&format!("b/{i}.png"));
    }

    let spec = sniff_folder(&dir.path).unwrap();
    assert_eq!(cam_glob(&spec, "a"), "a/*.png");
    assert!(matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert!(!spec.unresolved.contains(&"pose_pairing".to_string()));
}

#[test]
fn binary_pose_sidecar_is_skipped() {
    // A non-UTF-8 sidecar whose name contains "pose" sorts before the real
    // pose file; it must be skipped, not abort the whole sniff.
    let dir = TempDir::new("binpose");
    dir.touch("img.png");
    dir.write_bytes("camera_pose.npy", &[0x93, b'N', 0xff, 0xfe, 0x00, 0x01]);
    let row = "1 0 0 0.5\t0 1 0 0\t0 0 1 0\t0 0 0 1\n";
    dir.write("robot_poses.txt", row);

    let spec = sniff_folder(&dir.path).unwrap();
    let poses = spec.robot_poses.as_ref().expect("real pose file used");
    assert_eq!(poses.path, PathBuf::from("robot_poses.txt"));
    assert_eq!(poses.format, RobotPoseFormat::Rowmajor4x4);
}

#[test]
fn empty_folder_errors() {
    let dir = TempDir::new("empty");
    assert!(matches!(
        sniff_folder(&dir.path),
        Err(SniffError::NoCameras(_))
    ));
}

#[test]
fn missing_folder_errors() {
    let missing = std::env::temp_dir().join("vc_sniff_does_not_exist_xyz");
    assert!(matches!(
        sniff_folder(&missing),
        Err(SniffError::NotADirectory(_))
    ));
}

#[test]
fn sniffed_spec_serializes_and_round_trips() {
    let dir = TempDir::new("roundtrip");
    dir.touch("a.png");
    let spec = sniff_folder(&dir.path).unwrap();
    let json = serde_json::to_value(&spec).unwrap();
    // `_unresolved` is the serialized name of `unresolved`.
    assert!(json.get("_unresolved").is_some());
    let back: DatasetSpec = serde_json::from_value(json).unwrap();
    assert_eq!(back.cameras.len(), 1);
}

// ── Acceptance against committed fixtures ───────────────────────────────
//
// Skipped when the fixture's images aren't present: `data/kuka_1` ships
// its 30 PNGs, but `data/stereo` only commits its `.toml` sidecars (the
// image tree is gitignored), so its sniff yields `NoCameras` in CI.

/// The fixture's `DatasetSpec`, or `None` when its directory or images
/// aren't present in this checkout.
fn sniff_repo_data(rel: &str) -> Option<DatasetSpec> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data")
        .join(rel);
    if !root.is_dir() {
        return None;
    }
    match sniff_folder(&root) {
        Ok(spec) => Some(spec),
        Err(SniffError::NoCameras(_)) => None, // images not committed (CI)
        Err(e) => panic!("unexpected sniff error for {rel}: {e}"),
    }
}

#[test]
fn acceptance_kuka_1() {
    let Some(spec) = sniff_repo_data("kuka_1") else {
        return;
    };
    assert_eq!(spec.cameras.len(), 1);
    assert_eq!(cam_glob(&spec, "cam0"), "*.png");
    assert_eq!(spec.topology, ProblemKind::SingleCamHandeye);
    let poses = spec.robot_poses.as_ref().unwrap();
    assert_eq!(poses.format, RobotPoseFormat::Rowmajor4x4);
    assert_eq!(poses.path, PathBuf::from("RobotPosesVec.txt"));
    assert!(spec.unresolved.contains(&"target".to_string()));
}

#[test]
fn acceptance_stereo() {
    let Some(spec) = sniff_repo_data("stereo") else {
        return;
    };
    assert_eq!(spec.cameras.len(), 2);
    assert_eq!(cam_glob(&spec, "leftcamera"), "imgs/leftcamera/*.png");
    assert_eq!(cam_glob(&spec, "rightcamera"), "imgs/rightcamera/*.png");
    assert_eq!(spec.topology, ProblemKind::RigExtrinsics);
    assert!(spec.robot_poses.is_none());
    assert!(spec.unresolved.contains(&"topology".to_string()));
}

#[test]
fn json_poses_uppercase_extensions_and_counted_overflow() {
    let dir = TempDir::new("jsoncase");
    dir.touch("01.PNG");
    dir.touch("02.png");
    dir.write(
        "robot_poses.json",
        "[\n  {\"x\": 0, \"y\": 0, \"z\": 0},\n  {\"x\": 1, \"y\": 0, \"z\": 0}\n]\n",
    );

    let spec = sniff_folder(&dir.path).unwrap();
    assert_eq!(cam_glob(&spec, "cam0"), "*.[pP][nN][gG]");
    assert!(matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));

    let upper_dir = TempDir::new("upper");
    upper_dir.touch("01.PNG");
    let upper_spec = sniff_folder(&upper_dir.path).unwrap();
    assert_eq!(cam_glob(&upper_spec, "cam0"), "*.PNG");

    assert_eq!(counted4x4_count(&format!("{} 1", usize::MAX)), None);
}

// ── Layout rules ────────────────────────────────────────────────────────────

fn report(dir: &TempDir) -> SniffReport {
    sniff_folder_report(&dir.path).unwrap()
}

fn ids(spec: &DatasetSpec) -> Vec<&str> {
    spec.cameras.iter().map(|c| c.id.as_str()).collect()
}

fn token_regex(spec: &DatasetSpec) -> &str {
    match &spec.pose_pairing {
        Some(PosePairing::SharedFilenameToken { regex, group }) => {
            assert_eq!(group, "view");
            regex
        }
        other => panic!("expected token pairing, got {other:?}"),
    }
}

fn rowmajor_poses(dir: &TempDir, n: usize) {
    let row = "1 0 0 0\t0 1 0 0\t0 0 1 0\t0 0 0 1\n";
    dir.write("robot_poses.txt", &row.repeat(n));
}

#[test]
fn per_capture_folders_hold_one_file_per_camera() {
    // A folder per capture, one image per camera in each.
    let dir = TempDir::new("percapture");
    for view in 1..=8 {
        for cam in 0..3 {
            dir.touch(&format!("captures/{view:06}/cam{cam}.png"));
        }
    }
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(ids(&r.spec), ["cam0", "cam1", "cam2"]);
    assert_eq!(cam_glob(&r.spec, "cam1"), "captures/*/cam1.png");
    // The view token is a folder name over a complete grid: by index.
    assert!(matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert!(!r.spec.unresolved.contains(&"cameras".to_string()));
}

#[test]
fn flat_files_with_a_camera_prefix_pair_by_their_time_token() {
    let dir = TempDir::new("prefix");
    for view in 0..10 {
        for cam in 1..=2 {
            // Over two days: a date and a time field.
            let day = 1 + view / 5;
            dir.touch(&format!("Cam{cam}_202501{day:02}_1200{view:02}.png"));
        }
    }
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(ids(&r.spec), ["Cam1", "Cam2"]);
    assert_eq!(cam_glob(&r.spec, "Cam2"), "Cam2_*_*.png");
    // A date and a time: a composite token, paired by the file names.
    assert_eq!(
        token_regex(&r.spec),
        r"^(?:.*[^0-9])?(?P<view>[0-9]+_[0-9]+)\.png$"
    );
}

#[test]
fn a_camera_suffix_stays_outside_the_token() {
    let dir = TempDir::new("suffix");
    for view in 0..6 {
        for cam in 0..2 {
            dir.touch(&format!("{view:04}_x{view:04}_cam{cam}.png"));
        }
    }
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(ids(&r.spec), ["cam0", "cam1"]);
    // The two copies of the view number are one axis; complete grid, one
    // axis: by index.
    assert!(matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)));
}

#[test]
fn a_second_stream_in_a_camera_folder_is_never_assigned_silently() {
    let dir = TempDir::new("laser");
    for view in 0..5 {
        dir.touch(&format!("cam0/target_{view}.png"));
        dir.touch(&format!("cam0/laser_{view}.png"));
    }
    let r = report(&dir);
    // The draft: one camera with laser frames (the name orders it first).
    assert_eq!(ids(&r.spec), ["cam0"]);
    assert_eq!(cam_glob(&r.spec, "cam0"), "cam0/target_*.png");
    match &r.spec.cameras[0].laser_images {
        Some(ImagePattern::Glob { pattern }) => assert_eq!(pattern, "cam0/laser_*.png"),
        other => panic!("laser frames expected, got {other:?}"),
    }
    assert_eq!(r.spec.topology, ProblemKind::LaserlineDevice);
    assert!(matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert!(r.spec.unresolved.contains(&"cameras".to_string()));
    // The other readings: two cameras, and the streams the other way round.
    assert_eq!(r.alternatives.len(), 2);
    assert_eq!(r.alternatives[0].spec.cameras.len(), 2);
    assert!(r.alternatives[0].summary.starts_with("2 cameras"));
    assert!(
        r.alternatives
            .iter()
            .all(|a| a.spec.unresolved.contains(&"cameras".to_string()))
    );
}

#[test]
fn a_name_only_orders_the_readings() {
    // The same layout with neutral names: the two-camera reading first.
    let dir = TempDir::new("neutral");
    for view in 0..5 {
        dir.touch(&format!("cam0/a_{view}.png"));
        dir.touch(&format!("cam0/b_{view}.png"));
    }
    let r = report(&dir);
    assert_eq!(r.spec.cameras.len(), 2);
    assert!(r.spec.unresolved.contains(&"cameras".to_string()));
    assert_eq!(r.alternatives.len(), 2);
    assert!(r.alternatives.iter().all(|a| a.spec.cameras.len() == 1));
}

#[test]
fn cameras_missing_different_views_are_not_paired_by_index() {
    // Two cameras, five views each but missing a different one: equal
    // counts, so pairing the i-th images would pair the wrong views.
    let dir = TempDir::new("gaps");
    for view in [0, 1, 3, 4] {
        dir.touch(&format!("left/Im_L_{view}.png"));
    }
    for view in [0, 1, 2, 4] {
        dir.touch(&format!("right/Im_R_{view}.png"));
    }
    let spec = sniff_folder(&dir.path).unwrap();
    assert_eq!(ids(&spec), ["left", "right"]);
    assert!(!matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert_eq!(token_regex(&spec), r"^(?:.*[^0-9])?(?P<view>[0-9]+)\.png$");
}

#[test]
fn an_incomplete_grid_with_an_idless_pose_file_leaves_pairing_open() {
    let dir = TempDir::new("gapposes");
    for view in [0, 1, 3, 4, 5] {
        dir.touch(&format!("left/{view}.png"));
    }
    for view in [0, 1, 2, 4, 5] {
        dir.touch(&format!("right/{view}.png"));
    }
    rowmajor_poses(&dir, 6);
    let r = report(&dir);
    assert!(r.spec.pose_pairing.is_none());
    assert!(r.spec.unresolved.contains(&"pose_pairing".to_string()));
    assert!(
        r.notes
            .iter()
            .any(|n| n.starts_with("pose_pairing:") && n.contains("no id column")),
        "{:?}",
        r.notes
    );
}

#[test]
fn a_token_in_a_folder_name_pairs_by_index_only_over_a_complete_grid() {
    let dir = TempDir::new("dirtoken");
    for view in 1..=6 {
        for cam in 0..3 {
            if (view, cam) != (2, 1) {
                dir.touch(&format!("captures/{view:03}/cam{cam}.png"));
            }
        }
    }
    let r = report(&dir);
    assert_eq!(r.spec.cameras.len(), 3);
    assert!(r.spec.pose_pairing.is_none());
    assert!(r.spec.unresolved.contains(&"pose_pairing".to_string()));
    assert!(
        r.notes.iter().any(|n| n.contains("folder name")),
        "{:?}",
        r.notes
    );
}

#[test]
fn a_square_grid_reports_both_readings() {
    let dir = TempDir::new("square");
    for view in 0..6 {
        for cam in 0..6 {
            dir.touch(&format!("Cam{cam}_{view}.png"));
        }
    }
    let r = report(&dir);
    assert_eq!(r.spec.cameras.len(), 6);
    assert_eq!(r.alternatives.len(), 1);
    assert!(r.spec.unresolved.contains(&"cameras".to_string()));
}

#[test]
fn the_pose_count_rules_out_a_transposed_grid() {
    // 6 cameras x 8 views: the transposed 8 x 6 fits the names too.
    let dir = TempDir::new("veto");
    for view in 0..8 {
        for cam in 0..6 {
            dir.touch(&format!("cam{cam}/{view:03}.png"));
        }
    }
    let ambiguous = report(&dir);
    assert_eq!(ambiguous.spec.cameras.len(), 6);
    assert_eq!(ambiguous.alternatives.len(), 1);
    assert_eq!(ambiguous.alternatives[0].spec.cameras.len(), 8);

    rowmajor_poses(&dir, 8);
    let r = report(&dir);
    assert!(r.alternatives.is_empty());
    assert_eq!(r.spec.cameras.len(), 6);
    assert!(!r.spec.unresolved.contains(&"cameras".to_string()));
    assert!(matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert!(
        r.notes.iter().any(|n| n.contains("rule out one reading")),
        "{:?}",
        r.notes
    );
}

#[test]
fn a_partial_grid_in_file_names_offers_the_single_camera_reading() {
    // Two cameras by a file-name prefix, each missing a view.
    let dir = TempDir::new("partial");
    for view in 0..6 {
        for cam in 0..2 {
            if (view, cam) != (2, 0) && (view, cam) != (4, 1) {
                dir.touch(&format!("Cam{cam}_{view}.png"));
            }
        }
    }
    let r = report(&dir);
    assert_eq!(r.spec.cameras.len(), 2);
    assert!(r.alternatives.iter().any(|a| a.spec.cameras.len() == 1));
    // With poses, only the two-camera reading has six views.
    rowmajor_poses(&dir, 6);
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(r.spec.cameras.len(), 2);
}

#[test]
fn cameras_that_stamp_their_own_times_are_never_paired_by_order_alone() {
    // Two cameras by a file-name prefix, each stamping its own time: no
    // view token is shared. Structurally this is also one camera whose
    // names carry a field with two values, so both readings are offered.
    let dir = TempDir::new("ownstamps");
    for view in 0..5 {
        dir.touch(&format!("Cam1_{}.png", 1000 + 10 * view));
        dir.touch(&format!("Cam2_{}.png", 1003 + 10 * view));
    }
    let r = report(&dir);
    assert!(r.spec.unresolved.contains(&"cameras".to_string()));
    let counts: Vec<usize> = std::iter::once(&r.spec)
        .chain(r.alternatives.iter().map(|a| &a.spec))
        .map(|s| s.cameras.len())
        .collect();
    assert_eq!(counts, [1, 2]);

    // Five poses: only the two-camera reading has five images a camera.
    // Its pairing stays open: nothing but the order would pair the images.
    rowmajor_poses(&dir, 5);
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(ids(&r.spec), ["Cam1", "Cam2"]);
    assert!(r.spec.pose_pairing.is_none());
    assert!(r.spec.unresolved.contains(&"pose_pairing".to_string()));
    assert!(r.notes.iter().any(|n| n.contains("share no view token")));
}

#[test]
fn another_tools_sidecar_is_not_an_image_or_a_pose_file() {
    // A capture tool's own `dataset.json` beside the images: not an image,
    // not a pose file (a JSON object, not an array of poses), no reading
    // changes.
    let dir = TempDir::new("sidecar");
    for view in 0..4 {
        dir.touch(&format!("cam0/{view}.png"));
        dir.touch(&format!("cam1/{view}.png"));
    }
    let bare = report(&dir);
    dir.write(
        "dataset.json",
        r#"{ "schema": "another tool", "frames": [{"image": "cam0/0.png"}] }"#,
    );
    let r = report(&dir);
    assert_eq!(
        serde_json::to_value(&r).unwrap(),
        serde_json::to_value(&bare).unwrap()
    );
    assert_eq!(cam_glob(&r.spec, "cam0"), "cam0/*.png");
    assert!(r.spec.robot_poses.is_none());
}

#[test]
fn an_image_outside_every_stream_is_left_out_with_a_note() {
    let dir = TempDir::new("stray");
    for view in 0..4 {
        dir.touch(&format!("img_{view}.png"));
    }
    dir.touch("overview.png");
    let r = report(&dir);
    assert_eq!(cam_glob(&r.spec, "cam0"), "img_*.png");
    assert!(r.notes.iter().any(|n| n.contains("overview.png")));
}

#[test]
fn a_glob_that_would_catch_another_stream_is_narrowed() {
    // `cam0/*.png` would take both streams; the token stream gets
    // `cam0/[0-9]*.png`, which no `x_` name matches.
    let dir = TempDir::new("narrow");
    for view in 0..4 {
        dir.touch(&format!("cam0/{view}.png"));
        dir.touch(&format!("cam0/x_{view}.png"));
    }
    let r = report(&dir);
    let globs: Vec<String> = std::iter::once(&r.spec)
        .chain(r.alternatives.iter().map(|a| &a.spec))
        .flat_map(|s| s.cameras.iter())
        .filter_map(|c| match &c.images {
            ImagePattern::Glob { pattern } => Some(pattern.clone()),
            _ => None,
        })
        .collect();
    assert!(globs.contains(&"cam0/[0-9]*.png".to_string()), "{globs:?}");
    assert!(globs.contains(&"cam0/x_*.png".to_string()), "{globs:?}");
}

#[test]
fn a_hidden_file_a_glob_would_match_forces_a_narrower_pattern() {
    // `._0.png` (a file-system sidecar) is skipped as an image, but the
    // runner's `*.png` would list it.
    let dir = TempDir::new("hidden");
    for view in 0..3 {
        dir.touch(&format!("{view}.png"));
    }
    dir.touch("._0.png");
    let spec = sniff_folder(&dir.path).unwrap();
    assert_eq!(cam_glob(&spec, "cam0"), "[0-9]*.png");
}

#[test]
fn sniff_folder_is_the_reports_draft_and_the_report_round_trips() {
    let dir = TempDir::new("reportjson");
    for view in 0..4 {
        dir.touch(&format!("cam0/target_{view}.png"));
        dir.touch(&format!("cam0/laser_{view}.png"));
    }
    let r = report(&dir);
    let spec = sniff_folder(&dir.path).unwrap();
    assert_eq!(
        serde_json::to_value(&spec).unwrap(),
        serde_json::to_value(&r.spec).unwrap()
    );
    let json = serde_json::to_value(&r).unwrap();
    assert!(json["alternatives"][0]["summary"].is_string());
    let back: SniffReport = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), json);
}

#[test]
fn the_report_is_deterministic() {
    let dir = TempDir::new("determinism");
    for view in 0..7 {
        for cam in 0..4 {
            dir.touch(&format!("Cam{cam}_{view}.png"));
        }
    }
    let a = serde_json::to_string(&report(&dir)).unwrap();
    let b = serde_json::to_string(&report(&dir)).unwrap();
    assert_eq!(a, b);
}

// ── A tabular pose file's header ────────────────────────────────────────────

/// Two cameras with a date and time in their file names (`Cam1_<date>_<time>`)
/// and a pose file `name` holding `contents`, one pose per view.
fn rig_with_poses(tag: &str, views: usize, name: &str, contents: &str) -> SniffReport {
    let dir = TempDir::new(tag);
    for view in 0..views {
        for cam in 1..=2 {
            dir.touch(&format!("Cam{cam}_20250101_1200{view:02}.png"));
        }
    }
    dir.write(name, contents);
    report(&dir)
}

/// A CSV pose file of `views` rows under `header`, each row `row(i)`.
fn csv(header: &str, views: usize, row: impl Fn(usize) -> String) -> String {
    let mut text = format!("{header}\n");
    for i in 0..views {
        text.push_str(&row(i));
        text.push('\n');
    }
    text
}

fn columns(spec: &DatasetSpec) -> &PoseColumnMap {
    spec.robot_poses
        .as_ref()
        .and_then(|p| p.columns.as_ref())
        .expect("columns mapped")
}

fn open(spec: &DatasetSpec, field: &str) -> bool {
    spec.unresolved.iter().any(|u| u == field)
}

fn strings(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// `spec` with its open fields confirmed as drafted and a real target.
fn confirmed(spec: &DatasetSpec) -> DatasetSpec {
    let mut spec = spec.clone();
    spec.unresolved.clear();
    spec.target = TargetSpec::Chessboard {
        rows: 6,
        cols: 9,
        square_size_m: 0.025,
    };
    spec
}

#[test]
fn a_kuka_header_maps_and_prefills_the_convention_for_confirmation() {
    // KUKA: translation in millimetres, A, B, C in degrees; the ids number
    // the rows while the file names carry a date and a time.
    let text = csv("id,x,y,z,a,b,c", 6, |i| {
        format!(
            "{},{}.5,-420.0,910.25,{},-2.5,178.0",
            i + 1,
            600 + i,
            10 * i
        )
    });
    let r = rig_with_poses("kuka", 6, "poses.csv", &text);
    let spec = &r.spec;
    let map = columns(spec);
    assert_eq!(map.pose_id.as_deref(), Some("id"));
    assert_eq!((&*map.tx, &*map.ty, &*map.tz), ("x", "y", "z"));
    assert_eq!(map.rotation, strings(&["a", "b", "c"]));
    let conv = spec.pose_convention.expect("pre-filled");
    assert_eq!(conv.rotation_format, RotationFormat::EulerZyxDeg);
    assert_eq!(conv.translation_units, TranslationUnits::Mm);
    assert_eq!(conv.transform, TransformConvention::TBaseTcp);
    // Each pre-fill is open; the mapping and the convention as a whole not.
    for field in [
        "pose_convention.transform",
        "pose_convention.rotation_format",
        "pose_convention.translation_units",
    ] {
        assert!(open(spec, field), "{field} open");
    }
    assert!(!open(spec, "robot_poses.columns"));
    assert!(!open(spec, "pose_convention"));
    // Row numbers are not the file names' tokens: the rows pair by order.
    assert!(matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert_eq!(spec.topology, ProblemKind::RigHandeye);
    assert!(
        r.notes
            .iter()
            .any(|n| n.starts_with("robot_poses.columns: read from")),
        "{:?}",
        r.notes
    );
    // Confirmed as pre-filled, the draft validates.
    crate::validate(&confirmed(spec)).unwrap();
}

#[test]
fn a_quaternion_header_decides_its_format_by_the_order_of_its_columns() {
    // w first in the file: wxyz.
    let text = csv("tx,ty,tz,qw,qx,qy,qz", 4, |i| {
        format!("0.{i},0.2,0.3,1,0,0,0")
    });
    let spec = rig_with_poses("quatwxyz", 4, "robot_poses.csv", &text).spec;
    assert_eq!(columns(&spec).rotation, strings(&["qw", "qx", "qy", "qz"]));
    let conv = spec.pose_convention.unwrap();
    assert_eq!(conv.rotation_format, RotationFormat::QuatWxyz);
    assert_eq!(conv.translation_units, TranslationUnits::M);
    assert!(!open(&spec, "pose_convention.rotation_format"));
    assert!(open(&spec, "pose_convention.translation_units"));
    assert!(open(&spec, "pose_convention.transform"));
    // No id column: nothing to pair by but the order.
    assert_eq!(columns(&spec).pose_id, None);
    crate::validate(&confirmed(&spec)).unwrap();

    // w after x, whatever the order of the others: xyzw, listed in order.
    let text = csv("T_X,T_Y,T_Z,qz,qx,qw,qy", 4, |_| {
        "1,2,3,0,0,1,0".to_string()
    });
    let spec = rig_with_poses("quatxyzw", 4, "robot_poses.csv", &text).spec;
    let map = columns(&spec);
    assert_eq!((&*map.tx, &*map.tz), ("T_X", "T_Z"));
    assert_eq!(map.rotation, strings(&["qx", "qy", "qz", "qw"]));
    assert_eq!(
        spec.pose_convention.unwrap().rotation_format,
        RotationFormat::QuatXyzw
    );
    assert!(!open(&spec, "pose_convention.rotation_format"));
}

#[test]
fn a_rotation_vector_and_roll_pitch_yaw_are_suggestions() {
    // UR: a rotation vector in radians, positions in metres.
    let text = csv("frame,px,py,pz,rx,ry,rz", 4, |i| {
        format!("{i},0.4,-0.1,0.3,0.1,2.9,0.0")
    });
    let spec = rig_with_poses("ur", 4, "poses.csv", &text).spec;
    let map = columns(&spec);
    assert_eq!(map.pose_id.as_deref(), Some("frame"));
    assert_eq!(map.rotation, strings(&["rx", "ry", "rz"]));
    let conv = spec.pose_convention.unwrap();
    assert_eq!(conv.rotation_format, RotationFormat::AxisAngleRad);
    assert_eq!(conv.translation_units, TranslationUnits::M);
    assert!(open(&spec, "pose_convention.rotation_format"));

    // Roll, pitch, yaw: listed yaw first for Z-Y-X, unit suffixes ignored.
    let text = csv(
        "Nr,pos_x [mm],pos_y [mm],pos_z [mm],roll(deg),pitch_deg,Yaw",
        4,
        |i| format!("{i},100,200,300,1,2,3"),
    );
    let spec = rig_with_poses("rpy", 4, "poses.csv", &text).spec;
    let map = columns(&spec);
    assert_eq!(map.pose_id.as_deref(), Some("Nr"));
    assert_eq!(map.tx, "pos_x [mm]");
    assert_eq!(map.rotation, strings(&["Yaw", "pitch_deg", "roll(deg)"]));
    let conv = spec.pose_convention.unwrap();
    assert_eq!(conv.rotation_format, RotationFormat::EulerZyxDeg);
    assert_eq!(conv.translation_units, TranslationUnits::Mm);
    assert!(open(&spec, "pose_convention.rotation_format"));
}

#[test]
fn every_id_name_of_the_vocabulary_maps() {
    for id in [
        "id",
        "pose_id",
        "pose",
        "index",
        "idx",
        "frame",
        "frame_id",
        "view",
        "image",
        "img",
        "name",
        "nr",
        "no",
        "n",
        "ID",
        " Pose_Id ",
    ] {
        let text = csv(&format!("{id},x,y,z,a,b,c"), 3, |i| {
            format!("{i},1,2,3,0,0,0")
        });
        let spec = rig_with_poses("ids", 3, "poses.csv", &text).spec;
        assert_eq!(columns(&spec).pose_id.as_deref(), Some(id.trim()), "{id}");
    }
}

#[test]
fn a_header_that_does_not_map_leaves_the_columns_and_convention_open() {
    for header in [
        // Unknown names.
        "stamp,u,v,w,alpha,beta,gamma",
        // Two translation sets.
        "x,y,z,tx,ty,tz,a,b,c",
        // Two rotation sets.
        "x,y,z,a,b,c,rx,ry,rz",
        // Two id columns.
        "id,frame,x,y,z,a,b,c",
        // No rotation.
        "id,x,y,z",
    ] {
        let cells = vec!["1"; header.split(',').count()].join(",");
        let text = csv(header, 3, |_| cells.clone());
        let r = rig_with_poses("unmapped", 3, "poses.csv", &text);
        let spec = &r.spec;
        let poses = spec.robot_poses.as_ref().unwrap();
        assert!(poses.columns.is_none(), "{header}");
        assert!(spec.pose_convention.is_none(), "{header}");
        assert!(open(spec, "robot_poses.columns"), "{header}");
        assert!(open(spec, "pose_convention"), "{header}");
        let named = format!(
            "robot_poses.columns: poses.csv has the header {}",
            header.replace(',', ", ")
        );
        assert!(
            r.notes.iter().any(|n| n.starts_with(&named)),
            "{header}: {:?}",
            r.notes
        );
    }
}

#[test]
fn a_text_column_is_not_a_translation() {
    let text = csv("id,x,y,z,a,b,c", 3, |i| format!("{i},left,2,3,0,0,0"));
    let spec = rig_with_poses("textcol", 3, "poses.csv", &text).spec;
    assert!(open(&spec, "robot_poses.columns"));
}

#[test]
fn json_rows_map_by_their_keys_and_a_matrix_key_is_the_matrix_field() {
    // Keys of numbers map like a CSV header; the id may be a string.
    let rows: Vec<String> = (0..4)
        .map(|i| format!(r#"{{"view":"v{i}","x":1200.0,"y":0,"z":5,"qx":0,"qy":0,"qz":0,"qw":1}}"#))
        .collect();
    let json = format!("[{}]", rows.join(","));
    let spec = rig_with_poses("jsoncols", 4, "poses.json", &json).spec;
    let map = columns(&spec);
    assert_eq!(map.pose_id.as_deref(), Some("view"));
    assert_eq!(map.rotation.len(), 4);
    let conv = spec.pose_convention.unwrap();
    assert!(matches!(
        conv.rotation_format,
        RotationFormat::QuatWxyz | RotationFormat::QuatXyzw
    ));
    assert_eq!(conv.translation_units, TranslationUnits::Mm);
    assert!(!open(&spec, "pose_convention.rotation_format"));

    // The same rows one per line.
    let spec = rig_with_poses("jsonlcols", 4, "poses.jsonl", &rows.join("\n")).spec;
    assert_eq!(columns(&spec).pose_id.as_deref(), Some("view"));

    // One key holding a 4×4 matrix (nested, or flat): the matrix field.
    let nested = "[[1,0,0,0.4],[0,1,0,0.1],[0,0,1,0.3],[0,0,0,1]]";
    let flat = "[1,0,0,400,0,1,0,100,0,0,1,300,0,0,0,1]";
    for (matrix, units) in [(nested, TranslationUnits::M), (flat, TranslationUnits::Mm)] {
        let rows: Vec<String> = (0..4)
            .map(|i| format!(r#"{{"stamp":{i},"tcp2base":{matrix}}}"#))
            .collect();
        let json = format!("[{}]", rows.join(","));
        let spec = rig_with_poses("jsonmatrix", 4, "poses.json", &json).spec;
        let poses = spec.robot_poses.as_ref().unwrap();
        assert_eq!(poses.matrix_field.as_deref(), Some("tcp2base"));
        assert!(poses.columns.is_none());
        let conv = spec.pose_convention.unwrap();
        assert_eq!(conv.rotation_format, RotationFormat::Matrix4x4RowMajor);
        assert_eq!(conv.translation_units, units);
        assert!(open(&spec, "pose_convention.transform"));
        assert!(open(&spec, "pose_convention.translation_units"));
        assert!(!open(&spec, "pose_convention.rotation_format"));
        assert!(!open(&spec, "robot_poses.columns"));
        // A matrix field carries no id: the views pair by order.
        assert!(matches!(spec.pose_pairing, Some(PosePairing::ByIndex)));
        crate::validate(&confirmed(&spec)).unwrap();
    }

    // Two matrix keys: nothing to choose by.
    let json = format!(r#"[{{"a2b":{flat},"b2a":{flat}}}]"#);
    let spec = rig_with_poses("jsontwo", 1, "poses.json", &json).spec;
    assert!(spec.robot_poses.as_ref().unwrap().matrix_field.is_none());
    assert!(open(&spec, "pose_convention"));
}

#[test]
fn ids_that_are_the_view_tokens_pair_by_them() {
    // Camera 2 misses view 2: by order would pair the wrong images.
    let dir = TempDir::new("idtokens");
    for view in 0..5 {
        dir.touch(&format!("Cam1_20250101_1200{view:02}.png"));
        if view != 2 {
            dir.touch(&format!("Cam2_20250101_1200{view:02}.png"));
        }
    }
    let rows = |id: &dyn Fn(usize) -> String| {
        csv("image,x,y,z,a,b,c", 5, |i| format!("{},1,2,3,0,0,0", id(i)))
    };
    // The date is the same in every name: the time alone is the view token.
    dir.write("poses.csv", &rows(&|i| format!("1200{i:02}")));
    let r = report(&dir);
    assert!(token_regex(&r.spec).contains("(?P<view>"));
    assert_eq!(columns(&r.spec).pose_id.as_deref(), Some("image"));
    assert!(
        r.notes.iter().any(
            |n| n == "pose_pairing: the pose rows pair with the views by their pose_id column"
        ),
        "{:?}",
        r.notes
    );

    // Ids that number the rows cannot pair the incomplete grid.
    dir.write("poses.csv", &rows(&|i| format!("{}", i + 1)));
    let r = report(&dir);
    assert!(r.spec.pose_pairing.is_none());
    assert!(
        r.notes
            .iter()
            .any(|n| n.contains("the pose file's ids are not the file names' view tokens")),
        "{:?}",
        r.notes
    );
}

// ── Robustness: pose files by content, numbers by value ─────────────────────

/// One camera, `views` images `img_<i>.png`.
fn one_camera(tag: &str, views: usize) -> TempDir {
    let dir = TempDir::new(tag);
    for view in 0..views {
        dir.touch(&format!("img_{view}.png"));
    }
    dir
}

/// Sidecars that a pose format may read but that are no robot poses: a
/// manifest, an export, a one-matrix transform and a table of intrinsics.
fn decoys(dir: &TempDir) {
    dir.write(
        "dataset.toml",
        "version = 1\n[[cameras]]\nid = \"cam0\"\nroi_xywh = [0, 0, 640, 480]\n",
    );
    dir.write(
        "export.json",
        r#"{"schema_version": 1, "poses": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}"#,
    );
    dir.write("T_cam_board.txt", "1 0 0 0.1 0 1 0 0 0 0 1 0.5 0 0 0 1\n");
    dir.write("intrinsics.csv", "fx,fy,cx,cy\n800,800,320,240\n");
}

#[test]
fn a_pose_file_is_found_by_its_content() {
    // Numeric sidecars are not robot poses: the report is the bare one.
    let dir = one_camera("content_decoys", 5);
    let bare = report(&dir);
    decoys(&dir);
    let r = report(&dir);
    assert_eq!(
        serde_json::to_value(&r).unwrap(),
        serde_json::to_value(&bare).unwrap()
    );
    assert!(r.spec.robot_poses.is_none());

    // One matrix per view in a file whose name does not say `pose`: read,
    // with its path left for a person to confirm.
    let row = "1 0 0 0.1\t0 1 0 0\t0 0 1 0\t0 0 0 1\n";
    dir.write("tcp.txt", &row.repeat(5));
    let r = report(&dir);
    let poses = r.spec.robot_poses.as_ref().expect("poses found by content");
    assert_eq!(poses.path, PathBuf::from("tcp.txt"));
    assert_eq!(poses.format, RobotPoseFormat::Rowmajor4x4);
    assert_eq!(r.spec.topology, ProblemKind::SingleCamHandeye);
    assert!(matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)));
    assert!(open(&r.spec, "robot_poses.path"));
    assert!(
        r.notes
            .iter()
            .any(|n| n.starts_with("robot_poses.path: tcp.txt is read")),
        "{:?}",
        r.notes
    );

    // A name with `pose` comes first, and settles it.
    dir.write("robot_poses.txt", &row.repeat(5));
    let r = report(&dir);
    let poses = r.spec.robot_poses.as_ref().unwrap();
    assert_eq!(poses.path, PathBuf::from("robot_poses.txt"));
    assert!(!open(&r.spec, "robot_poses.path"));

    // Two files of as many matrices as views, neither named: the first is
    // drafted and both are named in a note.
    let dir = one_camera("content_two", 5);
    let counted = format!("5\n{}", "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n".repeat(5));
    dir.write("robot_cali.txt", &counted);
    dir.write("tcp.txt", &row.repeat(5));
    let r = report(&dir);
    let poses = r.spec.robot_poses.as_ref().unwrap();
    assert_eq!(poses.path, PathBuf::from("robot_cali.txt"));
    assert_eq!(poses.format, RobotPoseFormat::Counted4x4);
    assert!(open(&r.spec, "robot_poses.path"));
    assert!(
        r.notes
            .iter()
            .any(|n| n.contains("robot_cali.txt") && n.contains("tcp.txt")),
        "{:?}",
        r.notes
    );

    // A table whose header maps, under any name.
    let dir = one_camera("content_csv", 4);
    let text = csv("id,x,y,z,a,b,c", 4, |i| {
        format!("{i},{},0,500,0,0,0", 100 * i)
    });
    dir.write("robot.csv", &text);
    let r = report(&dir);
    assert_eq!(
        r.spec.robot_poses.as_ref().unwrap().format,
        RobotPoseFormat::Csv
    );
    assert_eq!(columns(&r.spec).tx, "x");
}

#[test]
fn view_numbers_compare_by_value() {
    // Two cameras number their images `image0`, the third `colorFrame_0_00000`.
    let dir = TempDir::new("padding_streams");
    for view in 0..6 {
        dir.touch(&format!("images/camera0/image{view}.png"));
        dir.touch(&format!("images/camera1/image{view}.png"));
        dir.touch(&format!("images/camera2/colorFrame_0_{view:05}.png"));
    }
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(ids(&r.spec), ["camera0", "camera1", "camera2"]);
    assert!(
        matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)),
        "{:?}",
        r.notes
    );
    assert!(!open(&r.spec, "pose_pairing"));

    // One stream whose cameras pad differently.
    let dir = TempDir::new("padding_one_stream");
    for view in 1..=12 {
        dir.touch(&format!("cam0/img_{view:04}.png"));
        dir.touch(&format!("cam1/img_{view}.png"));
    }
    let r = report(&dir);
    assert_eq!(ids(&r.spec), ["cam0", "cam1"]);
    assert!(
        matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)),
        "{:?}",
        r.notes
    );

    // With a view missing, the order no longer pairs them, and a token
    // regex would compare `0003` with `3`: left open.
    dir.touch("cam0/img_0013.png");
    dir.touch("cam1/img_14.png");
    let r = report(&dir);
    assert!(r.spec.pose_pairing.is_none());
    assert!(open(&r.spec, "pose_pairing"));
}

#[test]
fn signed_and_decimal_numbers_are_one_field() {
    // A stage's angles in the file names, signed, one decimal. (Were every
    // angle of one axis met with two of the other, that axis would be a
    // full grid too, and a reading of its own.)
    let dir = TempDir::new("signed");
    let stage = [
        (-14, -14),
        (-14, 0),
        (-14, 14),
        (0, -14),
        (0, 0),
        (0, 14),
        (14, 0),
        (9, 9),
        (-9, 9),
        (5, -5),
    ];
    for (rx, ry) in stage {
        for cam in 1..=2 {
            dir.touch(&format!(
                "cam{cam}/Cam{cam}_{:+.1}Rx{:+.1}Ry+0.0X+0.0Y+0.0Z.png",
                f64::from(rx),
                f64::from(ry)
            ));
        }
    }
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(ids(&r.spec), ["cam1", "cam2"]);
    assert!(r.spec.pose_pairing.is_some(), "{:?}", r.notes);

    // Time stamps with a fraction of a second, four per second.
    let dir = TempDir::new("decimal");
    for view in 0..12 {
        dir.touch(&format!(
            "img_{}.{:02}.png",
            1_700_000_000 + view / 4,
            25 * (view % 4)
        ));
    }
    let r = report(&dir);
    assert!(r.alternatives.is_empty(), "{:?}", r.notes);
    assert_eq!(ids(&r.spec), ["cam0"]);
}

#[test]
fn a_csv_whose_first_line_is_numbers_has_no_header() {
    let dir = one_camera("headerless", 5);
    let rows = csv("0,0,500,0,0,0", 4, |i| {
        format!("{},0,500,0,0,0", 100 * (i + 1))
    });
    dir.write("poses.csv", &rows);
    let r = report(&dir);
    let poses = r.spec.robot_poses.as_ref().unwrap();
    assert_eq!(poses.format, RobotPoseFormat::Csv);
    // Five poses, one per view: the pairing stands, the columns are open.
    assert!(
        matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)),
        "{:?}",
        r.notes
    );
    assert!(open(&r.spec, "robot_poses.columns"));
    assert!(
        r.notes.iter().any(|n| n.contains("has no header")),
        "{:?}",
        r.notes
    );
}

#[test]
fn a_json_matrix_field_is_inferred_from_the_content() {
    // A JSON array in a text file: one key of each object holds the matrix.
    let rows: Vec<String> = (0..4)
        .map(|i| {
            format!(
                r#"{{"stamp":{i},"T":[[1,0,0,{}],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}}"#,
                100 * i
            )
        })
        .collect();
    let dir = one_camera("jsontext", 4);
    dir.write("robot_poses.txt", &format!("[{}]", rows.join(",\n")));
    let r = report(&dir);
    let poses = r.spec.robot_poses.as_ref().unwrap();
    assert_eq!(poses.format, RobotPoseFormat::Json);
    assert_eq!(poses.matrix_field.as_deref(), Some("T"));
    assert!(matches!(r.spec.pose_pairing, Some(PosePairing::ByIndex)));

    // The same objects one per line, under a `.json` name.
    let dir = one_camera("jsonlines", 4);
    dir.write("robot_poses.json", &rows.join("\n"));
    let r = report(&dir);
    let poses = r.spec.robot_poses.as_ref().unwrap();
    assert_eq!(poses.format, RobotPoseFormat::Jsonl);
    assert_eq!(poses.matrix_field.as_deref(), Some("T"));

    // A key that holds a matrix in the first object only is no matrix
    // field.
    let mut partial = rows.clone();
    partial[2] = r#"{"stamp":2,"T":null}"#.to_string();
    let dir = one_camera("jsonpartial", 4);
    dir.write("robot_poses.json", &format!("[{}]", partial.join(",")));
    let r = report(&dir);
    assert!(r.spec.robot_poses.as_ref().unwrap().matrix_field.is_none());
    assert!(open(&r.spec, "robot_poses.columns"));
}
