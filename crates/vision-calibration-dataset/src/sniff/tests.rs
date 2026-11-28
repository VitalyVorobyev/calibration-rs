use super::*;
use crate::spec::{ImagePattern, PosePairing};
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
    // not a pose file (no `pose` in its name), no reading changes.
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
