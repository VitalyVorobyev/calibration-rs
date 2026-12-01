//! The folder sniffer over a sweep of synthetic folder layouts, checked
//! through the runner's own image listing and pairing: never confidently
//! wrong.
//!
//! Each layout is a temporary folder of empty image files of a known truth
//! (which images are which camera's, which view each shows, which are laser
//! frames) in one of the layout families:
//!
//! - one folder per camera, numbered (`cam0/0003.png`) or named
//!   (`left/0003.png`);
//! - one folder per capture holding one file per camera
//!   (`captures/0003/cam1.png`);
//! - flat files with a camera prefix (`Cam1_0003.png`) or suffix
//!   (`0003_cam1.png`), or a single camera (`img_0003.png`);
//! - mixes: a camera folder whose files repeat the camera
//!   (`cam1/cam1_0003.png`), a capture folder whose files repeat the view
//!   (`views/0003/0003_cam1.png`);
//!
//! with 1 to 6 cameras; 3 to 30 views (no workflow calibrates a camera from
//! fewer than three); a view token that is an index, a zero-padded index, a
//! time of one day or of two days (a date and a time field); views missing
//! from some cameras or not; a second stream of laser frames beside every
//! target image or not; a pose file of one pose per view or not: row-major
//! matrices, or a CSV `id,x,y,z,a,b,c` whose ids number the rows or are the
//! view tokens (rotated over the layouts with poses).
//!
//! The criterion: the draft is the truth, or it holds `cameras` in its
//! `_unresolved` and the truth is the draft or one of the alternatives. A
//! reading "is the truth" when the runner lists the same images per camera
//! (target and laser frames), and its pairing, unless left open in
//! `_unresolved`, pairs every image with the images and pose of its own view.
//!
//! A second sweep, of the robustness families, adds what the file names and
//! the pose file may look like beyond that:
//!
//! - a pose file whose name does not say `pose` (matrices in `tcp.txt`, a
//!   table in `robot.csv`), a CSV without a header, and a JSON array of
//!   matrices in a text file, each beside sidecars a pose format may read
//!   but that are no robot poses;
//! - cameras that write the view number with different zero padding
//!   (`cam0/img_00003.png` beside `cam1/img_3.png`);
//! - view tokens that are signed decimals (`-2.5`) or time stamps with a
//!   fraction of a second (`1700000000.25`).
//!
//! Over a complete grid these must be read, not merely flagged: the truth's
//! reading pairs its views (`pose_pairing` set) as well.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use vision_calibration_dataset::{DatasetSpec, ProblemKind, SniffReport, sniff_folder_report};

use super::expand_camera_images;
use super::pairing::{list_laser_frames, list_view_poses, pair_dataset_views};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Family {
    CameraFolder,
    NamedFolder,
    ViewFolder,
    Prefix,
    Suffix,
    Flat,
    MixFolderPrefix,
    MixViewSuffix,
    /// One folder per camera, camera 0 padding its view numbers to five
    /// digits and the others not padding them (`cam0/img_00003.png`,
    /// `cam1/img_3.png`); the view token is always an index.
    PaddingMix,
}

const FAMILIES: [Family; 8] = [
    Family::CameraFolder,
    Family::NamedFolder,
    Family::ViewFolder,
    Family::Prefix,
    Family::Suffix,
    Family::Flat,
    Family::MixFolderPrefix,
    Family::MixViewSuffix,
];

#[derive(Debug, Clone, Copy)]
enum Token {
    Index,
    Padded,
    Time,
    TwoDays,
    /// A signed decimal (`-2.5`, `+0.0`): a stage position.
    Signed,
    /// Seconds with a fraction, four views a second (`1700000000.25`).
    Stamp,
}

const TOKENS: [Token; 4] = [Token::Index, Token::Padded, Token::Time, Token::TwoDays];

const NAMES: [&str; 6] = ["left", "right", "top", "bottom", "front", "back"];

/// The pose file of a layout with poses.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PoseFile {
    /// Headerless row-major 4×4 matrices, one per line.
    Matrix,
    /// A CSV `id,x,y,z,a,b,c` (KUKA: millimetres, degrees) whose ids
    /// number the rows.
    CsvRows,
    /// The same CSV whose ids are the view tokens of the file names.
    CsvTokens,
    /// The row-major matrices in `tcp.txt`: a name without `pose`.
    MatrixUnnamed,
    /// The CSV of `CsvRows` in `robot.csv`: a name without `pose`.
    CsvUnnamed,
    /// The CSV rows `x,y,z,a,b,c` without a header line.
    CsvHeaderless,
    /// A JSON array of objects `{"stamp": j, "T": <4×4>}` (millimetres) in
    /// `robot_poses.txt`.
    JsonMatrixText,
}

const POSE_FILES: [PoseFile; 3] = [PoseFile::Matrix, PoseFile::CsvRows, PoseFile::CsvTokens];

/// The pose files of the robustness families.
const ROBUST_POSE_FILES: [PoseFile; 4] = [
    PoseFile::MatrixUnnamed,
    PoseFile::CsvUnnamed,
    PoseFile::CsvHeaderless,
    PoseFile::JsonMatrixText,
];

#[derive(Debug, Clone, Copy)]
struct Case {
    family: Family,
    cams: usize,
    views: usize,
    token: Token,
    gaps: bool,
    laser: bool,
    poses: bool,
    /// The pose file's kind, when `poses`.
    pose_file: PoseFile,
    /// Sidecars that are no robot poses lie beside the images.
    decoys: bool,
    /// The truth's reading must pair its views, not leave the pairing open.
    strict: bool,
}

/// The truth of a layout: per camera, the target image and laser frame of
/// each view it has (relative paths).
struct Truth {
    cameras: Vec<BTreeMap<usize, (String, Option<String>)>>,
}

fn token_text(token: Token, view: usize, views: usize) -> String {
    let t = 120_000 + 7 * view;
    let time = format!("{:02}{:02}{:02}", t / 3600 % 24, t / 60 % 60, t % 60);
    match token {
        Token::Index => format!("{}", view + 1),
        Token::Padded => format!("{:04}", view + 1),
        Token::Time => format!("20250101_{time}"),
        Token::TwoDays => format!("2025010{}_{time}", 1 + usize::from(2 * view >= views)),
        Token::Signed => format!("{:+.1}", 2.5 * (view as f64 - (views / 2) as f64)),
        Token::Stamp => format!("{}.{:02}", 1_700_000_000 + view / 4, 25 * (view % 4)),
    }
}

/// The view token the file names carry for view `view`, as a pairing regex
/// captures it: the time alone when the date is the same in every name.
fn view_token(token: Token, view: usize, views: usize) -> String {
    let text = token_text(token, view, views);
    match token {
        Token::Time => text.rsplit('_').next().unwrap_or(&text).to_string(),
        Token::Index | Token::Padded | Token::TwoDays | Token::Signed | Token::Stamp => text,
    }
}

/// The relative path of camera `cam`'s image of view `view`, and of its
/// laser frame.
fn paths(case: &Case, cam: usize, view: usize) -> (String, String) {
    let t = token_text(case.token, view, case.views);
    let k = cam + 1;
    let (target, laser) = match case.family {
        Family::CameraFolder => (
            format!("cam{cam}/target_{t}"),
            format!("cam{cam}/laser_{t}"),
        ),
        Family::NamedFolder => {
            let n = NAMES[cam];
            (format!("{n}/target_{t}"), format!("{n}/laser_{t}"))
        }
        Family::ViewFolder => (
            format!("captures/{t}/cam{k}"),
            format!("captures/{t}/cam{k}_laser"),
        ),
        Family::Prefix => (format!("Cam{k}_target_{t}"), format!("Cam{k}_laser_{t}")),
        Family::Suffix => (format!("{t}_cam{cam}"), format!("{t}_cam{cam}_laser")),
        Family::Flat => (format!("target_{t}"), format!("laser_{t}")),
        Family::MixFolderPrefix => (
            format!("cam{k}/cam{k}_{t}"),
            format!("cam{k}/cam{k}_laser_{t}"),
        ),
        Family::MixViewSuffix => (
            format!("views/{t}/{t}_cam{k}"),
            format!("views/{t}/{t}_cam{k}_laser"),
        ),
        Family::PaddingMix => {
            let t = if cam == 0 {
                format!("{:05}", view + 1)
            } else {
                format!("{}", view + 1)
            };
            (
                format!("cam{cam}/target_{t}"),
                format!("cam{cam}/laser_{t}"),
            )
        }
    };
    // Without laser frames the target stream carries no kind word.
    let target = if case.laser {
        target
    } else {
        target
            .replace("/target_", "/")
            .replace("_target_", "_")
            .replace("target_", "img_")
    };
    (format!("{target}.png"), format!("{laser}.png"))
}

/// A splitmix64 step: the gaps are drawn deterministically per case.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Write `case` into `root` and return its truth.
fn build(case: &Case, seed: u64, root: &Path) -> Truth {
    let mut present = vec![vec![true; case.views]; case.cams];
    if case.gaps && case.cams >= 2 {
        // About 15 % of the cells missing, keeping every camera at three
        // views or more and every view seen by one camera at least.
        let mut state = seed;
        for cam in 0..case.cams {
            for view in 0..case.views {
                if next(&mut state) % 100 >= 15 {
                    continue;
                }
                let cam_left = present[cam].iter().filter(|&&p| p).count();
                let view_left = (0..case.cams).filter(|&c| present[c][view]).count();
                if cam_left > 3 && view_left > 1 {
                    present[cam][view] = false;
                }
            }
        }
    }
    let mut cameras = Vec::new();
    for (cam, row) in present.iter().enumerate() {
        let mut views = BTreeMap::new();
        for (view, _) in row.iter().enumerate().filter(|(_, p)| **p) {
            let (target, laser) = paths(case, cam, view);
            touch(root, &target);
            let laser = case.laser.then(|| {
                touch(root, &laser);
                laser
            });
            views.insert(view, (target, laser));
        }
        cameras.push(views);
    }
    if case.poses {
        write_poses(case, root);
    }
    if case.decoys {
        write_decoys(root);
    }
    Truth { cameras }
}

/// The pose file of `case`: row `j` is view `j`'s pose, a translation of
/// `j` metres.
fn write_poses(case: &Case, root: &Path) {
    let matrices = || -> String {
        (0..case.views)
            .map(|j| format!("1 0 0 {j}\t0 1 0 0\t0 0 1 0\t0 0 0 1\n"))
            .collect()
    };
    // KUKA: millimetres and degrees.
    let kuka = |j: usize| format!("{},0,500,10,-5,170", 1000 * j);
    let table = |token_ids: bool| -> String {
        let mut text = String::from("id,x,y,z,a,b,c\n");
        for j in 0..case.views {
            let id = if token_ids {
                view_token(case.token, j, case.views)
            } else {
                format!("{}", j + 1)
            };
            text.push_str(&format!("{id},{}\n", kuka(j)));
        }
        text
    };
    let (name, text) = match case.pose_file {
        PoseFile::Matrix => ("robot_poses.txt", matrices()),
        PoseFile::MatrixUnnamed => ("tcp.txt", matrices()),
        PoseFile::CsvRows => ("poses.csv", table(false)),
        PoseFile::CsvTokens => ("poses.csv", table(true)),
        PoseFile::CsvUnnamed => ("robot.csv", table(false)),
        PoseFile::CsvHeaderless => (
            "poses.csv",
            (0..case.views).map(|j| format!("{}\n", kuka(j))).collect(),
        ),
        PoseFile::JsonMatrixText => {
            let rows: Vec<String> = (0..case.views)
                .map(|j| {
                    format!(
                        r#"{{"stamp":{j},"T":[[1,0,0,{}],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}}"#,
                        1000 * j
                    )
                })
                .collect();
            ("robot_poses.txt", format!("[{}]\n", rows.join(",\n")))
        }
    };
    std::fs::write(root.join(name), text).unwrap();
}

/// Sidecars that a pose format may read but that are no robot poses.
fn write_decoys(root: &Path) {
    let files = [
        (
            "dataset.toml",
            "version = 1\n[[cameras]]\nid = \"cam0\"\nroi_xywh = [0, 0, 640, 480]\n",
        ),
        (
            "export.json",
            r#"{"schema_version": 1, "poses": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}"#,
        ),
        ("T_cam_board.txt", "1 0 0 0.1 0 1 0 0 0 0 1 0.5 0 0 0 1\n"),
        ("intrinsics.csv", "fx,fy,cx,cy\n800,800,320,240\n"),
    ];
    for (name, text) in files {
        std::fs::write(root.join(name), text).unwrap();
    }
}

fn touch(root: &Path, rel: &str) {
    let path = root.join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b"").unwrap();
}

fn rel(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap()
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Why `spec` is not the truth, or `Ok`.
fn check(spec: &DatasetSpec, truth: &Truth, case: &Case, root: &Path) -> Result<(), String> {
    let open = |field: &str| spec.unresolved.iter().any(|u| u == field);
    if spec.cameras.len() != truth.cameras.len() {
        return Err(format!("{} cameras", spec.cameras.len()));
    }
    // Each camera's listed images are one truth camera's.
    let mut view_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut taken = BTreeSet::new();
    for camera in &spec.cameras {
        let listed: BTreeSet<String> = expand_camera_images(camera, root)
            .map_err(|e| e.to_string())?
            .iter()
            .map(|p| rel(root, p))
            .collect();
        let Some(t) = truth.cameras.iter().position(|views| {
            views
                .values()
                .map(|(target, _)| target.clone())
                .collect::<BTreeSet<_>>()
                == listed
        }) else {
            return Err(format!("camera {} lists images of no camera", camera.id));
        };
        if !taken.insert(t) {
            return Err(format!("camera {} repeats a camera", camera.id));
        }
        let lasers: BTreeSet<String> = truth.cameras[t]
            .values()
            .filter_map(|(_, laser)| laser.clone())
            .collect();
        let listed_lasers: BTreeSet<String> = match &camera.laser_images {
            None => BTreeSet::new(),
            Some(pattern) => super::expand_image_pattern(pattern, &camera.id, root)
                .map_err(|e| e.to_string())?
                .iter()
                .map(|p| rel(root, p))
                .collect(),
        };
        if lasers != listed_lasers {
            return Err(format!("camera {}: laser frames differ", camera.id));
        }
        for (&view, (target, laser)) in &truth.cameras[t] {
            view_of.insert(target.clone(), view);
            if let Some(laser) = laser {
                view_of.insert(laser.clone(), view);
            }
        }
    }
    if !open("topology") && spec.topology != truth_topology(case) {
        return Err(format!("topology {:?}", spec.topology));
    }
    // A CSV without a header reads only once a person names its columns.
    let headerless = case.poses && case.pose_file == PoseFile::CsvHeaderless;
    if headerless {
        if !open("robot_poses.columns") {
            return Err("a header-less CSV's columns were not left open".to_string());
        }
    } else if case.poses {
        // The pose file reads with the drafted columns and the pre-filled
        // convention, each pose as the translation it was written with.
        let tabular = !matches!(case.pose_file, PoseFile::Matrix | PoseFile::MatrixUnnamed);
        if tabular && open("robot_poses.columns") {
            return Err("the pose file's header was not read".to_string());
        }
        let (Some(source), Some(convention)) = (&spec.robot_poses, &spec.pose_convention) else {
            return Err("no pose source or convention drafted".to_string());
        };
        let poses =
            super::poses::load_robot_poses(source, convention, root).map_err(|e| e.to_string())?;
        for (j, pose) in poses.iter().enumerate() {
            if (pose.base_se3_gripper.translation.vector.x - j as f64).abs() > 1e-9 {
                return Err(format!("pose {j} reads as another translation"));
            }
        }
    }
    if case.poses && spec.robot_poses.is_none() {
        return Err("no pose file found".to_string());
    }
    if spec.pose_pairing.is_none() {
        let needed = case.cams > 1 || case.poses || case.laser;
        return if needed && case.strict {
            Err("the pairing was left open".to_string())
        } else if needed && !open("pose_pairing") {
            Err("no pairing, not flagged".to_string())
        } else {
            Ok(())
        };
    }
    // The runner's pairing: every view holds the images of one truth view.
    let paired = pair_dataset_views(spec, root).map_err(|e| e.to_string())?;
    let mut views_seen = Vec::new();
    for row in &paired.paths {
        let views: BTreeSet<usize> = row
            .iter()
            .flatten()
            .map(|p| view_of[&rel(root, p)])
            .collect();
        if views.len() != 1 {
            return Err("a view pairs images of different views".to_string());
        }
        views_seen.extend(views);
    }
    let images: usize = truth.cameras.iter().map(BTreeMap::len).sum();
    let paired_images = paired.paths.iter().flatten().flatten().count();
    if paired_images != images {
        return Err("images left out of the pairing".to_string());
    }
    if let Some(frames) =
        list_laser_frames(spec, root, &paired.tokens).map_err(|e| e.to_string())?
    {
        if !frames.unpaired.is_empty() {
            return Err("laser frames left unpaired".to_string());
        }
        for (row, &view) in frames.paths.iter().zip(&views_seen) {
            if row.iter().flatten().any(|p| view_of[&rel(root, p)] != view) {
                return Err("a laser frame pairs with another view".to_string());
            }
        }
    }
    if headerless {
        // Its rows cannot be read yet; by order, view `j` is pose `j`.
        if paired.tokens.len() != case.views {
            return Err("the views do not pair with the pose rows".to_string());
        }
        return Ok(());
    }
    if let Some(poses) = list_view_poses(spec, root, &paired.tokens).map_err(|e| e.to_string())? {
        for (pose, &view) in poses.views.iter().zip(&views_seen) {
            if pose.as_ref().map(|p| p.index) != Some(view) {
                return Err("a view pairs with another view's pose".to_string());
            }
        }
    }
    Ok(())
}

fn truth_topology(case: &Case) -> ProblemKind {
    match (case.laser, case.cams, case.poses) {
        (false, 1, false) => ProblemKind::PlanarIntrinsics,
        (false, 1, true) => ProblemKind::SingleCamHandeye,
        (false, _, true) => ProblemKind::RigHandeye,
        (false, _, false) => ProblemKind::RigExtrinsics,
        (true, 1, false) => ProblemKind::LaserlineDevice,
        (true, _, true) => ProblemKind::RigHandeyeLaserline,
        (true, _, false) => ProblemKind::RigLaserlineDevice,
    }
}

/// What a case came to.
enum Outcome {
    Right,
    Ambiguous,
    Wrong(String),
}

fn judge(report: &SniffReport, truth: &Truth, case: &Case, root: &Path) -> Outcome {
    let draft = check(&report.spec, truth, case, root);
    let flagged = report.spec.unresolved.iter().any(|u| u == "cameras");
    if !flagged {
        return match draft {
            Ok(()) => Outcome::Right,
            Err(why) => Outcome::Wrong(why),
        };
    }
    let found = draft.is_ok()
        || report
            .alternatives
            .iter()
            .any(|a| check(&a.spec, truth, case, root).is_ok());
    if found {
        Outcome::Ambiguous
    } else {
        Outcome::Wrong(format!(
            "flagged, truth not among the readings ({})",
            draft.err().unwrap_or_default()
        ))
    }
}

/// Every case of the sweep: the full product of the families, camera
/// counts, view counts, gaps, laser frames and poses, the view token
/// rotating over the four kinds.
fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut k = 0usize;
    for family in FAMILIES {
        for cams in 1..=6 {
            if family == Family::Flat && cams > 1 {
                continue;
            }
            if family == Family::NamedFolder && cams > NAMES.len() {
                continue;
            }
            for views in [3, 5, 12, 30] {
                for gaps in [false, true] {
                    if gaps && cams == 1 {
                        continue;
                    }
                    for laser in [false, true] {
                        for poses in [false, true] {
                            out.push(Case {
                                family,
                                cams,
                                views,
                                // Rotated across the four (laser, poses)
                                // slots so each meets every token.
                                token: TOKENS[(k + k / 4) % TOKENS.len()],
                                gaps,
                                laser,
                                poses,
                                // Rotated across the layouts the same way.
                                pose_file: POSE_FILES[(k / 4 + k / 12) % POSE_FILES.len()],
                                decoys: false,
                                strict: false,
                            });
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    out
}

/// The cases of the robustness families. Every layout has decoy sidecars;
/// a layout over a complete grid is strict, unless it has signed view
/// numbers and poses: those names do not list in the order of their numbers
/// (`+5.0` lists before `-2.5`), so the pose rows pair only by a pose id
/// that a filename-token regex reaches, which a token in a folder name, or
/// laser frames named apart from the target images, do not allow.
fn robust_cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut push = |family, cams, views, token, gaps, laser, poses, pose_file| {
        out.push(Case {
            family,
            cams,
            views,
            token,
            gaps,
            laser,
            poses,
            pose_file,
            decoys: true,
            strict: !gaps && !(matches!(token, Token::Signed) && poses),
        });
    };
    let fits = |family: Family, cams: usize| !(family == Family::Flat && cams > 1);
    // The pose files: every family and token, over a complete grid.
    let mut k = 0usize;
    for family in FAMILIES {
        for cams in (1..=3).filter(|&c| fits(family, c)) {
            for views in [5, 12] {
                for laser in [false, true] {
                    for pose_file in ROBUST_POSE_FILES {
                        let token = TOKENS[k % TOKENS.len()];
                        push(family, cams, views, token, false, laser, true, pose_file);
                        k += 1;
                    }
                }
            }
        }
    }
    // View numbers padded differently per camera.
    for cams in 2..=4 {
        for views in [3, 5, 12, 30] {
            for gaps in [false, true] {
                for laser in [false, true] {
                    for poses in [false, true] {
                        let pose_file = POSE_FILES[usize::from(gaps)];
                        let (family, token) = (Family::PaddingMix, Token::Index);
                        push(family, cams, views, token, gaps, laser, poses, pose_file);
                    }
                }
            }
        }
    }
    // Signed decimals and time stamps with a fraction.
    let mut k = 0usize;
    for family in FAMILIES {
        for cams in (1..=3).filter(|&c| fits(family, c)) {
            for views in [5, 12] {
                for gaps in [false, true] {
                    if gaps && cams == 1 {
                        continue;
                    }
                    for laser in [false, true] {
                        for poses in [false, true] {
                            for token in [Token::Signed, Token::Stamp] {
                                let pose_file = POSE_FILES[k % POSE_FILES.len()];
                                push(family, cams, views, token, gaps, laser, poses, pose_file);
                                k += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Run `cases`, print the tally under `label` and return the layouts read
/// wrong.
fn sweep(label: &str, cases: &[Case]) -> Vec<String> {
    // Per (laser frames, pose file): layouts, read right, ambiguous.
    let mut tally: BTreeMap<(bool, String), [usize; 3]> = BTreeMap::new();
    let mut wrong = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let truth = build(case, i as u64, dir.path());
        let report = sniff_folder_report(dir.path()).unwrap();
        let poses = if case.poses {
            format!("{:?}", case.pose_file)
        } else {
            "none".to_string()
        };
        let counts = tally.entry((case.laser, poses)).or_default();
        counts[0] += 1;
        match judge(&report, &truth, case, dir.path()) {
            Outcome::Right => counts[1] += 1,
            Outcome::Ambiguous => counts[2] += 1,
            Outcome::Wrong(why) => wrong.push(format!("{case:?}: {why}")),
        }
    }
    for ((laser, poses), [n, right, ambiguous]) in &tally {
        eprintln!(
            "{label}, laser frames {laser}, poses {poses}: {n} layouts, {right} read \
             right, {ambiguous} ambiguous with the truth among the readings"
        );
    }
    eprintln!("{label}: {} layouts, {} wrong", cases.len(), wrong.len());
    wrong
}

#[test]
fn the_sniffer_is_never_confidently_wrong_over_the_layout_sweep() {
    let wrong = sweep("sniffer sweep", &cases());
    assert!(
        wrong.is_empty(),
        "{} layouts read wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn the_sniffer_reads_the_robustness_families() {
    let wrong = sweep("robustness sweep", &robust_cases());
    assert!(
        wrong.is_empty(),
        "{} layouts read wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
