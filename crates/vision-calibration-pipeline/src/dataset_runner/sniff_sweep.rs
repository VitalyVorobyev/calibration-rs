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
//! target image or not; a row-major pose file of one pose per view or not.
//!
//! The criterion: the draft is the truth, or it holds `cameras` in its
//! `_unresolved` and the truth is the draft or one of the alternatives. A
//! reading "is the truth" when the runner lists the same images per camera
//! (target and laser frames), and its pairing, unless left open in
//! `_unresolved`, pairs every image with the images and pose of its own view.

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
}

const TOKENS: [Token; 4] = [Token::Index, Token::Padded, Token::Time, Token::TwoDays];

const NAMES: [&str; 6] = ["left", "right", "top", "bottom", "front", "back"];

#[derive(Debug, Clone, Copy)]
struct Case {
    family: Family,
    cams: usize,
    views: usize,
    token: Token,
    gaps: bool,
    laser: bool,
    poses: bool,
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
        // Row `j` is view `j`'s pose: a translation of `j` metres.
        let rows: String = (0..case.views)
            .map(|j| format!("1 0 0 {j}\t0 1 0 0\t0 0 1 0\t0 0 0 1\n"))
            .collect();
        std::fs::write(root.join("robot_poses.txt"), rows).unwrap();
    }
    Truth { cameras }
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
    if spec.pose_pairing.is_none() {
        let needed = case.cams > 1 || case.poses || case.laser;
        return if needed && !open("pose_pairing") {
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

#[test]
fn the_sniffer_is_never_confidently_wrong_over_the_layout_sweep() {
    let cases = cases();
    // Per (laser frames, poses): layouts, read right, ambiguous.
    let mut tally: BTreeMap<(bool, bool), [usize; 3]> = BTreeMap::new();
    let mut wrong = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let truth = build(case, i as u64, dir.path());
        let report = sniff_folder_report(dir.path()).unwrap();
        let counts = tally.entry((case.laser, case.poses)).or_default();
        counts[0] += 1;
        match judge(&report, &truth, case, dir.path()) {
            Outcome::Right => counts[1] += 1,
            Outcome::Ambiguous => counts[2] += 1,
            Outcome::Wrong(why) => wrong.push(format!("{case:?}: {why}")),
        }
    }
    for ((laser, poses), [n, right, ambiguous]) in &tally {
        eprintln!(
            "sniffer sweep, laser frames {laser}, poses {poses}: {n} layouts, {right} read \
             right, {ambiguous} ambiguous with the truth among the readings"
        );
    }
    eprintln!(
        "sniffer sweep: {} layouts, {} wrong",
        cases.len(),
        wrong.len()
    );
    assert!(
        wrong.is_empty(),
        "{} layouts read wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
