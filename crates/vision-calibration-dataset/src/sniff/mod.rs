//! Heuristic dataset folder → [`DatasetSpec`] skeleton.
//!
//! [`sniff_folder_report`] walks a dataset directory and reads its layout
//! from the file and folder names alone: which images are which camera's,
//! which are a second kind of frame (laser frames), how the images pair
//! into views, and a robot-pose file's presence, format and (for a tabular
//! file) the columns its header names. Everything that needs domain
//! knowledge (board geometry, target kind, frame convention, the topology
//! when it is genuinely ambiguous) is left at a best-guess placeholder and
//! its dotted field path is recorded in
//! [`DatasetSpec::unresolved`]. The runner refuses to proceed until that
//! list is cleared, so placeholders are never trusted numerically; they
//! exist only so the manifest deserializes and the schema-driven form has
//! something to edit.
//!
//! The layout is read by structure, never by a list of known layouts:
//!
//! - each image path is split into literal text and digit runs, and images
//!   of one skeleton form a stream;
//! - a digit run whose values form a grid with the other runs is a camera
//!   axis (`captures/000003/cam1.png`, `Cam1_<time>.png`, `cam1/0003.png`);
//! - streams in different folders sharing view tokens are cameras of one
//!   rig; streams in one folder sharing view tokens are frames of one camera
//!   or cameras of their own, and both readings are reported;
//! - a pose file's row count rules out every reading with another view
//!   count;
//! - every image pattern and pairing is checked against the full file
//!   listing before it is emitted, and `by_index` is emitted only where it
//!   pairs every image with its own view.
//!
//! When more than one reading fits, the draft is the first and `cameras` is
//! in its `_unresolved`; [`SniffReport::alternatives`] holds the others. A
//! name such as `laser` only orders the readings, never decides one.
//!
//! `vcal init` and `vcal project init` (the `vision-calibration-cli` crate)
//! and the app's folder sniffing all call this function, so they share one
//! inference.

mod header;
mod layout;
mod pairing;
mod pattern;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[cfg(feature = "schemars")]
use schemars::JsonSchema;

use crate::spec::{
    CameraSource, DatasetSpec, PoseConvention, ProblemKind, RobotPoseFormat, RobotPoseSource,
    RotationFormat, TargetSpec, TransformConvention, TranslationUnits,
};
use header::{MappedColumns, PoseHeader};
use layout::{ImageFile, Layout, Reading};
use pairing::{Pairing, PoseFacts, PoseIds};

#[doc(hidden)]
pub use pattern::natural_cmp;

/// Errors raised while sniffing a dataset folder.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SniffError {
    /// The root path is not a readable directory.
    #[error("{0:?} is not a readable directory")]
    NotADirectory(PathBuf),

    /// No image files were found anywhere under the root, so there is no
    /// camera to describe.
    #[error("no image files (png/jpg/jpeg/tif/tiff/bmp) found under {0:?}")]
    NoCameras(PathBuf),

    /// A filesystem read failed.
    #[error("reading {path:?}: {source}")]
    Io {
        /// The path being read when the error occurred.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
}

/// What [`sniff_folder_report`] read from a folder: the draft manifest, the
/// other readings the file names allow, and notes on what it left out or
/// could not decide.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[non_exhaustive]
pub struct SniffReport {
    /// The draft manifest: the first reading. When
    /// [`alternatives`](Self::alternatives) is not empty, its `_unresolved`
    /// holds `cameras`.
    pub spec: DatasetSpec,
    /// The other readings of the folder, most plausible first; empty when
    /// the file names allow one reading only. Each is a complete draft,
    /// with `cameras` in its `_unresolved` too: choosing one is the answer
    /// that clears it.
    #[serde(default)]
    pub alternatives: Vec<SniffAlternative>,
    /// Sentences for the person reviewing the draft: images left out, why a
    /// pairing is open, which readings the pose file ruled out.
    #[serde(default)]
    pub notes: Vec<String>,
}

impl SniffReport {
    /// A report of the one reading `spec`, without alternatives or notes.
    pub fn new(spec: DatasetSpec) -> Self {
        Self {
            spec,
            alternatives: Vec::new(),
            notes: Vec::new(),
        }
    }
}

/// Another reading of a sniffed folder.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(JsonSchema))]
#[non_exhaustive]
pub struct SniffAlternative {
    /// What the reading is, in words: its cameras and views
    /// (`"3 cameras (cam1, cam2, cam3), 8 views"`).
    pub summary: String,
    /// The draft manifest of this reading.
    pub spec: DatasetSpec,
}

impl SniffAlternative {
    /// The reading `spec`, described by `summary`.
    pub fn new(summary: impl Into<String>, spec: DatasetSpec) -> Self {
        Self {
            summary: summary.into(),
            spec,
        }
    }
}

/// Image file extensions recognised as camera frames (case-insensitive).
const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "tif", "tiff", "bmp"];

/// At most this many readings are reported (the draft and alternatives).
const MAX_READINGS: usize = 6;

/// At most this many paths are named in one note.
const NOTE_PATHS: usize = 5;

/// Inspect a dataset folder and emit a best-effort [`DatasetSpec`] skeleton:
/// the draft of [`sniff_folder_report`].
///
/// The returned spec always carries a non-empty
/// [`unresolved`](DatasetSpec::unresolved) list unless every field could be
/// inferred (which, for board geometry, never happens). Callers are
/// expected to surface the unresolved paths to the user and block execution
/// until they are filled and cleared. A caller that can show the other
/// readings of an ambiguous layout uses [`sniff_folder_report`].
pub fn sniff_folder(root: &Path) -> Result<DatasetSpec, SniffError> {
    sniff_folder_report(root).map(|report| report.spec)
}

/// Inspect a dataset folder: the draft manifest, every other reading of its
/// layout, and notes.
///
/// No image is read; the layout comes from the file and folder names. The
/// draft is the most plausible reading; when others fit the names as well,
/// its `_unresolved` holds `cameras` and [`SniffReport::alternatives`] lists
/// them. A pose file's pose count rules out every reading with another
/// number of views. Each camera's images are a glob only when it matches
/// exactly those images in the folder, else an explicit list; the pairing is
/// `by_index` only when every camera has every view in the same sort order,
/// a generated `shared_filename_token` regex when the view token is in the
/// file names, and left in `_unresolved` (with a note saying why)
/// otherwise.
///
/// # Errors
///
/// [`SniffError::NotADirectory`] when `root` is not a readable directory,
/// [`SniffError::NoCameras`] when it holds no image, [`SniffError::Io`] when
/// a listing fails.
pub fn sniff_folder_report(root: &Path) -> Result<SniffReport, SniffError> {
    if !root.is_dir() {
        return Err(SniffError::NotADirectory(root.to_path_buf()));
    }

    let mut files = Files::default();
    let mut visited = std::collections::HashSet::new();
    if let Ok(canon) = std::fs::canonicalize(root) {
        visited.insert(canon);
    }
    walk(root, root, &mut visited, &mut files)?;
    if files.images.is_empty() {
        return Err(SniffError::NoCameras(root.to_path_buf()));
    }

    // Every file a glob could match, the hidden ones too: the runner's glob
    // does not skip them.
    let listing: BTreeSet<String> = files
        .images
        .iter()
        .map(|img| img.rel.clone())
        .chain(files.others.iter().map(|p| rel_string(p)))
        .chain(files.hidden.iter().cloned())
        .collect();

    let pose = detect_pose_file(root, &files.others);
    let facts = pose.as_ref().map(|p| PoseFacts {
        rows: p.count,
        ids: match &p.header {
            PoseHeader::Fixed | PoseHeader::MatrixField { .. } => PoseIds::None,
            PoseHeader::Unmapped(_) => PoseIds::Unmapped,
            PoseHeader::Columns(MappedColumns { ids: None, .. }) => PoseIds::None,
            PoseHeader::Columns(MappedColumns { ids: Some(ids), .. }) => PoseIds::Values(ids),
        },
    });

    let layout = Layout::new(&files.images);
    let mut notes = Vec::new();
    if let Some(p) = &pose {
        notes.extend(header_note(p));
    }
    if !layout.ignored.is_empty() {
        notes.push(format!(
            "left out {} image{} that fit no stream of two or more: {}",
            layout.ignored.len(),
            if layout.ignored.len() == 1 { "" } else { "s" },
            name_some(layout.ignored_paths())
        ));
    }

    let (mut readings, truncated) = layout.readings();
    if truncated {
        notes.push(
            "the file names allow more readings than were considered; the draft and the \
             alternatives are the most plausible ones"
                .to_string(),
        );
    }
    // The pose-count veto (S6): a reading that cannot pair with as many
    // poses as the file has is dropped, unless it would drop every reading.
    if let Some(p) = &pose {
        let (kept, dropped): (Vec<Reading>, Vec<Reading>) =
            readings.into_iter().partition(|r| r.fits_poses(p.count));
        if kept.is_empty() {
            notes.push(format!(
                "no reading of the file names has {} views, as many as the pose file has poses",
                p.count
            ));
            readings = dropped;
        } else {
            if !dropped.is_empty() {
                let ruled_out: Vec<String> = dropped
                    .iter()
                    .map(|r| layout.summary(r, &layout.camera_ids(r)))
                    .collect();
                notes.push(format!(
                    "the pose file's {} poses rule out {}: {}",
                    p.count,
                    if dropped.len() == 1 {
                        "one reading".to_string()
                    } else {
                        format!("{} readings", dropped.len())
                    },
                    ruled_out.join("; ")
                ));
            }
            readings = kept;
        }
    }
    if readings.len() > MAX_READINGS {
        notes.push(format!(
            "{} readings fit the file names; the draft and the next {} are listed",
            readings.len(),
            MAX_READINGS - 1
        ));
        readings.truncate(MAX_READINGS);
    }

    let ambiguous = readings.len() > 1;
    let mut drafts = readings
        .iter()
        .map(|reading| draft(&layout, reading, pose.as_ref(), facts, &listing, ambiguous));
    // `Layout::readings` yields at least the one reading of every stream.
    let Some(first) = drafts.next() else {
        return Err(SniffError::NoCameras(root.to_path_buf()));
    };
    let alternatives: Vec<SniffAlternative> = drafts
        .map(|d| SniffAlternative::new(d.summary, d.spec))
        .collect();
    if ambiguous {
        notes.push(format!(
            "cameras: the file names fit {} readings; the draft is the first ({}), the \
             alternatives are the others",
            alternatives.len() + 1,
            first.summary
        ));
    }
    notes.extend(first.notes);
    Ok(SniffReport {
        spec: first.spec,
        alternatives,
        notes,
    })
}

/// A reading written as a manifest.
struct Draft {
    spec: DatasetSpec,
    summary: String,
    /// Notes about this reading's pairing.
    notes: Vec<String>,
}

fn draft(
    layout: &Layout<'_>,
    reading: &Reading,
    pose: Option<&PoseFile>,
    facts: Option<PoseFacts>,
    listing: &BTreeSet<String>,
    ambiguous: bool,
) -> Draft {
    let ids = layout.camera_ids(reading);
    let summary = layout.summary(reading, &ids);
    let cameras: Vec<CameraSource> = reading
        .cameras
        .iter()
        .zip(&ids)
        .map(|(cam, id)| {
            let mut source = CameraSource::new(id.clone(), layout.pattern(&cam.target, listing));
            source.laser_images = cam.laser.as_ref().map(|l| layout.pattern(l, listing));
            source
        })
        .collect();

    let mut unresolved: Vec<String> = Vec::new();
    let mut notes = Vec::new();
    if ambiguous {
        unresolved.push("cameras".to_string());
    }

    // Topology: the most likely problem type from the camera count, the
    // laser frames and the poses; flagged when the choice is genuinely
    // ambiguous (several cameras without poses can be a rig or independent
    // single-camera calibrations). A single camera's sensor (straight or
    // tilted) is part of the calibration config, not the topology.
    let n = cameras.len();
    let has_poses = pose.is_some();
    let lasers = reading.cameras.iter().filter(|c| c.laser.is_some()).count();
    let (topology, topology_open) = if lasers == 0 {
        match (n, has_poses) {
            (1, true) => (ProblemKind::SingleCamHandeye, false),
            (1, false) => (ProblemKind::PlanarIntrinsics, false),
            (_, true) => (ProblemKind::RigHandeye, false),
            (_, false) => (ProblemKind::RigExtrinsics, true),
        }
    } else if lasers == n {
        match (n, has_poses) {
            (1, false) => (ProblemKind::LaserlineDevice, false),
            (_, true) => (ProblemKind::RigHandeyeLaserline, false),
            // A rig's laser planes need its robot poses and an upstream
            // hand-eye calibration, which the folder does not hold.
            (_, false) => (ProblemKind::RigLaserlineDevice, true),
        }
    } else if has_poses {
        (ProblemKind::RigHandeyeLaserline, true)
    } else {
        (ProblemKind::RigLaserlineDevice, true)
    };

    let pose_pairing = match pairing::choose(layout, reading, &ids, facts) {
        Pairing::NotNeeded => None,
        Pairing::Chosen(pairing, note) => {
            notes.extend(note);
            Some(pairing)
        }
        Pairing::Open(why) => {
            unresolved.push("pose_pairing".to_string());
            notes.push(format!("pose_pairing: {why}"));
            None
        }
    };

    let (robot_poses, pose_convention) = match pose {
        None => (None, None),
        Some(p) => {
            let (source, convention) = pose_draft(p, &mut unresolved);
            (Some(source), convention)
        }
    };

    // Target geometry is never inferable from images alone.
    let target = TargetSpec::Chessboard {
        rows: 0,
        cols: 0,
        square_size_m: 0.0,
        measure_blur: false,
    };
    unresolved.push("target".to_string());

    if topology_open {
        unresolved.push("topology".to_string());
    }

    let spec = DatasetSpec {
        version: 1,
        cameras,
        target,
        detector: None,
        robot_poses,
        laser: None,
        upstream_calibration: None,
        topology,
        pose_pairing,
        pose_convention,
        unresolved,
        description: Some(
            "auto-generated by sniff_folder — review and clear _unresolved before running"
                .to_string(),
        ),
    };
    Draft {
        spec,
        summary,
        notes,
    }
}

/// The pose source and convention drafted for the pose file `p`, its open
/// fields pushed onto `unresolved`.
///
/// What the file's structure or header decides is set; what it only
/// suggests is pre-filled and left open for a person to confirm: the
/// transform direction always, the translation units always (guessed from
/// the values' size), the rotation format unless it is a matrix or a
/// quaternion named by its columns. A header that does not map leaves the
/// columns and the whole convention open.
fn pose_draft(
    p: &PoseFile,
    unresolved: &mut Vec<String>,
) -> (RobotPoseSource, Option<PoseConvention>) {
    let mut source = RobotPoseSource::new(p.rel.clone(), p.format);
    let open = |unresolved: &mut Vec<String>, fields: &[&str]| {
        unresolved.extend(fields.iter().map(|f| format!("pose_convention.{f}")));
    };
    let convention = match &p.header {
        PoseHeader::Fixed => {
            // The matrix formats fix the rotation format; the transform
            // direction and the units are pre-filled with the KUKA/UR
            // defaults for confirmation.
            open(unresolved, &["transform", "translation_units"]);
            Some(PoseConvention::new(
                TransformConvention::TBaseTcp,
                RotationFormat::Matrix4x4RowMajor,
                TranslationUnits::M,
            ))
        }
        PoseHeader::MatrixField { field, units } => {
            source.matrix_field = Some(field.clone());
            open(unresolved, &["transform", "translation_units"]);
            Some(PoseConvention::new(
                TransformConvention::TBaseTcp,
                RotationFormat::Matrix4x4RowMajor,
                *units,
            ))
        }
        PoseHeader::Columns(mapped) => {
            source.columns = Some(mapped.map.clone());
            if mapped.decided {
                open(unresolved, &["transform", "translation_units"]);
            } else {
                open(
                    unresolved,
                    &["transform", "rotation_format", "translation_units"],
                );
            }
            Some(PoseConvention::new(
                TransformConvention::TBaseTcp,
                mapped.rotation,
                mapped.units,
            ))
        }
        PoseHeader::Unmapped(_) => {
            unresolved.push("robot_poses.columns".to_string());
            unresolved.push("pose_convention".to_string());
            None
        }
    };
    (source, convention)
}

/// What the pose file's header told the draft, for the person reviewing
/// it.
fn header_note(p: &PoseFile) -> Option<String> {
    let path = rel_string(&p.rel);
    match &p.header {
        PoseHeader::Fixed => None,
        PoseHeader::Unmapped(why) => Some(format!(
            "robot_poses.columns: {path} {why}; map its columns by hand"
        )),
        PoseHeader::Columns(mapped) => Some(format!(
            "robot_poses.columns: read from the header of {path}; pose_convention is \
             pre-filled ({}, {}) for you to confirm",
            rotation_words(mapped.rotation),
            units_words(mapped.units)
        )),
        PoseHeader::MatrixField { field, units } => Some(format!(
            "robot_poses.matrix_field: each pose of {path} is the 4×4 matrix under {field:?}; \
             pose_convention is pre-filled ({}) for you to confirm",
            units_words(*units)
        )),
    }
}

fn rotation_words(format: RotationFormat) -> &'static str {
    match format {
        RotationFormat::QuatXyzw | RotationFormat::QuatWxyz => "a quaternion",
        RotationFormat::EulerZyxDeg => "Z-Y-X Euler angles in degrees",
        RotationFormat::AxisAngleRad => "a rotation vector in radians",
        _ => "the rotation as named",
    }
}

fn units_words(units: TranslationUnits) -> &'static str {
    match units {
        TranslationUnits::Mm => "translations in millimetres, from their size",
        _ => "translations in metres, from their size",
    }
}

/// The first few of `paths`, and how many more there are.
fn name_some<'a>(paths: impl Iterator<Item = &'a str>) -> String {
    let all: Vec<&str> = paths.collect();
    let mut text = all
        .iter()
        .take(NOTE_PATHS)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    if all.len() > NOTE_PATHS {
        text.push_str(&format!(" and {} more", all.len() - NOTE_PATHS));
    }
    text
}

/// What a walk of the root finds.
#[derive(Default)]
struct Files {
    images: Vec<ImageFile>,
    /// Every other regular file, relative to the root.
    others: Vec<PathBuf>,
    /// Dot-files (`/`-separated, relative to the root): never images of a
    /// camera, but a glob can match them.
    hidden: Vec<String>,
}

/// `path` as a `/`-separated string.
fn rel_string(path: &Path) -> String {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Recursively collect image files, every other regular file and the
/// dot-files, skipping dot-directories and symlink cycles. Paths are stored
/// relative to `root`.
fn walk(
    dir: &Path,
    root: &Path,
    visited: &mut std::collections::HashSet<PathBuf>,
    files: &mut Files,
) -> Result<(), SniffError> {
    let entries = std::fs::read_dir(dir).map_err(|source| SniffError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    // Sorted: which of a symlinked directory and its target is walked (and
    // recorded) first must not depend on the filesystem's listing order.
    let mut entries = entries
        .collect::<Result<Vec<_>, _>>()
        .map_err(|source| SniffError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let name = entry.file_name();
        let hidden = name.to_string_lossy().starts_with('.');
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| SniffError::Io {
            path: path.clone(),
            source,
        })?;
        let is_symlink = file_type.is_symlink();
        if file_type.is_dir() || (is_symlink && path.is_dir()) {
            if hidden {
                continue; // .git, .detections, hidden folders
            }
            let Ok(canon) = std::fs::canonicalize(&path) else {
                continue;
            };
            if visited.insert(canon) {
                walk(&path, root, visited, files)?;
            }
        } else if file_type.is_file() || (is_symlink && path.is_file()) {
            let rel = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
            if hidden {
                files.hidden.push(rel_string(&rel)); // .DS_Store, ._img.png
                continue;
            }
            match path.extension().and_then(|e| e.to_str()) {
                Some(raw_ext) if is_image_ext(raw_ext) => files
                    .images
                    .push(ImageFile::new(rel_string(&rel), raw_ext.to_string())),
                _ => files.others.push(rel),
            }
        }
    }
    Ok(())
}

fn is_image_ext(ext: &str) -> bool {
    let lower = ext.to_ascii_lowercase();
    IMAGE_EXTS.contains(&lower.as_str())
}

/// A detected robot-pose file.
struct PoseFile {
    rel: PathBuf,
    format: RobotPoseFormat,
    count: usize,
    /// What its header (a tabular file's) says.
    header: PoseHeader,
}

/// Find and classify a robot-pose file among the non-image files. A file is
/// a pose candidate only if its name contains `pose` (case-insensitive) —
/// this deliberately excludes `*.json` exports, `dataset.toml` manifests,
/// and other numeric sidecars. Candidates are tried in lexicographic order;
/// any that is not readable UTF-8 text (e.g. a binary `pose_cache.npy`) is
/// skipped in favor of the next, since the name match is only heuristic.
fn detect_pose_file(root: &Path, others: &[PathBuf]) -> Option<PoseFile> {
    let mut candidates: Vec<&PathBuf> = others
        .iter()
        .filter(|rel| {
            rel.file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase().contains("pose"))
                .unwrap_or(false)
        })
        .collect();
    candidates.sort();

    for rel in candidates {
        // Skip binary / unreadable sidecars rather than aborting the sniff.
        let Ok(contents) = std::fs::read_to_string(root.join(rel)) else {
            continue;
        };
        let nonempty: Vec<&str> = contents.lines().filter(|l| !l.trim().is_empty()).collect();
        if nonempty.is_empty() {
            continue;
        }
        let ext = rel
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        let format = match ext.as_str() {
            "csv" => RobotPoseFormat::Csv,
            "json" => RobotPoseFormat::Json,
            "jsonl" => RobotPoseFormat::Jsonl,
            // Headerless text: a 16-float first line is a row-major 4x4 export.
            _ if is_rowmajor4x4_line(nonempty.first().copied().unwrap_or("")) => {
                RobotPoseFormat::Rowmajor4x4
            }
            _ if counted4x4_count(&contents).is_some() => RobotPoseFormat::Counted4x4,
            _ if nonempty[0].contains(',') => RobotPoseFormat::Csv,
            _ => continue,
        };

        // The pose count drives by-index pairing and the pose-count veto.
        // For rowmajor4x4 each non-empty line is one pose; for CSV the
        // header row is not a pose; for JSON count array elements when valid
        // JSON array.
        let (count, header) = match format {
            RobotPoseFormat::Rowmajor4x4 => (nonempty.len(), PoseHeader::Fixed),
            RobotPoseFormat::Counted4x4 => {
                (counted4x4_count(&contents).unwrap_or(0), PoseHeader::Fixed)
            }
            RobotPoseFormat::Csv => (
                nonempty.len().saturating_sub(1),
                header::read_csv(&contents),
            ),
            RobotPoseFormat::Json => match serde_json::from_str::<serde_json::Value>(&contents) {
                Ok(serde_json::Value::Array(arr)) => (arr.len(), header::read_json(&arr)),
                _ => continue,
            },
            RobotPoseFormat::Jsonl => {
                // A line that is not JSON ends what is read; the runner
                // names it when it reads the file.
                let values: Vec<serde_json::Value> = nonempty
                    .iter()
                    .map_while(|line| serde_json::from_str(line).ok())
                    .collect();
                (nonempty.len(), header::read_json(&values))
            }
        };

        return Some(PoseFile {
            rel: rel.clone(),
            format,
            count,
            header,
        });
    }

    None
}

/// The matrix count of a `counted4x4` file: a leading integer `n` followed
/// by exactly `16 n` floats. `None` for any other content.
fn counted4x4_count(contents: &str) -> Option<usize> {
    let mut tokens = contents.split_whitespace();
    let count: usize = tokens.next()?.parse().ok()?;
    let expected = count.checked_mul(16)?;
    let mut values = 0usize;
    for token in tokens {
        let v: f64 = token.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        values += 1;
    }
    (count > 0 && values == expected).then_some(count)
}

/// Is this line 16 whitespace-separated floats (a flattened row-major 4x4)?
fn is_rowmajor4x4_line(line: &str) -> bool {
    let fields: Vec<&str> = line.split_whitespace().collect();
    fields.len() == 16 && fields.iter().all(|f| f.parse::<f64>().is_ok())
}

#[cfg(test)]
mod tests;
