//! The second stage of a laser rig's calibration, drafted from the first:
//! `draft_laser_project` answers the project that fits each camera's laser
//! plane over a finished rig hand-eye run, for the user to complete.
//! It writes nothing; `create_project` checks the edited spec and writes it.

use std::path::{Component, Path, PathBuf};

use nalgebra::{Isometry3, Point2};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vision_calibration::analysis::QualityThresholds;
use vision_calibration::common::RigLaserlineView;
use vision_calibration::dataset::{DatasetSpec, LaserExtractionSpec, LaserScatter, ProblemKind};
use vision_calibration::dataset_runner::ConfigPatch;
use vision_calibration::project::{DatasetSource, Project, ProjectSpec, RunInputs, RunSource};
use vision_calibration::rig_handeye::RigHandeyeExport;
use vision_calibration::rig_laserline_device::{
    RigLaserlineDataset, RigLaserlineDeviceInput, RigLaserlineDeviceProblem,
};
use vision_calibration::session::ProblemType;

use super::laser_images;
use super::project::display_name;
use crate::api::{Ctx, ErrorKind, StudioError};
use crate::runs::{ResolvedRun, RunRef, resolve, slash};
use crate::scope::UserPath;

/// How far outside the pattern a drafted project keeps laser points, metres:
/// the margin of the book's recipe for a pattern on a display.
const TARGET_MARGIN_M: f64 = 0.003;

/// Two lasers' lines farther apart than this where they cross, metres, are
/// worth a look, and farther than the second one no calibration to use.
const LASER_CROSSING_WARN_M: f64 = 1e-4;
const LASER_CROSSING_FAIL_M: f64 = 2e-4;

/// The drafted changes to the workflow's configuration: each laser's sheet
/// may be bent and have a shape beyond the bend, and points off its line are
/// left aside. That loss is only
/// safe together with the bend: without one it takes the ends of an arc for
/// wrong points.
const CONFIG: &str = r#"
[optimize]
laser_residual_type = "line_dist_normalized"
estimate_bend = true
estimate_shape = true
laser_loss = { kind = "arctan", scale = 0.09 }
"#;

/// The project that calibrates the lasers of the rig hand-eye run `run` of
/// the project in `dir` (workflow `rig_laserline_device`, the run's export
/// its `upstream_calibration`), as a draft: nothing is written. The target,
/// cameras, robot poses and exclusions are those the run was made with.
/// Each camera's laser images are looked for by the name and folder of its
/// target images and left out where none are found. The lasers' apexes
/// (`laser_apexes_cam`) are the user's to add. `invalid` (on `run`) for a
/// run that is not a rig hand-eye calibration made in the project; `io` for
/// one without its export.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DraftLaserProjectArgs {
    pub dir: UserPath,
    pub run: String,
}

/// A drafted laser project.
#[derive(Debug, Serialize, JsonSchema)]
pub struct LaserProjectDraft {
    /// A folder for it that does not exist yet: beside the source project
    /// when that lies inside a root, else inside the source project.
    pub dir: String,
    /// The folder the dataset's relative paths resolve against, absolute:
    /// the source project's. `spec` names it relative to `dir`.
    pub data_root: String,
    /// The definition to complete and give to `create_project`.
    pub spec: ProjectSpec,
    /// The cameras, in manifest order.
    pub cameras: Vec<LaserDraftCamera>,
    /// Where the laser lines scatter on the target's cover, as the run
    /// states it: `pattern` needs the lasers' apexes. Absent without a
    /// cover.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub laser_scatter: Option<LaserScatter>,
    /// Why the library would refuse the run as an upstream calibration,
    /// whatever the draft says (a cover that does not state where the laser
    /// lines scatter); absent when it takes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
}

/// A camera of a [`LaserProjectDraft`].
#[derive(Debug, Serialize, JsonSchema)]
pub struct LaserDraftCamera {
    pub id: String,
    /// The target images its pattern matches.
    pub target_frames: usize,
    /// The laser images the drafted pattern matches; 0 when none were found
    /// and the draft names none.
    pub laser_frames: usize,
}

pub fn draft_laser_project(
    ctx: &Ctx,
    args: DraftLaserProjectArgs,
) -> Result<LaserProjectDraft, StudioError> {
    let run = RunRef {
        dir: args.dir,
        id: args.run,
    };
    let resolved = resolve(ctx, &run)?;
    let inputs = handeye_inputs(&resolved)?;
    let export = ctx.runs.get(ctx, &run)?;
    let export: RigHandeyeExport = serde_json::from_value(export.export.clone()).map_err(|e| {
        StudioError::new(ErrorKind::Parse, e.to_string()).at(slash(&resolved.export))
    })?;

    // Canonical, as the run's export is, so a path between them is the one
    // the file system follows.
    let data_root = ctx.scope.check(&resolved.project.data_root()?)?;
    let dir = new_folder(ctx, resolved.project.dir())?;

    let mut dataset = inputs.dataset.clone();
    ctx.scope.check_dataset(&dataset, &data_root)?;
    let found = laser_images::find(ctx, &dataset, &data_root)?;
    let cameras = dataset
        .cameras
        .iter_mut()
        .zip(found)
        .map(|(camera, found)| {
            let (laser_images, laser_frames) = found.laser.unzip();
            camera.laser_images = laser_images;
            LaserDraftCamera {
                id: camera.id.clone(),
                target_frames: found.target_frames,
                laser_frames: laser_frames.unwrap_or(0),
            }
        })
        .collect();
    second_stage(&mut dataset, relative(&data_root, &resolved.export));

    let mut spec = ProjectSpec::new(DatasetSource::inline(relative(&dir, &data_root), dataset));
    spec.name = Some(format!("{} lasers", display_name(&resolved.project)));
    spec.device = resolved.project.spec().device.clone();
    spec.config = ConfigPatch::from_toml_str(CONFIG)
        .map_err(|e| StudioError::internal(format!("the drafted configuration: {e}")))?;
    spec.quality = Some(quality());
    spec.exclude = inputs.exclusions.clone();

    Ok(LaserProjectDraft {
        dir: slash(&dir),
        data_root: slash(&data_root),
        spec,
        cameras,
        laser_scatter: export.laser_scatter,
        refused: refusal(&export),
    })
}

/// The library's quality limits with a check it leaves off by default: how far
/// apart two lasers' lines are where they cross on the target.
fn quality() -> QualityThresholds {
    let mut quality = QualityThresholds::default();
    quality.laser_crossing_warn_m = Some(LASER_CROSSING_WARN_M);
    quality.laser_crossing_fail_m = Some(LASER_CROSSING_FAIL_M);
    quality
}

/// Gives the new project `project` the detections stored by the project whose
/// run it is calibrated over: both look at the same target images, and
/// finding a target can take minutes. The entries are named by their image's
/// content and detector, so one that does not apply is never read. Only a
/// saving of time: what cannot be copied is detected again.
pub(super) fn take_detections(ctx: &Ctx, project: &Project) {
    let copy = || -> Option<()> {
        let upstream = project.dataset().ok()?.upstream_calibration?;
        let export = project.data_root().ok()?.join(upstream);
        let export = ctx.scope.check(&export).ok()?;
        // <project>/runs/<run>/<export>
        let source = Project::open(export.ancestors().nth(3)?).ok()?;
        let from = ctx.scope.check(&source.detection_cache_dir()).ok()?;
        let to = project.detection_cache_dir();
        if from == to {
            return None;
        }
        std::fs::create_dir_all(&to).ok()?;
        for entry in std::fs::read_dir(from).ok()?.flatten() {
            let name = entry.file_name();
            let target = to.join(&name);
            if !entry.file_type().is_ok_and(|kind| kind.is_file())
                || Path::new(&name).extension().is_none_or(|e| e != "json")
                || target.exists()
            {
                continue;
            }
            // Whole or not at all, as the cache writes its own.
            let part = target.with_extension("part");
            if std::fs::copy(entry.path(), &part).is_err()
                || std::fs::rename(&part, &target).is_err()
            {
                let _ = std::fs::remove_file(&part);
            }
        }
        Some(())
    };
    let _ = copy();
}

/// What `run` was calibrated from, when it is a rig hand-eye calibration
/// its project made. The second stage has to describe the target, the
/// detector, the robot and the pairing as the first did, so they come from
/// the run's record and not from the project, which may have changed since;
/// an imported export has no such record.
fn handeye_inputs(run: &ResolvedRun) -> Result<&RunInputs, StudioError> {
    let refuse = |why: String| Err(StudioError::invalid(why).on_field("run"));
    let id = &run.info.id;
    let kind = run.info.summary().map(|s| s.kind);
    if kind != Some(ProblemKind::RigHandeye) {
        return refuse(format!(
            "{id} is not a rig hand-eye calibration: laser planes are calibrated over one"
        ));
    }
    match run.info.record().map(|record| &record.source) {
        Some(RunSource::Calibrated(calibrated)) => Ok(&calibrated.inputs),
        _ => refuse(format!(
            "{id} was not calibrated in this project, so it has no record of the target, the \
             cameras and the robot poses it was made from"
        )),
    }
}

/// `dataset`, a rig hand-eye manifest, as the manifest of the laser planes
/// over the calibration at `upstream`.
fn second_stage(dataset: &mut DatasetSpec, upstream: PathBuf) {
    dataset.topology = ProblemKind::RigLaserlineDevice;
    dataset.upstream_calibration = Some(upstream);
    // The cover comes with the upstream calibration; stating it is refused.
    dataset.target_cover = None;
    let mut laser = LaserExtractionSpec::default();
    laser.target_margin_m = Some(TARGET_MARGIN_M);
    dataset.laser = Some(laser);
}

/// Why the library refuses `export` as an upstream calibration, in its own
/// words: its check of a run's input, on a view with one laser point per
/// camera in place of the images' own. A run makes that check only after
/// detecting every image.
fn refusal(export: &RigHandeyeExport) -> Option<String> {
    let cameras = export.cameras.len();
    let view = RigLaserlineView::new(
        vec![None; cameras],
        vec![Some(vec![Point2::origin()]); cameras],
    );
    let pose = export.rig_se3_target.first().copied();
    let input = || {
        let upstream =
            export.to_upstream_calibration(vec![pose.unwrap_or_else(Isometry3::identity)])?;
        let dataset = RigLaserlineDataset::new(vec![view], cameras)?;
        RigLaserlineDeviceProblem::validate_input(&RigLaserlineDeviceInput::new(dataset, upstream))
    };
    input().err().map(|e| e.to_string())
}

/// A folder for a project made from the one in `source`, not there yet:
/// `<source>-lasers`, numbered when taken. Inside `source` when its parent
/// folder is not served (a server opened on that project alone).
fn new_folder(ctx: &Ctx, source: &Path) -> Result<PathBuf, StudioError> {
    let name = source.file_name().map_or_else(
        || "project".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let beside = source
        .parent()
        .filter(|parent| ctx.scope.check(parent).is_ok());
    let parent = beside.unwrap_or(source);
    let free = (1..)
        .map(|n| match n {
            1 => parent.join(format!("{name}-lasers")),
            n => parent.join(format!("{name}-lasers-{n}")),
        })
        .find(|dir| dir.symlink_metadata().is_err())
        .ok_or_else(|| StudioError::internal("no free folder name"))?;
    ctx.scope.check_lexical(&free)
}

/// `to` relative to the folder `from`, `/`-separated (`.` for the folder
/// itself), both absolute and canonical; as it is when they share no file
/// system root (two Windows drives).
fn relative(from: &Path, to: &Path) -> PathBuf {
    let from: Vec<Component<'_>> = from.components().collect();
    let to_parts: Vec<Component<'_>> = to.components().collect();
    if from.first() != to_parts.first() {
        return to.to_path_buf();
    }
    let common = from
        .iter()
        .zip(&to_parts)
        .take_while(|(a, b)| a == b)
        .count();
    let up = std::iter::repeat_n("..".into(), from.len() - common);
    let down = to_parts[common..]
        .iter()
        .map(|part| part.as_os_str().to_string_lossy());
    let parts: Vec<std::borrow::Cow<'_, str>> = up.chain(down).collect();
    if parts.is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(parts.join("/"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_relative_to_a_folder_beside_above_or_at_it() {
        let path = |from: &str, to: &str| slash(&relative(Path::new(from), Path::new(to)));
        assert_eq!(path("/lib/p-lasers", "/lib/p/data"), "../p/data");
        assert_eq!(
            path("/lib/p/data", "/lib/p/runs/r/e.json"),
            "../runs/r/e.json"
        );
        assert_eq!(path("/lib/p", "/lib/p/runs/r/e.json"), "runs/r/e.json");
        assert_eq!(path("/lib/p", "/lib/p"), ".");
    }
}
