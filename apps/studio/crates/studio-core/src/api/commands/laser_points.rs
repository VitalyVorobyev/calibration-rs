//! What a rig's calibrated lasers measure, as 3D points in the rig frame
//! with the crossings of their lines: of the target in a view of the
//! calibration (`laser_snap`), and of any object in one laser image per
//! camera (`object_snap`). The points are blobs; nothing is stored.

use nalgebra::Point2;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vision_calibration::analysis::{
    self, CrossingOptions, LaserCrossing, LaserLine, QualityThresholds,
};
use vision_calibration::core::{
    CalibratedRig, PointCovariance, Pt3, Uncertainty, UncertaintyUnavailable,
};
use vision_calibration::dataset::{DatasetSpec, LaserScanAxis};
use vision_calibration::mvg;
use vision_calibration::mvg::laser::{LaserObservation, triangulate_laser};
use vision_calibration::mvg::types::Captures;
use vision_calibration::project::{RunInputs, RunSource};

use crate::api::{Ctx, StudioError};
use crate::blobs::{BlobRef, BlobStore};
use crate::line_finder::{Image, LaserSide, Scan, Settings, Surface, find};
use crate::runs::{ResolvedRun, RunRef, resolve, slash};
use crate::scope::UserPath;
use crate::{images, planes};

/// View `view` of a rig laser run (`rig_laserline_device`,
/// `rig_handeye_laserline`) as its lasers measure the target: every laser
/// line's points in the rig frame, their heights against the target's pose,
/// and the distance of every two lines where they cross. No image is read.
/// `invalid`, in the library's words, for another workflow's run, a view the
/// run does not have, or an export that lacks what the measurement needs.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaserSnapArgs {
    pub run: RunRef,
    /// The view, by index in the export's `rig_se3_target`.
    pub view: usize,
}

/// A view of a calibration as its lasers measure it.
#[derive(Debug, Serialize, JsonSchema)]
pub struct CalibrationSnap {
    /// The laser lines, in camera order: how many of the points each has.
    pub lines: Vec<SnapLine>,
    /// Every line's points, one line after the other: little-endian `f32`
    /// `x, y, z`, metres, rig frame.
    pub positions: BlobRef,
    /// The height the laser reads at each point against the target's pose:
    /// one little-endian `f32` per point, metres, positive toward the
    /// camera.
    pub heights: BlobRef,
    /// Where two lines cross, by their cameras.
    pub crossings: Vec<LaserCrossing>,
    /// What a crossing's distance is held to.
    pub limits: CrossingLimits,
}

/// One laser line of a snap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct SnapLine {
    pub camera: usize,
    /// Its points, in order along the line.
    pub points: usize,
}

/// The run's quality thresholds on crossings; the project's for a run
/// without a record of its own.
#[derive(Debug, Serialize, JsonSchema)]
pub struct CrossingLimits {
    /// Metres; absent when none is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warn_m: Option<f64>,
    /// Metres; absent when none is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fail_m: Option<f64>,
    /// A crossing seen nearer than this to the laser's mirror reflection,
    /// degrees, is not judged.
    pub min_mirror_angle_deg: f64,
}

pub fn laser_snap(ctx: &Ctx, args: LaserSnapArgs) -> Result<CalibrationSnap, StudioError> {
    let resolved = resolve(ctx, &args.run)?;
    let run = ctx.runs.get(ctx, &args.run)?;
    let snap = analysis::laser_snap(run.cameras()?, args.view, &CrossingOptions::default())
        .map_err(|e| StudioError::invalid(e.to_string()))?;
    let thresholds = match inputs(&resolved) {
        Some(inputs) => inputs.quality,
        None => resolved.project.spec().quality.unwrap_or_default(),
    };
    let heights: Vec<f32> = snap
        .lines
        .iter()
        .flat_map(|line| line.height_m.iter().map(|h| *h as f32))
        .collect();
    Ok(CalibrationSnap {
        lines: snap
            .lines
            .iter()
            .map(|line| SnapLine {
                camera: line.camera,
                points: line.points.len(),
            })
            .collect(),
        positions: positions(ctx, snap.lines.iter().map(|line| line.points.as_slice())),
        heights: floats(ctx, &heights),
        crossings: snap.crossings,
        limits: limits(&thresholds),
    })
}

/// One laser image per camera of any object, measured by the run's
/// calibration: each laser's line is found in its camera's image, its
/// points measured in the rig frame, and every two lines compared where they
/// cross. The images are read as the calibration read its own: a camera's
/// region of interest and the lasers' scan axis are those the run was made
/// with (the project's, for an imported run). The object is taken to be
/// bare: no cover is corrected for. Nothing is stored. `invalid` for a run
/// without laser planes, a camera the run does not have or that is named
/// twice, and an image of another size than the camera's.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectSnapArgs {
    pub run: RunRef,
    pub images: Vec<SnapImage>,
}

/// One camera's laser image.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SnapImage {
    /// The camera, by index in the run's export.
    pub camera: usize,
    pub path: UserPath,
}

/// An object as the rig's lasers measure it.
#[derive(Debug, Serialize, JsonSchema)]
pub struct ObjectSnap {
    /// The laser line of each image, in camera order; one with no points is
    /// an image no line was found in.
    pub lines: Vec<SnapLine>,
    /// Every line's points, as `CalibrationSnap.positions`.
    pub positions: BlobRef,
    /// Where two lines cross, by their cameras, each line fitted there with
    /// a parabola. Their mirror angles are not known.
    pub crossings: Vec<LaserCrossing>,
}

pub fn object_snap(ctx: &Ctx, args: ObjectSnapArgs) -> Result<ObjectSnap, StudioError> {
    let resolved = resolve(ctx, &args.run)?;
    let run = ctx.runs.get(ctx, &args.run)?;
    let calibration = run.cameras()?;
    let lasers = calibration.laser_planes_cam();
    if lasers.is_empty() {
        return Err(StudioError::invalid(
            "the run has no laser planes: only a laser calibration measures laser images",
        ));
    }
    // Without its covariance: no σ of the points is shown, and theirs grows
    // with the square of their number.
    let rig = CalibratedRig::new(
        calibration.camera_params(),
        calibration.cam_se3_rig(),
        Uncertainty::Unavailable {
            reason: UncertaintyUnavailable::NotComputed,
        },
    )
    .and_then(|rig| rig.with_laser_planes(lasers.into_iter().map(Some).collect()))
    .map_err(|e| StudioError::invalid(e.to_string()))?;
    let reader = ImageReader::new(&resolved, rig.num_cameras())?;

    let mut requests: Vec<(usize, &SnapImage)> = args.images.iter().enumerate().collect();
    requests.sort_by_key(|(_, image)| image.camera);
    for (at, image) in &requests {
        let refuse =
            |why: String| Err(StudioError::invalid(why).on_field(format!("images[{at}].camera")));
        let camera = image.camera;
        if camera >= rig.num_cameras() {
            return refuse(format!(
                "camera {camera} out of range: the run has {} cameras",
                rig.num_cameras()
            ));
        }
        if requests.iter().filter(|(_, i)| i.camera == camera).count() > 1 {
            return refuse(format!("camera {camera} has two images"));
        }
    }
    let lines = requests
        .into_iter()
        .map(|(_, image)| {
            let path = ctx.scope.existing_file(&image.path)?;
            let pixels = reader.line(image.camera, &path)?;
            Ok(LaserLine::new(
                image.camera,
                measure(&rig, image.camera, &pixels)?,
            ))
        })
        .collect::<Result<Vec<_>, StudioError>>()?;
    let crossings = analysis::laser_crossings(&lines, &CrossingOptions::curved())
        .map_err(|e| StudioError::invalid(e.to_string()))?;
    Ok(ObjectSnap {
        lines: lines
            .iter()
            .map(|line| SnapLine {
                camera: line.camera,
                points: line.points.len(),
            })
            .collect(),
        positions: positions(ctx, lines.iter().map(|line| line.points.as_slice())),
        crossings,
    })
}

/// The points of camera `camera`'s laser line at `pixels`, rig frame. A
/// pixel whose ray does not meet the laser's sheet has none, as in a
/// calibration snap; one call per pixel tells which.
fn measure(
    rig: &CalibratedRig,
    camera: usize,
    pixels: &[[f64; 2]],
) -> Result<Vec<Pt3>, StudioError> {
    // The points do not depend on it.
    let noise =
        PointCovariance::isotropic(1.0).map_err(|e| StudioError::internal(e.to_string()))?;
    let mut points = Vec::with_capacity(pixels.len());
    for pixel in pixels {
        let seen = LaserObservation::new(0, camera, Point2::from(*pixel), noise);
        match triangulate_laser(rig, Captures::Rig, &[seen]) {
            Ok(found) => points.extend(found.points.iter().map(|p| p.point)),
            Err(mvg::Error::Degenerate { .. } | mvg::Error::Numerical { .. }) => {}
            Err(e) => return Err(StudioError::invalid(e.to_string())),
        }
    }
    Ok(points)
}

/// Reads laser images as the run's calibration read its own.
struct ImageReader {
    dataset: DatasetSpec,
    /// Each camera's image size, where the run states it.
    sizes: Vec<Option<[u32; 2]>>,
    scan: Scan,
}

impl ImageReader {
    fn new(run: &ResolvedRun, cameras: usize) -> Result<Self, StudioError> {
        let dataset = match inputs(run) {
            Some(inputs) => inputs.dataset.clone(),
            None => run.project.dataset()?,
        };
        if dataset.cameras.len() != cameras {
            return Err(StudioError::invalid(format!(
                "the run has {cameras} cameras and the project's dataset {}, so their regions \
                 of interest are not known",
                dataset.cameras.len()
            )));
        }
        let summary = run.info.summary();
        Ok(Self {
            sizes: (0..cameras)
                .map(|c| summary.and_then(|s| s.cameras.get(c)?.image_size))
                .collect(),
            scan: match dataset.laser.unwrap_or_default().scan_axis {
                LaserScanAxis::Cols => Scan::Columns,
                LaserScanAxis::Rows => Scan::Rows,
            },
            dataset,
        })
    }

    /// The pixels of the laser's line in camera `camera`'s image at `path`.
    fn line(&self, camera: usize, path: &std::path::Path) -> Result<Vec<[f64; 2]>, StudioError> {
        let refuse = |why: String| {
            let name = path.display();
            Err(StudioError::invalid(format!("{name}: {why}")).at(slash(path)))
        };
        let mut image = images::decode(path)?;
        let (width, height) = (image.width(), image.height());
        if let Some([x, y, w, h]) = self.dataset.cameras[camera].roi_xywh {
            let inside = x.checked_add(w).is_some_and(|right| right <= width)
                && y.checked_add(h).is_some_and(|bottom| bottom <= height);
            if !inside {
                return refuse(format!(
                    "camera {camera}'s region {w}×{h} at ({x}, {y}) is not inside the \
                     {width}×{height} image"
                ));
            }
            image = image.crop_imm(x, y, w, h);
        } else if let Some([w, h]) = self.sizes[camera]
            && (width, height) != (w, h)
        {
            return refuse(format!(
                "the image is {width}×{height} and camera {camera} was calibrated at {w}×{h}"
            ));
        }
        // As the detectors read an image.
        let gray = image.to_luma8();
        let gray = Image::new(gray.width() as usize, gray.height() as usize, gray.as_raw())
            .ok_or_else(|| StudioError::internal("an image without all of its bytes"))?;
        // On a surface of any shape no second line is looked for, so the
        // laser's side says nothing.
        let mut settings = Settings::new(self.scan, LaserSide::Unknown);
        settings.surface = Surface::Any;
        Ok(find(gray, &settings)
            .iter()
            .filter(|p| p.is_line())
            .map(|p| [p.x, p.y])
            .collect())
    }
}

/// What the run was calibrated from; `None` for one the project did not
/// calibrate.
fn inputs(run: &ResolvedRun) -> Option<&RunInputs> {
    match &run.info.record()?.source {
        RunSource::Calibrated(calibrated) => Some(&calibrated.inputs),
        _ => None,
    }
}

fn limits(thresholds: &QualityThresholds) -> CrossingLimits {
    CrossingLimits {
        warn_m: thresholds.laser_crossing_warn_m,
        fail_m: thresholds.laser_crossing_fail_m,
        min_mirror_angle_deg: thresholds.min_mirror_angle_deg,
    }
}

/// `lines` one after the other as a blob of coordinates.
fn positions<'a>(ctx: &Ctx, lines: impl Iterator<Item = &'a [Pt3]>) -> BlobRef {
    let coordinates: Vec<f32> = lines
        .flatten()
        .flat_map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    floats(ctx, &coordinates)
}

/// `values` as a blob, named by its content.
fn floats(ctx: &Ctx, values: &[f32]) -> BlobRef {
    let bytes = planes::f32_bytes(values);
    let id = BlobStore::id(&[b"laser_points", &bytes]);
    ctx.blobs.put(id, planes::F32_MEDIA_TYPE, bytes)
}
