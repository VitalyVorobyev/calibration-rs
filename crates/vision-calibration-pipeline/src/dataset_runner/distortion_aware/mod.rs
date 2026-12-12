//! The distortion-aware ring-grid pass (`detector.ringgrid.distortion_aware`).
//!
//! A run that asks for it calibrates once from the plain detections,
//! re-detects each camera's images through the camera it calibrated, and
//! calibrates again: [`FirstPass`] records the first calibration and which
//! cameras were re-detected. One iteration is enough: the first calibration
//! already places each lens to within a fraction of a pixel, and a lens
//! error of that size moves a mapped marker centre by about a thousandth of
//! a pixel; what remains is the mapped detector's own floor.
//!
//! The second pass never costs the run its first result: when it fails
//! (too few usable views, a calibration that does not converge), the run's
//! result is the first calibration and [`FirstPass::second_pass_error`]
//! says why.

mod domain;

use std::path::Path;

use serde::{Deserialize, Serialize};

use vision_calibration_core::{CameraParams, Progress, RunControl};
use vision_calibration_dataset::{DatasetSpec, DetectorSpec, TargetSpec};
use vision_calibration_detect::{DetectionCache, DetectionDetail};

use super::convert_options::ConvertOptions;
use super::lens::CameraLens;
use super::{
    CachedDetection, CalibrateDatasetError, DatasetCalibration, Detection, RunError, cached_entry,
    cached_or_detected_detail, dataset_image,
};
use crate::Error;
use crate::analysis::{CheckKind, CheckStatus, QualityThresholds, assess};
use crate::common::CalibratedCameras;
use domain::{folded_pixel, unmapped_pixel};

/// The first calibration of a distortion-aware run
/// (`detector.ringgrid.distortion_aware`): each camera's calibration, and
/// whether the second pass re-detected its images through it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct FirstPass {
    /// Each camera, in camera order.
    pub cameras: Vec<FirstPassCamera>,
    /// Why the second calibration failed, when it did. The run's result is
    /// then this first calibration, from every camera's plain detections:
    /// a failed second pass never loses a run that succeeded. `None` when
    /// the second calibration is the result, or was not run (every camera
    /// fell back).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_pass_error: Option<String>,
}

impl FirstPass {
    /// The lens camera `camera`'s detections in the run's result went
    /// through: its first-pass [`lens`](FirstPassCamera::lens) when the
    /// second calibration is the result and re-detected the camera through
    /// it; `None` when the result used its plain detections (a
    /// [`fallback`](FirstPassCamera::fallback), a failed second pass, or no
    /// such camera). The lens to pass to
    /// [`detection_detail_through`] for the detection the result used.
    pub fn detection_lens(&self, camera: usize) -> Option<&CameraParams> {
        if self.second_pass_error.is_some() {
            return None;
        }
        self.cameras
            .get(camera)
            .filter(|c| c.fallback.is_none())
            .map(|c| &c.lens)
    }
}

/// One camera of a [`FirstPass`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct FirstPassCamera {
    /// Its features in the first calibration.
    pub features: usize,
    /// The root-mean-square reprojection error of those features, pixels;
    /// `None` without residuals.
    pub rms_px: Option<f64>,
    /// The camera the first calibration gave: the lens its images are
    /// re-detected through.
    pub lens: CameraParams,
    /// Why its images were not re-detected through `lens`, so the second
    /// calibration used its plain detections; `None` when they were (and
    /// then the result used them unless the second pass failed:
    /// [`FirstPass::detection_lens`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<LensFallback>,
}

/// Why a camera of a distortion-aware run kept its plain detections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "reason", rename_all = "snake_case")]
#[non_exhaustive]
pub enum LensFallback {
    /// The first calibration failed the run's quality checks
    /// ([`assess`](crate::analysis::assess)) for this camera, or as a
    /// whole: its lens is not trusted.
    QualityFailed {
        /// The checks that failed.
        checks: Vec<CheckKind>,
    },
    /// The lens model cannot map the whole image: at `pixel` its inverse
    /// does not return to the pixel (outside the model's valid domain).
    OutsideDomain {
        /// The first image pixel found unmappable, `[x, y]`.
        pixel: [f64; 2],
    },
    /// The lens model folds inside the image: near `pixel` its map stops
    /// being one-to-one (for a radial distortion, the distorted radius
    /// stops growing with the radius), as an overfit higher-order
    /// coefficient can make it. Two image points there share an undistorted
    /// point, so no detection through it is trusted.
    Folds {
        /// The image pixel nearest the first fold found, `[x, y]`.
        pixel: [f64; 2],
    },
    /// No lens model can be built from the camera.
    Invalid {
        /// Why.
        message: String,
    },
}

/// Whether the manifest asks for the distortion-aware ring-grid pass.
pub(super) fn distortion_aware(spec: &DatasetSpec) -> bool {
    matches!(spec.target, TargetSpec::Ringgrid { .. }) && asks_for_it(spec.detector.as_ref())
}

fn asks_for_it(detector: Option<&DetectorSpec>) -> bool {
    detector
        .and_then(|d| d.ringgrid.as_ref())
        .is_some_and(|r| r.distortion_aware.is_some())
}

/// Refuse `detector.ringgrid.distortion_aware` in `entry`, which detects
/// without a calibration and would otherwise detect plainly.
pub(super) fn refuse_distortion_aware(
    detector: Option<&DetectorSpec>,
    entry: &str,
) -> Result<(), RunError> {
    if asks_for_it(detector) {
        return Err(RunError::DistortionAware {
            message: format!(
                "{entry} detects without a calibrated lens; the pass needs a dataset run"
            ),
        });
    }
    Ok(())
}

/// The lens each camera's images are re-detected through after the first
/// calibration `export`, and the record of it. A camera whose first
/// calibration failed the run's quality checks (`thresholds`), or whose
/// lens cannot map its whole image (`image_sizes`) one-to-one, keeps its
/// plain detections, and the record says why.
///
/// # Errors
///
/// [`assess`]'s: invalid thresholds.
pub(super) fn second_pass_lenses(
    export: &dyn CalibratedCameras,
    image_sizes: &[[u32; 2]],
    thresholds: &QualityThresholds,
) -> Result<(Vec<Option<CameraLens>>, FirstPass), Error> {
    let report = assess(export, image_sizes, thresholds)?;
    let residuals = &export.diagnostics().per_feature_residuals.target;
    let mut lenses = Vec::new();
    let mut cameras = Vec::new();
    for (camera, params) in export.camera_params().into_iter().enumerate() {
        let failed: Vec<CheckKind> = report
            .checks
            .iter()
            .filter(|c| c.status == CheckStatus::Fail && c.camera.is_none_or(|i| i == camera))
            .map(|c| c.kind)
            .collect();
        let (lens, fallback) = if failed.is_empty() {
            match CameraLens::new(&params) {
                Ok(lens) => {
                    let size = image_sizes.get(camera);
                    if let Some(pixel) = unmapped_pixel(&lens, size) {
                        (None, Some(LensFallback::OutsideDomain { pixel }))
                    } else if let Some(pixel) = folded_pixel(&lens, size) {
                        (None, Some(LensFallback::Folds { pixel }))
                    } else {
                        (Some(lens), None)
                    }
                }
                Err(e) => (
                    None,
                    Some(LensFallback::Invalid {
                        message: e.to_string(),
                    }),
                ),
            }
        } else {
            (None, Some(LensFallback::QualityFailed { checks: failed }))
        };
        let errors: Vec<f64> = residuals
            .iter()
            .filter(|r| r.camera == camera)
            .filter_map(|r| r.error_px)
            .collect();
        let features = residuals.iter().filter(|r| r.camera == camera).count();
        let rms_px = (!errors.is_empty())
            .then(|| (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt());
        lenses.push(lens);
        cameras.push(FirstPassCamera {
            features,
            rms_px,
            lens: params,
            fallback,
        });
    }
    Ok((
        lenses,
        FirstPass {
            cameras,
            second_pass_error: None,
        },
    ))
}

/// The [`Progress::Step`] a distortion-aware run reports before its second
/// detection and calibration.
pub(super) const SECOND_PASS_STEP: &str = "distortion_aware_second_pass";

/// The result of a distortion-aware run whose first calibration is
/// `first`: `second` detects and calibrates again with the options it is
/// given, which carry each camera's lens ([`second_pass_lenses`]).
///
/// - Every camera falls back: `second` is not called, and the result is
///   `first`.
/// - `second` succeeds: its calibration is the result, and its masks'
///   matches replace `options`' (a project's unmatched exclusions are the
///   result's detection's).
/// - `second` fails: the result is `first`, with `options`' matches left as
///   the first detection made them, and the record names the error.
///   Cancellation is not a failure of the pass: it ends the run.
///
/// # Errors
///
/// [`second_pass_lenses`]' (invalid thresholds), and
/// [`CalibrateDatasetError::Cancelled`].
pub(super) fn after_first_pass(
    first: DatasetCalibration,
    thresholds: &QualityThresholds,
    options: &ConvertOptions,
    control: &RunControl,
    second: impl FnOnce(&ConvertOptions) -> Result<DatasetCalibration, CalibrateDatasetError>,
) -> Result<DatasetCalibration, CalibrateDatasetError> {
    let (lens, mut record) = second_pass_lenses(&first.export, &first.image_sizes, thresholds)?;
    if lens.iter().all(Option::is_none) {
        // Nothing to re-detect: the second calibration would be the first.
        return Ok(DatasetCalibration {
            first_pass: Some(record),
            ..first
        });
    }
    // The second pass's detection and steps report from the start again;
    // this step names it.
    control.report(Progress::step(SECOND_PASS_STEP));
    let through = options.through(lens);
    match second(&through) {
        Ok(second) => {
            options.adopt_matches(&through);
            Ok(DatasetCalibration {
                first_pass: Some(record),
                ..second
            })
        }
        Err(CalibrateDatasetError::Cancelled) => Err(CalibrateDatasetError::Cancelled),
        Err(e) => {
            record.second_pass_error = Some(e.to_string());
            Ok(DatasetCalibration {
                first_pass: Some(record),
                ..first
            })
        }
    }
}

/// [`detection_detail`](super::detection_detail) of the detection a
/// distortion-aware run's second pass makes: camera `camera`'s image
/// `image` detected through `lens`, the camera its first calibration gave
/// ([`FirstPassCamera::lens`]). Its features are the ones the run's result
/// used for a camera whose [`FirstPass::detection_lens`] is `lens`;
/// [`detection_detail`](super::detection_detail) serves the plain
/// detection, which the result used for every other camera.
///
/// # Errors
///
/// As [`detection_detail`](super::detection_detail), and
/// [`RunError::DistortionAware`] for a manifest that does not set
/// `detector.ringgrid.distortion_aware` (a run of it detects through no
/// lens) or a lens from which no lens model can be built.
pub fn detection_detail_through(
    spec: &DatasetSpec,
    base_dir: &Path,
    camera: usize,
    image: &Path,
    detection: Detection<'_>,
    lens: &CameraParams,
) -> Result<DetectionDetail, RunError> {
    let lens = lens_of(spec, lens)?;
    let (config, roi, path) = dataset_image(spec, base_dir, camera, image)?;
    cached_or_detected_detail(&config, roi, &path, detection, Some(&lens))
}

/// [`cached_detection`](super::cached_detection) of the detection a
/// distortion-aware run's second pass makes through `lens`; see
/// [`detection_detail_through`].
///
/// # Errors
///
/// As [`cached_detection`](super::cached_detection), and as
/// [`detection_detail_through`] for the manifest and the lens.
pub fn cached_detection_through(
    spec: &DatasetSpec,
    base_dir: &Path,
    camera: usize,
    image: &Path,
    cache: &dyn DetectionCache,
    lens: &CameraParams,
) -> Result<Option<CachedDetection>, RunError> {
    let lens = lens_of(spec, lens)?;
    let (config, roi, path) = dataset_image(spec, base_dir, camera, image)?;
    cached_entry(&config, roi, &path, cache, Some(&lens))
}

/// The lens model of `params` for a manifest whose runs detect through one.
fn lens_of(spec: &DatasetSpec, params: &CameraParams) -> Result<CameraLens, RunError> {
    if !distortion_aware(spec) {
        return Err(RunError::DistortionAware {
            message: "the manifest does not set it: its runs detect through no lens".into(),
        });
    }
    CameraLens::new(params).map_err(|e| RunError::DistortionAware {
        message: format!("no lens model from the camera: {e}"),
    })
}

#[cfg(test)]
mod tests;
