//! The distortion-aware ring-grid pass (`detector.ringgrid.distortion_aware`).
//!
//! A run that asks for it calibrates once from the plain detections,
//! re-detects each camera's images through the camera it calibrated, and
//! calibrates again: [`FirstPass`] records the first calibration and which
//! cameras were re-detected. One iteration is enough: the first calibration
//! already places each lens to within a fraction of a pixel, and a lens
//! error of that size moves a mapped marker centre by about a thousandth of
//! a pixel; what remains is the mapped detector's own floor.

use std::path::Path;

use serde::{Deserialize, Serialize};

use vision_calibration_core::CameraParams;
use vision_calibration_dataset::{DatasetSpec, DetectorSpec, TargetSpec};
use vision_calibration_detect::{DetectionCache, DetectionDetail, PixelMapper};

use super::lens::CameraLens;
use super::{
    CachedDetection, Detection, RunError, cached_entry, cached_or_detected_detail, dataset_image,
};
use crate::Error;
use crate::analysis::{CheckKind, CheckStatus, QualityThresholds, assess};
use crate::common::CalibratedCameras;

/// The first calibration of a distortion-aware run
/// (`detector.ringgrid.distortion_aware`): each camera's calibration, and
/// whether the second pass re-detected its images through it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct FirstPass {
    /// Each camera, in camera order.
    pub cameras: Vec<FirstPassCamera>,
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
    /// calibration used its plain detections; `None` when they were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<LensFallback>,
}

/// Why a camera of a distortion-aware run kept its plain detections.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
/// lens cannot map its whole image (`image_sizes`), keeps its plain
/// detections, and the record says why.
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
                Ok(lens) => match unmapped_pixel(&lens, image_sizes.get(camera)) {
                    None => (Some(lens), None),
                    Some(pixel) => (None, Some(LensFallback::OutsideDomain { pixel })),
                },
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
    Ok((lenses, FirstPass { cameras }))
}

/// The first of an image's corners and edge midpoints `lens` cannot map
/// there and back (`size` is `[width, height]`); `None` when it maps them
/// all, or without a size.
fn unmapped_pixel(lens: &CameraLens, size: Option<&[u32; 2]>) -> Option<[f64; 2]> {
    let [w, h] = size.map(|s| [f64::from(s[0]), f64::from(s[1])])?;
    let (xs, ys) = ([0.0, 0.5 * w, w - 1.0], [0.0, 0.5 * h, h - 1.0]);
    ys.iter()
        .flat_map(|&y| xs.iter().map(move |&x| [x, y]))
        .find(|&pixel| {
            lens.image_to_working(pixel)
                .and_then(|w| lens.working_to_image(w))
                .is_none_or(|back| (back[0] - pixel[0]).hypot(back[1] - pixel[1]) > 1e-3)
        })
}

/// [`detection_detail`](super::detection_detail) of the detection a
/// distortion-aware run's second pass makes: camera `camera`'s image
/// `image` detected through `lens`, the camera its first calibration gave
/// ([`FirstPassCamera::lens`]). Its features are the ones that run's result
/// used for a camera without a [`fallback`](FirstPassCamera::fallback);
/// [`detection_detail`](super::detection_detail) serves the first pass's
/// (plain) detection.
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
mod tests {
    use super::*;
    use vision_calibration_core::{
        BrownConrady5, DistortionParams, FxFyCxCy, ProjectionParams, SensorParams,
    };

    fn camera(k1: f64) -> CameraParams {
        CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 {
                params: BrownConrady5 {
                    k1,
                    k2: 0.0,
                    k3: 0.0,
                    p1: 0.0,
                    p2: 0.0,
                    iters: 8,
                },
            },
            SensorParams::Identity,
            FxFyCxCy {
                fx: 500.0,
                fy: 500.0,
                cx: 320.0,
                cy: 240.0,
            },
        )
    }

    /// A lens that maps its image is accepted; one whose fold (k1 = −0.38,
    /// r ≈ 0.94) lies inside the image is not, and the corner is named.
    #[test]
    fn a_lens_must_map_the_whole_image() {
        let size = [640, 480];
        assert_eq!(
            unmapped_pixel(&CameraLens::new(&camera(-0.1)).unwrap(), Some(&size)),
            None
        );
        // At fx 300 the corner is at r ≈ 1.33 normalized, past the fold.
        let mut wide = camera(-0.38);
        wide.intrinsics.fx = 300.0;
        wide.intrinsics.fy = 300.0;
        let pixel = unmapped_pixel(&CameraLens::new(&wide).unwrap(), Some(&size));
        assert_eq!(pixel, Some([0.0, 0.0]));
    }

    /// A synthetic planar calibration of a 9 × 7 board at the image
    /// positions `at` (1280 × 960, depth `z`), corners with 0.1 px noise.
    fn planar(at: &[[f64; 2]], z: f64) -> super::super::CalibrationExport {
        use crate::planar_intrinsics::{PlanarIntrinsicsProblem, run_calibration};
        use crate::session::CalibrationSession;
        use nalgebra::{Rotation3, Translation3, Vector3};
        use vision_calibration_core::{
            Iso3, PlanarDataset, View, make_pinhole_camera, synthetic::planar,
        };
        let camera = make_pinhole_camera(
            FxFyCxCy {
                fx: 1000.0,
                fy: 1000.0,
                cx: 640.0,
                cy: 480.0,
            },
            BrownConrady5 {
                k1: -0.1,
                k2: 0.02,
                k3: 0.0,
                p1: 0.0,
                p2: 0.0,
                iters: 8,
            },
        );
        let poses: Vec<Iso3> = at
            .iter()
            .enumerate()
            .map(|(i, [u, v])| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let r = Rotation3::from_euler_angles(0.35 * sign, 0.3 * sign, 0.0);
                let ray = Vector3::new((u - 640.0) / 1000.0, (v - 480.0) / 1000.0, 1.0);
                let centre = Vector3::new(0.12, 0.09, 0.0);
                Iso3::from_parts(Translation3::from(ray * z - r * centre), r.into())
            })
            .collect();
        let board = planar::grid_points(9, 7, 0.03);
        let mut k = 0u32;
        let views = planar::project_views_all(&camera, &board, &poses)
            .expect("every corner projects")
            .into_iter()
            .map(|mut view| {
                for p in &mut view.points_2d {
                    k = k.wrapping_add(1);
                    // A deterministic ±0.1 px pattern.
                    p.x += 0.1 * f64::from(k % 7) / 3.0 - 0.1;
                    p.y += 0.1 * f64::from(k % 5) / 2.0 - 0.1;
                }
                View::without_meta(view)
            })
            .collect();
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session
            .set_input(PlanarDataset::new(views).expect("views"))
            .expect("input");
        run_calibration(&mut session).expect("calibration");
        super::super::CalibrationExport::PlanarIntrinsics(session.export().expect("export"))
    }

    /// Views over the whole image give a trusted lens; views bunched in one
    /// corner fail the coverage check, and the camera keeps its plain
    /// detections with the failed checks recorded.
    #[test]
    fn a_first_calibration_failing_its_checks_is_not_detected_through() {
        let size = [[1280, 960]];
        let thresholds = QualityThresholds::default();
        let mut spread = Vec::new();
        for v in [200.0, 380.0, 580.0, 760.0] {
            for u in [260.0, 450.0, 640.0, 830.0, 1020.0] {
                spread.push([u, v]);
            }
        }
        let export = planar(&spread, 0.5);
        let (lenses, record) = second_pass_lenses(&export, &size, &thresholds).unwrap();
        assert!(lenses[0].is_some(), "{:?}", record.cameras[0].fallback);
        assert_eq!(record.cameras[0].features, 20 * 63);
        assert!(record.cameras[0].rms_px.is_some_and(|r| r > 0.0 && r < 0.2));

        let bunched: Vec<[f64; 2]> = spread
            .iter()
            .map(|[u, v]| [190.0 + 0.2 * (u - 260.0), 190.0 + 0.2 * (v - 200.0)])
            .collect();
        let export = planar(&bunched, 1.1);
        let (lenses, record) = second_pass_lenses(&export, &size, &thresholds).unwrap();
        assert!(lenses[0].is_none());
        match &record.cameras[0].fallback {
            Some(LensFallback::QualityFailed { checks }) => {
                assert!(checks.contains(&CheckKind::FeatureCoverage), "{checks:?}");
            }
            other => panic!("expected a quality fallback, got {other:?}"),
        }
    }

    #[test]
    fn the_refusal_names_the_entry_and_the_field() {
        let detector: DetectorSpec = serde_json::from_value(serde_json::json!({
            "ringgrid": { "distortion_aware": {} }
        }))
        .unwrap();
        let err = refuse_distortion_aware(Some(&detector), "detect_target").unwrap_err();
        assert!(err.to_string().contains("detect_target"), "{err}");
        assert_eq!(
            err.field().as_deref(),
            Some("detector.ringgrid.distortion_aware")
        );
        assert!(refuse_distortion_aware(Some(&DetectorSpec::default()), "x").is_ok());
        assert!(refuse_distortion_aware(None, "x").is_ok());
    }
}
