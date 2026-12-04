//! The diagnostics every `*Export` carries next to its result.

use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    BlurShift, CorrespondenceView, ImageManifest, ParameterCovariance, PerFeatureResiduals,
    TargetFeatureResidual, blur_shifted_residual, build_feature_histogram,
};

/// Evidence about how an export's result was reached: what a viewer or a
/// debugging session reads, not what a consumer needs to use the
/// calibration.
///
/// The result fields of an export (camera parameters, poses, uncertainty,
/// mean reprojection error) are the stable contract; this group may gain
/// detail between releases.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct ExportDiagnostics {
    /// The reprojection (and, for a laser workflow, laser) residual of every
    /// feature, with per-camera histograms.
    #[serde(default)]
    pub per_feature_residuals: PerFeatureResiduals,
    /// Where each view's source images are, for a viewer that overlays the
    /// residuals on them. The calibration never reads it; `None` means no
    /// images were recorded (the dataset runner and the desktop app fill it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_manifest: Option<ImageManifest>,
    /// When the final solve stopped on its iteration budget (the result's
    /// uncertainty then unavailable, not converged): the first-order
    /// covariance at its last iterate. Not an uncertainty, as that iterate
    /// is not a minimum: it tells which parameters the data separates
    /// there, and the quality report's parameter-conditioning check reads
    /// it. `None` otherwise, and in workflows that do not record it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_iterate_covariance: Option<ParameterCovariance>,
}

impl ExportDiagnostics {
    /// Diagnostics holding the per-feature residuals and no image manifest.
    pub fn new(per_feature_residuals: PerFeatureResiduals) -> Self {
        Self {
            per_feature_residuals,
            image_manifest: None,
            last_iterate_covariance: None,
        }
    }
}

/// The per-feature residuals of a one-camera calibration: its target
/// residuals, with the histogram of the one camera.
pub(crate) fn one_camera_target_residuals(
    target: Vec<TargetFeatureResidual>,
) -> PerFeatureResiduals {
    let target_hist = build_feature_histogram(target.iter().filter_map(|r| r.error_px));
    let mut residuals = PerFeatureResiduals::default();
    residuals.target = target;
    residuals.target_hist_per_cam = Some(vec![target_hist]);
    residuals
}

/// Move each residual record's prediction by its camera's blur shift
/// (`shifts[camera]`): the projection plus `σ·c`, with `σ` the blur of the
/// record's feature in `obs(view, camera)`. Records of a camera without a
/// shift, or of a feature without a blur, are left as they are.
pub(crate) fn apply_blur_shift<'a>(
    records: &mut [TargetFeatureResidual],
    shifts: &[BlurShift],
    obs: impl Fn(usize, usize) -> Option<&'a CorrespondenceView>,
) {
    for record in records {
        let (Some(shift), Some(view)) =
            (shifts.get(record.camera), obs(record.view, record.camera))
        else {
            continue;
        };
        if let Some(blur) = view.blur(record.feature) {
            blur_shifted_residual(
                record,
                shift,
                blur.sigma_px(),
                view.covariance(record.feature),
            );
        }
    }
}
