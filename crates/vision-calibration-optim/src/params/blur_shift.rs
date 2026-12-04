//! A camera's blur shift as a parameter block.
//!
//! A camera whose feature centres move with their blur
//! ([`BlurShift`]) holds one 2-D Euclidean block `[u, v]`: [`BLUR_SHIFT_BLOCK`]
//! in a single-camera problem, `blur_shift/<camera>` in a rig. Each of its
//! reprojections reads it right after the camera blocks and carries the
//! feature's blur width as data.

use std::collections::HashMap;

use nalgebra::DVector;
use vision_calibration_core::{
    BlurShift, BlurSpread, CorrespondenceView, MIN_BLUR_SPREAD, RigDataset, blur_shifted_view,
};

use crate::Error;
use crate::ir::{BlurCoupling, FixedMask, ManifoldKind, ParamId, ProblemIR};

/// Name of a single camera's blur-shift block; a rig camera's is
/// `blur_shift/<camera>`.
pub(crate) const BLUR_SHIFT_BLOCK: &str = "blur_shift";

/// The blur-shift block name of rig camera `camera`.
pub(crate) fn rig_block_name(camera: usize) -> String {
    format!("{BLUR_SHIFT_BLOCK}/{camera}")
}

/// Adds a blur-shift block named `name` at `shift`, fixed unless
/// `estimate`.
pub(crate) fn add_blur_shift_block(
    ir: &mut ProblemIR,
    initial_map: &mut HashMap<String, DVector<f64>>,
    name: &str,
    shift: &BlurShift,
    estimate: bool,
) -> ParamId {
    let fixed = if estimate {
        FixedMask::all_free()
    } else {
        FixedMask::all_fixed(2)
    };
    let id = ir.add_param_block(name, 2, ManifoldKind::Euclidean, fixed, None);
    initial_map.insert(
        name.to_string(),
        DVector::from_column_slice(&[shift.u(), shift.v()]),
    );
    id
}

/// The blur coupling of point `index` of `obs`.
///
/// # Panics
///
/// When the point has no blur: [`check_blur_shift_views`] runs first.
pub(crate) fn coupling(obs: &CorrespondenceView, index: usize) -> BlurCoupling {
    BlurCoupling {
        sigma_px: obs
            .blur(index)
            .expect("blur-shift views are checked to carry a blur on every point")
            .sigma_px(),
    }
}

/// The solved blur shift of block `name`.
///
/// # Errors
///
/// [`Error::Numerical`] when the block is missing or not finite.
pub(crate) fn solved_blur_shift(
    solution: &HashMap<String, DVector<f64>>,
    name: &str,
) -> Result<BlurShift, Error> {
    let block = solution
        .get(name)
        .filter(|b| b.len() == 2)
        .ok_or_else(|| Error::numerical(format!("missing {name} solution block")))?;
    BlurShift::new(block[0], block[1]).map_err(|e| Error::numerical(format!("solved {name}: {e}")))
}

/// Checks that one camera's views can carry a blur shift: every point has a
/// blur and, when the shift is estimated, the blur widths vary by at least
/// [`MIN_BLUR_SPREAD`] of their mean (otherwise the shift is a
/// principal-point shift). `camera` names the camera in the errors.
///
/// # Errors
///
/// [`Error::InvalidInput`] naming the camera and the count of points
/// without a blur, or the spread found.
pub(crate) fn check_blur_shift_views<'a>(
    views: impl IntoIterator<Item = &'a CorrespondenceView>,
    estimate: bool,
    camera: &str,
) -> Result<(), Error> {
    let spread = BlurSpread::of(views);
    if spread.without_blur > 0 {
        return Err(Error::invalid_input(format!(
            "{camera}: a blur shift needs the blur of every feature, and {} of {} features \
             have none",
            spread.without_blur,
            spread.without_blur + spread.with_blur
        )));
    }
    if estimate && spread.relative < MIN_BLUR_SPREAD {
        return Err(Error::invalid_input(format!(
            "{camera}: the feature blur widths vary by {:.4} of their mean ({:.3} px), below \
             {MIN_BLUR_SPREAD}: a blur shift is then a principal-point shift and cannot be \
             estimated",
            spread.relative, spread.mean_px
        )));
    }
    Ok(())
}

/// Adds one blur-shift block per rig camera (`blur_shift/<i>`), each
/// checked against that camera's views and fixed unless `estimate`.
///
/// # Errors
///
/// [`Error::InvalidInput`] when `shifts` does not have one shift per
/// camera, or a camera's views fail [`check_blur_shift_views`].
pub(crate) fn add_rig_blur_shift_blocks<M>(
    ir: &mut ProblemIR,
    initial_map: &mut HashMap<String, DVector<f64>>,
    dataset: &RigDataset<M>,
    shifts: &[BlurShift],
    estimate: bool,
) -> Result<Vec<ParamId>, Error> {
    if shifts.len() != dataset.num_cameras {
        return Err(Error::invalid_input(format!(
            "blur shift count {} != num_cameras {}",
            shifts.len(),
            dataset.num_cameras
        )));
    }
    shifts
        .iter()
        .enumerate()
        .map(|(cam, shift)| {
            let views = dataset
                .views
                .iter()
                .filter_map(move |v| v.obs.cameras[cam].as_ref());
            check_blur_shift_views(views, estimate, &format!("camera {cam}"))?;
            Ok(add_blur_shift_block(
                ir,
                initial_map,
                &rig_block_name(cam),
                shift,
                estimate,
            ))
        })
        .collect()
}

/// Each rig camera's solved blur shift (`blur_shift/<i>`).
///
/// # Errors
///
/// See [`solved_blur_shift`].
pub(crate) fn solved_rig_blur_shifts(
    solution: &HashMap<String, DVector<f64>>,
    num_cameras: usize,
) -> Result<Vec<BlurShift>, Error> {
    (0..num_cameras)
        .map(|cam| solved_blur_shift(solution, &rig_block_name(cam)))
        .collect()
}

/// `dataset` with each camera's observations moved by `−σ·c` of its shift:
/// its residuals against a projection are those against the projection
/// plus the shift.
pub(crate) fn shifted_rig_dataset<M: Clone>(
    dataset: &RigDataset<M>,
    shifts: &[BlurShift],
) -> Result<RigDataset<M>, Error> {
    let views = dataset
        .views
        .iter()
        .map(|view| {
            let mut view = view.clone();
            for (cam, obs) in view.obs.cameras.iter_mut().enumerate() {
                if let (Some(obs), Some(shift)) = (obs.as_mut(), shifts.get(cam)) {
                    *obs = blur_shifted_view(obs, shift);
                }
            }
            view
        })
        .collect();
    Ok(RigDataset::new(views, dataset.num_cameras)?)
}
