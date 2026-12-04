//! The thickness of a transparent cover over the target as a parameter
//! block.
//!
//! A problem whose target is seen through a [`TargetCover`] holds one
//! 1-D Euclidean block, [`COVER_BLOCK`], with the cover's thickness in
//! metres; every covered reprojection reads it last. The refractive index is
//! factor data: it is not identifiable from the reprojections (only the
//! angle-dependent part of the refraction is, and it is nearly the same
//! function of the thickness for every index), so it is always given.

use std::collections::HashMap;

use nalgebra::DVector;
use vision_calibration_core::TargetCover;

use crate::Error;
use crate::ir::{CoverRefraction, FixedMask, ManifoldKind, ParamId, ProblemIR};

/// Name of the cover-thickness block.
pub(crate) const COVER_BLOCK: &str = "cover";

/// Adds the cover's thickness block, fixed unless `estimate`, and returns
/// its id with the refraction data every covered factor carries.
pub(crate) fn add_cover_block(
    ir: &mut ProblemIR,
    initial_map: &mut HashMap<String, DVector<f64>>,
    cover: &TargetCover,
    estimate: bool,
) -> (ParamId, CoverRefraction) {
    let fixed = if estimate {
        FixedMask::all_free()
    } else {
        FixedMask::all_fixed(1)
    };
    let id = ir.add_param_block(COVER_BLOCK, 1, ManifoldKind::Euclidean, fixed, None);
    initial_map.insert(
        COVER_BLOCK.to_string(),
        DVector::from_element(1, cover.thickness_m()),
    );
    (
        id,
        CoverRefraction {
            refractive_index: cover.refractive_index(),
        },
    )
}

/// The cover of a solution: `initial`'s index with the solved thickness.
///
/// # Errors
///
/// [`Error::Numerical`] when the block is missing or the thickness is not
/// finite.
pub(crate) fn solved_cover(
    solution: &HashMap<String, DVector<f64>>,
    initial: &TargetCover,
) -> Result<TargetCover, Error> {
    let thickness = solution
        .get(COVER_BLOCK)
        .and_then(|block| block.iter().next().copied())
        .ok_or_else(|| Error::numerical(format!("missing {COVER_BLOCK} solution block")))?;
    TargetCover::new(thickness, initial.refractive_index())
        .map_err(|e| Error::numerical(format!("solved cover: {e}")))
}
