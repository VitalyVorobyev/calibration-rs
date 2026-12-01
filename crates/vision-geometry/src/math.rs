//! The DLT rank guard and the input finiteness check. The shared numeric primitives (Hartley normalization,
//! polynomial roots, null spaces, SVD reshaping) are in
//! [`vision_calibration_core::linalg`].
//!
//! # References
//!
//! Hartley & Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed.

use crate::GeometryError;
use nalgebra::allocator::Allocator;
use nalgebra::{Const, DefaultAllocator, DimDiff, DimMin, DimSub, SMatrix, SVD, U1};
use vision_calibration_core::{Mat3, Real};

/// Check that a homogeneous DLT system has a well-defined null space.
///
/// Returns `true` when the design matrix (whose descending singular values are
/// `singular_values`) has a null space of exactly `expected_null_dim` dimensions
/// — i.e. the singular value immediately *above* the null block is meaningfully
/// positive relative to the largest singular value.
///
/// A rank-deficient system (collinear / coincident / degenerate input) causes that
/// boundary singular value to collapse toward zero.
///
/// # Parameters
///
/// - `singular_values`: descending singular values of the design matrix.
/// - `cols`: number of columns in the design matrix (= number of unknowns).
/// - `expected_null_dim`: expected null-space dimension (1 for most DLT systems,
///   2 for the 7-point fundamental solver).
/// - `rel_tol`: minimum acceptable ratio `sv[boundary] / sv[0]`.  A value of
///   `1e-7` is conservative — it only catches near-exact rank deficiency and
///   will not reject valid-but-noisy data.
///
/// # Returns
///
/// `false` when:
/// - `singular_values` is empty, or `sv[0] <= Real::EPSILON` (all-zero matrix),
/// - the boundary index `cols - expected_null_dim - 1` is out of range, or
/// - `sv[boundary] / sv[0] < rel_tol`.
pub(crate) fn dlt_rank_ok(
    singular_values: &[Real],
    cols: usize,
    expected_null_dim: usize,
    rel_tol: Real,
) -> bool {
    if singular_values.is_empty() {
        return false;
    }
    let sv0 = singular_values[0];
    if sv0 <= Real::EPSILON {
        return false;
    }
    // The boundary index is one step above the null block.
    let Some(idx) = cols.checked_sub(expected_null_dim + 1) else {
        return false;
    };
    let Some(&sv_boundary) = singular_values.get(idx) else {
        return false;
    };
    sv_boundary / sv0 >= rel_tol
}

/// Reject non-finite input before a solver's decompositions see it.
///
/// nalgebra's SVD and Schur iterate without a cap, and a NaN never meets
/// their convergence test: a NaN or infinite coordinate would hang the
/// solve, not fail it. Every public solver checks its input with this first.
pub(crate) fn ensure_finite<'a>(
    what: &str,
    values: impl IntoIterator<Item = &'a Real>,
) -> Result<(), GeometryError> {
    if values.into_iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(GeometryError::invalid_input(format!(
            "{what} has a non-finite (NaN or infinite) coordinate"
        )))
    }
}

/// Iteration cap of the minimal solvers' decompositions (SVD and Schur).
///
/// nalgebra's SVD and Schur run an implicit-shift QR sweep that is
/// unbounded by default and can fail to converge on a dense matrix, which
/// hangs the solve. A converging 10×10 decomposition takes a few dozen
/// sweeps; the cap only turns a non-converging one into an error, so a
/// RANSAC loop skips that sample instead of hanging.
pub(crate) const DECOMPOSITION_MAX_ITER: usize = 1_000;

/// The convergence tolerance nalgebra's `svd()` uses, so a bounded
/// [`bounded_svd`] that converges is bit-identical to it.
const SVD_EPS: Real = 5.0 * Real::EPSILON;

/// SVD of a small fixed-size square matrix with both singular-vector sets,
/// capped at [`DECOMPOSITION_MAX_ITER`] sweeps; singular values descending.
///
/// # Errors
///
/// [`GeometryError::Numerical`] when the decomposition does not converge.
pub(crate) fn bounded_svd<const N: usize>(
    m: SMatrix<Real, N, N>,
) -> Result<SVD<Real, Const<N>, Const<N>>, GeometryError>
where
    Const<N>: DimMin<Const<N>, Output = Const<N>> + DimSub<U1>,
    DefaultAllocator: Allocator<DimDiff<Const<N>, U1>>,
{
    m.try_svd(true, true, SVD_EPS, DECOMPOSITION_MAX_ITER)
        .ok_or_else(|| GeometryError::numerical("SVD did not converge"))
}

/// Row `row` of a 9-column `Vᵀ` reshaped row-major into a 3×3 matrix.
pub(crate) fn mat3_from_row(v_t: &SMatrix<Real, 9, 9>, row: usize) -> Mat3 {
    Mat3::from_fn(|r, c| v_t[(row, 3 * r + c)])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bounded SVD that converges is bit-identical to nalgebra's unbounded
    /// `svd()`: same tolerance, same sweeps.
    #[test]
    fn bounded_svd_matches_the_unbounded_svd() {
        let m = SMatrix::<Real, 9, 9>::from_fn(|r, c| ((r * 7 + c * 3) % 11) as Real - 5.0);
        let bounded = bounded_svd(m).unwrap();
        let reference = m.svd(true, true);
        assert_eq!(bounded.singular_values, reference.singular_values);
        assert_eq!(bounded.v_t, reference.v_t);
        assert_eq!(bounded.u, reference.u);
    }

    /// A clearly full-rank 9-column spectrum (9 unknowns, expected 1-D null
    /// space): sv[7] / sv[0] >> 1e-7 → true.
    #[test]
    fn dlt_rank_ok_full_rank_spectrum() {
        // Simulate a well-conditioned 9-column system: sv[8] ≈ 0 (the null
        // space), all others comfortably above zero.
        let sv: Vec<Real> = vec![10.0, 9.0, 8.5, 7.0, 6.0, 5.5, 4.0, 3.5, 1e-12];
        // cols=9, expected_null_dim=1 → boundary index = 9-1-1 = 7.
        // sv[7] / sv[0] = 3.5 / 10.0 = 0.35 >> 1e-7.
        assert!(
            dlt_rank_ok(&sv, 9, 1, 1e-7),
            "full-rank spectrum must return true"
        );
    }

    /// A degenerate spectrum where the boundary value has collapsed: the
    /// null space is effectively 2-D → false.
    #[test]
    fn dlt_rank_ok_collapsed_boundary_value() {
        // sv[7] and sv[8] are both near-zero: rank is 7, not 8.
        let sv: Vec<Real> = vec![10.0, 9.0, 8.5, 7.0, 6.0, 5.5, 4.0, 1e-14, 1e-15];
        // boundary index = 7 → sv[7] / sv[0] = 1e-14 / 10.0 = 1e-15 < 1e-7.
        assert!(
            !dlt_rank_ok(&sv, 9, 1, 1e-7),
            "collapsed boundary value must return false"
        );
    }

    /// Empty singular values → false.
    #[test]
    fn dlt_rank_ok_empty_sv() {
        assert!(!dlt_rank_ok(&[], 9, 1, 1e-7));
    }

    /// sv[0] ≈ 0 (all-zero matrix) → false.
    #[test]
    fn dlt_rank_ok_zero_matrix() {
        let sv: Vec<Real> = vec![0.0; 9];
        assert!(!dlt_rank_ok(&sv, 9, 1, 1e-7));
    }
}
