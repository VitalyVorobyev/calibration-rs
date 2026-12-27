//! The residual of each built-in IR factor, generic over the scalar type:
//! the one kernel set both backends evaluate.
//!
//! Factors over the same parameter blocks and chain share a [`Frame`]: the
//! camera and the composed poses, evaluated once. The tiny-solver backend
//! evaluates a run of factors in one frame; factrs adapts [`Kernel`], one
//! factor in a frame of its own, at its static-size dual after unpacking its
//! fused variables into the IR's parameter blocks. A new built-in factor adds
//! its arms to [`Frame::new`] and [`Frame::eval`] here, its variable layout to
//! the factrs adapter and, if it has work to share, an arm to `share_frame` in
//! the linearizer.

use nalgebra::{DVector, RealField};

use crate::factors::laserline::LaserFrame;
use crate::factors::reprojection_model::{ReprojFrame, reproj_free_point_residual};
use crate::ir::{CameraModelSpec, FactorKind};

/// A built-in IR factor, ready to evaluate.
///
/// It is never [`FactorKind::Custom`]: a residual defined outside the crate
/// is evaluated through its own object-safe form, not a generic kernel.
#[derive(Debug, Clone)]
pub(super) struct Kernel(FactorKind);

impl Kernel {
    /// The kernel of `factor`; `None` for a custom residual.
    pub(super) fn new(factor: &FactorKind) -> Option<Self> {
        (!matches!(factor, FactorKind::Custom(_))).then(|| Self(factor.clone()))
    }

    /// The factor this kernel evaluates.
    pub(super) fn factor(&self) -> &FactorKind {
        &self.0
    }

    /// The camera at the head of the parameter blocks; `None` for a factor
    /// without one.
    pub(super) fn camera(&self) -> Option<CameraModelSpec> {
        match &self.0 {
            FactorKind::ReprojPoint { model, .. }
            | FactorKind::ReprojFreePoint { model, .. }
            | FactorKind::LaserPointToPlane { model, .. }
            | FactorKind::LaserLineDistance { model, .. } => Some(*model),
            FactorKind::Se3TangentPrior { .. } => None,
            FactorKind::Custom(_) => unreachable!("Kernel::new rejects custom residuals"),
        }
    }

    /// The residual vector at `params`, the factor's parameter blocks in
    /// slot order ([`FactorKind::param_layout`]).
    pub(super) fn eval<T: RealField>(&self, params: &[DVector<T>]) -> DVector<T> {
        let mut residual = Vec::with_capacity(self.0.residual_dim());
        Frame::new(&self.0, params).eval(&self.0, &mut residual);
        DVector::from_vec(residual)
    }
}

/// What built-in factors that read the same parameter blocks through the
/// same model and chain share, evaluated once at those blocks: a camera and
/// the poses of its chain. Each factor's own data (its point, pixel and
/// weight) then costs only its own arithmetic.
pub(super) enum Frame<'a, T: RealField> {
    Reproj(ReprojFrame<'a, T>),
    Laser(LaserFrame<'a, T>),
    /// Nothing to share.
    Blocks(&'a [DVector<T>]),
}

impl<'a, T: RealField> Frame<'a, T> {
    /// The frame of `factor`, a built-in one, at its parameter blocks.
    pub(super) fn new(factor: &FactorKind, params: &'a [DVector<T>]) -> Self {
        match factor {
            FactorKind::ReprojPoint {
                model,
                chain,
                cover,
                blur,
                ..
            } => Self::Reproj(ReprojFrame::new(
                *model,
                chain,
                cover.map(|c| c.refractive_index),
                blur.is_some(),
                params,
            )),
            FactorKind::LaserPointToPlane {
                model,
                chain,
                surface,
                bend,
                ..
            }
            | FactorKind::LaserLineDistance {
                model,
                chain,
                surface,
                bend,
                ..
            } => Self::Laser(LaserFrame::new(
                *model,
                chain,
                params,
                surface,
                bend.as_ref(),
            )),
            FactorKind::ReprojFreePoint { .. } | FactorKind::Se3TangentPrior { .. } => {
                Self::Blocks(params)
            }
            FactorKind::Custom(_) => unreachable!("a custom residual has no kernel"),
        }
    }

    /// Append the residual of `factor`, whose frame this is, to `residual`.
    pub(super) fn eval(&self, factor: &FactorKind, residual: &mut Vec<T>) {
        match (self, factor) {
            (
                Self::Reproj(frame),
                FactorKind::ReprojPoint {
                    pw,
                    uv,
                    sqrt_info,
                    blur,
                    ..
                },
            ) => {
                let r = frame.residual(*pw, *uv, sqrt_info, blur.map(|b| b.sigma_px));
                residual.extend(r.data.0.into_iter().flatten());
            }
            (Self::Laser(frame), FactorKind::LaserPointToPlane { laser_pixel, w, .. }) => {
                let [[r]] = frame.point_to_plane(*laser_pixel, *w).data.0;
                residual.push(r);
            }
            (Self::Laser(frame), FactorKind::LaserLineDistance { laser_pixel, w, .. }) => {
                let [[r]] = frame.line_distance(*laser_pixel, *w).data.0;
                residual.push(r);
            }
            (
                Self::Blocks(params),
                FactorKind::ReprojFreePoint {
                    model,
                    chain,
                    uv,
                    sqrt_info,
                },
            ) => {
                let r = reproj_free_point_residual(*model, chain, params, *uv, sqrt_info);
                residual.extend(r.data.0.into_iter().flatten());
            }
            (Self::Blocks(params), FactorKind::Se3TangentPrior { sqrt_info, .. }) => {
                debug_assert_eq!(params.len(), 1, "expected [robot_delta] parameter blocks");
                residual.extend(
                    sqrt_info
                        .iter()
                        .zip(params[0].iter())
                        .map(|(&l, v)| v.clone() * T::from_f64(l).unwrap()),
                );
            }
            _ => unreachable!("a factor is evaluated in its own frame"),
        }
    }
}
