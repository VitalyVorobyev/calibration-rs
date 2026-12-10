//! Step functions for planar intrinsics calibration.
//!
//! This module provides step functions that operate on
//! `CalibrationSession<PlanarIntrinsicsProblem>` to perform calibration.
//! They serve every camera model the config names: the camera is initialized
//! as in every other workflow (see [`step_init_with_seed`]), and a tilted
//! (Scheimpflug) sensor adds a staged solve, described at [`step_optimize`].
//! [`PlanarIntrinsicsProblem`](super::PlanarIntrinsicsProblem) has a
//! runnable example of the sequence.

use crate::Error;
use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    BlurShift, CameraFix, CameraProject, CorrespondenceView, DistortionKind, PlanarDataset,
    SensorKind, SensorParams, View,
};
use vision_calibration_optim::{
    BackendSolveOptions, CameraBounds, PlanarIntrinsicsEstimate, PlanarIntrinsicsParams,
    PlanarIntrinsicsSolveOptions, RobustLoss, ScheimpflugStagedInitOptions,
    optimize_planar_intrinsics, optimize_planar_intrinsics_warm_start,
    optimize_scheimpflug_intrinsics_staged, with_leading_radial,
};

use crate::planar_family::{init_camera_with_seed, unsupported_sensor};
use crate::session::CalibrationSession;

use super::problem::{PlanarIntrinsicsConfig, PlanarIntrinsicsProblem};

// ─────────────────────────────────────────────────────────────────────────────
// Step Options
// ─────────────────────────────────────────────────────────────────────────────

use crate::common::{
    IntrinsicsInitOptions, IntrinsicsInitResult, IntrinsicsManualInit, IntrinsicsOptimizeOptions,
    IntrinsicsOptimizeResult,
};

/// Options for filtering observations based on reprojection error.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct IntrinsicsFilterOptions {
    /// Maximum reprojection error threshold (pixels).
    /// Points with error above this are removed.
    pub max_reproj_error: f64,

    /// Minimum number of points per view after filtering.
    pub min_points_per_view: usize,

    /// If true, remove entire views that have fewer than `min_points_per_view`.
    pub remove_sparse_views: bool,
}

impl Default for IntrinsicsFilterOptions {
    fn default() -> Self {
        Self {
            max_reproj_error: 2.0,
            min_points_per_view: 4,
            remove_sparse_views: true,
        }
    }
}

/// Typed return value of [`step_filter`]: what the filter removed and kept.
///
/// The filtered views replace the session input, so the views are
/// renumbered: `views_removed` names them by their index before the filter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IntrinsicsFilterResult {
    /// Features removed, those of the removed views included.
    pub points_removed: usize,
    /// Features kept.
    pub points_kept: usize,
    /// Indices, in the input before the filter, of the views removed whole.
    pub views_removed: Vec<usize>,
    /// Views kept.
    pub views_kept: usize,
}

impl IntrinsicsFilterOptions {
    /// Construct default outlier-filtering options (2.0 px threshold, at least 4 points per view).
    pub fn new() -> Self {
        Self::default()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Step Results
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
// Step Functions
// ─────────────────────────────────────────────────────────────────────────────

/// Initialize intrinsics, distortion, sensor tilt and per-view poses from any
/// combination of manual seeds and auto-estimation.
///
/// This is the load-bearing init function. [`step_init`] is a thin delegate that
/// passes `IntrinsicsManualInit::default()` (all-`None`, full auto path).
///
/// # Field-by-field behavior
///
/// - `intrinsics`: `Some` skips the auto-fit and uses the seed; `None` runs the
///   iterative auto-fit (Zhang's method; for a Scheimpflug sensor, the tilted
///   variant that also estimates the tilt; for an equidistant camera, the
///   bearing-based fisheye initializer).
/// - `distortion`: `Some` overrides the bootstrap's fitted distortion; `None` keeps
///   the bootstrap value (or zeros when intrinsics are seeded and the bootstrap
///   doesn't run). The seed's kind must equal the camera's distortion kind.
/// - `sensor`: a Scheimpflug sensor's tilt (zero for any other camera) — see
///   [`IntrinsicsManualInit::sensor`].
/// - `poses`: `Some` uses the seed verbatim (count must match view count); `None`
///   recovers poses from homographies (bearings for an equidistant camera) using
///   the in-effect intrinsics — manual when seeded, auto otherwise.
///
/// For a Scheimpflug sensor, an unseeded `intrinsics` (from-scratch auto-init) is
/// **experimental**: under the tilt↔focal↔distortion degeneracy it can settle in a
/// wrong tilt/focal basin, and the init log says so. Seed a coarse focal plus the
/// nominal mount tilt for stable results.
///
/// Updates `session.state` and clears any previous optimization results. Same
/// postcondition as `step_init`.
///
/// # Errors
///
/// - Input not set, or fewer than 3 views.
/// - `manual.sensor` is a non-zero tilt and the camera's sensor is not
///   Scheimpflug.
/// - `manual.distortion` is `Some` and of another kind than the camera's
///   distortion model.
/// - `manual.cam_se3_target` is `Some` but its length does not match the view count.
/// - The views do not determine the intrinsics, or a homography or the
///   auto-init computation fails.
pub fn step_init_with_seed(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
    manual: IntrinsicsManualInit,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<IntrinsicsInitResult, Error> {
    session.validate()?;
    let dataset = session.require_input()?;
    let model = session.config.camera.model;
    let tilted = model.sensor == SensorKind::Scheimpflug;
    // From-scratch (no intrinsics seed) Scheimpflug auto-init is experimental — it
    // can land in a wrong tilt/focal basin under the tilt↔focal↔distortion
    // degeneracy. The supported path seeds a coarse focal + nominal mount tilt.
    let experimental = if tilted && manual.intrinsics.is_none() {
        " — WARNING: from-scratch Scheimpflug auto-init is experimental and may \
         converge to a wrong tilt/focal basin; seed a coarse focal + nominal mount \
         tilt via step_init_with_seed for stable results"
    } else {
        ""
    };
    // A user-provided tilt seed is trusted directly by `step_optimize`.
    let sensor_manual = tilted && manual.sensor.is_some();
    let init_opts = session
        .config
        .init_opts(opts.unwrap_or_default().iterations);
    let init = match init_camera_with_seed(model, dataset, manual, init_opts) {
        Ok(init) => init,
        Err(e) => {
            session.log_failure("init", e.to_string());
            return Err(e);
        }
    };

    {
        let state = &mut session.state;
        state.initial_camera = Some(init.camera.clone());
        state.initial_sensor_manual = sensor_manual;
        state.initial_poses = Some(init.cam_se3_target.clone());
        state.clear_optimization();
    }
    session.clear_output();

    session.log_success_with_notes("init", format!("{}{experimental}", init.log_note()));
    Ok(IntrinsicsInitResult {
        camera: init.camera,
        cam_se3_target: init.cam_se3_target,
    })
}

/// Initialize intrinsics and poses from observations using full auto-init.
///
/// Convenience wrapper around [`step_init_with_seed`] with `IntrinsicsManualInit::default()`
/// (all-`None`). Auto-fits intrinsics + distortion via Zhang's method with iterative
/// distortion (and, for a Scheimpflug sensor, the tilt), then recovers poses from
/// homographies.
///
/// For a Scheimpflug sensor this from-scratch init is **experimental**; prefer
/// [`step_init_with_seed`] with a coarse focal plus the nominal mount tilt.
///
/// Updates `session.state` with the initial estimates.
///
/// # Arguments
///
/// * `session` - The calibration session
/// * `opts` - Optional overrides for initialization parameters
///
/// # Errors
///
/// See [`step_init_with_seed`].
pub fn step_init(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
    opts: Option<IntrinsicsInitOptions>,
) -> Result<IntrinsicsInitResult, Error> {
    step_init_with_seed(session, IntrinsicsManualInit::default(), opts)
}

/// Optimize camera parameters using non-linear least squares.
///
/// This step refines the initial estimates by minimizing reprojection error
/// using bundle adjustment.
///
/// An untilted camera is one joint solve. A tilted (Scheimpflug) camera is
/// solved in stages that keep the tilt out of its degenerate basins:
/// - with a **trusted tilt seed** (a `sensor` given to
///   [`step_init_with_seed`]): a sweep of the leading radial coefficient over
///   `{0, -0.20, -0.40}`, each start first adapting the poses (A0) and then
///   freeing the low-order radial terms (A1) with intrinsics and tilt held;
///   the best start feeds a joint solve bounded around the seed (focals
///   `[0.75, 1.5]×`, principal point `±0.15·f`, tilt `±0.35` rad);
/// - otherwise (**cold start**): the staged multi-start tilt sweep of
///   `optimize_scheimpflug_intrinsics_staged`.
///
/// Either way, a parameter `camera.fix` holds keeps its initial value: a
/// held leading radial coefficient is not swept (the sweep has the one start
/// at its initial value), a held radial term stays out of the A1 pre-fit,
/// and a held tilt component is not swept.
///
/// Requires that [`step_init`] has been run first, with the camera sensor the
/// config still names.
///
/// Updates `session.state` with optimization metrics and sets `session.output`.
///
/// # Arguments
///
/// * `session` - The calibration session
/// * `opts` - Optional overrides for optimization parameters
///
/// # Errors
///
/// - Input not set
/// - Initialization not run
/// - The camera's projection or sensor changed since initialization
/// - Optimization fails
pub fn step_optimize(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
    opts: Option<IntrinsicsOptimizeOptions>,
) -> Result<IntrinsicsOptimizeResult, Error> {
    // Validate preconditions
    session.validate()?;
    let input = session.require_input()?.clone();
    let config = session.config.clone();

    let initial = session
        .state
        .initial_params(config.camera.model)
        .ok_or_else(|| Error::not_available("initial params (call step_init first)"))?
        .with_target_cover(config.target.initial_cover());
    if !session.state.initialized_for(config.camera.model) {
        let msg = format!(
            "the camera projection ({:?}) or sensor ({:?}) changed since step_init; run \
             step_init again",
            config.camera.model.projection, config.camera.model.sensor
        );
        session.log_failure("optimize", msg.clone());
        return Err(Error::invalid_input(msg));
    }

    // Get effective options
    let opts = opts.unwrap_or_default();
    let backend_opts =
        config
            .solver
            .step_backend_options(session.control(), opts.max_iters, opts.verbosity);

    // Run optimization
    let solved = match config.camera.model.sensor {
        SensorKind::Identity => {
            optimize_planar_intrinsics(&input, &initial, config.solve_opts(), backend_opts.clone())
                .map_err(Error::from)
        }
        SensorKind::Scheimpflug => optimize_tilted(
            &input,
            &initial,
            &config,
            session.state.initial_sensor_manual,
            backend_opts.clone(),
        ),
        other => Err(unsupported_sensor(other)),
    };
    // With a blur shift, a last joint solve from the converged camera and
    // poses adds each camera's shift; the solve before it (the tilt
    // multi-start for a tilted sensor) is the one without the term.
    let solved = solved.and_then(|r| match config.target.blur_shift {
        Some(_) => refine_blur_shift(&input, &r, &config, backend_opts),
        None => Ok(r),
    });
    let result = match solved {
        Ok(r) => r,
        Err(e) => {
            session.log_failure("optimize", e.to_string());
            return Err(e);
        }
    };

    // Update state
    let step_result = IntrinsicsOptimizeResult::from_estimate(&result);
    let final_cost = result.report.final_cost;
    let mean_reproj_error = result.mean_reproj_error;
    let iterations = result.report.num_iters;
    session.state.final_cost = Some(final_cost);
    session.state.mean_reproj_error = Some(mean_reproj_error);
    session.state.iterations = Some(iterations);

    // Set output
    session.set_output(result);

    // Log success
    let shift = session
        .output()
        .and_then(|o| o.params.blur_shift)
        .map(|c| format!(", blur_shift=({:.4}, {:.4})", c.u(), c.v()))
        .unwrap_or_default();
    session.log_success_with_notes(
        "optimize",
        format!("cost={final_cost:.2e}, reproj_err={mean_reproj_error:.3}px{shift}"),
    );

    Ok(step_result)
}

/// The joint solve of the camera, the poses and the camera's blur shift,
/// from `solved` (the solve without the shift) and a zero shift, under the
/// config's loss and fix lists. Its covariance includes the shift.
fn refine_blur_shift(
    dataset: &PlanarDataset,
    solved: &PlanarIntrinsicsEstimate,
    config: &PlanarIntrinsicsConfig,
    backend_opts: BackendSolveOptions,
) -> Result<PlanarIntrinsicsEstimate, Error> {
    let initial = solved.params.clone().with_blur_shift(Some(BlurShift::ZERO));
    let opts = PlanarIntrinsicsSolveOptions {
        estimate_blur_shift: true,
        ..config.solve_opts()
    };
    Ok(optimize_planar_intrinsics(
        dataset,
        &initial,
        opts,
        backend_opts,
    )?)
}

/// The distortion coefficients the warm start's radial pre-fit (Phase A1)
/// holds: every term beyond the low-order radial ones (`k1`, `k2`; the
/// division model's `lambda`), and every term in `held`, the coefficients
/// the config holds.
fn radial_prefit_held(kind: DistortionKind, held: &[&str]) -> Vec<String> {
    kind.param_names()
        .iter()
        .filter(|n| held.contains(n) || !matches!(**n, "k1" | "k2" | "lambda"))
        .map(|n| n.to_string())
        .collect()
}

/// The staged solve of a tilted (Scheimpflug) camera; see [`step_optimize`].
fn optimize_tilted(
    dataset: &PlanarDataset,
    initial: &PlanarIntrinsicsParams,
    config: &PlanarIntrinsicsConfig,
    trust_seed_tilt: bool,
    backend_opts: BackendSolveOptions,
) -> Result<PlanarIntrinsicsEstimate, Error> {
    let max_iters = backend_opts.max_iters;
    if max_iters == 0 {
        return Err(Error::invalid_input("max_iters must be positive"));
    }
    // Planar intrinsics has no global pose gauge to remove, so fixing view 0 is
    // only safe when its seed pose is exact. On a trusted warm start the seed pose
    // comes from a homography fit to *distorted* points, so it is biased under
    // strong distortion; pinning it there would hold the solve off the true
    // optimum. Free all poses in that case; the cold path keeps the configured
    // behaviour.
    let fix_poses = if trust_seed_tilt {
        Vec::new()
    } else {
        config.optimize.fix_poses.clone()
    };
    let solve_opts = PlanarIntrinsicsSolveOptions {
        robust_loss: config.optimize.reprojection_loss,
        fix: config.camera.fix.clone(),
        fix_poses,
        bounds: None,
        estimate_blur_shift: false,
    };

    if !trust_seed_tilt {
        // Cold start: the staged multi-start init breaks the
        // tilt/principal-point/distortion degeneracy that a `tilt = 0` solve falls
        // into. This path is experimental.
        return Ok(optimize_scheimpflug_intrinsics_staged(
            dataset,
            initial,
            solve_opts,
            &ScheimpflugStagedInitOptions::default(),
            backend_opts,
        )?);
    }

    // Trusted warm start: k1 multi-start sweep (Phase A) followed by a bounded
    // joint refine (Phase B).
    //
    // Problem: starting from k1=0 (the default when only a mechanical-spec tilt
    // and nominal focal are provided), the Phase A sub-problem (fixed intrinsics
    // + fixed tilt, free k1 + poses, L2) can converge to a spurious k1≈0 local
    // minimum because poses adapt to absorb the radial distortion when k1 is
    // small. This is a genuine local minimum — more iterations do not escape it.
    //
    // Solution: sweep k1 starting points over a coarse negative grid
    // {0, -0.20, -0.40}. Tilt is held throughout Phase A, so the sweep is not
    // confounded with it; the Phase A cost (with fixed tilt+intrinsics)
    // cleanly distinguishes the correct k1 basin (low reproj) from the k1≈0
    // local minimum (high reproj). The winner feeds Phase B for the final
    // joint refine.
    //
    // A coefficient the config holds keeps its initial value through every
    // stage: a held leading term is not swept (one start, at its initial
    // value), and the held terms stay out of A1's free set.
    let model = config.camera.model;
    let distortion_names = model.distortion.param_names();
    let held: Vec<&str> = config
        .camera
        .fix
        .resolve(model)?
        .distortion
        .iter()
        .map(|&i| distortion_names[i])
        .collect();
    let sweeps_leading = model
        .distortion
        .leading_radial()
        .is_some_and(|name| !held.contains(&name));
    let k1_seeds: &[Option<f64>] = if sweeps_leading {
        &[Some(0.0), Some(-0.20), Some(-0.40)]
    } else {
        &[None]
    };
    // A0: everything but the poses held.
    let pose_only = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::None,
        fix: CameraFix::all(model),
        fix_poses: Vec::new(),
        bounds: None,
        estimate_blur_shift: false,
    };
    // A1: intrinsics and tilt held; the low-order radial terms the config
    // does not hold free.
    let mut low_order_radial_free = CameraFix::all(model);
    low_order_radial_free.distortion = Some(radial_prefit_held(model.distortion, &held));
    let free_low_order_radial = PlanarIntrinsicsSolveOptions {
        robust_loss: RobustLoss::None,
        fix: low_order_radial_free,
        fix_poses: Vec::new(),
        bounds: None,
        estimate_blur_shift: false,
    };
    let pre_iters = (max_iters / 2).max(60);
    // Short pose-only pre-adapt budget: just enough to orient poses to each k1
    // seed without spending too much on an intermediate sub-problem.
    let pose_adapt_iters = pre_iters.min(20);
    let mut best_prefit: Option<PlanarIntrinsicsEstimate> = None;
    for &k1_seed in k1_seeds {
        backend_opts.control.check()?;
        // Sweep the leading barrel coefficient (k1 for BC5/Rational8/ThinPrism9,
        // lambda for Division1), unless the config holds it.
        let distortion = match k1_seed {
            Some(value) => with_leading_radial(&initial.camera.distortion, value),
            None => initial.camera.distortion.clone(),
        };
        let seed_initial = PlanarIntrinsicsParams::new(
            initial.camera.clone().with_distortion(distortion),
            initial.cam_se3_target.clone(),
        )?
        .with_target_cover(initial.target_cover);
        // Sub-step A0: adapt poses to the seeded k1, holding k1 and intrinsics
        // fixed. Without this, the Gauss-Newton gradient in A1 is computed with
        // poses biased for k1=0, which can push k1 back toward zero even when
        // the correct basin is at k1≈-0.43.
        let a0 = match optimize_planar_intrinsics_warm_start(
            dataset,
            &seed_initial,
            pose_only.clone(),
            BackendSolveOptions {
                max_iters: pose_adapt_iters,
                ..backend_opts.clone()
            },
        ) {
            Ok(a0) => a0,
            Err(vision_calibration_optim::Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => continue,
        };
        // Sub-step A1: free k1 (and k2) from the pose-adapted starting point.
        match optimize_planar_intrinsics_warm_start(
            dataset,
            &a0.params,
            free_low_order_radial.clone(),
            BackendSolveOptions {
                max_iters: pre_iters,
                ..backend_opts.clone()
            },
        ) {
            Ok(candidate) if candidate.mean_reproj_error.is_finite() => {
                let better = best_prefit
                    .as_ref()
                    .is_none_or(|b| candidate.mean_reproj_error < b.mean_reproj_error);
                if better {
                    best_prefit = Some(candidate);
                }
            }
            Ok(_) => {}
            Err(vision_calibration_optim::Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => {}
        }
    }
    backend_opts.control.check()?;
    let prefit = best_prefit
        .ok_or_else(|| Error::numerical("all k1 Phase-A seeds failed to converge".to_string()))?;

    // Phase B: full bounded joint solve from the best Phase A starting point.
    // The bounds only keep the solve from wandering off on weakly
    // conditioned data: a mount's nominal tilt can be off by well over 0.10
    // rad (a spec that says untilted for a sensor tilted 16°), and a solve
    // that ends on its bound has a wrong tilt and no covariance, so the tilt
    // may move ±0.35 rad (20°) from the seed.
    let k_seed = initial.camera.intrinsics;
    let s_seed = match initial.camera.sensor {
        SensorParams::Scheimpflug { params } => params,
        _ => unreachable!("step_optimize routes only Scheimpflug cameras here"),
    };
    let (pp_x, pp_y) = (0.15 * k_seed.fx, 0.15 * k_seed.fy);
    let tilt_margin = 0.35_f64;
    let joint_bounds = CameraBounds {
        fx: Some((0.75 * k_seed.fx, 1.5 * k_seed.fx)),
        fy: Some((0.75 * k_seed.fy, 1.5 * k_seed.fy)),
        cx: Some((k_seed.cx - pp_x, k_seed.cx + pp_x)),
        cy: Some((k_seed.cy - pp_y, k_seed.cy + pp_y)),
        tilt_x: Some((s_seed.tilt_x - tilt_margin, s_seed.tilt_x + tilt_margin)),
        tilt_y: Some((s_seed.tilt_y - tilt_margin, s_seed.tilt_y + tilt_margin)),
    };
    let solve_opts_b = PlanarIntrinsicsSolveOptions {
        bounds: Some(joint_bounds),
        ..solve_opts
    };
    Ok(optimize_planar_intrinsics(
        dataset,
        &prefit.params,
        solve_opts_b,
        backend_opts,
    )?)
}

/// Filter observations based on reprojection error.
///
/// This step removes outlier points (and optionally entire views) based on
/// reprojection error computed from the current output.
///
/// Requires that [`step_optimize`] has been run first.
///
/// **Important**: This modifies `session.input` in-place, which triggers the
/// invalidation policy and clears state and output. You should run [`step_init`]
/// and [`step_optimize`] again after filtering.
///
/// # Arguments
///
/// * `session` - The calibration session
/// * `opts` - Filtering parameters; `None` uses [`IntrinsicsFilterOptions::default`]
///
/// # Errors
///
/// - Output not computed (need reprojection errors)
/// - Filtering would remove all observations
/// - Not enough points remaining per view
pub fn step_filter(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
    opts: Option<IntrinsicsFilterOptions>,
) -> Result<IntrinsicsFilterResult, Error> {
    let opts = opts.unwrap_or_default();
    if opts.min_points_per_view < 4 {
        return Err(Error::invalid_input(
            "min_points_per_view must be >= 4 for homography",
        ));
    }

    let output = session.require_output()?.clone();
    let input = session.require_input()?.clone();

    let poses = &output.params.cam_se3_target;
    if input.views.len() != poses.len() {
        return Err(Error::invalid_input(format!(
            "pose count ({}) must match view count ({})",
            poses.len(),
            input.views.len()
        )));
    }

    let camera = output.params.build_camera()?;

    let mut filtered_views = Vec::new();
    let mut total_removed = 0usize;
    let mut views_removed = Vec::new();

    for (view_idx, (view, pose)) in input.views.iter().zip(poses).enumerate() {
        let mut points_3d = Vec::new();
        let mut points_2d = Vec::new();
        let mut cov_px = Vec::new();
        let mut blur = Vec::new();
        let mut view_removed = 0usize;

        for (i, (p3d, p2d)) in view
            .obs
            .points_3d
            .iter()
            .zip(view.obs.points_2d.iter())
            .enumerate()
        {
            let p_cam = pose.transform_point(p3d);
            let Some(projected) = camera.project_camera_point(&p_cam.coords) else {
                view_removed += 1;
                continue;
            };

            let error = (projected - *p2d).norm();
            if error <= opts.max_reproj_error {
                points_3d.push(*p3d);
                points_2d.push(*p2d);
                if let Some(cov) = view.obs.covariance(i) {
                    cov_px.push(cov);
                }
                blur.push(view.obs.blur(i));
            } else {
                view_removed += 1;
            }
        }

        if points_3d.len() >= opts.min_points_per_view {
            total_removed += view_removed;
            let obs = if view.obs.covariances().is_some() {
                CorrespondenceView::new_with_covariances(points_3d, points_2d, cov_px)?
            } else {
                CorrespondenceView::new(points_3d, points_2d)?
            }
            .with_blur(blur)?;
            filtered_views.push(View::without_meta(obs));
        } else if !opts.remove_sparse_views {
            // Keep sparse views intact as requested (no points removed from them).
            filtered_views.push(view.clone());
        } else {
            total_removed += view.obs.points_3d.len();
            views_removed.push(view_idx);
        }
    }

    if filtered_views.is_empty() {
        return Err(Error::invalid_input("filtering would remove all views"));
    }

    let filtered_dataset = vision_calibration_core::PlanarDataset::new(filtered_views)
        .map_err(|e| Error::invalid_input(format!("failed to create filtered dataset: {e}")))?;

    let result = IntrinsicsFilterResult {
        points_removed: total_removed,
        points_kept: filtered_dataset.views.iter().map(|v| v.obs.len()).sum(),
        views_removed,
        views_kept: filtered_dataset.num_views(),
    };

    // This will clear state and output per invalidation policy
    session.set_input(filtered_dataset)?;

    session.log_success_with_notes(
        "filter",
        format!(
            "removed {} points, {} views",
            result.points_removed,
            result.views_removed.len()
        ),
    );

    Ok(result)
}

// ─────────────────────────────────────────────────────────────────────────────
// Pipeline Functions
// ─────────────────────────────────────────────────────────────────────────────

/// Run the full calibration pipeline: init -> optimize.
///
/// Convenience function that runs initialization and optimization in sequence,
/// with the session's config (set it with `session.set_config` first). Both
/// steps run their auto paths; for a Scheimpflug sensor, seed the tilt with
/// [`step_init_with_seed`] instead when a nominal mount tilt is known.
///
/// # Errors
///
/// Any error from [`step_init`] or [`step_optimize`].
pub fn run_calibration(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
) -> Result<(), Error> {
    run_seeded(session, None)
}

/// The steps of [`run_calibration`], the initialization from `seed` when
/// one is given: the one step list of the workflow, seeded or not.
pub(crate) fn run_seeded(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
    seed: Option<IntrinsicsManualInit>,
) -> Result<(), Error> {
    session.begin_step("init")?;
    let _ = step_init_with_seed(session, seed.unwrap_or_default(), None)?;
    session.begin_step("optimize")?;
    let _ = step_optimize(session, None)?;
    Ok(())
}

/// Run calibration with outlier filtering: init -> optimize -> filter -> init -> optimize.
///
/// Performs an initial calibration pass, filters outliers based on reprojection error,
/// then re-runs calibration on the cleaned data.
///
/// # Arguments
///
/// * `session` - The calibration session
/// * `opts` - Filtering parameters; `None` uses [`IntrinsicsFilterOptions::default`]
///
/// # Errors
///
/// Any error from the constituent steps.
pub fn run_calibration_with_filtering(
    session: &mut CalibrationSession<PlanarIntrinsicsProblem>,
    opts: Option<IntrinsicsFilterOptions>,
) -> Result<(), Error> {
    // First pass
    run_calibration(session)?;

    // Filter outliers
    session.begin_step("filter")?;
    step_filter(session, opts)?;

    // Second pass on cleaned data
    run_calibration(session)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn manual_init_distortion_seed_round_trips_as_a_tagged_payload() {
        let seed = IntrinsicsManualInit {
            distortion: Some(
                DistortionParams::from_values(
                    DistortionKind::KannalaBrandt4,
                    &[0.1, 0.0, 0.0, 0.0],
                )
                .unwrap(),
            ),
            ..Default::default()
        };
        let json = serde_json::to_value(&seed).unwrap();
        assert_eq!(json["distortion"]["type"], "kannala_brandt4");
        let back: IntrinsicsManualInit = serde_json::from_value(json).unwrap();
        assert_eq!(
            back.distortion.unwrap().values(),
            seed.distortion.unwrap().values()
        );
    }

    use super::*;
    use vision_calibration_core::{
        BrownConrady5, DistortionParams, FxFyCxCy, Pinhole, ScheimpflugParams, make_pinhole_camera,
        synthetic::planar,
    };

    fn make_test_camera() -> vision_calibration_core::PinholeCamera {
        make_pinhole_camera(
            FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            },
            BrownConrady5 {
                k1: 0.0,
                k2: 0.0,
                k3: 0.0,
                p1: 0.0,
                p2: 0.0,
                iters: 8,
            },
        )
    }

    fn make_test_dataset() -> vision_calibration_core::PlanarDataset {
        let cam_gt = make_test_camera();
        let board_points = planar::grid_points(6, 5, 0.05);
        let poses = planar::poses_yaw_y_z(4, 0.0, 0.1, 0.6, 0.1);
        let views = planar::project_views_all(&cam_gt, &board_points, &poses).unwrap();
        vision_calibration_core::PlanarDataset::new(
            views.into_iter().map(View::without_meta).collect(),
        )
        .unwrap()
    }

    #[test]
    fn step_init_computes_initial_estimate() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        step_init(&mut session, None).unwrap();

        assert!(session.state.is_initialized());
        assert_eq!(session.state.initial_poses.as_ref().unwrap().len(), 4);

        // Check intrinsics are reasonable
        let k = session.state.initial_camera.as_ref().unwrap().intrinsics;
        assert!((k.fx - 800.0).abs() < 100.0); // Within 12.5%
        assert!((k.fy - 780.0).abs() < 100.0);
    }

    #[test]
    fn step_optimize_requires_init() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        let result = step_optimize(&mut session, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("init"));
    }

    #[test]
    fn step_optimize_sets_output() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        step_init(&mut session, None).unwrap();
        step_optimize(&mut session, None).unwrap();

        assert!(session.has_output());
        assert!(session.state.is_optimized());

        let output = session.output().unwrap();
        // Synthetic data should have very low reprojection error
        assert!(output.mean_reproj_error < 1.0);
    }

    #[test]
    fn step_optimize_reports_why_the_solve_stopped() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();
        // Started off the true focal lengths, so the solve takes iterations.
        let seed = IntrinsicsManualInit {
            intrinsics: Some(FxFyCxCy {
                fx: 840.0,
                fy: 750.0,
                cx: 640.0,
                cy: 360.0,
            }),
            ..Default::default()
        };
        step_init_with_seed(&mut session, seed, None).unwrap();

        let result = step_optimize(&mut session, None).unwrap();
        let termination = result.termination.expect("a solve records its reason");
        assert!(termination.is_converged(), "{termination:?}");
        assert!(result.iterations >= 2, "{} iterations", result.iterations);
        let report = &session.output().unwrap().report;
        assert_eq!(report.termination, Some(termination));
        assert_eq!(report.num_iters, result.iterations);

        let short = IntrinsicsOptimizeOptions {
            max_iters: Some(result.iterations - 1),
            ..IntrinsicsOptimizeOptions::default()
        };
        let result = step_optimize(&mut session, Some(short)).unwrap();
        assert_eq!(
            result.termination,
            Some(vision_calibration_optim::SolveTermination::MaxIters)
        );
        let json = serde_json::to_value(&result).unwrap();
        assert_eq!(json["termination"], "max_iters");
    }

    #[test]
    fn step_filter_modifies_input() {
        let cam_gt = make_test_camera();
        let board_points = planar::grid_points(6, 5, 0.05);
        let poses = planar::poses_yaw_y_z(4, 0.0, 0.1, 0.6, 0.1);
        let mut views = planar::project_views_all(&cam_gt, &board_points, &poses).unwrap();

        // Add an outlier
        if let Some(first_view) = views.first_mut()
            && let Some(p) = first_view.points_2d.first_mut()
        {
            p.x += 50.0;
        }

        // Every other point carries a measured blur whose width is its
        // index, so the filtered view shows which blur stayed with which
        // point.
        let blur = |i: usize| {
            let v = (1.0 + i as f64).powi(2);
            let cov = [[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1e-4]];
            Some(vision_calibration_core::PointBlur::new([v, 0.0, v], cov).unwrap())
        };
        let views: Vec<_> = views
            .into_iter()
            .map(|obs| {
                let n = obs.len();
                obs.with_blur((0..n).map(|i| blur(i).filter(|_| i % 2 == 0)).collect())
                    .unwrap()
            })
            .collect();
        let dataset = vision_calibration_core::PlanarDataset::new(
            views.into_iter().map(View::without_meta).collect(),
        )
        .unwrap();
        let original_points: usize = dataset.views.iter().map(|v| v.obs.len()).sum();

        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(dataset).unwrap();

        step_init(&mut session, None).unwrap();
        step_optimize(&mut session, None).unwrap();

        let filtered = step_filter(&mut session, None).unwrap();

        // Should have removed at least the outlier
        let filtered_points: usize = session
            .require_input()
            .unwrap()
            .views
            .iter()
            .map(|v| v.obs.len())
            .sum();
        assert!(filtered_points < original_points);
        // The result accounts for every point and view.
        assert_eq!(filtered.points_kept, filtered_points);
        assert_eq!(
            filtered.points_kept + filtered.points_removed,
            original_points
        );
        assert!(filtered.views_removed.is_empty());
        assert_eq!(filtered.views_kept, 4);

        // Each kept point keeps its own blur (board point `i` is grid index
        // `i`), the outlier's goes with it.
        for view in &session.require_input().unwrap().views {
            assert!(view.obs.blurs().is_some());
            for (j, p3) in view.obs.points_3d.iter().enumerate() {
                let i = board_points
                    .iter()
                    .position(|b| (b - p3).norm() < 1e-12)
                    .unwrap();
                assert_eq!(view.obs.blur(j), blur(i).filter(|_| i % 2 == 0));
            }
        }

        // State and output should be cleared
        assert!(!session.state.is_initialized());
        assert!(!session.has_output());
    }

    #[test]
    fn run_calibration_full_pipeline() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        run_calibration(&mut session).unwrap();

        assert!(session.has_output());
        let output = session.output().unwrap();

        // Check accuracy on synthetic data (no noise)
        let k = output.params.camera.intrinsics;
        assert!((k.fx - 800.0).abs() < 10.0);
        assert!((k.fy - 780.0).abs() < 10.0);
        assert!((k.cx - 640.0).abs() < 10.0);
        assert!((k.cy - 360.0).abs() < 10.0);
    }

    #[test]
    fn session_json_checkpoint() {
        let mut session =
            CalibrationSession::<PlanarIntrinsicsProblem>::with_description("Test calibration");
        session.set_input(make_test_dataset()).unwrap();
        run_calibration(&mut session).unwrap();
        session.export().unwrap();

        // Checkpoint
        let json = session.to_json().unwrap();

        // Restore
        let restored = CalibrationSession::<PlanarIntrinsicsProblem>::from_json(&json).unwrap();

        assert_eq!(
            restored.metadata.description,
            Some("Test calibration".to_string())
        );
        assert!(restored.has_input());
        assert!(restored.has_output());
        assert_eq!(restored.exports.len(), 1);
        assert!(restored.state.is_initialized());
        assert!(restored.state.is_optimized());
    }

    #[test]
    fn log_entries_recorded_through_pipeline() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        run_calibration(&mut session).unwrap();

        // Should have log entries for init and optimize
        assert!(session.log.len() >= 2);
        assert!(session.log.iter().any(|e| e.operation == "init"));
        assert!(session.log.iter().any(|e| e.operation == "optimize"));
        assert!(session.log.iter().all(|e| e.success));
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Manual init (ADR 0011) tests
    // ─────────────────────────────────────────────────────────────────────────

    #[test]
    fn step_set_init_default_matches_step_init() {
        let mut session_a = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session_a.set_input(make_test_dataset()).unwrap();
        step_init(&mut session_a, None).unwrap();

        let mut session_b = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session_b.set_input(make_test_dataset()).unwrap();
        step_init_with_seed(&mut session_b, IntrinsicsManualInit::default(), None).unwrap();

        // Both paths should produce identical state — step_init delegates to
        // step_init_with_seed with default fields.
        let k_a = session_a.state.initial_camera.as_ref().unwrap().intrinsics;
        let k_b = session_b.state.initial_camera.as_ref().unwrap().intrinsics;
        assert!((k_a.fx - k_b.fx).abs() < 1e-9);
        assert!((k_a.fy - k_b.fy).abs() < 1e-9);
        assert!((k_a.cx - k_b.cx).abs() < 1e-9);
        assert!((k_a.cy - k_b.cy).abs() < 1e-9);
    }

    #[test]
    fn step_set_init_with_intrinsics_seed_converges() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        let manual = IntrinsicsManualInit {
            intrinsics: Some(FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            }),
            ..Default::default()
        };
        step_init_with_seed(&mut session, manual, None).unwrap();
        step_optimize(&mut session, None).unwrap();

        let output = session.output().unwrap();
        // Synthetic data with GT-matching intrinsics seed should converge tightly.
        assert!(
            output.mean_reproj_error < 1.0,
            "got {:.4}",
            output.mean_reproj_error
        );
    }

    #[test]
    fn step_set_init_with_full_seeds_converges_tightly() {
        // Run auto-init first to harvest a plausible pose set.
        let mut session_auto = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session_auto.set_input(make_test_dataset()).unwrap();
        step_init(&mut session_auto, None).unwrap();
        let auto_poses = session_auto.state.initial_poses.clone().unwrap();

        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        let manual = IntrinsicsManualInit {
            intrinsics: Some(FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            }),
            distortion: Some(DistortionParams::BrownConrady5 {
                params: BrownConrady5::default(),
            }),
            sensor: None,
            cam_se3_target: Some(auto_poses),
        };
        step_init_with_seed(&mut session, manual, None).unwrap();
        step_optimize(&mut session, None).unwrap();

        let output = session.output().unwrap();
        assert!(
            output.mean_reproj_error < 1.0,
            "got {:.4}",
            output.mean_reproj_error
        );
    }

    #[test]
    fn step_set_init_rejects_wrong_pose_count() {
        use vision_calibration_core::Iso3;

        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        // Test dataset has 4 views; supply only 1 pose.
        let manual = IntrinsicsManualInit {
            cam_se3_target: Some(vec![Iso3::identity()]),
            ..Default::default()
        };
        let err = step_init_with_seed(&mut session, manual, None).unwrap_err();
        assert!(
            err.to_string().contains("manual cam_se3_target count"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn step_set_init_logs_manual_and_auto_sources() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();

        let manual = IntrinsicsManualInit {
            intrinsics: Some(FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            }),
            ..Default::default()
        };
        step_init_with_seed(&mut session, manual, None).unwrap();

        let init_entry = session
            .log
            .iter()
            .find(|e| e.operation == "init")
            .expect("init log entry");
        let notes = init_entry.notes.as_deref().unwrap_or("");
        assert!(notes.contains("manual: intrinsics"), "notes: {}", notes);
        assert!(notes.contains("auto: distortion"), "notes: {}", notes);
        assert!(notes.contains("cam_se3_target"), "notes: {}", notes);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Scheimpflug sensor
    // ─────────────────────────────────────────────────────────────────────────

    fn scheimpflug_config() -> super::super::PlanarIntrinsicsConfig {
        let mut config = super::super::PlanarIntrinsicsConfig::default();
        config.camera.model.sensor = SensorKind::Scheimpflug;
        config
    }

    fn tilted_session(sensor: ScheimpflugParams) -> CalibrationSession<PlanarIntrinsicsProblem> {
        let base = make_pinhole_camera(
            FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            },
            BrownConrady5::default(),
        );
        let camera =
            vision_calibration_core::Camera::new(Pinhole, base.dist, sensor.compile(), base.k);
        let board_points = planar::grid_points(6, 5, 0.03);
        let poses = planar::poses_yaw_y_z(5, 0.0, 0.08, 0.55, 0.03);
        let views = planar::project_views_all(&camera, &board_points, &poses).expect("views");
        let dataset = vision_calibration_core::PlanarDataset::new(
            views.into_iter().map(View::without_meta).collect(),
        )
        .expect("dataset");
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_config(scheimpflug_config()).expect("config");
        session.set_input(dataset).expect("input");
        session
    }

    fn log_has_experimental_warning(session: &CalibrationSession<PlanarIntrinsicsProblem>) -> bool {
        session.log().iter().any(|e| {
            e.notes
                .as_deref()
                .is_some_and(|n| n.contains("experimental"))
        })
    }

    #[test]
    fn scheimpflug_auto_init_logs_experimental_warning() {
        let mut session = tilted_session(ScheimpflugParams::default());
        let init = step_init(&mut session, None).expect("step_init");
        assert!(matches!(
            init.camera.sensor,
            SensorParams::Scheimpflug { .. }
        ));
        assert!(
            log_has_experimental_warning(&session),
            "from-scratch auto-init should log the experimental warning"
        );
    }

    #[test]
    fn scheimpflug_seeded_init_does_not_log_experimental_warning() {
        let mut session = tilted_session(ScheimpflugParams::default());
        let manual = IntrinsicsManualInit {
            intrinsics: Some(FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            }),
            ..Default::default()
        };
        step_init_with_seed(&mut session, manual, None).expect("seeded init");
        assert!(
            !log_has_experimental_warning(&session),
            "seeded init must not log the experimental warning"
        );
    }

    #[test]
    fn untilted_camera_never_logs_experimental_warning() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();
        step_init(&mut session, None).unwrap();
        assert!(!log_has_experimental_warning(&session));
    }

    #[test]
    fn scheimpflug_run_calibration_sets_output_and_state() {
        let mut session = tilted_session(ScheimpflugParams {
            tilt_x: 0.01,
            tilt_y: -0.008,
        });
        run_calibration(&mut session).expect("run_calibration");

        assert!(session.has_output());
        assert!(session.state.is_initialized());
        assert!(session.state.is_optimized());

        let output = session.output().expect("output");
        assert!(output.mean_reproj_error.is_finite());
        assert!(output.mean_reproj_error < 1.0);
        assert_eq!(output.params.cam_se3_target.len(), 5);
        assert!(matches!(
            output.params.camera.sensor,
            SensorParams::Scheimpflug { .. }
        ));
        // One export kind for both sensors; the camera says what was calibrated.
        let export = session.export().expect("export");
        assert_eq!(export.kind, crate::common::ProblemKind::PlanarIntrinsics);
        assert!(matches!(
            export.camera.sensor,
            SensorParams::Scheimpflug { .. }
        ));
    }

    #[test]
    fn scheimpflug_seeded_tilt_converges() {
        let sensor_gt = ScheimpflugParams {
            tilt_x: 0.01,
            tilt_y: -0.008,
        };
        let mut session = tilted_session(sensor_gt);
        let manual = IntrinsicsManualInit {
            intrinsics: Some(FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            }),
            distortion: Some(DistortionParams::BrownConrady5 {
                params: BrownConrady5::default(),
            }),
            sensor: Some(sensor_gt),
            cam_se3_target: None,
        };
        step_init_with_seed(&mut session, manual, None).expect("seeded init");
        assert!(session.state.initial_sensor_manual);
        step_optimize(&mut session, None).expect("step_optimize");
        let output = session.output().expect("output");
        assert!(
            output.mean_reproj_error < 1.0,
            "got {:.4}",
            output.mean_reproj_error
        );
    }

    /// A seed whose tilt is off by 16° (the mount spec says untilted, the
    /// sensor is tilted): the bounded joint solve still reaches the true
    /// tilt, inside its bounds.
    #[test]
    fn scheimpflug_seed_off_by_the_mount_tilt_converges_inside_its_bounds() {
        let sensor_gt = ScheimpflugParams {
            tilt_x: -0.28,
            tilt_y: 0.0,
        };
        let mut session = tilted_session(sensor_gt);
        let manual = IntrinsicsManualInit {
            intrinsics: Some(FxFyCxCy {
                fx: 800.0,
                fy: 780.0,
                cx: 640.0,
                cy: 360.0,
            }),
            distortion: Some(DistortionParams::BrownConrady5 {
                params: BrownConrady5::default(),
            }),
            sensor: Some(ScheimpflugParams::default()),
            cam_se3_target: None,
        };
        step_init_with_seed(&mut session, manual, None).expect("seeded init");
        step_optimize(&mut session, None).expect("step_optimize");
        let output = session.output().expect("output");
        let SensorParams::Scheimpflug { params } = output.params.camera.sensor else {
            panic!("a tilted camera");
        };
        assert!(
            (params.tilt_x - sensor_gt.tilt_x).abs() < 0.01,
            "tilt_x {:.4}",
            params.tilt_x
        );
        // This five-view scene leaves the principal point to the poses, so
        // only the bound is checked: the tilt ends inside it.
        assert!(
            !matches!(
                output.uncertainty,
                vision_calibration_core::Uncertainty::Unavailable {
                    reason: vision_calibration_core::UncertaintyUnavailable::AtBound { .. }
                }
            ),
            "{:?}",
            output.uncertainty
        );
    }

    #[test]
    fn scheimpflug_filtering_reruns_both_passes() {
        let mut session = tilted_session(ScheimpflugParams {
            tilt_x: 0.01,
            tilt_y: -0.008,
        });
        run_calibration_with_filtering(&mut session, None).expect("filtered run");
        let output = session.output().expect("output");
        assert!(output.mean_reproj_error < 1.0);
        assert!(matches!(
            output.params.camera.sensor,
            SensorParams::Scheimpflug { .. }
        ));
    }

    #[test]
    fn nonzero_sensor_seed_needs_a_scheimpflug_camera() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();
        let manual = IntrinsicsManualInit {
            sensor: Some(ScheimpflugParams {
                tilt_x: 0.02,
                tilt_y: 0.0,
            }),
            ..Default::default()
        };
        let err = step_init_with_seed(&mut session, manual, None).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("Scheimpflug camera"), "{err}");
    }

    /// A zero tilt is the identity a device spec gives a frontal camera: it
    /// seeds an untilted camera as a no-op, as in every other workflow.
    #[test]
    fn zero_sensor_seed_of_an_untilted_camera_is_a_no_op() {
        let mut auto = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        auto.set_input(make_test_dataset()).unwrap();
        let expected = step_init(&mut auto, None).unwrap();

        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();
        let manual = IntrinsicsManualInit {
            sensor: Some(ScheimpflugParams::default()),
            ..Default::default()
        };
        let init = step_init_with_seed(&mut session, manual, None).unwrap();
        assert!(!session.state.initial_sensor_manual);
        assert!(matches!(init.camera.sensor, SensorParams::Identity));
        assert_eq!(
            serde_json::to_value(&init).unwrap(),
            serde_json::to_value(&expected).unwrap()
        );
    }

    #[test]
    fn changing_the_sensor_after_init_is_rejected() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();
        step_init(&mut session, None).unwrap();
        session.set_config(scheimpflug_config()).unwrap();
        let err = step_optimize(&mut session, None).unwrap_err();
        assert!(err.to_string().contains("run step_init again"), "{err}");
    }

    #[test]
    fn distortion_seed_of_another_kind_is_rejected_naming_the_field() {
        let mut config = super::super::PlanarIntrinsicsConfig::default();
        config.camera.model.distortion = DistortionKind::Rational8;
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(make_test_dataset()).unwrap();
        let manual = IntrinsicsManualInit {
            distortion: Some(DistortionParams::BrownConrady5 {
                params: BrownConrady5::default(),
            }),
            ..Default::default()
        };
        let err = step_init_with_seed(&mut session, manual, None).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("distortion"), "{msg}");
        assert!(msg.contains("Rational8"), "{msg}");
    }

    #[test]
    fn distortion_seed_of_the_cameras_kind_is_used_as_given() {
        let mut config = super::super::PlanarIntrinsicsConfig::default();
        config.camera.model.distortion = DistortionKind::Rational8;
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(make_test_dataset()).unwrap();
        let seed = DistortionParams::from_values(
            DistortionKind::Rational8,
            &[-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let manual = IntrinsicsManualInit {
            distortion: Some(seed.clone()),
            ..Default::default()
        };
        let init = step_init_with_seed(&mut session, manual, None).unwrap();
        assert_eq!(init.camera.distortion.values(), seed.values());
    }

    #[test]
    fn step_init_with_seed_clears_output_and_filter_counts_sparse_views_once() {
        let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        session.set_input(make_test_dataset()).unwrap();
        super::super::run_calibration(&mut session).unwrap();
        assert!(session.has_output());

        let init = step_init(&mut session, None).unwrap();
        let manual = IntrinsicsManualInit {
            intrinsics: Some(init.camera.intrinsics),
            ..Default::default()
        };
        super::super::run_calibration(&mut session).unwrap();
        assert!(session.has_output());
        step_init_with_seed(&mut session, manual, None).unwrap();
        assert!(!session.has_output());

        let mut cfg = super::super::PlanarIntrinsicsConfig::default();
        cfg.solver.max_iters = 20;
        let mut s = CalibrationSession::<PlanarIntrinsicsProblem>::new();
        s.set_config(cfg).unwrap();
        let mut dataset = make_test_dataset();
        let view0_len = dataset.views[0].obs.len();
        // Perturb one point moderately so linear init still succeeds while its
        // residual trips filtering and triggers sparse-view removal.
        dataset.views[0].obs.points_2d[0].x += 50.0;
        s.set_input(dataset).unwrap();
        let opts = super::super::IntrinsicsFilterOptions {
            max_reproj_error: 5.0,
            min_points_per_view: view0_len,
            remove_sparse_views: true,
        };
        step_init(&mut s, None).unwrap();
        step_optimize(&mut s, None).unwrap();
        let filtered = step_filter(&mut s, Some(opts)).unwrap();
        assert_eq!(filtered.views_removed, vec![0]);
        assert_eq!(filtered.points_removed, view0_len);
        let removed_entry = s
            .log
            .last()
            .and_then(|e| e.notes.as_deref())
            .unwrap_or_default()
            .to_string();
        assert!(
            removed_entry.contains(&format!("removed {view0_len} points, 1 views")),
            "{removed_entry}"
        );
    }
}
