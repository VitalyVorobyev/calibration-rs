"""High-level Python wrappers around the Rust extension.

The analysis functions (``assess``, ``projection_uncertainty``, the next-view
planners) take the exports of :mod:`vision_calibration.models` and return
typed result dataclasses; ``robust_*`` build the robust-loss values.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, cast

import numpy as np
from numpy.typing import ArrayLike

from . import _vision_calibration as _native
from .models import (
    CameraConfig,
    CameraParams,
    CandidateGrid,
    LaserlineDeviceExport,
    Observation,
    PlanarIntrinsicsConfig,
    PlanarIntrinsicsExport,
    PlanarIntrinsicsInput,
    Pose,
    PredictedRigUncertainty,
    PredictedUncertainty,
    ProjectionUncertainty,
    QualityReport,
    RankedCandidate,
    RankedRobotPose,
    QualityThresholds,
    RigExtrinsicsExport,
    RigHandeyeLaserlineExport,
    RigHandeyeExport,
    RigLaserlineDeviceExport,
    RigUpstreamCalibration,
    SingleCamHandeyeExport,
)
from ._generated_types import ProjectionUnavailable, RobustLoss
from .compare import ComparedRun, ModelComparison, RunComparison, _compared_run_payload
from .focus import FocusDiagnostic, FocusLens, _focus_diagnostic_from_payload
from .laser_crossing import CrossingOptions, LaserCrossing, LaserLine, LaserSnap
from .maps import DistortionMap, ProjectionDifference, ResidualMap
from .snap_check import SnapCheck, SnapCheckOptions
from .types import ProgressCallback


def robust_none() -> RobustLoss:
    """Build a serde-compatible "no robust loss" value."""
    return {"kind": "none"}


def robust_huber(scale: float) -> RobustLoss:
    """Build a serde-compatible Huber robust loss payload."""
    return {"kind": "huber", "scale": float(scale)}


def robust_cauchy(scale: float) -> RobustLoss:
    """Build a serde-compatible Cauchy robust loss payload."""
    return {"kind": "cauchy", "scale": float(scale)}


def robust_arctan(scale: float) -> RobustLoss:
    """Build a serde-compatible Arctan robust loss payload."""
    return {"kind": "arctan", "scale": float(scale)}


# ─────────────────────────────────────────────────────────────────────────────
# rig_upstream_calibration
# ─────────────────────────────────────────────────────────────────────────────


def rig_upstream_calibration(
    export: RigHandeyeExport, rig_se3_target: Sequence[Pose]
) -> RigUpstreamCalibration:
    """A rig hand-eye result as the upstream of a rig laserline input.

    Parameters
    ----------
    export:
        The rig hand-eye result the laser planes are fitted against.
    rig_se3_target:
        One rig-from-target pose per view of the laserline dataset, through
        the hand-eye chain: ``export.rig_se3_target`` when the laser views
        are its views.

    Returns
    -------
    RigUpstreamCalibration
        The cameras, extrinsics and target poses, with the export's
        covariance in their terms in ``uncertainty``: the cameras and
        extrinsics as they are, the hand-eye and target poses as each view's
        target pose. The robot poses count as exact.

    Raises
    ------
    ValueError
        If the export's covariance lists part of a pose, or its camera and
        extrinsic counts differ.
    """
    payload = _native.rig_upstream_calibration(
        export.export, [p.to_payload() for p in rig_se3_target]
    )
    return RigUpstreamCalibration.from_payload(cast(Mapping[str, Any], payload))


# ─────────────────────────────────────────────────────────────────────────────
# projection_uncertainty
# ─────────────────────────────────────────────────────────────────────────────

CalibrationResult = (
    PlanarIntrinsicsExport
    | SingleCamHandeyeExport
    | LaserlineDeviceExport
    | RigExtrinsicsExport
    | RigHandeyeExport
    | RigLaserlineDeviceExport
    | RigHandeyeLaserlineExport
)


def projection_uncertainty(
    result: CalibrationResult | Mapping[str, Any],
    image_size: tuple[int, int],
    camera: int = 0,
) -> ProjectionUncertainty:
    """How precisely a calibrated camera places a camera-frame ray in its image.

    The major-axis standard deviation, in pixels, of where the ray through each
    node of a grid across the image lands, from the covariance of the camera's
    estimated parameters (see :class:`~vision_calibration.models.ProjectionUncertainty`).

    Parameters
    ----------
    result:
        A calibration result, or an export JSON loaded as a dict.
    image_size:
        ``(width, height)`` of the camera's images, pixels.
    camera:
        Camera index; 0 for single-camera results.

    Raises
    ------
    ValueError
        If the result has no covariance of the camera's parameters (none was
        computed, or the final solve held them fixed), or ``camera`` is out of
        range.
    """
    export = result if isinstance(result, Mapping) else result.export
    if not export:
        raise ValueError("the result carries no export; it was not produced by this library")
    payload = cast(
        Mapping[str, Any],
        _native.projection_uncertainty(dict(export), camera, list(image_size)),
    )
    return ProjectionUncertainty.from_payload(payload)


# ─────────────────────────────────────────────────────────────────────────────
# assess
# ─────────────────────────────────────────────────────────────────────────────


def assess(
    result: CalibrationResult | Mapping[str, Any],
    thresholds: QualityThresholds | None = None,
    image_sizes: list[tuple[int, int]] | None = None,
) -> QualityReport:
    """Judge a calibration result: a ``"pass"``, ``"warn"`` or ``"fail"`` verdict
    and the checks behind it.

    The checks: observability of the estimated parameters, convergence, the
    noise level against a stated feature noise (the χ² variance-factor test),
    the largest projection σ over each camera's image, the share of each image
    the features reached, views with outlying residuals, and camera parameters
    that correlate almost fully. With ``laser_crossing_warn_m`` or
    ``laser_crossing_fail_m`` set, also the distance of a rig's laser lines
    where they cross on the target. A check whose inputs the result lacks (no
    image size, no stated noise, intrinsics held fixed) is ``"not_applicable"``
    and does not count toward the verdict.

    Parameters
    ----------
    result:
        A calibration result, or an export JSON loaded as a dict.
    thresholds:
        The checks' limits; ``None`` for the defaults.
    image_sizes:
        ``(width, height)`` of each camera's images, pixels, in camera order,
        e.g. ``[(1280, 1024)]`` for one camera. Needed for the projection and
        coverage checks unless the export's image manifest records the sizes.

    Raises
    ------
    ValueError
        If a threshold is out of range, ``image_sizes`` does not give one size
        per camera, or it disagrees with the image manifest.
    """
    export = result if isinstance(result, Mapping) else result.export
    if not export:
        raise ValueError("the result carries no export; it was not produced by this library")
    payload = cast(
        Mapping[str, Any],
        _native.assess(
            dict(export),
            None if thresholds is None else thresholds.to_payload(),
            None if image_sizes is None else [list(size) for size in image_sizes],
        ),
    )
    return QualityReport.from_payload(payload)


def html_report(
    result: CalibrationResult | Mapping[str, Any],
    image_sizes: list[tuple[int, int]] | None = None,
    *,
    title: str | None = None,
    camera_names: Sequence[str] | None = None,
    thresholds: QualityThresholds | None = None,
) -> str:
    """A calibration result as one self-contained HTML page.

    The page holds the :func:`assess` verdict with every check and, per
    camera, its model, each parameter with its σ, the reprojection-error
    statistics, and the figures: the error histogram, the systematic error
    (``observed − projected``) and the local RMS error over the image (a
    :func:`residual_map`), the mean error per view and the projection-σ map.
    It loads
    nothing from elsewhere, so it opens offline; the same result gives the
    same page.

    Parameters
    ----------
    result:
        A calibration result, or an export JSON loaded as a dict.
    image_sizes:
        ``(width, height)`` of each camera's images, pixels, in camera order,
        as :func:`assess` takes them. Without a camera's size the
        projection-σ map is left out.
    title:
        The page's heading; ``None`` for "Calibration report".
    camera_names:
        Each camera's name, in camera order, e.g. a manifest's camera ids.
    thresholds:
        The quality checks' limits; ``None`` for the defaults.

    Raises
    ------
    ValueError
        If a threshold is out of range or ``image_sizes`` does not give one
        size per camera.

    Example
    -------
    >>> page = vc.html_report(result, image_sizes=[(1280, 960)], title="Left camera")
    >>> Path("report.html").write_text(page, encoding="utf-8")
    """
    export = result if isinstance(result, Mapping) else result.export
    if not export:
        raise ValueError("the result carries no export; it was not produced by this library")
    return cast(
        str,
        _native.html_report(
            dict(export),
            None if image_sizes is None else [list(size) for size in image_sizes],
            title,
            None if camera_names is None else list(camera_names),
            None if thresholds is None else thresholds.to_payload(),
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Next-view planning
# ─────────────────────────────────────────────────────────────────────────────

Point3 = tuple[float, float, float] | Sequence[float]


def _export_payload(result: Any) -> dict[str, Any]:
    export = result if isinstance(result, Mapping) else result.export
    if not export:
        raise ValueError("the result carries no export; it was not produced by this library")
    return dict(export)


def _poses_payload(poses: Sequence[Pose | Mapping[str, Any]]) -> list[Any]:
    return [p.to_payload() if isinstance(p, Pose) else dict(p) for p in poses]


def _points_payload(points: Sequence[Point3]) -> list[list[float]]:
    return [[float(v) for v in p] for p in points]


def predict_with_views(
    result: PlanarIntrinsicsExport | Mapping[str, Any],
    candidates: Sequence[Pose | Mapping[str, Any]],
    target_points: Sequence[Point3],
    image_size: tuple[int, int],
) -> PredictedUncertainty:
    """The covariance a planar calibration would have with more views of its
    target, predicted without a re-solve.

    Each candidate is a ``cam_se3_target`` pose. The target's points are
    projected through the current estimate (those behind the camera or outside
    the image are dropped); the view's information about the camera, with its
    own pose marginalized, is added to the result's, on the pixel noise scale
    the result's covariance implies.

    Parameters
    ----------
    result:
        A planar intrinsics result, or its export JSON loaded as a dict.
    candidates:
        Candidate target poses (``cam_se3_target``), all added together.
    target_points:
        The target's points in its own frame, metres.
    image_size:
        ``(width, height)`` of the camera's images, pixels.

    Raises
    ------
    ValueError
        If the result has no covariance, ``candidates`` or ``target_points`` is
        empty, or the image is smaller than 2×2 pixels.
    TypeError
        If the result is not a planar intrinsics result.
    """
    payload = cast(
        Mapping[str, Any],
        _native.predict_with_views(
            _export_payload(result),
            _poses_payload(candidates),
            _points_payload(target_points),
            list(image_size),
        ),
    )
    return PredictedUncertainty.from_payload(payload)


def rank_candidates(
    result: PlanarIntrinsicsExport | Mapping[str, Any],
    candidates: Sequence[Pose | Mapping[str, Any]],
    target_points: Sequence[Point3],
    image_size: tuple[int, int],
) -> list[RankedCandidate]:
    """Candidate views of a planar calibration, each added alone, ranked from
    the largest reduction of the maximum projection σ over the image to the
    smallest; ties keep the candidates' order.

    Parameters and errors as :func:`predict_with_views`.
    """
    payload = cast(
        list[Any],
        _native.rank_candidates(
            _export_payload(result),
            _poses_payload(candidates),
            _points_payload(target_points),
            list(image_size),
        ),
    )
    return [RankedCandidate.from_payload(cast(Mapping[str, Any], r)) for r in payload]


def predict_with_robot_poses(
    result: RigHandeyeExport | Mapping[str, Any],
    candidates: Sequence[Pose | Mapping[str, Any]],
    target_points: Sequence[Point3],
    image_sizes: Sequence[tuple[int, int]],
) -> PredictedRigUncertainty:
    """The covariance a rig hand-eye calibration would have with views at more
    robot poses, predicted without a re-solve.

    Each candidate is a ``base_se3_gripper`` robot pose. Every camera sees the
    target through the result's chain at that pose (the points behind it or
    outside its image are dropped, and a camera that keeps fewer than four adds
    nothing). The view's information about every estimated parameter (the
    cameras, the rig, the hand-eye and the target) is added to the result's, on
    the pixel noise scale the result's covariance implies. A result that
    corrected its robot poses corrects the candidate's too, under its robot pose
    error.

    Parameters
    ----------
    result:
        A rig hand-eye result, or its export JSON loaded as a dict.
    candidates:
        Candidate robot poses (``base_se3_gripper``), all added together.
    target_points:
        The target's points in its own frame, metres.
    image_sizes:
        ``(width, height)`` of each camera's images, pixels.

    Raises
    ------
    ValueError
        If the result has no covariance, ``candidates`` or ``target_points`` is
        empty, ``image_sizes`` does not give one size per camera, or the result
        cannot be planned from (observations whitened by stated per-point
        covariances, a missing hand-eye or target pose).
    TypeError
        If the result is not a rig hand-eye result.
    """
    payload = cast(
        Mapping[str, Any],
        _native.predict_with_robot_poses(
            _export_payload(result),
            _poses_payload(candidates),
            _points_payload(target_points),
            [list(size) for size in image_sizes],
        ),
    )
    return PredictedRigUncertainty.from_payload(payload)


def rank_robot_poses(
    result: RigHandeyeExport | Mapping[str, Any],
    candidates: Sequence[Pose | Mapping[str, Any]],
    target_points: Sequence[Point3],
    image_sizes: Sequence[tuple[int, int]],
) -> list[RankedRobotPose]:
    """Candidate robot poses of a rig hand-eye calibration, each added alone,
    ranked from the largest reduction of ``ln det Σ`` (the log-volume of the
    whole covariance) to the smallest; ties keep the candidates' order.

    Parameters and errors as :func:`predict_with_robot_poses`.
    """
    payload = cast(
        list[Any],
        _native.rank_robot_poses(
            _export_payload(result),
            _poses_payload(candidates),
            _points_payload(target_points),
            [list(size) for size in image_sizes],
        ),
    )
    return [RankedRobotPose.from_payload(cast(Mapping[str, Any], r)) for r in payload]


def candidate_poses(
    camera: CameraParams | Mapping[str, Any],
    target_points: Sequence[Point3],
    image_size: tuple[int, int],
    grid: CandidateGrid,
) -> list[Pose]:
    """A deterministic set of candidate target poses over the image (see
    :class:`~vision_calibration.models.CandidateGrid`).

    Parameters
    ----------
    camera:
        The calibrated camera (``result.camera``) or its ``CameraParams`` payload.
    target_points:
        The target's points in its own frame, metres.
    image_size:
        ``(width, height)`` of the camera's images, pixels.
    grid:
        The regions, distance and tilt of the candidates.

    Raises
    ------
    ValueError
        If a grid setting is out of range, ``target_points`` is empty, or the
        image is smaller than 2×2 pixels.
    """
    camera_payload = dict(camera) if isinstance(camera, Mapping) else camera.to_payload()
    payload = cast(
        list[Any],
        _native.candidate_poses(
            camera_payload,
            _points_payload(target_points),
            list(image_size),
            grid.to_payload(),
        ),
    )
    return [Pose.from_payload(cast(Mapping[str, Any], p)) for p in payload]


# ─────────────────────────────────────────────────────────────────────────────
# Camera-model comparison
# ─────────────────────────────────────────────────────────────────────────────


def _dataclass_payload(value: Any) -> Any:
    """A dataclass's payload; a mapping or ``None`` passes through."""
    if value is None or isinstance(value, Mapping):
        return None if value is None else dict(value)
    return value.to_payload()


def compare_camera_models(
    input: PlanarIntrinsicsInput | Mapping[str, Any],
    alternatives: Sequence[CameraConfig | Mapping[str, Any]],
    config: PlanarIntrinsicsConfig | Mapping[str, Any] | None = None,
    folds: int = 5,
    seed: int = 0,
    progress: ProgressCallback | None = None,
) -> ModelComparison:
    """Candidate camera configurations of a planar calibration, scored on views
    each fit did not see and ranked by held-out reprojection error.

    The views are split into ``folds`` folds by a seeded shuffle. For each
    candidate and each fold the calibration is fitted to the other folds'
    views; each held-out view's pose is then solved with that fit's camera held
    fixed, and every point's pixel error counts. A richer model always lowers
    the training error; the held-out error says whether it predicts new views
    better. Prefer the candidate with the fewest ``free_parameters`` among
    those within about two ``delta_se_px`` of the best.

    Parameters
    ----------
    input:
        The views of the planar target.
    alternatives:
        Camera configurations to compare with ``config``'s camera, which is
        candidate 0.
    config:
        The estimator: initialization, refinement and solver settings for
        every fit; ``None`` for the defaults (Brown-Conrady, ``k3`` fixed).
    folds:
        Number of folds, at least 2.
    seed:
        Seed of the shuffle that assigns views to folds.
    progress:
        Called with each progress report of the fits; raising stops the run.

    Returns
    -------
    ModelComparison
        The folds, one score per candidate in input order (each ``outcome``
        a :class:`~vision_calibration.HeldOutScore` or a
        :class:`~vision_calibration.FailedModel`), and ``ranking``, the
        comparable candidates' indices, best first.

    Raises
    ------
    ValueError
        If ``folds`` is below 2, there are too few views for the folds, a
        candidate is invalid or repeated, ``config.optimize.fix_poses`` is not
        empty, or the input fails the planar checks.

    Example
    -------
    >>> rational = vc.CameraConfig(model=vc.CameraModelSpec(distortion="rational8"))
    >>> comparison = vc.compare_camera_models(dataset, [rational])
    >>> best = comparison.candidates[comparison.ranking[0]]
    """
    payload = _native.compare_camera_models(
        _dataclass_payload(input),
        [_dataclass_payload(camera) for camera in alternatives],
        _dataclass_payload(config),
        folds,
        seed,
        progress,
    )
    return ModelComparison.from_payload(cast(Mapping[str, Any], payload))


def fit_focus(
    input: PlanarIntrinsicsInput | Mapping[str, Any],
    camera: CameraParams | Mapping[str, Any],
    cam_se3_target: Sequence[Pose | Mapping[str, Any]],
    blur_limit_px: float | None = None,
    view_jackknife: bool = False,
    lens: FocusLens | Mapping[str, Any] | None = None,
) -> FocusDiagnostic:
    """The plane of sharp focus and the depth of field, fitted to the blur the
    views' points carry, with the calibrated camera and poses held.

    The blur ``σ`` of each point is predicted as
    ``sqrt(σ0² + 1/12 + (κ·s·d)²) + δ``: ``d = (1 − π·X)/(n·X)`` the point's
    defocus from the plane of sharp focus ``π·X = 1`` (camera frame, 1/m),
    ``n`` the sensor normal, ``κ`` the blur per unit defocus, ``s`` the
    spot's local scale (1 for an untilted camera without distortion; it
    carries distortion's change of magnification and a tilted sensor's
    oblique view of the entrance pupil), ``σ0²`` the optical in-focus blur,
    ``1/12`` the pixel's area integration and ``δ`` one offset per view
    (summing to zero). The lens tilt the plane implies needs the pixel pitch
    and the pupil magnification: given them as ``lens``, the result carries
    it as ``sensor_tilt``.

    The stated covariance takes the blur errors within an image as
    independent; on real detectors it has been measured up to 3× short.
    ``view_jackknife=True`` adds the delete-one-view jackknife covariance,
    which measures the scatter over the views.

    Parameters
    ----------
    input:
        The views of the planar target, their points carrying blur
        (chessboard and PuzzleBoard corners measure it with the detector's
        ``measure_blur``).
    camera:
        The calibrated camera (a pinhole projection).
    cam_se3_target:
        The calibrated target poses, one per view.
    blur_limit_px:
        The largest acceptable blur ``σ`` (px) for the depth of field;
        ``None`` for none.
    view_jackknife:
        Whether to add the delete-one-view jackknife covariance
        (``view_jackknife`` in the result), at the cost of one refit per
        view.
    lens:
        The pixel pitch and the lens's pupil magnification with its σ
        (:class:`~vision_calibration.FocusLens`), for the sensor tilt the
        plane implies (``sensor_tilt`` in the result: a
        :class:`~vision_calibration.FocusTiltEstimate` in the camera model's
        Scheimpflug angles, or
        :class:`~vision_calibration.NotCrossedFocusTilt` when no view
        crosses the plane); ``None`` for none.

    Returns
    -------
    FocusDiagnostic
        A :class:`~vision_calibration.FittedFocus` (with the plane, its
        covariance, the image line, the depth of field and per-view
        statistics); a :class:`~vision_calibration.NotCrossedFocus` (the same
        fields, but no view crosses the plane: its direction and the image
        line's angle are determined, its position along the sensor normal
        rests on the views' common blur level), both
        :class:`~vision_calibration.FocusFit`; or the reason there is no fit:
        :class:`~vision_calibration.NoBlurFocus`,
        :class:`~vision_calibration.TooFewPointsFocus` or
        :class:`~vision_calibration.UndeterminedFocus`. Each class's
        ``status`` is its tag in the payload.

    Raises
    ------
    ValueError
        If the pose count differs from the view count, the camera or a pose
        is not finite, the projection is not a pinhole, the sensor faces
        away, some blur points state a variance of their width and others
        do not, the blur limit is not finite and positive, or the lens data
        are not finite and positive (a non-negative σ).

    Example
    -------
    >>> export = result.export
    >>> focus = vc.fit_focus(dataset, export.camera, export.cam_se3_target, 1.5)
    >>> if isinstance(focus, vc.FittedFocus):
    ...     print(1.0 / focus.plane_inv_m[2], "m in focus on the axis")
    """
    payload = _native.fit_focus(
        _dataclass_payload(input),
        camera if isinstance(camera, Mapping) else camera.to_payload(),
        _poses_payload(cam_se3_target),
        blur_limit_px,
        view_jackknife,
        _dataclass_payload(lens),
    )
    return _focus_diagnostic_from_payload(cast(Mapping[str, Any], payload))


def laser_crossings(
    lines: Sequence[LaserLine | Mapping[str, Any]],
    options: CrossingOptions | Mapping[str, Any] | None = None,
) -> list[LaserCrossing]:
    """The crossings of laser lines on a surface, and how far apart the lines
    are at each.

    Two camera-laser pairs whose lines cross both measure the point where
    they do. With an exact calibration the lines meet; the distance between
    them is the error the rig makes there. The points can be of any object.
    An error that every laser shares, such as a wrong scale, does not show.

    A pair of lines has no crossing here when they stay farther apart than
    the half width, cross at less than 17.5°, or when either has fewer than
    20 points around the crossing or ends before it.

    Parameters
    ----------
    lines:
        One :class:`~vision_calibration.LaserLine` per camera, all in the rig
        frame.
    options:
        How the lines are fitted near a crossing; ``None`` for the defaults,
        which suit a flat surface.
        ``CrossingOptions.curved()`` suits a curved one.

    Returns
    -------
    list[LaserCrossing]
        The crossings, ordered by their cameras.

    Raises
    ------
    ValueError
        If the half width is not finite and positive, a point is not finite
        or not three coordinates, or two lines are of one camera.
    """
    payload = _native.laser_crossings(
        [line if isinstance(line, Mapping) else line.to_payload() for line in lines],
        _dataclass_payload(options),
    )
    return [LaserCrossing.from_payload(c) for c in cast(list[Mapping[str, Any]], payload)]


def laser_snap(
    result: CalibrationResult | Mapping[str, Any],
    view: int,
    options: CrossingOptions | Mapping[str, Any] | None = None,
) -> LaserSnap:
    """One view of a rig laser calibration's target, as its lasers measure it.

    Gives the points of every laser line in the rig frame, the height each
    reads against the target's calibrated pose, and the distance of every two
    lines where they cross. The result holds everything needed; no image is
    read.

    Parameters
    ----------
    result:
        The result of :mod:`vision_calibration.rig_laserline_device` or
        :mod:`vision_calibration.rig_handeye_laserline`, or its export JSON
        loaded as a dict.
    view:
        The view, by index in the calibration's input.
    options:
        How the lines are fitted near a crossing; the default suits the flat
        target.

    Raises
    ------
    ValueError
        If the result is of another workflow, has no such view, or lacks what
        the measurement needs: a result of an earlier version whose lines
        scatter on the pattern under a cover may not say where the lasers'
        apexes are.
    """
    export = result if isinstance(result, Mapping) else result.export
    if not export:
        raise ValueError("the result carries no export; it was not produced by this library")
    if view < 0:
        raise ValueError(f"view must be at least 0, got {view}")
    payload = _native.laser_snap(dict(export), view, _dataclass_payload(options))
    return LaserSnap.from_payload(cast(Mapping[str, Any], payload))


def check_snap(
    result: CalibrationResult | Mapping[str, Any],
    features: Sequence[Observation | Mapping[str, Any] | None],
    laser_pixels: Sequence[ArrayLike | None] | None = None,
    options: SnapCheckOptions | Mapping[str, Any] | None = None,
) -> SnapCheck:
    """Whether a rig calibration still holds, from one fresh snap of the
    target: an image per camera, taken at one moment, at any pose, not used in
    the calibration.

    One pose of the target is fitted to the features of all cameras with the
    calibration held, and each camera's own pose of the target is compared
    with it, in metres. A cover over the target and the blur shifts that the
    result states are applied, so the snap is of the target the rig was
    calibrated with, or of one with the same cover.

    A bad detection is found among the features of its own camera, not by the
    calibration, so a camera that has moved is not mistaken for a set of bad
    detections. There is no verdict: what is acceptable depends on the rig.
    The check cannot see an error that moves every camera alike, nor the
    hand-eye.

    Parameters
    ----------
    result:
        The result of a rig workflow
        (:mod:`~vision_calibration.rig_extrinsics`,
        :mod:`~vision_calibration.rig_handeye`,
        :mod:`~vision_calibration.rig_laserline_device` or
        :mod:`~vision_calibration.rig_handeye_laserline`), or its export JSON
        loaded as a dict.
    features:
        One entry per camera of the rig, in camera order: the
        :class:`~vision_calibration.Observation` of the target, or ``None``
        where the camera does not see it.
    laser_pixels:
        One entry per camera: the ``(N, 2)`` pixels of its laser's line on the
        target, or ``None``. Adds the height of each line against the target
        and the crossings, as :func:`laser_snap` gives them. For a result with
        laser planes only.
    options:
        ``None`` for the defaults.

    Raises
    ------
    ValueError
        If the result is of a single camera, a list does not have one entry
        per camera, no camera has enough features, or laser pixels are given
        for a result without laser planes.
    RuntimeError
        If some cameras' features state covariances and others' do not, a
        feature has no blur and the result has blur shifts, or no pose of the
        target fits the features.
    """
    export = result if isinstance(result, Mapping) else result.export
    if not export:
        raise ValueError("the result carries no export; it was not produced by this library")
    payload = _native.check_snap(
        dict(export),
        {
            "cameras": [
                obs.to_payload() if isinstance(obs, Observation) else obs for obs in features
            ]
        },
        None
        if laser_pixels is None
        else [
            None
            if pixels is None
            else np.asarray(pixels, dtype=np.float64).reshape(-1, 2).tolist()
            for pixels in laser_pixels
        ],
        _dataclass_payload(options),
    )
    return SnapCheck.from_payload(cast(Mapping[str, Any], payload))


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic maps
# ─────────────────────────────────────────────────────────────────────────────


def distortion_map(
    camera: CameraParams | Mapping[str, Any],
    image_size: tuple[int, int],
    columns: int = 256,
) -> DistortionMap:
    """The lens and sensor displacement of a camera over its image.

    Three layers at the same ray, ``actual − reference`` in pixels, indexed by
    the pixel where the ray lands: ``distortion`` (the lens, as the camera
    would show it without a sensor tilt), ``sensor`` (what a tilted sensor
    adds) and ``total`` (their sum). See
    :class:`~vision_calibration.maps.DistortionMap`.

    Parameters
    ----------
    camera:
        The camera, e.g. ``result.export["camera"]``.
    image_size:
        ``(width, height)`` of the camera's images (a region of interest's
        size for a tiled camera), pixels.
    columns:
        Grid columns; the stride is ``ceil(width / columns)``. The field is a
        low-order polynomial, so 256 columns resolve it well.

    Raises
    ------
    ValueError
        If the camera is not finite, its sensor homography is not invertible,
        or the image or ``columns`` is empty.
    """
    payload = _native.distortion_map(
        camera if isinstance(camera, Mapping) else camera.to_payload(),
        list(image_size),
        columns,
    )
    return DistortionMap.from_payload(cast(Mapping[str, Any], payload))


def residual_map(
    result: CalibrationResult | Mapping[str, Any],
    image_size: tuple[int, int],
    camera: int = 0,
    columns: int = 64,
    bandwidth: str | float = "auto",
    views: Sequence[int] | None = None,
    outlier_factor: float = 8.0,
    min_effective_samples: float = 8.0,
    min_effective_views: float = 5.0,
) -> ResidualMap:
    """The systematic part of a camera's reprojection residuals over its image.

    A Gaussian-kernel local-linear mean of ``observed − projected``, each
    record placed at its projection, with a standard error clustered by view
    and a pointwise significance. See :class:`~vision_calibration.maps.ResidualMap`
    for how to read it.

    Parameters
    ----------
    result:
        A calibration result, or an export JSON loaded as a dict.
    image_size:
        ``(width, height)`` of the camera's images, pixels.
    camera:
        Camera index; 0 for single-camera results.
    columns:
        Grid columns; the stride is ``ceil(width / columns)``.
    bandwidth:
        ``"auto"`` (cross-validation over views on a ladder of 3–22 % of the
        image diagonal) or the kernel's σ in pixels.
    views:
        The views to map; ``None`` for all. With one view (or fewer effective
        views than ``min_effective_views``) there is no significance.
    outlier_factor:
        Records with ``|e|`` above this many robust σ are left out.
    min_effective_samples:
        The fewest effective samples a node needs for a value.
    min_effective_views:
        The fewest effective views a node needs for a standard error.

    Raises
    ------
    ValueError
        If an option is out of range, or the result has no record of the
        camera or of a selected view.
    """
    options: dict[str, Any] = {
        "bandwidth": "auto" if bandwidth == "auto" else {"pixels": float(bandwidth)},
        "views": None if views is None else [int(v) for v in views],
        "outlier_factor": float(outlier_factor),
        "min_effective_samples": float(min_effective_samples),
        "min_effective_views": float(min_effective_views),
    }
    payload = _native.residual_map(
        _export_payload(result), list(image_size), camera, columns, options
    )
    return ResidualMap.from_payload(cast(Mapping[str, Any], payload))


def projection_difference(
    a: CameraParams | Mapping[str, Any],
    b: CameraParams | Mapping[str, Any],
    image_size: tuple[int, int],
    columns: int = 64,
    compensation: str = "rotation",
    fit_points: Sequence[Sequence[float]] | None = None,
) -> ProjectionDifference:
    """Where two calibrations of one camera project the same ray.

    At each node ``u`` of ``a``'s image, ``b(R·ray) − u`` in pixels, ``ray``
    the ray ``a`` sees through ``u`` and ``R`` the rotation of ``b``'s frame
    that brings its projections closest to ``a``'s over the fit region (the
    gauge between a camera's intrinsics and its orientation). The cameras
    can be of different models. See
    :class:`~vision_calibration.maps.ProjectionDifference`.

    Parameters
    ----------
    a:
        The reference camera, e.g. ``result.export["camera"]``; the grid is
        its image.
    b:
        The compared camera.
    image_size:
        ``(width, height)`` of the cameras' images, pixels.
    columns:
        Grid columns; the stride is ``ceil(width / columns)``.
    compensation:
        ``"rotation"`` (fit the rotation) or ``"none"`` (compare the camera
        frames as calibrated).
    fit_points:
        Pixels ``(x, y)`` of ``a``'s image (a list or an ``(n, 2)`` array)
        whose blocks the rotation
        is fitted on: the observed features, where the data constrained the
        calibrations. ``None`` fits every node with a value, corners
        included.

    Raises
    ------
    ValueError
        If a camera is not finite or its sensor homography is not invertible,
        ``compensation`` is unknown, the image or ``columns`` is empty, or
        fewer than three nodes of the fit region have a value.
    """
    points = (
        None
        if fit_points is None
        else [[float(p[0]), float(p[1])] for p in fit_points]
    )
    payload = _native.projection_difference(
        a if isinstance(a, Mapping) else a.to_payload(),
        b if isinstance(b, Mapping) else b.to_payload(),
        list(image_size),
        columns,
        compensation,
        points,
    )
    return ProjectionDifference.from_payload(cast(Mapping[str, Any], payload))


def compare_runs(
    runs: Sequence[ComparedRun | Mapping[str, Any]],
    compensation: str = "rotation",
    grid_columns: int = 64,
    thresholds: QualityThresholds | None = None,
) -> RunComparison:
    """Calibrations of one rig side by side against the first, the reference.

    For each later run and each camera both have (matched by id): the
    parameters with their stated σ, ``delta = other − reference`` and
    ``delta_over_reference_sigma`` (materiality: how large the change is at
    the precision the reference claims, not a test), one joint test of all
    parameters, the projection difference over the image, the rig poses
    relative to the reference's reference camera, the hand-eye and the laser
    planes. A statistical test is reported only where the run's stated
    relation to the reference makes one valid: independent captures
    (``σ_Δ² = σ_ref² + σ_other²``) and nested observations under one
    configuration (the Hausman form on one noise level); otherwise a
    :class:`~vision_calibration.NoDifferenceTest` (or
    :class:`~vision_calibration.NoJointTest`) with the reason. A nested test
    is not valid
    for observations left out because of their residuals. A stated relation
    the exports contradict is refused (``relation_refused``).

    Parameters
    ----------
    runs:
        At least two runs of one workflow, each a
        :class:`~vision_calibration.ComparedRun` or a mapping of its fields:
        ``name``,
        ``export`` (a calibration result, or its export as a dict),
        ``camera_ids`` (one per camera, in camera order), ``image_sizes``
        (``(width, height)`` per camera), and optionally ``config`` (the
        configuration the run was calibrated with, its workflow's or a
        dataset-runner payload; with both runs', a difference lists the
        configuration changes) and ``relation`` (how the run's observations
        relate to the first run's, e.g. ``vc.IndependentRelation()`` or
        ``vc.NestedRelation(smaller="other")``, or their payloads
        ``{"kind": "independent"}``; absent for unknown, which
        never yields a test, and on the first run).
    compensation:
        ``"rotation"`` or ``"none"``: how the projection difference aligns
        the two camera frames.
    grid_columns:
        Grid columns of the projection difference.
    thresholds:
        The limits each run's quality verdict is judged by; ``None`` for the
        defaults.

    Raises
    ------
    ValueError
        If fewer than two runs are given, they are of different workflows,
        the ids or sizes are not one per camera, a run shares no camera id
        with the reference, a shared camera's image sizes differ, or the first
        run states a relation.
    """
    payload_runs = [_compared_run_payload(run) for run in runs]
    options: dict[str, Any] = {"compensation": compensation, "grid_columns": grid_columns}
    if thresholds is not None:
        options["thresholds"] = thresholds.to_payload()
    payload = _native.compare_runs(payload_runs, options)
    return RunComparison.from_payload(cast(Mapping[str, Any], payload))


def run_projection_difference(
    reference: ComparedRun | Mapping[str, Any],
    other: ComparedRun | Mapping[str, Any],
    camera: str,
    compensation: str = "rotation",
    grid_columns: int = 64,
) -> ProjectionDifference | ProjectionUnavailable:
    """One camera's projection difference between two runs, with its planes.

    The difference :func:`compare_runs` summarizes in the camera's
    ``projection``, by the same computation: on the reference's image of the
    camera, ``other − reference`` at the reference's rays after
    ``compensation``, fitted on the grid blocks either run's features of the
    camera cover. With the same ``compensation`` and ``grid_columns``, each
    number of the comparison's summary is a field of the result
    (``rotation_deg`` its ``rotation_angle_rad`` in degrees).

    Parameters
    ----------
    reference:
        The reference run, as each run of :func:`compare_runs`: a
        :class:`~vision_calibration.ComparedRun` or a mapping of its fields.
    other:
        The run compared with it.
    camera:
        The camera's id; cameras are matched by id.
    compensation:
        ``"rotation"`` or ``"none"``: how the two camera frames are aligned.
    grid_columns:
        Grid columns; the stride is ``ceil(width / grid_columns)``.

    Returns
    -------
    ProjectionDifference or str
        The :class:`~vision_calibration.maps.ProjectionDifference`, or the
        reason it cannot be made (``"too_few_nodes"``, ``"singular"``,
        ``"not_central"``, ``"invalid_image"``), as the comparison states it.

    Raises
    ------
    ValueError
        If the runs are of different workflows, the ids or sizes are not one
        per camera, a run has no camera ``camera``, its image sizes differ
        between the runs, or ``grid_columns`` is 0.
    """
    options = {"compensation": compensation, "grid_columns": grid_columns}
    payload = _native.run_projection_difference(
        _compared_run_payload(reference), _compared_run_payload(other), camera, options
    )
    if isinstance(payload, str):
        return cast(ProjectionUnavailable, payload)
    return ProjectionDifference.from_payload(cast(Mapping[str, Any], payload))
