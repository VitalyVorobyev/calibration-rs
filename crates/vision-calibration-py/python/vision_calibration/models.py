"""Public high-level models for :mod:`vision_calibration`.

These dataclasses provide a Python-native API surface with explicit fields,
defaults, and docstrings. Wrapper functions in :mod:`vision_calibration`
accept these models and convert them to the serde payloads expected by Rust.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping, TypeAlias, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _vision_calibration as _native
from .residuals import PerFeatureResiduals
from ._generated_types import (
    DistortionKind,
    ProjectionKind,
    SensorKind,
    HandeyeMethod,
    HandeyeMode,
    LaserlineResidualType,
    LaserScatter,
    ProblemKind,
    RobotSigmaParts,
    RobustLoss,
    SolverBackend,
)

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]

@dataclass(slots=True)
class IntrinsicsInitConfig:
    """Shared per-camera linear-initialization stage.

    Zhang's method plus an iterative Brown-Conrady distortion fit. Shared by
    every intrinsics-bearing problem's ``intrinsics_init`` config group.
    The fit estimates only the distortion terms the camera's solves estimate
    (its ``camera.fix`` lists), and holds the tangential terms while a sensor
    tilt is estimated.
    """

    iterations: int = 2
    #: Hold ``k3`` at zero in the linear stage even where the camera's solves
    #: estimate it.
    fix_k3: bool = True
    #: Hold ``k1`` and ``k2`` in the linear stage wherever the camera does not
    #: estimate them (held by ``camera.fix.distortion``, or absent from its
    #: distortion model): each at the distortion seed's value of that name
    #: when a seed gives one, else at zero, so Zhang's method estimates the
    #: intrinsics under the distortion the solves keep (for a fisheye camera,
    #: the bearing-based initializer does). Default ``False``: for a pinhole
    #: camera those terms are fitted linearly, and a held one stays at that
    #: fit; a fisheye camera holds them at zero, seed or not. The planar
    #: Scheimpflug warm start from a seeded tilt and focal length chooses its
    #: own leading radial start.
    hold_fixed_k1_k2: bool = False

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "iterations": int(self.iterations),
            "fix_k3": bool(self.fix_k3),
        }
        if self.hold_fixed_k1_k2:
            payload["hold_fixed_k1_k2"] = True
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "IntrinsicsInitConfig":
        cfg = cls()
        for key, value in mapping.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown IntrinsicsInitConfig field: {key}")
            setattr(cfg, key, value)
        return cfg


@dataclass(slots=True)
class SolverConfig:
    """Solver engine settings: iteration cap, verbosity and backend. The
    robust loss of each residual family lives in the stage's own
    ``reprojection_loss`` / ``laser_loss``."""

    max_iters: int = 50
    verbosity: int = 0
    #: Engine that linearizes the problem: ``"tiny_solver"`` (default) or
    #: ``"factrs"``. Both reach the same minimizer.
    backend: SolverBackend = "tiny_solver"

    def to_payload(self) -> dict[str, Any]:
        return {
            "max_iters": int(self.max_iters),
            "verbosity": int(self.verbosity),
            "backend": str(self.backend),
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SolverConfig":
        cfg = cls()
        for key, value in mapping.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown SolverConfig field: {key}")
            setattr(cfg, key, value)
        return cfg


def _loss_none() -> RobustLoss:
    return {"kind": "none"}


def _loss_huber() -> RobustLoss:
    return {"kind": "huber", "scale": 1.0}


@dataclass(slots=True)
class IntrinsicsOptimizeConfig:
    """The per-camera intrinsics refinement stage (``intrinsics_optimize``):
    each camera solved on its own views before the joint stages.

    ``reprojection_loss`` is the robust loss on the target-corner reprojection
    residuals of this stage (scale in pixels). The default ``none`` is plain
    least squares. A redescending loss (``cauchy``, ``arctan``) needs a good
    start, so a convex ``huber`` here and the redescending one in the final
    stage is a sound pairing.
    """

    reprojection_loss: RobustLoss = field(default_factory=_loss_none)

    def to_payload(self) -> dict[str, Any]:
        return {"reprojection_loss": cast(Any, self.reprojection_loss)}

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "IntrinsicsOptimizeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown IntrinsicsOptimizeConfig field: {key}")
            setattr(cfg, key, value)
        return cfg


@dataclass(slots=True)
class PlanarOptimizeConfig:
    """Non-linear refinement stage of planar intrinsics calibration.

    ``reprojection_loss`` is the robust loss on the reprojection residuals
    (scale in pixels; default ``none``). ``fix_poses`` lists the views whose
    poses stay fixed (default none: the board fixes the target frame, and a
    fixed pose makes the reported uncertainty conditional on it).
    """

    reprojection_loss: RobustLoss = field(default_factory=_loss_none)
    fix_poses: list[int] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            "reprojection_loss": cast(Any, self.reprojection_loss),
            "fix_poses": [int(i) for i in self.fix_poses],
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PlanarOptimizeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "fix_poses":
                cfg.fix_poses = [int(i) for i in cast(list[Any], value)]
            elif key == "reprojection_loss":
                cfg.reprojection_loss = cast(RobustLoss, value)
            else:
                raise ValueError(f"unknown PlanarOptimizeConfig field: {key}")
        return cfg


@dataclass(slots=True)
class PlaneOptimizeConfig:
    """Laser-plane refinement stage of rig laserline device calibration (the
    ``optimize`` group).

    ``laser_residual_type`` picks the laser residual; ``laser_loss`` is the
    robust loss on it, its scale in the residual's unit (pixels for the line
    distance, metres for point-to-plane). ``estimate_bend`` also estimates
    the bend of each laser's sheet (:class:`LaserBend`), and needs the
    config's ``laser_apexes_cam``; default ``False``, planes.
    ``estimate_shape`` also estimates the shape of each laser's sheet beyond its
    bend (:class:`LaserShape`), and needs ``estimate_bend``; default ``False``.
    """

    laser_loss: RobustLoss = field(default_factory=_loss_huber)
    laser_residual_type: LaserlineResidualType = "line_dist_normalized"
    estimate_bend: bool = False
    estimate_shape: bool = False

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "laser_loss": cast(Any, self.laser_loss),
            "laser_residual_type": self.laser_residual_type,
        }
        if self.estimate_bend:
            payload["estimate_bend"] = True
        if self.estimate_shape:
            payload["estimate_shape"] = True
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PlaneOptimizeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown PlaneOptimizeConfig field: {key}")
            setattr(cfg, key, value)
        return cfg


@dataclass(slots=True)
class RobotPosePrior:
    """The robot's accuracy as a zero-mean prior on the per-view pose
    corrections of :class:`RobotPoseConfig`.

    ``rot_sigma`` (radians) and ``trans_sigma`` (metres) are the standard
    deviations of the tool's orientation and position error per gripper
    axis. The prior is weighed against the corner residuals at their
    estimated pixel noise. With ``estimate_sigma`` (the default) they are
    starting values: the solve estimates the robot's error from the
    corrections and reports it as the export's ``robot_refinement.sigma``.
    Without it the result's covariance takes them as the robot's true
    accuracy.

    ``discount_view_scatter`` (off by default; requires ``estimate_sigma``)
    leaves corner noise correlated within views out of the estimated robot
    error, as far as the corrections resolve it. It helps where a detector
    bias shifts a view's corners in patches; the parts of the estimate the
    corrections do not resolve are reported in ``robot_refinement.unresolved``
    and stay upper bounds. It is off by default because the scale it removes
    is measured on the shared parameters, not on the poses.
    """

    rot_sigma: float = 0.5 * 3.141592653589793 / 180.0
    trans_sigma: float = 0.001
    estimate_sigma: bool = True
    discount_view_scatter: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {
            "rot_sigma": float(self.rot_sigma),
            "trans_sigma": float(self.trans_sigma),
            "estimate_sigma": bool(self.estimate_sigma),
            "discount_view_scatter": bool(self.discount_view_scatter),
        }


@dataclass(slots=True)
class RobotPoseConfig:
    """Shared robot-pose refinement settings for hand-eye BA.

    By default (``RobotPoseConfig()``) every view's robot pose gets an se(3)
    correction in the gripper frame under the prior ``prior``
    (:class:`RobotPosePrior`). :meth:`exact` takes the robot poses as exact:
    ``prior`` is ``None``.
    """

    prior: RobotPosePrior | None = field(default_factory=RobotPosePrior)

    @classmethod
    def exact(cls) -> "RobotPoseConfig":
        """Take the robot poses as exact: no corrections, no prior."""
        return cls(prior=None)

    @classmethod
    def refine(
        cls,
        rot_sigma: float = 0.5 * 3.141592653589793 / 180.0,
        trans_sigma: float = 0.001,
        estimate_sigma: bool = True,
        discount_view_scatter: bool = False,
    ) -> "RobotPoseConfig":
        """Refine the robot poses under the prior given."""
        return cls(
            prior=RobotPosePrior(rot_sigma, trans_sigma, estimate_sigma, discount_view_scatter)
        )

    def to_payload(self) -> dict[str, Any]:
        if self.prior is None:
            return {"kind": "exact"}
        return {"kind": "refine", **self.prior.to_payload()}

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "RobotPoseConfig":
        kind = mapping.get("kind")
        if kind == "exact":
            extra = set(mapping) - {"kind"}
            if extra:
                raise ValueError(f"unknown RobotPoseConfig field: {sorted(extra)[0]}")
            return cls.exact()
        if kind != "refine":
            raise ValueError(f"RobotPoseConfig kind must be 'exact' or 'refine', got {kind!r}")
        prior = RobotPosePrior()
        for key, value in mapping.items():
            if key == "kind":
                continue
            if not hasattr(prior, key):
                raise ValueError(f"unknown RobotPoseConfig field: {key}")
            setattr(prior, key, value)
        return cls(prior=prior)


@dataclass(slots=True)
class SingleCamHandeyeOptimizeConfig:
    """The final hand-eye bundle adjustment of single-camera hand-eye
    calibration (the ``handeye_optimize`` group).

    ``reprojection_loss`` is the robust loss on the reprojection residuals
    (scale in pixels; default ``none``); ``robot_poses`` sets robot-pose
    refinement.
    """

    reprojection_loss: RobustLoss = field(default_factory=_loss_none)
    robot_poses: RobotPoseConfig = field(default_factory=RobotPoseConfig)

    def to_payload(self) -> dict[str, Any]:
        return {
            "reprojection_loss": cast(Any, self.reprojection_loss),
            "robot_poses": self.robot_poses.to_payload(),
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SingleCamHandeyeOptimizeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "robot_poses":
                cfg.robot_poses = (
                    value
                    if isinstance(value, RobotPoseConfig)
                    else RobotPoseConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "reprojection_loss":
                cfg.reprojection_loss = cast(RobustLoss, value)
            else:
                raise ValueError(f"unknown SingleCamHandeyeOptimizeConfig field: {key}")
        return cfg


@dataclass(slots=True)
class RobotPoseSigma:
    """A robot's pose error: standard deviations of the tool's orientation
    error about each gripper axis (``rot_sigma``, radians) and of its
    position error along each (``trans_sigma``, metres)."""

    rot_sigma: float
    trans_sigma: float

    def to_payload(self) -> dict[str, Any]:
        return {"rot_sigma": float(self.rot_sigma), "trans_sigma": float(self.trans_sigma)}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> "RobotPoseSigma | None":
        if payload is None:
            return None
        return cls(
            rot_sigma=float(payload["rot_sigma"]), trans_sigma=float(payload["trans_sigma"])
        )


@dataclass(slots=True)
class RobotRefinement:
    """The robot-pose correction a refining hand-eye solve estimated.

    ``deltas`` holds one se(3) tangent ``[rx, ry, rz, tx, ty, tz]`` per view,
    in the gripper frame: the view's corrected pose is
    ``base_se3_gripper · exp(delta)``. ``sigma`` is the robot's pose error the
    corrections were weighed with (estimated with
    ``robot_poses.prior.estimate_sigma``). With
    ``robot_poses.prior.discount_view_scatter``, ``unresolved`` names the
    parts of the estimated ``sigma`` that are upper bounds rather than
    estimates (``"rotation"``, ``"translation"`` or ``"both"``): the
    corrections could not separate the robot's error there from corner noise
    correlated within views. ``None`` otherwise.

    ``corrected_base_se3_gripper`` holds each view's corrected robot pose
    ``base_se3_gripper · exp(delta)``, in view order: the measured gripper
    pose in the robot base frame with its correction applied, the pose the
    solved hand-eye chain goes through. ``None`` for a result written before
    the field existed.
    """

    deltas: list[list[float]]
    sigma: RobotPoseSigma
    unresolved: RobotSigmaParts | None = None
    corrected_base_se3_gripper: list[Pose] | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "deltas": [[float(v) for v in d] for d in self.deltas],
            "sigma": self.sigma.to_payload(),
        }
        if self.unresolved is not None:
            payload["unresolved"] = self.unresolved
        if self.corrected_base_se3_gripper is not None:
            payload["corrected_base_se3_gripper"] = [
                p.to_payload() for p in self.corrected_base_se3_gripper
            ]
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> "RobotRefinement | None":
        if payload is None:
            return None
        sigma = RobotPoseSigma.from_payload(cast(Mapping[str, Any], payload["sigma"]))
        assert sigma is not None
        return cls(
            deltas=[[float(v) for v in d] for d in cast(list[Any], payload["deltas"])],
            sigma=sigma,
            unresolved=cast("RobotSigmaParts | None", payload.get("unresolved")),
            corrected_base_se3_gripper=(
                None
                if payload.get("corrected_base_se3_gripper") is None
                else [
                    Pose.from_payload(cast(Mapping[str, Any], p))
                    for p in cast(list[Any], payload["corrected_base_se3_gripper"])
                ]
            ),
        )


@dataclass(slots=True)
class HandeyeInitConfig:
    """Shared hand-eye linear-initialization settings.

    ``method`` picks the closed-form solver: ``"tsai_lenz"`` (default),
    ``"park_martin"``, ``"daniilidis"`` or ``"shah"``; ``shah`` also
    estimates the fixed target (eye-in-hand) or camera (eye-to-hand) pose
    over all views. ``min_motion_angle_deg`` is the smallest rotation between
    two views, in the robot and in the camera, for the pair to enter the
    solve.
    """

    handeye_mode: HandeyeMode = "eye_in_hand"
    method: HandeyeMethod = "tsai_lenz"
    min_motion_angle_deg: float = 5.0

    def to_payload(self) -> dict[str, Any]:
        return {
            "handeye_mode": self.handeye_mode,
            "method": self.method,
            "min_motion_angle_deg": float(self.min_motion_angle_deg),
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "HandeyeInitConfig":
        cfg = cls()
        for key, value in mapping.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown HandeyeInitConfig field: {key}")
            setattr(cfg, key, value)
        return cfg


@dataclass(frozen=True, slots=True)
class MeanPoseAveraging:
    """The plain average of every pose sample (the default
    ``RigConfig.pose_averaging``): the mean translation and the normalized
    mean quaternion."""

    def to_payload(self) -> dict[str, Any]:
        return {"kind": "mean"}


@dataclass(frozen=True, slots=True)
class RobustMeanOptions:
    """Robust pose averaging: Huber weights from the medoid of the samples,
    optionally a rejection cutoff, so a few bad target poses do not pull
    the average.

    The two scales are required, as they depend on the target's units and
    the expected noise: ``rotation_scale`` in radians and
    ``translation_scale`` in the target's point units (for example two
    degrees and 5 mm on a target in metres), each near the error expected
    of a good pose. Residuals are in units of these scales.
    """

    rotation_scale: float
    translation_scale: float
    #: Maximum reweighting iterations; 0 returns the medoid.
    max_iters: int = 30
    #: Stop once an update is at most this size (scaled units); a
    #: nonpositive value runs every iteration.
    tolerance: float = 1e-8
    #: Huber threshold (scaled units); ``None`` weights every sample alike.
    huber_threshold: float | None = 1.345
    #: Discard samples beyond this residual (scaled units); ``None`` keeps all.
    rejection_threshold: float | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "robust",
            "rotation_scale": float(self.rotation_scale),
            "translation_scale": float(self.translation_scale),
            "max_iters": int(self.max_iters),
            "tolerance": float(self.tolerance),
            "huber_threshold": _optional_float(self.huber_threshold),
            "rejection_threshold": _optional_float(self.rejection_threshold),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RobustMeanOptions":
        """The options of a ``{"kind": "robust", ...}`` payload: the scales
        required, the rest defaulted, an unknown key an error."""
        values = {key: value for key, value in payload.items() if key != "kind"}
        try:
            return cls(**values)
        except TypeError as err:  # a missing scale or an unknown key
            raise ValueError(f"RobustMeanOptions: {err}") from None


PoseAveraging: TypeAlias = MeanPoseAveraging | RobustMeanOptions
"""How the linear rig fit averages pose samples: the plain mean (default) or
the robust mean."""


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _pose_averaging_from_value(value: Any) -> PoseAveraging:
    if isinstance(value, (MeanPoseAveraging, RobustMeanOptions)):
        return value
    payload = cast(Mapping[str, Any], value)
    kind = payload.get("kind")
    if kind == "mean":
        extra = sorted(set(payload) - {"kind"})
        if extra:
            raise ValueError(f"unknown MeanPoseAveraging fields: {extra}")
        return MeanPoseAveraging()
    if kind == "robust":
        return RobustMeanOptions.from_payload(payload)
    raise ValueError(f"unknown pose averaging kind: {kind!r}")


@dataclass(slots=True)
class RigConfig:
    """Shared multi-camera rig frame options: reference camera and
    rig-BA scope. Mirrors ``vision_calibration_pipeline::common::config::RigConfig``.
    """

    reference_camera_idx: int = 0
    #: Refine each camera's intrinsics jointly with the rig (default), so the
    #: result's covariance includes them.
    refine_intrinsics: bool = True
    #: Refine each tilted camera's sensor tilt in the rig bundle adjustment
    #: (default), so the result's covariance includes it; ``False`` holds it
    #: at the camera's own estimate. No effect for untilted cameras.
    refine_sensor: bool = True
    #: Robust loss on the target-corner reprojection residuals of the rig
    #: bundle adjustment (scale in pixels). Default ``none``.
    reprojection_loss: RobustLoss = field(default_factory=_loss_none)
    #: How ``step_rig_init`` averages the per-camera target poses: each
    #: camera link over the views two cameras share, each view's rig pose
    #: over its cameras. :class:`MeanPoseAveraging` (default) or
    #: :class:`RobustMeanOptions`, which down-weights a few bad poses. A
    #: seeded rig skips the fit; an average of one or two samples cannot
    #: reject an outlier. Left out of the payload when the mean.
    pose_averaging: PoseAveraging = field(default_factory=MeanPoseAveraging)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "reference_camera_idx": int(self.reference_camera_idx),
            "refine_intrinsics": bool(self.refine_intrinsics),
            "refine_sensor": bool(self.refine_sensor),
            "reprojection_loss": cast(Any, self.reprojection_loss),
        }
        if not isinstance(self.pose_averaging, MeanPoseAveraging):
            payload["pose_averaging"] = self.pose_averaging.to_payload()
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "RigConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "pose_averaging":
                cfg.pose_averaging = _pose_averaging_from_value(value)
            elif not hasattr(cfg, key):
                raise ValueError(f"unknown RigConfig field: {key}")
            else:
                setattr(cfg, key, value)
        return cfg


@dataclass(frozen=True, slots=True)
class StatedCoverThickness:
    """A cover thickness that is known (metres, ≥ 0) and held fixed."""

    thickness_m: float

    def to_payload(self) -> dict[str, Any]:
        return {"kind": "stated", "thickness_m": float(self.thickness_m)}


@dataclass(frozen=True, slots=True)
class EstimateCoverThickness:
    """A cover thickness estimated from ``initial_m`` metres (0 is a fine
    start). Observable only where two or more cameras see the target in one
    view; the result carries the estimate and its standard deviation
    (``target.cover_thickness``)."""

    initial_m: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        return {"kind": "estimate", "initial_m": float(self.initial_m)}


CoverThickness: TypeAlias = StatedCoverThickness | EstimateCoverThickness
"""How a cover's thickness enters the calibration: stated or estimated."""


def _cover_thickness_from_payload(payload: Mapping[str, Any]) -> CoverThickness:
    kind = payload.get("kind")
    if kind == "stated":
        return StatedCoverThickness(thickness_m=float(payload["thickness_m"]))
    if kind == "estimate":
        return EstimateCoverThickness(initial_m=float(payload["initial_m"]))
    raise ValueError(f"unknown cover thickness kind: {kind!r}")


@dataclass(frozen=True, slots=True)
class TargetCoverSpec:
    """A transparent plane-parallel cover over the target's pattern (the
    front glass of a display, a protective plate): its thickness, stated or
    estimated, and its refractive index.

    Every camera sees each feature displaced by refraction toward its own
    foot point on the target. The part of that displacement that is the
    same at every viewing angle is a shift of the target along its normal,
    which the target pose takes up; so the thickness is estimable only where
    one target pose is seen from several directions (two or more cameras in
    a view), and the index (default 1.5) is given, not estimated. The same
    value is a manifest's ``target_cover``.

    ``laser_scatter`` says where a laser line projected on the target
    scatters: ``"cover_top"`` on the cover's top surface (a matte or
    anti-glare top, seen directly), or ``"pattern"`` on the pattern under a
    clear cover (the sheet refracts entering the cover and the scattered
    light is seen through it). It has no default: the laser workflows
    require it with a cover, the others ignore it.
    """

    thickness: CoverThickness
    refractive_index: float = 1.5
    laser_scatter: LaserScatter | None = None

    @classmethod
    def stated(
        cls,
        thickness_m: float,
        refractive_index: float = 1.5,
        laser_scatter: LaserScatter | None = None,
    ) -> "TargetCoverSpec":
        """A cover of known thickness (metres), held fixed."""
        return cls(StatedCoverThickness(thickness_m), refractive_index, laser_scatter)

    @classmethod
    def estimated(
        cls,
        initial_m: float = 0.0,
        refractive_index: float = 1.5,
        laser_scatter: LaserScatter | None = None,
    ) -> "TargetCoverSpec":
        """A cover whose thickness is estimated from ``initial_m`` metres."""
        return cls(EstimateCoverThickness(initial_m), refractive_index, laser_scatter)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "thickness": self.thickness.to_payload(),
            "refractive_index": float(self.refractive_index),
        }
        if self.laser_scatter is not None:
            payload["laser_scatter"] = self.laser_scatter
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TargetCoverSpec":
        unknown = set(payload) - {"thickness", "refractive_index", "laser_scatter"}
        if unknown:
            raise ValueError(f"unknown TargetCoverSpec fields: {sorted(unknown)}")
        scatter = payload.get("laser_scatter")
        if scatter is not None and scatter not in ("cover_top", "pattern"):
            raise ValueError(f"unknown laser_scatter: {scatter!r}")
        return cls(
            thickness=_cover_thickness_from_payload(
                cast(Mapping[str, Any], payload["thickness"])
            ),
            refractive_index=float(payload.get("refractive_index", 1.5)),
            laser_scatter=cast("LaserScatter | None", scatter),
        )


@dataclass(frozen=True, slots=True)
class BlurShiftConfig:
    """Model each feature's observed centre as moved by ``σ·c`` px with its
    blur width ``σ`` (the feature's blur, which the ring-grid detector
    measures), ``c`` estimated per camera.

    The shift at the mean blur is a principal-point shift, so ``c`` is
    estimated from how the blur widths vary across a camera's features:
    every feature needs a blur, and the widths must vary by at least 5 % of
    their mean; otherwise the calibration refuses before any work. It has
    no options yet.
    """

    def to_payload(self) -> dict[str, Any]:
        return {}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "BlurShiftConfig":
        if payload:
            raise ValueError(f"unknown BlurShiftConfig fields: {sorted(payload)}")
        return cls()


@dataclass(slots=True)
class TargetConfig:
    """The target beyond its points (the ``target`` group of the rig and
    planar configs): a transparent ``cover`` over the pattern, and a
    ``blur_shift`` of the feature centres, or neither (default)."""

    cover: TargetCoverSpec | None = None
    blur_shift: BlurShiftConfig | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.cover is not None:
            payload["cover"] = self.cover.to_payload()
        if self.blur_shift is not None:
            payload["blur_shift"] = self.blur_shift.to_payload()
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "TargetConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "cover":
                if value is None or isinstance(value, TargetCoverSpec):
                    cfg.cover = value
                else:
                    cfg.cover = TargetCoverSpec.from_payload(cast(Mapping[str, Any], value))
            elif key == "blur_shift":
                if value is None or isinstance(value, BlurShiftConfig):
                    cfg.blur_shift = value
                else:
                    cfg.blur_shift = BlurShiftConfig.from_payload(
                        cast(Mapping[str, Any], value)
                    )
            else:
                raise ValueError(f"unknown TargetConfig field: {key}")
        return cfg


def _target_config_from_value(value: Any) -> TargetConfig:
    if isinstance(value, TargetConfig):
        return value
    return TargetConfig.from_mapping(cast(Mapping[str, Any], value))


@dataclass(frozen=True, slots=True)
class TargetCover:
    """The cover a calibration modelled: its thickness (metres; estimated or
    stated) and refractive index. An estimated thickness's standard deviation
    is ``target.cover_thickness`` in the result's covariance."""

    thickness_m: float
    refractive_index: float

    def to_payload(self) -> dict[str, Any]:
        return {
            "thickness_m": float(self.thickness_m),
            "refractive_index": float(self.refractive_index),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> "TargetCover | None":
        if payload is None:
            return None
        return cls(
            thickness_m=float(payload["thickness_m"]),
            refractive_index=float(payload["refractive_index"]),
        )


@dataclass(frozen=True, slots=True)
class BlurShift:
    """A camera's blur shift: a feature of blur width ``σ`` px is observed
    ``σ·(u, v)`` px from the projection of its target point. Their standard
    deviations are ``blur_shift.u`` / ``blur_shift.v`` in a planar result's
    covariance, ``cam<i>.blur_shift.u`` / ``.v`` in a rig's."""

    u: float
    v: float

    def shift_px(self, sigma_px: float) -> tuple[float, float]:
        """The shift of a feature of blur width ``sigma_px``, ``(du, dv)`` px."""
        return (self.u * sigma_px, self.v * sigma_px)

    def to_payload(self) -> dict[str, Any]:
        return {"u": float(self.u), "v": float(self.v)}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> "BlurShift | None":
        if payload is None:
            return None
        return cls(u=float(payload["u"]), v=float(payload["v"]))


def _blur_shifts_from_payload(payload: Any) -> "list[BlurShift] | None":
    if payload is None:
        return None
    return [
        cast(BlurShift, BlurShift.from_payload(cast(Mapping[str, Any], s)))
        for s in cast(list[Any], payload)
    ]


@dataclass(slots=True)
class CameraModelSpec:
    """Camera model: one kind per slot.

    ``projection`` is ``"pinhole"`` or ``"equidistant"`` (fisheye);
    ``distortion`` is one of ``"none"``, ``"brown_conrady5"``, ``"rational8"``,
    ``"thin_prism9"``, ``"division1"``, ``"kannala_brandt4"``; ``sensor`` is
    ``"identity"`` or ``"scheimpflug"`` (tilted sensor). Every calibration
    workflow takes either projection; ``"equidistant"`` with
    ``"kannala_brandt4"`` is the Kannala-Brandt fisheye camera of OpenCV's
    ``fisheye`` module.
    """

    projection: ProjectionKind = "pinhole"
    distortion: DistortionKind = "brown_conrady5"
    sensor: SensorKind = "identity"

    def to_payload(self) -> dict[str, Any]:
        return {
            "projection": self.projection,
            "distortion": self.distortion,
            "sensor": self.sensor,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CameraModelSpec":
        cfg = cls()
        for key, value in payload.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown CameraModelSpec field: {key}")
            setattr(cfg, key, value)
        return cfg


@dataclass(slots=True)
class CameraFix:
    """Camera parameters held fixed during refinement, by parameter name.

    Each slot lists the names to fix: ``intrinsics`` (``fx, fy, cx, cy``),
    ``projection``, ``distortion`` (names of the chosen distortion model, e.g.
    ``k1, k2, k3, p1, p2`` for ``brown_conrady5`` or ``lambda`` for
    ``division1``) and ``sensor`` (``tilt_x, tilt_y``). ``None`` keeps the
    model default for that slot (``k3`` fixed for ``brown_conrady5``; under a
    Scheimpflug sensor everything but the leading distortion terms); an empty
    list fixes nothing. Unknown names are rejected by the solver.
    """

    intrinsics: list[str] | None = None
    projection: list[str] | None = None
    distortion: list[str] | None = None
    sensor: list[str] | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for name in ("intrinsics", "projection", "distortion", "sensor"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = [str(v) for v in value]
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CameraFix":
        cfg = cls()
        for key, value in payload.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown CameraFix field: {key}")
            setattr(cfg, key, None if value is None else [str(v) for v in value])
        return cfg


@dataclass(slots=True)
class CameraConfig:
    """Camera model plus the parameters fixed during refinement."""

    model: CameraModelSpec = field(default_factory=CameraModelSpec)
    fix: CameraFix = field(default_factory=CameraFix)

    def to_payload(self) -> dict[str, Any]:
        return {"model": self.model.to_payload(), "fix": self.fix.to_payload()}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CameraConfig":
        cfg = cls()
        for key, value in payload.items():
            if key == "model":
                cfg.model = (
                    value
                    if isinstance(value, CameraModelSpec)
                    else CameraModelSpec.from_payload(cast(Mapping[str, Any], value))
                )
            elif key == "fix":
                cfg.fix = (
                    value
                    if isinstance(value, CameraFix)
                    else CameraFix.from_payload(cast(Mapping[str, Any], value))
                )
            else:
                raise ValueError(f"unknown CameraConfig field: {key}")
        return cfg


@dataclass(slots=True)
class CameraOverride:
    """Per-camera model and fix lists for one camera of a rig.

    ``camera`` is the rig camera index; ``model`` and ``fix`` replace the
    rig-wide :class:`CameraConfig` for that camera. A camera index out of
    range or listed twice is rejected by the solver before any work.
    """

    camera: int
    model: CameraModelSpec = field(default_factory=CameraModelSpec)
    fix: CameraFix = field(default_factory=CameraFix)

    def to_payload(self) -> dict[str, Any]:
        return {
            "camera": int(self.camera),
            "model": self.model.to_payload(),
            "fix": self.fix.to_payload(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CameraOverride":
        if "camera" not in payload:
            raise ValueError("CameraOverride payload missing required 'camera'")
        cfg = cls(camera=int(payload["camera"]))
        for key, value in payload.items():
            if key == "camera":
                continue
            if key == "model":
                cfg.model = (
                    value
                    if isinstance(value, CameraModelSpec)
                    else CameraModelSpec.from_payload(cast(Mapping[str, Any], value))
                )
            elif key == "fix":
                cfg.fix = (
                    value
                    if isinstance(value, CameraFix)
                    else CameraFix.from_payload(cast(Mapping[str, Any], value))
                )
            else:
                raise ValueError(f"unknown CameraOverride field: {key}")
        return cfg


def _camera_config_from_value(value: Any) -> CameraConfig:
    return (
        value
        if isinstance(value, CameraConfig)
        else CameraConfig.from_payload(cast(Mapping[str, Any], value))
    )


def _camera_overrides_from_value(value: Any) -> list[CameraOverride]:
    return [
        v if isinstance(v, CameraOverride) else CameraOverride.from_payload(cast(Mapping[str, Any], v))
        for v in cast(list[Any], value)
    ]


def _as_floats(values: tuple[Any, ...] | list[Any], expected: int, name: str) -> tuple[float, ...]:
    if len(values) != expected:
        raise ValueError(f"{name} must have length {expected}, got {len(values)}")
    return tuple(float(v) for v in values)


def _as_vec2(values: tuple[Any, Any] | list[Any]) -> Vec2:
    x, y = _as_floats(values, 2, "Vec2")
    return (x, y)


def _as_vec3(values: tuple[Any, Any, Any] | list[Any]) -> Vec3:
    x, y, z = _as_floats(values, 3, "Vec3")
    return (x, y, z)


def _as_quat(values: tuple[Any, Any, Any, Any] | list[Any]) -> QuatXyzw:
    x, y, z, w = _as_floats(values, 4, "QuatXyzw")
    return (x, y, z, w)


def _payload_from_maybe_model(value: Any) -> Any:
    if hasattr(value, "to_payload"):
        return value.to_payload()
    return value


@dataclass(slots=True)
class Pose:
    """Rigid pose with quaternion rotation and translation.

    Parameters
    ----------
    rotation_xyzw:
        Quaternion as `(x, y, z, w)`.
    translation_xyz:
        Translation as `(x, y, z)` in meters.
    """

    rotation_xyzw: QuatXyzw = (0.0, 0.0, 0.0, 1.0)
    translation_xyz: Vec3 = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        self.rotation_xyzw = _as_quat(list(self.rotation_xyzw))
        self.translation_xyz = _as_vec3(list(self.translation_xyz))

    def to_payload(self) -> dict[str, list[float]]:
        """Convert to Rust/serde shape."""
        return {
            "rotation": [*self.rotation_xyzw],
            "translation": [*self.translation_xyz],
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "Pose":
        """Build pose from Rust/serde shape."""
        return cls(
            rotation_xyzw=cast(tuple[float, float, float, float], tuple(payload["rotation"])),
            translation_xyz=cast(tuple[float, float, float], tuple(payload["translation"])),
        )


@dataclass(frozen=True, slots=True)
class PointCovariance:
    """Covariance of one observed image point, px²: ``[[xx, xy], [xy, yy]]``.

    It states the point's measurement noise. A calibration whose views carry
    covariances weighs each reprojection residual by its inverse (whitens
    it): an uncertain point counts less, and an elongated one is trusted more
    across its long axis than along it. A uniform weight ``w`` on every point
    corresponds to the covariance ``I / w``.

    Raises :class:`ValueError` unless the entries are finite and the matrix
    is positive definite.
    """

    xx: float
    xy: float
    yy: float

    def __post_init__(self) -> None:
        xx, xy, yy = float(self.xx), float(self.xy), float(self.yy)
        finite = all(math.isfinite(v) for v in (xx, xy, yy))
        if not (finite and xx > 0.0 and yy > 0.0 and xx * yy - xy * xy > 0.0):
            raise ValueError(
                "a point covariance must be finite and positive definite, "
                f"got [[{xx}, {xy}], [{xy}, {yy}]] px²"
            )
        object.__setattr__(self, "xx", xx)
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "yy", yy)

    @classmethod
    def isotropic(cls, sigma_px: float) -> "PointCovariance":
        """The covariance ``σ² I`` of a point with ``sigma_px`` per axis."""
        return cls(sigma_px * sigma_px, 0.0, sigma_px * sigma_px)

    def to_payload(self) -> dict[str, float]:
        return {"xx": self.xx, "xy": self.xy, "yy": self.yy}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PointCovariance":
        return cls(float(payload["xx"]), float(payload["xy"]), float(payload["yy"]))


@dataclass(frozen=True, slots=True)
class PointBlur:
    """The blur measured at one observed image point: the Gaussian PSF that
    best explains the blurred image around it, and the covariance of that
    estimate.

    ``psf_px`` is the PSF covariance ``Σ = [[xx, xy], [xy, yy]]`` as
    ``(xx, xy, yy)``, px², including the pixel's area integration (for a
    Gaussian optical PSF ``Σ_o`` seen by square pixels, ``Σ ≈ Σ_o + I/12``);
    :attr:`sigma_px` ``= √(tr Σ / 2)`` is its width (the optical PSF's
    second-moment width only for a Gaussian PSF; under defocus the
    detectors read it 5–37 % wide, depending on the target kind and the
    blur). ``cov`` is the 3×3
    covariance of ``(xx, xy, yy)``, px⁴, row-major; for chessboard and
    PuzzleBoard corners it allows for residuals correlated between
    neighbouring pixels.

    Raises :class:`ValueError` unless the entries are finite, ``Σ`` is
    positive definite and ``cov`` is symmetric and positive semi-definite
    (a ``cov`` of zeros states no precision).
    """

    psf_px: tuple[float, float, float]
    cov: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]

    def __post_init__(self) -> None:
        psf = tuple(float(v) for v in self.psf_px)
        cov = tuple(tuple(float(v) for v in row) for row in self.cov)
        if len(psf) != 3 or len(cov) != 3 or any(len(row) != 3 for row in cov):
            raise ValueError("a point blur has a 3-element psf_px and a 3×3 cov")
        xx, xy, yy = psf
        values = (*psf, *(v for row in cov for v in row))
        if not (all(math.isfinite(v) for v in values) and xx > 0.0 and yy > 0.0 and xx * yy - xy * xy > 0.0):
            raise ValueError(
                "a point blur's PSF covariance must be finite and positive definite, "
                f"got [[{xx}, {xy}], [{xy}, {yy}]] px²"
            )
        scale = max(cov[i][i] for i in range(3))
        tol = 1e-9 * scale
        symmetric = all(abs(cov[r][k] - cov[k][r]) <= tol for r in range(3) for k in range(r))
        # Semi-definite: every principal minor non-negative (to the tolerance).
        c = [[0.5 * (cov[r][k] + cov[k][r]) for k in range(3)] for r in range(3)]
        minors_1 = all(c[i][i] >= -tol for i in range(3))
        minors_2 = all(
            c[i][i] * c[j][j] - c[i][j] ** 2 >= -tol * scale for i in range(3) for j in range(i + 1, 3)
        )
        det = (
            c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1])
            - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
            + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0])
        )
        if not (symmetric and minors_1 and minors_2 and det >= -tol * scale * scale):
            raise ValueError(
                f"a point blur's covariance must be symmetric and positive semi-definite, got {cov} px⁴"
            )
        object.__setattr__(self, "psf_px", psf)
        object.__setattr__(self, "cov", cov)

    @property
    def sigma_px(self) -> float:
        """The fitted Gaussian PSF's width ``√(tr Σ / 2)``, px."""
        return math.sqrt(0.5 * (self.psf_px[0] + self.psf_px[2]))

    def to_payload(self) -> dict[str, Any]:
        return {"psf_px": list(self.psf_px), "cov": [list(row) for row in self.cov]}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PointBlur":
        return cls(
            psf_px=cast(tuple[float, float, float], tuple(payload["psf_px"])),
            cov=cast(
                tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
                tuple(tuple(row) for row in payload["cov"]),
            ),
        )


@dataclass(slots=True)
class Observation:
    """2D-3D correspondences for one camera view.

    Parameters
    ----------
    points_3d:
        Target points as `(x, y, z)` tuples.
    points_2d:
        Pixel points as `(u, v)` tuples.
    cov_px:
        Optional covariance of each pixel point (:class:`PointCovariance`,
        px²), one per point. Within one calibration input either every view
        states them or none does.
    blur:
        Optional blur measured at each pixel point (:class:`PointBlur`), one
        per point, ``None`` for a point without one. A measurement carried
        with the points; no calibration reads it.
    """

    points_3d: list[Vec3]
    points_2d: list[Vec2]
    cov_px: list[PointCovariance] | None = None
    blur: list[PointBlur | None] | None = None

    def __post_init__(self) -> None:
        self.points_3d = [_as_vec3(list(p)) for p in self.points_3d]
        self.points_2d = [_as_vec2(list(p)) for p in self.points_2d]
        if len(self.points_3d) != len(self.points_2d):
            raise ValueError(
                "points_3d and points_2d must have identical length "
                f"(got {len(self.points_3d)} vs {len(self.points_2d)})"
            )
        if self.cov_px is not None:
            if len(self.cov_px) != len(self.points_3d):
                raise ValueError(
                    "cov_px must match point count "
                    f"(got {len(self.cov_px)} vs {len(self.points_3d)})"
                )
            if not all(isinstance(c, PointCovariance) for c in self.cov_px):
                raise TypeError("cov_px entries must be PointCovariance")
        if self.blur is not None:
            if len(self.blur) != len(self.points_3d):
                raise ValueError(
                    f"blur must match point count (got {len(self.blur)} vs {len(self.points_3d)})"
                )
            if not all(b is None or isinstance(b, PointBlur) for b in self.blur):
                raise TypeError("blur entries must be PointBlur or None")
            if all(b is None for b in self.blur):
                self.blur = None

    def to_payload(self) -> dict[str, Any]:
        """Convert to Rust/serde shape."""
        payload: dict[str, Any] = {
            "points_3d": [[x, y, z] for x, y, z in self.points_3d],
            "points_2d": [[u, v] for u, v in self.points_2d],
        }
        if self.cov_px is not None:
            payload["cov_px"] = [c.to_payload() for c in self.cov_px]
        if self.blur is not None:
            payload["blur"] = [None if b is None else b.to_payload() for b in self.blur]
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "Observation":
        """Build observation from Rust/serde shape."""
        cov = cast(list[Mapping[str, Any]], payload.get("cov_px") or [])
        blur = cast(list[Mapping[str, Any] | None], payload.get("blur") or [])
        return cls(
            points_3d=[cast(Vec3, tuple(p)) for p in payload["points_3d"]],
            points_2d=[cast(Vec2, tuple(p)) for p in payload["points_2d"]],
            cov_px=[PointCovariance.from_payload(c) for c in cov] or None,
            blur=[None if b is None else PointBlur.from_payload(b) for b in blur] or None,
        )


@dataclass(slots=True)
class PlanarView:
    """Planar calibration view."""

    observation: Observation

    def to_payload(self) -> dict[str, Any]:
        return {"obs": self.observation.to_payload(), "meta": None}


@dataclass(slots=True)
class PlanarIntrinsicsInput:
    """Planar calibration dataset."""

    views: list[PlanarView]

    def to_payload(self) -> dict[str, Any]:
        return {"views": [view.to_payload() for view in self.views]}


@dataclass(slots=True)
class SingleCamHandeyeView:
    """Single-camera hand-eye view."""

    observation: Observation
    base_se3_gripper: Pose

    def to_payload(self) -> dict[str, Any]:
        return {
            "obs": self.observation.to_payload(),
            "meta": {"base_se3_gripper": self.base_se3_gripper.to_payload()},
        }


@dataclass(slots=True)
class SingleCamHandeyeInput:
    """Single-camera hand-eye dataset."""

    views: list[SingleCamHandeyeView]

    def to_payload(self) -> dict[str, Any]:
        return {"views": [view.to_payload() for view in self.views]}


@dataclass(slots=True)
class RigExtrinsicsView:
    """One frame in a multi-camera rig dataset.

    Parameters
    ----------
    cameras:
        Per-camera observation for this frame. Use `None` for a missing camera.
    """

    cameras: list[Observation | None]

    def to_payload(self) -> dict[str, Any]:
        return {
            "obs": {
                "cameras": [
                    None if obs is None else obs.to_payload()
                    for obs in self.cameras
                ]
            },
            "meta": None,
        }


@dataclass(slots=True)
class RigExtrinsicsInput:
    """Multi-camera rig dataset for extrinsics calibration."""

    num_cameras: int
    views: list[RigExtrinsicsView]

    def to_payload(self) -> dict[str, Any]:
        return {
            "num_cameras": int(self.num_cameras),
            "views": [view.to_payload() for view in self.views],
        }


@dataclass(slots=True)
class RigHandeyeView:
    """One frame in rig hand-eye calibration."""

    cameras: list[Observation | None]
    base_se3_gripper: Pose

    def to_payload(self) -> dict[str, Any]:
        return {
            "obs": {
                "cameras": [
                    None if obs is None else obs.to_payload()
                    for obs in self.cameras
                ]
            },
            "meta": {"base_se3_gripper": self.base_se3_gripper.to_payload()},
        }


@dataclass(slots=True)
class RigHandeyeInput:
    """Multi-camera rig hand-eye dataset."""

    num_cameras: int
    views: list[RigHandeyeView]

    def to_payload(self) -> dict[str, Any]:
        return {
            "num_cameras": int(self.num_cameras),
            "views": [view.to_payload() for view in self.views],
        }


@dataclass(slots=True)
class LaserlineView:
    """Single view for laserline-device calibration."""

    observation: Observation
    laser_pixels: list[Vec2]
    laser_weights: list[float] | None = None

    def __post_init__(self) -> None:
        self.laser_pixels = [_as_vec2(list(p)) for p in self.laser_pixels]
        if self.laser_weights is not None:
            if len(self.laser_weights) != len(self.laser_pixels):
                raise ValueError(
                    "laser_weights must match laser_pixels length "
                    f"(got {len(self.laser_weights)} vs {len(self.laser_pixels)})"
                )
            self.laser_weights = [float(w) for w in self.laser_weights]

    def to_payload(self) -> dict[str, Any]:
        meta: dict[str, Any] = {"laser_pixels": [[u, v] for u, v in self.laser_pixels]}
        if self.laser_weights is not None:
            meta["laser_weights"] = self.laser_weights
        return {"obs": self.observation.to_payload(), "meta": meta}


@dataclass(slots=True)
class LaserlineDeviceInput:
    """Dataset for laserline-device calibration."""

    views: list[LaserlineView]

    def to_payload(self) -> dict[str, Any]:
        return {"views": [view.to_payload() for view in self.views]}


@dataclass(slots=True)
class PlanarIntrinsicsConfig:
    """Configuration for planar intrinsics calibration.

    Grouped by stage: ``intrinsics_init`` (:class:`IntrinsicsInitConfig`) is
    the linear initialization, ``optimize`` (:class:`PlanarOptimizeConfig`)
    the non-linear refinement, ``solver`` (:class:`SolverConfig`) the engine,
    and ``camera`` (a :class:`CameraConfig`) selects the camera
    model and which of its parameters stay fixed. A tilted (Scheimpflug)
    sensor is ``camera.model.sensor = "scheimpflug"``. ``solver.max_iters``
    defaults to 120: the tilt valley needs more headroom than a plain
    intrinsics solve.
    """

    intrinsics_init: IntrinsicsInitConfig = field(default_factory=IntrinsicsInitConfig)
    solver: SolverConfig = field(default_factory=lambda: SolverConfig(max_iters=120))
    camera: CameraConfig = field(default_factory=CameraConfig)
    optimize: PlanarOptimizeConfig = field(default_factory=PlanarOptimizeConfig)
    #: A transparent cover over the target (see :class:`TargetConfig`).
    target: TargetConfig = field(default_factory=TargetConfig)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "intrinsics_init": self.intrinsics_init.to_payload(),
            "solver": self.solver.to_payload(),
            "camera": self.camera.to_payload(),
            "optimize": self.optimize.to_payload(),
        }
        if self.target.cover is not None or self.target.blur_shift is not None:
            payload["target"] = self.target.to_payload()
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PlanarIntrinsicsConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "intrinsics_init":
                cfg.intrinsics_init = (
                    value
                    if isinstance(value, IntrinsicsInitConfig)
                    else IntrinsicsInitConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "solver":
                cfg.solver = (
                    value
                    if isinstance(value, SolverConfig)
                    else SolverConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "camera":
                cfg.camera = (
                    value
                    if isinstance(value, CameraConfig)
                    else CameraConfig.from_payload(cast(Mapping[str, Any], value))
                )
            elif key == "optimize":
                cfg.optimize = (
                    value
                    if isinstance(value, PlanarOptimizeConfig)
                    else PlanarOptimizeConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "target":
                cfg.target = _target_config_from_value(value)
            else:
                raise ValueError(f"unknown PlanarIntrinsicsConfig field: {key}")
        return cfg


@dataclass(slots=True)
class SingleCamHandeyeConfig:
    """Configuration for single-camera hand-eye calibration.

    Grouped by stage: the camera model (``camera``, a :class:`CameraConfig`:
    any distortion model, an untilted or a Scheimpflug sensor), the
    per-camera ``intrinsics_init`` and ``intrinsics_optimize`` stages, the
    ``handeye_init`` linear stage, the final ``handeye_optimize`` bundle
    adjustment (loss and robot-pose refinement) and the ``solver`` engine.
    """

    camera: CameraConfig = field(default_factory=CameraConfig)
    intrinsics_init: IntrinsicsInitConfig = field(default_factory=IntrinsicsInitConfig)
    intrinsics_optimize: IntrinsicsOptimizeConfig = field(
        default_factory=IntrinsicsOptimizeConfig
    )
    handeye_init: HandeyeInitConfig = field(default_factory=HandeyeInitConfig)
    handeye_optimize: SingleCamHandeyeOptimizeConfig = field(
        default_factory=SingleCamHandeyeOptimizeConfig
    )
    solver: SolverConfig = field(default_factory=SolverConfig)
    #: A transparent cover over the target, of a stated thickness (see
    #: :class:`TargetConfig`). One camera cannot estimate the thickness, and
    #: this calibration models no blur shift.
    target: TargetConfig = field(default_factory=TargetConfig)

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "camera": self.camera.to_payload(),
            "intrinsics_init": self.intrinsics_init.to_payload(),
            "intrinsics_optimize": self.intrinsics_optimize.to_payload(),
            "handeye_init": self.handeye_init.to_payload(),
            "handeye_optimize": self.handeye_optimize.to_payload(),
            "solver": self.solver.to_payload(),
        }
        if self.target.cover is not None or self.target.blur_shift is not None:
            payload["target"] = self.target.to_payload()
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SingleCamHandeyeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "intrinsics_init":
                cfg.intrinsics_init = (
                    value
                    if isinstance(value, IntrinsicsInitConfig)
                    else IntrinsicsInitConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "intrinsics_optimize":
                cfg.intrinsics_optimize = (
                    value
                    if isinstance(value, IntrinsicsOptimizeConfig)
                    else IntrinsicsOptimizeConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "camera":
                cfg.camera = _camera_config_from_value(value)
            elif key == "handeye_init":
                cfg.handeye_init = (
                    value
                    if isinstance(value, HandeyeInitConfig)
                    else HandeyeInitConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "solver":
                cfg.solver = (
                    value
                    if isinstance(value, SolverConfig)
                    else SolverConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "target":
                cfg.target = _target_config_from_value(value)
            elif key == "handeye_optimize":
                cfg.handeye_optimize = (
                    value
                    if isinstance(value, SingleCamHandeyeOptimizeConfig)
                    else SingleCamHandeyeOptimizeConfig.from_mapping(
                        cast(Mapping[str, Any], value)
                    )
                )
            else:
                raise ValueError(f"unknown SingleCamHandeyeConfig field: {key}")
        return cfg


@dataclass(slots=True)
class RigExtrinsicsConfig:
    """Configuration for rig extrinsics calibration.

    Grouped configuration. ``camera`` is the camera model shared by every rig
    camera (a tilted sensor is ``camera.model.sensor = "scheimpflug"``);
    ``camera_overrides`` replaces it for individual cameras, so a rig can mix
    models. ``intrinsics_init`` / ``intrinsics_optimize`` are the per-camera
    stages, ``rig`` the rig bundle adjustment.
    """

    intrinsics_init: IntrinsicsInitConfig = field(default_factory=IntrinsicsInitConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    camera_overrides: list[CameraOverride] = field(default_factory=list)
    #: A transparent cover over the target (see :class:`TargetConfig`).
    target: TargetConfig = field(default_factory=TargetConfig)
    intrinsics_optimize: IntrinsicsOptimizeConfig = field(
        default_factory=IntrinsicsOptimizeConfig
    )
    rig: RigConfig = field(default_factory=RigConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "intrinsics_init": self.intrinsics_init.to_payload(),
            "camera": self.camera.to_payload(),
            "camera_overrides": [o.to_payload() for o in self.camera_overrides],
            "intrinsics_optimize": self.intrinsics_optimize.to_payload(),
            "rig": self.rig.to_payload(),
            "solver": self.solver.to_payload(),
        }
        if self.target.cover is not None or self.target.blur_shift is not None:
            payload["target"] = self.target.to_payload()
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "RigExtrinsicsConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "intrinsics_init":
                cfg.intrinsics_init = (
                    value
                    if isinstance(value, IntrinsicsInitConfig)
                    else IntrinsicsInitConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "intrinsics_optimize":
                cfg.intrinsics_optimize = (
                    value
                    if isinstance(value, IntrinsicsOptimizeConfig)
                    else IntrinsicsOptimizeConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "camera":
                cfg.camera = _camera_config_from_value(value)
            elif key == "camera_overrides":
                cfg.camera_overrides = _camera_overrides_from_value(value)
            elif key == "rig":
                cfg.rig = (
                    value
                    if isinstance(value, RigConfig)
                    else RigConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "solver":
                cfg.solver = (
                    value
                    if isinstance(value, SolverConfig)
                    else SolverConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "target":
                cfg.target = _target_config_from_value(value)
            else:
                raise ValueError(f"unknown RigExtrinsicsConfig field: {key}")
        return cfg


@dataclass(slots=True)
class HandeyeOptimizeConfig:
    """Final hand-eye optimization options (the ``handeye_optimize`` group of
    :class:`RigHandeyeConfig`).

    ``reprojection_loss`` is the robust loss on the reprojection residuals
    (scale in pixels; default ``none``); ``robot_poses`` sets robot-pose
    refinement; ``refine_intrinsics``
    (default) refines each camera's intrinsics, ``refine_cam_se3_rig``
    (default) each camera's extrinsics but the reference camera's, and
    ``refine_sensor`` (default) each tilted camera's sensor tilt. The final
    solve's covariance covers only what it refines, so the defaults refine
    everything the earlier stages estimated.
    """

    reprojection_loss: RobustLoss = field(default_factory=_loss_none)
    robot_poses: RobotPoseConfig = field(default_factory=RobotPoseConfig)
    refine_intrinsics: bool = True
    refine_cam_se3_rig: bool = True
    refine_sensor: bool = True

    def to_payload(self) -> dict[str, Any]:
        return {
            "reprojection_loss": cast(Any, self.reprojection_loss),
            "robot_poses": self.robot_poses.to_payload(),
            "refine_intrinsics": bool(self.refine_intrinsics),
            "refine_cam_se3_rig": bool(self.refine_cam_se3_rig),
            "refine_sensor": bool(self.refine_sensor),
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "HandeyeOptimizeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "robot_poses":
                cfg.robot_poses = (
                    value
                    if isinstance(value, RobotPoseConfig)
                    else RobotPoseConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "reprojection_loss":
                cfg.reprojection_loss = cast(RobustLoss, value)
            elif key in ("refine_intrinsics", "refine_cam_se3_rig", "refine_sensor"):
                setattr(cfg, key, bool(value))
            else:
                raise ValueError(f"unknown HandeyeOptimizeConfig field: {key}")
        return cfg


@dataclass(slots=True)
class RigHandeyeConfig:
    """Configuration for rig hand-eye calibration.

    Grouped configuration, sharing sub-objects with the other rig/hand-eye
    configs. ``camera`` / ``camera_overrides`` select the camera model of
    every rig camera and of individual cameras, as in
    :class:`RigExtrinsicsConfig`.
    """

    intrinsics_init: IntrinsicsInitConfig = field(default_factory=IntrinsicsInitConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    camera_overrides: list[CameraOverride] = field(default_factory=list)
    #: A transparent cover over the target (see :class:`TargetConfig`).
    target: TargetConfig = field(default_factory=TargetConfig)
    intrinsics_optimize: IntrinsicsOptimizeConfig = field(
        default_factory=IntrinsicsOptimizeConfig
    )
    rig: RigConfig = field(default_factory=RigConfig)
    handeye_init: HandeyeInitConfig = field(default_factory=HandeyeInitConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    handeye_optimize: HandeyeOptimizeConfig = field(default_factory=HandeyeOptimizeConfig)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "intrinsics_init": self.intrinsics_init.to_payload(),
            "camera": self.camera.to_payload(),
            "camera_overrides": [o.to_payload() for o in self.camera_overrides],
            "intrinsics_optimize": self.intrinsics_optimize.to_payload(),
            "rig": self.rig.to_payload(),
            "handeye_init": self.handeye_init.to_payload(),
            "solver": self.solver.to_payload(),
            "handeye_optimize": self.handeye_optimize.to_payload(),
        }
        if self.target.cover is not None or self.target.blur_shift is not None:
            payload["target"] = self.target.to_payload()
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "RigHandeyeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "intrinsics_init":
                cfg.intrinsics_init = (
                    value
                    if isinstance(value, IntrinsicsInitConfig)
                    else IntrinsicsInitConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "intrinsics_optimize":
                cfg.intrinsics_optimize = (
                    value
                    if isinstance(value, IntrinsicsOptimizeConfig)
                    else IntrinsicsOptimizeConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "camera":
                cfg.camera = _camera_config_from_value(value)
            elif key == "camera_overrides":
                cfg.camera_overrides = _camera_overrides_from_value(value)
            elif key == "rig":
                cfg.rig = (
                    value
                    if isinstance(value, RigConfig)
                    else RigConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "handeye_init":
                cfg.handeye_init = (
                    value
                    if isinstance(value, HandeyeInitConfig)
                    else HandeyeInitConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "solver":
                cfg.solver = (
                    value
                    if isinstance(value, SolverConfig)
                    else SolverConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "handeye_optimize":
                cfg.handeye_optimize = (
                    value
                    if isinstance(value, HandeyeOptimizeConfig)
                    else HandeyeOptimizeConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "target":
                cfg.target = _target_config_from_value(value)
            else:
                raise ValueError(f"unknown RigHandeyeConfig field: {key}")
        return cfg


@dataclass(slots=True)
class DeviceOptimizeConfig:
    """Bundle-adjustment options for laserline-device calibration.

    The camera's fixed parameters are ``camera.fix`` of
    :class:`LaserlineDeviceConfig`. ``estimate_bend`` also estimates the bend
    of the laser's sheet (:class:`LaserBend`), and needs the config's
    ``laser_apex``; default ``False``, a plane.
    ``estimate_shape`` also estimates the shape of the laser's sheet beyond its
    bend (:class:`LaserShape`), and needs ``estimate_bend``; default ``False``.
    """

    reprojection_loss: RobustLoss = field(default_factory=_loss_huber)
    reprojection_weight: float = 1.0
    laser_loss: RobustLoss = field(default_factory=_loss_huber)
    laser_weight: float = 1.0
    fix_poses: list[int] = field(default_factory=list)
    fix_plane: bool = False
    laser_residual_type: LaserlineResidualType = "line_dist_normalized"
    estimate_bend: bool = False
    estimate_shape: bool = False

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "reprojection_loss": cast(Any, self.reprojection_loss),
            "reprojection_weight": float(self.reprojection_weight),
            "laser_loss": cast(Any, self.laser_loss),
            "laser_weight": float(self.laser_weight),
            "fix_poses": [int(i) for i in self.fix_poses],
            "fix_plane": bool(self.fix_plane),
            "laser_residual_type": self.laser_residual_type,
        }
        if self.estimate_bend:
            payload["estimate_bend"] = True
        if self.estimate_shape:
            payload["estimate_shape"] = True
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "DeviceOptimizeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if not hasattr(cfg, key):
                raise ValueError(f"unknown DeviceOptimizeConfig field: {key}")
            else:
                setattr(cfg, key, value)
        return cfg


def _apex_from_value(value: Any, name: str) -> tuple[float, float, float]:
    """A laser apex as three floats (x, y, z), metres."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 3:
        raise ValueError(f"{name} must be three numbers [x, y, z]")
    x, y, z = (float(v) for v in value)
    return (x, y, z)


def _apex_payload(value: Any, name: str) -> list[float]:
    return list(_apex_from_value(value, name))


@dataclass(slots=True)
class LaserlineDeviceConfig:
    """Configuration for laserline-device calibration.

    ``camera`` (a :class:`CameraConfig`) selects the camera model — any
    distortion model, an untilted or a Scheimpflug sensor — and the
    parameters the bundle adjustment holds fixed. A Scheimpflug sensor's
    tilt is held by default at the manual-init seed (zero when unseeded):
    a device's mount tilt is measured separately. An explicit
    ``camera.fix.sensor`` list estimates it instead (an empty list refines
    both angles).

    ``target`` (a :class:`TargetConfig`) declares a transparent cover over
    the target, with a stated thickness only: the corners are seen through
    it and the laser line scatters where the cover's ``laser_scatter`` says
    (on its top surface, or on the pattern under it, which needs
    ``laser_apex``). One camera's views do not determine the thickness, and
    a blur shift is not modelled here.
    """

    intrinsics_init: IntrinsicsInitConfig = field(default_factory=IntrinsicsInitConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    optimize: DeviceOptimizeConfig = field(default_factory=DeviceOptimizeConfig)
    #: A transparent cover over the target, stated thickness only (see
    #: :class:`TargetConfig`).
    target: TargetConfig = field(default_factory=TargetConfig)
    #: The apex of the laser's fan (the point its rays spread from) in the
    #: camera frame, metres. Required when the target's cover declares
    #: ``laser_scatter="pattern"`` (the sheet refracts entering the cover and
    #: a fan does not stay a plane inside it, so the fit traces each ray from
    #: the apex) and for a bend (``optimize.estimate_bend``), and used only
    #: for these two. Only the apex's position within the
    #: laser plane matters, and weakly (5 mm of error at 0.2 m moves the
    #: plane by about 5 µm), so a value from the mechanical design serves.
    #: ``None`` by default: the apex is a property of the device.
    laser_apex: tuple[float, float, float] | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "intrinsics_init": self.intrinsics_init.to_payload(),
            "camera": self.camera.to_payload(),
            "solver": self.solver.to_payload(),
            "optimize": self.optimize.to_payload(),
        }
        if self.target.cover is not None or self.target.blur_shift is not None:
            payload["target"] = self.target.to_payload()
        if self.laser_apex is not None:
            payload["laser_apex"] = _apex_payload(self.laser_apex, "laser_apex")
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "LaserlineDeviceConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "intrinsics_init":
                cfg.intrinsics_init = (
                    value
                    if isinstance(value, IntrinsicsInitConfig)
                    else IntrinsicsInitConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "camera":
                cfg.camera = _camera_config_from_value(value)
            elif key == "solver":
                cfg.solver = (
                    value
                    if isinstance(value, SolverConfig)
                    else SolverConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "optimize":
                cfg.optimize = (
                    value
                    if isinstance(value, DeviceOptimizeConfig)
                    else DeviceOptimizeConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "target":
                cfg.target = _target_config_from_value(value)
            elif key == "laser_apex":
                cfg.laser_apex = None if value is None else _apex_from_value(value, "laser_apex")
            else:
                raise ValueError(f"unknown LaserlineDeviceConfig field: {key}")
        return cfg


@dataclass(slots=True)
class PinholeIntrinsics:
    """Typed pinhole intrinsics model."""

    fx: float
    fy: float
    cx: float
    cy: float

    def to_payload(self) -> dict[str, float]:
        """Convert to serde payload shape."""
        return {
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PinholeIntrinsics":
        """Parse intrinsics from serde payload shape."""
        return cls(
            fx=float(payload["fx"]),
            fy=float(payload["fy"]),
            cx=float(payload["cx"]),
            cy=float(payload["cy"]),
        )


@dataclass(slots=True)
class BrownConradyDistortion:
    """Typed Brown-Conrady distortion model."""

    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    iters: int

    def to_payload(self) -> dict[str, float | int]:
        """Convert to serde payload shape."""
        return {
            "k1": float(self.k1),
            "k2": float(self.k2),
            "k3": float(self.k3),
            "p1": float(self.p1),
            "p2": float(self.p2),
            "iters": int(self.iters),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "BrownConradyDistortion":
        """Parse distortion from serde payload shape."""
        return cls(
            k1=float(payload["k1"]),
            k2=float(payload["k2"]),
            k3=float(payload["k3"]),
            p1=float(payload["p1"]),
            p2=float(payload["p2"]),
            iters=int(payload["iters"]),
        )


@dataclass(slots=True)
class NoDistortion:
    """No distortion (serde tag ``none``): an empty parameter block."""

    def to_payload(self) -> dict[str, Any]:
        """Convert to serde payload shape (no coefficients)."""
        return {}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "NoDistortion":
        """Parse from serde payload shape."""
        return cls()


@dataclass(slots=True)
class Division1Distortion:
    """Fitzgibbon single-parameter division distortion (serde tag ``division``)."""

    # `lambda` is a Python keyword; the serde field is `lambda`.
    lambda_: float

    def to_payload(self) -> dict[str, float]:
        """Convert to serde payload shape (flat, no ``type`` tag)."""
        return {"lambda": float(self.lambda_)}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "Division1Distortion":
        """Parse from serde payload shape."""
        return cls(lambda_=float(payload["lambda"]))


@dataclass(slots=True)
class Rational8Distortion:
    """Rational-polynomial distortion (serde tag ``rational``): ``k1..k6, p1, p2``."""

    k1: float
    k2: float
    k3: float
    k4: float
    k5: float
    k6: float
    p1: float
    p2: float
    iters: int

    def to_payload(self) -> dict[str, float | int]:
        """Convert to serde payload shape (flat, no ``type`` tag)."""
        return {
            "k1": float(self.k1),
            "k2": float(self.k2),
            "k3": float(self.k3),
            "k4": float(self.k4),
            "k5": float(self.k5),
            "k6": float(self.k6),
            "p1": float(self.p1),
            "p2": float(self.p2),
            "iters": int(self.iters),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "Rational8Distortion":
        """Parse from serde payload shape."""
        return cls(
            k1=float(payload["k1"]),
            k2=float(payload["k2"]),
            k3=float(payload["k3"]),
            k4=float(payload["k4"]),
            k5=float(payload["k5"]),
            k6=float(payload["k6"]),
            p1=float(payload["p1"]),
            p2=float(payload["p2"]),
            iters=int(payload["iters"]),
        )


@dataclass(slots=True)
class ThinPrism9Distortion:
    """Brown-Conrady + thin-prism distortion (serde tag ``thin_prism``):
    ``k1..k3, p1, p2, s1..s4``."""

    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    s1: float
    s2: float
    s3: float
    s4: float
    iters: int

    def to_payload(self) -> dict[str, float | int]:
        """Convert to serde payload shape (flat, no ``type`` tag)."""
        return {
            "k1": float(self.k1),
            "k2": float(self.k2),
            "k3": float(self.k3),
            "p1": float(self.p1),
            "p2": float(self.p2),
            "s1": float(self.s1),
            "s2": float(self.s2),
            "s3": float(self.s3),
            "s4": float(self.s4),
            "iters": int(self.iters),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ThinPrism9Distortion":
        """Parse from serde payload shape."""
        return cls(
            k1=float(payload["k1"]),
            k2=float(payload["k2"]),
            k3=float(payload["k3"]),
            p1=float(payload["p1"]),
            p2=float(payload["p2"]),
            s1=float(payload["s1"]),
            s2=float(payload["s2"]),
            s3=float(payload["s3"]),
            s4=float(payload["s4"]),
            iters=int(payload["iters"]),
        )


@dataclass(slots=True)
class KannalaBrandt4Distortion:
    """Kannala-Brandt radial polynomial (serde tag ``kannala_brandt4``):
    ``r_d = r (1 + k1 r² + k2 r⁴ + k3 r⁶ + k4 r⁸)``. With an
    :class:`EquidistantProjection` it is the Kannala-Brandt fisheye model
    (OpenCV ``fisheye``)."""

    k1: float
    k2: float
    k3: float
    k4: float
    iters: int

    def to_payload(self) -> dict[str, float | int]:
        """Convert to serde payload shape (flat, no ``type`` tag)."""
        return {
            "k1": float(self.k1),
            "k2": float(self.k2),
            "k3": float(self.k3),
            "k4": float(self.k4),
            "iters": int(self.iters),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "KannalaBrandt4Distortion":
        """Parse from serde payload shape."""
        return cls(
            k1=float(payload["k1"]),
            k2=float(payload["k2"]),
            k3=float(payload["k3"]),
            k4=float(payload["k4"]),
            iters=int(payload["iters"]),
        )


# Any distortion model a result's camera may carry.
Distortion = (
    NoDistortion
    | BrownConradyDistortion
    | Division1Distortion
    | Rational8Distortion
    | ThinPrism9Distortion
    | KannalaBrandt4Distortion
)

# Single source of truth mapping the serde ``DistortionParams`` tag to its parser
# and back. The tags are the export-side ``DistortionParams`` names (``none``,
# ``division``, ``rational``, ``thin_prism``), which differ from the
# ``DistortionKind`` config spellings (``division1``, ``rational8``,
# ``thin_prism9``).
_DISTORTION_BY_TAG: dict[str, type] = {
    "none": NoDistortion,
    "brown_conrady5": BrownConradyDistortion,
    "division": Division1Distortion,
    "rational": Rational8Distortion,
    "thin_prism": ThinPrism9Distortion,
    "kannala_brandt4": KannalaBrandt4Distortion,
}
_DISTORTION_TAG_BY_TYPE: dict[type, str] = {v: k for k, v in _DISTORTION_BY_TAG.items()}


def _distortion_from_payload(payload: Mapping[str, Any]) -> Distortion:
    """Parse a tagged ``DistortionParams`` payload into the matching dataclass.

    An absent ``type`` tag defaults to Brown-Conrady.
    """
    tag = payload.get("type", "brown_conrady5")
    parser = _DISTORTION_BY_TAG.get(tag)
    if parser is None:
        raise ValueError(f"unsupported distortion payload type: {tag!r}")
    return cast(Distortion, parser.from_payload(payload))


def _distortion_to_payload(distortion: Distortion) -> dict[str, Any]:
    """Serialize a distortion dataclass to its tagged ``DistortionParams`` shape."""
    tag = _DISTORTION_TAG_BY_TYPE[type(distortion)]
    return {"type": tag, **distortion.to_payload()}


@dataclass(slots=True)
class ScheimpflugSensor:
    """Typed Scheimpflug sensor tilt model."""

    tilt_x: float
    tilt_y: float

    def to_payload(self) -> dict[str, float]:
        """Convert to serde payload shape."""
        return {
            "tilt_x": float(self.tilt_x),
            "tilt_y": float(self.tilt_y),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ScheimpflugSensor":
        """Parse Scheimpflug tilt from serde payload shape."""
        tilt_x = payload.get("tilt_x")
        tilt_y = payload.get("tilt_y")
        if tilt_x is None:
            raise ValueError("Scheimpflug sensor payload missing tilt_x")
        if tilt_y is None:
            raise ValueError("Scheimpflug sensor payload missing tilt_y")
        return cls(tilt_x=float(tilt_x), tilt_y=float(tilt_y))


@dataclass(slots=True)
class PinholeProjection:
    """Pinhole (perspective) projection (serde tag ``pinhole``); no parameters."""

    def to_payload(self) -> dict[str, Any]:
        """Convert to serde payload shape (no parameters)."""
        return {}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PinholeProjection":
        """Parse from serde payload shape."""
        return cls()


@dataclass(slots=True)
class EquidistantProjection:
    """Equidistant (fisheye) projection (serde tag ``equidistant``): the
    normalized radius is the incidence angle in radians, so rays beyond 90°
    project. No parameters."""

    def to_payload(self) -> dict[str, Any]:
        """Convert to serde payload shape (no parameters)."""
        return {}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "EquidistantProjection":
        """Parse from serde payload shape."""
        return cls()


# Any projection model a camera may use.
Projection = PinholeProjection | EquidistantProjection

_PROJECTION_BY_TAG: dict[str, type] = {
    "pinhole": PinholeProjection,
    "equidistant": EquidistantProjection,
}
_PROJECTION_TAG_BY_TYPE: dict[type, str] = {v: k for k, v in _PROJECTION_BY_TAG.items()}


@dataclass(slots=True)
class IdentitySensor:
    """Sensor plane perpendicular to the optical axis (serde tag ``identity``);
    no parameters."""

    def to_payload(self) -> dict[str, Any]:
        """Convert to serde payload shape (no parameters)."""
        return {}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "IdentitySensor":
        """Parse from serde payload shape."""
        return cls()


# Any sensor model a camera may use.
Sensor = IdentitySensor | ScheimpflugSensor

_SENSOR_BY_TAG: dict[str, type] = {
    "identity": IdentitySensor,
    "scheimpflug": ScheimpflugSensor,
}
_SENSOR_TAG_BY_TYPE: dict[type, str] = {v: k for k, v in _SENSOR_BY_TAG.items()}


def _tagged_from_payload(kind: str, table: Mapping[str, type], payload: Mapping[str, Any]) -> Any:
    tag = payload.get("type")
    parser = table.get(cast(str, tag))
    if parser is None:
        raise ValueError(f"unsupported {kind} payload type: {tag!r}")
    return parser.from_payload(payload)


@dataclass(slots=True)
class CameraParams:
    """A calibrated camera: intrinsics plus one model per slot (projection,
    distortion, sensor), the ``CameraParams`` of a result.

    ``projection`` defaults to :class:`PinholeProjection` and ``sensor`` to
    :class:`IdentitySensor`; ``distortion`` is any :data:`Distortion` model.
    """

    intrinsics: PinholeIntrinsics
    distortion: Distortion
    projection: Projection = field(default_factory=PinholeProjection)
    sensor: Sensor = field(default_factory=IdentitySensor)

    def to_payload(self) -> dict[str, Any]:
        """Convert to the ``CameraParams`` serde payload shape."""
        return {
            "projection": {
                "type": _PROJECTION_TAG_BY_TYPE[type(self.projection)],
                **self.projection.to_payload(),
            },
            "distortion": _distortion_to_payload(self.distortion),
            "sensor": {"type": _SENSOR_TAG_BY_TYPE[type(self.sensor)], **self.sensor.to_payload()},
            "intrinsics": self.intrinsics.to_payload(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CameraParams":
        """Parse from the ``CameraParams`` serde payload shape.

        Raises ``ValueError`` for a projection or sensor this package does
        not know (a general homography sensor included).
        """
        return cls(
            intrinsics=PinholeIntrinsics.from_payload(cast(Mapping[str, Any], payload["intrinsics"])),
            distortion=_distortion_from_payload(cast(Mapping[str, Any], payload["distortion"])),
            projection=_tagged_from_payload(
                "projection", _PROJECTION_BY_TAG, cast(Mapping[str, Any], payload["projection"])
            ),
            sensor=_tagged_from_payload(
                "sensor", _SENSOR_BY_TAG, cast(Mapping[str, Any], payload["sensor"])
            ),
        )


def _rows(values: ArrayLike, dim: int, name: str) -> tuple[NDArray[np.float64], bool]:
    """``values`` as a contiguous ``(N, dim)`` float64 array, and whether it
    was a single ``(dim,)`` vector."""
    array = np.asarray(values, dtype=np.float64)
    single = array.ndim == 1
    if single:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != dim:
        raise ValueError(f"{name} must have shape (N, {dim}) or ({dim},), got {np.shape(values)}")
    return np.ascontiguousarray(array), single


@dataclass(slots=True)
class LaserShape:
    """The shape of a laser's light sheet beyond its :class:`LaserBend`: a
    smooth correction over the fan the laser lines covered.

    With ``q`` as in :class:`LaserBend` and ``φ`` its angle in the plane from
    the unit vector ``middle`` (positive toward ``n × middle``), the right
    side of the sheet's equation gains ``|q| Σ cₖ Pₖ(t)``: the Legendre
    polynomials ``Pₖ`` of the orders 3 to 6 at ``t = φ / half_angle_rad``,
    which is held at −1 and 1 beyond the fan. ``coefficients_rad`` are the
    four ``cₖ``, in radians and below 0.01 in size.

    The correction belongs to the camera and the line extraction as much as
    to the laser: use it with those it was fitted with.
    """

    middle: Vec3
    half_angle_rad: float
    coefficients_rad: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        self.middle = _as_vec3(list(self.middle))
        self.half_angle_rad = float(self.half_angle_rad)
        values = [float(c) for c in self.coefficients_rad]
        if len(values) != 4:
            raise ValueError(f"coefficients_rad must have 4 values, got {len(values)}")
        self.coefficients_rad = (values[0], values[1], values[2], values[3])

    def to_payload(self) -> dict[str, Any]:
        """Convert to Rust/serde shape."""
        return {
            "middle": list(self.middle),
            "half_angle_rad": self.half_angle_rad,
            "coefficients_rad": list(self.coefficients_rad),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "LaserShape":
        """Parse a shape from serde payload."""
        return cls(
            middle=cast(Vec3, tuple(payload["middle"])),
            half_angle_rad=float(payload["half_angle_rad"]),
            coefficients_rad=cast(Any, tuple(payload["coefficients_rad"])),
        )


@dataclass(slots=True)
class LaserBend:
    """The bend of a laser's light sheet: how it leaves the plane it is given
    with.

    With the plane ``n · p + d = 0``, the foot ``a`` on it of the laser's
    ``apex`` (the point its fan of rays spreads from) and ``q = p − a``, a
    point of the sheet satisfies ``n · p + d = κ (|q| − g · q)``: a circular
    cone with its tip at ``a``. ``κ`` is ``bend_rad``, in radians and below
    0.2 in size, positive where the sheet leaves the plane to the side its
    normal points to. ``g`` is ``gradient``, a dimensionless vector in the
    plane that says which plane the bend is given with: the one closest to
    the sheet over the laser points of the calibration. ``shape`` is set when
    the calibration estimated one (``optimize.estimate_shape``): a finer
    correction over the fan.

    Measure with :meth:`LaserPlane.intersect` and
    :meth:`LaserPlane.point_distance`, which follow the bent sheet.
    """

    apex: Vec3
    gradient: Vec3
    bend_rad: float
    shape: LaserShape | None = None

    def __post_init__(self) -> None:
        self.apex = _as_vec3(list(self.apex))
        self.gradient = _as_vec3(list(self.gradient))
        self.bend_rad = float(self.bend_rad)

    def to_payload(self) -> dict[str, Any]:
        """Convert to Rust/serde shape."""
        payload: dict[str, Any] = {
            "apex": list(self.apex),
            "gradient": list(self.gradient),
            "bend_rad": self.bend_rad,
        }
        if self.shape is not None:
            payload["shape"] = self.shape.to_payload()
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "LaserBend":
        """Parse a bend from serde payload."""
        return cls(
            apex=cast(Vec3, tuple(payload["apex"])),
            gradient=cast(Vec3, tuple(payload["gradient"])),
            bend_rad=float(payload["bend_rad"]),
            shape=(
                None
                if payload.get("shape") is None
                else LaserShape.from_payload(cast(Mapping[str, Any], payload["shape"]))
            ),
        )


@dataclass(slots=True)
class LaserPlane:
    """A laser's plane ``n · p + d = 0``: the unit normal ``n`` and the
    signed distance ``d`` (metres), in the camera's frame or, for a rig's
    ``laser_planes_rig``, the rig's.

    ``bend`` is set when the calibration estimated one
    (``optimize.estimate_bend``): the laser's sheet then leaves the plane by
    up to a few tenths of a millimetre. Measure with :meth:`intersect` or
    :meth:`point_distance`, which follow the bent sheet; ``normal_xyz`` and
    ``distance`` alone are the plane closest to it.
    """

    normal_xyz: Vec3
    distance: float
    bend: LaserBend | None = None

    def __post_init__(self) -> None:
        self.normal_xyz = _as_vec3(list(self.normal_xyz))
        self.distance = float(self.distance)

    def to_payload(self) -> dict[str, Any]:
        """Convert to Rust/serde shape.

        Rust's ``LaserPlane`` (``nalgebra::Unit<Vector3<f64>>``) deserializes
        ``normal`` as a plain array ``[x, y, z]``.
        """
        payload: dict[str, Any] = {
            "normal": list(self.normal_xyz),
            "distance": float(self.distance),
        }
        if self.bend is not None:
            payload["bend"] = self.bend.to_payload()
        return payload

    def intersect(self, origins: ArrayLike, directions: ArrayLike) -> NDArray[np.float64]:
        """The points where rays meet the laser's sheet: the plane, or with a
        ``bend`` the bent sheet.

        ``directions`` is ``(N, 3)``, of any length, and ``origins``
        ``(N, 3)`` or one origin for all of them, in the plane's frame, as
        :meth:`CameraModel.unproject` returns them for the laser's pixels.
        Returns ``(N, 3)`` points, metres; a NaN row for a ray parallel to
        the sheet or meeting it behind its origin. One ray ``(3,)`` returns
        one point.
        """
        rays, single = _rows(directions, 3, "directions")
        starts = np.asarray(origins, dtype=np.float64)
        if starts.shape not in ((3,), rays.shape):
            raise ValueError(
                f"origins must have shape (3,) or {rays.shape}, got {starts.shape}"
            )
        starts = np.ascontiguousarray(np.broadcast_to(starts, rays.shape))
        out = cast(
            NDArray[np.float64],
            _native.laser_plane_intersect(self.to_payload(), starts, rays),
        )
        return out[0] if single else out

    def point_distance(self, points: ArrayLike) -> NDArray[np.float64]:
        """The signed distance of ``(N, 3)`` points from the laser's sheet
        (the plane, or with a ``bend`` the bent sheet), metres, positive on
        the side the normal points to. One point ``(3,)`` returns one
        distance.
        """
        rows, single = _rows(points, 3, "points")
        out = cast(
            NDArray[np.float64], _native.laser_plane_point_distance(self.to_payload(), rows)
        )
        return out[0] if single else out

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "LaserPlane":
        """Parse laser plane from serde payload."""
        normal_value = payload["normal"]
        if isinstance(normal_value, Mapping):
            if "coords" in normal_value:
                normal_value = normal_value["coords"]
            elif "data" in normal_value:
                normal_value = normal_value["data"]
            else:
                raise ValueError("unsupported laser plane normal payload shape")
        return cls(
            normal_xyz=cast(Vec3, tuple(normal_value)),
            distance=float(payload["distance"]),
            bend=(
                None
                if payload.get("bend") is None
                else LaserBend.from_payload(cast(Mapping[str, Any], payload["bend"]))
            ),
        )


@dataclass(slots=True)
class LaserlineStats:
    """Typed summary statistics for laserline results."""

    mean_reproj_error: float
    mean_laser_error: float
    per_view_reproj_errors: list[float]
    per_view_laser_errors: list[float]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "LaserlineStats":
        return cls(
            mean_reproj_error=float(payload["mean_reproj_error"]),
            mean_laser_error=float(payload["mean_laser_error"]),
            per_view_reproj_errors=[
                float(v) for v in cast(list[Any], payload["per_view_reproj_errors"])
            ],
            per_view_laser_errors=[
                float(v) for v in cast(list[Any], payload["per_view_laser_errors"])
            ],
        )


@dataclass(slots=True)
class ResidualNoise:
    """Estimated noise level of one kind of residual.

    ``sigma`` is the Gaussian-equivalent standard deviation of one scalar
    residual (one pixel axis for reprojection), from the median absolute
    residual, so outliers do not inflate it. Its unit depends on
    :attr:`whitened`: when false, pixels for ``"reprojection"`` and
    ``"laser_line"`` and metres for ``"laser_plane"``; when true (the input
    stated per-point covariances), ``sigma`` is the dimensionless ``σ̂₀`` of
    the whitened reprojection residuals, about 1 when the stated covariances
    describe the noise.
    """

    kind: str
    """``"reprojection"``, ``"laser_plane"`` or ``"laser_line"``; for a
    residual family a Rust program defined (JSON ``{"custom": name}``), its
    name."""
    sigma: float
    count: int
    camera: int | None = None
    """The camera, when the result estimates each camera's noise apart (the
    rig laserline); ``None`` for one level shared by every camera."""
    whitened: bool = False
    """Whether ``sigma`` is the dimensionless ``σ̂₀`` of residuals whitened
    by stated per-point covariances (the payload's ``sigma0``) rather than a
    level in the residual's unit (its ``sigma``)."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ResidualNoise":
        camera = payload.get("camera")
        whitened = "sigma0" in payload
        kind = payload["kind"]
        return cls(
            kind=str(kind["custom"] if isinstance(kind, Mapping) else kind),
            sigma=float(payload["sigma0" if whitened else "sigma"]),
            count=int(payload["count"]),
            camera=None if camera is None else int(camera),
            whitened=whitened,
        )


@dataclass(slots=True)
class ViewCovariance:
    """Covariance of one view's own parameters (e.g. its target pose)."""

    view: int
    labels: list[str]
    covariance: list[list[float]]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ViewCovariance":
        return cls(
            view=int(payload["view"]),
            labels=[str(v) for v in cast(list[Any], payload["labels"])],
            covariance=[
                [float(v) for v in cast(list[Any], row)]
                for row in cast(list[Any], payload["covariance"])
            ],
        )


@dataclass(slots=True)
class CombinationTerm:
    """One term of a combination of parameters: a parameter's label and its
    weight, in units of the parameter's σ, in ``[-1, 1]`` with the largest
    term at +1. Terms of equal weight and opposite sign are a difference the
    combination measures."""

    label: str
    weight: float

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CombinationTerm":
        return cls(label=str(payload["label"]), weight=float(payload["weight"]))


@dataclass(slots=True)
class SecondOrderError:
    """The error of a result's shared parameters at second order, against
    their covariance.

    The covariance is the first-order error, linear in the noise. Where the
    views pin a combination of parameters down only through large errors of
    others that cancel in it (centred, mildly tilted views leave a camera's
    rotation and its principal point to trade off this way), the error's
    second-order term can exceed the first along that combination while
    every parameter's own σ still holds.
    """

    #: Predicted scatter of the worst combination over its stated σ; 1 when
    #: the first order describes the error.
    max_scatter_ratio: float
    #: Predicted mean ``eᵀ Σ⁻¹ e`` per shared parameter; 1 when the first
    #: order describes the error.
    nees_ratio: float
    #: The worst combination, ``Σ wᵢ pᵢ / σᵢ`` over the shared parameters:
    #: its largest terms by decreasing ``|wᵢ|`` (the largest +1, the others
    #: down to a quarter of it, at most six).
    combination: list[CombinationTerm] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "SecondOrderError":
        return cls(
            max_scatter_ratio=float(payload["max_scatter_ratio"]),
            nees_ratio=float(payload["nees_ratio"]),
            combination=[
                CombinationTerm.from_payload(cast(Mapping[str, Any], t))
                for t in cast(list[Any], payload["combination"])
            ],
        )


@dataclass(slots=True)
class GroupScatter:
    """The view scatter of one group of parameters.

    The groups are ``"camera"`` (all cameras' intrinsics, distortion and
    sensor tilt), ``"rig_extrinsics"``, ``"hand_eye"`` (the hand-eye and the
    target's pose on the robot's side: a robot pose sees only their product,
    so their errors nearly cancel there) and ``"laser_plane"``, in this
    order.
    """

    group: str
    #: Labels of the group's parameters.
    labels: list[str]
    #: How many times the variance of the group's parameters across views
    #: exceeds what the residual noise predicts; ``None`` when not
    #: significantly more.
    total: float | None = None
    #: The same for the part of the group's error that does not follow from
    #: the groups before it: a hand-eye with a ``total`` and no ``added``
    #: scatters only because the cameras' parameters do.
    added: float | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "GroupScatter":
        total, added = payload.get("total"), payload.get("added")
        return cls(
            group=str(payload["group"]),
            labels=[str(v) for v in cast(list[Any], payload["labels"])],
            total=None if total is None else float(total),
            added=None if added is None else float(added),
        )


@dataclass(slots=True)
class ParameterCovariance:
    """Covariance of a result's estimated parameters.

    Parameters are named by labels such as ``"fx"``, ``"k1"`` or ``"tilt_x"``;
    a pose's six labels end in ``rx, ry, rz`` (radians) and ``tx, ty, tz``
    (metres). The covariance is first order, at the solution, and conditional
    on the parameters listed in :attr:`fixed`.

    :attr:`view_scatter` is how many times the shared parameters' variance
    across views exceeds what the residual noise predicts (errors shared by
    a view's corners: lens model, target, detector bias), measured by
    leaving out one view at a time; the covariance is already scaled by it.
    ``None`` when the views scatter no more than the noise predicts, and
    below six views.

    :attr:`view_scatter_groups` is the same measure per group of parameters
    (:class:`GroupScatter`). It does not change the covariance;
    :meth:`scaled_by_group` applies it. Empty when the result has fewer than
    two groups, and below six views.

    :attr:`variance_factor` is the a-posteriori variance factor ``c`` of a
    covariance from one residual family with an estimated noise level and no
    prior: ``covariance = view_scatter · c · (JᵀJ)⁻¹`` (``σ̂²`` under least
    squares). ``None`` for a covariance that combines residual families,
    priors or other solves.

    :attr:`second_order` predicts how far the error of the shared
    parameters departs from the covariance once its second-order term is
    counted (:class:`SecondOrderError`); ``None`` when not analysed.

    When :attr:`available` is false, :attr:`reason` says why
    (``"not_converged"``, ``"rank_deficient"``, ``"at_bound"``,
    ``"no_redundancy"``, ``"not_computed"`` or
    ``"calibration_without_covariance"``) and :attr:`reason_labels` names the
    parameters involved.
    """

    available: bool
    labels: list[str] = field(default_factory=list)
    covariance: list[list[float]] = field(default_factory=list)
    views: list[ViewCovariance] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)
    noise: list[ResidualNoise] = field(default_factory=list)
    num_residuals: int = 0
    dof: int = 0
    view_scatter: float | None = None
    variance_factor: float | None = None
    second_order: SecondOrderError | None = None
    reason: str | None = None
    reason_labels: list[str] = field(default_factory=list)
    view_scatter_groups: list[GroupScatter] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> "ParameterCovariance":
        if payload is None:
            return cls(available=False, reason="not_computed")
        if payload["status"] == "unavailable":
            reason = cast(Mapping[str, Any], payload["reason"])
            names = reason.get("unobservable", reason.get("labels", []))
            return cls(
                available=False,
                reason=str(reason["kind"]),
                reason_labels=[str(v) for v in cast(list[Any], names)],
            )
        return cls(
            available=True,
            labels=[str(v) for v in cast(list[Any], payload["labels"])],
            covariance=[
                [float(v) for v in cast(list[Any], row)]
                for row in cast(list[Any], payload["covariance"])
            ],
            views=[
                ViewCovariance.from_payload(cast(Mapping[str, Any], v))
                for v in cast(list[Any], payload.get("views", []))
            ],
            fixed=[str(v) for v in cast(list[Any], payload.get("fixed", []))],
            noise=[
                ResidualNoise.from_payload(cast(Mapping[str, Any], n))
                for n in cast(list[Any], payload["noise"])
            ],
            num_residuals=int(payload["num_residuals"]),
            dof=int(payload["dof"]),
            view_scatter=(
                None
                if payload.get("view_scatter") is None
                else float(payload["view_scatter"])
            ),
            variance_factor=(
                None
                if payload.get("variance_factor") is None
                else float(payload["variance_factor"])
            ),
            second_order=(
                None
                if payload.get("second_order") is None
                else SecondOrderError.from_payload(
                    cast(Mapping[str, Any], payload["second_order"])
                )
            ),
            view_scatter_groups=[
                GroupScatter.from_payload(cast(Mapping[str, Any], g))
                for g in cast(list[Any], payload.get("view_scatter_groups", []))
            ],
        )

    def scaled_by_group(self) -> "ParameterCovariance | None":
        """This covariance with each group of parameters scaled by its own
        view scatter in place of the single :attr:`view_scatter`; ``None``
        without :attr:`view_scatter_groups`.

        One factor for all parameters takes them to scatter alike. Where the
        errors that a view's corners share go into the cameras, it
        overstates the σ of a hand-eye several times. Here the error of each
        group is split into the part that follows from the groups before it
        and the rest, and each rest is scaled by its
        :attr:`GroupScatter.added`, so errors that cancel between groups
        still cancel. Each ratio is noisier than the single one: prefer this
        covariance with some twenty views or more, and where the ratios
        differ clearly. The per-view blocks keep the single factor.
        """
        if not self.available:
            return None
        payload = _native.covariance_scaled_by_group(_uncertainty_to_payload(self))
        if payload is None:
            return None
        return ParameterCovariance.from_payload(cast(Mapping[str, Any], payload))

    def _index(self, label: str) -> int:
        if not self.available:
            raise ValueError(f"no covariance: {self.reason}")
        try:
            return self.labels.index(label)
        except ValueError:
            raise KeyError(f"no estimated parameter {label!r}") from None

    def std_dev(self, label: str) -> float:
        """Standard deviation of the parameter ``label``.

        Raises :class:`KeyError` for a label that is not estimated (see
        :attr:`labels` and :attr:`fixed`) and :class:`ValueError` when the
        covariance is not available.
        """
        i = self._index(label)
        return max(self.covariance[i][i], 0.0) ** 0.5

    def correlation(self, a: str, b: str) -> float:
        """Correlation coefficient of two parameters, in ``[-1, 1]``."""
        i, j = self._index(a), self._index(b)
        denom = (self.covariance[i][i] * self.covariance[j][j]) ** 0.5
        if denom == 0.0:
            return 0.0
        return max(-1.0, min(1.0, self.covariance[i][j] / denom))


@dataclass(slots=True)
class ProjectionUncertainty:
    """How precisely a camera's estimated parameters place a camera-frame ray
    in the image.

    Each value is the major-axis standard deviation, in pixels, of where the
    ray through a grid node lands. Nodes run evenly from pixel ``(0, 0)`` to
    ``(width - 1, height - 1)``, corners included, row by row from the
    top-left; ``None`` marks a node no ray reaches. Only the camera's own
    parameters vary (intrinsics, distortion, sensor tilt), so the figure does
    not depend on range, and it is conservative for uses that re-estimate the
    camera pose, which absorb part of a principal-point error.
    """

    image_size: tuple[int, int]
    columns: int
    rows: int
    sigma: list[float | None]
    center: float
    corner: float | None
    max: float

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ProjectionUncertainty":
        size = cast(list[Any], payload["image_size"])
        corner = payload.get("corner")
        return cls(
            image_size=(int(size[0]), int(size[1])),
            columns=int(payload["columns"]),
            rows=int(payload["rows"]),
            sigma=[None if v is None else float(v) for v in cast(list[Any], payload["sigma"])],
            center=float(payload["center"]),
            corner=None if corner is None else float(corner),
            max=float(payload["max"]),
        )

    def grid(self) -> list[list[float | None]]:
        """The node values as ``rows`` lists of ``columns`` each, top row first."""
        return [self.sigma[r * self.columns : (r + 1) * self.columns] for r in range(self.rows)]


@dataclass(slots=True)
class QualityThresholds:
    """Limits of the quality checks run by :func:`~vision_calibration.assess`.

    The defaults are limits a well-planned calibration of a perspective camera
    clears. ``expected_feature_noise_px`` has none: it depends on the detector,
    the target and the optics, and while it is ``None`` the variance-factor
    check is not applicable.
    """

    #: Expected noise σ₀ of one feature coordinate, pixels per axis (> 0).
    expected_feature_noise_px: float | None = None
    #: Significance level α of the two-sided χ² test of σ̂²/σ₀², in (0, 1).
    variance_test_alpha: float = 0.01
    #: Projection σ anywhere in the image above which the check warns, pixels.
    max_projection_sigma_px: float = 1.0
    #: Share of the image's 8 × 6 coverage cells with a feature below which
    #: the coverage check warns.
    coverage_warn_below: float = 0.5
    #: Share below which the coverage check fails; at most ``coverage_warn_below``.
    coverage_fail_below: float = 0.3
    #: Mean ``|r| / σ̂`` of one view above which it is named as an outlier.
    max_view_residual: float = 3.0
    #: Absolute correlation of two parameters of one camera above which the
    #: pair is named (``fx``/``fy`` excepted).
    max_parameter_correlation: float = 0.99
    #: Predicted scatter of the worst combination of the shared parameters
    #: over its σ, at second order, above which the covariance-linearity
    #: check warns (≥ 1).
    max_second_order_scatter: float = 1.2
    #: σ inflation ``1/√(1 − R²)`` of one camera parameter by its correlations
    #: with the camera's other parameters above which the conditioning check
    #: names it (≥ 1).
    max_sigma_inflation: float = 7.0
    #: Largest acceptable distance between two laser lines where they cross on
    #: the target, metres: for a pair of cameras the median over its views.
    #: The laser-crossing check warns above it. There is no such check while
    #: both this and ``laser_crossing_fail_m`` are ``None``.
    laser_crossing_warn_m: float | None = None
    #: The distance above which the laser-crossing check fails, metres; at
    #: least ``laser_crossing_warn_m``.
    laser_crossing_fail_m: float | None = None
    #: A crossing seen nearer than this to the laser's mirror reflection does
    #: not count in the laser-crossing check, degrees in [0, 180].
    min_mirror_angle_deg: float = 20.0

    def to_payload(self) -> dict[str, Any]:
        def limit(value: float | None) -> float | None:
            return None if value is None else float(value)

        return {
            "expected_feature_noise_px": limit(self.expected_feature_noise_px),
            "variance_test_alpha": float(self.variance_test_alpha),
            "max_projection_sigma_px": float(self.max_projection_sigma_px),
            "coverage_warn_below": float(self.coverage_warn_below),
            "coverage_fail_below": float(self.coverage_fail_below),
            "max_view_residual": float(self.max_view_residual),
            "max_parameter_correlation": float(self.max_parameter_correlation),
            "max_second_order_scatter": float(self.max_second_order_scatter),
            "max_sigma_inflation": float(self.max_sigma_inflation),
            "laser_crossing_warn_m": limit(self.laser_crossing_warn_m),
            "laser_crossing_fail_m": limit(self.laser_crossing_fail_m),
            "min_mirror_angle_deg": float(self.min_mirror_angle_deg),
        }


@dataclass(slots=True)
class Measurement:
    """A quality check's measured value and the limit that decided its status."""

    #: The measured value; the worst one for a check over several items.
    value: float
    #: The limit it was compared to: the one it crossed, or for a pass the nearest.
    threshold: float
    #: ``"pixel"``, ``"fraction"``, ``"ratio"``, ``"sigma"``,
    #: ``"correlation"`` or ``"metre"``.
    unit: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "Measurement":
        return cls(
            value=float(payload["value"]),
            threshold=float(payload["threshold"]),
            unit=str(payload["unit"]),
        )


@dataclass(slots=True)
class QualityCheck:
    """One check of a :class:`QualityReport`."""

    #: What it examines: ``"observability"``, ``"convergence"``,
    #: ``"variance_factor"``, ``"projection_sigma"``, ``"feature_coverage"``,
    #: ``"view_outliers"``, ``"parameter_correlation"``,
    #: ``"covariance_linearity"``, ``"parameter_conditioning"`` or
    #: ``"laser_crossing"``.
    kind: str
    #: ``"pass"``, ``"warn"``, ``"fail"`` or ``"not_applicable"``.
    status: str
    #: One sentence on the outcome, or on why the check was not applicable.
    message: str
    #: The camera, for a per-camera check; ``None`` for a result-wide one.
    camera: int | None = None
    #: The measured value; ``None`` when not applicable, and for the
    #: observability and convergence checks.
    measurement: Measurement | None = None
    #: Named items: parameter labels, parameter pairs (``"fx/cx"``) or views
    #: (``"view 3"``); for ``"covariance_linearity"``, the labels of the
    #: combination that errs beyond its σ; for ``"parameter_conditioning"``,
    #: the camera parameters whose σ the data inflates; for
    #: ``"laser_crossing"``, camera pairs (``"cam1/cam2"``) and views.
    subjects: list[str] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "QualityCheck":
        camera = payload.get("camera")
        measurement = payload.get("measurement")
        return cls(
            kind=str(payload["kind"]),
            status=str(payload["status"]),
            message=str(payload["message"]),
            camera=None if camera is None else int(camera),
            measurement=(
                None
                if measurement is None
                else Measurement.from_payload(cast(Mapping[str, Any], measurement))
            ),
            subjects=[str(s) for s in cast(list[Any], payload.get("subjects", []))],
        )


@dataclass(slots=True)
class QualityReport:
    """The verdict on a calibration result and the checks behind it.

    ``verdict`` is the worst status of the assessed checks (``"pass"`` <
    ``"warn"`` < ``"fail"``); a check that was not applicable does not count,
    and a report where no check could be assessed is ``"warn"``.
    """

    verdict: str
    checks: list[QualityCheck]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "QualityReport":
        return cls(
            verdict=str(payload["verdict"]),
            checks=[
                QualityCheck.from_payload(cast(Mapping[str, Any], c))
                for c in cast(list[Any], payload["checks"])
            ],
        )


@dataclass(slots=True)
class CandidateGrid:
    """A deterministic set of candidate target poses for
    :func:`~vision_calibration.candidate_poses`.

    For each of ``regions`` (``(columns, rows)``) of the image, row by row from
    the top-left, the target's centroid is put on the ray through the region's
    centre at ``distance_m`` metres, facing the camera; the poses are the
    fronto-parallel one, then tilts of ``+tilt_rad`` and ``-tilt_rad`` about the
    target's x axis and about its y axis (only the fronto-parallel one when
    ``tilt_rad`` is 0).
    """

    #: Distance from the camera centre to the target's centroid, metres (> 0).
    distance_m: float
    #: Tilt out of the fronto-parallel pose, radians, in ``[0, π/2)``;
    #: 0.3–0.6 is typical.
    tilt_rad: float
    #: Regions of the image grid, ``(columns, rows)``, each at least 1.
    regions: tuple[int, int]

    def to_payload(self) -> dict[str, Any]:
        return {
            "distance_m": float(self.distance_m),
            "tilt_rad": float(self.tilt_rad),
            "regions": [int(self.regions[0]), int(self.regions[1])],
        }


@dataclass(slots=True)
class PredictedUncertainty:
    """The covariance a planar calibration is predicted to have with candidate
    views added, from :func:`~vision_calibration.predict_with_views`.

    ``covariance`` has the result's labels, fixed list and noise levels; it
    predicts no per-view blocks. ``projection`` is the predicted projection
    uncertainty over the image. ``visible_points`` gives, per candidate, the
    target points that land in the image (fewer than four add nothing), and
    ``effective_noise_px`` the pixel σ the result's covariance implies, which
    scales the candidates' information.
    """

    covariance: ParameterCovariance
    projection: ProjectionUncertainty
    visible_points: list[int]
    effective_noise_px: float

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PredictedUncertainty":
        covariance = dict(cast(Mapping[str, Any], payload["covariance"]))
        covariance["status"] = "available"
        return cls(
            covariance=ParameterCovariance.from_payload(covariance),
            projection=ProjectionUncertainty.from_payload(
                cast(Mapping[str, Any], payload["projection"])
            ),
            visible_points=[int(v) for v in cast(list[Any], payload["visible_points"])],
            effective_noise_px=float(payload["effective_noise_px"]),
        )


@dataclass(slots=True)
class RankedCandidate:
    """One candidate view scored by :func:`~vision_calibration.rank_candidates`."""

    #: The candidate's position in the list that was ranked.
    index: int
    #: Target points that land in the image; fewer than four add nothing.
    visible_points: int
    #: The largest projection σ over the image with this view added, pixels.
    max_projection_sigma_px: float
    #: The current largest projection σ minus ``max_projection_sigma_px``, pixels.
    projection_sigma_reduction_px: float
    #: ``ln det Σ − ln det Σ′``: the reduction of the covariance's log-volume.
    log_det_reduction: float

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RankedCandidate":
        return cls(
            index=int(payload["index"]),
            visible_points=int(payload["visible_points"]),
            max_projection_sigma_px=float(payload["max_projection_sigma_px"]),
            projection_sigma_reduction_px=float(payload["projection_sigma_reduction_px"]),
            log_det_reduction=float(payload["log_det_reduction"]),
        )




@dataclass(slots=True)
class PredictedRigUncertainty:
    """The covariance a rig hand-eye calibration is predicted to have with views
    at candidate robot poses added, from
    :func:`~vision_calibration.predict_with_robot_poses`.

    ``covariance`` has the result's labels, fixed list and noise levels; it
    predicts no per-view blocks. ``projection`` is each camera's predicted
    projection uncertainty over its image. ``visible_points`` gives, per
    candidate and per camera, the target points that land in the image (a
    camera that sees fewer than four adds nothing), and ``effective_noise_px``
    the pixel σ the result's covariance implies, which scales the candidates'
    information.
    """

    covariance: ParameterCovariance
    projection: list[ProjectionUncertainty]
    visible_points: list[list[int]]
    effective_noise_px: float

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PredictedRigUncertainty":
        covariance = dict(cast(Mapping[str, Any], payload["covariance"]))
        covariance["status"] = "available"
        return cls(
            covariance=ParameterCovariance.from_payload(covariance),
            projection=[
                ProjectionUncertainty.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["projection"])
            ],
            visible_points=[
                [int(v) for v in cast(list[Any], per_camera)]
                for per_camera in cast(list[Any], payload["visible_points"])
            ],
            effective_noise_px=float(payload["effective_noise_px"]),
        )


@dataclass(slots=True)
class RankedRobotPose:
    """One candidate robot pose scored by :func:`~vision_calibration.rank_robot_poses`."""

    #: The candidate's position in the list that was ranked.
    index: int
    #: Per camera, the target points that land in its image; a camera that sees
    #: fewer than four adds nothing.
    visible_points: list[int]
    #: ``ln det Σ − ln det Σ′``: the reduction of the covariance's log-volume.
    log_det_reduction: float
    #: The largest projection σ over every camera's image with this view added,
    #: pixels.
    max_projection_sigma_px: float
    #: The current largest projection σ minus ``max_projection_sigma_px``, pixels.
    projection_sigma_reduction_px: float

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RankedRobotPose":
        return cls(
            index=int(payload["index"]),
            visible_points=[int(v) for v in cast(list[Any], payload["visible_points"])],
            log_det_reduction=float(payload["log_det_reduction"]),
            max_projection_sigma_px=float(payload["max_projection_sigma_px"]),
            projection_sigma_reduction_px=float(payload["projection_sigma_reduction_px"]),
        )

_BUILTIN_RESIDUAL_KINDS = frozenset({"reprojection", "laser_plane", "laser_line"})
"""The residual kinds the library names as a string; any other kind is a
custom residual family, written as ``{"custom": name}``."""


def _residual_noise_to_payload(noise: ResidualNoise) -> dict[str, Any]:
    """The export JSON of a noise level, as :meth:`ResidualNoise.from_payload`
    reads it."""
    payload: dict[str, Any] = {
        "kind": noise.kind if noise.kind in _BUILTIN_RESIDUAL_KINDS else {"custom": noise.kind},
        ("sigma0" if noise.whitened else "sigma"): float(noise.sigma),
        "count": int(noise.count),
    }
    if noise.camera is not None:
        payload["camera"] = int(noise.camera)
    return payload


def _matrix_to_payload(matrix: list[list[float]]) -> list[list[float]]:
    return [[float(v) for v in row] for row in matrix]


def _uncertainty_to_payload(uncertainty: ParameterCovariance) -> dict[str, Any]:
    """The export JSON of a result's uncertainty, as
    :meth:`ParameterCovariance.from_payload` reads it."""
    if not uncertainty.available:
        kind = uncertainty.reason or "not_computed"
        reason: dict[str, Any] = {"kind": kind}
        if kind == "rank_deficient":
            reason["unobservable"] = list(uncertainty.reason_labels)
        elif kind == "at_bound":
            reason["labels"] = list(uncertainty.reason_labels)
        return {"status": "unavailable", "reason": reason}
    payload: dict[str, Any] = {
        "status": "available",
        "labels": list(uncertainty.labels),
        "covariance": _matrix_to_payload(uncertainty.covariance),
    }
    if uncertainty.views:
        payload["views"] = [
            {"view": int(v.view), "labels": list(v.labels), "covariance": _matrix_to_payload(v.covariance)}
            for v in uncertainty.views
        ]
    if uncertainty.fixed:
        payload["fixed"] = list(uncertainty.fixed)
    payload["noise"] = [_residual_noise_to_payload(n) for n in uncertainty.noise]
    payload["num_residuals"] = int(uncertainty.num_residuals)
    payload["dof"] = int(uncertainty.dof)
    if uncertainty.view_scatter is not None:
        payload["view_scatter"] = float(uncertainty.view_scatter)
    if uncertainty.view_scatter_groups:
        payload["view_scatter_groups"] = [
            {
                "group": g.group,
                "labels": list(g.labels),
                **({} if g.total is None else {"total": float(g.total)}),
                **({} if g.added is None else {"added": float(g.added)}),
            }
            for g in uncertainty.view_scatter_groups
        ]
    if uncertainty.variance_factor is not None:
        payload["variance_factor"] = float(uncertainty.variance_factor)
    if uncertainty.second_order is not None:
        second_order = uncertainty.second_order
        payload["second_order"] = {
            "max_scatter_ratio": float(second_order.max_scatter_ratio),
            "nees_ratio": float(second_order.nees_ratio),
            "combination": [
                {"label": t.label, "weight": float(t.weight)} for t in second_order.combination
            ],
        }
    return payload


_EXPORT_SCHEMA_VERSION = 1
"""The export format version this package reads; the Rust library writes it
as ``schema_version`` in every export."""


def _check_export_version(payload: Mapping[str, Any]) -> None:
    """Reject an export written in another format version, before any other
    field is read."""
    version = payload.get("schema_version")
    if version != _EXPORT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported export schema_version {version!r} "
            f"(this package reads {_EXPORT_SCHEMA_VERSION})"
        )


class _ExportResiduals:
    """The typed per-feature residuals of a result's export JSON."""

    __slots__ = ()
    export: dict[str, Any]

    @property
    def per_feature_residuals(self) -> PerFeatureResiduals:
        """Every target corner's and laser pixel's residual, as numpy tables
        (see :class:`~vision_calibration.residuals.PerFeatureResiduals`)."""
        diagnostics = cast(Mapping[str, Any], self.export.get("diagnostics") or {})
        return PerFeatureResiduals.from_payload(
            cast(Mapping[str, Any] | None, diagnostics.get("per_feature_residuals"))
        )


def _camera_from_payload(payload: Mapping[str, Any]) -> CameraParams:
    return CameraParams.from_payload(payload)


def _cameras_from_payload(payload: Mapping[str, Any]) -> list[CameraParams]:
    return [
        _camera_from_payload(cast(Mapping[str, Any], c))
        for c in cast(list[Any], payload["cameras"])
    ]


@dataclass(slots=True)
class PlanarIntrinsicsExport(_ExportResiduals):
    """Result from :func:`vision_calibration.planar_intrinsics.run_calibration`.

    ``camera.distortion`` is one of the :data:`Distortion` variants, matching
    ``camera.model.distortion`` in the config (Brown-Conrady by default).
    ``camera.sensor`` is a :class:`ScheimpflugSensor` when the config selected a
    Scheimpflug sensor, otherwise an :class:`IdentitySensor`.
    """

    camera: CameraParams
    cam_se3_target: list[Pose]
    mean_reproj_error: float
    per_cam_reproj_errors: list[float]
    target_cover: TargetCover | None = None
    """The cover over the target the calibration modelled; ``None``
    without one."""
    blur_shift: BlurShift | None = None
    """The camera's blur shift when the config modelled one; ``None``
    otherwise. The residuals are against the shifted prediction."""
    uncertainty: ParameterCovariance = field(
        default_factory=lambda: ParameterCovariance(available=False, reason="not_computed")
    )
    export: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The result as the library's export JSON, as
    :func:`~vision_calibration.projection_uncertainty` reads it."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PlanarIntrinsicsExport":
        _check_export_version(payload)
        poses = [
            Pose.from_payload(cast(Mapping[str, Any], p))
            for p in cast(list[Any], payload["cam_se3_target"])
        ]
        return cls(
            export=dict(payload),
            camera=_camera_from_payload(cast(Mapping[str, Any], payload["camera"])),
            cam_se3_target=poses,
            mean_reproj_error=float(payload["mean_reproj_error"]),
            per_cam_reproj_errors=[
                float(v) for v in cast(list[Any], payload["per_cam_reproj_errors"])
            ],
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            blur_shift=BlurShift.from_payload(
                cast(Mapping[str, Any] | None, payload.get("blur_shift"))
            ),
            uncertainty=ParameterCovariance.from_payload(
                cast(Mapping[str, Any] | None, payload.get("uncertainty"))
            ),
        )


def _solution_pose(payload: Mapping[str, Any], name: str) -> Pose:
    return Pose.from_payload(cast(Mapping[str, Any], payload[name]))


@dataclass(frozen=True, slots=True)
class RigEyeInHand:
    """A rig hand-eye calibration with the rig on the gripper.

    ``gripper_se3_rig`` is the rig's pose on the gripper and
    ``base_se3_target`` the static target's pose in the robot's base frame.
    """

    gripper_se3_rig: Pose
    base_se3_target: Pose
    mode: ClassVar[HandeyeMode] = "eye_in_hand"

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "gripper_se3_rig": self.gripper_se3_rig.to_payload(),
            "base_se3_target": self.base_se3_target.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class RigEyeToHand:
    """A rig hand-eye calibration with the rig standing in the base frame.

    ``rig_se3_base`` is the base's pose in the rig and ``gripper_se3_target``
    the static target's pose on the gripper.
    """

    rig_se3_base: Pose
    gripper_se3_target: Pose
    mode: ClassVar[HandeyeMode] = "eye_to_hand"

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "rig_se3_base": self.rig_se3_base.to_payload(),
            "gripper_se3_target": self.gripper_se3_target.to_payload(),
        }


HandeyeSolution: TypeAlias = RigEyeInHand | RigEyeToHand
"""The hand-eye of a rig export and its target pose: one class per mode, so
an export holds exactly the two poses its mode estimates."""


def _rig_solution_from_payload(payload: Mapping[str, Any]) -> HandeyeSolution:
    mode = payload["mode"]
    if mode == "eye_in_hand":
        return RigEyeInHand(
            gripper_se3_rig=_solution_pose(payload, "gripper_se3_rig"),
            base_se3_target=_solution_pose(payload, "base_se3_target"),
        )
    if mode == "eye_to_hand":
        return RigEyeToHand(
            rig_se3_base=_solution_pose(payload, "rig_se3_base"),
            gripper_se3_target=_solution_pose(payload, "gripper_se3_target"),
        )
    raise ValueError(f"unknown hand-eye mode: {mode!r}")


@dataclass(frozen=True, slots=True)
class CameraEyeInHand:
    """A single-camera hand-eye calibration with the camera on the gripper.

    ``gripper_se3_cam`` is the camera's pose on the gripper and
    ``base_se3_target`` the static target's pose in the robot's base frame.
    """

    gripper_se3_cam: Pose
    base_se3_target: Pose
    mode: ClassVar[HandeyeMode] = "eye_in_hand"

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "gripper_se3_cam": self.gripper_se3_cam.to_payload(),
            "base_se3_target": self.base_se3_target.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class CameraEyeToHand:
    """A single-camera hand-eye calibration with the camera standing in the
    base frame.

    ``cam_se3_base`` is the base's pose in the camera and
    ``gripper_se3_target`` the static target's pose on the gripper.
    """

    cam_se3_base: Pose
    gripper_se3_target: Pose
    mode: ClassVar[HandeyeMode] = "eye_to_hand"

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "cam_se3_base": self.cam_se3_base.to_payload(),
            "gripper_se3_target": self.gripper_se3_target.to_payload(),
        }


SingleCamHandeyeSolution: TypeAlias = CameraEyeInHand | CameraEyeToHand
"""The hand-eye of a single-camera export and its target pose: one class per
mode."""


def _camera_solution_from_payload(payload: Mapping[str, Any]) -> SingleCamHandeyeSolution:
    mode = payload["mode"]
    if mode == "eye_in_hand":
        return CameraEyeInHand(
            gripper_se3_cam=_solution_pose(payload, "gripper_se3_cam"),
            base_se3_target=_solution_pose(payload, "base_se3_target"),
        )
    if mode == "eye_to_hand":
        return CameraEyeToHand(
            cam_se3_base=_solution_pose(payload, "cam_se3_base"),
            gripper_se3_target=_solution_pose(payload, "gripper_se3_target"),
        )
    raise ValueError(f"unknown hand-eye mode: {mode!r}")


@dataclass(slots=True)
class SingleCamHandeyeExport(_ExportResiduals):
    """Result from :func:`vision_calibration.single_cam_handeye.run_calibration`.

    ``camera`` is a :class:`CameraParams`.
    """

    camera: CameraParams
    handeye: SingleCamHandeyeSolution
    robot_refinement: RobotRefinement | None
    """The per-view robot-pose corrections and the pose error they were
    weighed with; ``None`` without refinement."""
    mean_reproj_error: float
    per_cam_reproj_errors: list[float]
    cam_se3_target: list[Pose] = field(default_factory=list)
    """Per-view camera-from-target poses through the hand-eye chain; empty
    in an export written without them."""
    target_cover: TargetCover | None = None
    """The transparent cover over the target the calibration modelled;
    ``None`` without one."""
    uncertainty: ParameterCovariance = field(
        default_factory=lambda: ParameterCovariance(available=False, reason="not_computed")
    )
    export: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The result as the library's export JSON, as
    :func:`~vision_calibration.projection_uncertainty` reads it."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "SingleCamHandeyeExport":
        _check_export_version(payload)
        return cls(
            export=dict(payload),
            camera=_camera_from_payload(cast(Mapping[str, Any], payload["camera"])),
            handeye=_camera_solution_from_payload(cast(Mapping[str, Any], payload["handeye"])),
            robot_refinement=RobotRefinement.from_payload(
                cast(Mapping[str, Any] | None, payload.get("robot_refinement"))
            ),
            mean_reproj_error=float(payload["mean_reproj_error"]),
            per_cam_reproj_errors=[float(v) for v in cast(list[Any], payload["per_cam_reproj_errors"])],
            cam_se3_target=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload.get("cam_se3_target", []))
            ],
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            uncertainty=ParameterCovariance.from_payload(
                cast(Mapping[str, Any] | None, payload.get("uncertainty"))
            ),
        )


@dataclass(slots=True)
class RigExtrinsicsExport(_ExportResiduals):
    """Result from :func:`vision_calibration.rig_extrinsics.run_calibration`."""

    cameras: list[CameraParams]
    cam_se3_rig: list[Pose]
    mean_reproj_error: float
    per_cam_reproj_errors: list[float]
    target_cover: TargetCover | None = None
    """The cover over the target the calibration modelled; ``None``
    without one."""
    blur_shifts: list[BlurShift] | None = None
    """Each camera's blur shift when the config modelled one; ``None``
    otherwise."""
    uncertainty: ParameterCovariance = field(
        default_factory=lambda: ParameterCovariance(available=False, reason="not_computed")
    )
    export: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The result as the library's export JSON, as
    :func:`~vision_calibration.projection_uncertainty` reads it."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RigExtrinsicsExport":
        _check_export_version(payload)
        return cls(
            export=dict(payload),
            cameras=_cameras_from_payload(payload),
            cam_se3_rig=[Pose.from_payload(cast(Mapping[str, Any], p)) for p in cast(list[Any], payload["cam_se3_rig"])],
            mean_reproj_error=float(payload["mean_reproj_error"]),
            per_cam_reproj_errors=[float(v) for v in cast(list[Any], payload["per_cam_reproj_errors"])],
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            blur_shifts=_blur_shifts_from_payload(payload.get("blur_shifts")),
            uncertainty=ParameterCovariance.from_payload(
                cast(Mapping[str, Any] | None, payload.get("uncertainty"))
            ),
        )


@dataclass(slots=True)
class RigHandeyeExport(_ExportResiduals):
    """Result from :func:`vision_calibration.rig_handeye.run_calibration`.

    Each entry of ``cameras`` is a :class:`CameraParams`.
    """

    cameras: list[CameraParams]
    cam_se3_rig: list[Pose]
    handeye: HandeyeSolution
    robot_refinement: RobotRefinement | None
    """The per-view robot-pose corrections and the pose error they were
    weighed with; ``None`` without refinement."""
    mean_reproj_error: float
    per_cam_reproj_errors: list[float]
    rig_se3_target: list[Pose] = field(default_factory=list)
    """Each view's rig-from-target pose, through the hand-eye chain."""
    target_cover: TargetCover | None = None
    """The cover over the target the calibration modelled; ``None``
    without one."""
    laser_scatter: LaserScatter | None = None
    """Where a laser line on the cover scatters (``"cover_top"`` or
    ``"pattern"``), as the cover declares it; ``None`` when not declared."""
    blur_shifts: list[BlurShift] | None = None
    """Each camera's blur shift when the config modelled one; ``None``
    otherwise."""
    uncertainty: ParameterCovariance = field(
        default_factory=lambda: ParameterCovariance(available=False, reason="not_computed")
    )
    export: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The result as the library's export JSON, as
    :func:`~vision_calibration.projection_uncertainty` reads it."""

    _KIND: ClassVar[ProblemKind] = "rig_handeye"

    def to_payload(self) -> dict[str, Any]:
        """The result as the library's export JSON (``RigHandeyeExport``),
        which :meth:`from_payload` reads back.

        A result read from an export, as every result of a calibration is,
        returns a copy of :attr:`export`: every key, the diagnostics
        included. Changes to the fields after reading do not reach it. A
        result built from its fields (with an empty :attr:`export`) returns
        the same shape written from them, ``kind``, ``schema_version`` and
        ``uncertainty`` included, with empty ``diagnostics``.
        """

        if self.export:
            return copy.deepcopy(self.export)
        return {
            "kind": self._KIND,
            "schema_version": _EXPORT_SCHEMA_VERSION,
            "cameras": [c.to_payload() for c in self.cameras],
            "cam_se3_rig": [p.to_payload() for p in self.cam_se3_rig],
            "rig_se3_target": [p.to_payload() for p in self.rig_se3_target],
            "handeye": self.handeye.to_payload(),
            "robot_refinement": (
                None if self.robot_refinement is None else self.robot_refinement.to_payload()
            ),
            "mean_reproj_error": float(self.mean_reproj_error),
            "per_cam_reproj_errors": [float(v) for v in self.per_cam_reproj_errors],
            **(
                {}
                if self.target_cover is None
                else {"target_cover": self.target_cover.to_payload()}
            ),
            **({} if self.laser_scatter is None else {"laser_scatter": self.laser_scatter}),
            **(
                {}
                if self.blur_shifts is None
                else {"blur_shifts": [s.to_payload() for s in self.blur_shifts]}
            ),
            "diagnostics": {"per_feature_residuals": {}},
            "uncertainty": _uncertainty_to_payload(self.uncertainty),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RigHandeyeExport":
        _check_export_version(payload)
        return cls(
            export=dict(payload),
            cameras=_cameras_from_payload(payload),
            cam_se3_rig=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["cam_se3_rig"])
            ],
            handeye=_rig_solution_from_payload(cast(Mapping[str, Any], payload["handeye"])),
            robot_refinement=RobotRefinement.from_payload(
                cast(Mapping[str, Any] | None, payload.get("robot_refinement"))
            ),
            rig_se3_target=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload.get("rig_se3_target", []))
            ],
            mean_reproj_error=float(payload["mean_reproj_error"]),
            per_cam_reproj_errors=[
                float(v) for v in cast(list[Any], payload["per_cam_reproj_errors"])
            ],
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            laser_scatter=cast("LaserScatter | None", payload.get("laser_scatter")),
            blur_shifts=_blur_shifts_from_payload(payload.get("blur_shifts")),
            uncertainty=ParameterCovariance.from_payload(
                cast(Mapping[str, Any] | None, payload.get("uncertainty"))
            ),
        )


@dataclass(slots=True)
class LaserlineDeviceExport(_ExportResiduals):
    """Result from :func:`vision_calibration.laserline_device.run_calibration`.

    ``camera`` is the calibrated camera, ``cam_se3_target`` each view's
    target pose and ``laser_plane`` the laser plane in the camera frame.
    """

    camera: CameraParams
    cam_se3_target: list[Pose]
    laser_plane: LaserPlane
    stats: LaserlineStats
    mean_reproj_error: float
    per_cam_reproj_errors: list[float]
    laser_residual_type: LaserlineResidualType | None = None
    """The laser residual the plane was fitted with, which sets the unit of
    ``stats.mean_laser_error``: metres for ``"point_to_plane"``, pixels for
    ``"line_dist_normalized"``. ``None`` for an export written without it."""
    target_cover: TargetCover | None = None
    """The cover over the target the calibration modelled (the corners seen
    through it, the laser line on the scatter surface ``laser_scatter``
    names); ``None`` without one."""
    laser_scatter: LaserScatter | None = None
    """Where a laser line on the cover scatters (``"cover_top"`` or
    ``"pattern"``), as the cover declares it; ``None`` when not declared."""
    uncertainty: ParameterCovariance = field(
        default_factory=lambda: ParameterCovariance(available=False, reason="not_computed")
    )
    """Covariance of the camera's free parameters and the laser plane
    (``plane.nx`` … ``plane.d``), with each view's target pose."""
    export: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The result as the library's export JSON, as
    :func:`~vision_calibration.projection_uncertainty` reads it."""

    @property
    def mean_laser_error(self) -> float:
        """Mean laser residual, in the unit :attr:`laser_residual_type` sets."""
        return self.stats.mean_laser_error

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "LaserlineDeviceExport":
        _check_export_version(payload)
        return cls(
            export=dict(payload),
            camera=_camera_from_payload(cast(Mapping[str, Any], payload["camera"])),
            cam_se3_target=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["cam_se3_target"])
            ],
            laser_plane=LaserPlane.from_payload(cast(Mapping[str, Any], payload["laser_plane"])),
            stats=LaserlineStats.from_payload(cast(Mapping[str, Any], payload["stats"])),
            mean_reproj_error=float(payload["mean_reproj_error"]),
            per_cam_reproj_errors=[float(v) for v in cast(list[Any], payload["per_cam_reproj_errors"])],
            laser_residual_type=cast(
                "LaserlineResidualType | None", payload.get("laser_residual_type")
            ),
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            laser_scatter=cast("LaserScatter | None", payload.get("laser_scatter")),
            uncertainty=ParameterCovariance.from_payload(
                cast(Mapping[str, Any] | None, payload.get("uncertainty"))
            ),
        )


# ─── Rig laserline device ─────────────────────────────────────────────────────


@dataclass(slots=True)
class RigUpstreamCalibration:
    """Frozen upstream calibration for rig laserline device.

    Typically derived from a :class:`RigHandeyeExport` with
    :func:`~vision_calibration.rig_upstream_calibration`; ``cameras`` are
    ``CameraParams`` payloads (projection, distortion, sensor, intrinsics) as
    found in the export.

    ``uncertainty`` is the covariance of these parameters, as a serde
    payload: the cameras' parameters (``cam1.fx``), their extrinsics
    (``cam1.cam_se3_rig.rx`` … ``tz``) and each view's target pose
    (``view3.rig_se3_target.rx`` … ``tz``). The laser planes' covariance then
    carries it. ``None`` holds the upstream exact, and the planes' covariance
    is conditional on it.

    ``target_cover`` is the cover over the target the upstream calibration
    modelled, and ``laser_scatter`` where the laser lines scatter on it
    (required with a cover): on its top surface (``"cover_top"``) or on the
    pattern under it (``"pattern"``). An estimated
    thickness's σ (``target.cover_thickness`` in ``uncertainty``) enters the
    planes' covariance with the other upstream parameters.
    """

    cameras: list[dict[str, Any]]
    cam_se3_rig: list[Pose]
    rig_se3_target: list[Pose]
    uncertainty: dict[str, Any] | None = None
    target_cover: TargetCover | None = None
    laser_scatter: LaserScatter | None = None
    """Where a laser line on the cover scatters (``"cover_top"`` or
    ``"pattern"``), as the cover declares it; ``None`` when not declared."""

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cameras": self.cameras,
            "cam_se3_rig": [p.to_payload() for p in self.cam_se3_rig],
            "rig_se3_target": [p.to_payload() for p in self.rig_se3_target],
        }
        if self.uncertainty is not None:
            payload["uncertainty"] = self.uncertainty
        if self.target_cover is not None:
            payload["target_cover"] = self.target_cover.to_payload()
        if self.laser_scatter is not None:
            payload["laser_scatter"] = self.laser_scatter
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RigUpstreamCalibration":
        uncertainty = payload.get("uncertainty")
        return cls(
            cameras=cast(list[dict[str, Any]], payload["cameras"]),
            cam_se3_rig=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["cam_se3_rig"])
            ],
            rig_se3_target=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["rig_se3_target"])
            ],
            uncertainty=None if uncertainty is None else dict(uncertainty),
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            laser_scatter=cast("LaserScatter | None", payload.get("laser_scatter")),
        )


@dataclass(slots=True)
class RigLaserlineView:
    """One frame in a rig laserline dataset.

    Parameters
    ----------
    cameras:
        Per-camera target correspondences. Use ``None`` for a missing camera.
    laser_pixels:
        Per-camera laser pixel observations. Use ``None`` for a missing camera.
    """

    cameras: list[Observation | None]
    laser_pixels: list[list[Vec2] | None]

    def to_payload(self) -> dict[str, Any]:
        return {
            "cameras": [None if obs is None else obs.to_payload() for obs in self.cameras],
            "laser_pixels": [
                None if px is None else [[u, v] for u, v in px]
                for px in self.laser_pixels
            ],
        }


@dataclass(slots=True)
class RigLaserlineDataset:
    """Multi-camera rig laserline dataset."""

    num_cameras: int
    views: list[RigLaserlineView]

    def to_payload(self) -> dict[str, Any]:
        return {
            "num_cameras": int(self.num_cameras),
            "views": [view.to_payload() for view in self.views],
        }


@dataclass(slots=True)
class RigLaserlineDeviceInput:
    """Input for rig laserline device calibration.

    Seed the laser planes through
    :meth:`RigLaserlineDeviceSession.step_init_with_seed`
    (:class:`PlaneManualInit`); the one-shot call fits them linearly.
    """

    dataset: RigLaserlineDataset
    upstream: RigUpstreamCalibration

    def to_payload(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset.to_payload(),
            "upstream": self.upstream.to_payload(),
        }


@dataclass(slots=True)
class RigLaserlineDeviceConfig:
    """Configuration for rig laserline device calibration.

    Grouped configuration: ``optimize`` (:class:`PlaneOptimizeConfig`) holds
    the laser residual and its loss. ``solver.max_iters`` defaults to 200: this stage
    refines only per-camera laser-plane parameters against an
    already-frozen rig geometry (1 DOF per view per camera), so iterations
    are nearly free.
    """

    optimize: PlaneOptimizeConfig = field(default_factory=PlaneOptimizeConfig)
    solver: SolverConfig = field(default_factory=lambda: SolverConfig(max_iters=200))
    #: One apex per camera, in camera order: the point each camera's laser
    #: fan spreads from, in that camera's frame, metres. Required when the
    #: lines scatter on the pattern under the cover
    #: (``laser_scatter="pattern"``: the sheet refracts entering the cover and
    #: a fan does not stay a plane inside it, so the fit traces each ray from
    #: the apex) and for a bend (``optimize.estimate_bend``), and used only
    #: for these two. Only an apex's position within its
    #: laser plane matters, and weakly (5 mm of error at 0.2 m moves the
    #: plane by about 5 µm), so values from the mechanical design serve.
    #: Empty by default.
    laser_apexes_cam: list[tuple[float, float, float]] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "optimize": self.optimize.to_payload(),
            "solver": self.solver.to_payload(),
        }
        if self.laser_apexes_cam:
            payload["laser_apexes_cam"] = [
                _apex_payload(a, "laser_apexes_cam[]") for a in self.laser_apexes_cam
            ]
        return payload

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any]
    ) -> "RigLaserlineDeviceConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "solver":
                cfg.solver = (
                    value
                    if isinstance(value, SolverConfig)
                    else SolverConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "optimize":
                cfg.optimize = (
                    value
                    if isinstance(value, PlaneOptimizeConfig)
                    else PlaneOptimizeConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif key == "laser_apexes_cam":
                cfg.laser_apexes_cam = [_apex_from_value(a, "laser_apexes_cam[]") for a in value]
            else:
                raise ValueError(f"unknown RigLaserlineDeviceConfig field: {key}")
        return cfg


@dataclass(slots=True)
class RigLaserlineDeviceExport(_ExportResiduals):
    """Result from :func:`vision_calibration.rig_laserline_device.run_calibration`."""

    laser_planes_rig: list[LaserPlane]
    laser_planes_cam: list[LaserPlane]
    per_cam_stats: list[LaserlineStats]
    per_cam_reproj_errors: list[float] = field(default_factory=list)
    """Per-camera mean target reprojection error (pixels) over every target
    view of the camera, in camera order."""
    laser_residual_type: LaserlineResidualType | None = None
    """The laser residual the planes were fitted with, which sets the unit of
    each ``per_cam_stats[i].mean_laser_error``: metres for
    ``"point_to_plane"``, pixels for ``"line_dist_normalized"``. ``None`` for
    an export written without it."""
    target_cover: TargetCover | None = None
    """The upstream calibration's cover over the target, on whose scatter
    surface (``laser_scatter``) the laser lines were fitted; ``None``
    without one."""
    laser_scatter: LaserScatter | None = None
    """Where a laser line on the cover scatters (``"cover_top"`` or
    ``"pattern"``), as the cover declares it; ``None`` when not declared."""
    laser_apexes_cam: list[tuple[float, float, float]] = field(default_factory=list)
    """Each laser's apex in its camera's frame, metres, as the configuration
    stated it; empty when it did not."""
    uncertainty: ParameterCovariance = field(
        default_factory=lambda: ParameterCovariance(available=False, reason="not_computed")
    )
    export: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The result as the library's export JSON, as
    :func:`~vision_calibration.projection_uncertainty` reads it."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RigLaserlineDeviceExport":
        _check_export_version(payload)
        return cls(
            export=dict(payload),
            laser_planes_rig=[
                LaserPlane.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["laser_planes_rig"])
            ],
            laser_planes_cam=[
                LaserPlane.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["laser_planes_cam"])
            ],
            per_cam_stats=[
                LaserlineStats.from_payload(cast(Mapping[str, Any], s))
                for s in cast(list[Any], payload["per_cam_stats"])
            ],
            per_cam_reproj_errors=[
                float(v) for v in cast(list[Any], payload.get("per_cam_reproj_errors", []))
            ],
            laser_residual_type=cast(
                "LaserlineResidualType | None", payload.get("laser_residual_type")
            ),
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            laser_scatter=cast("LaserScatter | None", payload.get("laser_scatter")),
            laser_apexes_cam=[
                _apex_from_value(a, "laser_apexes_cam[]")
                for a in cast(list[Any], payload.get("laser_apexes_cam", []))
            ],
            uncertainty=ParameterCovariance.from_payload(
                cast(Mapping[str, Any] | None, payload.get("uncertainty"))
            ),
        )


# ─── Rig hand-eye laserline (joint) ───────────────────────────────────────────


@dataclass(slots=True)
class RigHandeyeLaserlineView:
    """One frame in a joint rig hand-eye laserline dataset.

    Parameters
    ----------
    cameras:
        Per-camera target correspondences. Use ``None`` for a missing camera.
    laser_pixels:
        Per-camera laser pixel observations. Use ``None`` for a missing camera.
    base_se3_gripper:
        Robot gripper pose at this frame.
    """

    cameras: list[Observation | None]
    laser_pixels: list[list[Vec2] | None]
    base_se3_gripper: Pose

    def to_payload(self) -> dict[str, Any]:
        return {
            "obs": {
                "cameras": [
                    None if obs is None else obs.to_payload() for obs in self.cameras
                ],
                "laser_pixels": [
                    None if px is None else [[u, v] for u, v in px]
                    for px in self.laser_pixels
                ],
            },
            "meta": {"base_se3_gripper": self.base_se3_gripper.to_payload()},
        }


@dataclass(slots=True)
class RigHandeyeLaserlineInput:
    """Joint rig hand-eye laserline dataset (``RigHandeyeLaserlineInput``)."""

    num_cameras: int
    views: list[RigHandeyeLaserlineView]

    def to_payload(self) -> dict[str, Any]:
        return {
            "num_cameras": int(self.num_cameras),
            "views": [view.to_payload() for view in self.views],
        }


@dataclass(slots=True)
class JointOptimizeConfig:
    """Final joint bundle-adjustment stage settings.

    ``fix`` holds one :class:`CameraFix` per camera, each named in that
    camera's model. Empty (the default) gives every camera the fix lists its
    warm start held (its ``fix`` in ``handeye.camera`` or
    ``handeye.camera_overrides``, the model's default where a slot is
    unset), so the joint stage refines every camera parameter the warm start
    estimated and its covariance covers them. Reprojection and laser residuals carry
    independent robust losses (``reprojection_loss`` / ``laser_loss``). The
    iteration budget and backend come from the config's top-level ``solver``.
    """

    laser_residual_type: LaserlineResidualType = "point_to_plane"
    reprojection_loss: RobustLoss = field(default_factory=_loss_none)
    laser_loss: RobustLoss = field(default_factory=_loss_none)
    reprojection_weight: float = 1.0
    laser_weight: float = 1.0e4
    fix: list[CameraFix] = field(default_factory=list)
    fix_handeye: bool = False
    fix_target_pose: bool = False
    robot_poses: RobotPoseConfig = field(default_factory=RobotPoseConfig)

    def to_payload(self) -> dict[str, Any]:
        return {
            "laser_residual_type": self.laser_residual_type,
            "reprojection_loss": cast(Any, self.reprojection_loss),
            "laser_loss": cast(Any, self.laser_loss),
            "reprojection_weight": float(self.reprojection_weight),
            "laser_weight": float(self.laser_weight),
            "fix": [f.to_payload() for f in self.fix],
            "fix_handeye": bool(self.fix_handeye),
            "fix_target_pose": bool(self.fix_target_pose),
            "robot_poses": self.robot_poses.to_payload(),
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "JointOptimizeConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "fix":
                cfg.fix = [
                    f if isinstance(f, CameraFix) else CameraFix.from_payload(f)
                    for f in cast(list[Any], value)
                ]
            elif key == "robot_poses":
                cfg.robot_poses = (
                    value
                    if isinstance(value, RobotPoseConfig)
                    else RobotPoseConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            elif not hasattr(cfg, key):
                raise ValueError(f"unknown JointOptimizeConfig field: {key}")
            else:
                setattr(cfg, key, value)
        return cfg


@dataclass(slots=True)
class RigHandeyeLaserlineConfig:
    """Configuration for joint rig hand-eye laserline calibration.

    Three warm-started stages: the rig hand-eye stage (``handeye``), the
    frozen-geometry laser-plane stage (``laserline``, defaults to a
    point-to-plane residual), and the final joint bundle adjustment
    (``joint_optimize``). ``solver`` is the joint stage's engine settings
    (``max_iters`` defaults to 30).
    """

    handeye: RigHandeyeConfig = field(
        default_factory=RigHandeyeConfig
    )
    laserline: RigLaserlineDeviceConfig = field(
        default_factory=lambda: RigLaserlineDeviceConfig(
            optimize=PlaneOptimizeConfig(laser_residual_type="point_to_plane")
        )
    )
    joint_optimize: JointOptimizeConfig = field(
        default_factory=JointOptimizeConfig
    )
    solver: SolverConfig = field(default_factory=lambda: SolverConfig(max_iters=30))

    def to_payload(self) -> dict[str, Any]:
        return {
            "handeye": self.handeye.to_payload(),
            "laserline": self.laserline.to_payload(),
            "joint_optimize": self.joint_optimize.to_payload(),
            "solver": self.solver.to_payload(),
        }

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any]
    ) -> "RigHandeyeLaserlineConfig":
        cfg = cls()
        for key, value in mapping.items():
            if key == "handeye":
                cfg.handeye = (
                    value
                    if isinstance(value, RigHandeyeConfig)
                    else RigHandeyeConfig.from_mapping(
                        cast(Mapping[str, Any], value)
                    )
                )
            elif key == "laserline":
                cfg.laserline = (
                    value
                    if isinstance(value, RigLaserlineDeviceConfig)
                    else RigLaserlineDeviceConfig.from_mapping(
                        cast(Mapping[str, Any], value)
                    )
                )
            elif key == "joint_optimize":
                cfg.joint_optimize = (
                    value
                    if isinstance(value, JointOptimizeConfig)
                    else JointOptimizeConfig.from_mapping(
                        cast(Mapping[str, Any], value)
                    )
                )
            elif key == "solver":
                cfg.solver = (
                    value
                    if isinstance(value, SolverConfig)
                    else SolverConfig.from_mapping(cast(Mapping[str, Any], value))
                )
            else:
                raise ValueError(
                    f"unknown RigHandeyeLaserlineConfig field: {key}"
                )
        return cfg


@dataclass(slots=True)
class RigHandeyeLaserlinePerCamStats:
    """Per-camera statistics for a joint rig hand-eye laserline result."""

    mean_reproj_error: float
    reproj_count: int
    max_reproj_error: float
    reproj_histogram: list[int]
    mean_laser_error_m: float
    max_laser_error_m: float
    laser_histogram_m: list[int]
    mean_laser_error_px: float
    max_laser_error_px: float
    laser_count: int

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RigHandeyeLaserlinePerCamStats":
        return cls(
            mean_reproj_error=float(payload["mean_reproj_error"]),
            reproj_count=int(payload["reproj_count"]),
            max_reproj_error=float(payload["max_reproj_error"]),
            reproj_histogram=[int(v) for v in cast(list[Any], payload["reproj_histogram"])],
            mean_laser_error_m=float(payload["mean_laser_error_m"]),
            max_laser_error_m=float(payload["max_laser_error_m"]),
            laser_histogram_m=[int(v) for v in cast(list[Any], payload["laser_histogram_m"])],
            mean_laser_error_px=float(payload["mean_laser_error_px"]),
            max_laser_error_px=float(payload["max_laser_error_px"]),
            laser_count=int(payload["laser_count"]),
        )


@dataclass(slots=True)
class RigHandeyeLaserlineExport(_ExportResiduals):
    """Result from :func:`vision_calibration.rig_handeye_laserline.run_calibration`."""

    laser_planes_rig: list[LaserPlane]
    laser_planes_cam: list[LaserPlane]
    per_cam_stats: list[RigHandeyeLaserlinePerCamStats]
    cameras: list[CameraParams]
    cam_se3_rig: list[Pose]
    rig_se3_target: list[Pose]
    handeye: HandeyeSolution
    robot_refinement: RobotRefinement | None
    """The per-view robot-pose corrections and the pose error they were
    weighed with; ``None`` without refinement."""
    mean_reproj_error: float
    per_cam_reproj_errors: list[float]
    target_cover: TargetCover | None = None
    """The cover over the target the calibration modelled (from
    ``handeye.target``); an estimated thickness has its σ under
    ``target.cover_thickness``. ``None`` without one."""
    laser_scatter: LaserScatter | None = None
    """Where a laser line on the cover scatters (``"cover_top"`` or
    ``"pattern"``), as the cover declares it; ``None`` when not declared."""
    laser_apexes_cam: list[tuple[float, float, float]] = field(default_factory=list)
    """Each laser's apex in its camera's frame, metres, as the configuration
    stated it; empty when it did not."""
    uncertainty: ParameterCovariance = field(
        default_factory=lambda: ParameterCovariance(available=False, reason="not_computed")
    )
    export: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The result as the library's export JSON, as
    :func:`~vision_calibration.projection_uncertainty` reads it."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RigHandeyeLaserlineExport":
        _check_export_version(payload)
        return cls(
            export=dict(payload),
            laser_planes_rig=[
                LaserPlane.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["laser_planes_rig"])
            ],
            laser_planes_cam=[
                LaserPlane.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["laser_planes_cam"])
            ],
            per_cam_stats=[
                RigHandeyeLaserlinePerCamStats.from_payload(cast(Mapping[str, Any], s))
                for s in cast(list[Any], payload["per_cam_stats"])
            ],
            cameras=_cameras_from_payload(payload),
            cam_se3_rig=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["cam_se3_rig"])
            ],
            rig_se3_target=[
                Pose.from_payload(cast(Mapping[str, Any], p))
                for p in cast(list[Any], payload["rig_se3_target"])
            ],
            handeye=_rig_solution_from_payload(cast(Mapping[str, Any], payload["handeye"])),
            robot_refinement=RobotRefinement.from_payload(
                cast(Mapping[str, Any] | None, payload.get("robot_refinement"))
            ),
            mean_reproj_error=float(payload["mean_reproj_error"]),
            per_cam_reproj_errors=[
                float(v) for v in cast(list[Any], payload["per_cam_reproj_errors"])
            ],
            target_cover=TargetCover.from_payload(
                cast(Mapping[str, Any] | None, payload.get("target_cover"))
            ),
            laser_scatter=cast("LaserScatter | None", payload.get("laser_scatter")),
            laser_apexes_cam=[
                _apex_from_value(a, "laser_apexes_cam[]")
                for a in cast(list[Any], payload.get("laser_apexes_cam", []))
            ],
            uncertainty=ParameterCovariance.from_payload(
                cast(Mapping[str, Any] | None, payload.get("uncertainty"))
            ),
        )


def normalize_input_payload(input_value: Any) -> Any:
    """Convert high-level model inputs to serde payloads."""
    return _payload_from_maybe_model(input_value)
