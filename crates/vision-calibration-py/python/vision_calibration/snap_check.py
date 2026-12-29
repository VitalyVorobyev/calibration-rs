"""Whether a rig calibration still holds, from one fresh snap of the target.

:func:`~vision_calibration.check_snap` takes a rig's calibration result and
the target features of a new image per camera. It fits one pose of the target
to all cameras, with the calibration held, and tells how far each camera's own
pose of the target is from it, in metres.

.. code-block:: python

    check = vc.check_snap(result, features)   # one Observation or None per camera
    for c in check.cameras:
        if isinstance(c.offset, vc.MeasuredCameraOffset):
            print(c.camera, f"{c.offset.height_m * 1e3:+.3f} mm")
        else:
            print(c.camera, c.offset.reason)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, cast

from .compare import ReprojectionStats
from .laser_crossing import CrossingOptions, LaserCrossing, LaserSnapLine
from .models import Pose

if TYPE_CHECKING:
    from .types import NoOffset

__all__ = [
    "CameraOffset",
    "MeasuredCameraOffset",
    "NoCameraOffset",
    "SnapCamera",
    "SnapCheck",
    "SnapCheckOptions",
]


@dataclass(frozen=True, slots=True)
class SnapCheckOptions:
    """How :func:`~vision_calibration.check_snap` judges a snap."""

    min_features: int = 10
    """A camera with fewer features than this has no offset and no part in the
    target's pose (at least 4)."""
    crossing: CrossingOptions = field(default_factory=CrossingOptions)
    """How the laser lines are fitted near a crossing."""

    def to_payload(self) -> dict[str, Any]:
        return {
            "min_features": int(self.min_features),
            "crossing": self.crossing.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class MeasuredCameraOffset:
    """How far one camera's own pose of the target is from the pose all
    cameras share, at the centre of the features the camera sees.

    The shared pose is a compromise of all cameras, this one included, so an
    offset tells that the cameras disagree, and not by itself which one has
    moved. When one camera of many has moved, it shows most of the motion and
    the others little. With two cameras that see the same part of the target
    from two sides, a sideways motion of one also moves the point where their
    rays meet: both show an offset, along the normal for the most part, that
    can be larger than the motion. What two cameras disagree by is the
    difference between their own poses.

    The two σ hold the noise of the features only."""

    rig_se3_target: Pose
    """The target's pose in the rig as this camera alone sees it."""
    height_m: float
    """The offset along the target's normal, metres, positive toward the
    camera."""
    height_sigma_m: float
    """Standard deviation of ``height_m``, metres."""
    in_plane_m: float
    """The length of the offset in the target's plane, metres."""
    in_plane_sigma_m: float
    """The root mean square of ``in_plane_m`` that noise alone gives,
    metres."""
    kind: ClassVar[Literal["measured"]] = "measured"

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "rig_se3_target": self.rig_se3_target.to_payload(),
            "height_m": self.height_m,
            "height_sigma_m": self.height_sigma_m,
            "in_plane_m": self.in_plane_m,
            "in_plane_sigma_m": self.in_plane_sigma_m,
        }


@dataclass(frozen=True, slots=True)
class NoCameraOffset:
    """The camera has no offset."""

    reason: NoOffset
    """Why: ``"too_few_features"``, ``"undetermined_pose"`` (its features lie
    on a line, or do not fit the target) or ``"only_camera"`` (no other camera
    can be compared with)."""
    kind: ClassVar[Literal["not_available"]] = "not_available"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "reason": self.reason}


CameraOffset: TypeAlias = MeasuredCameraOffset | NoCameraOffset
"""How far one camera's own pose of the target is from the shared one."""


def _camera_offset_from_payload(payload: Mapping[str, Any]) -> CameraOffset:
    kind = payload["kind"]
    if kind == "not_available":
        return NoCameraOffset(reason=cast("NoOffset", payload["reason"]))
    if kind != "measured":
        raise ValueError(f"unknown camera offset kind: {kind!r}")
    return MeasuredCameraOffset(
        rig_se3_target=Pose.from_payload(payload["rig_se3_target"]),
        height_m=float(payload["height_m"]),
        height_sigma_m=float(payload["height_sigma_m"]),
        in_plane_m=float(payload["in_plane_m"]),
        in_plane_sigma_m=float(payload["in_plane_sigma_m"]),
    )


@dataclass(frozen=True, slots=True)
class SnapCamera:
    """One camera in a :class:`SnapCheck`."""

    camera: int
    """The camera."""
    features: int
    """The features it sees; 0 when it does not see the target."""
    outliers: int
    """Those left out as bad detections: farther than 5 σ, and 0.1 px, from
    where the camera's other features put them."""
    reprojection: ReprojectionStats | None
    """The distances between the features and their predictions at the shared
    pose, bad detections left out; ``None`` when there are none."""
    offset: CameraOffset
    """How far the camera's own pose of the target is from the shared one."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SnapCamera:
        reprojection = payload.get("reprojection")
        return cls(
            camera=int(payload["camera"]),
            features=int(payload["features"]),
            outliers=int(payload["outliers"]),
            reprojection=(
                None if reprojection is None else ReprojectionStats.from_payload(reprojection)
            ),
            offset=_camera_offset_from_payload(payload["offset"]),
        )


@dataclass(frozen=True, slots=True, eq=False)
class SnapCheck:
    """A calibration against a fresh snap of its target."""

    rig_se3_target: Pose
    """The target's pose in the rig that fits the features of all cameras
    best, with the calibration held."""
    reprojection: ReprojectionStats
    """The distances between the features and their predictions at that pose,
    over the cameras it was found from, bad detections left out."""
    cameras: list[SnapCamera]
    """Every camera of the rig, in camera order."""
    lines: list[LaserSnapLine]
    """The laser line of each camera that has one in the snap, its heights
    against ``rig_se3_target``; empty without laser pixels."""
    crossings: list[LaserCrossing]
    """The crossings of the lines."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SnapCheck:
        def items(key: str) -> list[Mapping[str, Any]]:
            return cast(list[Mapping[str, Any]], payload.get(key) or [])

        return cls(
            rig_se3_target=Pose.from_payload(payload["rig_se3_target"]),
            reprojection=ReprojectionStats.from_payload(payload["reprojection"]),
            cameras=[SnapCamera.from_payload(c) for c in items("cameras")],
            lines=[LaserSnapLine.from_payload(line) for line in items("lines")],
            crossings=[LaserCrossing.from_payload(c) for c in items("crossings")],
        )
