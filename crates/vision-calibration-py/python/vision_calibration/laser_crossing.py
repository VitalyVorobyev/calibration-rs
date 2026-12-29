"""Laser lines that cross on a surface, and how far apart they are there.

In a rig with several cameras, each with its own line laser, two laser lines
that cross both measure the point where they do. With an exact calibration
the lines meet there; the distance between them is the error the rig makes.

:func:`~vision_calibration.laser_crossings` takes the points of each line, of
any object. :func:`~vision_calibration.laser_snap` takes a calibration result
and one of its views, and measures the calibration target with the calibrated
lasers.

.. code-block:: python

    snap = vc.laser_snap(result, view=0)
    for c in snap.crossings:
        print(c.cameras, f"{c.distance_m * 1e6:+.0f} ± {c.sigma_m * 1e6:.0f} µm")
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from .types import LineShape

__all__ = [
    "CrossingOptions",
    "LaserCrossing",
    "LaserLine",
    "LaserSnap",
    "LaserSnapLine",
]


def _vec3(value: Any) -> tuple[float, float, float]:
    x, y, z = (float(v) for v in value)
    return (x, y, z)


def _table(values: Any, columns: int) -> NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64).reshape(-1, columns)


def _optional(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True, slots=True, eq=False)
class LaserLine:
    """One laser line on a surface: the points one camera measured on its own
    laser's line, in one snap."""

    camera: int
    """The camera that saw the line."""
    points: ArrayLike
    """``(N, 3)`` points in order along the line, metres, in one frame common
    to every line compared (the rig frame)."""

    def to_payload(self) -> dict[str, Any]:
        points = np.asarray(self.points, dtype=np.float64)
        if points.size == 0:
            points = points.reshape(0, 3)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be an (N, 3) array, got shape {points.shape}")
        return {"camera": int(self.camera), "points": points.tolist()}


@dataclass(frozen=True, slots=True)
class CrossingOptions:
    """How the lines are fitted near a crossing. The default suits a flat
    surface; :meth:`curved` a curved one."""

    half_width_m: float = 0.008
    """Each line is fitted within this distance of the crossing, metres."""
    shape: LineShape = "straight"
    """What is fitted: ``"straight"`` lines for a flat surface, ``"curved"``
    (parabolas) for a curved one."""

    @classmethod
    def curved(cls) -> CrossingOptions:
        """For a curved surface: parabolas over ±12 mm."""
        return cls(half_width_m=0.012, shape="curved")

    def to_payload(self) -> dict[str, Any]:
        return {"half_width_m": float(self.half_width_m), "shape": self.shape}


@dataclass(frozen=True, slots=True)
class LaserCrossing:
    """Two laser lines where they cross: one point of the surface, measured by
    two camera-laser pairs."""

    cameras: tuple[int, int]
    """The two cameras, the lower index first."""
    point: tuple[float, float, float]
    """The crossing, midway between the two fitted lines, metres, in the
    lines' frame."""
    normal: tuple[float, float, float]
    """The unit common perpendicular of the two lines, on the side of the
    frame's origin."""
    distance_m: float
    """The distance between the lines along ``normal``, metres: positive where
    the first camera's line is nearer the frame's origin."""
    sigma_m: float
    """Standard deviation of ``distance_m`` from the noise of the points,
    metres. An error of the calibration is not in it."""
    angle_deg: float
    """The angle between the two lines, degrees, at most 90."""
    mirror_angle_deg: float | None = None
    """How near the crossing is seen to the laser's mirror reflection,
    degrees; ``None`` when not known, as always from
    :func:`~vision_calibration.laser_crossings`."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LaserCrossing:
        first, second = payload["cameras"]
        return cls(
            cameras=(int(first), int(second)),
            point=_vec3(payload["point"]),
            normal=_vec3(payload["normal"]),
            distance_m=float(payload["distance_m"]),
            sigma_m=float(payload["sigma_m"]),
            angle_deg=float(payload["angle_deg"]),
            mirror_angle_deg=_optional(payload.get("mirror_angle_deg")),
        )


@dataclass(frozen=True, slots=True, eq=False)
class LaserSnapLine:
    """What one camera and its laser measure of the target in one view.

    A pixel whose ray does not reach the target or the laser's sheet is left
    out."""

    camera: int
    """The camera."""
    points: NDArray[np.float64]
    """``(N, 3)`` measured points in the rig frame, metres."""
    pixels: NDArray[np.float64]
    """``(N, 2)`` laser pixels."""
    height_m: NDArray[np.float64]
    """``(N,)`` height the laser reads against the target's calibrated pose,
    metres, positive toward the camera."""
    mirror_angle_deg: NDArray[np.float64] | None = None
    """``(N,)`` angle between the direction to the camera and the laser ray
    reflected off the target, degrees: at 0 the camera looks into the
    reflection. ``None`` when the result does not state the laser's apex."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LaserSnapLine:
        mirror = payload.get("mirror_angle_deg")
        return cls(
            camera=int(payload["camera"]),
            points=_table(payload["points"], 3),
            pixels=_table(payload["pixels"], 2),
            height_m=np.asarray(payload["height_m"], dtype=np.float64),
            mirror_angle_deg=None if mirror is None else np.asarray(mirror, dtype=np.float64),
        )


@dataclass(frozen=True, slots=True, eq=False)
class LaserSnap:
    """One view of a calibration's target as its lasers measure it."""

    view: int
    """The view, by index in the calibration's input."""
    lines: list[LaserSnapLine]
    """The laser line of each camera that has one in this view."""
    crossings: list[LaserCrossing]
    """The crossings of the lines."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LaserSnap:
        return cls(
            view=int(payload["view"]),
            lines=[
                LaserSnapLine.from_payload(cast(Mapping[str, Any], line))
                for line in payload["lines"]
            ],
            crossings=[
                LaserCrossing.from_payload(cast(Mapping[str, Any], c))
                for c in payload["crossings"]
            ],
        )
