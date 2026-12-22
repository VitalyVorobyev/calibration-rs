"""Calibrations as the files of other tools: OpenCV's ``FileStorage`` YAML,
ROS ``camera_info`` and Kalibr's ``camchain.yaml``.

:func:`export_calibration` writes a result's cameras and :func:`export_run` a
project run's; :func:`import_seed` reads files of the same formats as a
:class:`~vision_calibration.DeviceSeed`, the starting point of a calibration.

The file's camera is exactly the calibration's, or there is no file: a
camera is written when every coefficient the format has no place for is zero,
and is otherwise a ``ValueError`` naming the coefficient. What a format does
not hold beside the cameras is listed in ``omitted``.

A format is always named: ``"opencv"``, ``"ros"`` or ``"kalibr"``.

=========================================  ===================  =======================  ==========================
Camera                                     ``"opencv"``         ``"ros"``                ``"kalibr"``
=========================================  ===================  =======================  ==========================
pinhole, Brown-Conrady                     5 coefficients       ``plumb_bob``            ``radtan``, ``k3`` must be 0
pinhole, rational                          8 coefficients       ``rational_polynomial``  no
pinhole, thin prism                        12 coefficients      no                       no
pinhole, tilted sensor                     14 coefficients      no                       no
fisheye (equidistant, Kannala-Brandt)      ``fisheye_model: 1``  ``equidistant``         ``equidistant``
=========================================  ===================  =======================  ==========================
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Sequence, TypeAlias, cast

from . import _generated_types as _types
from . import _vision_calibration as _native
from ._api import _export_payload
from .device_seed import DeviceSeed

InterchangeFormat: TypeAlias = Literal["opencv", "ros", "kalibr"]
"""A file format of another tool."""

TranslationUnit: TypeAlias = Literal["m", "cm", "mm"]
"""The unit of the translations in a file."""


@dataclass(frozen=True, slots=True)
class InterchangeFile:
    """A file by its name (without a folder) and its text."""

    file_name: str
    text: str

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> InterchangeFile:
        """The file at ``path``, whose text is UTF-8.

        Raises
        ------
        OSError
            If the file cannot be read.
        UnicodeDecodeError
            If its text is not UTF-8.
        """
        with open(path, encoding="utf-8", newline="") as file:
            return cls(file_name=os.path.basename(os.fspath(path)), text=file.read())


@dataclass(frozen=True, slots=True)
class InterchangeFiles:
    """A calibration written in another tool's format."""

    files: list[InterchangeFile]
    """The files, in camera order. Write each with
    ``Path(folder, file.file_name).write_text(file.text, encoding="utf-8")``."""
    omitted: list[str]
    """What the calibration has and the format does not hold:
    ``"<camera>.cam_se3_rig"``, ``"<camera>.laser_plane"``,
    ``"<camera>.blur_shift"``, ``"handeye"``, ``"target_cover"``,
    ``"uncertainty"``. The cameras in the files do not depend on any of it."""


@dataclass(frozen=True, slots=True)
class ImportedSeed:
    """The starting point read from another tool's files."""

    seed: DeviceSeed
    """The cameras, whole, and their mounts; the first camera's frame is the
    rig frame."""
    omitted: list[str]
    """The keys of the files that were not read, as ``"<camera>.<key>"``, and
    a ROS rectification that is not the monocular form."""


def _files(payload: _types.InterchangeFiles) -> InterchangeFiles:
    return InterchangeFiles(
        files=[InterchangeFile(f["file_name"], f["text"]) for f in payload["files"]],
        omitted=list(payload["omitted"]),
    )


def export_calibration(
    result: Any,
    camera_ids: Sequence[str],
    image_sizes: Sequence[tuple[int, int]],
    format: InterchangeFormat,
) -> InterchangeFiles:
    """The cameras of a calibration result in the format of another tool.

    ``"opencv"`` gives ``<id>.yml`` per camera, with ``reference_camera``,
    ``R``, ``T`` (``x_i = R x_ref + T``, as ``cv2.stereoCalibrate`` returns
    them, metres) for each camera of a rig after the first. ``"ros"`` gives
    ``<id>.yaml`` per camera in the monocular form, without the poses of a
    rig. ``"kalibr"`` gives one ``camchain.yaml`` with ``cam0``, ``cam1``, ...
    in camera order and ``T_cn_cnm1``. In a rig the first camera's frame is
    the files' rig frame. Equal inputs give equal text.

    Parameters
    ----------
    result:
        A calibration result (any problem type), or an export JSON loaded as
        a dict.
    camera_ids:
        Each camera's id, in the result's camera order. They name the files.
    image_sizes:
        ``(width, height)`` of each camera's images, pixels, in camera order.
    format:
        ``"opencv"``, ``"ros"`` or ``"kalibr"``.

    Raises
    ------
    ValueError
        If a camera has a coefficient or a model the format does not have, an
        id cannot name a file or repeats, or the ids or sizes are not one per
        camera.
    TypeError
        If ``result`` is not a calibration result or ``format`` not a format.
    """
    payload = _native.interchange_export_calibration(
        _export_payload(result),
        list(camera_ids),
        [list(size) for size in image_sizes],
        format,
    )
    return _files(cast(_types.InterchangeFiles, payload))


def export_run(run: str | os.PathLike[str], format: InterchangeFormat) -> InterchangeFiles:
    """:func:`export_calibration` of a project's run, the cameras' ids and
    image sizes read from its record.

    Parameters
    ----------
    run:
        The run's folder (``runs/run-003``) or the ``export.json`` in it.
    format:
        ``"opencv"``, ``"ros"`` or ``"kalibr"``.

    Raises
    ------
    ValueError
        If the path is not a run, its record does not name its cameras or
        their image sizes, or as for :func:`export_calibration`.
    """
    payload = _native.interchange_export_run(os.fspath(run), format)
    return _files(cast(_types.InterchangeFiles, payload))


def import_seed(
    files: Sequence[InterchangeFile],
    format: InterchangeFormat,
    *,
    camera_ids: Sequence[str] | None = None,
    image_sizes: Sequence[tuple[int, int]] | None = None,
    projection: Literal["pinhole", "equidistant"] | None = None,
    translation_unit: TranslationUnit | None = None,
) -> ImportedSeed:
    """The seed of the cameras in another tool's files: a starting point for
    a calibration, not a calibration.

    OpenCV and ROS files are one per camera, in camera order; a Kalibr chain
    is one file. The seeded calibration must be configured with the lens
    model of the files; :meth:`DeviceSeed.nominal
    <vision_calibration.DeviceSeed.nominal>` is the way to another.

    Parameters
    ----------
    files:
        The files, such as ``[InterchangeFile.read("left.yml")]``.
    format:
        ``"opencv"``, ``"ros"`` or ``"kalibr"``.
    camera_ids:
        The cameras' ids: those of the dataset the seed is for. Default: the
        file's name without its extension (OpenCV), its ``camera_name`` (ROS)
        or ``cam0``, ``cam1``, ... (Kalibr).
    image_sizes:
        ``(width, height)`` per camera, pixels. Needed when a file does not
        state its own.
    projection:
        Needed for an OpenCV file with four distortion coefficients and no
        ``fisheye_model``, which fit both projections.
    translation_unit:
        Needed for an OpenCV file with a ``T`` and no ``translation_unit``:
        ``cv2.stereoCalibrate`` uses the unit the board was given in.

    Raises
    ------
    ValueError
        If a file cannot be parsed, lacks a key, or states a model or a value
        (a skew, a matrix that is not a rotation) this library does not have;
        if it leaves open what the arguments do not state, or an argument
        contradicts it; or if only some cameras have poses.
    TypeError
        If an argument is not of its type.
    """
    options = {
        "camera_ids": None if camera_ids is None else list(camera_ids),
        "image_sizes": None if image_sizes is None else [list(size) for size in image_sizes],
        "projection": projection,
        "translation_unit": translation_unit,
    }
    payload = cast(
        _types.ImportedSeed,
        _native.interchange_import_seed(
            [{"file_name": file.file_name, "text": file.text} for file in files],
            format,
            options,
        ),
    )
    return ImportedSeed(
        seed=DeviceSeed(payload["seed"]),
        omitted=list(payload["omitted"]),
    )


__all__ = [
    "ImportedSeed",
    "InterchangeFile",
    "InterchangeFiles",
    "InterchangeFormat",
    "TranslationUnit",
    "export_calibration",
    "export_run",
    "import_seed",
]
