"""Dataset manifests: describe a folder of images for a calibration run.

A manifest is a ``DatasetSpec`` (TOML or JSON on disk, the
:class:`~vision_calibration.types.DatasetSpec` payload in Python): the
cameras' images, the target, the robot poses and the topology.
:func:`sniff_folder` drafts one from a folder, and :func:`sniff_folder_report`
adds the other readings of an ambiguous layout;
:func:`~vision_calibration.dataset_runner.calibrate_dataset` runs one.
"""

from __future__ import annotations

import os
from typing import cast

from . import _vision_calibration as _native
from ._generated_types import DatasetSpec, SniffReport

__all__ = ["SniffError", "sniff_folder", "sniff_folder_report"]

SniffError = _native.SniffError
"""Raised when a folder cannot be sniffed; ``kind`` is ``"not_a_directory"``,
``"no_cameras"`` or ``"io"``."""


def sniff_folder(root: str | os.PathLike[str]) -> DatasetSpec:
    """Draft a manifest from a folder of images.

    Cameras, laser frames and the pairing are read from the file and folder
    names under ``root``; what the folder cannot tell (board geometry, pose
    conventions, a layout that reads two ways) is filled with placeholders
    and listed under ``_unresolved``. Review those fields and clear the list
    before running the manifest. This is the draft of
    :func:`sniff_folder_report`.

    Raises
    ------
    SniffError
        If ``root`` is not a readable directory or holds no images.
    """
    return cast(DatasetSpec, _native.sniff_folder(os.fspath(root)))


def sniff_folder_report(root: str | os.PathLike[str]) -> SniffReport:
    """Draft a manifest from a folder of images, with every other reading.

    ``spec`` is the draft :func:`sniff_folder` returns. When the file names
    fit more than one layout (two streams in one folder can be a target and
    a laser stream or two cameras; a grid can be read either way round),
    ``alternatives`` holds the other readings, each a ``summary`` and a
    complete ``spec``, and every one of them has ``cameras`` in its
    ``_unresolved``. ``notes`` says what was left out and why a field is
    open.

    Raises
    ------
    SniffError
        If ``root`` is not a readable directory or holds no images.
    """
    return cast(SniffReport, _native.sniff_folder_report(os.fspath(root)))
