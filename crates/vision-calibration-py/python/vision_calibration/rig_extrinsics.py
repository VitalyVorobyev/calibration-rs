"""Rig extrinsics: several cameras observing a common planar target.

:class:`RigExtrinsicsSession` runs the calibration in two stages: each
camera's intrinsics (``step_intrinsics_init_all``,
``step_intrinsics_optimize_all``), then the rig — each camera's pose in the
rig frame (``step_rig_init``, ``step_rig_optimize``). ``run_calibration``
runs all four.
"""

from __future__ import annotations

from . import _vision_calibration as _native
from .common import (
    IntrinsicsInitOptions,
    IntrinsicsOptimizeOptions,
    RigInitOptions,
    RigInitResult,
    RigIntrinsicsInitResult,
    RigIntrinsicsManualInit,
    RigIntrinsicsOptimizeResult,
    RigManualInit,
    RigOptimizeOptions,
    RigOptimizeResult,
    RigPoses,
)
from .models import (
    RigExtrinsicsConfig,
    RigExtrinsicsExport,
    RigExtrinsicsInput,
)
from .session import (
    _run_calibration,
    CalibrationSession,
    _payload,
)
from .types import ProgressCallback

__all__ = [
    "IntrinsicsInitOptions",
    "IntrinsicsOptimizeOptions",
    "RigExtrinsicsSession",
    "RigInitOptions",
    "RigInitResult",
    "RigIntrinsicsInitResult",
    "RigIntrinsicsManualInit",
    "RigIntrinsicsOptimizeResult",
    "RigManualInit",
    "RigOptimizeOptions",
    "RigOptimizeResult",
    "RigPoses",
    "run_calibration",
]


class RigExtrinsicsSession(
    CalibrationSession[RigExtrinsicsInput, RigExtrinsicsConfig, RigExtrinsicsExport]
):
    """A rig extrinsics calibration, step by step."""

    _native_type = _native.RigExtrinsicsSession
    _config_class = RigExtrinsicsConfig
    _export_class = RigExtrinsicsExport

    __slots__ = ()

    def step_intrinsics_init_all(
        self, options: IntrinsicsInitOptions | None = None
    ) -> RigIntrinsicsInitResult:
        """Fit every camera's initial intrinsics and target poses linearly."""
        return RigIntrinsicsInitResult.from_payload(
            self._native.step_intrinsics_init_all(_payload(options))
        )

    def step_intrinsics_init_all_with_seed(
        self,
        seed: RigIntrinsicsManualInit,
        options: IntrinsicsInitOptions | None = None,
    ) -> RigIntrinsicsInitResult:
        """``step_intrinsics_init_all`` from manual seeds."""
        return RigIntrinsicsInitResult.from_payload(
            self._native.step_intrinsics_init_all_with_seed(_payload(seed), _payload(options))
        )

    def step_intrinsics_optimize_all(
        self, options: IntrinsicsOptimizeOptions | None = None
    ) -> RigIntrinsicsOptimizeResult:
        """Refine each camera on its own views."""
        return RigIntrinsicsOptimizeResult.from_payload(
            self._native.step_intrinsics_optimize_all(_payload(options))
        )

    def step_rig_init(self, options: RigInitOptions | None = None) -> RigInitResult:
        """Fit the camera-from-rig poses linearly."""
        return RigInitResult.from_payload(self._native.step_rig_init(_payload(options)))

    def step_rig_init_with_seed(
        self,
        seed: RigManualInit,
        options: RigInitOptions | None = None,
    ) -> RigInitResult:
        """``step_rig_init`` from manual seeds."""
        return RigInitResult.from_payload(
            self._native.step_rig_init_with_seed(_payload(seed), _payload(options))
        )

    def step_rig_optimize(self, options: RigOptimizeOptions | None = None) -> RigOptimizeResult:
        """Bundle-adjust the rig."""
        return RigOptimizeResult.from_payload(self._native.step_rig_optimize(_payload(options)))


def run_calibration(
    input: RigExtrinsicsInput,
    config: RigExtrinsicsConfig | None = None,
    *,
    progress: ProgressCallback | None = None,
) -> RigExtrinsicsExport:
    """Run the rig extrinsics calibration end to end: the session's ``run_calibration`` and
    ``export`` in one call.

    ``config`` defaults to the problem's defaults. ``progress``, when given,
    is called with each progress report (a
    :data:`~vision_calibration.types.Progress` mapping); raising from it
    stops the run and the exception propagates, as does Ctrl-C
    (:class:`KeyboardInterrupt`).

    Raises
    ------
    TypeError
        ``input`` or ``config`` is not the problem's dataclass.
    ValueError
        The input or config is invalid.
    RuntimeError
        The calibration failed.
    """
    return _run_calibration(RigExtrinsicsSession, input, config, progress, RigExtrinsicsInput, RigExtrinsicsConfig)
