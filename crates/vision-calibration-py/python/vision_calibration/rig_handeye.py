"""Rig hand-eye: a camera rig on (or watching) a robot.

:class:`RigHandeyeSession` runs three stages, each an init and an optimize
step: the cameras' intrinsics (``step_intrinsics_init_all``,
``step_intrinsics_optimize_all``), the rig (``step_rig_init``,
``step_rig_optimize``) and the hand-eye transform (``step_handeye_init``,
``step_handeye_optimize``). ``run_calibration`` runs all six unseeded;
``step_intrinsics_init_all_with_seed`` seeds the intrinsics stage, for
example with the nominal tilts of a Scheimpflug rig.

The seeds and results of the rig stages are the ones
:mod:`vision_calibration.rig_extrinsics` uses, defined in
:mod:`vision_calibration.common` and re-exported here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, TypeAlias

from . import _vision_calibration as _native
from .common import (
    HandeyeInitOptions,
    HandeyeOptimizeOptions,
    HandeyeOptimizeResult,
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
    HandeyeMode,
    Pose,
    RigHandeyeConfig,
    RigHandeyeExport,
    RigHandeyeInput,
    HandeyeSolution,
    _rig_solution_from_payload,
)
from .session import (
    _run_calibration,
    CalibrationSession,
    _payload,
    _seed_payload,
)
from .types import ProgressCallback

__all__ = [
    "EyeInHandManualInit",
    "EyeToHandManualInit",
    "HandeyeInitOptions",
    "HandeyeInitResult",
    "HandeyeManualInit",
    "HandeyeOptimizeOptions",
    "HandeyeOptimizeResult",
    "IntrinsicsInitOptions",
    "IntrinsicsOptimizeOptions",
    "RigHandeyeSession",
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


@dataclass(slots=True)
class EyeInHandManualInit:
    """Manual seeds of the hand-eye stage of an eye-in-hand session (the rig
    on the gripper); a pose left ``None`` is estimated.

    The session's ``handeye_init.handeye_mode`` must be ``"eye_in_hand"``; a
    seed of the other mode raises before any work.
    """

    gripper_se3_rig: Pose | None = None
    base_se3_target: Pose | None = None
    mode: ClassVar[HandeyeMode] = "eye_in_hand"

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            **_seed_payload(
                {
                    "gripper_se3_rig": self.gripper_se3_rig,
                    "base_se3_target": self.base_se3_target,
                }
            ),
        }


@dataclass(slots=True)
class EyeToHandManualInit:
    """Manual seeds of the hand-eye stage of an eye-to-hand session (the rig
    in the base frame); a pose left ``None`` is estimated.

    The session's ``handeye_init.handeye_mode`` must be ``"eye_to_hand"``; a
    seed of the other mode raises before any work.
    """

    rig_se3_base: Pose | None = None
    gripper_se3_target: Pose | None = None
    mode: ClassVar[HandeyeMode] = "eye_to_hand"

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            **_seed_payload(
                {
                    "rig_se3_base": self.rig_se3_base,
                    "gripper_se3_target": self.gripper_se3_target,
                }
            ),
        }


HandeyeManualInit: TypeAlias = EyeInHandManualInit | EyeToHandManualInit
"""The hand-eye seed of a session: one class per mode, named like the
export's :data:`HandeyeSolution`."""


@dataclass(frozen=True, slots=True)
class HandeyeInitResult:
    """The linear hand-eye estimate: the hand-eye and target pose of the
    session's mode, both always set."""

    handeye: HandeyeSolution

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> HandeyeInitResult:
        return cls(handeye=_rig_solution_from_payload(payload["handeye"]))


class RigHandeyeSession(CalibrationSession[RigHandeyeInput, RigHandeyeConfig, RigHandeyeExport]):
    """A rig hand-eye calibration, step by step."""

    _native_type = _native.RigHandeyeSession
    _config_class = RigHandeyeConfig
    _export_class = RigHandeyeExport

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

    def step_handeye_init(self, options: HandeyeInitOptions | None = None) -> HandeyeInitResult:
        """Solve the hand-eye transform linearly from the robot poses."""
        return HandeyeInitResult.from_payload(self._native.step_handeye_init(_payload(options)))

    def step_handeye_init_with_seed(
        self,
        seed: HandeyeManualInit,
        options: HandeyeInitOptions | None = None,
    ) -> HandeyeInitResult:
        """``step_handeye_init`` from manual seeds."""
        return HandeyeInitResult.from_payload(
            self._native.step_handeye_init_with_seed(_payload(seed), _payload(options))
        )

    def step_handeye_optimize(
        self, options: HandeyeOptimizeOptions | None = None
    ) -> HandeyeOptimizeResult:
        """Refine rig, hand-eye and (if configured) robot poses jointly."""
        return HandeyeOptimizeResult.from_payload(
            self._native.step_handeye_optimize(_payload(options))
        )


def run_calibration(
    input: RigHandeyeInput,
    config: RigHandeyeConfig | None = None,
    *,
    progress: ProgressCallback | None = None,
) -> RigHandeyeExport:
    """Run the rig hand-eye calibration end to end: the session's ``run_calibration`` and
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
    return _run_calibration(RigHandeyeSession, input, config, progress, RigHandeyeInput, RigHandeyeConfig)
