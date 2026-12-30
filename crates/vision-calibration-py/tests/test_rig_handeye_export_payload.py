"""A rig hand-eye result writes the export JSON it reads: every key of the
library's ``RigHandeyeExport``, whether it was read from an export or built
from its fields."""

from __future__ import annotations

import dataclasses
import json
import unittest
from pathlib import Path
from typing import Any

import vision_calibration as vc
from vision_calibration._generated_types import RigHandeyeExport as RigHandeyeExportJson

from _fixtures import run_payload
from test_sessions import rig_handeye_input

GOLDEN = Path(__file__).resolve().parents[2] / "vision-calibration-bench/tests/golden/rig_handeye.export.json"

SERDE_KEYS = RigHandeyeExportJson.__required_keys__ | RigHandeyeExportJson.__optional_keys__


def golden_export() -> dict[str, Any]:
    """An export the Rust library wrote, its arrays cut to four entries: a
    fixture of the shape, not a calibration to compute with."""
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def from_fields(export: vc.RigHandeyeExport) -> vc.RigHandeyeExport:
    """The same result without its export JSON, as a caller builds one."""
    return dataclasses.replace(export, export={})


class ReadExportTest(unittest.TestCase):
    def test_a_read_export_writes_back_every_key_unchanged(self) -> None:
        golden = golden_export()
        export = vc.RigHandeyeExport.from_payload(golden)
        self.assertEqual(export.to_payload(), golden)

    def test_the_corrected_robot_poses_are_read_as_poses(self) -> None:
        golden = golden_export()
        refinement = vc.RigHandeyeExport.from_payload(golden).robot_refinement
        assert refinement is not None
        poses = refinement.corrected_base_se3_gripper
        assert poses is not None
        self.assertEqual(len(poses), len(refinement.deltas))
        self.assertIsInstance(poses[0], vc.Pose)
        self.assertEqual(
            [p.to_payload() for p in poses],
            golden["robot_refinement"]["corrected_base_se3_gripper"],
        )
        # A result written before the field existed reads without it.
        del golden["robot_refinement"]["corrected_base_se3_gripper"]
        older = vc.RigHandeyeExport.from_payload(golden).robot_refinement
        assert older is not None
        self.assertIsNone(older.corrected_base_se3_gripper)

    def test_the_payload_is_a_copy(self) -> None:
        export = vc.RigHandeyeExport.from_payload(golden_export())
        payload = export.to_payload()
        payload["kind"] = "changed"
        payload["uncertainty"]["labels"].clear()
        self.assertEqual(export.export["kind"], "rig_handeye")
        self.assertEqual(export.to_payload(), golden_export())

    def test_a_calibrated_result_round_trips(self) -> None:
        result = run_payload("rig_handeye", rig_handeye_input())
        self.assertTrue(result.uncertainty.available)
        payload = result.to_payload()
        self.assertEqual(payload, result.export)
        back = vc.RigHandeyeExport.from_payload(payload)
        self.assertEqual(back, result)
        self.assertEqual(back.export, result.export)


class FieldsExportTest(unittest.TestCase):
    def test_the_keys_are_the_serde_shape(self) -> None:
        payload = from_fields(vc.RigHandeyeExport.from_payload(golden_export())).to_payload()
        self.assertLessEqual(RigHandeyeExportJson.__required_keys__, payload.keys())
        self.assertLessEqual(payload.keys(), SERDE_KEYS)
        self.assertEqual(payload.keys(), golden_export().keys())
        self.assertEqual(payload["kind"], "rig_handeye")
        self.assertEqual(payload["schema_version"], 1)

    def test_every_result_field_matches_the_rust_export(self) -> None:
        golden = golden_export()
        payload = from_fields(vc.RigHandeyeExport.from_payload(golden)).to_payload()
        for key in golden.keys() - {"diagnostics"}:
            with self.subTest(key=key):
                self.assertEqual(payload[key], golden[key])
        self.assertEqual(payload["diagnostics"], {"per_feature_residuals": {}})

    def test_a_result_built_from_fields_round_trips(self) -> None:
        original = from_fields(vc.RigHandeyeExport.from_payload(golden_export()))
        back = vc.RigHandeyeExport.from_payload(original.to_payload())
        self.assertEqual(back, original)
        self.assertEqual(back.uncertainty, original.uncertainty)
        self.assertEqual(len(back.per_feature_residuals.target), 0)

    def test_the_blur_shifts_are_written_under_their_serde_key(self) -> None:
        base = from_fields(vc.RigHandeyeExport.from_payload(golden_export()))
        shifts = [vc.BlurShift(u=0.01, v=-0.12), vc.BlurShift(u=0.0, v=0.05)]
        payload = dataclasses.replace(base, blur_shifts=shifts).to_payload()
        self.assertIn("blur_shifts", SERDE_KEYS)
        self.assertEqual(payload["blur_shifts"], [s.to_payload() for s in shifts])
        self.assertEqual(vc.RigHandeyeExport.from_payload(payload).blur_shifts, shifts)

    def test_a_calibrated_result_round_trips_from_fields(self) -> None:
        original = from_fields(run_payload("rig_handeye", rig_handeye_input()))
        back = vc.RigHandeyeExport.from_payload(original.to_payload())
        self.assertEqual(back, original)

    def test_every_uncertainty_round_trips(self) -> None:
        base = from_fields(vc.RigHandeyeExport.from_payload(golden_export()))
        available = base.uncertainty
        cases = {
            "not computed": vc.ParameterCovariance(available=False, reason="not_computed"),
            "not converged": vc.ParameterCovariance(available=False, reason="not_converged"),
            "rank deficient": vc.ParameterCovariance(
                available=False, reason="rank_deficient", reason_labels=["fx", "cx"]
            ),
            "at bound": vc.ParameterCovariance(available=False, reason="at_bound", reason_labels=["k1"]),
            "every optional part": dataclasses.replace(
                available,
                fixed=["k3"],
                noise=[
                    vc.ResidualNoise(kind="reprojection", sigma=1.04, count=10, camera=1, whitened=True),
                    vc.ResidualNoise(kind="my_residual", sigma=0.5, count=4),
                ],
                view_scatter=2.5,
                view_scatter_groups=[
                    vc.GroupScatter(group="camera", labels=["cam0.fx"], total=4.0, added=4.0),
                    vc.GroupScatter(group="hand_eye", labels=["gripper_se3_rig.tx"], total=1.8),
                    vc.GroupScatter(group="laser_plane", labels=["plane.nx"]),
                ],
                variance_factor=0.01,
            ),
        }
        for name, uncertainty in cases.items():
            with self.subTest(name):
                original = dataclasses.replace(base, uncertainty=uncertainty)
                back = vc.RigHandeyeExport.from_payload(original.to_payload())
                self.assertEqual(back.uncertainty, uncertainty)

    def test_an_uncertainty_without_a_reason_is_not_computed(self) -> None:
        base = from_fields(vc.RigHandeyeExport.from_payload(golden_export()))
        payload = dataclasses.replace(base, uncertainty=vc.ParameterCovariance(available=False)).to_payload()
        self.assertEqual(payload["uncertainty"], {"status": "unavailable", "reason": {"kind": "not_computed"}})

    def test_a_custom_residual_kind_is_written_as_custom(self) -> None:
        base = from_fields(vc.RigHandeyeExport.from_payload(golden_export()))
        uncertainty = dataclasses.replace(
            base.uncertainty, noise=[vc.ResidualNoise(kind="my_residual", sigma=0.5, count=4)]
        )
        payload = dataclasses.replace(base, uncertainty=uncertainty).to_payload()
        self.assertEqual(payload["uncertainty"]["noise"], [{"kind": {"custom": "my_residual"}, "sigma": 0.5, "count": 4}])

    def test_the_payload_reads_in_the_library(self) -> None:
        result = run_payload("rig_handeye", rig_handeye_input())
        original = from_fields(result)
        upstream = vc.rig_upstream_calibration(
            vc.RigHandeyeExport.from_payload(original.to_payload()), original.rig_se3_target
        )
        self.assertEqual(upstream, vc.rig_upstream_calibration(result, result.rig_se3_target))

if __name__ == "__main__":
    unittest.main()
