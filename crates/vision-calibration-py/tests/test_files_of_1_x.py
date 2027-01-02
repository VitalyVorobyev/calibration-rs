"""Configs and sessions that 1.10.1 wrote still open.

They name the solver that 1.x let a config choose, ``solver.backend``, which
is read and ignored. The files are shared with the Rust tests.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import vision_calibration as vc

FILES = (
    Path(__file__).resolve().parents[3]
    / "crates/vision-calibration-bench/tests/written_by_1_10_1"
)
CONFIGS = {
    "planar_intrinsics.config": vc.PlanarIntrinsicsConfig,
    "planar_intrinsics.config.wasm": vc.PlanarIntrinsicsConfig,
    "single_cam_handeye.config": vc.SingleCamHandeyeConfig,
    "laserline_device.config": vc.LaserlineDeviceConfig,
    "rig_extrinsics.config": vc.RigExtrinsicsConfig,
    "rig_handeye.config": vc.RigHandeyeConfig,
    "rig_laserline_device.config": vc.RigLaserlineDeviceConfig,
    "rig_handeye_laserline.config": vc.RigHandeyeLaserlineConfig,
}


class FilesOf1xTest(unittest.TestCase):
    def test_configs_read_as_the_default(self) -> None:
        for name, config_type in CONFIGS.items():
            with self.subTest(name):
                text = (FILES / f"{name}.json").read_text(encoding="utf-8")
                self.assertIn('"backend"', text)
                config = config_type.from_mapping(json.loads(text))
                self.assertEqual(config, config_type())
                self.assertNotIn("backend", json.dumps(config.to_payload()))

    def test_another_backend_is_an_error_that_names_the_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "solver.backend"):
            vc.SolverConfig.from_mapping({"backend": "ceres"})

    def test_a_session_opens(self) -> None:
        text = (FILES / "planar_intrinsics.session.json").read_text(encoding="utf-8")
        session = vc.PlanarIntrinsicsSession.from_json(text)
        self.assertEqual(session.config.solver.max_iters, 60)
        self.assertAlmostEqual(session.export().camera.intrinsics.fx, 800.0, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
