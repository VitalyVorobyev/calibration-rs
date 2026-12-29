"""Laser lines that cross: the functions, their classes and the check."""

from __future__ import annotations

import unittest

import numpy as np

import vision_calibration as vc
from test_rig_handeye_laserline import _eye_to_hand_config, _synthetic_dataset


def _line(camera: int, angle_deg: float, height: float, radius: float | None = None) -> vc.LaserLine:
    """A line through the origin of a surface half a metre away, `height`
    above it: flat, or a cylinder about an axis along y."""
    s = np.linspace(-0.02, 0.02, 201)
    x, y = s * np.cos(np.radians(angle_deg)), s * np.sin(np.radians(angle_deg))
    sag = 0.0 * x if radius is None else x**2 / (2 * radius)
    return vc.LaserLine(camera, np.column_stack([x, y, 0.5 + sag - height]))


class LaserCrossingTest(unittest.TestCase):
    def test_two_lines_differ_by_their_heights(self) -> None:
        lines = [_line(3, 0, 1e-4), _line(1, 60, 0.0)]
        (crossing,) = vc.laser_crossings(lines)
        self.assertEqual(crossing.cameras, (1, 3))
        # Camera 3's line is nearer the origin: negative.
        self.assertAlmostEqual(crossing.distance_m, -1e-4, delta=1e-12)
        self.assertAlmostEqual(crossing.angle_deg, 60.0, places=9)
        self.assertLess(crossing.sigma_m, 1e-9)
        self.assertIsNone(crossing.mirror_angle_deg)
        np.testing.assert_allclose(crossing.normal, (0, 0, -1), atol=1e-9)
        np.testing.assert_allclose(crossing.point, (0, 0, 0.5 - 0.5e-4), atol=1e-9)
        # The payloads do as well as the classes.
        self.assertEqual(
            vc.laser_crossings(
                [line.to_payload() for line in lines], {"half_width_m": 0.008}
            ),
            [crossing],
        )

    def test_a_curved_surface_needs_curved_lines(self) -> None:
        lines = [_line(0, 0, 0.0, radius=0.05), _line(1, 90, 0.0, radius=0.05)]
        (straight,) = vc.laser_crossings(lines)
        self.assertGreater(abs(straight.distance_m), 1e-4)
        (curved,) = vc.laser_crossings(lines, vc.CrossingOptions.curved())
        self.assertLess(abs(curved.distance_m), 1e-9)

    def test_bad_input_is_a_value_error(self) -> None:
        line = _line(0, 0, 0.0)
        with self.assertRaises(ValueError):
            vc.laser_crossings([line, line])
        with self.assertRaises(ValueError):
            vc.laser_crossings([line], vc.CrossingOptions(half_width_m=0.0))
        with self.assertRaises(ValueError):
            vc.laser_crossings([vc.LaserLine(0, [[0.0, 1.0]])])
        self.assertEqual(vc.laser_crossings([vc.LaserLine(1, []), line]), [])


class LaserSnapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config = _eye_to_hand_config()
        cls.apexes = [(0.05, 0.0, 0.0), (-0.05, 0.0, 0.0)]
        config.laserline.laser_apexes_cam = cls.apexes
        cls.result = vc.rig_handeye_laserline.run_calibration(_synthetic_dataset(), config)

    def test_a_view_is_measured_from_the_result(self) -> None:
        snap = vc.laser_snap(self.result, 2)
        self.assertEqual(snap.view, 2)
        self.assertEqual([line.camera for line in snap.lines], [0, 1])
        for line in snap.lines:
            n = len(line.pixels)
            self.assertGreater(n, 0)
            self.assertEqual(line.points.shape, (n, 3))
            self.assertEqual(line.height_m.shape, (n,))
            self.assertLess(np.abs(line.height_m).max(), 1e-7)
            assert line.mirror_angle_deg is not None
            self.assertEqual(line.mirror_angle_deg.shape, (n,))
        # Five points per line are too few for a crossing.
        self.assertEqual(snap.crossings, [])

    def test_what_cannot_be_measured_is_a_value_error(self) -> None:
        for view in (-1, 8):
            with self.assertRaises(ValueError):
                vc.laser_snap(self.result, view)

    def test_the_export_states_the_apexes(self) -> None:
        self.assertEqual(self.result.laser_apexes_cam, self.apexes)
        old = {k: v for k, v in self.result.export.items() if k != "laser_apexes_cam"}
        self.assertEqual(vc.RigHandeyeLaserlineExport.from_payload(old).laser_apexes_cam, [])
        self.assertIsNone(vc.laser_snap(old, 0).lines[0].mirror_angle_deg)

    def test_the_check_runs_only_with_a_limit(self) -> None:
        kinds = {c.kind for c in vc.assess(self.result).checks}
        self.assertNotIn("laser_crossing", kinds)
        report = vc.assess(self.result, vc.QualityThresholds(laser_crossing_warn_m=1e-4))
        (check,) = (c for c in report.checks if c.kind == "laser_crossing")
        self.assertEqual(check.status, "not_applicable")
        with self.assertRaises(ValueError):
            vc.assess(
                self.result,
                vc.QualityThresholds(laser_crossing_warn_m=2e-4, laser_crossing_fail_m=1e-4),
            )


if __name__ == "__main__":
    unittest.main()
