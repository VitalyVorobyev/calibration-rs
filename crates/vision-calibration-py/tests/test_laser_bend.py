"""The bend of a laser's sheet in Python: configs, planes and measuring."""

from __future__ import annotations

import unittest

import numpy as np

import vision_calibration as vc

BEND_RAD = 0.02
APEX = (0.0, 0.06, 0.0)


def bent_plane() -> vc.LaserPlane:
    """The plane y = 0.06 m, bent about the camera's axis."""
    return vc.LaserPlane(
        normal_xyz=(0.0, 1.0, 0.0),
        distance=-0.06,
        bend=vc.LaserBend(apex=APEX, gradient=(0.0, 0.0, 1.0), bend_rad=BEND_RAD),
    )


class LaserBendTests(unittest.TestCase):
    def test_a_plane_round_trips_with_and_without_a_bend(self) -> None:
        bent = bent_plane()
        self.assertEqual(vc.LaserPlane.from_payload(bent.to_payload()), bent)
        flat = vc.LaserPlane(normal_xyz=(0.0, 1.0, 0.0), distance=-0.06)
        self.assertNotIn("bend", flat.to_payload())
        self.assertEqual(vc.LaserPlane.from_payload(flat.to_payload()), flat)

    def test_measuring_follows_the_bent_sheet(self) -> None:
        plane = bent_plane()
        rays = np.array([[-0.3, 0.2, 1.0], [0.0, 0.2, 1.0], [0.3, 0.2, 1.0]])
        points = plane.intersect(np.zeros(3), rays)
        self.assertEqual(points.shape, (3, 3))
        np.testing.assert_allclose(plane.point_distance(points), 0.0, atol=1e-12)
        q = points - np.array(APEX)
        height = BEND_RAD * (np.linalg.norm(q, axis=1) - q[:, 2])
        np.testing.assert_allclose(points[:, 1] - 0.06, height, atol=1e-12)
        self.assertGreater(height[0], 1e-4)

        flat = vc.LaserPlane(plane.normal_xyz, plane.distance)
        np.testing.assert_allclose(
            flat.intersect(np.zeros(3), rays)[:, 1], 0.06, atol=1e-12
        )
        one = plane.intersect(np.zeros(3), rays[0])
        np.testing.assert_array_equal(one, points[0])

    def test_a_ray_that_misses_is_nan(self) -> None:
        plane = bent_plane()
        self.assertTrue(np.isnan(plane.intersect(np.zeros(3), [0.0, -0.2, 1.0])).all())
        with self.assertRaises(ValueError):
            plane.intersect(np.zeros((2, 3)), [[0.0, 0.2, 1.0]])

    def test_an_invalid_bend_is_refused(self) -> None:
        plane = bent_plane()
        assert plane.bend is not None
        plane.bend.bend_rad = 0.5
        with self.assertRaises(TypeError):
            plane.point_distance([0.0, 0.0, 0.0])

    def test_the_configs_carry_the_option(self) -> None:
        for optimize, config in (
            (vc.PlaneOptimizeConfig, vc.RigLaserlineDeviceConfig),
            (vc.DeviceOptimizeConfig, vc.LaserlineDeviceConfig),
        ):
            self.assertFalse(optimize().estimate_bend)
            cfg = config(optimize=optimize(estimate_bend=True))
            self.assertIs(cfg.to_payload()["optimize"]["estimate_bend"], True)
            restored = config.from_mapping({"optimize": {"estimate_bend": True}})
            self.assertTrue(restored.optimize.estimate_bend)


if __name__ == "__main__":
    unittest.main()
