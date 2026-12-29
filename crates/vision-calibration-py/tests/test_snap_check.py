"""A rig calibration against a fresh snap: the function and its classes."""

from __future__ import annotations

import json
import unittest

import numpy as np

import vision_calibration as vc
from test_rig_handeye_laserline import _eye_to_hand_config, _synthetic_dataset


class SnapCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dataset = _synthetic_dataset()
        cls.result = vc.rig_handeye_laserline.run_calibration(dataset, _eye_to_hand_config())
        cls.features = list(dataset.views[2].cameras)
        cls.laser = list(dataset.views[2].laser_pixels)

    def test_an_exact_snap_has_no_offset(self) -> None:
        check = vc.check_snap(self.result, self.features)
        self.assertEqual(check.reprojection.count, 70)
        self.assertLess(check.reprojection.max, 1e-3)
        self.assertEqual([c.camera for c in check.cameras], [0, 1])
        for camera in check.cameras:
            self.assertEqual((camera.features, camera.outliers), (35, 0))
            assert camera.reprojection is not None
            self.assertEqual(camera.reprojection.count, 35)
            assert isinstance(camera.offset, vc.MeasuredCameraOffset)
            self.assertLess(abs(camera.offset.height_m), 1e-6)
            self.assertLess(camera.offset.in_plane_m, 1e-6)
            self.assertIsInstance(camera.offset.rig_se3_target, vc.Pose)
        self.assertEqual((check.lines, check.crossings), ([], []))

    def test_a_moved_camera_is_seen(self) -> None:
        export = json.loads(json.dumps(self.result.export))
        export["cam_se3_rig"][1]["translation"][0] += 2e-4
        check = vc.check_snap(export, self.features)
        offsets = [c.offset for c in check.cameras]
        self.assertTrue(all(isinstance(o, vc.MeasuredCameraOffset) for o in offsets))
        # The features are centred on the target's origin, where the two own
        # poses differ by the motion. The shared pose lies elsewhere: it
        # also triangulates.
        first, second = (np.array(o.rig_se3_target.to_payload()["translation"]) for o in offsets)
        self.assertAlmostEqual(np.linalg.norm(second - first), 2e-4, delta=1e-7)
        self.assertGreater(max(abs(o.height_m) for o in offsets), 1e-4)

    def test_the_laser_lines_are_measured(self) -> None:
        check = vc.check_snap(self.result, self.features, self.laser)
        snap = vc.laser_snap(self.result, 2)
        self.assertEqual([line.camera for line in check.lines], [0, 1])
        for line, expected in zip(check.lines, snap.lines):
            self.assertEqual(line.height_m.shape, expected.height_m.shape)
            self.assertLess(abs(line.height_m - expected.height_m).max(), 1e-6)
        one = vc.check_snap(self.result, self.features, [None, self.laser[1]])
        self.assertEqual([line.camera for line in one.lines], [1])

    def test_a_camera_without_an_offset_says_why(self) -> None:
        check = vc.check_snap(self.result, [self.features[0], None])
        self.assertEqual(check.cameras[0].offset, vc.NoCameraOffset("only_camera"))
        self.assertEqual(check.cameras[1].offset, vc.NoCameraOffset("too_few_features"))
        self.assertIsNone(check.cameras[1].reprojection)
        # An image without a target gives an empty detection.
        empty = vc.Observation(points_3d=[], points_2d=[])
        same = vc.check_snap(self.result, [self.features[0], empty])
        self.assertEqual(same.cameras, check.cameras)
        self.assertEqual(check.cameras[1].features, 0)

    def test_bad_input_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            vc.check_snap(self.result, self.features[:1])
        with self.assertRaises(ValueError):
            vc.check_snap(self.result, [None, None])
        with self.assertRaises(ValueError):
            vc.check_snap(self.result, self.features, [None])
        with self.assertRaises(ValueError):
            vc.check_snap(self.result, self.features, options=vc.SnapCheckOptions(min_features=3))
        with self.assertRaises(ValueError):
            vc.check_snap(self.result, self.features, options=vc.SnapCheckOptions(min_features=36))


if __name__ == "__main__":
    unittest.main()
