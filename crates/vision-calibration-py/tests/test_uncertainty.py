from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import vision_calibration as vc
from _fixtures import planar_calibration_dataset


def _available_payload() -> dict:
    return {
        "status": "available",
        "labels": ["fx", "cx"],
        "covariance": [[4.0, -1.2], [-1.2, 1.0]],
        "views": [{"view": 0, "labels": ["cam_se3_target.tz"], "covariance": [[1e-8]]}],
        "fixed": ["k3"],
        "noise": [{"kind": "reprojection", "sigma": 0.2, "count": 400}],
        "num_residuals": 400,
        "dof": 380,
    }


class ParameterUncertaintyParsingTest(unittest.TestCase):
    def test_available_payload_reads_std_dev_and_correlation(self) -> None:
        u = vc.ParameterCovariance.from_payload(_available_payload())
        self.assertTrue(u.available)
        self.assertAlmostEqual(u.std_dev("fx"), 2.0)
        self.assertAlmostEqual(u.correlation("fx", "cx"), -0.6)
        self.assertEqual(u.fixed, ["k3"])
        self.assertEqual(u.views[0].labels, ["cam_se3_target.tz"])
        self.assertEqual(u.noise[0].kind, "reprojection")
        with self.assertRaises(KeyError):
            u.std_dev("k3")

    def test_a_custom_family_is_read_by_its_name(self) -> None:
        payload = _available_payload()
        payload["noise"].append({"kind": {"custom": "range"}, "sigma": 1e-4, "count": 3})
        u = vc.ParameterCovariance.from_payload(payload)
        self.assertEqual([n.kind for n in u.noise], ["reprojection", "range"])

    def test_unavailable_payload_keeps_the_reason(self) -> None:
        u = vc.ParameterCovariance.from_payload(
            {
                "status": "unavailable",
                "reason": {"kind": "rank_deficient", "unobservable": ["cx", "cy"]},
            }
        )
        self.assertFalse(u.available)
        self.assertEqual(u.reason, "rank_deficient")
        self.assertEqual(u.reason_labels, ["cx", "cy"])
        with self.assertRaises(ValueError):
            u.std_dev("fx")

    def test_missing_payload_is_not_computed(self) -> None:
        u = vc.ParameterCovariance.from_payload(None)
        self.assertFalse(u.available)
        self.assertEqual(u.reason, "not_computed")


class LaserResultUncertaintyTest(unittest.TestCase):
    def test_rig_laserline_noise_names_its_camera(self) -> None:
        plane = {"normal": [0.0, 0.0, 1.0], "distance": -0.3}
        stats = {
            "mean_reproj_error": 0.1,
            "mean_laser_error": 0.2,
            "per_view_reproj_errors": [0.1],
            "per_view_laser_errors": [0.2],
        }
        uncertainty = {
            "status": "available",
            "labels": ["cam0.plane.d", "cam1.plane.d"],
            "covariance": [[1e-8, 0.0], [0.0, 4e-8]],
            "views": [],
            "fixed": ["cam0.fx", "cam1.fx"],
            "noise": [
                {"kind": "laser_line", "sigma": 0.2, "count": 60, "camera": 0},
                {"kind": "laser_line", "sigma": 0.3, "count": 60, "camera": 1},
            ],
            "num_residuals": 120,
            "dof": 118,
        }
        result = vc.RigLaserlineDeviceExport.from_payload(
            {
                "schema_version": 1,
                "laser_planes_rig": [plane, plane],
                "laser_planes_cam": [plane, plane],
                "per_cam_stats": [stats, stats],
                "uncertainty": uncertainty,
            }
        )
        self.assertAlmostEqual(result.uncertainty.std_dev("cam1.plane.d"), 2e-4)
        self.assertEqual([n.camera for n in result.uncertainty.noise], [0, 1])
        shared = vc.ParameterCovariance.from_payload(_available_payload())
        self.assertIsNone(shared.noise[0].camera)
        # An export written without the residual type reads as None.
        self.assertIsNone(result.laser_residual_type)
        named = vc.RigLaserlineDeviceExport.from_payload(
            {
                "schema_version": 1,
                "laser_planes_rig": [plane],
                "laser_planes_cam": [plane],
                "per_cam_stats": [stats],
                "laser_residual_type": "point_to_plane",
            }
        )
        self.assertEqual(named.laser_residual_type, "point_to_plane")


class ResultUncertaintyTest(unittest.TestCase):
    def test_planar_result_carries_the_covariance(self) -> None:
        result = vc.planar_intrinsics.run_calibration(
            planar_calibration_dataset(8), vc.PlanarIntrinsicsConfig()
        )
        u = result.uncertainty
        self.assertTrue(u.available, u.reason)
        self.assertEqual(u.labels[:4], ["fx", "fy", "cx", "cy"])
        self.assertIn("k3", u.fixed)
        self.assertTrue(math.isfinite(u.std_dev("fx")))
        self.assertLessEqual(abs(u.correlation("fx", "fy")), 1.0)
        self.assertEqual(len(u.views), 8)

    def test_second_order_prediction_parses(self) -> None:
        payload = _available_payload()
        payload["second_order"] = {
            "max_scatter_ratio": 2.9,
            "nees_ratio": 1.6,
            "combination": [
                {"label": "cam1.cam_se3_rig.ry", "weight": 1.0},
                {"label": "cam0.cx", "weight": -0.7},
            ],
        }
        u = vc.ParameterCovariance.from_payload(payload)
        assert u.second_order is not None
        self.assertEqual(u.second_order.max_scatter_ratio, 2.9)
        self.assertEqual(u.second_order.nees_ratio, 1.6)
        self.assertEqual(
            [(t.label, t.weight) for t in u.second_order.combination],
            [("cam1.cam_se3_rig.ry", 1.0), ("cam0.cx", -0.7)],
        )
        self.assertIsNone(vc.ParameterCovariance.from_payload(_available_payload()).second_order)

    def test_scheimpflug_reports_the_tilt_principal_point_degeneracy(self) -> None:
        # The fixture camera has no tilt, and its views do not separate a
        # sensor tilt from a principal-point shift: the result names them
        # instead of reporting a meaningless covariance.
        result = vc.planar_intrinsics.run_calibration(
            planar_calibration_dataset(8),
            vc.PlanarIntrinsicsConfig(
                camera=vc.CameraConfig(model=vc.CameraModelSpec(sensor="scheimpflug"))
            ),
        )
        u = result.uncertainty
        self.assertFalse(u.available)
        self.assertEqual(u.reason, "rank_deficient")
        self.assertIn("tilt_y", u.reason_labels)
        self.assertIn("cx", u.reason_labels)


    def test_rig_result_names_each_camera(self) -> None:
        # The committed stereo observations (two cameras, 20 views).
        path = Path(__file__).resolve().parents[3] / "regression/observations/stereo_rig.json"
        payload = json.loads(path.read_text(encoding="utf-8"))["input"]
        dataset = vc.RigExtrinsicsInput(
            num_cameras=payload["num_cameras"],
            views=[
                vc.RigExtrinsicsView(
                    cameras=[
                        None
                        if cam is None
                        else vc.Observation(points_3d=cam["points_3d"], points_2d=cam["points_2d"])
                        for cam in view["obs"]["cameras"]
                    ]
                )
                for view in payload["views"]
            ],
        )
        result = vc.rig_extrinsics.run_calibration(dataset)
        u = result.uncertainty
        self.assertTrue(u.available, u.reason)
        # The final rig solve refines the intrinsics by default, so each
        # camera has a projection map.
        projection = vc.projection_uncertainty(result, (1024, 576), camera=1)
        self.assertGreater(projection.max, 0.0)
        self.assertIn("cam1.cam_se3_rig.tx", u.labels)
        self.assertIn("cam0.cam_se3_rig", u.fixed)
        self.assertLess(u.std_dev("cam1.cam_se3_rig.tx"), 1e-3)
        self.assertEqual(len(u.views), 20)
        self.assertEqual(u.views[0].labels[0], "rig_se3_target.rx")


class ProjectionUncertaintyTest(unittest.TestCase):
    def test_planar_result_maps_the_image(self) -> None:
        result = vc.planar_intrinsics.run_calibration(
            planar_calibration_dataset(8), vc.PlanarIntrinsicsConfig()
        )
        p = vc.projection_uncertainty(result, (1280, 720))
        self.assertEqual(p.image_size, (1280, 720))
        self.assertEqual(len(p.sigma), p.columns * p.rows)
        self.assertEqual(len(p.grid()), p.rows)
        self.assertTrue(all(s is not None and math.isfinite(s) for s in p.sigma))
        self.assertLessEqual(p.center, p.max)
        # The export dict gives the same map.
        self.assertEqual(vc.projection_uncertainty(result.export, (1280, 720)), p)

    def test_a_camera_without_covariance_is_a_value_error(self) -> None:
        result = vc.planar_intrinsics.run_calibration(
            planar_calibration_dataset(8), vc.PlanarIntrinsicsConfig()
        )
        with self.assertRaises(ValueError):
            vc.projection_uncertainty(result, (1280, 720), camera=1)
        unavailable = dict(result.export, uncertainty={"status": "unavailable", "reason": {"kind": "not_computed"}})
        with self.assertRaises(ValueError):
            vc.projection_uncertainty(unavailable, (1280, 720))


if __name__ == "__main__":
    unittest.main()
