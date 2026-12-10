"""The session API: every problem type driven step by step.

The inputs are the committed, image-free observations of the regression
suite (``regression/observations``) and the synthetic planar fixture.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from typing import Any

import vision_calibration as vc
from vision_calibration import (
    laserline_device,
    planar_intrinsics,
    rig_extrinsics,
    rig_handeye,
    rig_handeye_laserline,
    rig_laserline_device,
    single_cam_handeye,
)

from _fixtures import fisheye_calibration_dataset, planar_calibration_dataset, run_payload

OBSERVATIONS = Path(__file__).resolve().parents[3] / "regression/observations"


def observation(name: str) -> Any:
    """The input payload of a committed regression observation."""
    return json.loads((OBSERVATIONS / f"{name}.json").read_text(encoding="utf-8"))["input"]


def laserline_input() -> dict[str, Any]:
    """The synthetic laserline device input; its observation file stores the
    views as a bare list."""
    return {"views": observation("synth_laserline")}


def rig_handeye_input() -> dict[str, Any]:
    """The rig hand-eye part of the synthetic joint laser scene."""
    joint = observation("synth_rig_handeye_laserline")
    return {
        "num_cameras": joint["num_cameras"],
        "views": [
            {"obs": {"cameras": v["obs"]["cameras"]}, "meta": v["meta"]}
            for v in joint["views"]
        ],
    }


class PlanarIntrinsicsSessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = planar_calibration_dataset()

    def test_steps_match_the_one_shot_run(self) -> None:
        session = vc.PlanarIntrinsicsSession()
        session.set_input(self.dataset)
        init = session.step_init()
        self.assertIsInstance(init, planar_intrinsics.IntrinsicsInitResult)
        self.assertEqual(len(init.cam_se3_target), 10)
        self.assertIsInstance(init.camera.sensor, vc.IdentitySensor)
        self.assertAlmostEqual(init.camera.intrinsics.fx, 800.0, delta=8.0)
        optimized = session.step_optimize()
        self.assertIsInstance(optimized, vc.IntrinsicsOptimizeResult)
        self.assertLess(optimized.mean_reproj_error, 1e-6)
        self.assertEqual(len(optimized.cam_se3_target), 10)
        self.assertAlmostEqual(optimized.camera.intrinsics.fx, 800.0, delta=1e-3)
        self.assertGreater(optimized.iterations, 0)
        self.assertIn(
            optimized.termination,
            ("sigma_step", "relative_step", "min_error", "no_accepted_step"),
        )
        result = session.export()
        reference = vc.planar_intrinsics.run_calibration(self.dataset)
        self.assertEqual(result.camera, reference.camera)
        self.assertEqual([e.operation for e in session.log], ["init", "optimize"])
        self.assertTrue(all(e.success for e in session.log))

    def test_a_fisheye_camera_calibrates_from_scratch(self) -> None:
        session = vc.PlanarIntrinsicsSession()
        session.set_input(fisheye_calibration_dataset())
        session.set_config(
            vc.PlanarIntrinsicsConfig(
                camera=vc.CameraConfig(
                    model=vc.CameraModelSpec(
                        projection="equidistant", distortion="kannala_brandt4"
                    )
                )
            )
        )
        init = session.step_init()
        self.assertIsInstance(init.camera.projection, vc.EquidistantProjection)
        self.assertIsInstance(init.camera.distortion, vc.KannalaBrandt4Distortion)
        self.assertAlmostEqual(init.camera.intrinsics.fx, 300.0, delta=3.0)
        session.step_optimize()
        camera = session.export().camera
        self.assertAlmostEqual(camera.intrinsics.fx, 300.0, delta=1e-3)
        self.assertAlmostEqual(camera.intrinsics.cy, 400.0, delta=1e-3)

    def test_step_options_override_the_config(self) -> None:
        session = vc.PlanarIntrinsicsSession()
        session.set_input(self.dataset)
        session.step_init(vc.IntrinsicsInitOptions(iterations=1))
        capped = session.step_optimize(vc.IntrinsicsOptimizeOptions(max_iters=1))
        self.assertLessEqual(capped.iterations, 1)
        self.assertIsNotNone(capped.termination)

    def test_seeded_init_takes_the_seed(self) -> None:
        session = vc.PlanarIntrinsicsSession()
        session.set_input(self.dataset)
        seed = planar_intrinsics.IntrinsicsManualInit(
            intrinsics=vc.PinholeIntrinsics(fx=790.0, fy=770.0, cx=630.0, cy=350.0)
        )
        init = session.step_init_with_seed(seed)
        self.assertEqual(
            init.camera.intrinsics, vc.PinholeIntrinsics(fx=790.0, fy=770.0, cx=630.0, cy=350.0)
        )
        notes = session.log[-1].notes or ""
        self.assertIn("manual", notes)
        session.step_optimize()
        self.assertAlmostEqual(session.export().camera.intrinsics.fx, 800.0, delta=1e-3)

    def test_filtering_clears_the_estimate(self) -> None:
        session = vc.PlanarIntrinsicsSession()
        session.set_input(self.dataset)
        session.run_calibration()
        self.assertTrue(session.has_output)
        filtered = session.step_filter(vc.IntrinsicsFilterOptions(max_reproj_error=1.0))
        self.assertIsInstance(filtered, planar_intrinsics.IntrinsicsFilterResult)
        self.assertEqual(filtered.views_kept + len(filtered.views_removed), 10)
        self.assertGreater(filtered.points_kept, 0)
        self.assertFalse(session.has_output)
        session.run_calibration_with_filtering()
        self.assertTrue(session.has_output)

    def test_session_state_round_trips(self) -> None:
        session = vc.PlanarIntrinsicsSession("bench A")
        self.assertIsNone(session.input)
        self.assertFalse(session.has_input)
        session.set_config(vc.PlanarIntrinsicsConfig(optimize=vc.PlanarOptimizeConfig(fix_poses=[0])))
        self.assertEqual(session.config.optimize.fix_poses, [0])
        session.set_input(self.dataset)
        session.run_calibration()
        first = session.export(notes="first")
        restored = vc.PlanarIntrinsicsSession.from_json(session.to_json())
        self.assertEqual(restored.metadata.description, "bench A")
        self.assertEqual(restored.metadata.problem_type, session.metadata.problem_type)
        self.assertEqual(restored.config.optimize.fix_poses, [0])
        self.assertTrue(restored.has_output)
        # JSON keeps every float to within an ulp.
        self.assertAlmostEqual(
            restored.export().camera.intrinsics.fx, first.camera.intrinsics.fx, places=9
        )
        self.assertEqual([r.notes for r in session.exports], ["first"])
        self.assertIsInstance(session.exports[0].export, vc.PlanarIntrinsicsExport)
        self.assertIsNotNone(session.output)
        session.reset()
        self.assertFalse(session.has_input)
        self.assertEqual(session.log, [])

    def test_errors_are_value_errors(self) -> None:
        session = vc.PlanarIntrinsicsSession()
        with self.assertRaises(ValueError):
            session.step_init()  # no input
        session.set_input(self.dataset)
        with self.assertRaises(ValueError):
            session.step_optimize()  # not initialized
        with self.assertRaises(ValueError):
            session.export()  # nothing computed
        with self.assertRaises(ValueError):
            session.step_init_with_seed(
                planar_intrinsics.IntrinsicsManualInit(
                    intrinsics=vc.PinholeIntrinsics(fx=math.nan, fy=1.0, cx=0.0, cy=0.0)
                )
            )
        with self.assertRaises(TypeError):
            session.step_init({"iteration": 3})  # misspelled option
        with self.assertRaises(ValueError):
            vc.SingleCamHandeyeSession.from_json(session.to_json())

    def test_a_scheimpflug_seed_on_an_untilted_camera_is_rejected(self) -> None:
        session = vc.PlanarIntrinsicsSession()
        session.set_input(self.dataset)
        seed = planar_intrinsics.IntrinsicsManualInit(
            intrinsics=vc.PinholeIntrinsics(fx=800.0, fy=780.0, cx=640.0, cy=360.0),
            sensor=vc.ScheimpflugSensor(tilt_x=0.01, tilt_y=0.0),
        )
        with self.assertRaises(ValueError):
            session.step_init_with_seed(seed)

    def test_a_distortion_seed_is_a_model_of_the_cameras_kind(self) -> None:
        intrinsics = vc.PinholeIntrinsics(fx=800.0, fy=780.0, cx=640.0, cy=360.0)
        session = vc.PlanarIntrinsicsSession()
        session.set_input(self.dataset)
        distortion = vc.BrownConradyDistortion(k1=-0.01, k2=0.0, k3=0.0, p1=0.0, p2=0.0, iters=8)
        init = session.step_init_with_seed(
            planar_intrinsics.IntrinsicsManualInit(intrinsics=intrinsics, distortion=distortion)
        )
        self.assertEqual(init.camera.distortion, distortion)

        wrong = vc.KannalaBrandt4Distortion(k1=0.0, k2=0.0, k3=0.0, k4=0.0, iters=8)
        with self.assertRaisesRegex(ValueError, "distortion"):
            session.step_init_with_seed(
                planar_intrinsics.IntrinsicsManualInit(intrinsics=intrinsics, distortion=wrong)
            )


class SingleCamHandeyeSessionTest(unittest.TestCase):
    def test_stages_match_the_one_shot_run(self) -> None:
        payload = observation("synth_handeye")
        session = vc.SingleCamHandeyeSession()
        session.set_input(payload)
        init = session.step_intrinsics_init()
        self.assertEqual(len(init.cam_se3_target), len(payload["views"]))
        optimized = session.step_intrinsics_optimize()
        self.assertLess(optimized.mean_reproj_error, 1.0)
        handeye = session.step_handeye_init(vc.HandeyeInitOptions(min_motion_angle_deg=5.0))
        self.assertIsInstance(handeye.handeye, vc.CameraEyeInHand)
        refined = session.step_handeye_optimize()
        result = session.export()
        self.assertAlmostEqual(result.mean_reproj_error, refined.mean_reproj_error, places=9)
        reference = run_payload("single_cam_handeye", payload)
        self.assertIsInstance(result.handeye, vc.CameraEyeInHand)
        self.assertEqual(result.handeye, reference.handeye)

    def test_every_closed_form_method_reaches_the_same_refinement(self) -> None:
        refined = {}
        for method in ("tsai_lenz", "park_martin", "daniilidis", "shah"):
            session = vc.SingleCamHandeyeSession()
            session.set_input(observation("synth_handeye"))
            session.step_intrinsics_init()
            session.step_intrinsics_optimize()
            init = session.step_handeye_init(vc.HandeyeInitOptions(method=method))
            self.assertIsInstance(init.handeye, vc.CameraEyeInHand)
            refined[method] = session.step_handeye_optimize().mean_reproj_error
        for method, err in refined.items():
            self.assertAlmostEqual(err, refined["tsai_lenz"], places=4, msg=method)

    def test_the_method_is_a_config_field(self) -> None:
        config = vc.SingleCamHandeyeConfig(handeye_init=vc.HandeyeInitConfig(method="shah"))
        self.assertEqual(config.to_payload()["handeye_init"]["method"], "shah")
        session = vc.SingleCamHandeyeSession()
        session.set_config(config)
        session.set_input(observation("synth_handeye"))
        session.step_intrinsics_init()
        session.step_intrinsics_optimize()
        self.assertIsInstance(session.step_handeye_init().handeye, vc.CameraEyeInHand)

    def test_seeding_the_hand_eye_with_its_estimate_keeps_it(self) -> None:
        session = vc.SingleCamHandeyeSession()
        session.set_input(observation("synth_handeye"))
        session.step_intrinsics_init()
        session.step_intrinsics_optimize()
        estimate = session.step_handeye_init()
        seeded = session.step_handeye_init_with_seed(
            single_cam_handeye.EyeInHandManualInit(
                gripper_se3_cam=estimate.handeye.gripper_se3_cam,
                base_se3_target=estimate.handeye.base_se3_target,
            )
        )
        self.assertEqual(seeded, estimate)

    def test_a_seed_of_the_other_mode_is_rejected(self) -> None:
        session = vc.SingleCamHandeyeSession()
        session.set_input(observation("synth_handeye"))
        session.step_intrinsics_init()
        session.step_intrinsics_optimize()
        with self.assertRaises(ValueError):
            session.step_handeye_init_with_seed(single_cam_handeye.EyeToHandManualInit())


class RigExtrinsicsSessionTest(unittest.TestCase):
    def test_stages_match_the_one_shot_run(self) -> None:
        payload = observation("synth_rig")
        config = vc.RigExtrinsicsConfig(rig=vc.RigConfig(refine_intrinsics=True))
        session = vc.RigExtrinsicsSession()
        session.set_input(payload)
        session.set_config(config)
        init = session.step_intrinsics_init_all()
        self.assertEqual(len(init.cameras), 2)
        self.assertEqual(len(init.cam_se3_target), len(payload["views"]))
        session.step_intrinsics_optimize_all()
        rig = session.step_rig_init()
        self.assertEqual(len(rig.initial_cam_se3_rig), 2)
        refined = session.step_rig_optimize(vc.RigOptimizeOptions(max_iters=100))
        self.assertLess(refined.mean_reproj_error, 1.0)
        reference = run_payload("rig_extrinsics", payload, config.to_payload())
        self.assertEqual(session.export().cam_se3_rig, reference.cam_se3_rig)

    def test_robust_pose_averaging_reaches_the_rig_init(self) -> None:
        payload = observation("synth_rig")
        robust = vc.RobustMeanOptions(math.radians(2.0), 0.005)
        bad = vc.RigConfig(pose_averaging=vc.RobustMeanOptions(0.0, 0.005))
        with self.assertRaises(ValueError):  # checked before any step
            vc.RigExtrinsicsSession().set_config(vc.RigExtrinsicsConfig(rig=bad))

        def rig_init(config: vc.RigExtrinsicsConfig, options: Any = None) -> Any:
            session = vc.RigExtrinsicsSession()
            session.set_input(payload)
            session.set_config(config)
            session.step_intrinsics_init_all()
            session.step_intrinsics_optimize_all()
            return session.step_rig_init(options)

        mean = rig_init(vc.RigExtrinsicsConfig())
        robust_config = vc.RigExtrinsicsConfig(rig=vc.RigConfig(pose_averaging=robust))
        self.assertEqual(
            rig_init(robust_config, vc.RigInitOptions(pose_averaging=vc.MeanPoseAveraging())),
            mean,
        )
        robust_init = rig_init(robust_config)
        self.assertEqual(
            rig_init(vc.RigExtrinsicsConfig(), vc.RigInitOptions(pose_averaging=robust)),
            robust_init,
        )
        self.assertEqual(len(robust_init.initial_cam_se3_rig), 2)

    def test_seeded_rig_init_is_the_seed(self) -> None:
        session = vc.RigExtrinsicsSession()
        session.set_input(observation("synth_rig"))
        intrinsics = session.step_intrinsics_init_all()
        seeded = session.step_intrinsics_init_all_with_seed(
            rig_extrinsics.RigIntrinsicsManualInit(
                per_cam_intrinsics=[c.intrinsics for c in intrinsics.cameras]
            )
        )
        self.assertEqual(
            [c.intrinsics for c in seeded.cameras], [c.intrinsics for c in intrinsics.cameras]
        )
        session.step_intrinsics_optimize_all()
        rig = session.step_rig_init()
        again = session.step_rig_init_with_seed(
            rig_extrinsics.RigManualInit(
                poses=rig_extrinsics.RigPoses(
                    cam_se3_rig=rig.initial_cam_se3_rig,
                    rig_se3_target=rig.initial_rig_se3_target,
                )
            )
        )
        self.assertEqual(again, rig)
        with self.assertRaises(ValueError):  # one pose per camera
            session.step_rig_init_with_seed(
                rig_extrinsics.RigManualInit(
                    poses=rig_extrinsics.RigPoses(
                        cam_se3_rig=rig.initial_cam_se3_rig[:1],
                        rig_se3_target=rig.initial_rig_se3_target,
                    )
                )
            )


class TargetCoverSessionTest(unittest.TestCase):
    def test_a_cover_is_not_invented_on_a_plain_rig(self) -> None:
        # The synthetic rig has no cover: the estimate is zero within its
        # stated standard deviation, and the export says what was modelled.
        config = vc.RigExtrinsicsConfig()
        config.target.cover = vc.TargetCoverSpec.estimated(0.0)
        session = vc.RigExtrinsicsSession()
        session.set_input(observation("synth_rig"))
        session.set_config(config)
        session.run_calibration()
        export = session.export()
        assert export.target_cover is not None
        self.assertEqual(export.target_cover.refractive_index, 1.5)
        sigma = export.uncertainty.std_dev("target.cover_thickness")
        self.assertLess(abs(export.target_cover.thickness_m), 3.0 * sigma)

    def test_planar_intrinsics_refuses_an_estimated_cover(self) -> None:
        config = vc.PlanarIntrinsicsConfig()
        config.target.cover = vc.TargetCoverSpec.estimated(0.0)
        with self.assertRaises(ValueError):
            vc.PlanarIntrinsicsSession().set_config(config)


class BlurShiftSessionTest(unittest.TestCase):
    def test_features_without_a_blur_are_refused(self) -> None:
        # The synthetic rig's features carry no blur: a blur shift is
        # refused before any work, naming the camera.
        config = vc.RigExtrinsicsConfig()
        config.target.blur_shift = vc.BlurShiftConfig()
        session = vc.RigExtrinsicsSession()
        session.set_input(observation("synth_rig"))
        session.set_config(config)
        with self.assertRaisesRegex(ValueError, "camera 0"):
            session.run_calibration()


class RigHandeyeSessionTest(unittest.TestCase):
    def test_three_stages_run(self) -> None:
        session = vc.RigHandeyeSession()
        session.set_input(rig_handeye_input())
        session.step_intrinsics_init_all()
        intrinsics = session.step_intrinsics_optimize_all()
        self.assertEqual(len(intrinsics.per_cam_reproj_errors), 2)
        self.assertEqual(len(intrinsics.per_cam_terminations), 2)
        self.assertTrue(all(t is not None for t in intrinsics.per_cam_terminations))
        session.step_rig_init()
        rig = session.step_rig_optimize()
        self.assertEqual(len(rig.cam_se3_rig), 2)
        self.assertIsNotNone(rig.termination)
        handeye = session.step_handeye_init()
        self.assertIsInstance(handeye.handeye, vc.RigEyeInHand)
        reseeded = session.step_handeye_init_with_seed(
            rig_handeye.EyeInHandManualInit(
                gripper_se3_rig=handeye.handeye.gripper_se3_rig,
                base_se3_target=handeye.handeye.base_se3_target,
            )
        )
        self.assertEqual(reseeded, handeye)
        with self.assertRaises(ValueError):
            session.step_handeye_init_with_seed(rig_handeye.EyeToHandManualInit())
        refined = session.step_handeye_optimize()
        self.assertGreater(refined.final_cost, 0.0)
        self.assertNotIn(refined.termination, (None, "max_iters"))
        result = session.export()
        self.assertIsInstance(result.handeye, vc.RigEyeInHand)
        self.assertLess(result.mean_reproj_error, 1.0)


class LaserlineDeviceSessionTest(unittest.TestCase):
    def test_steps_match_the_one_shot_run(self) -> None:
        payload = laserline_input()
        session = vc.LaserlineDeviceSession()
        session.set_input(payload)
        init = session.step_init(vc.DeviceInitOptions(iterations=2))
        self.assertIsNotNone(init.plane_rmse)
        optimized = session.step_optimize(vc.DeviceOptimizeOptions(max_iters=60))
        self.assertLess(optimized.mean_reproj_error, 1.0)
        self.assertEqual(len(optimized.per_view_laser_errors), len(payload["views"]))
        result = session.export()
        reference = run_payload("laserline_device", payload)
        self.assertEqual(result.laser_plane, reference.laser_plane)

    def test_a_seeded_plane_has_no_fit_rmse(self) -> None:
        session = vc.LaserlineDeviceSession()
        session.set_input(laserline_input())
        init = session.step_init()
        seeded = session.step_init_with_seed(laserline_device.DeviceManualInit(laser_plane=init.laser_plane))
        self.assertIsNone(seeded.plane_rmse)
        self.assertEqual(seeded.laser_plane, init.laser_plane)


class RigLaserlineDeviceSessionTest(unittest.TestCase):
    def test_planes_fit_against_an_upstream_rig(self) -> None:
        # The upstream rig: the rig stage of the joint scene's hand-eye part.
        handeye = vc.RigHandeyeSession()
        handeye.set_input(rig_handeye_input())
        handeye.step_intrinsics_init_all()
        cameras = handeye.step_intrinsics_optimize_all().cameras
        handeye.step_rig_init()
        rig = handeye.step_rig_optimize()
        joint = observation("synth_rig_handeye_laserline")
        payload = {
            "dataset": {
                "num_cameras": joint["num_cameras"],
                "views": [
                    {"cameras": v["obs"]["cameras"], "laser_pixels": v["obs"]["laser_pixels"]}
                    for v in joint["views"]
                ],
            },
            "upstream": vc.RigUpstreamCalibration(
                cameras=[c.to_payload() for c in cameras],
                cam_se3_rig=rig.cam_se3_rig,
                rig_se3_target=rig.rig_se3_target,
            ).to_payload(),
        }
        session = vc.RigLaserlineDeviceSession()
        session.set_input(payload)
        init = session.step_init()
        self.assertEqual(len(init.laser_planes_cam), 2)
        self.assertTrue(all(rmse is not None for rmse in init.plane_rmse))
        optimized = session.step_optimize()
        self.assertEqual(len(optimized.laser_planes_rig), 2)
        self.assertEqual(len(optimized.per_cam_stats), 2)
        self.assertGreaterEqual(optimized.mean_reproj_error, 0.0)
        planes = session.export().laser_planes_cam
        self.assertEqual(len(planes), 2)
        # Seeded with its own optimum, the solve stays at it: a solve ends
        # within 0.01 of its sigma (about 2e-6 m here) of the minimum, and
        # the restart moves the distance by about 1e-7 m.
        seeded_init = session.step_init_with_seed(
            rig_laserline_device.PlaneManualInit(laser_planes_cam=planes)
        )
        self.assertEqual(seeded_init.plane_rmse, [None, None])
        session.step_optimize(vc.PlaneOptimizeOptions(max_iters=30))
        for seeded, plane in zip(session.export().laser_planes_cam, planes):
            self.assertAlmostEqual(seeded.distance, plane.distance, delta=5e-7)


    def test_the_upstream_covariance_reaches_the_planes(self) -> None:
        handeye = vc.RigHandeyeSession()
        handeye.set_input(rig_handeye_input())
        handeye.run_calibration()
        export = handeye.export()
        upstream = vc.rig_upstream_calibration(export, export.rig_se3_target)
        assert upstream.uncertainty is not None
        self.assertEqual(upstream.uncertainty["status"], "available")
        joint = observation("synth_rig_handeye_laserline")
        payload = {
            "dataset": {
                "num_cameras": joint["num_cameras"],
                "views": [
                    {"cameras": v["obs"]["cameras"], "laser_pixels": v["obs"]["laser_pixels"]}
                    for v in joint["views"]
                ],
            },
            "upstream": upstream.to_payload(),
        }
        session = vc.RigLaserlineDeviceSession()
        session.set_input(payload)
        session.run_calibration()
        uncertainty = session.export().uncertainty
        self.assertTrue(uncertainty.available)
        # The cameras' parameters are listed with the planes, correlated.
        self.assertIn("cam0.fx", uncertainty.labels)
        self.assertNotEqual(uncertainty.correlation("cam0.fx", "cam0.plane.d"), 0.0)
        self.assertNotIn("cam0.fx", uncertainty.fixed)


class RigHandeyeLaserlineSessionTest(unittest.TestCase):
    def test_run_matches_the_one_shot_run(self) -> None:
        payload = observation("synth_rig_handeye_laserline")
        session = vc.RigHandeyeLaserlineSession()
        session.set_input(payload)
        session.run_calibration()
        result = session.export()
        reference = run_payload("rig_handeye_laserline", payload)
        self.assertEqual(result.cam_se3_rig, reference.cam_se3_rig)
        self.assertEqual(len(result.laser_planes_rig), 2)

    def _rig_handeye_export(self, payload: Any, config: vc.RigHandeyeConfig) -> vc.RigHandeyeExport:
        """The rig hand-eye stage of the same views, run on its own."""
        rig = vc.RigHandeyeSession()
        rig.set_input(
            {
                "num_cameras": payload["num_cameras"],
                "views": [
                    {"meta": v["meta"], "obs": {"cameras": v["obs"]["cameras"]}}
                    for v in payload["views"]
                ],
            }
        )
        rig.set_config(config)
        rig.run_calibration()
        return rig.export()

    def test_seeded_with_a_separate_rig_handeye_run_matches_the_run(self) -> None:
        payload = observation("synth_rig_handeye_laserline")
        session = vc.RigHandeyeLaserlineSession()
        session.set_input(payload)
        session.run_calibration()
        unseeded = session.export()

        seeded = vc.RigHandeyeLaserlineSession()
        seeded.set_input(payload)
        rig_export = self._rig_handeye_export(payload, seeded.config.handeye)
        seeded.run_calibration_with_seed(
            rig_handeye_laserline.JointManualInit(rig_handeye=rig_export)
        )
        self.assertEqual(seeded.export().export, unseeded.export)

        # Planes alone: the joint solve reaches the same optimum.
        planes = vc.RigHandeyeLaserlineSession()
        planes.set_input(payload)
        planes.run_calibration_with_seed(
            rig_handeye_laserline.JointManualInit(laser_planes_cam=unseeded.laser_planes_cam)
        )
        for plane, reference in zip(planes.export().laser_planes_cam, unseeded.laser_planes_cam):
            self.assertAlmostEqual(plane.distance, reference.distance, places=6)

    def test_a_seed_that_does_not_fit_raises_value_error(self) -> None:
        payload = observation("synth_rig_handeye_laserline")
        session = vc.RigHandeyeLaserlineSession()
        session.set_input(payload)
        plane = vc.LaserPlane(normal_xyz=(0.0, 0.0, 1.0), distance=-0.3)
        with self.assertRaisesRegex(ValueError, "laser_planes_cam"):
            session.run_calibration_with_seed(rig_handeye_laserline.JointManualInit(laser_planes_cam=[plane]))
        self.assertFalse(session.has_output)


if __name__ == "__main__":
    unittest.main()
