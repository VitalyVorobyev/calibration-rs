"""Config-payload schema tests for the calibration configs (no solver).

These pin the ``to_payload()`` shape of non-default configs to what the Rust
``serde`` derives expect, and check that ``from_mapping`` rejects a key Rust
does not have. The failure mode they guard against is silent drift: a
mis-named Python payload key must not be ignored so that the field falls back
to its Rust default — a wrong result with no error.

The default payload of each problem config is compared whole with the Rust
default in ``test_config_defaults.py``.
"""

from __future__ import annotations

import typing
import unittest

import vision_calibration as vc
import vision_calibration.types as vc_types


class DistortionModelSchemaTest(unittest.TestCase):
    def test_distortion_model_literal_matches_serde_snake_case(self) -> None:
        # `DistortionKind` is `#[serde(rename_all = "snake_case")]`; the Python
        # Literal must carry exactly the serde spellings.
        self.assertEqual(
            set(typing.get_args(vc_types.DistortionKind)),
            {
                "none",
                "brown_conrady5",
                "rational8",
                "thin_prism9",
                "division1",
                "kannala_brandt4",
            },
        )

    def test_init_has_no_tangential_setting(self) -> None:
        # The camera's fix lists decide the linear stage's tangential terms.
        with self.assertRaises(ValueError):
            vc.IntrinsicsInitConfig.from_mapping({"fix_tangential": True})

    def test_hold_fixed_k1_k2_is_written_only_when_on(self) -> None:
        # Off is the default and leaves the payload as it was before the
        # flag; a payload without the key reads the flag off.
        default = vc.IntrinsicsInitConfig()
        self.assertEqual(default.to_payload(), {"iterations": 2, "fix_k3": True})
        self.assertFalse(
            vc.IntrinsicsInitConfig.from_mapping({"iterations": 2, "fix_k3": True}).hold_fixed_k1_k2
        )
        on = vc.IntrinsicsInitConfig(hold_fixed_k1_k2=True)
        payload = on.to_payload()
        self.assertIs(payload["hold_fixed_k1_k2"], True)
        self.assertTrue(vc.IntrinsicsInitConfig.from_mapping(payload).hold_fixed_k1_k2)
        # It survives the round-trip of a whole problem config.
        cfg = vc.PlanarIntrinsicsConfig(intrinsics_init=on)
        restored = vc.PlanarIntrinsicsConfig.from_mapping(cfg.to_payload())
        self.assertTrue(restored.intrinsics_init.hold_fixed_k1_k2)

    def test_planar_distortion_roundtrips_each_model(self) -> None:
        for model in ("none", "brown_conrady5", "rational8", "thin_prism9", "division1"):
            cfg = vc.PlanarIntrinsicsConfig(
                camera=vc.CameraConfig(model=vc.CameraModelSpec(distortion=model))  # type: ignore[arg-type]
            )
            payload = cfg.to_payload()
            self.assertEqual(payload["camera"]["model"]["distortion"], model)
            restored = vc.PlanarIntrinsicsConfig.from_mapping(payload)
            self.assertEqual(restored.camera.model.distortion, model)

    def test_camera_fix_payload_omits_unset_slots(self) -> None:
        fix = vc.CameraFix(distortion=["k1"], sensor=[])
        self.assertEqual(fix.to_payload(), {"distortion": ["k1"], "sensor": []})
        self.assertEqual(vc.CameraFix.from_payload(fix.to_payload()).to_payload(), fix.to_payload())

    def test_camera_config_rejects_unknown_fields(self) -> None:
        with self.assertRaises(ValueError):
            vc.CameraConfig.from_payload({"bogus": 1})
        with self.assertRaises(ValueError):
            vc.CameraModelSpec.from_payload({"bogus": 1})
        with self.assertRaises(ValueError):
            vc.CameraFix.from_payload({"bogus": []})
        with self.assertRaises(ValueError):
            vc.PlanarIntrinsicsConfig.from_mapping({"distortion_model": "none"})


class RigCameraConfigSchemaTest(unittest.TestCase):
    def test_camera_override_payload_shape(self) -> None:
        override = vc.CameraOverride(
            camera=1,
            model=vc.CameraModelSpec(sensor="scheimpflug"),
            fix=vc.CameraFix(sensor=["tilt_y"]),
        )
        self.assertEqual(
            override.to_payload(),
            {
                "camera": 1,
                "model": {
                    "projection": "pinhole",
                    "distortion": "brown_conrady5",
                    "sensor": "scheimpflug",
                },
                "fix": {"sensor": ["tilt_y"]},
            },
        )

    def test_rig_extrinsics_overrides_roundtrip(self) -> None:
        cfg = vc.RigExtrinsicsConfig(
            camera=vc.CameraConfig(model=vc.CameraModelSpec(distortion="none")),
            camera_overrides=[
                vc.CameraOverride(1, model=vc.CameraModelSpec(sensor="scheimpflug"))
            ],
        )
        cfg.rig.refine_sensor = False
        restored = vc.RigExtrinsicsConfig.from_mapping(cfg.to_payload())
        self.assertEqual(restored.to_payload(), cfg.to_payload())
        self.assertIsInstance(restored.camera_overrides[0], vc.CameraOverride)
        self.assertEqual(restored.camera_overrides[0].model.sensor, "scheimpflug")
        self.assertFalse(restored.rig.refine_sensor)

    def test_rig_handeye_overrides_roundtrip(self) -> None:
        cfg = vc.RigHandeyeConfig(
            camera_overrides=[vc.CameraOverride(0, fix=vc.CameraFix(distortion=["k1"]))]
        )
        cfg.handeye_optimize.refine_sensor = False
        restored = vc.RigHandeyeConfig.from_mapping(cfg.to_payload())
        self.assertEqual(restored.to_payload(), cfg.to_payload())
        self.assertFalse(restored.handeye_optimize.refine_sensor)

    def test_removed_sensor_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            vc.RigExtrinsicsConfig.from_mapping({"sensor": {"kind": "Pinhole"}})
        with self.assertRaises(ValueError):
            vc.HandeyeOptimizeConfig.from_mapping({"refine_scheimpflug": True})

    def test_camera_override_rejects_unknown_and_missing_fields(self) -> None:
        with self.assertRaises(ValueError):
            vc.CameraOverride.from_payload({"camera": 0, "bogus": 1})
        with self.assertRaises(ValueError):
            vc.CameraOverride.from_payload({"model": {}})


class SingleCameraConfigSchemaTest(unittest.TestCase):
    def test_single_cam_handeye_camera_roundtrips(self) -> None:
        cfg = vc.SingleCamHandeyeConfig(
            camera=vc.CameraConfig(
                model=vc.CameraModelSpec(distortion="division1", sensor="scheimpflug"),
                fix=vc.CameraFix(sensor=["tilt_y"]),
            )
        )
        restored = vc.SingleCamHandeyeConfig.from_mapping(cfg.to_payload())
        self.assertEqual(restored.to_payload(), cfg.to_payload())

    def test_laserline_device_camera_roundtrips_and_rejects_removed_fields(self) -> None:
        with self.assertRaises(ValueError):
            vc.LaserlineDeviceConfig.from_mapping({"sensor_init": {}})
        with self.assertRaises(ValueError):
            vc.DeviceOptimizeConfig.from_mapping({"fix_sensor": True})
        cfg = vc.LaserlineDeviceConfig(
            camera=vc.CameraConfig(model=vc.CameraModelSpec(sensor="scheimpflug"))
        )
        restored = vc.LaserlineDeviceConfig.from_mapping(cfg.to_payload())
        self.assertEqual(restored.to_payload(), cfg.to_payload())


class RigHandeyeLaserlineConfigSchemaTest(unittest.TestCase):
    def test_config_roundtrips_through_from_mapping(self) -> None:
        cfg = vc.RigHandeyeLaserlineConfig()
        restored = vc.RigHandeyeLaserlineConfig.from_mapping(cfg.to_payload())
        self.assertEqual(restored.to_payload(), cfg.to_payload())

    def test_ba_config_roundtrips_and_rejects_unknown_field(self) -> None:
        ba = vc.JointOptimizeConfig(
            reprojection_weight=2.0,
            laser_weight=5.0e3,
            fix=[vc.CameraFix(), vc.CameraFix(sensor=["tilt_x"])],
        )
        payload = ba.to_payload()
        self.assertEqual(payload["fix"], [{}, {"sensor": ["tilt_x"]}])
        restored = vc.JointOptimizeConfig.from_mapping(payload)
        self.assertEqual(restored.reprojection_weight, 2.0)
        self.assertEqual(restored.laser_weight, 5.0e3)
        self.assertEqual(restored.to_payload(), payload)
        with self.assertRaises(ValueError):
            vc.JointOptimizeConfig.from_mapping({"bogus": 1})
        with self.assertRaises(ValueError):
            vc.JointOptimizeConfig.from_mapping({"default_camera_fix": {}})

    def test_config_rejects_unknown_field(self) -> None:
        with self.assertRaises(ValueError):
            vc.RigHandeyeLaserlineConfig.from_mapping({"bogus": 1})


class RigLaserlineDeviceConfigSchemaTest(unittest.TestCase):
    def test_default_payload_roundtrips_and_rejects_unknown_fields(self) -> None:
        payload = vc.RigLaserlineDeviceConfig().to_payload()
        restored = vc.RigLaserlineDeviceConfig.from_mapping(payload)
        self.assertEqual(restored.to_payload(), payload)
        with self.assertRaises(ValueError):
            vc.RigLaserlineDeviceConfig.from_mapping({"laser_residual_type": "point_to_plane"})
        with self.assertRaises(ValueError):
            vc.PlaneOptimizeConfig.from_mapping({"bogus": 1})


class TargetCoverSchemaTest(unittest.TestCase):
    def test_cover_payload_matches_serde_and_roundtrips(self) -> None:
        config = vc.RigExtrinsicsConfig()
        self.assertNotIn("target", config.to_payload())
        config.target.cover = vc.TargetCoverSpec.estimated(0.0)
        payload = config.to_payload()
        self.assertEqual(
            payload["target"],
            {
                "cover": {
                    "thickness": {"kind": "estimate", "initial_m": 0.0},
                    "refractive_index": 1.5,
                }
            },
        )
        back = vc.RigExtrinsicsConfig.from_mapping(payload)
        self.assertEqual(back.target.cover, config.target.cover)
        stated = vc.TargetCoverSpec.from_payload(
            {"thickness": {"kind": "stated", "thickness_m": 0.0011}}
        )
        self.assertEqual(stated, vc.TargetCoverSpec.stated(0.0011))
        self.assertIsInstance(stated.thickness, vc.StatedCoverThickness)
        for cls in (vc.PlanarIntrinsicsConfig, vc.RigHandeyeConfig, vc.LaserlineDeviceConfig):
            cfg = cls.from_mapping({"target": {"cover": stated.to_payload()}})
            self.assertEqual(cfg.to_payload()["target"]["cover"], stated.to_payload())
        self.assertNotIn("target", vc.LaserlineDeviceConfig().to_payload())

    def test_the_laser_workflows_carry_the_cover(self) -> None:
        cover = {"thickness_m": 0.0015, "refractive_index": 1.5}
        upstream = vc.RigUpstreamCalibration.from_payload(
            {
                "cameras": [],
                "cam_se3_rig": [],
                "rig_se3_target": [],
                "target_cover": cover,
                "laser_scatter": "cover_top",
            }
        )
        assert upstream.target_cover is not None
        self.assertEqual(upstream.target_cover.thickness_m, 0.0015)
        self.assertEqual(upstream.laser_scatter, "cover_top")
        self.assertEqual(upstream.to_payload()["target_cover"], cover)
        self.assertEqual(upstream.to_payload()["laser_scatter"], "cover_top")
        upstream.target_cover = None
        upstream.laser_scatter = None
        self.assertNotIn("target_cover", upstream.to_payload())
        self.assertNotIn("laser_scatter", upstream.to_payload())
        # Where a laser line scatters on the cover: no default, one value.
        spec = vc.TargetCoverSpec.stated(0.0015, laser_scatter="cover_top")
        self.assertEqual(spec.to_payload()["laser_scatter"], "cover_top")
        self.assertEqual(vc.TargetCoverSpec.from_payload(spec.to_payload()), spec)
        self.assertNotIn("laser_scatter", vc.TargetCoverSpec.stated(0.0015).to_payload())
        with self.assertRaises(ValueError):
            vc.TargetCoverSpec.from_payload(
                {"thickness": {"kind": "stated", "thickness_m": 0.001}, "laser_scatter": "glass"}
            )

    def test_single_cam_handeye_cover_roundtrip(self) -> None:
        self.assertNotIn("target", vc.SingleCamHandeyeConfig().to_payload())
        cover = vc.TargetCoverSpec.stated(0.0015)
        cfg = vc.SingleCamHandeyeConfig.from_mapping({"target": {"cover": cover.to_payload()}})
        self.assertEqual(cfg.target.cover, cover)
        self.assertEqual(cfg.to_payload()["target"]["cover"], cover.to_payload())

    def test_documented_cover_snippets(self) -> None:
        """The cover snippets of the README and the book, as written there."""
        handeye = vc.SingleCamHandeyeConfig()
        handeye.target.cover = vc.TargetCoverSpec.stated(0.0015)
        self.assertEqual(
            handeye.to_payload()["target"]["cover"]["thickness"],
            {"kind": "stated", "thickness_m": 0.0015},
        )

        rig = vc.RigExtrinsicsConfig()
        rig.target.cover = vc.TargetCoverSpec.estimated(0.0)
        self.assertEqual(rig.to_payload()["target"]["cover"]["thickness"]["kind"], "estimate")

        device = vc.LaserlineDeviceConfig()
        device.target.cover = vc.TargetCoverSpec.stated(0.0015, laser_scatter="pattern")
        device.laser_apex = (0.0, 0.05, 0.0)
        payload = device.to_payload()
        self.assertEqual(payload["target"]["cover"]["laser_scatter"], "pattern")
        self.assertEqual(payload["laser_apex"], [0.0, 0.05, 0.0])

        joint = vc.RigHandeyeLaserlineConfig()
        joint.handeye.target.cover = vc.TargetCoverSpec.estimated(0.0, laser_scatter="pattern")
        joint.laserline.laser_apexes_cam = [(0.0, 0.05, 0.0), (0.0, -0.05, 0.0)]
        payload = joint.to_payload()
        self.assertEqual(payload["handeye"]["target"]["cover"]["laser_scatter"], "pattern")
        self.assertEqual(
            payload["laserline"]["laser_apexes_cam"], [[0.0, 0.05, 0.0], [0.0, -0.05, 0.0]]
        )

    def test_pattern_scatter_and_laser_apexes_roundtrip(self) -> None:
        spec = vc.TargetCoverSpec.stated(0.0015, laser_scatter="pattern")
        self.assertEqual(spec.to_payload()["laser_scatter"], "pattern")
        self.assertEqual(vc.TargetCoverSpec.from_payload(spec.to_payload()), spec)
        with self.assertRaises(ValueError):
            vc.TargetCoverSpec.from_payload(
                {"thickness": {"kind": "stated", "thickness_m": 0.001}, "laser_scatter": "glass"}
            )

        self.assertNotIn("laser_apex", vc.LaserlineDeviceConfig().to_payload())
        device = vc.LaserlineDeviceConfig.from_mapping(
            {"target": {"cover": spec.to_payload()}, "laser_apex": [0.01, -0.02, 0.003]}
        )
        self.assertEqual(device.laser_apex, (0.01, -0.02, 0.003))
        self.assertEqual(device.to_payload()["laser_apex"], [0.01, -0.02, 0.003])
        again = vc.LaserlineDeviceConfig.from_mapping(device.to_payload())
        self.assertEqual(again.laser_apex, device.laser_apex)
        with self.assertRaises(ValueError):
            vc.LaserlineDeviceConfig.from_mapping({"laser_apex": [0.0, 1.0]})

        self.assertNotIn("laser_apexes_cam", vc.RigLaserlineDeviceConfig().to_payload())
        apexes = [[0.0, 0.01, 0.02], [0.03, 0.0, -0.01]]
        rig = vc.RigLaserlineDeviceConfig.from_mapping({"laser_apexes_cam": apexes})
        self.assertEqual(rig.laser_apexes_cam, [tuple(a) for a in apexes])
        self.assertEqual(rig.to_payload()["laser_apexes_cam"], apexes)
        joint = vc.RigHandeyeLaserlineConfig.from_mapping({"laserline": {"laser_apexes_cam": apexes}})
        self.assertEqual(joint.laserline.laser_apexes_cam, [tuple(a) for a in apexes])
        self.assertEqual(joint.to_payload()["laserline"]["laser_apexes_cam"], apexes)
        with self.assertRaises(ValueError):
            vc.RigLaserlineDeviceConfig.from_mapping({"laser_apexes_cam": [[1.0, 2.0]]})

    def test_unknown_cover_fields_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            vc.TargetConfig.from_mapping({"covers": None})
        with self.assertRaises(ValueError):
            vc.TargetCoverSpec.from_payload({"thickness": {"kind": "guess"}})


class BlurShiftSchemaTest(unittest.TestCase):
    def test_blur_shift_payload_matches_serde_and_roundtrips(self) -> None:
        config = vc.RigExtrinsicsConfig()
        config.target.blur_shift = vc.BlurShiftConfig()
        payload = config.to_payload()
        self.assertEqual(payload["target"], {"blur_shift": {}})
        back = vc.RigExtrinsicsConfig.from_mapping(payload)
        self.assertEqual(back.target.blur_shift, vc.BlurShiftConfig())
        both = vc.PlanarIntrinsicsConfig.from_mapping(
            {
                "target": {
                    "cover": vc.TargetCoverSpec.stated(0.0015).to_payload(),
                    "blur_shift": {},
                }
            }
        )
        self.assertEqual(set(both.to_payload()["target"]), {"cover", "blur_shift"})
        with self.assertRaises(ValueError):
            vc.BlurShiftConfig.from_payload({"estimate": True})

    def test_blur_shift_result_reads_the_export(self) -> None:
        shift = vc.BlurShift.from_payload({"u": 0.1, "v": -0.2})
        assert shift is not None
        self.assertEqual(shift.shift_px(2.0), (0.2, -0.4))
        self.assertEqual(shift.to_payload(), {"u": 0.1, "v": -0.2})
        self.assertIsNone(vc.BlurShift.from_payload(None))


class PoseAveragingSchemaTest(unittest.TestCase):
    def test_mean_is_the_default_and_left_out(self) -> None:
        config = vc.RigExtrinsicsConfig()
        self.assertIsInstance(config.rig.pose_averaging, vc.MeanPoseAveraging)
        self.assertNotIn("pose_averaging", config.to_payload()["rig"])
        back = vc.RigConfig.from_mapping({"pose_averaging": {"kind": "mean"}})
        self.assertEqual(back.pose_averaging, vc.MeanPoseAveraging())

    def test_robust_payload_matches_serde_and_roundtrips(self) -> None:
        config = vc.RigHandeyeConfig()
        config.rig.pose_averaging = vc.RobustMeanOptions(0.03, 0.005)
        payload = config.to_payload()
        self.assertEqual(
            payload["rig"]["pose_averaging"],
            {
                "kind": "robust",
                "rotation_scale": 0.03,
                "translation_scale": 0.005,
                "max_iters": 30,
                "tolerance": 1e-8,
                "huber_threshold": 1.345,
                "rejection_threshold": None,
            },
        )
        back = vc.RigHandeyeConfig.from_mapping(payload)
        self.assertEqual(back.rig.pose_averaging, config.rig.pose_averaging)
        minimal = vc.RigConfig.from_mapping(
            {
                "pose_averaging": {
                    "kind": "robust",
                    "rotation_scale": 0.03,
                    "translation_scale": 0.005,
                    "rejection_threshold": 4.0,
                }
            }
        )
        self.assertEqual(
            minimal.pose_averaging,
            vc.RobustMeanOptions(0.03, 0.005, rejection_threshold=4.0),
        )
        laser = vc.RigHandeyeLaserlineConfig()
        laser.handeye.rig.pose_averaging = vc.RobustMeanOptions(0.03, 0.005)
        restored = vc.RigHandeyeLaserlineConfig.from_mapping(laser.to_payload())
        self.assertEqual(restored.to_payload(), laser.to_payload())

    def test_unknown_or_missing_keys_are_rejected(self) -> None:
        for bad in (
            {"kind": "robust", "rotation_scale": 0.03},
            {"kind": "robust", "rotation_scale": 0.03, "translation_scale": 0.005, "bogus": 1},
            {"kind": "mean", "rotation_scale": 0.03},
            {"kind": "median"},
        ):
            with self.assertRaises(ValueError):
                vc.RigConfig.from_mapping({"pose_averaging": bad})

    def test_step_override_payload(self) -> None:
        self.assertEqual(vc.RigInitOptions().to_payload(), {})
        self.assertEqual(
            vc.RigInitOptions(pose_averaging=vc.MeanPoseAveraging()).to_payload(),
            {"pose_averaging": {"kind": "mean"}},
        )
        robust = vc.RigInitOptions(pose_averaging=vc.RobustMeanOptions(0.03, 0.005))
        self.assertEqual(robust.to_payload()["pose_averaging"]["kind"], "robust")


class SolverConfigSchemaTest(unittest.TestCase):
    def test_solver_has_no_robust_loss(self) -> None:
        with self.assertRaises(ValueError):
            vc.SolverConfig.from_mapping({"robust_loss": {"kind": "none"}})


if __name__ == "__main__":
    unittest.main()
