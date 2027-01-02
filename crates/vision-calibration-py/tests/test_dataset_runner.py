"""Manifest-driven runs, target detection and the detection cache.

The image runs use synthetic images rendered by ``_images``; the kuka_1 runs
use the committed images, and skip when the checkout holds Git LFS pointers
instead of the images.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

import vision_calibration as vc
from vision_calibration import dataset_runner

import _images

KUKA = Path(__file__).resolve().parents[3] / "data/kuka_1"


def _has_puzzleboard_renderer() -> bool:
    """Whether calib-targets (the printer) and Pillow are installed."""
    try:
        import calib_targets  # noqa: F401
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def _render_puzzleboard(origin_row: int, origin_col: int) -> np.ndarray:
    """A 12 x 12 PuzzleBoard of 12 mm cells cut from the master pattern at
    ``(origin_row, origin_col)``, as calib-targets prints it, in gray levels."""
    import io

    import calib_targets
    from PIL import Image

    document = calib_targets.puzzleboard_document(12, 12, 12.0, origin_row=origin_row, origin_col=origin_col)
    bundle = calib_targets.render_target_bundle(document)
    return np.asarray(Image.open(io.BytesIO(bundle.png_bytes)).convert("L"), dtype=np.uint8)


def kuka_images_present() -> bool:
    """Whether the kuka_1 images are real PNGs, not Git LFS pointers."""
    first = KUKA / "01.png"
    return first.exists() and first.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


class DetectTargetTest(unittest.TestCase):
    def test_finds_every_inner_corner(self) -> None:
        r, t = _images.board_poses(1)[0]
        features = vc.detect_target(_images.render_board(r, t), _images.TARGET)
        self.assertEqual(len(features), 35)
        self.assertEqual(features.image_xy.shape, (35, 2))
        np.testing.assert_allclose(features.world_xyz[:, 2], 0.0)
        # Target points lie on the square grid; pixels inside the image.
        steps = features.world_xyz[:, :2] / _images.SQUARE
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)
        self.assertTrue((features.image_xy >= 0).all())
        self.assertTrue((features.image_xy[:, 0] < _images.WIDTH).all())

    def test_the_detail_carries_detect_target_s_features_and_one_corner_each(self) -> None:
        r, t = _images.board_poses(1)[0]
        image = _images.render_board(r, t)
        features = vc.detect_target(image, _images.TARGET)
        detail = dataset_runner.detect_target_detail(image, _images.TARGET)
        self.assertIsInstance(detail, vc.DetectionDetail)
        np.testing.assert_array_equal(detail.features.image_xy, features.image_xy)
        np.testing.assert_array_equal(detail.features.world_xyz, features.world_xyz)
        self.assertEqual(detail.outcome, {"status": "detected"})
        self.assertEqual(detail.target["kind"], "chessboard")
        corners = detail.target["corners"]  # type: ignore[typeddict-item]
        self.assertEqual(len(corners), len(features))
        self.assertTrue(all(len(c["grid"]) == 2 for c in corners))

        blank = dataset_runner.detect_target_detail(np.full((120, 160), 128, np.uint8), _images.TARGET)
        self.assertEqual(len(blank.features), 0)
        self.assertEqual(blank.outcome["status"], "not_found")

    def test_a_blank_image_has_no_features(self) -> None:
        features = vc.detect_target(np.full((120, 160), 128, np.uint8), _images.TARGET)
        self.assertEqual(len(features), 0)
        self.assertEqual(features.to_observation().points_2d, [])

    def test_rejects_non_grayscale_images(self) -> None:
        with self.assertRaises(TypeError):
            vc.detect_target(np.zeros((10, 10, 3), np.uint8), _images.TARGET)
        with self.assertRaises(TypeError):
            vc.detect_target(np.zeros((10, 10), np.float32), _images.TARGET)

    def test_an_impossible_target_is_a_run_error(self) -> None:
        target = {
            "kind": "charuco",
            "rows": 12,
            "cols": 12,
            "square_size_m": 0.02,
            "marker_size_m": 0.015,
            "dictionary": "DICT_TYPO_99",
        }
        with self.assertRaises(vc.RunError) as ctx:
            vc.detect_target(np.zeros((10, 10), np.uint8), target)
        self.assertEqual(ctx.exception.kind, "invalid_target_config")

    def test_plain_ring_grids_need_origin_dots(self) -> None:
        target: dict[str, Any] = {
            "kind": "ringgrid",
            "pitch_m": 0.002,
            "rows": 58,
            "long_row_cols": 58,
            "marker_outer_radius_m": 0.0008,
            "marker_inner_radius_m": 0.0004,
            "lattice": "rect",
            "coding": {"plain": {"origin_dots": True}},
        }
        blank = np.full((120, 160), 128, np.uint8)
        self.assertEqual(len(vc.detect_target(blank, target)), 0)
        no_dots = {**target, "coding": {"plain": {"origin_dots": False}}}
        with self.assertRaises(vc.RunError) as ctx:
            vc.detect_target(blank, no_dots)
        self.assertEqual(ctx.exception.kind, "invalid_target_config")
        # A confidence floor is a detector option, checked before detection.
        floor = {"ringgrid": {"min_confidence": 0.17}}
        self.assertEqual(len(vc.detect_target(blank, target, floor)), 0)
        with self.assertRaises(vc.RunError) as ctx:
            vc.detect_target(blank, target, {"ringgrid": {"min_confidence": 1.5}})
        self.assertEqual(ctx.exception.kind, "invalid_target_config")
        # Under the target, where it used to be, it is refused with its new place.
        with self.assertRaisesRegex(Exception, "detector.ringgrid.min_confidence"):
            vc.detect_target(blank, {**target, "min_confidence": 0.17})
        # The centre covariance needs photometric centres, checked before
        # detection; with them it is accepted.
        with self.assertRaises(vc.RunError) as ctx:
            vc.detect_target(blank, target, {"ringgrid": {"covariance": {}}})
        self.assertEqual(ctx.exception.kind, "invalid_target_config")
        weighted = {"ringgrid": {"center_method": "photometric", "covariance": {}}}
        self.assertEqual(len(vc.detect_target(blank, target, weighted)), 0)
        # The distortion-aware pass belongs to a calibration run: a single
        # detection has no calibrated lens and refuses the setting.
        aware = {"ringgrid": {"distortion_aware": {}}}
        with self.assertRaises(vc.RunError) as refused:
            vc.detect_target(blank, target, aware)
        self.assertEqual(refused.exception.kind, "distortion_aware")
        self.assertEqual(refused.exception.field, "detector.ringgrid.distortion_aware")
        with self.assertRaises(Exception):
            vc.detect_target(blank, target, {"ringgrid": {"distortion_aware": {"passes": 2}}})

    def test_features_feed_a_session(self) -> None:
        views = []
        for r, t in _images.board_poses(6):
            features = vc.detect_target(_images.render_board(r, t), _images.TARGET)
            views.append(vc.PlanarView(observation=features.to_observation()))
        result = vc.planar_intrinsics.run_calibration(vc.PlanarIntrinsicsInput(views=views))
        self.assertAlmostEqual(result.camera.intrinsics.fx, _images.FX, delta=0.03 * _images.FX)

    def test_feature_covariances_reach_the_observation(self) -> None:
        r, t = _images.board_poses(1)[0]
        plain = vc.detect_target(_images.render_board(r, t), _images.TARGET)
        self.assertIsNone(plain.cov_px)
        self.assertIsNone(plain.to_observation().cov_px)
        cov_px = np.tile([0.04, 0.0, 0.09], (len(plain), 1))
        obs = vc.Features(image_xy=plain.image_xy, world_xyz=plain.world_xyz, cov_px=cov_px).to_observation()
        assert obs.cov_px is not None
        self.assertEqual(len(obs.cov_px), len(plain))
        with self.assertRaises(ValueError):
            vc.Features(image_xy=np.zeros((2, 2)), world_xyz=np.zeros((2, 3)), cov_px=np.zeros((3, 3)))

    def test_corner_refiners(self) -> None:
        r, t = _images.board_poses(1)[0]
        image = _images.render_board(r, t)
        plain = vc.detect_target(image, _images.TARGET)
        for refiner in (
            {"saddle_point": {}},
            {"saddle_point": {"radius": 3}},
            {"center_of_mass": {}},
        ):
            features = vc.detect_target(image, _images.TARGET, {"chess_corners": {"refiner": refiner}})
            self.assertEqual(len(features), len(plain), refiner)
            np.testing.assert_array_equal(features.world_xyz, plain.world_xyz)
            moved = np.linalg.norm(features.image_xy - plain.image_xy, axis=1)
            self.assertLess(moved.max(), 0.5, refiner)
        # A removed setting is refused with what to write instead.
        for key, corners in (
            ("strategy", {"strategy": "radon"}),
            ("covariance", {"covariance": {}}),
            ("refiner.radon_locator", {"refiner": {"radon_locator": {}}}),
            ("refiner.radon_locator", {"refiner": {"center_of_mass": {}, "radon_locator": {}}}),
            ("refiner.radon_locator", {"refiner": {"radon_locator": {}, "center_of_mass": {}}}),
        ):
            with self.assertRaises(Exception) as ctx:
                vc.detect_target(image, _images.TARGET, {"chess_corners": corners})
            self.assertIn(f"`detector.chess_corners.{key}` was removed", str(ctx.exception))
        # So is a second refiner, known or not.
        for second in ("saddle_point", "typo"):
            for names in (("center_of_mass", second), (second, "center_of_mass")):
                refiner = {name: {} for name in names}
                with self.assertRaises(Exception) as ctx:
                    vc.detect_target(image, _images.TARGET, {"chess_corners": {"refiner": refiner}})
                self.assertRegex(str(ctx.exception), "one refiner|`typo`")
        # A bare refiner name is refused with the table spelling.
        with self.assertRaises(Exception) as ctx:
            vc.detect_target(image, _images.TARGET, {"chess_corners": {"refiner": "saddle_point"}})
        self.assertIn("saddle_point = {}", str(ctx.exception))
        # A value the detector cannot run with is an error, not an image
        # without a board.
        for corners in ({"refiner": {"saddle_point": {"radius": 17}}}, {"threshold_value": -1.0}):
            with self.assertRaises(vc.RunError) as ctx:
                vc.detect_target(image, _images.TARGET, {"chess_corners": corners})
            self.assertEqual(ctx.exception.kind, "detection")

    def test_upscaled_corner_finder(self) -> None:
        blank = np.zeros((64, 64), dtype=np.uint8)
        charuco = {
            "kind": "charuco",
            "rows": 8,
            "cols": 8,
            "square_size_m": 0.02,
            "marker_size_m": 0.015,
            "dictionary": "DICT_4X4_50",
        }
        upscaled = {"chess_corners": {"upscale_2x": True}}
        self.assertEqual(len(vc.detect_target(blank, charuco, upscaled)), 0)
        # A ChArUco setting: refused for the other targets.
        for target, detector in (
            (_images.TARGET, upscaled),
            ({"kind": "puzzleboard", "layout": "puzzle_12x12", "cell_size_m": 0.012}, upscaled),
        ):
            with self.assertRaises(vc.RunError) as ctx:
                vc.detect_target(blank, target, detector)
            self.assertIn("upscale_2x", str(ctx.exception))

    def test_puzzleboard_origin_and_corner_options(self) -> None:
        blank = np.zeros((64, 64), dtype=np.uint8)
        target = {"kind": "puzzleboard", "layout": "puzzle_12x12", "cell_size_m": 0.012}
        cut = {**target, "origin_row": 37, "origin_col": 101}
        self.assertEqual(len(vc.detect_target(blank, cut)), 0)
        # The corner options reach a PuzzleBoard.
        center_of_mass = {"chess_corners": {"refiner": {"center_of_mass": {}}}}
        self.assertEqual(len(vc.detect_target(blank, cut, center_of_mass)), 0)
        # A board past the 501-square master pattern is refused.
        with self.assertRaises(Exception):
            vc.detect_target(blank, {**target, "origin_row": 490})

    @unittest.skipUnless(_has_puzzleboard_renderer(), "needs calib-targets and Pillow to render a board")
    def test_puzzleboard_cut_away_from_the_master_origin(self) -> None:
        """A board cut from the master pattern at an origin, rendered as
        calib-targets prints it: declared with that origin it decodes, in
        its own frame (the target points of the same board at the master's
        origin); declared at the master's origin it does not decode."""
        target = {"kind": "puzzleboard", "layout": "puzzle_12x12", "cell_size_m": 0.012}
        at_zero = vc.detect_target(_render_puzzleboard(0, 0), target)
        image = _render_puzzleboard(37, 101)
        cut = vc.detect_target(image, {**target, "origin_row": 37, "origin_col": 101})
        self.assertEqual(len(at_zero), 11 * 11)
        self.assertEqual(len(cut), len(at_zero))

        def points(features: Any) -> list[tuple[float, float]]:
            return sorted((round(x, 9), round(y, 9)) for x, y, _ in features.world_xyz)

        self.assertEqual(points(cut), points(at_zero))
        self.assertEqual(len(vc.detect_target(image, target)), 0)

    def test_corner_blur_is_opt_in(self) -> None:
        r, t = _images.board_poses(1)[0]
        # A lens blur of 1 px, so the corners are not sharper than a pixel.
        image = _images.render_board(r, t).astype(np.float64)
        kernel = np.exp(-0.5 * np.arange(-6, 7) ** 2)
        kernel /= kernel.sum()
        for axis in (0, 1):
            image = np.apply_along_axis(np.convolve, axis, image, kernel, mode="same")
        image = np.clip(np.round(image), 0, 255).astype(np.uint8)
        plain = vc.detect_target(image, _images.TARGET)
        self.assertIsNone(plain.blur_psf_px)
        features = vc.detect_target(image, _images.TARGET, {"measure_blur": True})
        np.testing.assert_array_equal(features.image_xy, plain.image_xy)
        assert features.blur_psf_px is not None and features.blur_cov is not None
        self.assertEqual(features.blur_cov.shape, (len(features), 3, 3))
        measured = ~np.isnan(features.blur_psf_px[:, 0])
        self.assertGreaterEqual(measured.sum(), 0.9 * len(features))
        # About 1² + 1/12 px² (the lens and the pixel), up to the render's
        # perspective and its own anti-aliasing.
        half_trace = 0.5 * (features.blur_psf_px[measured, 0] + features.blur_psf_px[measured, 2])
        self.assertTrue(((half_trace > 0.9) & (half_trace < 1.5)).all(), half_trace)
        obs = features.to_observation()
        assert obs.blur is not None
        self.assertEqual(sum(b is not None for b in obs.blur), measured.sum())

    def test_ambiguous_detections_are_dropped(self) -> None:
        features = vc.Features(
            image_xy=np.array([[1.0, 2.0], [3.0, 4.0]]),
            world_xyz=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        )
        self.assertEqual(len(vc.reject_ambiguous_detection(features)), 2)
        duplicated = vc.Features(
            image_xy=np.array([[1.0, 2.0], [1.0, 2.0]]), world_xyz=features.world_xyz
        )
        self.assertEqual(len(vc.reject_ambiguous_detection(duplicated)), 0)
        with self.assertRaises(ValueError):
            vc.Features(image_xy=np.zeros((2, 2)), world_xyz=np.zeros((3, 3)))


class DetectionCacheTest(unittest.TestCase):
    def test_entries_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = vc.FsDetectionCache(Path(tmp) / "cache")
            self.assertEqual(cache.root, Path(tmp) / "cache")
            key = vc.CacheKey.from_inputs(b"image bytes", "chessboard", {"rows": 5, "cols": 7})
            same = vc.CacheKey.from_inputs(b"image bytes", "chessboard", {"cols": 7, "rows": 5})
            self.assertEqual(key, same)
            self.assertNotEqual(key, vc.CacheKey.from_inputs(b"other", "chessboard", {}))
            self.assertIsNone(cache.get(key))
            features = vc.Features(
                image_xy=np.array([[10.5, 20.25]]), world_xyz=np.array([[0.0, 0.03, 0.0]])
            )
            cache.put(key, features)
            self.assertTrue((cache.root / key.file_name()).exists())
            cached = cache.get(key)
            assert cached is not None
            np.testing.assert_array_equal(cached.image_xy, features.image_xy)
            np.testing.assert_array_equal(cached.world_xyz, features.world_xyz)
            self.assertIsNone(cached.cov_px)

    def test_entries_keep_corner_covariances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = vc.FsDetectionCache(tmp)
            key = vc.CacheKey.from_inputs(b"image bytes", "chessboard", {})
            features = vc.Features(
                image_xy=np.array([[10.5, 20.25]]),
                world_xyz=np.array([[0.0, 0.03, 0.0]]),
                cov_px=np.array([[0.04, 0.001, 0.09]]),
            )
            cache.put(key, features)
            cached = cache.get(key)
            assert cached is not None
            np.testing.assert_array_equal(cached.cov_px, features.cov_px)
            self.assertEqual(len(vc.reject_ambiguous_detection(features).cov_px), 1)

    def test_entries_keep_the_measured_blur(self) -> None:
        cov = np.array([[4e-3, 1e-4, 0.0], [1e-4, 1e-3, 0.0], [0.0, 0.0, 3e-3]])
        features = vc.Features(
            image_xy=np.array([[10.5, 20.25], [30.5, 20.25]]),
            world_xyz=np.array([[0.0, 0.03, 0.0], [0.01, 0.03, 0.0]]),
            blur_psf_px=np.array([[2.25, -0.1, 1.75], [np.nan] * 3]),
            blur_cov=np.stack([cov, np.full((3, 3), np.nan)]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache = vc.FsDetectionCache(tmp)
            key = vc.CacheKey.from_inputs(b"image bytes", "chessboard", {})
            cache.put(key, features)
            cached = cache.get(key)
            assert cached is not None and cached.blur_psf_px is not None and cached.blur_cov is not None
            np.testing.assert_array_equal(cached.blur_psf_px, features.blur_psf_px)
            np.testing.assert_array_equal(cached.blur_cov, features.blur_cov)
        kept = vc.reject_ambiguous_detection(features)
        np.testing.assert_array_equal(kept.blur_cov, features.blur_cov)

        obs = features.to_observation()
        assert obs.blur is not None
        first = obs.blur[0]
        assert first is not None
        self.assertEqual(first.psf_px, (2.25, -0.1, 1.75))
        self.assertAlmostEqual(first.sigma_px, 2.0 ** 0.5)
        self.assertIsNone(obs.blur[1])
        payload = obs.to_payload()
        self.assertIsNone(payload["blur"][1])
        self.assertEqual(vc.Observation.from_payload(payload).blur, obs.blur)

        # The two arrays come together, and a missing blur is NaN in both.
        with self.assertRaises(ValueError):
            vc.Features(
                image_xy=features.image_xy, world_xyz=features.world_xyz, blur_psf_px=features.blur_psf_px
            )
        with self.assertRaises(ValueError):
            vc.Features(
                image_xy=features.image_xy,
                world_xyz=features.world_xyz,
                blur_psf_px=np.array([[2.25, -0.1, 1.75], [1.0, 0.0, 1.0]]),
                blur_cov=features.blur_cov,
            )
        # An invalid blur is refused where it enters the native layer.
        bad = vc.Features(
            image_xy=features.image_xy,
            world_xyz=features.world_xyz,
            blur_psf_px=np.array([[1.0, 2.0, 1.0], [np.nan] * 3]),
            blur_cov=features.blur_cov,
        )
        with self.assertRaises(ValueError):
            vc.reject_ambiguous_detection(bad)


class SniffFolderTest(unittest.TestCase):
    def test_drafts_a_manifest(self) -> None:
        spec = vc.sniff_folder(KUKA)
        self.assertEqual(len(spec["cameras"]), 1)
        self.assertIn("target", spec["_unresolved"])

    def test_a_missing_folder_is_a_sniff_error(self) -> None:
        with self.assertRaises(vc.SniffError) as ctx:
            vc.sniff_folder(KUKA / "no_such_folder")
        self.assertEqual(ctx.exception.kind, "not_a_directory")

    def test_the_report_lists_every_reading(self) -> None:
        # A camera folder holding a target and a laser stream: one camera
        # with laser frames, or two cameras.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cam0").mkdir()
            for view in range(4):
                (root / f"cam0/target_{view}.png").touch()
                (root / f"cam0/laser_{view}.png").touch()
            report = vc.sniff_folder_report(root)
            self.assertEqual(report["spec"], vc.sniff_folder(root))
            self.assertIn("cameras", report["spec"]["_unresolved"])
            self.assertIn("laser_images", report["spec"]["cameras"][0])
            readings = [len(a["spec"]["cameras"]) for a in report["alternatives"]]
            self.assertIn(2, readings)
            self.assertTrue(report["notes"])


class ManifestRunTest(unittest.TestCase):
    def test_planar_images_calibrate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_planar_dataset(root, views=8)
            cache = vc.FsDetectionCache(root / "cache")
            run = dataset_runner.build_planar_input(spec, base_dir=root, cache=cache)
            self.assertEqual((run.usable_views, run.total_views), (8, 8))
            self.assertEqual([p.name for p in run.view_paths][:2], ["view_00.png", "view_01.png"])
            calibrated = vc.calibrate_dataset(spec, base_dir=root, cache=cache)
            assert isinstance(calibrated, dataset_runner.DatasetCalibration)
            self.assertEqual((calibrated.usable_views, calibrated.total_views), (8, 8))
            self.assertEqual(calibrated.image_sizes, [(640, 480)])
            self.assertEqual(calibrated.rejected, [])
            result = calibrated.export
            assert isinstance(result, vc.PlanarIntrinsicsExport)
            k = result.camera.intrinsics
            self.assertAlmostEqual(k.fx, _images.FX, delta=0.03 * _images.FX)
            self.assertAlmostEqual(k.fy, _images.FY, delta=0.03 * _images.FY)
            self.assertLess(result.mean_reproj_error, 0.5)
            # The export names each view's image, relative to base_dir.
            images = result.export["diagnostics"]["image_manifest"]
            self.assertEqual(images["root"], ".")
            self.assertEqual(len(images["frames"]), 8)
            self.assertTrue((root / images["frames"][0]["path"]).is_file())

    def test_a_seeded_run_starts_from_a_previous_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_planar_dataset(root, views=8)
            cache = vc.FsDetectionCache(root / "cache")
            unseeded = vc.calibrate_dataset(spec, base_dir=root, cache=cache)
            camera_id = spec["cameras"][0]["id"]
            seed = vc.DeviceSeed.from_export(unseeded.export, [camera_id], unseeded.image_sizes)
            # A seed, or its JSON form, ends where the unseeded run ends.
            for given in (seed, seed.to_payload()):
                seeded = vc.calibrate_dataset(spec, base_dir=root, cache=cache, seed=given)
                result = seeded.export
                assert isinstance(result, vc.PlanarIntrinsicsExport)
                k, k0 = result.camera.intrinsics, unseeded.export.camera.intrinsics
                self.assertAlmostEqual(k.fx, k0.fx, delta=0.01)
                self.assertAlmostEqual(k.cy, k0.cy, delta=0.01)
            # A seed for other cameras, or for other images, is refused.
            other = vc.DeviceSeed.from_export(unseeded.export, ["other"], unseeded.image_sizes)
            with self.assertRaisesRegex(ValueError, "not the dataset's"):
                vc.calibrate_dataset(spec, base_dir=root, cache=cache, seed=other)
            binned = vc.DeviceSeed.from_export(unseeded.export, [camera_id], [(320, 240)])
            with self.assertRaisesRegex(ValueError, "320, 240"):
                vc.calibrate_dataset(spec, base_dir=root, cache=cache, seed=binned)

    def test_calibrate_dataset_reports_each_image_and_stops_on_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_planar_dataset(root, views=5)
            reports: list[dict[str, Any]] = []
            vc.calibrate_dataset(spec, base_dir=root, progress=reports.append)
            detections = [(r["done"], r["total"]) for r in reports if r["kind"] == "detection"]
            self.assertEqual(detections, [(i, 5) for i in range(1, 6)])
            self.assertEqual([r["name"] for r in reports if r["kind"] == "step"], ["init", "optimize"])

            class Stop(Exception):
                pass

            def stop_at_third_image(report: dict[str, Any]) -> None:
                if report["kind"] == "detection" and report["done"] == 3:
                    raise Stop

            with self.assertRaises(Stop):
                vc.calibrate_dataset(spec, base_dir=root, progress=stop_at_third_image)

    def test_left_out_views_carry_their_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_planar_dataset(root, views=4)
            _images.write_png(root / "view_99.png", np.full((480, 640), 128, dtype=np.uint8))
            run = dataset_runner.build_planar_input(spec, base_dir=root)
            self.assertEqual((run.usable_views, run.total_views), (4, 5))
            self.assertEqual(len(run.rejected), 1)
            left_out = run.rejected[0]
            self.assertEqual((left_out.camera, left_out.path.name), (0, "view_99.png"))
            self.assertEqual(left_out.reason, "too_few_features")

    def test_the_detail_of_a_run_image_comes_through_the_run_s_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_planar_dataset(root, views=3)
            cache = vc.FsDetectionCache(root / "cache")
            run = dataset_runner.build_planar_input(spec, base_dir=root, cache=cache)
            self.assertEqual(run.usable_views, 3)
            self.assertEqual(list((root / "cache").glob("*.detail.json")), [])
            cached = dataset_runner.cached_detection(spec, 0, "view_01.png", cache, base_dir=root)
            assert cached is not None
            self.assertGreater(cached["feature_count"], 0)
            self.assertIsNone(cached["detail_outcome"])
            other = vc.FsDetectionCache(root / "other-cache")
            self.assertIsNone(
                dataset_runner.cached_detection(spec, 0, "view_01.png", other, base_dir=root)
            )

            detail = dataset_runner.detection_detail(spec, 0, "view_01.png", base_dir=root, cache=cache)
            r, t = _images.board_poses(3)[1]
            features = vc.detect_target(_images.render_board(r, t), _images.TARGET)
            np.testing.assert_array_equal(detail.features.image_xy, features.image_xy)
            self.assertEqual(len(list((root / "cache").glob("*.detail.json"))), 1)
            cached = dataset_runner.cached_detection(spec, 0, "view_01.png", cache, base_dir=root)
            assert cached is not None
            self.assertEqual(cached["detail_outcome"], {"status": "detected"})
            again = dataset_runner.detection_detail(spec, 0, root / "view_01.png", base_dir=root, cache=cache)
            self.assertEqual(again.target, detail.target)

            with self.assertRaises(vc.RunError) as raised:
                dataset_runner.detection_detail(spec, 0, "missing.png", base_dir=root)
            self.assertEqual(raised.exception.kind, "image_not_in_dataset")

    def test_a_manifest_file_resolves_against_its_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_planar_dataset(root, views=4)
            manifest = root / "dataset.toml"
            manifest.write_text(
                "version = 1\n"
                'topology = "planar_intrinsics"\n'
                "[[cameras]]\n"
                'id = "cam0"\n'
                'images = { kind = "glob", pattern = "view_*.png" }\n'
                "[target]\n"
                'kind = "chessboard"\nrows = 5\ncols = 7\nsquare_size_m = 0.03\n'
            )
            run = dataset_runner.build_planar_input(manifest)
            self.assertEqual(run.usable_views, 4)
            self.assertEqual(len(run.input["views"]), len(spec["cameras"]) * 4)

    def test_laser_images_calibrate_with_a_python_extractor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_laserline_dataset(root, views=6)
            extractor = _images.ColumnPeakExtractor()
            with self.assertRaises(ValueError):  # the laser topologies need an extractor
                vc.calibrate_dataset(spec, base_dir=root)
            calibrated = vc.calibrate_dataset(spec, base_dir=root, laser_extractor=extractor)
            result = calibrated.export
            assert isinstance(result, vc.LaserlineDeviceExport)
            self.assertEqual(extractor.calls, 6)
            plane = result.laser_plane
            normal = np.array(plane.normal_xyz)
            self.assertGreater(abs(normal @ _images.LASER_NORMAL), 0.999)
            self.assertAlmostEqual(
                abs(plane.distance), abs(_images.LASER_D), delta=0.01 * abs(_images.LASER_D)
            )
            residuals = result.per_feature_residuals
            self.assertGreater(len(residuals.laser), 100)
            self.assertEqual(len(residuals.laser_lines), 6)

    def test_laser_points_are_corrected_for_the_pattern(self) -> None:
        # Dark above row 20, bright below it: the line is pulled down.
        target = np.full((40, 60), 40, np.uint8)
        target[20:] = 200
        line = np.array([[10.0, 19.8], [11.0, 19.9], [12.0, 35.0]])
        corrected = dataset_runner.correct_pattern_shift(line, target, "cols", 0.8)
        self.assertEqual(corrected.shape, (3, 2))
        np.testing.assert_array_equal(corrected[:, 0], line[:, 0])
        self.assertTrue((corrected[:2, 1] < line[:2, 1]).all())
        self.assertAlmostEqual(corrected[2, 1], 35.0, places=12)
        # The other scan axis is the same picture turned.
        turned = dataset_runner.correct_pattern_shift(line[:, ::-1], target.T, "rows", 0.8)
        np.testing.assert_allclose(turned[:, ::-1], corrected, atol=1e-12)
        empty = dataset_runner.correct_pattern_shift(np.empty((0, 2)), target, "cols", 0.8)
        self.assertEqual(empty.shape, (0, 2))

        with self.assertRaises(ValueError):  # no such width
            dataset_runner.correct_pattern_shift(line, target, "cols", 0.0)
        with self.assertRaises(ValueError):  # outside the image
            dataset_runner.correct_pattern_shift([[70.0, 5.0]], target, "cols", 0.8)
        with self.assertRaises(TypeError):
            dataset_runner.correct_pattern_shift(line, target, "diagonal", 0.8)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            dataset_runner.correct_pattern_shift(line, target.astype(float), "cols", 0.8)

    def test_a_manifest_line_width_moves_the_laser_points(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_laserline_dataset(root, views=3)
            extractor = _images.ColumnPeakExtractor()
            plain = dataset_runner.build_laserline_device_input(spec, extractor, base_dir=root)
            spec["laser"] = {"line_sigma_px": 0.8}
            moved = dataset_runner.build_laserline_device_input(spec, extractor, base_dir=root)
            before = np.array(plain.input["views"][0]["meta"]["laser_pixels"])
            after = np.array(moved.input["views"][0]["meta"]["laser_pixels"])
            target = _images.render_board(*_images.board_poses(3)[0])
            expected = dataset_runner.correct_pattern_shift(before, target, "cols", 0.8)
            np.testing.assert_allclose(after, expected, atol=1e-12)
            self.assertGreater(np.abs(after - before).max(), 0.05)

    def test_extractor_failures_are_run_errors(self) -> None:
        class Broken:
            name = "broken"

            def extract(self, image: np.ndarray, spec: dict) -> np.ndarray:
                raise RuntimeError("no stripe")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_laserline_dataset(root, views=3)
            with self.assertRaises(vc.RunError) as ctx:
                dataset_runner.build_laserline_device_input(spec, Broken(), base_dir=root)
            self.assertEqual(ctx.exception.kind, "laser_extraction")
            self.assertIn("no stripe", str(ctx.exception))

    def test_typed_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _images.write_planar_dataset(root, views=1)
            empty = copy.deepcopy(spec)
            empty["cameras"][0]["images"]["pattern"] = "nothing_*.png"
            with self.assertRaises(vc.RunError) as ctx:
                dataset_runner.build_planar_input(empty, base_dir=root)
            self.assertEqual(ctx.exception.kind, "empty_image_match")
            with self.assertRaises(vc.RunError) as ctx:
                dataset_runner.build_single_cam_handeye_input(spec, base_dir=root)
            self.assertEqual(ctx.exception.kind, "unsupported_topology")
            with self.assertRaises(ValueError):  # a payload needs its base directory
                dataset_runner.build_planar_input(spec)
            with self.assertRaises(ValueError):
                vc.calibrate_dataset({**spec, "topology": "stereo"}, base_dir=root)
            # A config of another topology is refused before any image is read.
            with self.assertRaises(ValueError) as ctx:
                vc.calibrate_dataset(spec, vc.RigExtrinsicsConfig(), base_dir=root)
            self.assertIn("RigExtrinsics", str(ctx.exception))

    def test_an_open_convention_asks_the_user(self) -> None:
        # Checked before any image is read: no images needed.
        spec = {
            "version": 1,
            "topology": "single_cam_handeye",
            "cameras": [{"id": "cam0", "images": {"kind": "glob", "pattern": "*.png"}}],
            "target": {"kind": "chessboard", "rows": 17, "cols": 28, "square_size_m": 0.02},
            "robot_poses": {"path": "RobotPosesVec.txt", "format": "rowmajor4x4"},
            "pose_convention": {
                "transform": "t_base_tcp",
                "rotation_format": "matrix4x4_row_major",
                "translation_units": "m",
            },
        }
        with self.assertRaises(vc.AskUserError) as ctx:
            vc.calibrate_dataset(spec, base_dir=KUKA)
        error = ctx.exception
        self.assertIsInstance(error, vc.RunError)
        self.assertEqual(error.kind, "ask_user")
        self.assertEqual(error.field, "pose_pairing")
        self.assertIn("by_index", error.suggestions)
        self.assertTrue(error.prompt)

    @unittest.skipUnless(kuka_images_present(), "kuka_1 images are Git LFS pointers")
    def test_kuka_hand_eye_from_its_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = vc.FsDetectionCache(tmp)
            run = dataset_runner.build_single_cam_handeye_input(KUKA / "dataset.toml", cache=cache)
            self.assertEqual(run.total_views, 30)
            calibrated = vc.calibrate_dataset(
                KUKA / "dataset.toml", vc.SingleCamHandeyeConfig(), cache=cache
            )
            self.assertEqual(calibrated.total_views, 30)
            result = calibrated.export
            assert isinstance(result, vc.SingleCamHandeyeExport)
            self.assertEqual(result.handeye.mode, "eye_in_hand")
            self.assertIsInstance(result.handeye, vc.CameraEyeInHand)
            self.assertLess(result.mean_reproj_error, 0.5)
            self.assertEqual(len(result.per_feature_residuals.target), 30 * 17 * 28)


class ConfigPatchTest(unittest.TestCase):
    def test_a_patch_changes_the_defaults_it_names(self) -> None:
        config = dataset_runner.patched_config("planar_intrinsics", {"solver": {"max_iters": 7}})
        assert isinstance(config, vc.PlanarIntrinsicsConfig)
        self.assertEqual(config.solver.max_iters, 7)
        self.assertEqual(config.camera, vc.PlanarIntrinsicsConfig().camera)

    def test_a_patch_the_config_does_not_take_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            dataset_runner.patched_config("planar_intrinsics", {"solver": {"max_iter": 7}})
        with self.assertRaises(ValueError):
            dataset_runner.patched_config("stereo", {})


if __name__ == "__main__":
    unittest.main()
