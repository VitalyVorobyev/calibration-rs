"""Results written as OpenCV, ROS and Kalibr files, and such files as seeds."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import vision_calibration as vc
from vision_calibration import interchange


def _camera(fx: float) -> dict:
    return {
        "projection": {"type": "pinhole"},
        "distortion": {
            "type": "brown_conrady5",
            "k1": -0.2,
            "k2": 0.05,
            "k3": 0.0,
            "p1": 0.001,
            "p2": 1e-7,
            "iters": 8,
        },
        "sensor": {"type": "identity"},
        "intrinsics": {"fx": fx, "fy": 1500.5, "cx": 640.0, "cy": 480.0},
    }


def _pose(tx: float) -> dict:
    return {"rotation": [0.0, 0.0, 0.0, 1.0], "translation": [tx, 0.0, 0.0]}


RIG_EXPORT = {
    "kind": "rig_extrinsics",
    "schema_version": 1,
    "cameras": [_camera(1500.0), _camera(1510.0)],
    "cam_se3_rig": [_pose(0.0), _pose(-0.1)],
    "rig_se3_target": [_pose(0.0)],
    "mean_reproj_error": 0.1,
    "per_cam_reproj_errors": [0.1, 0.1],
}
IDS = ["left", "right"]
SIZES = [(1280, 960), (1280, 960)]

# As cv2.FileStorage writes a camera, without its size and its projection.
OPENCV = """%YAML:1.0
---
camera_matrix: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 500., 0., 320., 0., 501., 240., 0., 0., 1. ]
distortion_coefficients: !!opencv-matrix
   rows: 4
   cols: 1
   dt: d
   data: [ 1.0000000000000001e-01, 2.0000000000000000e-02, 0., 0. ]
"""


class InterchangeTest(unittest.TestCase):
    def test_a_rig_goes_out_and_comes_back(self) -> None:
        for fmt, names in {
            "opencv": ["left.yml", "right.yml"],
            "kalibr": ["camchain.yaml"],
        }.items():
            with self.subTest(fmt):
                out = interchange.export_calibration(RIG_EXPORT, IDS, SIZES, fmt)
                self.assertEqual([f.file_name for f in out.files], names)
                self.assertEqual(out.omitted, [])
                back = interchange.import_seed(out.files, fmt, camera_ids=IDS)
                self.assertIsInstance(back.seed, vc.DeviceSeed)
                self.assertEqual(back.seed.camera_ids, IDS)
                self.assertEqual(back.omitted, [])
                cameras = json.loads(json.dumps(back.seed.to_payload()))["cameras"]
                self.assertEqual(cameras[1]["lens"]["camera"], RIG_EXPORT["cameras"][1])
                self.assertEqual(cameras[1]["image_size"], [1280, 960])
                self.assertEqual(cameras[1]["cam_se3_rig"], _pose(-0.1))

    def test_ros_leaves_the_poses_out_and_says_so(self) -> None:
        out = interchange.export_calibration(RIG_EXPORT, IDS, SIZES, "ros")
        self.assertEqual(out.omitted, ["left.cam_se3_rig", "right.cam_se3_rig"])
        back = interchange.import_seed(out.files, "ros")
        self.assertEqual(back.seed.camera_ids, IDS)
        self.assertIsNone(back.seed.to_payload()["cameras"][1].get("cam_se3_rig"))

    def test_a_term_without_a_place_is_an_error(self) -> None:
        export = copy.deepcopy(RIG_EXPORT)
        export["cameras"][1]["distortion"]["k3"] = 0.01
        interchange.export_calibration(export, IDS, SIZES, "opencv")
        with self.assertRaisesRegex(ValueError, "camera `right`.*k3"):
            interchange.export_calibration(export, IDS, SIZES, "kalibr")
        with self.assertRaisesRegex(ValueError, "file name"):
            interchange.export_calibration(RIG_EXPORT, ["a/b", "c"], SIZES, "ros")
        with self.assertRaises(TypeError):
            interchange.export_calibration(RIG_EXPORT, IDS, SIZES, "yaml")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            interchange.export_calibration({"kind": "no"}, IDS, SIZES, "ros")

    def test_what_a_file_leaves_open_is_an_argument(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "left.yml")
            path.write_text(OPENCV, encoding="utf-8")
            file = interchange.InterchangeFile.read(path)
        self.assertEqual(file, interchange.InterchangeFile("left.yml", OPENCV))
        with self.assertRaisesRegex(ValueError, "projection"):
            interchange.import_seed([file], "opencv", image_sizes=[(640, 480)])
        with self.assertRaisesRegex(ValueError, "image size"):
            interchange.import_seed([file], "opencv", projection="pinhole")
        for projection, distortion in {
            "pinhole": "brown_conrady5",
            "equidistant": "kannala_brandt4",
        }.items():
            seed = interchange.import_seed(
                [file], "opencv", image_sizes=[(640, 480)], projection=projection
            ).seed
            camera = seed.to_payload()["cameras"][0]["lens"]["camera"]
            self.assertEqual(camera["projection"]["type"], projection)
            self.assertEqual(camera["distortion"]["type"], distortion)
            self.assertEqual(camera["distortion"]["k2"], 0.02)

    def test_a_stereo_pair_needs_its_unit(self) -> None:
        out = interchange.export_calibration(RIG_EXPORT, IDS, SIZES, "opencv")
        unstated = [
            interchange.InterchangeFile(
                f.file_name, f.text.replace('translation_unit: "m"\n', "")
            )
            for f in out.files
        ]
        with self.assertRaisesRegex(ValueError, "unit"):
            interchange.import_seed(unstated, "opencv")
        seed = interchange.import_seed(unstated, "opencv", translation_unit="mm").seed
        t = seed.to_payload()["cameras"][1]["cam_se3_rig"]["translation"]
        self.assertAlmostEqual(t[0], -1e-4, places=15)

    def test_a_missing_file_is_an_os_error(self) -> None:
        with self.assertRaises(OSError):
            interchange.InterchangeFile.read("no-such-file.yml")
        with self.assertRaisesRegex(ValueError, "no-such-run"):
            interchange.export_run("no-such-run", "opencv")


if __name__ == "__main__":
    unittest.main()
