"""Check the OpenCV, ROS and Kalibr files calibration-rs exchanges, with OpenCV.

``write`` makes the files the library's tests import: one camera per number of
distortion coefficients, a fisheye camera and a stereo pair posed by
``cv2.stereoCalibrate``, each written by ``cv2.FileStorage``, with the pixels
``projectPoints`` gives for a set of points (``opencv/pixels.json``).

``check`` reads the files the library wrote (``ours/``, which its tests
compare with what it writes) back: the OpenCV ones through
``cv2.FileStorage``, the ROS and Kalibr ones through PyYAML, where every number
must arrive as a number. ``projectPoints`` on what was read must give the
library's own pixels (``ours/pixels.json``).

Run from the repository root:

    uv run --project tools/compare/opencv tools/compare/opencv/interchange.py write
    uv run --project tools/compare/opencv tools/compare/opencv/interchange.py check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "crates/vision-calibration-pipeline/tests/fixtures/interchange"
SIZE = (1280, 960)
K = np.array([[901.25, 0.0, 641.5], [0.0, 899.75, 479.25], [0.0, 0.0, 1.0]])
K_RIGHT = np.array([[910.5, 0.0, 630.25], [0.0, 908.0, 485.5], [0.0, 0.0, 1.0]])
# k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tx ty: every group non-zero somewhere.
BROWN = [-0.21, 0.083, 0.0011, -0.0007, 0.0125]
RATIONAL = [0.31, 0.022, 0.0013]
PRISM = [0.0021, -0.0009, -0.0017, 0.0006]
TILT = [0.035, -0.021]
NONE3, NONE4 = [0.0] * 3, [0.0] * 4
PINHOLE = {
    "pinhole4": BROWN[:4],
    "pinhole5": BROWN,
    "pinhole8": BROWN + RATIONAL,
    "pinhole12": BROWN + NONE3 + PRISM,
    "pinhole14": BROWN + NONE3 + NONE4 + TILT,
    # What calibrateCamera returns for CALIB_RATIONAL_MODEL alone.
    "pinhole14_rational": BROWN + RATIONAL + NONE4 + [0.0, 0.0],
}
FISHEYE = [0.021, -0.013, 0.0042, -0.0011]


def points() -> np.ndarray:
    """Points in front of the camera, metres, over its field of view."""
    rng = np.random.default_rng(7)
    z = rng.uniform(0.4, 1.6, 60)
    x = rng.uniform(-0.6, 0.6, 60) * z
    y = rng.uniform(-0.45, 0.45, 60) * z
    return np.stack([x, y, z], axis=1)


def project(
    pts: np.ndarray, k: np.ndarray, d: np.ndarray, fisheye: bool, r: Any = None, t: Any = None
) -> np.ndarray:
    """Pixels of ``pts``, posed by ``x = r pts + t``."""
    rvec = np.zeros(3) if r is None else cv2.Rodrigues(np.asarray(r))[0]
    tvec = np.zeros(3) if t is None else np.asarray(t, np.float64)
    k, d = np.asarray(k, np.float64), np.asarray(d, np.float64)
    if fisheye:
        out, _ = cv2.fisheye.projectPoints(pts.reshape(-1, 1, 3), rvec, tvec, k, d.reshape(4, 1))
    else:
        out, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, tvec, k, d)
    return out.reshape(-1, 2)


def stereo() -> tuple[np.ndarray, np.ndarray]:
    """R and T of a synthetic pair as stereoCalibrate returns them, in the
    board's unit, millimetres."""
    r, _ = cv2.Rodrigues(np.array([0.03, -0.17, 0.05]))
    t = np.array([-121.5, 4.25, 9.5])
    grid = np.array([[x * 30.0, y * 30.0, 0.0] for y in range(7) for x in range(10)], np.float32)
    rng = np.random.default_rng(3)
    left, right = [], []
    for _ in range(12):
        rot, _ = cv2.Rodrigues(rng.uniform(-0.45, 0.45, 3))
        trans = np.array([rng.uniform(-190, -80), rng.uniform(-130, -50), rng.uniform(520, 800)])
        board = grid.astype(np.float64)
        left.append(project(board, K, BROWN, False, rot, trans).astype(np.float32))
        right.append(
            project(board, K_RIGHT, BROWN, False, r @ rot, r @ trans + t).astype(np.float32)
        )
    result = cv2.stereoCalibrate(
        [grid] * len(left), left, right, K, np.array(BROWN), K_RIGHT, np.array(BROWN), SIZE,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-12),
    )
    r_found, t_found = result[5], result[6]
    assert np.abs(r_found - r).max() < 1e-4 and np.abs(t_found.ravel() - t).max() < 0.1
    return r_found, t_found


def write() -> None:
    out = FIXTURES / "opencv"
    out.mkdir(parents=True, exist_ok=True)
    pts = points()
    pixels: dict[str, Any] = {"points": pts.tolist()}

    def save(
        name: str, k: np.ndarray, d: list[float], fisheye: int | None = None, **extra: Any
    ) -> None:
        fs = cv2.FileStorage(str(out / f"{name}.yml"), cv2.FILE_STORAGE_WRITE)
        fs.write("image_width", SIZE[0])
        fs.write("image_height", SIZE[1])
        if fisheye is not None:
            fs.write("fisheye_model", fisheye)
        fs.write("camera_matrix", k)
        fs.write("distortion_coefficients", np.array(d, np.float64).reshape(-1, 1))
        for key, value in extra.items():
            fs.write(key, value)
        fs.release()

    for name, d in PINHOLE.items():
        save(name, K, d, fisheye=0, avg_reprojection_error=0.125)
        pixels[name] = project(pts, K, np.array(d), False).tolist()
    save("fisheye", K, FISHEYE, fisheye=1)
    pixels["fisheye"] = project(pts, K, np.array(FISHEYE), True).tolist()

    # No unit and no reference: the files say neither.
    r, t = stereo()
    save("stereo_left", K, BROWN)
    save("stereo_right", K_RIGHT, BROWN, R=r, T=t)
    pixels["stereo_left"] = project(pts, K, np.array(BROWN), False).tolist()
    pixels["stereo_right"] = project(
        pts * 1000.0, K_RIGHT, np.array(BROWN), False, r, t.ravel()
    ).tolist()
    (out / "pixels.json").write_text(json.dumps(pixels) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")


def read_opencv(path: Path) -> dict[str, Any]:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    assert fs.isOpened(), path
    camera: dict[str, Any] = {
        "size": [int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())],
        "fisheye": fs.getNode("fisheye_model").real() == 1,
        "k": fs.getNode("camera_matrix").mat(),
        "d": fs.getNode("distortion_coefficients").mat(),
    }
    if not fs.getNode("R").empty():
        assert fs.getNode("translation_unit").string() == "m", path
        assert fs.getNode("reference_camera").string(), path
        camera["r"], camera["t"] = fs.getNode("R").mat(), fs.getNode("T").mat().ravel()
    return camera


def floats(values: list[Any], where: str) -> np.ndarray:
    for value in values:
        assert type(value) is float, f"{where}: PyYAML reads {value!r} as {type(value).__name__}"
    return np.array(values)


def read_ros(path: Path) -> dict[str, Any]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert doc["camera_name"] == path.stem, path

    def matrix(key: str) -> np.ndarray:
        m = doc[key]
        return floats(m["data"], f"{path.name} {key}").reshape(m["rows"], m["cols"])

    k, p = matrix("camera_matrix"), matrix("projection_matrix")
    assert np.array_equal(matrix("rectification_matrix"), np.eye(3)), path
    assert np.array_equal(p, np.hstack([k, np.zeros((3, 1))])), path
    lengths = {"plumb_bob": 5, "rational_polynomial": 8, "equidistant": 4}
    d = matrix("distortion_coefficients")
    assert d.shape == (1, lengths[doc["distortion_model"]]), path
    return {
        "size": [doc["image_width"], doc["image_height"]],
        "fisheye": doc["distortion_model"] == "equidistant",
        "k": k,
        "d": d,
    }


def read_kalibr(path: Path) -> list[dict[str, Any]]:
    """The chain's cameras, each posed in cam0's frame, by the chain rule of
    Kalibr's wiki: ``T_cn_cnm1`` takes camera n-1's coordinates to camera n's."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    cameras, chain = [], np.eye(4)
    for index in range(len(doc)):
        cam = doc[f"cam{index}"]
        assert cam["camera_model"] == "pinhole", path
        fu, fv, pu, pv = floats(cam["intrinsics"], "intrinsics")
        d = floats(cam["distortion_coeffs"], "distortion_coeffs")
        assert len(d) == 4 and cam["distortion_model"] in ("radtan", "equidistant"), path
        if index > 0:
            step = np.array([floats(row, "T_cn_cnm1") for row in cam["T_cn_cnm1"]])
            chain = step @ chain
        assert all(type(n) is int for n in cam["resolution"]), path
        cameras.append(
            {
                "size": cam["resolution"],
                "fisheye": cam["distortion_model"] == "equidistant",
                "k": np.array([[fu, 0, pu], [0, fv, pv], [0, 0, 1]]),
                "d": d,
                "r": chain[:3, :3],
                "t": chain[:3, 3],
            }
        )
    return cameras


def check() -> None:
    ours = FIXTURES / "ours"
    expected = json.loads((ours / "pixels.json").read_text(encoding="utf-8"))
    pts = np.array(expected["points"])
    worst, count = 0.0, 0

    def compare(key: str, camera: dict[str, Any]) -> None:
        nonlocal worst, count
        assert camera["size"] == expected["sizes"][key], key
        got = project(pts, camera["k"], camera["d"], camera["fisheye"], camera.get("r"),
                      camera.get("t"))
        error = float(np.abs(got - np.array(expected["pixels"][key])).max())
        assert error < 1e-9, f"{key}: {error} px"
        worst, count = max(worst, error), count + 1

    for path in sorted((ours / "opencv").glob("*.yml")):
        compare(f"opencv/{path.stem}", read_opencv(path))
    for path in sorted((ours / "ros").glob("*.yaml")):
        compare(f"ros/{path.stem}", read_ros(path))
    for path in sorted((ours / "kalibr").glob("*.yaml")):
        for index, camera in enumerate(read_kalibr(path)):
            compare(f"kalibr/{path.stem}/cam{index}", camera)
    assert count == len(expected["pixels"]), "a camera of pixels.json has no file"
    print(f"{count} cameras, worst difference {worst:.2e} px")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["write", "check"])
    if parser.parse_args().command == "write":
        write()
    else:
        check()
    return 0


if __name__ == "__main__":
    sys.exit(main())
