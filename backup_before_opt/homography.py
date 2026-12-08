"""Ground-plane homography utilities."""
from pathlib import Path
import json
import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
CALIBRATION_FILE = PROJECT_ROOT / "calibrate.json"
DISTANCES_FILE = PROJECT_ROOT / "calibrate_distances.json"


def _load_calibration():
    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(f"Missing {CALIBRATION_FILE}")
    if not DISTANCES_FILE.exists():
        raise FileNotFoundError(f"Missing {DISTANCES_FILE}")

    pixel_data = json.loads(CALIBRATION_FILE.read_text())
    distance_data = json.loads(DISTANCES_FILE.read_text())

    try:
        pixel_list = [
            pixel_data["camera_pixels"][name]
            for name in ("top-left", "top-right", "bottom-right", "bottom-left")
        ]
        distance_list = [
            distance_data["distances"][name]
            for name in ("top-left", "top-right", "bottom-right", "bottom-left")
        ]
    except KeyError as exc:
        raise ValueError(f"Calibration is missing key: {exc}") from exc

    if len(pixel_list) != 4 or len(distance_list) != 4:
        raise ValueError("Exactly four source and four destination points are required.")

    return np.asarray(pixel_list, dtype=np.float32), np.asarray(distance_list, dtype=np.float32)


pts_src, pts_dst = _load_calibration()
H, status = cv2.findHomography(pts_src, pts_dst, method=0)
if H is None:
    raise RuntimeError("Could not compute homography from calibration points.")


def applyHomography(x1, y1, x2, y2, H_matrix=H):
    """Return ground-plane (x, y) for the bottom-center of a bounding box.

    Kept for single-box / backward-compat callers. For a whole frame of
    detections, use applyHomographyBatch instead — it's one cv2 call for
    N boxes rather than N separate calls.
    """
    foot_x = (float(x1) + float(x2)) / 2.0
    foot_y = float(y2)
    point = np.array([[[foot_x, foot_y]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point, H_matrix)[0, 0]
    return float(transformed[0]), float(transformed[1])


def applyHomographyBatch(xyxy, H_matrix=H):
    """Vectorized version of applyHomography for an (N, 4) array of boxes.

    xyxy: array-like of shape (N, 4) -> [x1, y1, x2, y2] rows.
    Returns an (N, 2) float32 array of ground-plane (x, y) points, in the
    same row order as the input. Returns an (0, 2) array for empty input.
    """
    xyxy = np.asarray(xyxy, dtype=np.float32)
    if xyxy.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    foot_x = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    foot_y = xyxy[:, 3]
    points = np.stack([foot_x, foot_y], axis=1).reshape(-1, 1, 2).astype(np.float32)
    transformed = cv2.perspectiveTransform(points, H_matrix)
    return transformed.reshape(-1, 2)


def image_to_ground(x, y, H_matrix=H):
    point = np.array([[[float(x), float(y)]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point, H_matrix)[0, 0]
    return float(transformed[0]), float(transformed[1])