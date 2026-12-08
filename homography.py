"""Ground-plane mapping: camera pixels -> meters on the floor.

Calibration lives in two files next to this script:

  calibrate.json          the ground points you clicked (raw camera pixels) and their
                          measured floor coordinates in meters, plus the image size.
                          Any number of points >= 4; more points spread over the whole
                          area you care about = more accurate, and lets the dashboard
                          show how far off each point is.
  lens_calibration.json   optional lens-distortion model (from the checkerboard step on
                          the dashboard's Calibration page). When present and enabled,
                          pixels are undistorted before the homography is applied.

Clicked points are always stored as RAW pixels, so adding/removing lens correction
later never invalidates the ground points -- the fit is simply redone.

The old 4-corner format (calibrate.json "camera_pixels" + calibrate_distances.json)
is still read if calibrate.json has no "points" list.

Everything here is safe to call from several threads; a new calibration is swapped in
as a single object, so workers never see a half-updated state.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
CALIBRATION_FILE = PROJECT_ROOT / "calibrate.json"
DISTANCES_FILE = PROJECT_ROOT / "calibrate_distances.json"   # legacy 4-corner format only
LENS_FILE = PROJECT_ROOT / "lens_calibration.json"
CALIBRATION_IMAGE = PROJECT_ROOT / "calibration" / "calibration_frame.jpg"
LEGACY_ORDER = ("top-left", "top-right", "bottom-right", "bottom-left")


def atomic_write_text(path: Path, text: str) -> None:
    """Write a file so that a power cut mid-write can never leave it half written
    (robots lose power all the time): write a temp file, fsync, then rename over."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Lens model
# ---------------------------------------------------------------------------

class Lens:
    """Pinhole camera matrix + distortion coefficients for one capture resolution."""

    def __init__(self, width: int, height: int, camera_matrix, dist_coeffs, rms: float = 0.0, views: int = 0):
        self.width, self.height = int(width), int(height)
        self.K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        self.rms = float(rms)
        self.views = int(views)

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def undistort(self, pixels) -> np.ndarray:
        """Raw pixels -> where they would be with a perfect (distortion-free) lens."""
        target = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if target.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        ideal = cv2.undistortPoints(target.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
        # OpenCV's built-in solver stops after a few iterations, which leaves pixel-level
        # error near the corners of wide lenses. Polish with a few damped Newton steps.
        residual = target - self.distort(ideal)
        error = np.linalg.norm(residual, axis=1)
        step_eps = 0.25
        for _ in range(8):
            if float(error.max()) < 1e-3:
                break
            base = self.distort(ideal)
            jx = (self.distort(ideal + [step_eps, 0.0]) - base) / step_eps
            jy = (self.distort(ideal + [0.0, step_eps]) - base) / step_eps
            jacobian = np.stack([jx, jy], axis=2)
            try:
                step = np.linalg.solve(jacobian, residual[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                break
            scale = np.ones(len(ideal))
            for _ in range(6):  # backtrack per point until the error actually drops
                trial = ideal + step * scale[:, None]
                trial_residual = target - self.distort(trial)
                trial_error = np.linalg.norm(trial_residual, axis=1)
                better = trial_error < error
                if better.all():
                    break
                scale = np.where(better, scale, scale * 0.5)
            accept = trial_error < error
            ideal = np.where(accept[:, None], trial, ideal)
            residual = np.where(accept[:, None], trial_residual, residual)
            error = np.where(accept, trial_error, error)
        return ideal

    def distort(self, pixels) -> np.ndarray:
        """Inverse of undistort: ideal pixels -> raw camera pixels (for drawing overlays)."""
        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        normalized = np.column_stack([(pts[:, 0] - cx) / fx, (pts[:, 1] - cy) / fy, np.ones(len(pts))])
        projected, _ = cv2.projectPoints(normalized, np.zeros(3), np.zeros(3), self.K, self.dist)
        return projected.reshape(-1, 2)

    def to_dict(self) -> dict:
        return {
            "image_size": [self.width, self.height],
            "camera_matrix": self.K.tolist(),
            "dist_coeffs": self.dist.tolist(),
            "rms_px": round(self.rms, 4),
            "views": self.views,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Lens":
        width, height = data["image_size"]
        return cls(width, height, data["camera_matrix"], data["dist_coeffs"],
                   data.get("rms_px", 0.0), data.get("views", 0))


def load_lens_file() -> Lens | None:
    if not LENS_FILE.exists():
        return None
    try:
        return Lens.from_dict(json.loads(LENS_FILE.read_text()))
    except Exception as exc:
        print(f"[homography] ignoring unreadable {LENS_FILE.name}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Ground calibration (one fitted homography)
# ---------------------------------------------------------------------------

def _spread_ok(points: np.ndarray) -> bool:
    """False if the points are (nearly) all on one line or all in one spot."""
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return singular[0] > 1e-6 and singular[1] > 1e-3 * singular[0]


class GroundCalibration:
    def __init__(self, pixels, world, image_size=None, lens: Lens | None = None):
        self.pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        self.world = np.asarray(world, dtype=np.float64).reshape(-1, 2)
        self.image_size = (int(image_size[0]), int(image_size[1])) if image_size else None
        self.lens = lens

        if len(self.pixels) != len(self.world):
            raise ValueError("Every clicked point needs a matching floor coordinate.")
        if len(self.pixels) < 4:
            raise ValueError(f"Need at least 4 complete points (have {len(self.pixels)}).")
        if not (np.all(np.isfinite(self.pixels)) and np.all(np.isfinite(self.world))):
            raise ValueError("A point has a missing or invalid number.")
        if not _spread_ok(self.world):
            raise ValueError("The floor coordinates are all in a straight line (or the same spot); "
                             "spread the points out in both X and Y.")
        if not _spread_ok(self.pixels):
            raise ValueError("The clicked pixels are all in a straight line (or the same spot).")

        src = self._undistort(self.pixels)
        # Least squares over ALL points (method 0). With hand-measured points every point
        # matters; the per-point errors below show which one is wrong instead of RANSAC
        # silently throwing it away.
        H, _ = cv2.findHomography(src, self.world, 0)
        if H is None or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
            raise ValueError("Could not fit the points. Check for swapped X/Y or a typo in a coordinate.")
        self.H = H
        self.Hinv = np.linalg.inv(H)

        homogeneous = np.column_stack([src, np.ones(len(src))]) @ H.T
        w = homogeneous[:, 2]
        if not (np.all(w > 0) or np.all(w < 0)):
            raise ValueError("The points don't fit one flat floor (some land 'behind the horizon'). "
                             "Usually one coordinate has the wrong sign or X and Y are swapped.")
        self._w_sign = 1.0 if w[0] > 0 else -1.0

        fitted = homogeneous[:, :2] / w[:, None]
        self.errors_m = np.linalg.norm(fitted - self.world, axis=1)

    def _undistort(self, pixels) -> np.ndarray:
        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        return self.lens.undistort(pts) if self.lens is not None else pts

    def pixel_to_world(self, pixels) -> np.ndarray:
        pts = self._undistort(pixels)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H)
        return out.reshape(-1, 2).astype(np.float32)

    def pixel_to_world_checked(self, pixels) -> tuple[np.ndarray, np.ndarray]:
        """Like pixel_to_world, plus a mask that is False for pixels above the horizon
        (they don't land on the floor in front of the camera)."""
        pts = self._undistort(pixels)
        if pts.size == 0:
            return np.empty((0, 2)), np.empty(0, dtype=bool)
        homogeneous = np.column_stack([pts, np.ones(len(pts))]) @ self.H.T
        w = homogeneous[:, 2]
        on_floor = (w * self._w_sign) > 1e-9
        safe_w = np.where(np.abs(w) < 1e-12, 1e-12, w)
        return homogeneous[:, :2] / safe_w[:, None], on_floor

    def view_extent(self, width: int, height: int) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) in meters of the floor the camera can see.

        The bottom of the picture gives the near edge. The top of the picture often
        reaches the horizon (infinitely far), so the far side is limited to the
        calibrated points plus half their spread -- past that, positions are guesses.
        """
        lo, hi = self.world.min(axis=0), self.world.max(axis=0)
        reach = np.maximum((hi - lo) * 0.5, 0.5)
        limit_lo, limit_hi = lo - reach, hi + reach

        xs = np.linspace(0, width - 1, 32)
        ys = np.linspace(0, height - 1, 32)
        grid = np.array([[x, y] for y in ys for x in xs], dtype=np.float64)
        floor, on_floor = self.pixel_to_world_checked(grid)
        inside = on_floor & np.all((floor >= limit_lo) & (floor <= limit_hi), axis=1)
        points = np.vstack([self.world, floor[inside]])
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        return float(x_min), float(x_max), float(y_min), float(y_max)

    def world_to_pixel(self, world) -> tuple[np.ndarray, np.ndarray]:
        """Floor meters -> raw pixels. Returns (pixels Nx2, visible mask)."""
        pts = np.asarray(world, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.column_stack([pts, np.ones(len(pts))]) @ self.Hinv.T
        w = homogeneous[:, 2]
        visible = (w * self._w_sign) > 1e-9
        safe_w = np.where(np.abs(w) < 1e-12, 1e-12, w)
        ideal = homogeneous[:, :2] / safe_w[:, None]
        if self.lens is not None and len(ideal):
            ideal = self.lens.distort(ideal)
        return ideal, visible

    def grid_polylines(self, width: int, height: int) -> list[list[list[float]]]:
        """Floor grid lines (1 m, or 0.5 m for small areas) projected into the raw image,
        so you can see at a glance whether the calibration matches the real floor."""
        lo = np.floor(self.world.min(axis=0)) - 1.0
        hi = np.ceil(self.world.max(axis=0)) + 1.0
        span = float(max(hi - lo))
        step = 0.5 if span <= 6 else 1.0
        limit = 3.0 * max(width, height)
        lines = []

        def add_line(points_world):
            pixels, visible = self.world_to_pixel(points_world)
            current = []
            for (u, v), ok in zip(pixels, visible):
                if ok and -limit < u < limit and -limit < v < limit:
                    current.append([round(float(u), 1), round(float(v), 1)])
                else:
                    if len(current) > 1:
                        lines.append(current)
                    current = []
            if len(current) > 1:
                lines.append(current)

        samples = 40
        for x in np.arange(lo[0], hi[0] + 1e-9, step):
            ys = np.linspace(lo[1], hi[1], samples)
            add_line(np.column_stack([np.full(samples, x), ys]))
        for y in np.arange(lo[1], hi[1] + 1e-9, step):
            xs = np.linspace(lo[0], hi[0], samples)
            add_line(np.column_stack([xs, np.full(samples, y)]))
        return lines

    def describe(self, width: int | None = None, height: int | None = None, with_grid: bool = True) -> dict:
        width = width or (self.image_size[0] if self.image_size else 0)
        height = height or (self.image_size[1] if self.image_size else 0)
        fitted_px, _ = self.world_to_pixel(self.world)
        errors_cm = (self.errors_m * 100.0).round(1).tolist()
        out = {
            "ok": True,
            "points": len(self.pixels),
            "errors_cm": errors_cm,
            "mean_error_cm": round(float(np.mean(self.errors_m) * 100.0), 1),
            "max_error_cm": round(float(np.max(self.errors_m) * 100.0), 1),
            "fitted_px": np.round(fitted_px, 1).tolist(),
            "H": self.H.tolist(),
            "lens_used": self.lens is not None,
            "lens": ({"K": self.lens.K.tolist(), "dist": self.lens.dist.tolist()} if self.lens else None),
            "image_size": list(self.image_size) if self.image_size else None,
        }
        if with_grid and width and height:
            out["grid"] = self.grid_polylines(width, height)
        return out


# ---------------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------------

def _image_size_of(path: Path):
    image = cv2.imread(str(path)) if path.exists() else None
    return (image.shape[1], image.shape[0]) if image is not None else None


def load_points_file():
    """Returns (pixels, world, image_size, description) or None if not calibrated yet."""
    if not CALIBRATION_FILE.exists():
        return None
    data = json.loads(CALIBRATION_FILE.read_text())

    if isinstance(data.get("points"), list):
        pixels = [p["pixel"] for p in data["points"]]
        world = [p["world"] for p in data["points"]]
        return pixels, world, data.get("image_size"), f"{len(pixels)} points"

    # Legacy: 4 named corners split across calibrate.json + calibrate_distances.json.
    if "camera_pixels" in data and DISTANCES_FILE.exists():
        distances = json.loads(DISTANCES_FILE.read_text())["distances"]
        pixels = [data["camera_pixels"][name] for name in LEGACY_ORDER]
        world = [distances[name] for name in LEGACY_ORDER]
        return pixels, world, _image_size_of(CALIBRATION_IMAGE), "4 points (old format)"
    raise ValueError(f"{CALIBRATION_FILE.name} has no 'points' list.")


def write_points_file(pixels, world, image_size) -> None:
    payload = {
        "version": 2,
        "note": "pixel = raw camera pixel [x, y]; world = floor position in meters [X, Y]. "
                "Edit from the dashboard's Calibration page.",
        "image_size": [int(image_size[0]), int(image_size[1])] if image_size else None,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "points": [
            {"pixel": [round(float(px[0]), 2), round(float(px[1]), 2)],
             "world": [float(w[0]), float(w[1])]}
            for px, w in zip(pixels, world)
        ],
    }
    atomic_write_text(CALIBRATION_FILE, json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Live state used by the pipeline
# ---------------------------------------------------------------------------

_state_lock = threading.RLock()
_lens_file: Lens | None = None
_lens_enabled = True
_current: GroundCalibration | None = None
_loaded = None            # (pixels, world, image_size, description) as on disk
_error = ""


def _lens_for(image_size) -> Lens | None:
    """The lens model applies only if it was made at the same resolution."""
    if _lens_file is None or not _lens_enabled:
        return None
    if image_size and tuple(image_size) != _lens_file.size:
        return None
    return _lens_file


def fit(pixels, world, image_size) -> GroundCalibration:
    """Fit without saving (for the dashboard's live preview)."""
    with _state_lock:
        lens = _lens_for(image_size)
    return GroundCalibration(pixels, world, image_size, lens)


def _refit_locked() -> None:
    global _current, _error
    if _loaded is None:
        _current, _error = None, "not calibrated yet"
        return
    pixels, world, image_size, _ = _loaded
    try:
        _current = GroundCalibration(pixels, world, image_size, _lens_for(image_size))
        _error = ""
    except Exception as exc:
        _current, _error = None, f"calibration invalid: {exc}"


def reload() -> dict:
    """(Re)read both files from disk and refit."""
    global _lens_file, _loaded, _error
    with _state_lock:
        _lens_file = load_lens_file()
        try:
            _loaded = load_points_file()
        except Exception as exc:
            _loaded = None
            _error = f"could not read {CALIBRATION_FILE.name}: {exc}"
            print(f"[homography] {_error}")
            return info()
        _refit_locked()
        if _error:
            print(f"[homography] {_error}")
        return info()


def save(pixels, world, image_size) -> GroundCalibration:
    """Fit, write calibrate.json, and switch the live pipeline over to it."""
    global _loaded, _current, _error
    calibration = fit(pixels, world, image_size)  # raises on bad input -> nothing is written
    write_points_file(pixels, world, image_size)
    with _state_lock:
        _loaded = (calibration.pixels.tolist(), calibration.world.tolist(), image_size,
                   f"{len(calibration.pixels)} points")
        _current, _error = calibration, ""
    return calibration


def set_lens(lens: Lens | None) -> None:
    """Save (or delete, with None) the lens model and refit the ground points with it."""
    global _lens_file
    if lens is None:
        try:
            LENS_FILE.unlink()
        except FileNotFoundError:
            pass
    else:
        atomic_write_text(LENS_FILE, json.dumps(lens.to_dict(), indent=2))
    with _state_lock:
        _lens_file = lens
        _refit_locked()


def set_lens_enabled(enabled: bool) -> None:
    global _lens_enabled
    with _state_lock:
        if bool(enabled) == _lens_enabled:
            return
        _lens_enabled = bool(enabled)
        _refit_locked()


def current() -> GroundCalibration | None:
    return _current


def saved_points():
    """(pixels, world, image_size) currently on disk, or None."""
    with _state_lock:
        return None if _loaded is None else (_loaded[0], _loaded[1], _loaded[2])


def info() -> dict:
    with _state_lock:
        cal = _current
        lens = _lens_file
        out = {
            "calibrated": cal is not None,
            "error": _error,
            "source": _loaded[3] if _loaded else "",
            "image_size": list(_loaded[2]) if _loaded and _loaded[2] else None,
            "lens_file": lens is not None,
            "lens_enabled": _lens_enabled,
            "lens_size": list(lens.size) if lens else None,
            "lens_rms_px": round(lens.rms, 3) if lens else None,
            "lens_views": lens.views if lens else 0,
            "lens_used": bool(cal is not None and cal.lens is not None),
        }
        if cal is not None:
            out["points"] = len(cal.pixels)
            out["mean_error_cm"] = round(float(np.mean(cal.errors_m) * 100.0), 1)
            out["max_error_cm"] = round(float(np.max(cal.errors_m) * 100.0), 1)
        return out


EDGE_MARGIN_PX = 3.0      # a box this close to the left/right/bottom edge is cut off by the frame
RANGE_FACTOR = 2.0        # positions further than this many calibrated-area spans away are rejected
MIN_RANGE_M = 2.0


class FloorResult:
    """What floor_positions() found for one frame's boxes.

    positions:   Nx2 float32 floor (x, y) in meters; (0, 0) where valid is False.
    calibrated:  False if there is no usable calibration for this frame (none saved, or it
                 was made at a different camera resolution). Every position is then (0, 0).
    valid:       per box: the box bottom lands on the floor in front of the camera, within
                 a sane distance of the calibrated area. False = above the horizon / far
                 outside what the calibration can say anything about.
    clipped:     per box: the box touches the left, right or bottom edge of the picture,
                 so its bottom-center is not where the object meets the floor. The position
                 is then only approximate.
    cut_bottom:  per box: the box runs off the BOTTOM of the picture. The object is still a
                 real target, just closer than its position says: its position is the
                 nearest floor the camera can see, so the object is at least that close.
    reason:      why calibrated is False ("" when it is True).
    """

    __slots__ = ("positions", "calibrated", "valid", "clipped", "cut_bottom", "reason")

    def __init__(self, positions, calibrated, valid, clipped, cut_bottom, reason=""):
        self.positions, self.calibrated = positions, calibrated
        self.valid, self.clipped, self.cut_bottom, self.reason = valid, clipped, cut_bottom, reason


def resolution_mismatch(cal: GroundCalibration | None, frame_size) -> str:
    """A message if cal was made at a different resolution than frame_size, else ""."""
    if cal is None or not cal.image_size or not frame_size:
        return ""
    width, height = int(frame_size[0]), int(frame_size[1])
    if (width, height) == tuple(cal.image_size):
        return ""
    return (f"calibration was made at {cal.image_size[0]}x{cal.image_size[1]} "
            f"but the camera is {width}x{height}")


def _range_limits(cal: GroundCalibration) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = cal.world.min(axis=0), cal.world.max(axis=0)
    reach = np.maximum(float(np.max(hi - lo)) * RANGE_FACTOR, MIN_RANGE_M)
    return lo - reach, hi + reach


def floor_positions(xyxy, frame_size=None) -> FloorResult:
    """Bottom-center of each (x1, y1, x2, y2) box -> floor (x, y) in meters, plus whether
    each one can be trusted. frame_size = (width, height) of the picture the boxes are in."""
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    count = len(xyxy)
    cal = _current
    zeros = np.zeros((count, 2), dtype=np.float32)
    no = np.zeros(count, dtype=bool)

    if frame_size:
        width, height = float(frame_size[0]), float(frame_size[1])
        cut_bottom = xyxy[:, 3] >= height - 1 - EDGE_MARGIN_PX
        clipped = (cut_bottom | (xyxy[:, 0] <= EDGE_MARGIN_PX)
                   | (xyxy[:, 2] >= width - 1 - EDGE_MARGIN_PX))
    else:
        cut_bottom, clipped = no.copy(), no.copy()

    if cal is None:
        return FloorResult(zeros, False, no, clipped, cut_bottom, _error or "not calibrated yet")
    mismatch = resolution_mismatch(cal, frame_size)
    if mismatch:
        return FloorResult(zeros, False, no, clipped, cut_bottom, mismatch)
    if count == 0:
        return FloorResult(zeros, True, no, clipped, cut_bottom)

    feet = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, xyxy[:, 3]])
    floor, on_floor = cal.pixel_to_world_checked(feet)
    limit_lo, limit_hi = _range_limits(cal)
    valid = (on_floor & np.all(np.isfinite(floor), axis=1)
             & np.all((floor >= limit_lo) & (floor <= limit_hi), axis=1))
    # A box cut off at the bottom always counts as a target: its bottom edge is the bottom
    # row of the picture, which is the nearest floor in view, never above the horizon.
    valid |= cut_bottom & on_floor & np.all(np.isfinite(floor), axis=1)
    positions = np.where(valid[:, None], floor, 0.0).astype(np.float32)
    return FloorResult(positions, True, valid, clipped, cut_bottom)


def ground_points(xyxy, frame_size=None) -> tuple[np.ndarray, bool]:
    """Older interface: (Nx2 float32 positions, calibrated). Boxes that don't land on the
    floor come back as (0, 0); use floor_positions() to tell them apart."""
    result = floor_positions(xyxy, frame_size)
    return result.positions, result.calibrated


# --- backwards-compatible helpers ---------------------------------------------

def applyHomographyBatch(xyxy, H_matrix=None):
    return ground_points(xyxy)[0]


def applyHomography(x1, y1, x2, y2, H_matrix=None):
    point = ground_points([[x1, y1, x2, y2]])[0][0]
    return float(point[0]), float(point[1])


def image_to_ground(x, y, H_matrix=None):
    cal = _current
    if cal is None:
        return 0.0, 0.0
    point = cal.pixel_to_world([[x, y]])[0]
    return float(point[0]), float(point[1])


reload()
