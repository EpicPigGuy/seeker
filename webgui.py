"""
Testeye vision pipeline + web dashboard (camera.py is the same program).

Just run it -- on an Orange Pi it tunes itself:

    python webgui.py

and open  http://<pi-ip>:5801  from any laptop/phone on the robot network.

Everything you change on the dashboard is saved to webgui_settings.json next to
this file the moment you change it, and loaded again on the next start (reboot,
power cut, service restart). Ground calibration is saved to calibrate.json and the
optional lens correction to lens_calibration.json, both from the dashboard's
Calibration page. All three files are written atomically, so pulling the battery
mid-save can't corrupt them.

What it does automatically
--------------------------
* Picks ./best_rknn_model on a Rockchip board (falls back to best.pt, with a warning).
* Opens the camera through V4L2 as MJPG at 60 fps (change on the dashboard).
* Best-effort system tuning (needs root; skipped quietly otherwise): CPU/NPU
  "performance" governors, higher process priority, and on an RK3588 the Python
  process is pinned to the four fast A76 cores.
* Runs capture, inference, publishing and dashboard rendering on SEPARATE threads,
  and on RK3588 runs 3 inference workers so all 3 NPU cores stay busy. Frames that
  nobody has time for are dropped, so results are always from the freshest picture.
* Publishes to NetworkTables the moment a frame is done (no 100 ms batching).
* Reopens the camera by itself if it is unplugged or shows up late at boot.

Optional match mode: tick "Pause video while robot is enabled" on the dashboard
(off by default) and the video/chart streams stop while the robot is enabled and
come back when it is disabled. Detection + NetworkTables never pause.

FRC field firewall note: only TCP 1180-1190 and 5800-5810 are open to teams, so the
default port here is 5801 (not 8080). Check this year's Game Manual for the list.

Requires: pip install flask opencv-python numpy ultralytics pyntcore
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

import camera_time
import homography
import tracker

try:
    import robotApi
except ImportError:
    robotApi = None
    print("No robot api!")

try:
    import torch
except ImportError:
    torch = None


SCRIPT_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = SCRIPT_DIR / "webgui_settings.json"
CAPTURES_DIR = SCRIPT_DIR / "calibration" / "captures"   # frames captured on the Calibration page
MAX_CAPTURES = 30                                          # oldest are deleted beyond this
IS_LINUX = sys.platform.startswith("linux")


def _read_board() -> str:
    try:
        return Path("/proc/device-tree/compatible").read_bytes().replace(b"\0", b" ").decode(errors="ignore").lower()
    except OSError:
        return ""


BOARD = _read_board()
IS_ROCKCHIP = "rockchip" in BOARD
STARTED_AT = time.monotonic()


# ---------------------------------------------------------------------------
# Sharing a Pi with Walleye (team 2767's AprilTag program)
# ---------------------------------------------------------------------------
# Walleye opens EVERY USB camera on its Pi (except ones set to DISABLED on its page),
# runs AprilTag detection on the CPU, and manages the Ethernet IP itself. If both run
# on one Pi, Testeye must not take Walleye's cameras or out-prioritize it.

WALLEYE_SERVICE = Path("/etc/systemd/system/walleye.service")


def walleye_processes() -> list[int]:
    """PIDs of a running Walleye on this computer (native install or Docker)."""
    if not IS_LINUX:
        return []
    pids, me = [], os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            argv = [a.decode(errors="ignore") for a in (entry / "cmdline").read_bytes().split(b"\0") if a]
            # Must be a Python interpreter running a script called init.py ...
            if not argv or not os.path.basename(argv[0]).lower().startswith("python"):
                continue
            script = next((a for a in argv[1:] if a.endswith("init.py")), None)
            if script is None:
                continue
            # ... that is Walleye's: in a wallEYE folder, or (Docker) next to its web_interface/state.py.
            cwd = entry / "cwd"
            if "walleye" in script.lower() or ((cwd / "web_interface").is_dir() and (cwd / "state.py").is_file()):
                pids.append(int(entry.name))
        except OSError:
            continue
    return pids


def walleye_installed() -> bool:
    return IS_LINUX and (WALLEYE_SERVICE.exists() or bool(walleye_processes()))


def process_age_seconds(pid: int) -> float:
    try:
        start_ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return uptime - start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return 0.0


def cameras_in_use_by_others() -> set[str]:
    """Real /dev/videoN paths that another process has open (needs root to see them all)."""
    used, me = set(), os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            for fd in (entry / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target.startswith("/dev/video"):
                    used.add(target)
        except OSError:
            continue
    return used


# ---------------------------------------------------------------------------
# Settings (saved to disk on every change)
# ---------------------------------------------------------------------------

# name: (type, default, min, max). Everything here is editable on the dashboard and
# survives restarts. Add a setting = add a line here (+ a control in the HTML).
SETTING_SPECS: dict[str, tuple] = {
    # detection
    "confidence":         (float, 0.25, 0.01, 0.99),
    "imgsz":              (int, 640, 64, 1920),
    "cpu_threads":        (int, 0, 0, 64),        # 0 = OpenCV default
    # dashboard
    "jpeg_quality":       (int, 80, 10, 100),
    "frame_interval":     (int, 1, 1, 30),        # send 1 of every N processed frames
    "stream_fps_cap":     (int, 20, 1, 60),
    "scale":              (float, 40.0, 5.0, 200.0),   # manual chart scale (px per meter)
    "chart_auto":         (bool, True, None, None),    # size the chart from the calibration
    "show_boxes":         (bool, True, None, None),
    "show_chart":         (bool, True, None, None),
    "pause_when_enabled": (bool, False, None, None),
    # robot
    "target_hz":          (int, 50, 1, 250),
    "team":               (int, 2767, 0, 25999),  # FRC team 2767; 0 = use TESTEYE_TEAM / settings.py
    # camera (changing size/fps/format reopens the camera)
    "cam_width":          (int, 0, 0, 4096),      # 0 = camera default
    "cam_height":         (int, 0, 0, 4096),
    "cam_fps":            (int, 60, 0, 240),      # 0 = don't ask
    "cam_mjpg":           (bool, True, None, None),
    "exposure_auto":      (bool, True, None, None),
    "exposure":           (float, 100.0, -20.0, 100000.0),
    "gain":               (float, -1.0, -1.0, 10000.0),   # -1 = leave alone
    "wb_auto":            (bool, True, None, None),
    "wb_temp":            (int, 4600, 1000, 10000),
    # calibration
    "lens_correction":    (bool, True, None, None),
    "cb_cols":            (int, 9, 3, 30),        # checkerboard inner corners
    "cb_rows":            (int, 6, 3, 30),
}
CAMERA_OPEN_KEYS = ("cam_width", "cam_height", "cam_fps", "cam_mjpg")
CAMERA_PROP_KEYS = ("exposure_auto", "exposure", "gain", "wb_auto", "wb_temp")


class Settings:
    """Thread-safe settings store that writes itself to disk on every change."""

    def __init__(self, path: Path | None):
        self._path = path
        self._lock = threading.RLock()
        self._save_lock = threading.Lock()
        self._values = {name: spec[1] for name, spec in SETTING_SPECS.items()}
        self._listeners = []
        self.imgsz_locked = False   # RKNN models have their input size baked in
        self.version = 0            # bumps on every change (FrameSource watches it)
        self.load_message = ""
        self.save_error = ""

    def __getattr__(self, name):  # settings.confidence etc.; only called for unknown attributes
        values = self.__dict__.get("_values")
        if values is not None and name in values:
            return values[name]
        raise AttributeError(name)

    @staticmethod
    def coerce(name: str, value):
        typ, _default, lo, hi = SETTING_SPECS[name]
        if typ is bool:
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be a number")
        number = typ(round(number)) if typ is int else number
        if lo is not None:
            number = max(lo, number)
        if hi is not None:
            number = min(hi, number)
        return typ(number)

    def set_default(self, name: str, value) -> None:
        """Change a default before load(); a saved value still wins."""
        self._values[name] = self.coerce(name, value)

    def load(self) -> None:
        if self._path is None or not self._path.exists():
            self.load_message = "no saved settings yet (defaults)"
            return
        try:
            data = json.loads(self._path.read_text())
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
        except Exception as exc:
            bad = self._path.with_name(self._path.name + ".bad")
            try:
                os.replace(self._path, bad)
            except OSError:
                pass
            self.load_message = f"saved settings were unreadable ({exc}); moved to {bad.name}, using defaults"
            print(f"[settings] {self.load_message}")
            return
        loaded = 0
        for name, value in data.items():
            if name in SETTING_SPECS:
                try:
                    self._values[name] = self.coerce(name, value)
                    loaded += 1
                except (TypeError, ValueError):
                    pass
        self.load_message = f"loaded {loaded} saved settings from {self._path.name}"
        print(f"[settings] {self.load_message}")

    def save(self) -> bool:
        if self._path is None:
            return True
        with self._lock:
            data = dict(self._values)
        try:
            with self._save_lock:
                homography.atomic_write_text(self._path, json.dumps(data, indent=2, sort_keys=True))
            self.save_error = ""
            return True
        except OSError as exc:
            self.save_error = f"could not save settings: {exc}"
            print(f"[settings] {self.save_error}")
            return False

    def add_listener(self, callback) -> None:
        self._listeners.append(callback)

    def lock_imgsz(self, size: int) -> None:
        with self._lock:
            self._values["imgsz"] = int(size)
            self.imgsz_locked = True
            self.version += 1

    def as_dict(self) -> dict:
        with self._lock:
            out = dict(self._values)
            out["imgsz_locked"] = self.imgsz_locked
            return out

    def update(self, patch: dict, save: bool = True) -> dict:
        """Apply the known keys of patch; returns {name: new_value} for what changed."""
        changed = {}
        with self._lock:
            for name, value in (patch or {}).items():
                if name not in SETTING_SPECS or (name == "imgsz" and self.imgsz_locked):
                    continue
                try:
                    value = self.coerce(name, value)
                except (TypeError, ValueError):
                    continue
                if self._values[name] != value:
                    self._values[name] = value
                    changed[name] = value
            if changed:
                self.version += 1
        if changed:
            if save:
                self.save()
            for callback in self._listeners:
                try:
                    callback(changed)
                except Exception:
                    traceback.print_exc()
        return changed


@dataclass
class Status:
    """Read-only info about the running pipeline, for the dashboard readout."""
    hz: float = 0.0
    update_ms: float = 0.0
    stutters: int = 0            # gaps >= 0.3 s between published results
    late_frames: int = 0         # gaps > 1.5x the robot loop period
    detections: int = 0
    model_path: str = ""
    rknn_mode: bool = False
    device: str = ""
    camera_ok: bool = False
    camera_fps: float = 0.0
    frame_size: str = ""
    workers: int = 0
    tuning: str = ""
    error: str = ""
    camera_report: dict = field(default_factory=dict)
    last_publish: float = 0.0    # perf_counter() of the last result sent to the robot
    worker_errors: int = 0       # frames an inference worker failed on
    worker_error: str = ""       # the latest such failure
    last_worker_error: float = 0.0

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    STALE_AFTER_S = 0.5          # nothing published for this long -> show 0 Hz, not the last value
    ERROR_SHOWN_S = 3.0          # a worker failure stays on the dashboard this long

    def as_dict(self) -> dict:
        with self._lock:
            now = time.perf_counter()
            fresh = self.last_publish > 0 and now - self.last_publish < self.STALE_AFTER_S
            error = self.error
            if not error and self.worker_error and now - self.last_worker_error < self.ERROR_SHOWN_S:
                error = f"detection is failing ({self.worker_errors} frames so far): {self.worker_error}"
            return {
                "hz": round(self.hz, 2) if fresh else 0.0,
                "update_ms": round(self.update_ms, 1) if fresh else 0.0,
                "stutters": self.stutters,
                "late_frames": self.late_frames,
                "detections": self.detections,
                "model_path": self.model_path,
                "rknn_mode": self.rknn_mode,
                "device": self.device,
                "camera_ok": self.camera_ok,
                "camera_fps": round(self.camera_fps, 1),
                "frame_size": self.frame_size,
                "workers": self.workers,
                "tuning": self.tuning,
                "error": error,
                "worker_errors": self.worker_errors,
                "camera_report": dict(self.camera_report),
            }


@dataclass
class Timing:
    """EMA-smoothed per-stage timing, in milliseconds, for the 'where is the time
    going' pie chart. Stages run on different threads, so the slices are "average
    time per frame spent in each stage"; a big idle slice is GOOD (it means the
    camera is the limit, not the compute).
    """
    capture_ms: float = 0.0      # a worker idling until the camera delivers a frame
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    render_ms: float = 0.0       # dashboard draw + JPEG encode (own thread)
    publish_ms: float = 0.0
    latency_ms: float = 0.0      # camera frame arrived -> published to NetworkTables

    _alpha: float = 0.15
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _ema(self, previous: float, new: float) -> float:
        return new if previous <= 0.0 else (self._alpha * new + (1 - self._alpha) * previous)

    def record_worker(self, wait: float, inference: float, postprocess: float,
                      publish: float, latency: float) -> None:
        with self._lock:
            self.capture_ms = self._ema(self.capture_ms, wait)
            self.inference_ms = self._ema(self.inference_ms, inference)
            self.postprocess_ms = self._ema(self.postprocess_ms, postprocess)
            self.publish_ms = self._ema(self.publish_ms, publish)
            self.latency_ms = self._ema(self.latency_ms, latency)

    def record_render(self, render: float) -> None:
        with self._lock:
            self.render_ms = self._ema(self.render_ms, render)

    def decay_render(self) -> None:
        """No viewers -> no rendering; let the pie slice fade out instead of freezing."""
        with self._lock:
            self.render_ms *= 0.5
            if self.render_ms < 0.05:
                self.render_ms = 0.0

    def as_dict(self) -> dict:
        with self._lock:
            total = (self.capture_ms + self.inference_ms + self.postprocess_ms
                     + self.render_ms + self.publish_ms)
            return {
                "capture_ms": round(self.capture_ms, 2),
                "inference_ms": round(self.inference_ms, 2),
                "postprocess_ms": round(self.postprocess_ms, 2),
                "render_ms": round(self.render_ms, 2),
                "publish_ms": round(self.publish_ms, 2),
                "latency_ms": round(self.latency_ms, 2),
                "total_ms": round(total, 2),
            }


class FrameBus:
    """Holds the latest encoded JPEG for each stream and tracks how many browser
    clients are pulling each one. Rendering only happens while somebody watches,
    and a stream only sends a frame when there is a NEW one.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg: dict[str, bytes | None] = {"video": None, "chart": None}
        self._ver: dict[str, int] = {"video": 0, "chart": 0}
        self._viewers: dict[str, int] = {"video": 0, "chart": 0}

    def publish(self, kind: str, jpeg_bytes: bytes) -> None:
        with self._cond:
            self._jpeg[kind] = jpeg_bytes
            self._ver[kind] += 1
            self._cond.notify_all()

    def wait_frame(self, kind: str, last_ver: int, timeout: float):
        """Block until a frame newer than last_ver exists. Returns (ver, jpeg|None)."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._jpeg[kind] is not None and self._ver[kind] != last_ver, timeout)
            if self._jpeg[kind] is None or self._ver[kind] == last_ver:
                return last_ver, None
            return self._ver[kind], self._jpeg[kind]

    def enter(self, kind: str) -> None:
        with self._cond:
            self._viewers[kind] += 1

    def exit(self, kind: str) -> None:
        with self._cond:
            self._viewers[kind] = max(0, self._viewers[kind] - 1)
            if self._viewers[kind] == 0:
                self._jpeg[kind] = None  # drop stale frame so a re-connect doesn't show old data

    def active(self, kind: str) -> bool:
        with self._cond:
            return self._viewers[kind] > 0

    def viewer_counts(self) -> tuple[int, int]:
        with self._cond:
            return self._viewers["video"], self._viewers["chart"]


# ---------------------------------------------------------------------------
# Platform tuning (best effort, never fatal)
# ---------------------------------------------------------------------------

def _write_sysfs(path: str, value: str) -> bool:
    try:
        with open(path, "w") as handle:
            handle.write(value)
        return True
    except OSError:
        return False


def tune_system() -> str:
    """Apply what we can without being told to. Returns a one-line summary."""
    if not IS_LINUX:
        return "not Linux: no system tuning"
    applied, skipped = [], []

    if walleye_installed():
        # Walleye's AprilTag tracking runs on the CPU and matters more for driving, so
        # Testeye runs at LOWER priority than it and isn't pinned to the fast cores
        # (inference is on the NPU anyway). The performance governor helps both.
        try:
            current = os.nice(0)
            if current < 5:
                os.nice(5 - current)
            applied.append("lower priority than Walleye (Walleye found on this Pi)")
        except OSError:
            skipped.append("lower priority")
        governors = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")
        governors += [p for p in glob.glob("/sys/class/devfreq/*/governor") if "npu" in p.lower()]
        if governors and sum(_write_sysfs(path, "performance") for path in governors) == len(governors):
            applied.append("CPU/NPU performance governor")
        return "applied: " + ", ".join(applied) + (" | skipped: " + ", ".join(skipped) if skipped else "")

    try:
        os.nice(-10)
        applied.append("priority")
    except (OSError, AttributeError):
        skipped.append("priority")

    if "rk3588" in BOARD and hasattr(os, "sched_setaffinity"):
        try:  # cpu4-7 are the Cortex-A76 cores on the RK3588; 0-3 are slow A55s
            os.sched_setaffinity(0, {4, 5, 6, 7})
            applied.append("big-core pinning")
        except OSError:
            skipped.append("big-core pinning")

    governors = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")
    governors += [p for p in glob.glob("/sys/class/devfreq/*/governor") if "npu" in p.lower()]
    if governors:
        done = sum(_write_sysfs(path, "performance") for path in governors)
        (applied if done == len(governors) else skipped).append("CPU/NPU performance governor")

    if skipped:
        return "applied: " + (", ".join(applied) or "nothing") + " | skipped (need root): " + ", ".join(skipped)
    return "applied: " + (", ".join(applied) or "nothing to do")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def is_rknn_model(model_path: Path) -> bool:
    """RKNN exports are a directory ending in '_rknn_model', not a .pt file."""
    return model_path.is_dir() and model_path.name.endswith("_rknn_model")


def rknn_export_imgsz(model_path: Path) -> int | None:
    """The input size an RKNN model was exported at (from its metadata.yaml)."""
    try:
        import yaml
        meta = yaml.safe_load((model_path / "metadata.yaml").read_text())
        size = meta.get("imgsz")
        return int(max(size)) if isinstance(size, (list, tuple)) else int(size)
    except Exception:
        return None


def resolve_model(arg: str | None) -> Path:
    if arg:
        path = Path(arg)
        return path if path.exists() else (SCRIPT_DIR / arg)
    rknn = SCRIPT_DIR / "best_rknn_model"
    if IS_ROCKCHIP and rknn.is_dir():
        return rknn
    return SCRIPT_DIR / "best.pt"


def default_workers(rknn_mode: bool) -> int:
    """One inference worker per NPU core, so the NPU never waits on Python."""
    if not rknn_mode:
        return 1
    if "rk3588" in BOARD:
        return 3
    if "rk3576" in BOARD:
        return 2
    return 1


def load_model(model_path: Path, device_arg: str | None):
    from ultralytics import YOLO  # imported here so --help and the calibration tools start fast

    rknn_mode = is_rknn_model(model_path)
    model = YOLO(str(model_path))
    if rknn_mode:
        device = None  # RKNN runtime manages the NPU itself
    else:
        if device_arg:
            device = device_arg
        elif torch is not None and torch.cuda.is_available():
            device = "cuda:0"
        elif torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        model.to(device)
    return model, device, rknn_mode


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

def _fourcc_text(value: float) -> str:
    code = int(value)
    text = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return text if text.isprintable() and text.strip() else str(code)


class FrameSource:
    """Reads the camera on its own thread and hands each frame to exactly ONE
    consumer (the freshest unclaimed frame wins; older ones are dropped, so the
    pipeline can never fall behind real time). Survives the camera being late
    to enumerate at boot or being unplugged and replugged mid-run.

    Camera settings from the dashboard (size, fps, MJPG, exposure, gain, white
    balance) are applied here, on the camera thread, so they never race a read.
    A video file path also works as the source (it loops) -- handy for testing.
    """

    def __init__(self, source, backend: int, settings: Settings):
        self._source, self._settings = source, settings
        self._is_file = isinstance(source, str) and Path(source).is_file()
        self._backend = cv2.CAP_ANY if self._is_file else backend
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._seq = 0
        self._claimed = 0
        self._stop = threading.Event()
        self._seen_version = -1
        self._open_key = None
        self._props_key = None
        self._file_period = 0.0
        self.wait_reason = ""
        self.ok = False
        self.width = 0
        self.height = 0
        self.fps = 0.0               # measured, smoothed
        self.report: dict = {}
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    # -- device handling ----------------------------------------------------
    def _resolve_source(self):
        """'auto' = the first USB camera on Linux that no other program is using (by its
        stable /dev/v4l/by-id name, because on an Orange Pi 5 /dev/video0 is usually one of
        the board's own video devices), otherwise camera index 0. Re-checked on every
        (re)open, so a camera plugged in after boot is still found.

        If Walleye is on this Pi, wait until it has opened its cameras, then take one it
        isn't using, so Testeye can never steal a Walleye camera. Returns None to mean
        "not yet" (the reason is shown on the dashboard)."""
        self.wait_reason = ""
        if self._source != "auto":
            return self._source
        if not IS_LINUX:
            return 0
        usb = sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))
        if walleye_installed():
            pids = walleye_processes()
            if not pids and time.monotonic() - STARTED_AT < 90:
                self.wait_reason = "Walleye is installed on this Pi but not running yet; waiting so Testeye doesn't take its camera"
                return None
            if pids and min(process_age_seconds(pid) for pid in pids) < 20:
                self.wait_reason = "waiting for Walleye to open its cameras first"
                return None
        if usb:
            taken = cameras_in_use_by_others()
            free = [cam for cam in usb if os.path.realpath(cam) not in taken]
            if free:
                return free[0]
            self.wait_reason = ("every USB camera is already in use by another program (Walleye?). On Walleye's page "
                                "(port 5800) set the camera meant for Testeye to DISABLED, then restart Walleye")
            return None
        if IS_ROCKCHIP:
            # /dev/video0 on these boards is one of the board's own video blocks, not a camera:
            # opening it gives errors or garbage. Wait for a USB camera instead.
            self.wait_reason = "no USB camera found; plug one in (it is picked up without a restart)"
            return None
        return 0

    def _open(self, cur: dict):
        device = self._resolve_source()
        if device is None:
            self.report = {"waiting": self.wait_reason}
            return None
        cap = cv2.VideoCapture(device, self._backend)
        if not cap.isOpened():
            cap.release()
            return None
        self._device = device
        if self._is_file:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            self._file_period = 1.0 / max(1.0, min(240.0, fps))
        else:
            # Order matters on V4L2: pixel format first, then size, then rate.
            if cur["cam_mjpg"]:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if cur["cam_width"] and cur["cam_height"]:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cur["cam_width"])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cur["cam_height"])
            elif cur["cam_width"] or cur["cam_height"]:
                print("[camera] only one of width/height is set; both are needed, so the camera "
                      "default size is used")
            if cur["cam_fps"]:
                cap.set(cv2.CAP_PROP_FPS, cur["cam_fps"])
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._open_key = tuple(cur[k] for k in CAMERA_OPEN_KEYS)
        self._props_key = None
        self._apply_props(cap, cur)
        return cap

    def _apply_props(self, cap, cur: dict) -> None:
        key = tuple(cur[k] for k in CAMERA_PROP_KEYS)
        if key == self._props_key:
            return
        self._props_key = key
        if not self._is_file:
            # V4L2 uses 3 = auto / 1 = manual; DirectShow/MSMF on Windows use 0.75 / 0.25.
            auto_on, auto_off = (3, 1) if self._backend == cv2.CAP_V4L2 else (0.75, 0.25)
            try:
                if cur["exposure_auto"]:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto_on)
                else:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto_off)
                    cap.set(cv2.CAP_PROP_EXPOSURE, cur["exposure"])
                if cur["gain"] >= 0:
                    cap.set(cv2.CAP_PROP_GAIN, cur["gain"])
                if cur["wb_auto"]:
                    cap.set(cv2.CAP_PROP_AUTO_WB, 1)
                else:
                    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
                    cap.set(cv2.CAP_PROP_WB_TEMPERATURE, cur["wb_temp"])
            except Exception as exc:  # some drivers throw instead of returning False
                print(f"[camera] could not apply a camera setting: {exc}")
        self._update_report(cap)

    def _update_report(self, cap) -> None:
        def get(prop):
            try:
                value = cap.get(prop)
                return round(float(value), 3)
            except Exception:
                return None
        try:
            backend = cap.getBackendName()
        except Exception:
            backend = "?"
        cur = self._settings.as_dict()
        self.report = {
            "backend": backend,
            "source": "video file (looping)" if self._is_file else f"camera {getattr(self, '_device', self._source)}",
            "format": _fourcc_text(cap.get(cv2.CAP_PROP_FOURCC) or 0),
            "fps_setting": get(cv2.CAP_PROP_FPS),
            "auto_exposure": get(cv2.CAP_PROP_AUTO_EXPOSURE),
            "exposure": get(cv2.CAP_PROP_EXPOSURE),
            "gain": get(cv2.CAP_PROP_GAIN),
            "auto_wb": get(cv2.CAP_PROP_AUTO_WB),
            "wb_temp": get(cv2.CAP_PROP_WB_TEMPERATURE),
        }
        if not self._is_file and bool(cur["cam_width"]) != bool(cur["cam_height"]):
            self.report["note"] = "set both width and height (only one is set, so the camera default size is used)"

    def _run(self) -> None:
        cap = None
        failures = 0
        last = 0.0
        while not self._stop.is_set():
            version = self._settings.version
            if version != self._seen_version:
                self._seen_version = version
                cur = self._settings.as_dict()
                if cap is not None:
                    if tuple(cur[k] for k in CAMERA_OPEN_KEYS) != self._open_key:
                        print("[camera] size/fps/format changed -> reopening camera")
                        cap.release()
                        cap = None
                        self.width = self.height = 0
                    else:
                        self._apply_props(cap, cur)
            if cap is None:
                cap = self._open(self._settings.as_dict())
                if cap is None:
                    self.ok = False
                    self._stop.wait(0.5)
                    continue
                failures = 0
                last = 0.0
            t_read = time.perf_counter()
            ok, frame = cap.read()  # read() allocates a new array each call, so no copy is needed
            if not ok:
                if self._is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the test video
                    continue
                self.ok = False
                failures += 1
                if failures >= 25:  # ~0.5 s of nothing: reopen the device
                    print("[camera] no frames for a while -> reopening camera")
                    cap.release()
                    cap = None
                else:
                    time.sleep(0.02)
                continue
            if self._is_file:  # play files at their real rate, like a camera would
                remaining = self._file_period - (time.perf_counter() - t_read)
                if remaining > 0:
                    time.sleep(remaining)
            failures = 0
            now = time.perf_counter()
            if last:
                inst = 1.0 / max(now - last, 1e-6)
                self.fps = inst if self.fps <= 0 else 0.9 * self.fps + 0.1 * inst
            last = now
            with self._cond:
                self.ok = True
                self.height, self.width = frame.shape[:2]
                self._frame, self._t = frame, now
                self._seq += 1
                self._cond.notify_all()
        if cap is not None:
            cap.release()

    # -- consumers ------------------------------------------------------------
    def get_next(self, timeout: float):
        """Claim the newest unclaimed frame -> (seq, frame, capture_time) or None on timeout."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > self._claimed or self._stop.is_set(), timeout)
            if self._stop.is_set() or self._seq <= self._claimed or self._frame is None:
                return None
            self._claimed = self._seq
            return self._seq, self._frame, self._t

    def latest_raw(self) -> np.ndarray | None:
        """A private copy of the newest camera frame, without any overlays."""
        with self._cond:
            return None if self._frame is None else self._frame.copy()

    def release(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)


# ---------------------------------------------------------------------------
# Publishing + rendering
# ---------------------------------------------------------------------------

class Publisher:
    """Single choke point to NetworkTables. Workers finish out of order; results
    older than something already published are dropped so time never goes backwards.
    """

    def __init__(self, status: Status, settings: Settings):
        self._status, self._settings = status, settings
        self._lock = threading.Lock()
        self._last_seq = 0
        self._ema_elapsed = 0.0
        self._tracker = tracker.Tracker()

    def publish(self, seq: int, t_capture: float, api_results: list, positions: list, calibrated: bool):
        """Returns (published, latency_ms, publish_ms). Fills in positions[i]["track"]."""
        with self._lock:
            if seq <= self._last_seq:
                return False, 0.0, 0.0
            first = self._last_seq == 0
            self._last_seq = seq

            # Here, not in the workers: frames arrive in order only past the seq check above.
            boxes = [(p["id"], (a["corners"][0][0], a["corners"][0][1], a["corners"][2][0], a["corners"][2][1]))
                     for p, a in zip(positions, api_results)]
            for p, track_id in zip(positions, self._tracker.update(boxes, t_capture)):
                p["track"] = track_id

            t0 = time.perf_counter()
            latency_ms = (t0 - t_capture) * 1000.0
            elapsed = camera_time.updatePositions(positions)
            if robotApi is not None and hasattr(robotApi, "update"):
                try:
                    robotApi.update(api_results, positions, frame_id=seq, latency_ms=latency_ms,
                                    calibrated=calibrated)
                except Exception as exc:
                    print(f"[publish] robotApi.update failed: {exc}")
            publish_ms = (time.perf_counter() - t0) * 1000.0

            with self._status._lock:
                self._status.last_publish = time.perf_counter()
                if not first and elapsed > 0:
                    self._ema_elapsed = elapsed if self._ema_elapsed <= 0 else 0.9 * self._ema_elapsed + 0.1 * elapsed
                    self._status.hz = 1.0 / self._ema_elapsed
                    self._status.update_ms = elapsed * 1000.0
                    if elapsed >= 0.3:
                        self._status.stutters += 1
                    if elapsed > 1.5 / max(1, self._settings.target_hz):
                        self._status.late_frames += 1
                self._status.detections = len(positions)
            return True, latency_ms, publish_ms


CHART_WIDTH = 480
CHART_MIN_HEIGHT = 260
CHART_MAX_HEIGHT = 760
CHART_HEADER = 34          # px reserved at the top for the title / legend


class ChartLayout:
    """Maps floor meters to top-down chart pixels (X to the right, Y up).

    auto():   sized from the calibration. The chart's bottom edge is the nearest floor
              the camera can see (bottom of the picture) and its top edge is the far
              end of the calibrated area; the chart height follows from that range so
              meters are square. Nothing outside what the camera can see wastes space.
    manual(): the old fixed view: camera at bottom center, `scale` px per meter.
    """

    def __init__(self, x_min: float, x_max: float, y_min: float, y_max: float, ppm: float, mode: str):
        self.x_min, self.x_max, self.y_min, self.y_max = x_min, x_max, y_min, y_max
        self.ppm = ppm
        self.mode = mode
        self.view = (x_min, x_max, y_min, y_max)   # unpadded range shown in the title
        self.width = int(round((x_max - x_min) * ppm))
        self.height = CHART_HEADER + int(round((y_max - y_min) * ppm))

    @classmethod
    def auto(cls, extent) -> "ChartLayout":
        x_min, x_max, y_min, y_max = extent
        pad_x = max(0.1, 0.06 * (x_max - x_min))
        pad_y = max(0.1, 0.06 * (y_max - y_min))
        x_min, x_max, y_min, y_max = x_min - pad_x, x_max + pad_x, y_min - pad_y, y_max + pad_y
        span_x, span_y = x_max - x_min, y_max - y_min

        ppm = CHART_WIDTH / span_x
        if span_y * ppm > CHART_MAX_HEIGHT:          # deep, narrow view: limit the height
            ppm = CHART_MAX_HEIGHT / span_y
            width_m = max(span_x, 240 / ppm)         # keep it at least 240 px wide
            x_mid = (x_min + x_max) / 2
            x_min, x_max = x_mid - width_m / 2, x_mid + width_m / 2
        if span_y * ppm < CHART_MIN_HEIGHT:          # wide, shallow view: add room on top
            y_max = y_min + CHART_MIN_HEIGHT / ppm
        layout = cls(x_min, x_max, y_min, y_max, ppm, "auto")
        layout.view = tuple(extent)
        return layout

    @classmethod
    def manual(cls, scale: float) -> "ChartLayout":
        half_width = 200.0 / scale
        return cls(-half_width, half_width, 0.0, 600.0 / scale, scale, "manual")

    def to_px(self, x: float, y: float) -> tuple[int, int]:
        return (int(round((x - self.x_min) * self.ppm)),
                int(round(CHART_HEADER + (self.y_max - y) * self.ppm)))

    def contains(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width and CHART_HEADER <= gy < self.height


def _grid_step(span_m: float) -> float:
    for step in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
        if span_m / step <= 9:
            return step
    return 20.0


def _label(value: float, step: float) -> str:
    return f"{value:.0f}m" if step >= 1 else (f"{value:.1f}m" if step >= 0.5 else f"{value:.2f}m")


def make_chart_template(layout: ChartLayout, cal=None, frame_size=None):
    """Static background for the top-down chart. Rebuilt only when the layout, the
    calibration or the camera resolution changes, never per frame."""
    canvas = np.zeros((layout.height, layout.width, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Shade the floor the camera actually sees (each chart pixel -> camera pixel).
    if cal is not None and frame_size:
        width, height = frame_size
        us = (np.arange(layout.width) + 0.5) / layout.ppm + layout.x_min
        vs = layout.y_max - (np.arange(layout.height - CHART_HEADER) + 0.5) / layout.ppm
        grid_x, grid_y = np.meshgrid(us, vs)
        pixels, visible = cal.world_to_pixel(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
        seen = (visible & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
                & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
        canvas[CHART_HEADER:][seen.reshape(grid_x.shape)] = (36, 36, 36)

    # Meter grid with labels: Y on the left edge, X along the bottom.
    step = _grid_step(max(layout.x_max - layout.x_min, layout.y_max - layout.y_min))
    for x in np.arange(np.ceil(layout.x_min / step) * step, layout.x_max, step):
        gx, _ = layout.to_px(x, 0)
        cv2.line(canvas, (gx, CHART_HEADER), (gx, layout.height), (90, 90, 90) if abs(x) < 1e-9 else (52, 52, 52), 1)
        cv2.putText(canvas, _label(x, step), (gx + 3, layout.height - 5), font, 0.33, (150, 150, 150), 1)
    for y in np.arange(np.ceil(layout.y_min / step) * step, layout.y_max, step):
        _, gy = layout.to_px(0, y)
        cv2.line(canvas, (0, gy), (layout.width, gy), (52, 52, 52), 1)
        if gy > CHART_HEADER + 10:
            cv2.putText(canvas, _label(y, step), (3, gy - 3), font, 0.33, (150, 150, 150), 1)

    # Calibrated area (outline) and the measured points.
    if cal is not None:
        pts = np.array([layout.to_px(x, y) for x, y in cal.world], dtype=np.int32)
        hull = cv2.convexHull(pts)
        cv2.polylines(canvas, [hull], True, (0, 120, 0), 1, cv2.LINE_AA)
        for gx, gy in pts:
            cv2.drawMarker(canvas, (int(gx), int(gy)), (0, 170, 0), cv2.MARKER_CROSS, 7, 1)

    # Camera position (0, 0), or a note saying where it is when it's off the chart.
    cam_x, cam_y = layout.to_px(0.0, 0.0)
    if layout.contains(cam_x, cam_y - 1):
        tri = np.array([[cam_x, cam_y - 12], [cam_x - 7, cam_y], [cam_x + 7, cam_y]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], (220, 220, 220))
    elif layout.y_min > 0:
        note = f"camera {layout.y_min:.1f} m below"
        cv2.putText(canvas, note, (max(4, min(cam_x, layout.width - 120) - 40), layout.height - 20),
                    font, 0.35, (200, 200, 200), 1)

    # Header: what the vertical range is and what the shading means.
    cv2.rectangle(canvas, (0, 0), (layout.width, CHART_HEADER - 1), (18, 18, 18), -1)
    if layout.mode == "auto":
        title = f"Top-down  near {layout.view[2]:.2f} m  -  far {layout.view[3]:.2f} m"
        legend = "gray = floor the camera sees   green = calibrated area"
    else:
        title = f"Top-down  0 - {layout.y_max:.1f} m  ({layout.ppm:.0f} px/m)"
        legend = "manual scale" if cal is not None else "not calibrated"
    cv2.putText(canvas, title, (6, 14), font, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, legend, (6, 28), font, 0.33, (150, 150, 150), 1, cv2.LINE_AA)
    return canvas


class Renderer(threading.Thread):
    """Draws boxes / chart and JPEG-encodes them, off the detection path.

    Inference workers just hand over (frame, detections) and move on; if this
    thread is busy or nobody is watching, the hand-over is skipped, so the
    dashboard can never slow detection down.
    """

    def __init__(self, bus: FrameBus, timing: Timing, status: Status, allowed, stop_event: threading.Event):
        super().__init__(name="renderer", daemon=True)
        self._bus, self._timing, self._status = bus, timing, status
        self._allowed = allowed
        self._stop_event = stop_event
        self._cond = threading.Condition()
        self._job = None
        self._last_submit = 0.0
        self._chart_template = None
        self._chart_layout: ChartLayout | None = None
        self._chart_key = None

    def _chart(self, cur: dict, frame_size: tuple[int, int]):
        """(layout, background) for the current calibration / camera size / settings."""
        cal = homography.current()
        key = (cur["chart_auto"], cur["scale"], id(cal), frame_size)
        if key != self._chart_key:
            layout = None
            if cur["chart_auto"] and cal is not None:
                try:
                    layout = ChartLayout.auto(cal.view_extent(*frame_size))
                except Exception as exc:
                    print(f"[renderer] chart auto-fit failed, using manual scale: {exc}")
            if layout is None:
                layout = ChartLayout.manual(cur["scale"])
            self._chart_template = make_chart_template(layout, cal, frame_size)
            self._chart_layout = layout
            self._chart_key = key
        return self._chart_layout, self._chart_template

    def submit(self, seq: int, frame: np.ndarray, detections: list, cur: dict, calibrated: bool) -> None:
        if seq % cur["frame_interval"]:
            return
        now = time.perf_counter()
        if now - self._last_submit < 1.0 / max(1, cur["stream_fps_cap"]):
            return
        want_video = self._bus.active("video")
        want_chart = cur["show_chart"] and self._bus.active("chart")
        if not (want_video or want_chart) or not self._allowed():
            return
        with self._cond:
            self._job = (frame, detections, cur, want_video, want_chart, calibrated)
            self._last_submit = now
            self._cond.notify()

    def run(self) -> None:
        while not self._stop_event.is_set():
            with self._cond:
                if self._job is None:
                    self._cond.wait(0.5)
                job, self._job = self._job, None
            if job is None:
                self._timing.decay_render()
                continue
            try:
                self._render(*job)
            except Exception as exc:
                print(f"[renderer] {exc}")

    def _render(self, frame, detections, cur, want_video, want_chart, calibrated) -> None:
        t0 = time.perf_counter()
        # Draw on a copy: the camera thread still holds this frame for the calibration page.
        frame = frame.copy() if want_video else frame
        chart = layout = None
        if want_chart:
            layout, template = self._chart(cur, (frame.shape[1], frame.shape[0]))
            chart = template.copy()

        for (x1, y1, x2, y2, confidence, class_name, real_x, real_y, track, valid, clipped, cut_bottom) in detections:
            if want_video and cur["show_boxes"]:
                xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
                color = (0, 255, 0) if valid and not clipped else (0, 200, 255)
                cv2.rectangle(frame, (xi1, yi1), (xi2, yi2), color, 2)
                label = f"#{track} {class_name} ({confidence:.2f})"
                if calibrated:
                    if valid:
                        label += f" x:{real_x:.2f} y:{real_y:.2f}m"
                        if cut_bottom:
                            label += " (cut off below: closer)"
                        elif clipped:
                            label += " (cut off)"
                    else:
                        label += " not on floor"
                cv2.putText(frame, label, (xi1, max(18, yi1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            if chart is not None and calibrated and valid:
                gx, gy = layout.to_px(real_x, real_y)
                if layout.contains(gx, gy):
                    cv2.circle(chart, (gx, gy), 6, (0, 255, 0), -1)
                    cv2.putText(chart, class_name, (gx + 8, gy - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
                else:  # off the chart: hollow marker pinned to the nearest edge
                    ex = min(max(gx, 6), layout.width - 7)
                    ey = min(max(gy, CHART_HEADER + 6), layout.height - 7)
                    cv2.circle(chart, (ex, ey), 6, (0, 200, 255), 1)

        params = [int(cv2.IMWRITE_JPEG_QUALITY), cur["jpeg_quality"]]
        if want_video:
            hz = self._status.hz
            cv2.putText(frame, f"Update: {hz:.1f} Hz" if hz else "Update: -- Hz",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            if not calibrated:
                cv2.putText(frame, "NOT CALIBRATED - open the Calibration page", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
            ok, jpeg = cv2.imencode(".jpg", frame, params)
            if ok:
                self._bus.publish("video", jpeg.tobytes())
        if chart is not None:
            if not calibrated:
                cv2.putText(chart, "not calibrated", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            ok, jpeg = cv2.imencode(".jpg", chart, params)
            if ok:
                self._bus.publish("chart", jpeg.tobytes())
        self._timing.record_render((time.perf_counter() - t0) * 1000.0)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class Pipeline:
    def __init__(self, args, settings: Settings, status: Status, bus: FrameBus,
                 timing: Timing, stop_event: threading.Event):
        self.args, self.settings, self.status = args, settings, status
        self.bus, self.timing, self.stop_event = bus, timing, stop_event
        self.publisher = Publisher(status, settings)
        self.source: FrameSource | None = None
        self._warned: set[str] = set()

    def streaming_allowed(self) -> bool:
        if not self.settings.pause_when_enabled:
            return True
        return not (robotApi is not None and hasattr(robotApi, "robot_enabled") and robotApi.robot_enabled())

    def _warn_once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            print(message)

    def run(self) -> None:
        try:
            # Open the camera first so the dashboard / calibration page work even while the
            # model loads, or if the model is missing.
            use_v4l2 = IS_LINUX if self.args.v4l2 is None else self.args.v4l2
            self.source = FrameSource(self.args.camera, cv2.CAP_V4L2 if use_v4l2 else cv2.CAP_ANY, self.settings)
            threading.Thread(target=self._watch_camera, name="camera-watch", daemon=True).start()

            model_path = resolve_model(self.args.model)
            if not model_path.exists():
                raise FileNotFoundError(
                    f"YOLO model not found: {model_path}. Put best.pt (or a best_rknn_model folder) "
                    "beside webgui.py or pass --model."
                )
            rknn_mode = is_rknn_model(model_path)
            if IS_ROCKCHIP and not rknn_mode:
                print("WARNING: running a PyTorch model on the Orange Pi CPU -- expect a fraction of the "
                      "speed. Export RKNN on a PC (export_rknn.py) and copy best_rknn_model here.")

            workers = self.args.workers or default_workers(rknn_mode)
            if rknn_mode:
                size = rknn_export_imgsz(model_path)
                if size:
                    self.settings.lock_imgsz(size)
                else:
                    print("WARNING: no metadata.yaml in the RKNN folder; can't confirm its input size.")

            models = []
            for _ in range(workers):  # each worker needs its own model object (not thread-safe)
                models.append(load_model(model_path, self.args.device))
            model0, device, rknn_mode = models[0]
            names = model0.names

            self.status.model_path = str(model_path)
            self.status.rknn_mode = rknn_mode
            self.status.device = device or "npu (rknn)"
            self.status.workers = workers
            half = bool(self.args.half and device and str(device).startswith("cuda"))
            if self.args.half and not half:
                print("NOTE: --half only applies to CUDA GPUs; ignoring it here.")

            renderer = Renderer(self.bus, self.timing, self.status, self.streaming_allowed, self.stop_event)
            renderer.start()

            while not self.stop_event.is_set() and self.source.width == 0:
                self.stop_event.wait(0.2)
            if self.stop_event.is_set():
                return
            print(f"[pipeline] camera {self.source.width}x{self.source.height}, {workers} inference worker(s), "
                  f"model {model_path.name} on {self.status.device}")

            threads = []
            for index, (model, _, _) in enumerate(models):
                thread = threading.Thread(
                    target=self._worker,
                    args=(index, model, names, device, rknn_mode, half, renderer),
                    name=f"worker-{index}", daemon=True)
                thread.start()
                threads.append(thread)

            while not self.stop_event.is_set():
                self.stop_event.wait(0.5)
            for thread in threads:
                thread.join(timeout=1.0)
        except Exception as exc:
            self.status.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            # Keep the camera running so the dashboard / calibration page stay useful.
            while not self.stop_event.is_set():
                self.stop_event.wait(0.5)
        finally:
            camera_time.printTimeSummary()
            if self.source is not None:
                self.source.release()

    def _watch_camera(self) -> None:
        while not self.stop_event.is_set() and self.source is not None:
            src = self.source
            with self.status._lock:
                self.status.camera_ok = src.ok
                self.status.camera_fps = src.fps
                self.status.frame_size = f"{src.width}x{src.height}" if src.width else ""
                self.status.camera_report = src.report
            self.stop_event.wait(0.25)

    def _worker(self, index: int, model, names, device, rknn_mode: bool, half: bool, renderer: Renderer) -> None:
        warmed = False
        t_wait = time.perf_counter()
        source = self.source
        while not self.stop_event.is_set():
            item = source.get_next(0.25)
            if item is None:
                continue
            seq, frame, t_capture = item
            wait_ms = (time.perf_counter() - t_wait) * 1000.0
            try:
                cur = self.settings.as_dict()
                kwargs = {"conf": cur["confidence"], "imgsz": cur["imgsz"], "verbose": False}
                if not rknn_mode:
                    kwargs["device"] = device
                    if half:
                        kwargs["half"] = True

                if not warmed:  # first call is slow (NPU/graph init); don't spend a real frame's latency on it
                    model(np.zeros_like(frame), **kwargs)
                    warmed = True

                t0 = time.perf_counter()
                result = model(frame, **kwargs)[0]
                inference_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                positions, api_results = [], []
                data = result.boxes.data
                data = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
                floor = homography.floor_positions(data[:, :4] if len(data) else [],
                                                   (frame.shape[1], frame.shape[0]))
                calibrated = floor.calibrated
                for i, row in enumerate(data):
                    x1, y1, x2, y2, confidence, class_id = (float(v) for v in row[:6])
                    class_id = int(class_id)
                    name = names[class_id]
                    positions.append({"id": class_id, "name": name, "confidence": confidence,
                                      "x": float(floor.positions[i][0]), "y": float(floor.positions[i][1]),
                                      "valid": bool(floor.valid[i]), "clipped": bool(floor.clipped[i]),
                                      "cut_bottom": bool(floor.cut_bottom[i])})
                    api_results.append({"label": name, "confidence": confidence,
                                        "corners": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]})
                postprocess_ms = (time.perf_counter() - t0) * 1000.0

                published, latency_ms, publish_ms = self.publisher.publish(
                    seq, t_capture, api_results, positions, calibrated)
                if published:
                    detections = [(a["corners"][0][0], a["corners"][0][1], a["corners"][2][0], a["corners"][2][1],
                                   p["confidence"], p["name"], p["x"], p["y"], p.get("track", 0),
                                   p["valid"], p["clipped"], p["cut_bottom"])
                                  for p, a in zip(positions, api_results)]
                    renderer.submit(seq, frame, detections, cur, calibrated)
                    self.timing.record_worker(wait_ms, inference_ms, postprocess_ms, publish_ms, latency_ms)
            except Exception as exc:  # one bad frame must never kill a worker mid-match
                message = f"{type(exc).__name__}: {exc}"
                self._warn_once(f"[worker-{index}] {message}")
                with self.status._lock:  # shown on the dashboard, not just printed once
                    self.status.worker_errors += 1
                    self.status.worker_error = message
                    self.status.last_worker_error = time.perf_counter()
                time.sleep(0.01)
            t_wait = time.perf_counter()


# ---------------------------------------------------------------------------
# Calibration (ground points + lens) for the dashboard's Calibration page
# ---------------------------------------------------------------------------

def _parse_points(raw) -> tuple[list, list]:
    pixels, world = [], []
    for point in raw or []:
        try:
            px = [float(point["pixel"][0]), float(point["pixel"][1])]
            wd = [float(point["world"][0]), float(point["world"][1])]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if all(math.isfinite(v) for v in px + wd):
            pixels.append(px)
            world.append(wd)
    return pixels, world


class CalibrationService:
    def __init__(self, pipeline: Pipeline, settings: Settings):
        self._pipeline, self._settings = pipeline, settings
        self._lock = threading.Lock()
        self._frozen: np.ndarray | None = None
        self._frozen_jpeg: bytes | None = None
        self._frozen_id = 0
        self._frozen_source = ""
        self._frozen_name = ""
        self._lens_views: list[np.ndarray] = []
        self._lens_key = None      # (width, height, cols, rows) the views were captured with

    def _live_frame(self) -> np.ndarray:
        source = self._pipeline.source
        frame = source.latest_raw() if source is not None else None
        if frame is None:
            raise LookupError("No camera frame yet. Is the camera plugged in?")
        return frame

    # -- frozen photo for clicking points -------------------------------------
    def live_jpeg(self, quality: int = 80) -> bytes:
        """The newest raw camera frame (no boxes drawn), for the capture preview."""
        ok, jpeg = cv2.imencode(".jpg", self._live_frame(), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("could not encode the frame")
        return jpeg.tobytes()

    @staticmethod
    def list_captures() -> list[dict]:
        """Saved captures, newest first."""
        out = []
        for path in sorted(CAPTURES_DIR.glob("capture_*.jpg"), reverse=True):
            date, _, clock = path.stem.replace("capture_", "").partition("_")
            out.append({"name": path.name, "label": f"{date} {clock.replace('-', ':')}"})
        return out

    def _save_capture(self, jpeg: bytes) -> str:
        name = time.strftime("capture_%Y-%m-%d_%H-%M-%S") + ".jpg"
        homography.atomic_write_bytes(CAPTURES_DIR / name, jpeg)
        for old in sorted(CAPTURES_DIR.glob("capture_*.jpg"), reverse=True)[MAX_CAPTURES:]:
            try:
                old.unlink()
            except OSError:
                pass
        return name

    def snapshot(self, which: str, name: str = "") -> dict:
        """Freeze a picture to click points on.

        which = "live":    capture the camera now (also saved to calibration/captures/)
                "saved":   the photo belonging to the saved calibration
                "capture": a previous capture, by file name
        """
        if which == "saved":
            image = cv2.imread(str(homography.CALIBRATION_IMAGE))
            if image is None:
                raise LookupError("There is no saved calibration photo yet. Capture a frame instead.")
        elif which == "capture":
            if not re.fullmatch(r"capture_[\w\-]+\.jpg", name or ""):
                raise LookupError("Unknown capture.")
            image = cv2.imread(str(CAPTURES_DIR / name))
            if image is None:
                raise LookupError(f"Capture {name} is missing.")
        else:
            image = self._live_frame()
        ok, jpeg = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise RuntimeError("could not encode the frame")
        jpeg = jpeg.tobytes()
        if which == "live":
            try:
                name = self._save_capture(jpeg)
            except OSError as exc:
                print(f"[calibration] could not save the capture to disk: {exc}")
                name = ""
        with self._lock:
            self._frozen, self._frozen_jpeg = image, jpeg
            self._frozen_id += 1
            self._frozen_source = which
            self._frozen_name = name if which != "saved" else ""
        return self.snapshot_info()

    def snapshot_info(self) -> dict | None:
        with self._lock:
            if self._frozen is None:
                return None
            h, w = self._frozen.shape[:2]
            return {"id": self._frozen_id, "width": w, "height": h, "source": self._frozen_source,
                    "name": self._frozen_name}

    def snapshot_jpeg(self) -> bytes | None:
        with self._lock:
            return self._frozen_jpeg

    def _image_size(self):
        with self._lock:
            if self._frozen is not None:
                return self._frozen.shape[1], self._frozen.shape[0]
        saved = homography.saved_points()
        return tuple(saved[2]) if saved and saved[2] else None

    # -- ground points ----------------------------------------------------------
    def preview(self, raw_points) -> dict:
        pixels, world = _parse_points(raw_points)
        size = self._image_size()
        calibration = homography.fit(pixels, world, size)
        return calibration.describe(*(size or (0, 0)))

    def save(self, raw_points) -> dict:
        pixels, world = _parse_points(raw_points)
        with self._lock:
            frozen_jpeg = self._frozen_jpeg
            size = None if self._frozen is None else (self._frozen.shape[1], self._frozen.shape[0])
        if frozen_jpeg is None:
            raise LookupError("Capture a frame (or pick an earlier capture) before saving.")
        calibration = homography.save(pixels, world, size)
        homography.atomic_write_bytes(homography.CALIBRATION_IMAGE, frozen_jpeg)  # the photo the points belong to
        out = calibration.describe(*size)
        out["saved"] = True
        return out

    # -- lens -----------------------------------------------------------------
    def lens_status(self) -> dict:
        with self._lock:
            return {"views": len(self._lens_views)}

    def lens_capture(self) -> dict:
        cols, rows = int(self._settings.cb_cols), int(self._settings.cb_rows)
        frame = self._live_frame()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pattern = (cols, rows)
        found, corners = False, None
        if hasattr(cv2, "findChessboardCornersSB"):
            found, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, pattern,
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
            if found:
                corners = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        key = (frame.shape[1], frame.shape[0], cols, rows)
        with self._lock:
            if key != self._lens_key:
                self._lens_views, self._lens_key = [], key
            if found:
                self._lens_views.append(np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2))
            views = len(self._lens_views)
        if found:
            message = f"Board found. {views} view(s) captured."
        else:
            message = (f"No {cols}x{rows} board found. Check the inner-corner count, "
                       "that the whole board is in view, and that it isn't blurred.")
        return {"found": bool(found), "views": views, "message": message}

    def lens_compute(self) -> dict:
        with self._lock:
            views = list(self._lens_views)
            key = self._lens_key
        if len(views) < 5:
            raise ValueError(f"Capture at least 5 views first (10-20 is better); you have {len(views)}.")
        width, height, cols, rows = key
        objp = np.zeros((cols * rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        # k3 fixed at 0: with typical FRC webcams it mostly fits noise in the image corners
        # (where the board rarely reaches) and makes the model fold over there.
        rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
            [objp] * len(views), views, (width, height), None, None, flags=cv2.CALIB_FIX_K3)
        lens = homography.Lens(width, height, camera_matrix, dist_coeffs, rms, len(views))
        homography.set_lens(lens)
        quality = "good" if rms < 0.5 else ("OK" if rms < 1.0 else "poor - capture more varied views and recompute")
        return {"ok": True, "rms_px": round(float(rms), 3), "views": len(views), "quality": quality,
                "message": f"Lens correction saved ({len(views)} views, error {rms:.2f} px: {quality})."}

    def lens_clear(self) -> dict:
        with self._lock:
            self._lens_views = []
        return {"views": 0}


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

def mjpeg_generator(bus: FrameBus, kind: str, allowed):
    bus.enter(kind)
    last = 0
    try:
        while allowed():
            last, jpeg = bus.wait_frame(kind, last, 1.0)
            if jpeg is None:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
    finally:
        # Runs when the browser tab closes (or streaming gets paused), so the
        # renderer sees the viewer count drop right away.
        bus.exit(kind)


def _calibration_warnings(settings: Settings, pipeline: Pipeline) -> tuple[dict, list[str]]:
    info = homography.info()
    warnings = []
    source = pipeline.source
    live = (source.width, source.height) if source is not None and source.width else None
    if not info["calibrated"]:
        warnings.append(info["error"] or "not calibrated yet")
    elif info["image_size"] and live and tuple(info["image_size"]) != live:
        warnings.append(f"Calibration was made at {info['image_size'][0]}x{info['image_size'][1]} but the camera "
                        f"is now {live[0]}x{live[1]}. The robot is told 'not calibrated' (positions 0, 0) "
                        "until you recalibrate or set the camera back to that size.")
    if info["calibrated"] and settings.lens_correction and info["lens_file"] and not info["lens_used"]:
        warnings.append("Lens correction is on but was made at a different resolution, so it isn't being used.")
    return info, warnings


def create_app(settings: Settings, status: Status, bus: FrameBus, timing: Timing,
               pipeline: Pipeline, calibration: CalibrationService) -> Flask:
    app = Flask(__name__)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # no console line per dashboard poll

    def stream(kind: str):
        if not pipeline.streaming_allowed():
            return Response("streaming paused", status=503, headers={"Cache-Control": "no-store"})
        return Response(
            mjpeg_generator(bus, kind, pipeline.streaming_allowed),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    def error(message: str, code: int = 400):
        return jsonify({"ok": False, "error": message}), code

    @app.before_request
    def json_posts_only():
        # The dashboard always sends JSON. Refusing anything else stops a web page on another
        # site (open on a driver-station laptop) from changing settings with a plain form or
        # text/plain fetch, which browsers send cross-origin without asking.
        if request.method == "POST" and not request.is_json:
            return error("POST requests must be JSON (Content-Type: application/json)", 415)

    @app.route("/")
    def index():
        return INDEX_HTML

    @app.route("/calibrate")
    def calibrate_page():
        return CALIBRATE_HTML

    @app.route("/stream/video")
    def stream_video():
        return stream("video")

    @app.route("/stream/chart")
    def stream_chart():
        return stream("chart")

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        changed = {}
        if request.method == "POST":
            changed = settings.update(request.get_json(force=True, silent=True) or {})
        return jsonify({"settings": settings.as_dict(), "changed": list(changed),
                        "save_error": settings.save_error, "load_message": settings.load_message})

    @app.route("/api/status")
    def api_status():
        payload = status.as_dict()
        video_viewers, chart_viewers = bus.viewer_counts()
        payload["video_viewers"] = video_viewers
        payload["chart_viewers"] = chart_viewers
        payload["streaming"] = pipeline.streaming_allowed()
        payload["target_hz"] = settings.target_hz
        robot = {"connected": False, "enabled": False, "fms": False, "where": ""}
        if robotApi is not None and hasattr(robotApi, "robot_state"):
            robot = robotApi.robot_state()
        payload["robot"] = robot
        payload["calibration"], payload["calibration_warnings"] = _calibration_warnings(settings, pipeline)
        payload["save_error"] = settings.save_error
        return jsonify(payload)

    @app.route("/api/timing")
    def api_timing():
        return jsonify(timing.as_dict())

    # -- calibration ---------------------------------------------------------
    @app.route("/api/calibration")
    def api_calibration():
        info, warnings = _calibration_warnings(settings, pipeline)
        saved = homography.saved_points()
        source = pipeline.source
        return jsonify({
            "info": info,
            "warnings": warnings,
            "saved": ({"pixels": saved[0], "world": saved[1], "image_size": saved[2]} if saved else None),
            "snapshot": calibration.snapshot_info(),
            "live_size": [source.width, source.height] if source is not None and source.width else None,
            "saved_photo": homography.CALIBRATION_IMAGE.exists(),
            "captures": calibration.list_captures(),
            "lens": calibration.lens_status(),
        })

    @app.route("/api/calibration/snapshot", methods=["POST"])
    def api_snapshot():
        body = request.get_json(force=True, silent=True) or {}
        which = body.get("source", "live")
        which = which if which in ("live", "saved", "capture") else "live"
        try:
            return jsonify({"ok": True, "snapshot": calibration.snapshot(which, str(body.get("name", ""))),
                            "captures": calibration.list_captures()})
        except LookupError as exc:
            return error(str(exc), 409)

    @app.route("/api/calibration/live.jpg")
    def api_live_jpg():
        try:
            jpeg = calibration.live_jpeg()
        except LookupError as exc:
            return error(str(exc), 409)
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.route("/api/calibration/captures")
    def api_captures():
        return jsonify({"captures": calibration.list_captures()})

    @app.route("/api/calibration/snapshot.jpg")
    def api_snapshot_jpg():
        jpeg = calibration.snapshot_jpeg()
        if jpeg is None:
            return error("no frozen frame", 404)
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.route("/api/calibration/preview", methods=["POST"])
    def api_preview():
        body = request.get_json(force=True, silent=True) or {}
        try:
            return jsonify(calibration.preview(body.get("points")))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)})

    @app.route("/api/calibration/save", methods=["POST"])
    def api_save_calibration():
        body = request.get_json(force=True, silent=True) or {}
        try:
            return jsonify(calibration.save(body.get("points")))
        except (ValueError, LookupError) as exc:
            return error(str(exc))
        except OSError as exc:
            return error(f"could not write the calibration files: {exc}", 500)

    @app.route("/api/lens/capture", methods=["POST"])
    def api_lens_capture():
        try:
            return jsonify(calibration.lens_capture())
        except LookupError as exc:
            return error(str(exc), 409)

    @app.route("/api/lens/compute", methods=["POST"])
    def api_lens_compute():
        try:
            return jsonify(calibration.lens_compute())
        except ValueError as exc:
            return error(str(exc))
        except cv2.error as exc:
            return error(f"OpenCV could not solve the lens model ({exc}). Capture more varied views.")

    @app.route("/api/lens/clear", methods=["POST"])
    def api_lens_clear():
        return jsonify(calibration.lens_clear())

    @app.route("/api/lens/delete", methods=["POST"])
    def api_lens_delete():
        try:
            homography.set_lens(None)
        except OSError as exc:
            return error(f"could not delete the lens file: {exc}", 500)
        return jsonify({"ok": True})

    return app


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

COMMON_CSS = r"""
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; background: #111; color: #eee; margin: 0; padding: 16px; }
  a { color: #7cc4ff; }
  h1 { font-size: 18px; margin: 0; }
  .topbar { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 12px; }
  .topbar .spacer { flex: 1; }
  .saved-note { font-size: 12px; color: #888; }
  .saved-note.flash { color: #6bff8f; }
  .saved-note.err { color: #ff6b6b; }
  .panel { background: #1b1b1b; border-radius: 8px; padding: 14px 16px; }
  .panel h2 { font-size: 14px; text-transform: uppercase; color: #999; margin: 0 0 10px; letter-spacing: .03em; }
  .panel h3 { font-size: 12px; text-transform: uppercase; color: #777; margin: 16px 0 4px; }
  .row { display: flex; justify-content: space-between; align-items: center; margin: 8px 0; gap: 10px; }
  .row label { font-size: 13px; flex: 1; }
  .row input[type=range] { flex: 2; min-width: 80px; }
  .row .val { width: 44px; text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; }
  input[type=number], input[type=text], select { background: #222; color: #eee; border: 1px solid #444; border-radius: 4px; padding: 4px 6px; font-size: 13px; }
  input[type=number] { width: 84px; }
  .row select { flex: 2; }
  .checkbox-row label { display: flex; align-items: center; gap: 8px; }
  button { background: #2a2f36; color: #eee; border: 1px solid #444; border-radius: 5px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  button:hover { background: #343a42; }
  button.primary { background: #1f6f3f; border-color: #2c8f53; }
  button.primary:hover { background: #26844b; }
  button.danger { border-color: #7a3333; }
  button:disabled { opacity: .5; cursor: default; }
  .hint { font-size: 11px; color: #888; margin: -2px 0 8px; line-height: 1.4; }
  .ok { color: #6bff8f; }
  .warn { color: #ffd166; }
  .bad { color: #ff6b6b; }
  .warn-box { background: #2a2210; border: 1px solid #6b5412; color: #ffd166; border-radius: 6px; padding: 10px 12px; font-size: 13px; line-height: 1.4; margin: 8px 0; }
"""

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Testeye Dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
""" + COMMON_CSS + r"""
  .layout { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
  .streams { display: flex; flex-direction: column; gap: 12px; flex: 2; min-width: 300px; }
  .streams img { width: 100%; max-width: 720px; background: #000; border-radius: 6px; display: block; }
  .side { display: flex; flex-direction: column; gap: 16px; flex: 1; min-width: 280px; }
  .status dl { display: grid; grid-template-columns: 1fr auto; gap: 4px 8px; margin: 0; font-size: 13px; }
  .status dt { color: #999; }
  .status dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; max-width: 220px; overflow-wrap: anywhere; }
  .timing-legend { list-style: none; margin: 12px 0 0; padding: 0; font-size: 12px; }
  .timing-legend li { display: flex; justify-content: space-between; padding: 3px 0; }
  .timing-legend .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
  #chart-stream { max-width: 480px; }
  .cam-report { font-size: 11px; color: #999; line-height: 1.5; margin-top: 8px; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<div class="topbar">
  <h1>Testeye Vision Dashboard</h1>
  <a href="/calibrate">Calibration &rarr;</a>
  <span class="spacer"></span>
  <span id="saved-note" class="saved-note">Settings are saved on the Pi automatically</span>
</div>
<div class="layout">
  <div class="streams">
    <div id="paused-banner" class="warn-box" style="display:none">
      <b>Video paused &mdash; robot is enabled.</b> Detection and NetworkTables keep running at full speed.
      Video comes back when the robot is disabled, or untick &ldquo;Pause video while robot is enabled&rdquo;.
    </div>
    <div id="cal-banner" class="warn-box" style="display:none"></div>
    <img id="video-stream" src="/stream/video" alt="camera stream">
    <img id="chart-stream" src="/stream/chart" alt="ground-plane chart">
  </div>

  <div class="side">
    <div class="panel">
      <h2>Detection &amp; dashboard</h2>
      <div class="row">
        <label for="confidence">Confidence threshold</label>
        <input type="range" id="confidence" data-setting="confidence" min="0.05" max="0.95" step="0.01">
        <span class="val" data-show="confidence"></span>
      </div>
      <div class="row">
        <label for="imgsz">Inference size (px)</label>
        <select id="imgsz" data-setting="imgsz">
          <option value="320">320</option><option value="416">416</option><option value="480">480</option>
          <option value="544">544</option><option value="640">640</option><option value="736">736</option>
        </select>
      </div>
      <div class="hint" id="imgsz-hint" style="display:none">Fixed by the RKNN export. Re-export with --imgsz to change.</div>
      <div class="row">
        <label for="cpu_threads">CPU thread cap (0=auto)</label>
        <input type="range" id="cpu_threads" data-setting="cpu_threads" min="0" max="8" step="1">
        <span class="val" data-show="cpu_threads"></span>
      </div>
      <div class="row">
        <label for="stream_fps_cap">Dashboard max fps</label>
        <input type="range" id="stream_fps_cap" data-setting="stream_fps_cap" min="1" max="60" step="1">
        <span class="val" data-show="stream_fps_cap"></span>
      </div>
      <div class="row">
        <label for="frame_interval">Send to browser every N frames</label>
        <input type="range" id="frame_interval" data-setting="frame_interval" min="1" max="10" step="1">
        <span class="val" data-show="frame_interval"></span>
      </div>
      <div class="row">
        <label for="jpeg_quality">Stream JPEG quality</label>
        <input type="range" id="jpeg_quality" data-setting="jpeg_quality" min="20" max="95" step="5">
        <span class="val" data-show="jpeg_quality"></span>
      </div>
      <div class="row checkbox-row"><label><input type="checkbox" id="chart_auto" data-setting="chart_auto"> Fit chart to the camera's view</label></div>
      <div class="hint">Chart bottom = nearest floor the camera sees, top = farthest floor it sees (up to a bit past the calibrated area). The chart's height follows from that range. Untick for a fixed px/m scale.</div>
      <div class="row">
        <label for="scale">Manual chart scale (px/m)</label>
        <input type="range" id="scale" data-setting="scale" min="10" max="150" step="5">
        <span class="val" data-show="scale"></span>
      </div>
      <div class="row checkbox-row"><label><input type="checkbox" data-setting="show_boxes"> Draw boxes on video</label></div>
      <div class="row checkbox-row"><label><input type="checkbox" id="show_chart" data-setting="show_chart"> Show ground-plane chart</label></div>
      <div class="row checkbox-row"><label><input type="checkbox" data-setting="pause_when_enabled"> Pause video while robot is enabled</label></div>
      <div class="hint">Match mode: frees the CPU and network during a match. Detection and NetworkTables never pause.</div>

      <h3>Robot</h3>
      <div class="row">
        <label for="team">Team number (0 = use TESTEYE_TEAM)</label>
        <input type="number" id="team" data-setting="team" min="0" max="25999" step="1">
      </div>
      <div class="row">
        <label for="target_hz">Robot loop rate (Hz)</label>
        <input type="number" id="target_hz" data-setting="target_hz" min="1" max="250" step="1">
      </div>
    </div>

    <div class="panel">
      <h2>Camera</h2>
      <div class="row">
        <label for="resolution">Resolution</label>
        <select id="resolution">
          <option value="0x0">Camera default</option>
          <option value="320x240">320 x 240</option>
          <option value="640x480">640 x 480</option>
          <option value="800x600">800 x 600</option>
          <option value="1280x720">1280 x 720</option>
          <option value="1280x800">1280 x 800</option>
          <option value="1920x1080">1920 x 1080</option>
        </select>
      </div>
      <div class="hint">Calibration belongs to one resolution. Changing it means recalibrating.</div>
      <div class="row">
        <label for="cam_fps">Frame rate (0 = don't ask)</label>
        <input type="number" id="cam_fps" data-setting="cam_fps" min="0" max="240" step="1">
      </div>
      <div class="row checkbox-row"><label><input type="checkbox" data-setting="cam_mjpg"> MJPG format (needed for 60 fps over USB)</label></div>

      <h3>Exposure &amp; color</h3>
      <div class="row checkbox-row"><label><input type="checkbox" id="exposure_auto" data-setting="exposure_auto"> Auto exposure</label></div>
      <div class="row">
        <label for="exposure">Manual exposure</label>
        <input type="number" id="exposure" data-setting="exposure" step="1">
      </div>
      <div class="hint">Turn auto off and lower this until moving objects stop blurring. On the Pi (V4L2) the
        unit is usually 0.1 ms, so 60 fps needs &le; 166. On Windows it's a power of two in seconds (-6 &asymp; 1/64 s).</div>
      <div class="row">
        <label for="gain">Gain (-1 = leave alone)</label>
        <input type="number" id="gain" data-setting="gain" min="-1" step="1">
      </div>
      <div class="row checkbox-row"><label><input type="checkbox" id="wb_auto" data-setting="wb_auto"> Auto white balance</label></div>
      <div class="row">
        <label for="wb_temp">White balance (K)</label>
        <input type="number" id="wb_temp" data-setting="wb_temp" min="1000" max="10000" step="100">
      </div>
      <div class="cam-report" id="cam-report">Camera reports: -</div>
    </div>

    <div class="panel">
      <h2>Calibration</h2>
      <div id="cal-summary" style="font-size:13px">-</div>
      <div class="toolbar" style="margin-top:10px; display:flex; gap:8px; flex-wrap:wrap; align-items:center">
        <button id="btn-capture-cal" class="primary">&#128247; Capture frame for calibration</button>
        <a href="/calibrate">Open the calibration page &rarr;</a>
      </div>
      <div class="hint" id="capture-msg" style="margin-top:6px"></div>
    </div>

    <div class="panel status">
      <h2>Status</h2>
      <dl>
        <dt>Robot</dt><dd id="stat-robot">-</dd>
        <dt>Update rate</dt><dd id="stat-hz">-</dd>
        <dt>Camera &rarr; NetworkTables latency</dt><dd id="stat-latency">-</dd>
        <dt>Update interval</dt><dd id="stat-ms">-</dd>
        <dt>Late frames (&gt;1.5&times; robot loop)</dt><dd id="stat-late">-</dd>
        <dt>Stutters (&ge;0.3s)</dt><dd id="stat-stutters">-</dd>
        <dt>Detections (last frame)</dt><dd id="stat-detections">-</dd>
        <dt>Camera</dt><dd id="stat-camera">-</dd>
        <dt>Dashboard viewers</dt><dd id="stat-viewers">-</dd>
        <dt>Model</dt><dd id="stat-model">-</dd>
        <dt>Device / backend</dt><dd id="stat-device">-</dd>
        <dt>Inference workers</dt><dd id="stat-workers">-</dd>
        <dt>System tuning</dt><dd id="stat-tuning" style="font-size:11px">-</dd>
        <dt id="stat-error-label" style="display:none">Error</dt><dd id="stat-error" class="bad"></dd>
      </dl>
    </div>

    <div class="panel">
      <h2>Where the time goes (smoothed)</h2>
      <canvas id="timing-pie" width="220" height="220" style="display:block; margin:0 auto;"></canvas>
      <ul id="timing-legend" class="timing-legend"></ul>
    </div>
  </div>
</div>

<script>
const BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==";
let streamingNow = true;
let pending = null;
let current = {};

function flashSaved(text, cls) {
  const el = document.getElementById("saved-note");
  el.textContent = text; el.className = "saved-note " + (cls || "");
  clearTimeout(flashSaved._t);
  flashSaved._t = setTimeout(() => { el.textContent = "Settings are saved on the Pi automatically"; el.className = "saved-note"; }, 2500);
}

function postSettings(patch) {
  Object.assign(pending ??= {}, patch);
  clearTimeout(postSettings._t);
  postSettings._t = setTimeout(async () => {
    const body = pending; pending = null;
    try {
      const res = await fetch("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const out = await res.json();
      applySettings(out.settings, true);
      if (out.save_error) flashSaved(out.save_error, "err");
      else if (out.changed.length) flashSaved("Saved ✓", "flash");
    } catch (e) { flashSaved("Could not reach the Pi", "err"); }
  }, 200);
}

function showVal(key, v) {
  document.querySelectorAll('[data-show="' + key + '"]').forEach((el) => el.textContent = v);
}

function applySettings(s, skipFocused) {
  current = s;
  document.querySelectorAll("[data-setting]").forEach((el) => {
    const key = el.dataset.setting;
    if (!(key in s)) return;
    if (skipFocused && document.activeElement === el && el.type !== "checkbox") return;
    if (el.type === "checkbox") el.checked = !!s[key]; else el.value = s[key];
    showVal(key, s[key]);
  });
  const res = document.getElementById("resolution");
  const want = s.cam_width + "x" + s.cam_height;
  if (![...res.options].some((o) => o.value === want)) {
    const o = document.createElement("option"); o.value = want; o.textContent = s.cam_width + " x " + s.cam_height; res.appendChild(o);
  }
  res.value = want;
  document.getElementById("imgsz").disabled = s.imgsz_locked;
  document.getElementById("imgsz-hint").style.display = s.imgsz_locked ? "block" : "none";
  document.getElementById("exposure").disabled = s.exposure_auto;
  document.getElementById("wb_temp").disabled = s.wb_auto;
  document.getElementById("scale").disabled = s.chart_auto;
  if (streamingNow) document.getElementById("chart-stream").style.display = s.show_chart ? "block" : "none";
}

document.querySelectorAll("[data-setting]").forEach((el) => {
  const key = el.dataset.setting;
  const evt = el.type === "range" ? "input" : "change";
  el.addEventListener(evt, () => {
    let v;
    if (el.type === "checkbox") v = el.checked;
    else { v = parseFloat(el.value); if (!isFinite(v)) return; }
    showVal(key, v);
    if (key === "exposure_auto") document.getElementById("exposure").disabled = v;
    if (key === "wb_auto") document.getElementById("wb_temp").disabled = v;
    if (key === "chart_auto") document.getElementById("scale").disabled = v;
    if (key === "show_chart" && streamingNow) document.getElementById("chart-stream").style.display = v ? "block" : "none";
    postSettings({ [key]: v });
  });
});
document.getElementById("resolution").addEventListener("change", (e) => {
  const [w, h] = e.target.value.split("x").map((n) => parseInt(n, 10));
  postSettings({ cam_width: w, cam_height: h });
});

// Streams are closed while paused (match mode) and re-opened when they come back.
function setStreams(active) {
  if (active === streamingNow) return;
  streamingNow = active;
  const v = document.getElementById("video-stream");
  const c = document.getElementById("chart-stream");
  document.getElementById("paused-banner").style.display = active ? "none" : "block";
  if (active) {
    v.src = "/stream/video?t=" + Date.now();
    c.src = "/stream/chart?t=" + Date.now();
    v.style.display = "block";
    c.style.display = current.show_chart ? "block" : "none";
  } else {
    v.src = BLANK; c.src = BLANK;
    v.style.display = "none"; c.style.display = "none";
  }
}

function robotText(r) {
  const mode = r.enabled ? (r.auto ? "ENABLED (auto)" : r.test ? "ENABLED (test)" : "ENABLED") : "disabled";
  return [mode + (r.fms ? " / FMS" : ""), r.enabled ? "warn" : "ok"];
}

function fmt(v) { return v === null || v === undefined ? "?" : v; }

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const s = await res.json();
    setStreams(s.streaming);

    const robotEl = document.getElementById("stat-robot");
    if (!s.robot.connected) { robotEl.textContent = "no link" + (s.robot.where ? " (" + s.robot.where + ")" : ""); robotEl.className = "warn"; }
    else { const [text, cls] = robotText(s.robot); robotEl.textContent = text; robotEl.className = cls; }

    const hzEl = document.getElementById("stat-hz");
    hzEl.textContent = s.hz ? s.hz.toFixed(1) + " Hz (goal " + s.target_hz + ")" : "-";
    hzEl.className = s.hz && s.hz >= s.target_hz * 0.95 ? "ok" : "warn";
    document.getElementById("stat-ms").textContent = s.update_ms ? s.update_ms.toFixed(0) + " ms" : "-";
    document.getElementById("stat-late").textContent = s.late_frames;
    const stutterEl = document.getElementById("stat-stutters");
    stutterEl.textContent = s.stutters; stutterEl.className = s.stutters > 0 ? "bad" : "ok";
    document.getElementById("stat-detections").textContent = s.detections;
    const camEl = document.getElementById("stat-camera");
    camEl.textContent = s.camera_ok ? "OK " + s.frame_size + " @ " + s.camera_fps.toFixed(0) + " fps" : "NOT READING";
    camEl.className = s.camera_ok ? "ok" : "bad";
    document.getElementById("stat-viewers").textContent = "video: " + s.video_viewers + ", chart: " + s.chart_viewers;
    document.getElementById("stat-model").textContent = (s.model_path || "loading...") + (s.rknn_mode ? " (RKNN)" : "");
    document.getElementById("stat-device").textContent = s.device || "-";
    document.getElementById("stat-workers").textContent = s.workers || "-";
    document.getElementById("stat-tuning").textContent = s.tuning || "-";
    document.getElementById("stat-error-label").style.display = s.error ? "" : "none";
    document.getElementById("stat-error").textContent = s.error;

    const r = s.camera_report || {};
    if (r.waiting) { camEl.textContent = "WAITING"; camEl.className = "warn"; }
    document.getElementById("cam-report").textContent = r.waiting ? "Camera: " + r.waiting : r.backend
      ? "Camera reports: " + r.source + " via " + r.backend + ", format " + r.format + ", fps setting " + fmt(r.fps_setting) +
        ", auto-exposure " + fmt(r.auto_exposure) + ", exposure " + fmt(r.exposure) + ", gain " + fmt(r.gain) +
        ", auto-WB " + fmt(r.auto_wb) + ", WB " + fmt(r.wb_temp) + (r.note ? ". NOTE: " + r.note : "")
      : "Camera reports: -";

    const c = s.calibration;
    const sum = document.getElementById("cal-summary");
    if (c.calibrated) {
      sum.innerHTML = '<span class="ok">Calibrated</span>: ' + c.points + " points" +
        (c.points > 4 ? ", average error " + c.mean_error_cm + " cm (worst " + c.max_error_cm + " cm)" : " (add more to measure accuracy)") +
        "<br>Lens correction: " + (c.lens_used ? '<span class="ok">on</span> (' + c.lens_rms_px + " px)" : (c.lens_file ? "saved, not in use" : "none"));
    } else {
      sum.innerHTML = '<span class="bad">Not calibrated</span>. Positions are sent as 0, 0.';
    }
    const banner = document.getElementById("cal-banner");
    const warn = (s.calibration_warnings || []).concat(s.save_error ? [s.save_error] : []);
    banner.style.display = warn.length ? "block" : "none";
    banner.innerHTML = warn.map((w) => "&#9888; " + w).join("<br>") + (warn.length ? ' &nbsp;<a href="/calibrate">Fix it</a>' : "");
  } catch (e) { /* dashboard keeps trying */ }
}

const TIMING_COLORS = { capture_ms: "#4fa8ff", inference_ms: "#ff6b6b", postprocess_ms: "#c084fc", render_ms: "#4fd6c4", publish_ms: "#6bff8f" };
const TIMING_LABELS = {
  capture_ms: "Idle, waiting for camera frame",
  inference_ms: "YOLO inference",
  postprocess_ms: "Homography / box math",
  render_ms: "Dashboard draw + encode (own thread)",
  publish_ms: "NetworkTables publish",
};

function drawTimingPie(stages, total) {
  const canvas = document.getElementById("timing-pie");
  const ctx = canvas.getContext("2d");
  const cx = canvas.width / 2, cy = canvas.height / 2, r = Math.min(cx, cy) - 6;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!total || total <= 0) {
    ctx.fillStyle = "#666"; ctx.font = "13px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("waiting for data...", cx, cy);
    return;
  }
  let angle = -Math.PI / 2;
  for (const [key, ms] of stages) {
    if (ms <= 0) continue;
    const slice = (ms / total) * Math.PI * 2;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, r, angle, angle + slice); ctx.closePath();
    ctx.fillStyle = TIMING_COLORS[key] || "#555"; ctx.fill();
    angle += slice;
  }
}

function renderTimingLegend(stages, total) {
  const list = document.getElementById("timing-legend");
  list.innerHTML = "";
  for (const [key, ms] of stages) {
    const pct = total > 0 ? ((ms / total) * 100).toFixed(0) : "0";
    const li = document.createElement("li");
    li.innerHTML = '<span><span class="swatch" style="background:' + (TIMING_COLORS[key] || "#555") + '"></span>' +
      (TIMING_LABELS[key] || key) + "</span><span>" + ms.toFixed(1) + " ms (" + pct + "%)</span>";
    list.appendChild(li);
  }
}

async function pollTiming() {
  try {
    const res = await fetch("/api/timing");
    const t = await res.json();
    const stages = ["capture_ms", "inference_ms", "postprocess_ms", "render_ms", "publish_ms"].map((k) => [k, t[k] || 0]);
    drawTimingPie(stages, t.total_ms);
    renderTimingLegend(stages, t.total_ms);
    document.getElementById("stat-latency").textContent = t.latency_ms ? t.latency_ms.toFixed(1) + " ms" : "-";
  } catch (e) { /* dashboard keeps trying */ }
}

document.getElementById("btn-capture-cal").addEventListener("click", async () => {
  const msg = document.getElementById("capture-msg");
  msg.textContent = "Capturing...";
  try {
    const res = await fetch("/api/calibration/snapshot", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source: "live" }) });
    const out = await res.json();
    if (out.ok === false) { msg.textContent = out.error; return; }
    window.location.href = "/calibrate";   // opens with this frame ready for clicking points
  } catch (e) { msg.textContent = "Could not reach the Pi"; }
});

fetch("/api/settings").then((r) => r.json()).then((out) => applySettings(out.settings, false));
pollStatus();
pollTiming();
setInterval(pollStatus, 1000);
setInterval(pollTiming, 1000);
</script>
</body>
</html>
"""

CALIBRATE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Testeye Calibration</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
""" + COMMON_CSS + r"""
  .panel { margin-bottom: 16px; }
  .help { font-size: 13px; color: #bbb; line-height: 1.5; margin: 0 0 10px; max-width: 980px; }
  .help b { color: #eee; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
  .cal-layout { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
  .canvas-wrap { position: relative; flex: 3; min-width: 300px; }
  #cal-canvas { width: 100%; display: block; background: #000; border-radius: 6px; cursor: crosshair; touch-action: none; }
  .badge { position: absolute; top: 8px; left: 8px; font-size: 12px; font-weight: 600; padding: 3px 8px; border-radius: 4px; pointer-events: none; }
  .badge.live { background: #b3261e; color: #fff; }
  .badge.frozen { background: #1f6f3f; color: #fff; }
  #cal-canvas.live { cursor: default; }
  #loupe { position: absolute; top: 8px; right: 8px; width: 140px; height: 140px; border: 2px solid #555; border-radius: 50%; background: #000; display: none; pointer-events: none; }
  #readout { font-size: 12px; color: #aaa; margin-top: 6px; min-height: 18px; font-variant-numeric: tabular-nums; }
  .points-side { flex: 2; min-width: 300px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th { text-align: left; color: #999; font-weight: normal; padding: 4px; border-bottom: 1px solid #333; }
  td { padding: 3px 4px; border-bottom: 1px solid #262626; font-variant-numeric: tabular-nums; }
  td input { width: 72px; }
  tr.sel td { background: #232a33; }
  td.num { color: #ccc; width: 22px; }
  td.px { color: #999; font-size: 12px; white-space: nowrap; }
  .xbtn { padding: 2px 8px; }
  #fit-summary { font-size: 13px; margin: 10px 0; line-height: 1.5; }
  #save-msg, #lens-msg { font-size: 13px; margin-top: 8px; line-height: 1.4; }
  .lens-layout { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
  #lens-live { width: 100%; max-width: 560px; background: #000; border-radius: 6px; display: block; }
  .lens-controls { flex: 1; min-width: 280px; }
  .inline { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; }
  .inline input[type=number] { width: 56px; }
</style>
</head>
<body>
<div class="topbar">
  <a href="/">&larr; Dashboard</a>
  <h1>Calibration</h1>
  <span class="spacer"></span>
  <span id="saved-note" class="saved-note">Saved calibrations are kept on the Pi across restarts</span>
</div>

<div id="warn-box" class="warn-box" style="display:none"></div>

<section class="panel">
  <h2>Ground points</h2>
  <p class="help">
    Redo this whenever the camera is moved or tilted. Put tape marks on the floor where you can measure them, aim the
    camera using the live view below, then <b>Capture frame</b>, <b>click each mark</b> on the captured picture, and type
    its floor position in meters:
    <b>X</b> = sideways (right of the camera's centerline is +, left is &minus;), <b>Y</b> = straight ahead from the camera.
    Use at least 4 points; <b>6&ndash;10 spread over the whole area you care about, including the far edge</b>, gives
    a better fit, and every extra point shows its error so a mis-measured one stands out.
    Drag a point to move it, use the arrow keys to nudge the selected point by one pixel, and press Delete to remove it.
  </p>
  <div class="toolbar">
    <button id="btn-capture" class="primary">&#128247; Capture frame</button>
    <button id="btn-live">Back to live view</button>
    <select id="capture-pick" title="Frames you captured earlier are kept on the Pi"><option value="">Earlier captures&hellip;</option></select>
    <button id="btn-saved-img">Saved calibration photo</button>
    <button id="btn-load">Load saved points</button>
    <button id="btn-clear" class="danger">Clear points</button>
    <label class="inline"><input type="checkbox" id="show-grid" checked> Show floor grid</label>
  </div>
  <div class="cal-layout">
    <div class="canvas-wrap">
      <canvas id="cal-canvas" width="640" height="480" tabindex="0"></canvas>
      <div id="mode-badge" class="badge live">LIVE</div>
      <canvas id="loupe" width="140" height="140"></canvas>
      <div id="readout">Starting the camera view...</div>
    </div>
    <div class="points-side">
      <table>
        <thead><tr><th>#</th><th>Pixel</th><th>X (m)</th><th>Y (m)</th><th>Error</th><th></th></tr></thead>
        <tbody id="pt-body"></tbody>
      </table>
      <div id="fit-summary"></div>
      <button id="btn-save" class="primary" disabled>Save &amp; use this calibration</button>
      <div id="save-msg"></div>
    </div>
  </div>
</section>

<section class="panel">
  <h2>Lens correction (optional, recommended for wide-angle cameras)</h2>
  <p class="help">
    Removes the barrel distortion that bends straight lines near the edges of the picture, so positions near the
    sides of the image stay accurate. You only have to do it once per camera and resolution, and it doesn't depend on
    how the camera is mounted. Your ground points stay valid; they are refit automatically.
    Print a checkerboard, tape it to something flat, and count its <b>inner</b> corners (where four squares meet;
    a board of 10&times;7 squares has 9&times;6). Hold it in front of the camera and click <b>Capture</b> about
    10&ndash;20 times, moving it each time: close and far, all four corners of the picture, tilted different ways.
  </p>
  <div class="lens-layout">
    <div style="flex:2; min-width:280px"><img id="lens-live" alt="live camera"></div>
    <div class="lens-controls">
      <div class="row">
        <span class="inline">Inner corners
          <input type="number" id="cb_cols" data-setting="cb_cols" min="3" max="30"> &times;
          <input type="number" id="cb_rows" data-setting="cb_rows" min="3" max="30"></span>
      </div>
      <div class="toolbar">
        <button id="btn-lens-capture" class="primary">Capture view</button>
        <span id="lens-count" style="font-size:13px">0 views</span>
      </div>
      <div class="toolbar">
        <button id="btn-lens-compute">Compute &amp; save lens correction</button>
        <button id="btn-lens-clear">Discard captured views</button>
      </div>
      <div class="row checkbox-row"><label><input type="checkbox" data-setting="lens_correction"> Use lens correction</label></div>
      <div id="lens-info" style="font-size:13px; color:#bbb"></div>
      <div class="toolbar" style="margin-top:8px"><button id="btn-lens-delete" class="danger">Delete saved lens correction</button></div>
      <div id="lens-msg"></div>
    </div>
  </div>
</section>

<script>
const $ = (id) => document.getElementById(id);
const canvas = $("cal-canvas"), ctx = canvas.getContext("2d");
const loupe = $("loupe"), lctx = loupe.getContext("2d");
const img = new Image();          // the captured frame points are clicked on
const liveImg = new Image();      // newest raw camera frame while in live mode
let mode = "live";                // "live" or "frozen"
let haveImage = false;
let snapshotSize = null;          // [w, h] of the frozen frame
let points = [];                  // {px:[x,y], X:"", Y:""}
let selected = -1;
let dragging = false;
let fit = null;                   // last preview result from the server
let savedInfo = null;

function note(text, cls) {
  const el = $("saved-note");
  el.textContent = text; el.className = "saved-note " + (cls || "");
  clearTimeout(note._t);
  note._t = setTimeout(() => { el.textContent = "Saved calibrations are kept on the Pi across restarts"; el.className = "saved-note"; }, 3000);
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const out = await res.json().catch(() => ({ ok: false, error: "bad response" }));
  if (!res.ok && out.ok === undefined) out.ok = false;
  return out;
}

// ---- snapshot ---------------------------------------------------------------
async function freeze(source, name) {
  const out = await api("/api/calibration/snapshot", { source, name: name || "" });
  if (out.ok === false) { $("readout").textContent = out.error; return false; }
  if (out.captures) fillCaptures(out.captures);
  await loadSnapshotImage(out.snapshot);
  return true;
}

function snapLabel(snap) {
  if (snap.source === "saved") return "SAVED CALIBRATION PHOTO";
  if (!snap.name) return "CAPTURED";
  const [date, clock] = snap.name.replace("capture_", "").replace(".jpg", "").split("_");
  return "CAPTURED " + date + " " + (clock || "").replaceAll("-", ":");
}

function loadSnapshotImage(snap) {
  return new Promise((resolve) => {
    img.onload = () => {
      haveImage = true;
      snapshotSize = [snap.width, snap.height];
      canvas.width = snap.width; canvas.height = snap.height;
      setMode("frozen", snapLabel(snap));
      $("readout").textContent = "Captured " + snap.width + "x" + snap.height + ". Click each floor mark, then type its X and Y.";
      $("capture-pick").value = snap.source === "capture" || snap.source === "live" ? (snap.name || "") : "";
      checkSizes();
      draw();
      resolve();
    };
    img.src = "/api/calibration/snapshot.jpg?id=" + snap.id + "&t=" + Date.now();
  });
}

function setMode(next, label) {
  mode = next;
  const badge = $("mode-badge");
  badge.className = "badge " + (next === "live" ? "live" : "frozen");
  badge.textContent = next === "live" ? "LIVE — click Capture frame to place points" : label;
  canvas.classList.toggle("live", next === "live");
  $("btn-live").disabled = next === "live";
  $("btn-save").disabled = !(fit && fit.ok) || next === "live";
  $("btn-save").title = next === "live" ? "Capture a frame first: points belong to a captured picture" : "";
  if (next === "live") {
    $("readout").textContent = "Live camera view. Existing points are shown so you can check they still line up.";
    pollLive();
  }
}

// Live preview: fetch the newest raw frame (no boxes) a few times a second while in live mode.
function pollLive() {
  if (mode !== "live" || pollLive.busy) return;
  pollLive.busy = true;
  liveImg.onload = () => {
    pollLive.busy = false;
    if (mode !== "live") return;
    if (canvas.width !== liveImg.naturalWidth || canvas.height !== liveImg.naturalHeight) {
      canvas.width = liveImg.naturalWidth; canvas.height = liveImg.naturalHeight;
    }
    draw();
    setTimeout(pollLive, 150);
  };
  liveImg.onerror = () => {
    pollLive.busy = false;
    if (mode !== "live") return;
    $("readout").textContent = "No camera picture yet (is the camera plugged in?). Retrying...";
    setTimeout(pollLive, 1000);
  };
  liveImg.src = "/api/calibration/live.jpg?t=" + Date.now();
}

function fillCaptures(list) {
  const pick = $("capture-pick");
  const keep = pick.value;
  pick.innerHTML = '<option value="">Earlier captures (' + list.length + ")&hellip;</option>";
  for (const c of list) {
    const o = document.createElement("option"); o.value = c.name; o.textContent = c.label; pick.appendChild(o);
  }
  pick.value = keep;
}

function checkSizes() {
  const warn = [];
  if (savedInfo && savedInfo.warnings) warn.push(...savedInfo.warnings);
  if (snapshotSize && savedInfo && savedInfo.live_size &&
      (snapshotSize[0] !== savedInfo.live_size[0] || snapshotSize[1] !== savedInfo.live_size[1])) {
    warn.push("This photo is " + snapshotSize.join("x") + " but the camera is now running at " + savedInfo.live_size.join("x") +
      ". Capture a new frame so the calibration matches the camera.");
  }
  $("warn-box").style.display = warn.length ? "block" : "none";
  $("warn-box").innerHTML = warn.map((w) => "&#9888; " + w).join("<br>");
}

// ---- drawing ------------------------------------------------------------------
function errColor(cm) {
  if (cm === null || cm === undefined) return "#4fa8ff";
  return cm < 5 ? "#6bff8f" : cm < 15 ? "#ffd166" : "#ff6b6b";
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const source = mode === "live" ? liveImg : img;
  if (!source.complete || !source.naturalWidth) return;
  ctx.drawImage(source, 0, 0);
  const s = canvas.width / 640;
  if (fit && fit.ok && fit.grid && $("show-grid").checked) {
    ctx.strokeStyle = "rgba(0, 220, 255, 0.45)"; ctx.lineWidth = Math.max(1, s);
    for (const line of fit.grid) {
      ctx.beginPath();
      line.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.stroke();
    }
  }
  const complete = completeIndexes();
  points.forEach((p, i) => {
    const k = complete.indexOf(i);
    const err = fit && fit.ok && k >= 0 ? fit.errors_cm[k] : null;
    if (fit && fit.ok && k >= 0 && fit.fitted_px[k]) {   // where the fit thinks this measured spot is
      const [fx, fy] = fit.fitted_px[k];
      ctx.strokeStyle = errColor(err); ctx.lineWidth = Math.max(1, s);
      ctx.beginPath(); ctx.moveTo(p.px[0], p.px[1]); ctx.lineTo(fx, fy); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(fx - 4 * s, fy); ctx.lineTo(fx + 4 * s, fy); ctx.moveTo(fx, fy - 4 * s); ctx.lineTo(fx, fy + 4 * s); ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(p.px[0], p.px[1], 6 * s, 0, Math.PI * 2);
    ctx.lineWidth = (i === selected ? 3 : 2) * s;
    ctx.strokeStyle = i === selected ? "#fff" : errColor(err); ctx.stroke();
    ctx.beginPath(); ctx.arc(p.px[0], p.px[1], 1.5 * s, 0, Math.PI * 2); ctx.fillStyle = "#fff"; ctx.fill();
    ctx.font = (13 * s) + "px sans-serif"; ctx.fillStyle = "#000";
    ctx.fillText(String(i + 1), p.px[0] + 9 * s + 1, p.px[1] - 7 * s + 1);
    ctx.fillStyle = i === selected ? "#fff" : errColor(err);
    ctx.fillText(String(i + 1), p.px[0] + 9 * s, p.px[1] - 7 * s);
  });
}

function drawLoupe(x, y) {
  if (!(mode === "live" ? liveImg.naturalWidth : haveImage)) return;
  loupe.style.display = "block";
  const zoom = 4, size = loupe.width;
  lctx.imageSmoothingEnabled = false;
  lctx.fillStyle = "#000"; lctx.fillRect(0, 0, size, size);
  lctx.drawImage(canvas, x - size / zoom / 2, y - size / zoom / 2, size / zoom, size / zoom, 0, 0, size, size);
  lctx.strokeStyle = "rgba(255,255,255,0.8)"; lctx.lineWidth = 1;
  lctx.beginPath(); lctx.moveTo(size / 2, 0); lctx.lineTo(size / 2, size); lctx.moveTo(0, size / 2); lctx.lineTo(size, size / 2); lctx.stroke();
}

// ---- table --------------------------------------------------------------------
function completeIndexes() {
  const out = [];
  points.forEach((p, i) => { if (isFinite(parseFloat(p.X)) && isFinite(parseFloat(p.Y))) out.push(i); });
  return out;
}

function renderTable() {
  const body = $("pt-body");
  body.innerHTML = "";
  const complete = completeIndexes();
  points.forEach((p, i) => {
    const k = complete.indexOf(i);
    const err = fit && fit.ok && k >= 0 ? fit.errors_cm[k] : null;
    const tr = document.createElement("tr");
    if (i === selected) tr.className = "sel";
    tr.innerHTML = '<td class="num">' + (i + 1) + '</td><td class="px">' + p.px[0].toFixed(1) + ", " + p.px[1].toFixed(1) +
      '</td><td><input type="text" inputmode="decimal" data-i="' + i + '" data-k="X"></td>' +
      '<td><input type="text" inputmode="decimal" data-i="' + i + '" data-k="Y"></td>' +
      '<td style="color:' + errColor(err) + '">' + (err === null ? (k >= 0 ? "" : "needs X, Y") : err.toFixed(1) + " cm") + "</td>" +
      '<td><button class="xbtn" data-del="' + i + '" title="remove">&times;</button></td>';
    tr.querySelectorAll("input").forEach((inp) => {
      inp.value = p[inp.dataset.k];
      inp.addEventListener("input", () => { p[inp.dataset.k] = inp.value.trim(); schedulePreview(); });
      inp.addEventListener("focus", () => { selected = i; draw(); highlightRow(); });
    });
    tr.querySelector("[data-del]").addEventListener("click", () => removePoint(i));
    body.appendChild(tr);
  });
  $("btn-save").disabled = !(fit && fit.ok) || mode === "live";
}

function highlightRow() {
  [...$("pt-body").children].forEach((tr, i) => tr.className = i === selected ? "sel" : "");
}

function updateErrorsOnly() {
  // Refresh the error column without rebuilding inputs (keeps the cursor where you are typing).
  const complete = completeIndexes();
  [...$("pt-body").children].forEach((tr, i) => {
    const k = complete.indexOf(i);
    const err = fit && fit.ok && k >= 0 ? fit.errors_cm[k] : null;
    const cell = tr.children[4];
    cell.style.color = errColor(err);
    cell.textContent = err === null ? (k >= 0 ? "" : "needs X, Y") : err.toFixed(1) + " cm";
  });
  $("btn-save").disabled = !(fit && fit.ok) || mode === "live";
}

function removePoint(i) {
  points.splice(i, 1);
  if (selected >= points.length) selected = points.length - 1;
  renderTable(); schedulePreview(); draw();
}

// ---- preview / save -------------------------------------------------------------
function payload() {
  return completeIndexes().map((i) => ({ pixel: points[i].px, world: [parseFloat(points[i].X), parseFloat(points[i].Y)] }));
}

function schedulePreview() {
  clearTimeout(schedulePreview._t);
  schedulePreview._t = setTimeout(runPreview, 250);
}

async function runPreview() {
  const pts = payload();
  const summary = $("fit-summary");
  if (pts.length < 4) {
    fit = null;
    summary.innerHTML = '<span class="warn">' + pts.length + " of at least 4 points have X and Y.</span>";
    updateErrorsOnly(); draw(); return;
  }
  fit = await api("/api/calibration/preview", { points: pts });
  if (!fit.ok) {
    summary.innerHTML = '<span class="bad">' + fit.error + "</span>";
  } else if (fit.points === 4) {
    summary.innerHTML = '<span class="ok">Fits.</span> With exactly 4 points the error is always 0, so accuracy can\'t be checked. Add a few more points to see how good it is.';
  } else {
    const cls = fit.max_error_cm < 5 ? "ok" : fit.max_error_cm < 15 ? "warn" : "bad";
    summary.innerHTML = '<span class="' + cls + '">Average error ' + fit.mean_error_cm + " cm, worst " + fit.max_error_cm + " cm.</span>" +
      (fit.max_error_cm >= 15 ? " A big error on one point usually means that point was mis-measured or mis-clicked." : "") +
      (fit.lens_used ? " (lens correction applied)" : "");
  }
  updateErrorsOnly(); draw();
}

$("btn-save").addEventListener("click", async () => {
  const out = await api("/api/calibration/save", { points: payload() });
  const msg = $("save-msg");
  if (out.ok === false) { msg.innerHTML = '<span class="bad">' + out.error + "</span>"; return; }
  msg.innerHTML = '<span class="ok">Saved and in use now (' + out.points + " points).</span> It will load automatically after a restart.";
  note("Calibration saved ✓", "flash");
  await refreshInfo();
});

// ---- canvas interaction ----------------------------------------------------------
function toImage(evt) {
  const r = canvas.getBoundingClientRect();
  return [(evt.clientX - r.left) * canvas.width / r.width, (evt.clientY - r.top) * canvas.height / r.height];
}

function nearest(x, y) {
  const r = canvas.getBoundingClientRect();
  const limit = 14 * canvas.width / r.width;
  let best = -1, bestD = limit;
  points.forEach((p, i) => { const d = Math.hypot(p.px[0] - x, p.px[1] - y); if (d < bestD) { best = i; bestD = d; } });
  return best;
}

function undistortPx(u, v, lens) {
  const K = lens.K, d = lens.dist;
  const fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2];
  const k1 = d[0] || 0, k2 = d[1] || 0, p1 = d[2] || 0, p2 = d[3] || 0, k3 = d[4] || 0;
  const x0 = (u - cx) / fx, y0 = (v - cy) / fy;
  let x = x0, y = y0;
  for (let i = 0; i < 20; i++) {
    const r2 = x * x + y * y;
    const icdist = 1 / (1 + ((k3 * r2 + k2) * r2 + k1) * r2);
    const dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
    const dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    x = (x0 - dx) * icdist; y = (y0 - dy) * icdist;
  }
  return [x * fx + cx, y * fy + cy];
}

function pixelToWorld(x, y) {
  if (!fit || !fit.ok) return null;
  let [u, v] = fit.lens ? undistortPx(x, y, fit.lens) : [x, y];
  const H = fit.H;
  const w = H[2][0] * u + H[2][1] * v + H[2][2];
  return [(H[0][0] * u + H[0][1] * v + H[0][2]) / w, (H[1][0] * u + H[1][1] * v + H[1][2]) / w];
}

canvas.addEventListener("pointerdown", (evt) => {
  if (mode === "live") { $("readout").textContent = "Click \u201cCapture frame\u201d first, then click the floor marks on the captured picture."; return; }
  if (!haveImage) return;
  canvas.focus();
  const [x, y] = toImage(evt);
  const hit = nearest(x, y);
  if (hit >= 0) {
    selected = hit; dragging = true;
  } else {
    points.push({ px: [Math.round(x * 2) / 2, Math.round(y * 2) / 2], X: "", Y: "" });
    selected = points.length - 1; dragging = true;
    renderTable();
    const input = $("pt-body").lastChild.querySelector('input[data-k="X"]');
    setTimeout(() => input && input.focus({ preventScroll: true }), 0);
  }
  canvas.setPointerCapture(evt.pointerId);
  highlightRow(); draw();
});

canvas.addEventListener("pointermove", (evt) => {
  if (mode !== "live" && !haveImage) return;
  const [x, y] = toImage(evt);
  if (dragging && selected >= 0) {
    points[selected].px = [Math.round(x * 2) / 2, Math.round(y * 2) / 2];
    const cell = $("pt-body").children[selected];
    if (cell) cell.children[1].textContent = points[selected].px[0].toFixed(1) + ", " + points[selected].px[1].toFixed(1);
    draw();
  }
  drawLoupe(x, y);
  const w = pixelToWorld(x, y);
  $("readout").textContent = "Pixel " + x.toFixed(0) + ", " + y.toFixed(0) +
    (w ? "  →  floor X " + w[0].toFixed(2) + " m, Y " + w[1].toFixed(2) + " m" : "");
});

canvas.addEventListener("pointerup", () => { if (dragging) { dragging = false; schedulePreview(); } });
canvas.addEventListener("pointerleave", () => { loupe.style.display = "none"; });

canvas.addEventListener("keydown", (evt) => {
  if (selected < 0 || mode === "live") return;
  const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[evt.key];
  if (step) {
    evt.preventDefault();
    const p = points[selected]; p.px = [p.px[0] + step[0], p.px[1] + step[1]];
    renderTable(); draw(); drawLoupe(p.px[0], p.px[1]); schedulePreview();
  } else if (evt.key === "Delete" || evt.key === "Backspace") {
    evt.preventDefault(); removePoint(selected);
  }
});

$("show-grid").addEventListener("change", draw);
$("btn-capture").addEventListener("click", async () => {
  if (await freeze("live")) note("Frame captured and kept on the Pi \u2713", "flash");
});
$("btn-live").addEventListener("click", () => setMode("live"));
$("capture-pick").addEventListener("change", (e) => { if (e.target.value) freeze("capture", e.target.value); });
$("btn-saved-img").addEventListener("click", () => freeze("saved"));
$("btn-clear").addEventListener("click", () => {
  if (points.length && !confirmClear()) return;
  points = []; selected = -1; fit = null; renderTable(); runPreview();
});
function confirmClear() { return window.confirm("Remove all points from the editor? (The saved calibration is untouched until you save.)"); }
$("btn-load").addEventListener("click", loadSavedPoints);

function loadSavedPoints() {
  if (!savedInfo || !savedInfo.saved) { $("save-msg").textContent = "No saved points yet."; return; }
  const s = savedInfo.saved;
  points = s.pixels.map((px, i) => ({ px: [px[0], px[1]], X: String(s.world[i][0]), Y: String(s.world[i][1]) }));
  selected = -1; renderTable(); runPreview();
}

// ---- lens ------------------------------------------------------------------------
async function postSetting(patch) {
  const res = await api("/api/settings", patch);
  if (res.save_error) note(res.save_error, "err"); else if (res.changed && res.changed.length) note("Saved ✓", "flash");
  return res;
}

document.querySelectorAll("[data-setting]").forEach((el) => {
  el.addEventListener("change", async () => {
    const v = el.type === "checkbox" ? el.checked : parseFloat(el.value);
    if (el.type !== "checkbox" && !isFinite(v)) return;
    await postSetting({ [el.dataset.setting]: v });
    if (el.dataset.setting === "lens_correction") { await refreshInfo(); runPreview(); }
  });
});

$("btn-lens-capture").addEventListener("click", async () => {
  $("lens-msg").textContent = "Looking for the board...";
  const out = await api("/api/lens/capture", {});
  $("lens-msg").innerHTML = out.ok === false ? '<span class="bad">' + out.error + "</span>"
    : '<span class="' + (out.found ? "ok" : "warn") + '">' + out.message + "</span>";
  if (out.views !== undefined) $("lens-count").textContent = out.views + " view" + (out.views === 1 ? "" : "s");
});
$("btn-lens-compute").addEventListener("click", async () => {
  $("lens-msg").textContent = "Computing (a few seconds)...";
  const out = await api("/api/lens/compute", {});
  $("lens-msg").innerHTML = out.ok === false ? '<span class="bad">' + out.error + "</span>" : '<span class="ok">' + out.message + "</span>";
  if (out.ok !== false) note("Lens correction saved ✓", "flash");
  await refreshInfo(); runPreview();
});
$("btn-lens-clear").addEventListener("click", async () => {
  const out = await api("/api/lens/clear", {});
  $("lens-count").textContent = "0 views"; $("lens-msg").textContent = "Captured views discarded.";
});
$("btn-lens-delete").addEventListener("click", async () => {
  if (!window.confirm("Delete the saved lens correction?")) return;
  await api("/api/lens/delete", {});
  $("lens-msg").textContent = "Lens correction deleted.";
  await refreshInfo(); runPreview();
});

async function refreshInfo() {
  savedInfo = await api("/api/calibration");
  const i = savedInfo.info;
  $("lens-info").innerHTML = i.lens_file
    ? "Saved lens correction: " + i.lens_size.join("x") + ", " + i.lens_views + " views, error " + i.lens_rms_px + " px &mdash; " +
      (i.lens_used ? '<span class="ok">in use</span>' : '<span class="warn">not in use</span>')
    : "No lens correction saved.";
  $("lens-count").textContent = savedInfo.lens.views + " view" + (savedInfo.lens.views === 1 ? "" : "s");
  fillCaptures(savedInfo.captures || []);
  checkSizes();
}

async function start() {
  const out = await api("/api/settings");
  document.querySelectorAll("[data-setting]").forEach((el) => {
    const v = out.settings[el.dataset.setting];
    if (el.type === "checkbox") el.checked = !!v; else el.value = v;
  });
  await refreshInfo();
  const snap = savedInfo.snapshot;          // e.g. a frame captured from the dashboard
  if (snap) await loadSnapshotImage(snap);
  else setMode("live");
  if (savedInfo.saved) loadSavedPoints(); else renderTable();
  $("lens-live").src = "/stream/video";
}

start();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _camera_arg(value: str):
    value = value.strip()
    if value.lower() == "auto":
        return "auto"
    return int(value) if re.fullmatch(r"\d+", value) else value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Testeye vision pipeline + web dashboard. With no arguments it configures itself for "
                    "the machine it runs on; everything adjustable on the dashboard is saved in "
                    "webgui_settings.json and survives restarts. Camera flags given here override the "
                    "saved values (and are then saved).")
    parser.add_argument("--model", default=None,
                        help=".pt file or *_rknn_model folder. Default: ./best_rknn_model on a Rockchip "
                             "board (if present), otherwise ./best.pt")
    parser.add_argument("--camera", type=_camera_arg, default="auto",
                        help="auto (default: first USB camera, else 0), a camera index, a device path (/dev/video2), or a video file to loop for testing.")
    parser.add_argument("--device", default=None, help="cuda:0, mps, or cpu. Ignored for RKNN models.")
    parser.add_argument("--half", action="store_true", help="FP16 inference on a CUDA GPU.")
    parser.add_argument("--v4l2", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the V4L2 camera backend. Default: on for Linux.")
    parser.add_argument("--mjpg", action=argparse.BooleanOptionalAction, default=None,
                        help="Request MJPG from the camera (needed for 60 fps over USB). Saved setting, default on.")
    parser.add_argument("--width", type=int, default=None, help="Capture width (saved setting; 0 = camera default).")
    parser.add_argument("--height", type=int, default=None, help="Capture height (saved setting).")
    parser.add_argument("--fps", type=int, default=None, help="Requested camera fps (saved setting, default 60).")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel inference workers. 0 = auto (3 on RK3588 / one per NPU core, else 1).")
    parser.add_argument("--no-tune", action="store_true", help="Skip priority / governor / core-pinning tweaks.")
    parser.add_argument("--no-web", action="store_true",
                        help="Run detection + NetworkTables only, without the dashboard.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address; 0.0.0.0 exposes it on the robot's LAN/switch.")
    parser.add_argument("--port", type=int, default=5801,
                        help="Dashboard port. FRC field firewalls only pass TCP 1180-1190 and 5800-5810.")
    parser.add_argument("--stream-fps-cap", type=int, default=None,
                        help="Max frames/sec sent to the browser (saved setting, default 20).")
    parser.add_argument("--settings-file", default=str(SETTINGS_FILE), help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    settings = Settings(Path(args.settings_file))
    if IS_ROCKCHIP:
        settings.set_default("cpu_threads", 2)  # leave cores for the camera / workers instead of OpenCV fighting them
    settings.load()

    overrides = {"cam_width": args.width, "cam_height": args.height, "cam_fps": args.fps,
                 "cam_mjpg": args.mjpg, "stream_fps_cap": args.stream_fps_cap}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if overrides:
        settings.update(overrides)

    # Side effects of settings, applied now and whenever they change on the dashboard.
    def apply(changed: dict) -> None:
        if "cpu_threads" in changed:
            threads = settings.cpu_threads
            cv2.setNumThreads(threads if threads > 0 else -1)
        if "team" in changed and robotApi is not None and hasattr(robotApi, "configure"):
            robotApi.configure(settings.team)
        if "lens_correction" in changed:
            homography.set_lens_enabled(settings.lens_correction)
    settings.add_listener(apply)
    apply({"cpu_threads": None, "team": None, "lens_correction": None})

    status = Status()
    bus = FrameBus()
    timing = Timing()
    stop_event = threading.Event()

    status.tuning = "disabled (--no-tune)" if args.no_tune else tune_system()
    print(f"[tune] {status.tuning}")
    cal = homography.info()
    print(f"[calibration] {'calibrated: ' + cal['source'] if cal['calibrated'] else cal['error']}"
          f"{' + lens correction' if cal['lens_used'] else ''}")

    pipeline = Pipeline(args, settings, status, bus, timing, stop_event)

    if args.no_web:
        try:
            pipeline.run()
        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
        return

    worker = threading.Thread(target=pipeline.run, name="pipeline", daemon=True)
    worker.start()

    calibration = CalibrationService(pipeline, settings)
    app = create_app(settings, status, bus, timing, pipeline, calibration)
    print(f"[web] dashboard on http://{'<this-ip>' if args.host == '0.0.0.0' else args.host}:{args.port}")
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        stop_event.set()
        worker.join(timeout=3.0)


if __name__ == "__main__":
    main()
