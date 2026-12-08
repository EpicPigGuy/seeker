"""
Web dashboard + vision pipeline for the Testeye robot camera.

Just run it -- on an Orange Pi it tunes itself:

    python webgui.py

and open  http://<pi-ip>:5801  from any laptop/phone on the robot network.

What it does automatically
--------------------------
* Picks ./best_rknn_model on a Rockchip board (falls back to best.pt, with a warning).
* Opens the camera through V4L2 as MJPG at 60 fps (resolution is left alone so it
  keeps matching your homography calibration).
* Best-effort system tuning (needs root; skipped quietly otherwise): CPU/NPU
  "performance" governors, higher process priority, and on an RK3588 the Python
  process is pinned to the four fast A76 cores.
* Runs capture, inference, publishing and dashboard rendering on SEPARATE threads,
  and on RK3588 runs 3 inference workers so all 3 NPU cores stay busy. Frames that
  nobody has time for are dropped, so results are always from the freshest picture.
  Throughput is limited by the camera (60 fps), not by inference latency.
* Publishes to NetworkTables the moment a frame is done (no 100 ms batching).

Competition behaviour
---------------------
Dashboard video/chart streaming is the only thing that costs real CPU, so it is
paused automatically while the robot is ENABLED (read from the roboRIO via
/FMSInfo/FMSControlData). Detection + NetworkTables never pause. When the robot is
disabled again (before / after the match) the streams come back by themselves.
The settings panel and status page stay reachable the whole time. Override with the
"Video streaming" setting (Auto / Always on / Always off).

FRC field firewall note: only TCP 1180-1190 and 5800-5810 are open to teams, so the
default port here is 5801 (not 8080). Check this year's Game Manual for the list.

Requires: pip install flask opencv-python numpy ultralytics pyntcore
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from ultralytics import YOLO

import camera_time
import homography

try:
    import robotApi
except ImportError:
    robotApi = None
    print("No robot api!")

try:
    import torch
except ImportError:
    torch = None
    print("No torch!")


SCRIPT_DIR = Path(__file__).resolve().parent
IS_LINUX = sys.platform.startswith("linux")


def _read_board() -> str:
    try:
        return Path("/proc/device-tree/compatible").read_bytes().replace(b"\0", b" ").decode(errors="ignore").lower()
    except OSError:
        return ""


BOARD = _read_board()
IS_ROCKCHIP = "rockchip" in BOARD


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

@dataclass
class Settings:
    """Runtime-adjustable variables. Every field here can be changed from the
    web UI without restarting the process or reloading the model.
    """
    confidence: float = 0.25
    imgsz: int = 640
    scale: float = 40.0          # chart pixels-per-meter
    cpu_threads: int = 0         # 0 = leave OpenCV's default thread count alone
    jpeg_quality: int = 80       # stream compression, 1-100 (lower = less bandwidth)
    frame_interval: int = 1      # send 1 of every N processed frames to the browser
    show_boxes: bool = True
    show_chart: bool = True
    stream_mode: str = "auto"    # auto = pause while robot enabled, on = always, off = never
    target_hz: int = 50          # robot loop rate; only used to count "late" frames
    imgsz_locked: bool = False   # RKNN models have their input size baked in

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "confidence": self.confidence,
                "imgsz": self.imgsz,
                "scale": self.scale,
                "cpu_threads": self.cpu_threads,
                "jpeg_quality": self.jpeg_quality,
                "frame_interval": self.frame_interval,
                "show_boxes": self.show_boxes,
                "show_chart": self.show_chart,
                "stream_mode": self.stream_mode,
                "target_hz": self.target_hz,
                "imgsz_locked": self.imgsz_locked,
            }

    def update(self, patch: dict) -> None:
        new_threads = None
        with self._lock:
            if "confidence" in patch:
                self.confidence = max(0.01, min(0.99, float(patch["confidence"])))
            if "imgsz" in patch and not self.imgsz_locked:
                self.imgsz = max(64, int(patch["imgsz"]))
            if "scale" in patch:
                self.scale = max(5.0, min(200.0, float(patch["scale"])))
            if "cpu_threads" in patch:
                self.cpu_threads = max(0, int(patch["cpu_threads"]))
                new_threads = self.cpu_threads
            if "jpeg_quality" in patch:
                self.jpeg_quality = max(10, min(100, int(patch["jpeg_quality"])))
            if "frame_interval" in patch:
                self.frame_interval = max(1, int(patch["frame_interval"]))
            if "show_boxes" in patch:
                self.show_boxes = bool(patch["show_boxes"])
            if "show_chart" in patch:
                self.show_chart = bool(patch["show_chart"])
            if "stream_mode" in patch and patch["stream_mode"] in ("auto", "on", "off"):
                self.stream_mode = patch["stream_mode"]
            if "target_hz" in patch:
                self.target_hz = max(1, min(250, int(patch["target_hz"])))
        # setNumThreads is a global OpenCV call; do it outside the lock.
        if new_threads is not None:
            cv2.setNumThreads(new_threads if new_threads > 0 else -1)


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

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "hz": round(self.hz, 2),
                "update_ms": round(self.update_ms, 1),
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
                "error": self.error,
            }


@dataclass
class Timing:
    """EMA-smoothed per-stage timing, in milliseconds, for the 'where is the time
    going' pie chart. Stages run on different threads now, so the slices are
    "average time per frame spent in each stage"; a big idle slice is GOOD (it
    means the camera is the limit, not the compute).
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
    clients are pulling each one. Rendering only happens while somebody watches.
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
        summary = "applied: " + (", ".join(applied) or "nothing") + " | skipped (need root): " + ", ".join(skipped)
    else:
        summary = "applied: " + (", ".join(applied) or "nothing to do")
    return summary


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
    rknn_mode = is_rknn_model(model_path)
    model = YOLO(str(model_path))
    if rknn_mode:
        device = None  # RKNN runtime manages the NPU itself
    else:
        if device_arg:
            device = device_arg
        elif torch is not None and torch.cuda.is_available():
            device = "cuda:0"
        elif torch is not None and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        model.to(device)
    return model, device, rknn_mode


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class FrameSource:
    """Reads the camera on its own thread and hands each frame to exactly ONE
    consumer (the freshest unclaimed frame wins; older ones are dropped, so the
    pipeline can never fall behind real time). Also survives the camera being
    late to enumerate at boot or being unplugged and replugged mid-run.
    """

    def __init__(self, index: int, backend: int, width: int, height: int, fps: int, mjpg: bool):
        self._index, self._backend = index, backend
        self._want_w, self._want_h, self._want_fps, self._mjpg = width, height, fps, mjpg
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._seq = 0
        self._claimed = 0
        self._stop = threading.Event()
        self.ok = False
        self.width = 0
        self.height = 0
        self.fps = 0.0               # measured, smoothed
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self._index, self._backend)
        if not cap.isOpened():
            cap.release()
            return None
        # Order matters on V4L2: pixel format first, then size, then rate.
        if self._mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if self._want_w and self._want_h:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._want_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._want_h)
        if self._want_fps:
            cap.set(cv2.CAP_PROP_FPS, self._want_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self) -> None:
        cap = None
        failures = 0
        last = 0.0
        while not self._stop.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    self.ok = False
                    self._stop.wait(0.5)
                    continue
                failures = 0
                last = 0.0
            ok, frame = cap.read()  # read() allocates a new array each call, so no copy is needed
            if not ok:
                self.ok = False
                failures += 1
                if failures >= 25:  # ~0.5 s of nothing: reopen the device
                    cap.release()
                    cap = None
                else:
                    time.sleep(0.02)
                continue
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

    def get_next(self, timeout: float):
        """Claim the newest unclaimed frame -> (seq, frame, capture_time) or None on timeout."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > self._claimed or self._stop.is_set(), timeout)
            if self._stop.is_set() or self._seq <= self._claimed or self._frame is None:
                return None
            self._claimed = self._seq
            return self._seq, self._frame, self._t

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

    def publish(self, seq: int, t_capture: float, api_results: list, positions: list):
        """Returns (published, latency_ms, publish_ms)."""
        with self._lock:
            if seq <= self._last_seq:
                return False, 0.0, 0.0
            first = self._last_seq == 0
            self._last_seq = seq

            t0 = time.perf_counter()
            latency_ms = (t0 - t_capture) * 1000.0
            elapsed = camera_time.updatePositions(positions)
            if robotApi is not None and hasattr(robotApi, "update"):
                try:
                    robotApi.update(api_results, positions, frame_id=seq, latency_ms=latency_ms)
                except Exception as exc:
                    print(f"[publish] robotApi.update failed: {exc}")
            publish_ms = (time.perf_counter() - t0) * 1000.0

            with self._status._lock:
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


def make_chart_template(width=400, height=600, scale=40.0):
    """Static rings/labels background for the top-down chart. Rebuilt only
    when the scale setting actually changes.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    origin = (width // 2, height)
    for radius_m in range(2, 15, 2):
        cv2.circle(canvas, origin, int(radius_m * scale), (40, 40, 40), 1)
        cv2.putText(
            canvas, f"{radius_m}m",
            (origin[0] + 5, origin[1] - int(radius_m * scale) - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1,
        )
    cv2.line(canvas, (origin[0], 0), origin, (80, 80, 80), 1)
    cv2.putText(canvas, "GREEN = Homography", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return canvas


class Renderer(threading.Thread):
    """Draws boxes / chart and JPEG-encodes them, off the detection path.

    Inference workers just hand over (frame, detections) and move on; if this
    thread is busy or nobody is watching, the hand-over is skipped, so the
    dashboard can never slow detection down.
    """

    def __init__(self, bus: FrameBus, timing: Timing, status: Status, allowed, fps_cap: int,
                 stop_event: threading.Event):
        super().__init__(name="renderer", daemon=True)
        self._bus, self._timing, self._status = bus, timing, status
        self._allowed = allowed
        self._period = (1.0 / fps_cap) if fps_cap > 0 else 0.0
        self._stop_event = stop_event
        self._cond = threading.Condition()
        self._job = None
        self._last_submit = 0.0
        self._chart_template = None
        self._cached_scale = None

    def submit(self, seq: int, frame: np.ndarray, detections: list, cur: dict) -> None:
        if seq % cur["frame_interval"]:
            return
        now = time.perf_counter()
        if now - self._last_submit < self._period:
            return
        want_video = self._bus.active("video")
        want_chart = cur["show_chart"] and self._bus.active("chart")
        if not (want_video or want_chart) or not self._allowed():
            return
        with self._cond:
            self._job = (frame, detections, cur, want_video, want_chart)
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

    def _render(self, frame, detections, cur, want_video, want_chart) -> None:
        t0 = time.perf_counter()
        chart = None
        if want_chart:
            if self._chart_template is None or self._cached_scale != cur["scale"]:
                self._chart_template = make_chart_template(scale=cur["scale"])
                self._cached_scale = cur["scale"]
            chart = self._chart_template.copy()
        chart_h, chart_w = chart.shape[:2] if chart is not None else (0, 0)

        for (x1, y1, x2, y2, confidence, class_name, real_x, real_y) in detections:
            if want_video and cur["show_boxes"]:
                xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (xi1, yi1), (xi2, yi2), (0, 255, 0), 2)
                label = f"{class_name} ({confidence:.2f}) x:{real_x:.2f} y:{real_y:.2f}m"
                cv2.putText(frame, label, (xi1, max(18, yi1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            if chart is not None:
                gx = int(chart_w // 2 + real_x * cur["scale"])
                gy = int(chart_h - real_y * cur["scale"])
                if 0 <= gx < chart_w and 0 <= gy < chart_h:
                    cv2.circle(chart, (gx, gy), 6, (0, 255, 0), -1)
                    cv2.putText(chart, f"H {class_name}", (gx + 8, gy - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

        params = [int(cv2.IMWRITE_JPEG_QUALITY), cur["jpeg_quality"]]
        if want_video:
            hz = self._status.hz
            cv2.putText(frame, f"Update: {hz:.1f} Hz" if hz else "Update: -- Hz",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            ok, jpeg = cv2.imencode(".jpg", frame, params)
            if ok:
                self._bus.publish("video", jpeg.tobytes())
        if chart is not None:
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
        self._warned: set[str] = set()

    # -- robot / streaming state ------------------------------------------
    def streaming_allowed(self) -> bool:
        mode = self.settings.stream_mode
        if mode == "on":
            return True
        if mode == "off":
            return False
        return not (robotApi is not None and hasattr(robotApi, "robot_enabled") and robotApi.robot_enabled())

    def _warn_once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            print(message)

    # -- main thread body ---------------------------------------------------
    def run(self) -> None:
        source = None
        try:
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
                    self.settings.imgsz, self.settings.imgsz_locked = size, True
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

            use_v4l2 = IS_LINUX if self.args.v4l2 is None else self.args.v4l2
            source = FrameSource(self.args.camera, cv2.CAP_V4L2 if use_v4l2 else cv2.CAP_ANY,
                                 self.args.width, self.args.height, self.args.fps, self.args.mjpg)
            renderer = Renderer(self.bus, self.timing, self.status, self.streaming_allowed,
                                self.args.stream_fps_cap, self.stop_event)
            renderer.start()

            # Wait (without failing) until the camera actually delivers something.
            while not self.stop_event.is_set() and source.width == 0:
                self.stop_event.wait(0.2)
            if self.stop_event.is_set():
                return
            self.status.frame_size = f"{source.width}x{source.height}"
            self._check_calibration_size(source.width, source.height)
            print(f"[pipeline] camera {source.width}x{source.height}, {workers} inference worker(s), "
                  f"model {model_path.name} on {self.status.device}")

            threads = []
            for index, (model, _, _) in enumerate(models):
                thread = threading.Thread(
                    target=self._worker, args=(index, model, names, device, rknn_mode, source, renderer),
                    name=f"worker-{index}", daemon=True)
                thread.start()
                threads.append(thread)

            while not self.stop_event.is_set():
                self.status.camera_ok = source.ok
                self.status.camera_fps = source.fps
                self.stop_event.wait(0.25)
            for thread in threads:
                thread.join(timeout=1.0)
        except Exception as exc:
            self.status.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            camera_time.printTimeSummary()
            if source is not None:
                source.release()

    def _check_calibration_size(self, width: int, height: int) -> None:
        """The homography maps pixels of the calibration photo to meters, so live
        frames must be the same size or every position is wrong."""
        path = SCRIPT_DIR / "calibration" / "calibration_frame.jpg"
        reference = cv2.imread(str(path)) if path.exists() else None
        if reference is not None and reference.shape[:2] != (height, width):
            print(f"WARNING: live camera is {width}x{height} but calibration_frame.jpg is "
                  f"{reference.shape[1]}x{reference.shape[0]}. Ground positions will be off unless you "
                  "re-run calibration at the live resolution (or set --width/--height to match).")

    def _worker(self, index: int, model, names, device, rknn_mode: bool, source: FrameSource,
                renderer: Renderer) -> None:
        warmed = False
        t_wait = time.perf_counter()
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

                if not warmed:  # first call is slow (NPU/graph init); don't spend a real frame's latency on it
                    model(np.zeros_like(frame), **kwargs)
                    warmed = True

                t0 = time.perf_counter()
                result = model(frame, **kwargs)[0]
                inference_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                positions, api_results, detections = [], [], []
                boxes = result.boxes
                if len(boxes):
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clses = boxes.cls.cpu().numpy().astype(int)
                    ground = homography.applyHomographyBatch(xyxy)
                    for (x1, y1, x2, y2), confidence, class_id, (real_x, real_y) in zip(xyxy, confs, clses, ground):
                        name = names[class_id]
                        real_x, real_y = float(real_x), float(real_y)
                        positions.append({"id": int(class_id), "name": name,
                                          "confidence": float(confidence), "x": real_x, "y": real_y})
                        api_results.append({"label": name, "confidence": float(confidence),
                                            "corners": [[float(x1), float(y1)], [float(x2), float(y1)],
                                                        [float(x2), float(y2)], [float(x1), float(y2)]]})
                        detections.append((x1, y1, x2, y2, confidence, name, real_x, real_y))
                postprocess_ms = (time.perf_counter() - t0) * 1000.0

                published, latency_ms, publish_ms = self.publisher.publish(seq, t_capture, api_results, positions)
                if published:
                    renderer.submit(seq, frame, detections, cur)
                    self.timing.record_worker(wait_ms, inference_ms, postprocess_ms, publish_ms, latency_ms)
            except Exception as exc:  # one bad frame must never kill a worker mid-match
                self._warn_once(f"[worker-{index}] {type(exc).__name__}: {exc}")
                time.sleep(0.01)
            t_wait = time.perf_counter()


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


def create_app(settings: Settings, status: Status, bus: FrameBus, timing: Timing,
               pipeline: Pipeline) -> Flask:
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

    @app.route("/")
    def index():
        return INDEX_HTML

    @app.route("/stream/video")
    def stream_video():
        return stream("video")

    @app.route("/stream/chart")
    def stream_chart():
        return stream("chart")

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        if request.method == "POST":
            settings.update(request.get_json(force=True, silent=True) or {})
        return jsonify(settings.as_dict())

    @app.route("/api/status")
    def api_status():
        payload = status.as_dict()
        video_viewers, chart_viewers = bus.viewer_counts()
        payload["video_viewers"] = video_viewers
        payload["chart_viewers"] = chart_viewers
        payload["streaming"] = pipeline.streaming_allowed()
        payload["target_hz"] = settings.target_hz
        robot = {"connected": False, "enabled": False, "fms": False}
        if robotApi is not None and hasattr(robotApi, "robot_state"):
            robot = robotApi.robot_state()
        payload["robot"] = robot
        return jsonify(payload)

    @app.route("/api/timing")
    def api_timing():
        return jsonify(timing.as_dict())

    return app


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Testeye Dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; }
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; background: #111; color: #eee; margin: 0; padding: 16px; }
  h1 { font-size: 18px; margin: 0 0 12px; }
  .layout { display: flex; flex-wrap: wrap; gap: 16px; }
  .streams { display: flex; flex-direction: column; gap: 12px; flex: 2; min-width: 320px; }
  .streams img { width: 100%; max-width: 720px; background: #000; border-radius: 6px; display: block; }
  #paused-banner { display: none; max-width: 720px; background: #2a2210; border: 1px solid #6b5412; color: #ffd166;
                   border-radius: 6px; padding: 14px 16px; font-size: 14px; line-height: 1.4; }
  .panel { flex: 1; min-width: 260px; background: #1b1b1b; border-radius: 8px; padding: 14px 16px; }
  .panel h2 { font-size: 14px; text-transform: uppercase; color: #999; margin: 0 0 10px; }
  .row { display: flex; justify-content: space-between; align-items: center; margin: 10px 0; gap: 10px; }
  .row label { font-size: 13px; flex: 1; }
  .row input[type=range] { flex: 2; }
  .row input[type=number] { width: 64px; background: #222; color: #eee; border: 1px solid #444; border-radius: 4px; padding: 4px; }
  .row .val { width: 48px; text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; }
  .row select { flex: 2; background: #222; color: #eee; border: 1px solid #444; border-radius: 4px; padding: 4px; }
  .checkbox-row label { display: flex; align-items: center; gap: 8px; font-size: 13px; }
  .status dl { display: grid; grid-template-columns: 1fr auto; gap: 4px 8px; margin: 0; font-size: 13px; }
  .status dt { color: #999; }
  .status dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
  .stutter-warn { color: #ff6b6b; }
  .ok { color: #6bff8f; }
  .warn { color: #ffd166; }
  .hint { font-size: 11px; color: #888; margin: -4px 0 8px; }
  .timing-legend { list-style: none; margin: 12px 0 0; padding: 0; font-size: 12px; }
  .timing-legend li { display: flex; justify-content: space-between; padding: 3px 0; }
  .timing-legend .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
</style>
</head>
<body>
<h1>Testeye Vision Dashboard</h1>
<div class="layout">
  <div class="streams">
    <div id="paused-banner">
      <b>Video streaming paused &mdash; robot is enabled.</b><br>
      Detection and NetworkTables are still running at full speed. Video comes back
      automatically when the robot is disabled (or set &ldquo;Video streaming&rdquo; to Always on).
    </div>
    <img id="video-stream" src="/stream/video" alt="camera stream">
    <img id="chart-stream" src="/stream/chart" alt="ground-plane chart">
  </div>

  <div class="panel">
    <h2>Settings</h2>

    <div class="row">
      <label for="stream_mode">Video streaming</label>
      <select id="stream_mode">
        <option value="auto">Auto (pause while enabled)</option>
        <option value="on">Always on</option>
        <option value="off">Always off</option>
      </select>
    </div>

    <div class="row">
      <label for="confidence">Confidence threshold</label>
      <input type="range" id="confidence" min="0.05" max="0.95" step="0.01">
      <span class="val" id="confidence-val"></span>
    </div>

    <div class="row">
      <label for="imgsz">Inference size (px)</label>
      <select id="imgsz">
        <option value="320">320</option>
        <option value="416">416</option>
        <option value="480">480</option>
        <option value="544">544</option>
        <option value="640">640</option>
        <option value="736">736</option>
      </select>
    </div>
    <div class="hint" id="imgsz-hint" style="display:none">Fixed by the RKNN export. Re-export with --imgsz to change.</div>

    <div class="row">
      <label for="frame_interval">Send to browser every N frames</label>
      <input type="range" id="frame_interval" min="1" max="10" step="1">
      <span class="val" id="frame_interval-val"></span>
    </div>

    <div class="row">
      <label for="cpu_threads">CPU thread cap (0=auto)</label>
      <input type="range" id="cpu_threads" min="0" max="8" step="1">
      <span class="val" id="cpu_threads-val"></span>
    </div>

    <div class="row">
      <label for="jpeg_quality">Stream JPEG quality</label>
      <input type="range" id="jpeg_quality" min="20" max="95" step="5">
      <span class="val" id="jpeg_quality-val"></span>
    </div>

    <div class="row">
      <label for="scale">Chart scale (px/m)</label>
      <input type="range" id="scale" min="10" max="100" step="5">
      <span class="val" id="scale-val"></span>
    </div>

    <div class="row">
      <label for="target_hz">Robot loop rate (Hz)</label>
      <input type="number" id="target_hz" min="1" max="250" step="1">
    </div>

    <div class="row checkbox-row">
      <label><input type="checkbox" id="show_boxes"> Draw boxes on video</label>
    </div>
    <div class="row checkbox-row">
      <label><input type="checkbox" id="show_chart"> Show ground-plane chart</label>
    </div>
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
      <dt>System tuning</dt><dd id="stat-tuning" style="max-width:180px;font-size:11px">-</dd>
      <dt id="stat-error-label" style="display:none">Error</dt><dd id="stat-error" class="stutter-warn"></dd>
    </dl>
  </div>

  <div class="panel">
    <h2>Where the time goes (smoothed)</h2>
    <canvas id="timing-pie" width="220" height="220" style="display:block; margin:0 auto;"></canvas>
    <ul id="timing-legend" class="timing-legend"></ul>
  </div>
</div>

<script>
const sliderIds = ["confidence", "frame_interval", "cpu_threads", "jpeg_quality", "scale"];
const checkboxIds = ["show_boxes", "show_chart"];
const BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==";
let pending = null;
let streamingNow = true;

function debouncedPost(patch) {
  Object.assign(pending ??= {}, patch);
  clearTimeout(debouncedPost._t);
  debouncedPost._t = setTimeout(() => {
    fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pending),
    });
    pending = null;
  }, 150);
}

function wireSlider(id, isFloat) {
  const el = document.getElementById(id);
  const label = document.getElementById(id + "-val");
  el.addEventListener("input", () => {
    label.textContent = el.value;
    const value = isFloat ? parseFloat(el.value) : parseInt(el.value, 10);
    debouncedPost({ [id]: value });
  });
}

function wireCheckbox(id) {
  const el = document.getElementById(id);
  el.addEventListener("change", () => debouncedPost({ [id]: el.checked }));
}

function wireSelect(id, parse) {
  const el = document.getElementById(id);
  el.addEventListener("change", () => debouncedPost({ [id]: parse ? parseInt(el.value, 10) : el.value }));
}

function chartWanted() { return document.getElementById("show_chart").checked; }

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
    c.style.display = chartWanted() ? "block" : "none";
  } else {
    v.src = BLANK; c.src = BLANK;
    v.style.display = "none"; c.style.display = "none";
  }
}

async function loadInitialSettings() {
  const res = await fetch("/api/settings");
  const s = await res.json();
  document.getElementById("confidence").value = s.confidence;
  document.getElementById("confidence-val").textContent = s.confidence;
  document.getElementById("imgsz").value = s.imgsz;
  document.getElementById("imgsz").disabled = s.imgsz_locked;
  document.getElementById("imgsz-hint").style.display = s.imgsz_locked ? "block" : "none";
  document.getElementById("frame_interval").value = s.frame_interval;
  document.getElementById("frame_interval-val").textContent = s.frame_interval;
  document.getElementById("cpu_threads").value = s.cpu_threads;
  document.getElementById("cpu_threads-val").textContent = s.cpu_threads;
  document.getElementById("jpeg_quality").value = s.jpeg_quality;
  document.getElementById("jpeg_quality-val").textContent = s.jpeg_quality;
  document.getElementById("scale").value = s.scale;
  document.getElementById("scale-val").textContent = s.scale;
  document.getElementById("show_boxes").checked = s.show_boxes;
  document.getElementById("show_chart").checked = s.show_chart;
  document.getElementById("stream_mode").value = s.stream_mode;
  document.getElementById("target_hz").value = s.target_hz;
  if (streamingNow) document.getElementById("chart-stream").style.display = s.show_chart ? "block" : "none";
}

function robotText(r) {
  const mode = r.enabled ? (r.auto ? "ENABLED (auto)" : r.test ? "ENABLED (test)" : "ENABLED") : "disabled";
  return [mode + (r.fms ? " / FMS" : ""), r.enabled ? "warn" : "ok"];
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const s = await res.json();
    setStreams(s.streaming);

    const robotEl = document.getElementById("stat-robot");
    if (!s.robot.connected) { robotEl.textContent = "no link to roboRIO"; robotEl.className = "warn"; }
    else {
      const [text, cls] = robotText(s.robot);
      robotEl.textContent = text; robotEl.className = cls;
    }

    const hzEl = document.getElementById("stat-hz");
    hzEl.textContent = s.hz ? s.hz.toFixed(1) + " Hz (goal " + s.target_hz + ")" : "-";
    hzEl.className = s.hz && s.hz >= s.target_hz * 0.95 ? "ok" : "warn";
    document.getElementById("stat-ms").textContent = s.update_ms ? s.update_ms.toFixed(0) + " ms" : "-";
    document.getElementById("stat-late").textContent = s.late_frames;
    const stutterEl = document.getElementById("stat-stutters");
    stutterEl.textContent = s.stutters;
    stutterEl.className = s.stutters > 0 ? "stutter-warn" : "ok";
    document.getElementById("stat-detections").textContent = s.detections;
    const camEl = document.getElementById("stat-camera");
    camEl.textContent = s.camera_ok ? "OK " + s.frame_size + " @ " + s.camera_fps.toFixed(0) + " fps" : "NOT READING";
    camEl.className = s.camera_ok ? "ok" : "stutter-warn";
    document.getElementById("stat-viewers").textContent =
      "video: " + s.video_viewers + ", chart: " + s.chart_viewers;
    document.getElementById("stat-model").textContent = s.model_path + (s.rknn_mode ? " (RKNN)" : "");
    document.getElementById("stat-device").textContent = s.device;
    document.getElementById("stat-workers").textContent = s.workers || "-";
    document.getElementById("stat-tuning").textContent = s.tuning || "-";
    const hasErr = !!s.error;
    document.getElementById("stat-error-label").style.display = hasErr ? "" : "none";
    document.getElementById("stat-error").textContent = s.error;
  } catch (e) { /* dashboard keeps trying */ }
}

const TIMING_COLORS = {
  capture_ms: "#4fa8ff",
  inference_ms: "#ff6b6b",
  postprocess_ms: "#c084fc",
  render_ms: "#4fd6c4",
  publish_ms: "#6bff8f",
};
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
    ctx.fillStyle = "#666";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("waiting for data...", cx, cy);
    return;
  }

  let angle = -Math.PI / 2;
  for (const [key, ms] of stages) {
    if (ms <= 0) continue;
    const slice = (ms / total) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, angle, angle + slice);
    ctx.closePath();
    ctx.fillStyle = TIMING_COLORS[key] || "#555";
    ctx.fill();
    angle += slice;
  }
}

function renderTimingLegend(stages, total) {
  const list = document.getElementById("timing-legend");
  list.innerHTML = "";
  for (const [key, ms] of stages) {
    const pct = total > 0 ? ((ms / total) * 100).toFixed(0) : "0";
    const li = document.createElement("li");
    li.innerHTML =
      '<span><span class="swatch" style="background:' + (TIMING_COLORS[key] || "#555") + '"></span>' +
      (TIMING_LABELS[key] || key) + "</span><span>" + ms.toFixed(1) + " ms (" + pct + "%)</span>";
    list.appendChild(li);
  }
}

async function pollTiming() {
  try {
    const res = await fetch("/api/timing");
    const t = await res.json();
    const stageKeys = ["capture_ms", "inference_ms", "postprocess_ms", "render_ms", "publish_ms"];
    const stages = stageKeys.map((k) => [k, t[k] || 0]);
    drawTimingPie(stages, t.total_ms);
    renderTimingLegend(stages, t.total_ms);
    document.getElementById("stat-latency").textContent = t.latency_ms ? t.latency_ms.toFixed(1) + " ms" : "-";
  } catch (e) { /* dashboard keeps trying */ }
}

sliderIds.forEach((id) => wireSlider(id, id === "confidence"));
checkboxIds.forEach(wireCheckbox);
wireSelect("imgsz", true);
wireSelect("stream_mode", false);
document.getElementById("target_hz").addEventListener("change", (e) => {
  const v = parseInt(e.target.value, 10);
  if (v > 0) debouncedPost({ target_hz: v });
});
document.getElementById("show_chart").addEventListener("change", (e) => {
  document.getElementById("chart-stream").style.display = (e.target.checked && streamingNow) ? "block" : "none";
});

loadInitialSettings();
pollStatus();
pollTiming();
setInterval(pollStatus, 1000);
setInterval(pollTiming, 1000);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Testeye vision pipeline + web dashboard. "
                                     "With no arguments it configures itself for the machine it runs on.")
    parser.add_argument("--model", default=None,
                        help=".pt file or *_rknn_model folder. Default: ./best_rknn_model on a Rockchip "
                             "board (if present), otherwise ./best.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default=None, help="cuda:0, mps, or cpu. Ignored for RKNN models.")
    parser.add_argument("--v4l2", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the V4L2 camera backend. Default: on for Linux.")
    parser.add_argument("--mjpg", action=argparse.BooleanOptionalAction, default=True,
                        help="Request MJPG from the camera (needed for 60 fps over USB). Default: on.")
    parser.add_argument("--width", type=int, default=0,
                        help="Capture width. Default 0 = camera default; keep it equal to your calibration size.")
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--fps", type=int, default=60, help="Requested camera frame rate (0 = don't ask).")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel inference workers. 0 = auto (3 on RK3588 / one per NPU core, else 1).")
    parser.add_argument("--no-tune", action="store_true", help="Skip priority / governor / core-pinning tweaks.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address; 0.0.0.0 exposes it on the robot's LAN/switch.")
    parser.add_argument("--port", type=int, default=5801,
                        help="Dashboard port. FRC field firewalls only pass TCP 1180-1190 and 5800-5810.")
    parser.add_argument(
        "--stream-fps-cap", type=int, default=20,
        help="Max frames/sec sent to the browser. Independent of the actual detection rate.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    settings = Settings()
    status = Status()
    bus = FrameBus()
    timing = Timing()
    stop_event = threading.Event()

    status.tuning = "disabled (--no-tune)" if args.no_tune else tune_system()
    print(f"[tune] {status.tuning}")
    if IS_ROCKCHIP:
        settings.update({"cpu_threads": 2})  # leave cores for the camera / workers instead of OpenCV fighting them

    pipeline = Pipeline(args, settings, status, bus, timing, stop_event)
    worker = threading.Thread(target=pipeline.run, name="pipeline", daemon=True)
    worker.start()

    app = create_app(settings, status, bus, timing, pipeline)
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        stop_event.set()
        worker.join(timeout=3.0)


if __name__ == "__main__":
    main()
