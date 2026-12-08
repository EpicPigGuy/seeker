"""
Web dashboard for the Testeye vision pipeline.

Start this on the robot (over SSH), then open a browser from any device on
the same network/switch as the robot to view the live camera feed with
detection boxes, the top-down ground-plane chart, and a control panel for
runtime-adjustable variables:

    ssh robot
    python webgui.py --model best.pt --camera 0 --port 8080

Then, from a laptop/phone on the robot's switch:

    http://<robot-ip>:8080

Everything in the "Settings" panel (confidence, inference resolution, chart
scale, thread cap, JPEG quality, browser frame interval) applies live,
frame-to-frame, with no restart. Model path / device / RKNN mode are fixed
for the process lifetime (change them with --model / --device on the
command line and restart) since swapping those safely mid-stream isn't
worth the complexity here.

The "Where the time goes" pie chart breaks each frame down into camera
capture, YOLO inference, homography/box math, dashboard drawing+encoding,
and NetworkTables publish time (smoothed, via /api/timing) -- useful for
spotting *why* things got slower without guessing.

Requires: pip install flask opencv-python numpy ultralytics
"""
from __future__ import annotations

import argparse
import threading
import time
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

try:
    import torch
except ImportError:
    torch = None


# ---------------------------------------------------------------------------
# Shared, thread-safe state. The inference thread reads Settings every frame
# and writes Status every frame; the Flask request threads write Settings
# (from the web form) and read Status (for the on-page readout).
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
            }

    def update(self, patch: dict) -> None:
        new_threads = None
        with self._lock:
            if "confidence" in patch:
                self.confidence = max(0.01, min(0.99, float(patch["confidence"])))
            if "imgsz" in patch:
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
        # setNumThreads is a global OpenCV call; do it outside the lock.
        if new_threads is not None:
            cv2.setNumThreads(new_threads if new_threads > 0 else -1)


@dataclass
class Status:
    """Read-only info about the running pipeline, for the dashboard readout."""
    hz: float = 0.0
    update_ms: float = 0.0
    stutters: int = 0
    detections: int = 0
    model_path: str = ""
    rknn_mode: bool = False
    device: str = ""
    camera_ok: bool = True

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "hz": round(self.hz, 2),
                "update_ms": round(self.update_ms, 1),
                "stutters": self.stutters,
                "detections": self.detections,
                "model_path": self.model_path,
                "rknn_mode": self.rknn_mode,
                "device": self.device,
                "camera_ok": self.camera_ok,
            }


@dataclass
class Timing:
    """EMA-smoothed per-stage frame timing, in milliseconds, for the 'where is
    the time going' pie chart. Smoothed (rather than raw last-frame values) so
    the chart doesn't flicker wildly frame to frame; a real regression still
    shows up within a second or two.
    """
    capture_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    render_ms: float = 0.0
    publish_ms: float = 0.0
    other_ms: float = 0.0
    total_ms: float = 0.0

    _alpha: float = 0.15
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _ema(self, previous: float, new: float) -> float:
        return new if previous <= 0.0 else (self._alpha * new + (1 - self._alpha) * previous)

    def record(self, capture: float, inference: float, postprocess: float,
               render: float, publish: float, total: float) -> None:
        # "other" catches settings reads, status bookkeeping, camera driver waits
        # not otherwise measured, and the frame_interval/viewer-check overhead
        # itself -- whatever's left of the loop that isn't one of the named stages.
        other = max(0.0, total - (capture + inference + postprocess + render + publish))
        with self._lock:
            self.capture_ms = self._ema(self.capture_ms, capture)
            self.inference_ms = self._ema(self.inference_ms, inference)
            self.postprocess_ms = self._ema(self.postprocess_ms, postprocess)
            self.render_ms = self._ema(self.render_ms, render)
            self.publish_ms = self._ema(self.publish_ms, publish)
            self.other_ms = self._ema(self.other_ms, other)
            self.total_ms = self._ema(self.total_ms, total)

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "capture_ms": round(self.capture_ms, 2),
                "inference_ms": round(self.inference_ms, 2),
                "postprocess_ms": round(self.postprocess_ms, 2),
                "render_ms": round(self.render_ms, 2),
                "publish_ms": round(self.publish_ms, 2),
                "other_ms": round(self.other_ms, 2),
                "total_ms": round(self.total_ms, 2),
            }


class FrameBus:
    """Holds the latest encoded JPEG for each stream, and tracks how many
    browser clients are currently pulling each stream. The inference loop
    checks video_active()/chart_active() before doing any drawing or JPEG
    encoding, so a closed dashboard costs zero extra CPU -- detection and
    NetworkTables publishing run at full speed either way.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._video_jpeg: bytes | None = None
        self._chart_jpeg: bytes | None = None
        self._video_viewers = 0
        self._chart_viewers = 0

    def publish_video(self, jpeg_bytes: bytes) -> None:
        with self._lock:
            self._video_jpeg = jpeg_bytes

    def publish_chart(self, jpeg_bytes: bytes) -> None:
        with self._lock:
            self._chart_jpeg = jpeg_bytes

    def get_video(self) -> bytes | None:
        with self._lock:
            return self._video_jpeg

    def get_chart(self) -> bytes | None:
        with self._lock:
            return self._chart_jpeg

    def enter_video(self) -> None:
        with self._lock:
            self._video_viewers += 1

    def exit_video(self) -> None:
        with self._lock:
            self._video_viewers = max(0, self._video_viewers - 1)
            if self._video_viewers == 0:
                self._video_jpeg = None  # drop stale frame so a re-connect doesn't show old data

    def enter_chart(self) -> None:
        with self._lock:
            self._chart_viewers += 1

    def exit_chart(self) -> None:
        with self._lock:
            self._chart_viewers = max(0, self._chart_viewers - 1)
            if self._chart_viewers == 0:
                self._chart_jpeg = None

    def video_active(self) -> bool:
        with self._lock:
            return self._video_viewers > 0

    def chart_active(self) -> bool:
        with self._lock:
            return self._chart_viewers > 0

    def viewer_counts(self) -> tuple[int, int]:
        with self._lock:
            return self._video_viewers, self._chart_viewers


# ---------------------------------------------------------------------------
# Inference loop (background thread)
# ---------------------------------------------------------------------------

def is_rknn_model(model_path: Path) -> bool:
    """RKNN exports are a directory ending in '_rknn_model', not a .pt file."""
    return model_path.is_dir() and model_path.name.endswith("_rknn_model")


class CameraReader:
    """Reads frames on their own thread and always hands out the newest one.

    Without this, capture and inference run serially in one thread: while the
    model is busy on frame N, the camera thread is idle, and while the camera
    driver is busy fetching frame N+1, the CPU/GPU sits idle waiting for it.
    cv2's blocking read() and torch's inference calls both release the GIL
    during their real work, so running them on separate threads gives genuine
    overlap, not just apparent concurrency -- steady-state loop time becomes
    roughly max(capture_time, inference_time) instead of their sum.

    A side effect worth knowing about: if inference is slower than capture,
    older frames are simply dropped rather than queued, so the loop always
    processes the freshest frame available instead of working through a
    backlog and falling further and further behind real time.
    """

    def __init__(self, camera_index: int, backend: int):
        self._cap = cv2.VideoCapture(camera_index, backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {camera_index}.")
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ok = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            with self._lock:
                self._ok = ok
                self._frame = frame if ok else None
            if not ok:
                time.sleep(0.02)

    def read(self):
        """Returns (ok, frame). frame is copied out under the lock so the
        capture thread is free to overwrite its buffer immediately -- the
        copy costs well under a millisecond for typical frame sizes, far
        less than the serialization it replaces.
        """
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ok, self._frame.copy()

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()


def make_chart_template(width=400, height=600, scale=40.0):
    """Static rings/labels background for the top-down chart. Rebuilt only
    when the scale setting actually changes (see inference_loop).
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


def inference_loop(args, settings: Settings, status: Status, bus: FrameBus,
                    timing: Timing, stop_event: threading.Event):
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {model_path}. Put best.pt beside webgui.py "
            "or pass --model /path/to/model.pt (or a *_rknn_model folder)."
        )

    rknn_mode = is_rknn_model(model_path)
    model = YOLO(str(model_path))
    if rknn_mode:
        device = None  # RKNN runtime manages the NPU itself
    else:
        if args.device:
            device = args.device
        elif torch is not None and torch.cuda.is_available():
            device = "cuda:0"
        elif torch is not None and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        model.to(device)
    names = model.names

    status.model_path = str(model_path)
    status.rknn_mode = rknn_mode
    status.device = device or "npu (rknn)"

    capture_backend = cv2.CAP_V4L2 if args.v4l2 else cv2.CAP_ANY
    cam = CameraReader(args.camera, capture_backend)

    chart_template = None
    cached_scale = None
    frame_counter = 0

    try:
        while not stop_event.is_set():
            loop_start = time.perf_counter()

            t0 = time.perf_counter()
            ok, frame = cam.read()
            capture_ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                status.camera_ok = False
                time.sleep(0.02)
                continue
            status.camera_ok = True

            current = settings.as_dict()
            frame_counter += 1

            # Detection always runs on every camera frame -- NetworkTables/robotApi
            # get every frame regardless of dashboard settings. frame_interval only
            # controls how often a rendered frame is pushed to the browser.
            send_to_browser = (frame_counter % current["frame_interval"] == 0)

            # Only build/draw what a connected browser will actually see this frame.
            video_wanted = bus.video_active() and send_to_browser
            chart_wanted = current["show_chart"] and bus.chart_active() and send_to_browser

            if chart_wanted:
                if chart_template is None or cached_scale != current["scale"]:
                    chart_template = make_chart_template(scale=current["scale"])
                    cached_scale = current["scale"]
                chart = chart_template.copy()
            else:
                chart = None
            chart_h, chart_w = (chart.shape[:2] if chart is not None else (0, 0))

            predict_kwargs = {"conf": current["confidence"], "imgsz": current["imgsz"], "verbose": False}
            if not rknn_mode:
                predict_kwargs["device"] = device
                if args.quantize is not None:
                    predict_kwargs["quantize"] = args.quantize

            t0 = time.perf_counter()
            result = model(frame, **predict_kwargs)[0]
            inference_ms = (time.perf_counter() - t0) * 1000.0

            # --- Build pass: always runs, produces the data NetworkTables/robotApi need ---
            t0 = time.perf_counter()
            current_positions = []
            api_results = []
            detections = []  # (x1, y1, x2, y2, confidence, class_id, real_x, real_y), for the draw pass below
            boxes = result.boxes
            if len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clses = boxes.cls.cpu().numpy().astype(int)
                ground_points = homography.applyHomographyBatch(xyxy)

                for (x1, y1, x2, y2), confidence, class_id, (real_x, real_y) in zip(
                    xyxy, confs, clses, ground_points
                ):
                    class_name = names[class_id]
                    real_x, real_y = float(real_x), float(real_y)

                    current_positions.append({
                        "id": int(class_id), "name": class_name,
                        "confidence": float(confidence), "x": real_x, "y": real_y,
                    })
                    api_results.append({
                        "label": class_name, "confidence": float(confidence),
                        "corners": [
                            [float(x1), float(y1)], [float(x2), float(y1)],
                            [float(x2), float(y2)], [float(x1), float(y2)],
                        ],
                    })
                    detections.append((x1, y1, x2, y2, confidence, class_name, real_x, real_y))
            postprocess_ms = (time.perf_counter() - t0) * 1000.0

            # --- Draw + encode pass: only runs when a browser is actually watching ---
            t0 = time.perf_counter()
            if video_wanted or chart_wanted:
                for (x1, y1, x2, y2, confidence, class_name, real_x, real_y) in detections:
                    if video_wanted and current["show_boxes"]:
                        xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
                        cv2.rectangle(frame, (xi1, yi1), (xi2, yi2), (0, 255, 0), 2)
                        label = f"{class_name} ({confidence:.2f}) x:{real_x:.2f} y:{real_y:.2f}m"
                        text_y = max(18, yi1 - 8)
                        cv2.putText(frame, label, (xi1, text_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

                    if chart_wanted:
                        gx = int(chart_w // 2 + real_x * current["scale"])
                        gy = int(chart_h - real_y * current["scale"])
                        if 0 <= gx < chart_w and 0 <= gy < chart_h:
                            cv2.circle(chart, (gx, gy), 6, (0, 255, 0), -1)
                            cv2.putText(chart, f"H {class_name}", (gx + 8, gy - 6),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

                if video_wanted:
                    cv2.putText(
                        frame, f"Update: {status.hz:.1f} Hz" if status.hz else "Update: -- Hz",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    )
                    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), current["jpeg_quality"]]
                    ok_enc, jpeg = cv2.imencode(".jpg", frame, encode_params)
                    if ok_enc:
                        bus.publish_video(jpeg.tobytes())

                if chart_wanted:
                    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), current["jpeg_quality"]]
                    ok_enc_c, jpeg_c = cv2.imencode(".jpg", chart, encode_params)
                    if ok_enc_c:
                        bus.publish_chart(jpeg_c.tobytes())
            render_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            elapsed = camera_time.updatePositions(current_positions)
            if robotApi is not None and hasattr(robotApi, "update"):
                robotApi.update(api_results, current_positions)
            publish_ms = (time.perf_counter() - t0) * 1000.0

            with status._lock:
                if elapsed > 0:
                    status.hz = 1.0 / elapsed
                    status.update_ms = elapsed * 1000.0
                    if elapsed >= 0.3:
                        status.stutters += 1
                status.detections = len(current_positions)

            total_ms = (time.perf_counter() - loop_start) * 1000.0
            timing.record(capture_ms, inference_ms, postprocess_ms, render_ms, publish_ms, total_ms)
    finally:
        camera_time.printTimeSummary()
        cam.release()


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

def mjpeg_generator(getter, fps_cap: int, on_enter, on_exit):
    on_enter()
    period = (1.0 / fps_cap) if fps_cap > 0 else 0.0
    try:
        while True:
            frame = getter()
            if frame is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            time.sleep(period)
    finally:
        # Runs when the browser tab closes or navigates away (Flask/Werkzeug
        # closes the generator on client disconnect), so the inference loop
        # sees video_active()/chart_active() go back to False immediately.
        on_exit()


def create_app(settings: Settings, status: Status, bus: FrameBus, timing: Timing, stream_fps_cap: int) -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index():
        return INDEX_HTML

    @app.route("/stream/video")
    def stream_video():
        return Response(
            mjpeg_generator(bus.get_video, stream_fps_cap, bus.enter_video, bus.exit_video),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/stream/chart")
    def stream_chart():
        return Response(
            mjpeg_generator(bus.get_chart, stream_fps_cap, bus.enter_chart, bus.exit_chart),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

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
  .panel { flex: 1; min-width: 260px; background: #1b1b1b; border-radius: 8px; padding: 14px 16px; }
  .panel h2 { font-size: 14px; text-transform: uppercase; color: #999; margin: 0 0 10px; }
  .row { display: flex; justify-content: space-between; align-items: center; margin: 10px 0; gap: 10px; }
  .row label { font-size: 13px; flex: 1; }
  .row input[type=range] { flex: 2; }
  .row .val { width: 48px; text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; }
  .row select { flex: 2; background: #222; color: #eee; border: 1px solid #444; border-radius: 4px; padding: 4px; }
  .checkbox-row label { display: flex; align-items: center; gap: 8px; font-size: 13px; }
  .status dl { display: grid; grid-template-columns: 1fr auto; gap: 4px 8px; margin: 0; font-size: 13px; }
  .status dt { color: #999; }
  .status dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
  .stutter-warn { color: #ff6b6b; }
  .ok { color: #6bff8f; }
  .timing-legend { list-style: none; margin: 12px 0 0; padding: 0; font-size: 12px; }
  .timing-legend li { display: flex; justify-content: space-between; padding: 3px 0; }
  .timing-legend .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
</style>
</head>
<body>
<h1>Testeye Vision Dashboard</h1>
<div class="layout">
  <div class="streams">
    <img id="video-stream" src="/stream/video" alt="camera stream">
    <img id="chart-stream" src="/stream/chart" alt="ground-plane chart">
  </div>

  <div class="panel">
    <h2>Settings</h2>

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
      <dt>Update rate</dt><dd id="stat-hz">-</dd>
      <dt>Update interval</dt><dd id="stat-ms">-</dd>
      <dt>Stutters (&ge;0.3s)</dt><dd id="stat-stutters">-</dd>
      <dt>Detections (last frame)</dt><dd id="stat-detections">-</dd>
      <dt>Camera</dt><dd id="stat-camera">-</dd>
      <dt>Dashboard viewers</dt><dd id="stat-viewers">-</dd>
      <dt>Model</dt><dd id="stat-model">-</dd>
      <dt>Device / backend</dt><dd id="stat-device">-</dd>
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
let pending = null;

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

function wireSelect(id) {
  const el = document.getElementById(id);
  el.addEventListener("change", () => debouncedPost({ [id]: parseInt(el.value, 10) }));
}

async function loadInitialSettings() {
  const res = await fetch("/api/settings");
  const s = await res.json();
  document.getElementById("confidence").value = s.confidence;
  document.getElementById("confidence-val").textContent = s.confidence;
  document.getElementById("imgsz").value = s.imgsz;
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
  document.getElementById("chart-stream").style.display = s.show_chart ? "block" : "none";
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const s = await res.json();
    document.getElementById("stat-hz").textContent = s.hz ? s.hz.toFixed(2) + " Hz" : "-";
    document.getElementById("stat-ms").textContent = s.update_ms ? s.update_ms.toFixed(0) + " ms" : "-";
    const stutterEl = document.getElementById("stat-stutters");
    stutterEl.textContent = s.stutters;
    stutterEl.className = s.stutters > 0 ? "stutter-warn" : "ok";
    document.getElementById("stat-detections").textContent = s.detections;
    const camEl = document.getElementById("stat-camera");
    camEl.textContent = s.camera_ok ? "OK" : "NOT READING";
    camEl.className = s.camera_ok ? "ok" : "stutter-warn";
    document.getElementById("stat-viewers").textContent =
      "video: " + s.video_viewers + ", chart: " + s.chart_viewers;
    document.getElementById("stat-model").textContent = s.model_path + (s.rknn_mode ? " (RKNN)" : "");
    document.getElementById("stat-device").textContent = s.device;
  } catch (e) { /* dashboard keeps trying */ }
}

const TIMING_COLORS = {
  capture_ms: "#4fa8ff",
  inference_ms: "#ff6b6b",
  postprocess_ms: "#c084fc",
  render_ms: "#4fd6c4",
  publish_ms: "#6bff8f",
  other_ms: "#888888",
};
const TIMING_LABELS = {
  capture_ms: "Camera capture",
  inference_ms: "YOLO inference",
  postprocess_ms: "Homography / box math",
  render_ms: "Dashboard draw + encode",
  publish_ms: "NetworkTables publish",
  other_ms: "Other / overhead",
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
    const stageKeys = ["capture_ms", "inference_ms", "postprocess_ms", "render_ms", "publish_ms", "other_ms"];
    const stages = stageKeys.map((k) => [k, t[k] || 0]);
    drawTimingPie(stages, t.total_ms);
    renderTimingLegend(stages, t.total_ms);
  } catch (e) { /* dashboard keeps trying */ }
}

sliderIds.forEach((id) => wireSlider(id, id === "confidence"));
checkboxIds.forEach(wireCheckbox);
wireSelect("imgsz");
document.getElementById("show_chart").addEventListener("change", (e) => {
  document.getElementById("chart-stream").style.display = e.target.checked ? "block" : "none";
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best.pt", help=".pt file or a *_rknn_model folder")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default=None, help="cuda:0, mps, or cpu. Ignored for RKNN models.")
    parser.add_argument(
        "--quantize", type=int, default=None, choices=[8, 16],
        help="16 for FP16 inference (CUDA only), 8 for INT8. Ignored for RKNN models "
             "(precision is fixed at export time). Omit for full precision.",
    )
    parser.add_argument("--v4l2", action="store_true", help="Open the camera via the V4L2 backend (Linux/Orange Pi).")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address; 0.0.0.0 exposes it on the robot's LAN/switch.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--stream-fps-cap", type=int, default=20,
        help="Max frames/sec sent to the browser. Independent of the actual inference "
             "rate -- keeps bandwidth down on the robot's network without slowing detection.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    settings = Settings()
    status = Status()
    bus = FrameBus()
    timing = Timing()
    stop_event = threading.Event()

    worker = threading.Thread(
        target=inference_loop, args=(args, settings, status, bus, timing, stop_event), daemon=True
    )
    worker.start()

    app = create_app(settings, status, bus, timing, args.stream_fps_cap)
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        stop_event.set()
        worker.join(timeout=2.0)


if __name__ == "__main__":
    main()