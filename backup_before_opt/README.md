# Testeye Vision Project

## What it does

1. Loads four camera calibration points from `calibrate.json`.
2. Maps them to the four real-world ground-plane points in `calibrate_distances.json`.
3. Computes a perspective homography.
4. Runs YOLO on each camera frame.
5. Uses the bottom-center of each bounding box as the object's ground contact point.
6. Converts that point to ground-plane `(x, y)` coordinates in meters.
7. Publishes detections to NetworkTables table `Testeye` when `ntcore` is installed and a server is reachable.

## Install

```bash
pip install opencv-python numpy ultralytics
pip install robotpy-ntcore
```

For deployment on a Rockchip board (Orange Pi 5 family), see [Deploying to Orange Pi](#deploying-to-orange-pi-rknn--rockchip-only) below — the RKNN export step has its own toolchain and must run on an x86 Linux machine, not on the board.

## Run

Put `best.pt` beside `camera.py`, then:

```bash
python camera.py
```

Useful options:

```bash
python camera.py --model best.pt --camera 0 --confidence 0.35
python camera.py --no-video
python camera.py --no-chart
python camera.py --imgsz 480                # lower inference resolution
python camera.py --device cuda:0             # force a specific torch device
python camera.py --quantize 16               # FP16 inference (CUDA only)
```

On an Orange Pi (or other small ARM board):

```bash
python camera.py --model best_rknn_model --v4l2 --cpu-threads 3 --no-video --no-chart
```

- `--v4l2` opens the camera via the V4L2 backend explicitly — usually lower latency than the auto-picked backend on Linux.
- `--cpu-threads N` caps OpenCV's thread pool so it doesn't compete with the NPU driver and camera threads on a small core count; try 2-3 on a 4-8 core board.
- `--model` pointed at a `..._rknn_model` folder is auto-detected — `device`/`quantize` are ignored in that mode since the RKNN runtime manages precision and hardware placement itself.

## Deploying to Orange Pi (RKNN, Rockchip only)

RKNN export must run on an **x86 Linux machine** — the toolchain does not run on the board itself. One-time step, on your PC:

```bash
pip install ultralytics
python export_rknn.py --model best.pt --target rk3588
# -> creates ./best_rknn_model/
```

For INT8 (smaller and faster, needs a calibration set):

```bash
python export_rknn.py --model best.pt --target rk3588 --quantize 8 --data data.yaml
```

Copy the resulting `best_rknn_model/` folder to the Orange Pi (`scp`, USB, etc.), alongside `webgui.py`/`camera.py`, `homography.py`, `camera_time.py`, `robotApi.py`, and your `calibrate*.json` files.

**On the Pi**, install the on-device RKNN runtime — this is separate from the export tool and only needed on the board itself:

```bash
pip install rknn-toolkit-lite2   # ARM64 runtime wheel; must match the toolkit version used for export
pip install opencv-python numpy ultralytics flask
```

`rknn-toolkit-lite2` is distributed as a wheel from Rockchip's `rknn-toolkit2` GitHub repo (under `rknn-toolkit-lite2/packages/`) — grab the one matching both your Python version and the toolkit version you exported with. A version mismatch between this, the export tool, and the board's driver (`librknnrt.so`) is the most common cause of "Invalid RKNN model version" errors; if you hit one, replace `/usr/lib/librknnrt.so` on the Pi with the official file matching your toolkit version.

Then run `camera.py --model best_rknn_model` or `webgui.py --model best_rknn_model` as shown above.

`--target` options: `rk3588` (Orange Pi 5, 5 Plus, 5B, CM5), `rk3566`/`rk3568` (older/smaller boards like Zero 3), and other Rockchip variants — see `export_rknn.py --help`.

## Web Dashboard

`webgui.py` runs the same detection pipeline as `camera.py` but serves it as a browser dashboard instead of local OpenCV windows — useful when the robot is headless and you only have SSH access to it. SSH is just how you *start* it; you view and adjust everything from a browser on any device connected to the robot's switch/network.

Start it on the robot:

```bash
pip install flask opencv-python numpy ultralytics
python webgui.py --model best.pt --camera 0 --port 8080
```

Then, from a laptop or phone on the same network as the robot:

```
http://<robot-ip>:8080
```

The page shows:

- **Live camera stream** with detection boxes drawn
- **Top-down ground-plane chart** (homography output), toggleable
- **Live status**: update rate, update interval, stutter count, detections in the last frame, camera health, model path, and device/backend
- **"Where the time goes" pie chart**: a smoothed per-frame breakdown of camera capture, YOLO inference, homography/box math, dashboard drawing + JPEG encoding, and NetworkTables publish time. Useful for actually diagnosing a slowdown instead of guessing — e.g. a big inference slice means the model/hardware is the bottleneck, a big "dashboard draw + encode" slice means the browser view itself is costing you (see the "closing the dashboard costs nothing" note below), and a growing "other" slice usually points to camera driver stalls or OS-level contention.

Adjustable at runtime, no restart needed:

| Setting | What it does |
| --- | --- |
| Confidence threshold | Minimum detection confidence to keep a box |
| Inference size (imgsz) | Lower = faster, less accurate on small/far objects |
| Frame interval | Send 1 of every N *processed* frames to the browser — reduces streaming bandwidth/encode overhead without changing detection rate. Detection and NetworkTables/robotApi still run on every camera frame regardless of this setting. |
| CPU thread cap | Caps OpenCV's thread pool; useful on small ARM boards competing with an NPU driver |
| Stream JPEG quality | Trades dashboard video clarity for network bandwidth |
| Chart scale | Pixels-per-meter on the ground-plane chart |
| Draw boxes / Show chart | Toggle each overlay independently |

Model path, `--device`, and RKNN mode are set at startup via command-line flags (same as `camera.py`) and require a restart to change — swapping the loaded model live wasn't worth the added complexity here.

**Closing the dashboard costs nothing.** Detection and NetworkTables/robotApi publishing always run at full speed, whether or not a browser is connected. Drawing boxes/chart points and JPEG-encoding the streams only happens while at least one browser tab is actually pulling `/stream/video` or `/stream/chart` — the moment you close the tab, that work stops on the very next frame. The "Dashboard viewers" line on the page shows the live count so you can confirm this yourself.

Useful flags:

```bash
python webgui.py --model best_rknn_model --v4l2 --port 8080   # Orange Pi / RKNN
python webgui.py --host 127.0.0.1 --port 8080                  # local-only, e.g. behind an SSH tunnel
python webgui.py --stream-fps-cap 10                            # lower dashboard bandwidth on a slow link
```



## NetworkTables outputs

Implemented in `robotApi.py`, imported and called by both `camera.py` and `webgui.py` as `robotApi.update(api_results, current_positions)` once per processed frame. If `ntcore` isn't installed or `TESTEYE_NT_SERVER` isn't set, publishing is silently disabled and the rest of the pipeline keeps running normally.

To test the NetworkTables connection on its own, without the camera or a model:

```bash
TESTEYE_NT_SERVER=10.0.0.2 python robotApi.py
```

This publishes one fake detection per second so you can confirm the server sees `Testeye/TargetData` updating before wiring up the full pipeline.

### `Testeye/TargetData`

JSON array. Each target contains:

- `id`
- `label`
- `confidence`
- `h_x`, `h_y` — homography ground coordinates (meters)

NetworkTables can be configured with:

```text
TESTEYE_NT_SERVER=10.0.0.2
TESTEYE_NT_PORT=5810
```

Example `Testeye/TargetData` payload:

```json
[
  {
    "id": 0,
    "label": "target",
    "confidence": 0.91,
    "h_x": 0.42,
    "h_y": 2.15
  }
]
```