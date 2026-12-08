# Testeye Vision

Testeye is the robot's object-finding camera. A USB camera on an Orange Pi watches the floor, a YOLO model finds objects in each picture, and each object's position on the floor (in meters) is sent to the roboRIO over NetworkTables. A web dashboard on the Pi lets you watch the camera, change settings and calibrate, all from a browser.

```
 USB camera ──► Orange Pi: webgui.py ───────────────────────────────► roboRIO (Java)
                 │ 1. grab newest frame                                TesteyeSubsystem.java
                 │ 2. YOLO finds objects (NPU)       NetworkTables      reads Testeye/Frame
                 │ 3. box bottom-center → floor X,Y ───────────────►
                 │ 4. publish every frame
                 └─► web dashboard  http://<pi-ip>:5801  (video, chart, settings, calibration)
```

**Contents**

0. [Deploying the easy way (two scripts)](#0-deploying-the-easy-way-two-scripts)
1. [Files in this folder](#1-files-in-this-folder)
2. [What you need](#2-what-you-need)
3. [Quick start on your PC](#3-quick-start-on-your-pc)
4. [Setting up the Orange Pi](#4-setting-up-the-orange-pi)
5. [Exporting the model for the Pi (RKNN)](#5-exporting-the-model-for-the-pi-rknn)
6. [Starting automatically at boot](#6-starting-automatically-at-boot)
7. [The dashboard](#7-the-dashboard)
8. [Calibration](#8-calibration)
9. [Making it fast](#9-making-it-fast)
10. [NetworkTables: what the robot receives](#10-networktables-what-the-robot-receives)
11. [Before every match](#11-before-every-match)
12. [Troubleshooting](#12-troubleshooting)
13. [Testing without a robot or camera](#13-testing-without-a-robot-or-camera)
14. [Reference: command-line flags](#14-reference-command-line-flags)
15. [Reference: saved settings](#15-reference-saved-settings)
16. [Reference: files the program writes](#16-reference-files-the-program-writes)
17. [How it works inside](#17-how-it-works-inside)

---

## 0. Deploying the easy way (two scripts)

Two scripts do the whole deployment. Sections 4–6 describe the same steps by hand, if a script ever fails.

**Step 1 — on a Windows PC: convert the model**

1. Put all the project files in one folder: `webgui.py`, `best.pt`, `prepare_rknn.ps1`, `setup_orangepi.sh`, and the rest.
2. Right-click `prepare_rknn.ps1` → **Run with PowerShell**. Or, in PowerShell in that folder: `powershell -ExecutionPolicy Bypass -File .\prepare_rknn.ps1`
3. If WSL (Linux on Windows) isn't installed, the script offers to install it. That needs admin rights and a restart. Afterwards, open "Ubuntu" from the Start menu once to create a user, then run the script again.
4. The first run takes 10–20 minutes (it downloads about 2 GB inside WSL). Later runs take 1–3 minutes.

The script creates `best_rknn_model\` (the NPU model) and `pi_runtime\` (the matching Orange Pi runtime files and a `versions.env` that records exactly what was built). Options:

```powershell
.\prepare_rknn.ps1 -ImageSize 480                                      # faster model
.\prepare_rknn.ps1 -Int8 -DataYaml C:\datasets\robot\data.yaml          # INT8 (smaller, faster)
.\prepare_rknn.ps1 -Model other.pt -Target rk3588                       # other model / chip
```

**Step 2 — copy the whole folder to the Orange Pi**

Use a USB stick, or from the PC: `scp -r "C:\path\to\folder" orangepi@<pi-ip>:~/testeye_install`

**Step 3 — on the Orange Pi: install**

Plug the Pi into a network **with internet** (a home or school router, not the robot radio), then:

```bash
cd ~/testeye_install
sudo bash setup_orangepi.sh
```

The team number is built in as **2767** (roboRIO at `10.27.67.2`), so the only question is whether to add the fixed robot-network address `10.27.67.11`. Then it:

- installs the system packages, Python 3.11 and every Python package, at the same versions the model was built with
- installs the matching NPU runtime library (`/usr/lib/librknnrt.so`; the old one is backed up)
- tests the model on the NPU
- installs the program to **`/opt/testeye`** and sets it to start at every boot
- starts the program and prints a checklist: camera, model, update rate, calibration, robot link

It takes 5–15 minutes the first time.

Use a Pi dedicated to Testeye; Walleye runs on its own Pis (see *Running alongside Walleye* in section 10).

**Updating later:** copy the new folder to the Pi and run `sudo bash setup_orangepi.sh` again. The Pi's own dashboard settings and calibration in `/opt/testeye` are **never overwritten** by an update. The previous code is backed up in `/opt/testeye/backups/` (the last 5 updates are kept).

**On the Pi afterwards**, the `testeye` command:

| Command | Does |
|---|---|
| `testeye` / `testeye status` | Is it running? Plus the dashboard address |
| `testeye logs` | Live log (Ctrl+C to stop watching) |
| `testeye restart` / `stop` / `start` | Control the program |
| `testeye disable` / `enable` | Turn auto-start at boot off / on |
| `testeye url` | Every address the dashboard can be reached at |

The installer's own log is `/var/log/testeye-setup.log`. No questions at all: `sudo bash setup_orangepi.sh --yes`. (For a different team: `--team <number>`.)

---

## 1. Files in this folder

| File | What it is |
|---|---|
| `webgui.py` | **The program.** Camera, detection, NetworkTables publishing and the web dashboard. |
| `camera.py` | Starts `webgui.py` (kept so old commands still work). |
| `homography.py` | Turns camera pixels into floor meters; loads and saves calibration. |
| `robotApi.py` | NetworkTables connection: publishes detections, reads robot enabled/disabled. Run it on its own to test the link. |
| `camera_time.py` | Update-rate and stutter counting. |
| `settings.py` | Default team number (**2767**) / NetworkTables address (environment variables override it). |
| `export_rknn.py` | Converts `best.pt` into an Orange Pi NPU model. Runs on an x86-64 Linux PC only. |
| `prepare_rknn.ps1` | **Windows deploy script**: converts the model in WSL and fills `pi_runtime/` (section 0). |
| `setup_orangepi.sh` | **Orange Pi installer**: installs everything to `/opt/testeye` and sets up auto-start (section 0). |
| `pi_runtime/` | Made by `prepare_rknn.ps1`: `versions.env` + matching NPU runtime files for the Pi. |
| `testeye.service` | Example systemd file, for manual setup only (`setup_orangepi.sh` writes its own). |
| `calibration/calibrate.py` | Desktop-window version of the calibration page (for a Pi with a monitor). |
| `java/TesteyeSubsystem.java` | Robot-side code. Goes in your robot project under `frc.robot.subsystems`. Named so it can't clash with Walleye's code. |
| `best.pt` | Your trained YOLO model (PyTorch). |
| `best_rknn_model/` | The NPU version of the model, after you export it (section 5). |
| `calibrate.json` | Ground calibration (written by the Calibration page). |
| `calibrate_distances.json` | Only used by the old 4-corner calibration format. Ignored once you save a calibration from the dashboard. |
| `backup_before_opt/` | Copies of the files from before the big optimization pass. |
| `after_opt/` | An older draft that has since been applied. Safe to delete. |
| `people.pt` | Not used by any code. |

---

## 2. What you need

**Hardware**
- Orange Pi 5 / 5B / 5 Plus (RK3588) is what it's tuned for. Other Rockchip boards work with fewer NPU workers, and any PC works on the CPU or an NVIDIA GPU.
- A USB camera that can do MJPG. 60 fps is ideal.
- An Ethernet connection from the Pi to the robot radio or switch.

**Software**
- Python 3.9 or newer.
- Python packages: `flask opencv-python numpy ultralytics pyntcore`.
- On the Pi only: `rknn-toolkit-lite2` (section 4).
- To export the model: an x86-64 Linux PC. WSL2 Ubuntu on a Windows PC works.

---

## 3. Quick start on your PC

This is good for trying things out before touching the robot.

```bash
cd "camera thingy"
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install flask opencv-python numpy ultralytics pyntcore
python webgui.py --camera 0
```

Open **http://localhost:5801**. You should see the camera with boxes on detected objects.

- With no robot connected, the Status panel says "no link". That's normal; detection still runs.
- It's set up for team 2767, so it tries to reach the roboRIO at 10.27.67.2. To publish to the WPILib simulator on the same PC instead, start it with `TESTEYE_NT_SERVER=127.0.0.1` set (PowerShell: `$env:TESTEYE_NT_SERVER="127.0.0.1"; python webgui.py`).
- If you have an NVIDIA GPU, run `python webgui.py --device cuda:0 --half`.

---

## 4. Setting up the Orange Pi

### 4.1 Operating system and network

1. Flash an Ubuntu or Debian image for your board (Orange Pi's official image or Ubuntu Rockchip both work) and boot it.
2. Give the Pi a **static IP on the robot network**: for team 2767 that's `10.27.67.11` (what `setup_orangepi.sh` uses). Check the WPILib "IP Configurations" page for which addresses are free for team devices. A static address means you always know where the dashboard is.
3. Make sure you can SSH in: `ssh orangepi@10.27.67.11`.

### 4.2 Copy the project

From your PC:

```bash
scp -r "camera thingy" orangepi@10.27.67.11:~/camera
```

On the Pi, the folder is now `~/camera` (`/home/orangepi/camera`). The boot service expects that path; change it in `testeye.service` if yours differs.

### 4.3 Install Python packages (use a virtual environment)

Newer Ubuntu/Debian block `pip install` into the system Python, and the boot service runs as root, which can't see packages installed with `pip install --user`. A virtual environment avoids both problems:

```bash
cd ~/camera
sudo apt install -y python3-venv v4l-utils
python3 -m venv venv
venv/bin/pip install flask opencv-python numpy ultralytics pyntcore
```

### 4.4 Install the NPU runtime

1. Download the `rknn_toolkit_lite2-*.whl` file that matches **your Python version** (for example `cp311` for Python 3.11) **and the toolkit version you export with** from Rockchip's `rknn-toolkit2` GitHub repository (folder `rknn-toolkit-lite2/packages/`).
2. Install it:

   ```bash
   venv/bin/pip install rknn_toolkit_lite2-*.whl
   ```

3. The board also needs the driver library `/usr/lib/librknnrt.so`, which comes with most Rockchip images. If you later see **"Invalid RKNN model version"**, replace that file with the `librknnrt.so` from the same toolkit release you exported with (`rknpu2/runtime/Linux/librknn_api/aarch64/` in the same repository).

### 4.5 Check the camera

By default the program uses the first USB camera it finds (`/dev/v4l/by-id/usb-…`), and keeps looking if none is plugged in yet. On an Orange Pi 5, `/dev/video0` is usually one of the board's own video devices, not your camera.


```bash
v4l2-ctl --list-devices                       # which /dev/videoN is your USB camera
v4l2-ctl -d /dev/video0 --list-formats-ext    # does it offer MJPG at the size/fps you want
```

With more than one USB camera, pick one with `--camera /dev/v4l/by-id/<name>` (or `/dev/videoN`).

### 4.6 First run

```bash
cd ~/camera
sudo venv/bin/python webgui.py
```

`sudo` lets it lock the CPU/NPU clocks at full speed and pin itself to the fast cores. Without it, everything still works, just a little slower, and the Status panel says which tuning steps were skipped.

Open **http://10.27.67.11:5801** from a laptop on the robot network, then:

1. Check the **Team number** says 2767 (Detection & dashboard panel → Robot). It's the default.
2. Check **Camera** says "OK … @ 60 fps" in the Status panel.
3. Calibrate (section 8).

---

## 5. Exporting the model for the Pi (RKNN)

Running `best.pt` on the Pi's CPU is slow. The NPU needs the model converted to RKNN format. **Conversion only works on an x86-64 Linux computer** (WSL2 Ubuntu on Windows is fine), not on the Pi.

```bash
pip install ultralytics
python export_rknn.py --model best.pt --target rk3588
```

This creates `best_rknn_model/`. Copy the **whole folder** next to `webgui.py` on the Pi:

```bash
scp -r best_rknn_model orangepi@10.27.67.11:~/camera/
```

On a Rockchip board `webgui.py` picks it up automatically. The Status panel shows "Model … (RKNN)" and "npu (rknn)".

**Options:**

| Option | What it does |
|---|---|
| `--target rk3588` | Your chip: `rk3588` (Orange Pi 5 family), `rk3566`/`rk3568` (smaller boards), etc. |
| `--imgsz 640` | The input size, baked into the model. 480 or 416 are faster; check that small or far objects are still found. Must be a multiple of 32. |
| `--quantize 8 --data data.yaml` | INT8: smaller and faster. **Needs `--data` pointing at your own training dataset YAML** so it can calibrate on your real images; the script refuses INT8 without it. |

A good path is to get FP16 at 640 working first, then try INT8 and/or 480, and compare the inference time on the dashboard's "Where the time goes" chart.

The toolkit version you export with, `rknn-toolkit-lite2` on the Pi, and `librknnrt.so` on the Pi must all be the same release.

---

## 6. Starting automatically at boot

1. Edit `testeye.service` if needed:
   - `WorkingDirectory` → your folder (default `/home/orangepi/camera`).
   - `ExecStart` → point at the venv's Python: `ExecStart=/home/orangepi/camera/venv/bin/python /home/orangepi/camera/webgui.py`.
   - `Environment=TESTEYE_TEAM=2767` is already set. The dashboard's team number wins when it isn't 0.
2. Install and start it:

   ```bash
   sudo cp ~/camera/testeye.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now testeye
   ```

3. Useful commands:

   ```bash
   systemctl status testeye          # running?
   journalctl -u testeye -f          # live log (Ctrl+C to stop watching)
   sudo systemctl restart testeye    # after copying new files
   sudo systemctl stop testeye       # before running it by hand
   ```

The service restarts the program within a second if it ever crashes. If the camera is unplugged, the program keeps running and reopens the camera when it comes back.

Don't put `--width`, `--height` or `--fps` in `ExecStart` unless you want them to overwrite the dashboard's camera settings at every boot.

---

## 7. The dashboard

Open `http://<pi-ip>:5801`. Port 5801 is used because the FRC field network only lets TCP 1180–1190 and 5800–5810 through. Check the current Game Manual.

**Every setting is saved on the Pi the moment you change it** and comes back after a reboot or power cut. The top right shows "Saved ✓" each time.

### Live video and top-down chart
- **Video:** the camera with a box, confidence and floor position on each detection. The top-left corner shows the update rate. If you see "NOT CALIBRATED", go to section 8.
- **Top-down chart:** where each detection is on the floor, seen from above. Gray is the floor the camera can see; the green outline is your calibrated area with your measured points. With **Fit chart to the camera's view** on, the chart's bottom is the nearest floor visible and its top is the farthest, and the chart's height follows from that. The header shows the near and far distances. A hollow orange circle on the edge means a detection is off the chart.

Video only costs CPU while a browser tab is showing it. Close the tab and that work stops immediately.

### Detection & dashboard panel

| Control | What it does |
|---|---|
| Confidence threshold | Minimum confidence to count a detection. Raise it if you get false detections, lower it if real objects are missed. |
| Inference size | Picture size the model runs at. Locked for RKNN models (set at export). |
| CPU thread cap | Limits OpenCV's threads so they don't fight the camera and NPU. 2 is the default on the Pi. |
| Dashboard max fps / Send every N frames / JPEG quality | Lower these if the video lags over the network. They never affect detection. |
| Fit chart to the camera's view / Manual chart scale | Auto-sized chart, or a fixed pixels-per-meter scale. |
| Draw boxes / Show chart | Overlay toggles. |
| **Pause video while robot is enabled** | Off by default. When on, video and chart stop while the robot is enabled and come back when it's disabled. Frees CPU and network during a match. Detection never pauses. |
| Team number | Where to send detections (the roboRIO of this team). Changing it reconnects right away. |
| Robot loop rate | Your robot's loop rate (normally 50 Hz). Only used to count "late frames". |

### Camera panel

| Control | What it does |
|---|---|
| Resolution | Capture size. **Calibration belongs to one resolution**: change it and you must recalibrate (the dashboard warns you). Changing it reopens the camera. |
| Frame rate | Requested fps. 60 if the camera supports it. |
| MJPG format | Needed for 60 fps over USB. Leave it on. |
| Auto exposure / Manual exposure | Turn auto **off** and lower the exposure until moving objects stop smearing. On the Pi the unit is usually 0.1 ms, so 60 fps needs 166 or less. Too low makes the picture dark; add gain or light. |
| Gain | Brightens a short-exposure picture. -1 leaves it alone. |
| Auto white balance / White balance (K) | Lock it so colors don't drift under different lighting. |
| Camera reports | What the camera actually accepted. Many cameras silently ignore some settings, and this is how you'd notice. |

### Calibration panel
Shows whether you're calibrated, the average and worst point error, and whether lens correction is in use. **Capture frame for calibration** grabs the current camera picture and opens the Calibration page with it.

### Status panel

| Line | Meaning |
|---|---|
| Robot | Link to the roboRIO and its enabled/disabled state. "no link" = not connected to NetworkTables. |
| Update rate | Results per second sent to the robot. Green when it's at or near your robot loop rate. |
| Camera → NetworkTables latency | Time from the picture arriving to the result being sent. |
| Late frames | Gaps longer than 1.5 robot loops. |
| Stutters | Gaps of 0.3 s or more. These should stay at 0. |
| Camera | "OK 1280x720 @ 60 fps", or "NOT READING". |
| Model / Device / Inference workers | What's running and on what. On RK3588 with RKNN you should see 3 workers. |
| System tuning | Which speed tweaks were applied (needs root). |

### Where the time goes
A pie chart of the time spent per frame. A big **idle** slice is good: the camera is the limit, not the computer. A big **YOLO inference** slice means the model is the limit (see section 9).

---

## 8. Calibration

Calibration teaches the program where the floor is. There are two parts:

| Part | How often | Needed? |
|---|---|---|
| **Lens correction** | Once per camera + resolution | Optional; recommended for wide-angle cameras |
| **Ground points** | Every time the camera is moved, bumped or re-aimed | **Required** for floor positions |

Open the Calibration page from the dashboard (`http://<pi-ip>:5801/calibrate`). Do lens correction first if you're doing it. The order doesn't strictly matter, because ground points are refit automatically when lens correction changes.

### 8.1 Choose your coordinate origin (decide once, then stick to it)

Every floor position the robot receives is measured from the origin you use when calibrating:

- **X** = sideways, **right is +**, left is −
- **Y** = straight ahead, away from the camera

**Recommended: measure from the center of the robot**, with Y pointing straight out the front (the direction the camera faces). Then the numbers the robot receives are already "meters from the robot's center", and the robot code needs no camera offsets.

The alternative is to measure from the floor point directly below the camera lens; the robot code then has to add the camera's mounting offset. Whichever you choose, write it down for the programmers.

### 8.2 Lens correction (optional)

1. Print a checkerboard and tape it flat to something stiff. Count the **inner corners**, where four squares meet; a board of 10×7 squares has 9×6.
2. Enter the inner-corner counts on the Calibration page.
3. Hold the board in front of the camera and click **Capture view**. "Board found" means it counted. Move it and capture again, 10–20 times in total:
   - near and far
   - in all four corners and the edges of the picture (that's where distortion is)
   - tilted different ways
   - held still for each capture, so it isn't blurred
4. Click **Compute & save lens correction**. The error should be **under 0.5 px**. If it's above 1 px, discard the views and capture more varied ones.
5. Leave **Use lens correction** ticked.

### 8.3 Ground points (required)

1. **Mark the floor.** Put 6–10 pieces of tape where the camera can see them:
   - spread across the whole area you care about, left to right
   - include the **far edge** (where you'll actually detect things) and the near edge
   - not all in one line
   - measure each mark's X and Y from your origin with a tape measure, in meters
2. **Capture.** The page opens on the **live** camera view. Make sure the camera is mounted exactly as it will be used, then click **Capture frame**. Captures are kept on the Pi (the newest 30), so you can come back to one later with **Earlier captures**.
3. **Click each tape mark** on the captured picture and type its **X** and **Y**:
   - the magnifier (top right) helps you click the exact center
   - drag a point to move it; arrow keys nudge the selected point by 1 pixel; Delete removes it
   - hovering anywhere shows the floor position under the cursor
4. **Check the errors.** With more than 4 points, each one shows how far off it is from the best fit:
   - green < 5 cm, yellow < 15 cm, red ≥ 15 cm
   - one red point usually means that mark was mis-measured or mis-clicked; fix it or delete it
   - the cyan floor grid should lie flat on the real floor
   - with exactly 4 points the error always shows 0, which tells you nothing, so use more
5. Click **Save & use this calibration**. It applies immediately; no restart needed.

**Checking it later:** open the Calibration page. The live view shows your saved points on top of the camera. If the dots no longer sit on the tape marks, the camera has moved, so recalibrate.

**Resolution:** the calibration remembers the picture size. If you change the camera resolution, the dashboard shows a warning until you recalibrate.

**Without a browser:** with a monitor plugged into the Pi, `venv/bin/python calibration/calibrate.py --camera 0` does the ground points in a desktop window. You click points and type X Y in the terminal; press `s` to save, `u` to undo, `q` to quit.

---

## 9. Making it fast

Look at **Update rate** and **Where the time goes** on the dashboard.

| You see | Do this |
|---|---|
| Update rate ≈ camera fps, big idle slice | Already as fast as the camera. Nothing to do. |
| Camera fps well below 60 | MJPG on? Does the camera support 60 fps at this resolution (`v4l2-ctl --list-formats-ext`)? Turn auto exposure off: in low light, auto exposure lowers the frame rate. |
| Big YOLO inference slice | Make sure the Status panel shows **RKNN** and **3 workers**. Then export INT8 and/or `--imgsz 480` (section 5). |
| Model shows `best.pt` on the Pi | The RKNN folder is missing or misnamed. It must be `best_rknn_model/` next to `webgui.py`. |
| "System tuning … skipped (need root)" | Run as root (the service does this by default). |
| Dashboard video choppy, detection fine | Lower dashboard max fps or JPEG quality. Doesn't affect the robot. |
| Want maximum headroom in matches | Tick **Pause video while robot is enabled**. |

---

## 10. NetworkTables: what the robot receives

### Where it connects
First match wins:
1. `TESTEYE_NT_SERVER` environment variable (an IP or hostname)
2. **Team number** set on the dashboard
3. `TESTEYE_TEAM` environment variable (or `settings.py`)
4. `127.0.0.1` (the WPILib simulator on the same computer), only if the team is set to 0 everywhere

Out of the box everything is set to team **2767**, so it connects to the roboRIO at `10.27.67.2`.

### Topics (table `Testeye`)

**`Testeye/Frame`**: one JSON string per camera frame. This is what the robot code reads.

```json
{"frame_id": 1234, "latency_ms": 18.4, "calibrated": true,
 "targets": [{"id": 0, "label": "target", "confidence": 0.91, "h_x": 0.42, "h_y": 2.15}]}
```

| Field | Meaning |
|---|---|
| `frame_id` | Counts up by one per published frame. Restarts at 1 when the Pi program restarts. |
| `latency_ms` | Camera frame arrived → published, in milliseconds. |
| `calibrated` | `false` until a ground calibration exists; `h_x`/`h_y` are 0 then. |
| `targets` | Every detection in this frame (may be empty). |
| `id` / `label` | Class number and class name from the model. |
| `confidence` | 0–1. |
| `h_x` | Floor position sideways, meters, **right is +** (from your calibration origin). |
| `h_y` | Floor position ahead, meters (from your calibration origin). |

**`Testeye/TargetData`**: the same `targets` array on its own (older format, kept for compatibility).

Updates are sent immediately (5 ms flush), not batched every 100 ms.

The program also **reads** `/FMSInfo/FMSControlData`, published automatically by the roboRIO, to know whether the robot is enabled for the optional video pause.

### Testing the link alone
On the Pi, with no camera or model needed:

```bash
TESTEYE_NT_SERVER=10.27.67.2 venv/bin/python robotApi.py
```

It publishes a fake detection every second. Check `Testeye/Frame` in AdvantageScope, Shuffleboard or OutlineViewer.

### Robot code
Copy `java/TesteyeSubsystem.java` into your robot project at `src/main/java/frc/robot/subsystems/`. Its dashboard values are under `Testeye/…`.

### Running alongside Walleye (2767's AprilTag program)

Testeye and Walleye are kept from interfering with each other:

| | Walleye | Testeye |
|---|---|---|
| Dashboard port | 5800 | 5801 |
| Data to the robot | UDP port 5802 → roboRIO | NetworkTables table `Testeye` (no UDP) |
| NetworkTables | table `WallEye`, client `WallEye_Client` | table `Testeye`, client `testeye-vision` |
| Robot code | `WallEye…` classes | `TesteyeSubsystem`, dashboard keys `Testeye/…` |
| Processor | CPU (AprilTags) | NPU (object detection) |

**Testeye always runs on its own Orange Pi, never on a Walleye Pi.** The only thing to watch is the IP address: every Pi on the robot needs its own. The installer adds `10.27.67.11` for Testeye, and skips it if something already answers at that address. If a Walleye Pi uses `.11`, install with `--static-ip 10.27.67.<free number>`.

(As a safety net, if Testeye ever finds Walleye on its own Pi, it automatically lowers its priority, leaves Walleye's cameras and network settings alone, and waits for Walleye at boot.)

**During matches:** both dashboards stream video over the robot radio, and the field limits bandwidth. Keep Testeye's dashboard closed during matches, or tick *Pause video while robot is enabled*, so Walleye's data always has room.

---

## 11. Before every match

- [ ] Pi powered and booted; dashboard loads.
- [ ] Status: **Robot** connected, **Camera OK @ ~60 fps**, **Model … (RKNN)**, 3 workers.
- [ ] Calibration page live view: the saved points still sit on the tape marks. If not, the camera moved, so recalibrate.
- [ ] No yellow warnings on the dashboard.
- [ ] Exposure locked (auto off) and the picture looks right under the venue's lighting.
- [ ] Optional: tick **Pause video while robot is enabled**.
- [ ] Robot side: `Testeye/Calibrated` true and `Testeye/FramesReceived` counting up in your dashboard.
- [ ] Walleye still tracking tags normally, and Testeye's dashboard closed (or video paused).

---

## 12. Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| Dashboard won't load | Wrong IP, or the program isn't running: check `systemctl status testeye` and `journalctl -u testeye -f`. At an event, port must be 5800–5810 (default 5801 is fine). |
| Camera: NOT READING | Camera not plugged in, or the wrong one picked: list them with `ls /dev/v4l/by-id/` and pass `--camera <path>`. Loose USB cable. Another program has the camera open. It reopens automatically once the camera is back. |
| Camera fps low | See section 9. Usually MJPG off, a resolution the camera can't do at 60 fps, or auto exposure in dim light. |
| Robot: no link | Team number wrong or 0; Pi not on the robot network; `TESTEYE_NT_SERVER` set to an old address. "no link (…)" shows where it's trying. |
| "NOT CALIBRATED" / `calibrated: false` | Do the ground points (section 8.3). |
| Yellow warning: calibration made at a different size | Camera resolution changed. Set it back, or recalibrate. |
| Positions consistently off | Camera moved since calibration; wrong origin or sign (right is +X); measured to the wrong spot. Check the per-point errors. |
| Positions jump around for far objects | Objects far beyond your farthest tape mark are extrapolated. Add points farther out. Raise confidence. |
| Positions off near the image edges | Do lens correction (8.2). |
| "Invalid RKNN model version" | Toolkit / `rknn-toolkit-lite2` / `librknnrt.so` versions don't match (section 4.4). |
| Settings didn't stick | Folder not writable (top-right shows an error). The service runs as root, so this is rare; check disk space. |
| "saved settings were unreadable" in the log | `webgui_settings.json` was corrupt; it was moved to `webgui_settings.json.bad` and defaults were used. Re-enter your settings. |
| Installer says "No internet" | The first install needs internet: plug the Pi into a router, not the robot radio. |
| Installer: "model did NOT load on the NPU" | Usually a version mismatch. Re-run `prepare_rknn.ps1`, copy the folder again, re-run the installer. |
| `prepare_rknn.ps1` opens in Notepad | Right-click → Run with PowerShell, or use the `powershell -ExecutionPolicy Bypass -File …` command. |
| `$'\r': command not found` on the Pi | The script got Windows line endings. Run `sed -i 's/\r$//' setup_orangepi.sh` (`prepare_rknn.ps1` fixes this automatically). |
| `ModuleNotFoundError` when started by the service | Packages installed for a different Python. Point `ExecStart` at `venv/bin/python` (section 6). |
| Lens capture says "No board found" | Wrong inner-corner count, board partly out of view, blurry, or glare. |

---

## 13. Testing without a robot or camera

- **A video file instead of a camera:** `python webgui.py --camera test_video.mp4` loops the file at its normal speed. Calibration works on it too.
- **Simulator:** run your robot code in the WPILib simulator on the same PC and start `webgui.py` with `TESTEYE_NT_SERVER=127.0.0.1` set; it then publishes to the simulator instead of team 2767's roboRIO.
- **NetworkTables only:** `python robotApi.py` (section 10).
- **No dashboard:** `python webgui.py --no-web` (or `python camera.py --no-web`).

---

## 14. Reference: command-line flags

Running with no flags is the normal way. Flags are for special cases.

| Flag | Default | Meaning |
|---|---|---|
| `--model PATH` | `best_rknn_model` on Rockchip, else `best.pt` | Model file or RKNN folder. |
| `--camera X` | `auto` | `auto` = first USB camera (else index 0), or a camera index, device path, or video file. |
| `--device` | auto | `cuda:0`, `mps` or `cpu` (ignored for RKNN). |
| `--half` | off | FP16 on an NVIDIA GPU. |
| `--v4l2 / --no-v4l2` | on for Linux | Camera backend. |
| `--mjpg / --no-mjpg` | saved setting | Overrides the saved MJPG setting. |
| `--width`, `--height`, `--fps` | saved setting | Override the saved camera settings at startup (and save them). |
| `--workers N` | auto (3 on RK3588) | Parallel inference workers. |
| `--no-tune` | off | Skip the CPU/NPU speed tweaks. |
| `--no-web` | off | No dashboard. |
| `--host` | `0.0.0.0` | Dashboard bind address (`127.0.0.1` = this computer only). |
| `--port` | `5801` | Dashboard port. |
| `--stream-fps-cap N` | saved setting | Dashboard max fps override. |

---

## 15. Reference: saved settings

Stored in `webgui_settings.json`, changed from the dashboard. You shouldn't need to edit the file by hand. If you do, stop the program first.

| Setting | Default | Range |
|---|---|---|
| `confidence` | 0.25 | 0.01–0.99 |
| `imgsz` | 640 | 64–1920 (locked for RKNN) |
| `cpu_threads` | 0 (2 on the Pi) | 0–64, 0 = OpenCV default |
| `jpeg_quality` | 80 | 10–100 |
| `frame_interval` | 1 | 1–30 |
| `stream_fps_cap` | 20 | 1–60 |
| `chart_auto` | true | |
| `scale` | 40 | 5–200 px/m (manual chart only) |
| `show_boxes`, `show_chart` | true | |
| `pause_when_enabled` | **false** | |
| `target_hz` | 50 | 1–250 |
| `team` | 2767 | 0 = use `TESTEYE_TEAM` / `settings.py` |
| `cam_width`, `cam_height` | 0 (camera default) | |
| `cam_fps` | 60 | 0 = don't ask |
| `cam_mjpg` | true | |
| `exposure_auto` | true | |
| `exposure` | 100 | used when auto is off |
| `gain` | -1 | -1 = leave alone |
| `wb_auto` | true | |
| `wb_temp` | 4600 K | 1000–10000 |
| `lens_correction` | true | (only applies if a lens calibration exists) |
| `cb_cols`, `cb_rows` | 9, 6 | checkerboard inner corners |

---

## 16. Reference: files the program writes

All in the program folder (`/opt/testeye` when installed with `setup_orangepi.sh`). Every file is written so that a power cut mid-save can't corrupt it.

| File | Written when |
|---|---|
| `webgui_settings.json` | Any dashboard setting changes. |
| `calibrate.json` | You save ground points (points, their floor positions, picture size). |
| `calibration/calibration_frame.jpg` | You save ground points (the picture they were clicked on). |
| `calibration/captures/capture_*.jpg` | You click Capture frame (newest 30 kept). |
| `lens_calibration.json` | You compute lens correction. |

To move a working setup to another Pi, copy those files along with the code. To start calibration over, delete `calibrate.json` (and `lens_calibration.json` for the lens).

---

## 17. How it works inside

This section is for whoever maintains the code.

**Threads** (all in `webgui.py`):

| Thread | Job |
|---|---|
| camera | Reads the camera nonstop, keeps only the newest frame, applies camera settings, reopens the camera if it disappears. |
| worker-0..N | Each takes the newest unclaimed frame, runs YOLO, maps boxes to the floor, and hands the result to the publisher. One per NPU core, so the NPU is never idle. |
| publisher (inside the workers) | Sends results to NetworkTables in frame order. A result older than one already sent is dropped, so the robot never sees time go backwards. |
| renderer | Draws boxes and the chart and makes JPEGs, only while a browser is watching. Never slows detection. |
| Flask | Serves the dashboard and its API. |

**Floor mapping** (`homography.py`): each detection's floor contact point is the bottom-center of its box. If lens correction exists, that pixel is first undistorted. Then a homography fitted to your clicked points (least squares over all of them) maps it to meters. The floor is assumed flat, so objects should be on the floor; a box whose bottom edge is hidden behind something will read as farther away than it is.

**Saving:** settings, calibration and captures are written to a temporary file, flushed to disk, then renamed over the old file. That's why a power cut can't leave a half-written file.

**Web API** (used by the pages; handy for scripts):

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/settings` | GET / POST | Read or change settings (POST a JSON object of changes). |
| `/api/status`, `/api/timing` | GET | Status panel and timing data. |
| `/stream/video`, `/stream/chart` | GET | MJPEG streams. |
| `/api/calibration` | GET | Calibration state, saved points, captures list. |
| `/api/calibration/live.jpg` | GET | Newest raw camera frame. |
| `/api/calibration/snapshot` | POST | Capture (`{"source":"live"}`), or load `"saved"` / `{"source":"capture","name":…}`. |
| `/api/calibration/preview`, `/api/calibration/save` | POST | Fit (and save) a list of `{"pixel":[x,y],"world":[X,Y]}` points. |
| `/api/lens/capture`, `/api/lens/compute`, `/api/lens/clear`, `/api/lens/delete` | POST | Lens correction steps. |
