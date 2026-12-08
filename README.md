# Testeye: from a trained model to a working Orange Pi

Testeye runs your YOLO model on an Orange Pi with a USB camera, works out where each detected object is on the floor (in meters), and sends that to the roboRIO over NetworkTables. This guide takes you from a trained `best.pt` to the Pi detecting objects and the robot receiving them.

There are five steps:

1. **Windows PC:** convert the model for the Pi's NPU
2. **Copy** the folder to the Pi
3. **Orange Pi:** run the installer
4. **Browser:** check it and calibrate the floor
5. **Robot code:** add the subsystem

---

## What you need

- **Orange Pi 5 / 5B / 5 Plus (RK3588)** running an Orange Pi OS or Ubuntu/Debian image that includes the RKNPU driver. Other Rockchip boards work, just slower.
- **A USB camera** that supports MJPG. 60 fps is ideal.
- **A Windows PC** with this folder on it, including your trained **`best.pt`**.
- **Internet on the Pi** during the install. Plug it into a home or school router, not the robot radio.
- **SSH access to the Pi** (`ssh orangepi@<pi-ip>`), or a keyboard and monitor plugged into it.

---

## 1. Convert the model (Windows PC)

The Pi's NPU can't run `best.pt` directly; it needs an RKNN copy of the model. The conversion only runs on x86-64 Linux, so the script does it inside WSL.

1. Put `best.pt` in this folder (next to `webgui.py`).
2. Right-click **`prepare_rknn.ps1`** → **Run with PowerShell**. Or, in PowerShell in this folder:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\prepare_rknn.ps1
   ```

3. If WSL isn't installed, the script offers to install it. That needs admin rights and a restart. Afterwards, open **Ubuntu** from the Start menu once to create a user, then run the script again.
4. The first run takes 10–20 minutes because it downloads about 2 GB. Later runs take 1–3 minutes.

When it finishes, the folder contains:

- **`best_rknn_model\`**: the NPU model
- **`pi_runtime\`**: the matching NPU runtime files for the Pi, plus `versions.env`, which records exactly what was built

The installer in step 3 uses both, so the model, the toolkit and the Pi's runtime library are always the same version. A mismatch between them is the most common reason a model won't load.

**Options** (start with the defaults and get them working first):

```powershell
.\prepare_rknn.ps1 -ImageSize 480                                  # faster; check that far objects are still found
.\prepare_rknn.ps1 -Int8 -DataYaml C:\datasets\robot\data.yaml      # INT8: smaller and faster; needs your training data.yaml
.\prepare_rknn.ps1 -Model other.pt -Target rk3588                   # a different model or chip
```

---

## 2. Copy the folder to the Pi

Copy the **whole folder**, with `best_rknn_model\` and `pi_runtime\` in it. Use a USB stick, or from the PC:

```powershell
scp -r "C:\path\to\camera thingy" orangepi@<pi-ip>:~/testeye_install
```

---

## 3. Install (Orange Pi)

With the Pi on a network **with internet**:

```bash
cd ~/testeye_install
sudo bash setup_orangepi.sh
```

The team number is built in as **2767** (roboRIO at `10.27.67.2`). The installer's only question is whether to add the fixed robot-network address **`10.27.67.11`**: say yes, so you always know where the dashboard is.

It takes 5–15 minutes the first time. It:

- installs the system packages, Python 3.11 and every Python package, at the versions the model was built with
- installs the matching NPU runtime (`/usr/lib/librknnrt.so`; the old one is backed up) and test-loads the model on the NPU
- installs the program to **`/opt/testeye`** and sets it to start at every boot
- starts it and prints a checklist: camera, model, update rate, calibration, robot link

Options:

| Option | Does |
|---|---|
| `--yes` | Ask no questions; use the defaults |
| `--team <number>` | Another team's roboRIO. Without it, an update keeps whatever team number is saved on the Pi |
| `--static-ip <address>` / `--no-static-ip` | Choose the fixed address, or don't add one |
| `--no-start` | Install, but don't start it until the next boot |

The installer's log is `/var/log/testeye-setup.log`.

**Updating later:** copy the new folder to the Pi and run `sudo bash setup_orangepi.sh` again. The Pi's dashboard settings and calibration are never overwritten. The previous code is backed up in `/opt/testeye/backups/`, and the last 5 updates are kept.

Use a Pi dedicated to Testeye if you can. If Walleye is on the same Pi, Testeye waits for Walleye to open its cameras and then uses one Walleye isn't using. On Walleye's page (port 5800), set the camera meant for Testeye to DISABLED.

### The `testeye` command

| Command | Does |
|---|---|
| `testeye` / `testeye status` | Is it running? Shows the dashboard address too |
| `testeye logs` | Live log (Ctrl+C stops watching) |
| `testeye restart` / `stop` / `start` | Control the program |
| `testeye disable` / `enable` | Turn auto-start at boot off or on |
| `testeye url` | Every address the dashboard can be reached at |

---

## 4. Check it and calibrate (browser)

Open **`http://10.27.67.11:5801`**, or the address `testeye url` prints, from a laptop on the same network. Port 5801 is used because the FRC field network only lets TCP 1180–1190 and 5800–5810 through.

### Check the Status panel

| Line | Should say |
|---|---|
| Camera | `OK 1280x720 @ 60 fps` (your size). `WAITING` tells you why, for example no USB camera plugged in. |
| Model | `… (RKNN)`. If it shows `best.pt`, the `best_rknn_model` folder didn't make it to the Pi. |
| Device / Inference workers | `npu (rknn)` / `3` on an RK3588 |
| Update rate | Close to the camera's fps |
| Robot | `no link` until the Pi is on the robot network with the robot on. That's normal on the bench. |
| Error | Not shown. If it appears, detection is failing; `testeye logs` has the details. |

Then, in the **Camera** panel:

- Set the **resolution** you'll compete with now. The calibration belongs to one resolution, and changing it later means calibrating again.
- Turn **auto exposure off** and lower the exposure until moving objects stop smearing (for 60 fps, usually 166 or less).
- Lock the **white balance** so colors don't drift under different lighting.

Every dashboard setting is saved on the Pi as soon as you change it.

### Calibrate the floor (required)

**Until you calibrate, the robot receives no targets.** It's told "not calibrated" and every position would be 0, 0. The same happens if the camera resolution later stops matching the calibration.

Mount the camera on the robot exactly as it will be used, then open the **Calibration** page (`http://<pi-ip>:5801/calibrate`).

1. **Choose the origin and write it down.** Measure from the **center of the robot**:
   - **X** = sideways, **right is +**
   - **Y** = straight ahead, the way the camera faces

   The robot then receives "meters from the robot's center" and needs no camera offsets.
2. **Optional: lens correction**, once per camera and resolution, and worth it for wide-angle lenses.
   1. Print a checkerboard, tape it flat to something stiff, and enter its **inner-corner** counts. A board of 10×7 squares has 9×6 inner corners.
   2. Click **Capture view** 10–20 times. Move the board each time: near and far, into every corner of the picture, tilted different ways, and held still.
   3. Click **Compute & save lens correction**. The error should be under 0.5 px.
3. **Ground points (required):**
   1. Put **6–10 tape marks** on the floor where the camera sees them. Spread them left to right and near to far, out to where you'll actually detect things, and not all in a line.
   2. Measure each mark's X and Y in meters.
   3. Click **Capture frame**, then click each mark on the picture and type its X and Y. The magnifier helps you click the exact center.
   4. Each point shows its error: green is under 5 cm, yellow under 15 cm, red 15 cm or more. One red point usually means a mis-measured or mis-clicked mark, so fix or delete it. The cyan floor grid should lie flat on the real floor.
   5. Click **Save & use this calibration**. It applies immediately.

**Redo the ground points whenever the camera is moved, bumped or re-aimed.** To check later, open the Calibration page: if the saved dots no longer sit on the tape marks, recalibrate.

The video now shows each detection as `#track label (confidence) x:… y:…m`:

- **Green box:** a good floor position
- **Orange box, "cut off below: closer":** the object runs off the bottom of the picture. It's still sent to the robot as a target. Its position is the nearest floor the camera can see, and the object is at least that close.
- **Orange box, "cut off":** the object runs off the left or right edge, so its position is approximate
- **Orange box, "not on floor":** the bottom of the box is above the horizon or far outside the calibrated area. The robot doesn't receive these.

---

## 5. Robot code

1. Copy **`java/TesteyeSubsystem.java`** into your robot project under `src/main/java/frc/robot/subsystems/`. Jackson, which it uses to read the data, ships with WPILib.
2. Create one instance in `RobotContainer`:

   ```java
   private final TesteyeSubsystem testeye = new TesteyeSubsystem();
   ```

3. Use it in your commands:

   ```java
   testeye.getClosestTarget("target").ifPresent(t -> {   // a class name from your model
     double sideways = t.hX();   // meters, right is +
     double ahead = t.hY();      // meters
     int track = t.track();      // stays the same while this object stays in view
   });
   ```

   | Method | Returns |
   |---|---|
   | `hasTargets()` | Fresh, calibrated targets exist |
   | `getTargets()` | Every target with a usable floor position. Empty when the data is stale (over 0.25 s old) or the Pi isn't calibrated |
   | `getClosestTarget()` / `getClosestTarget(label)` | The nearest target: usually the one to collect. A target cut off below always counts as nearer than one fully in view |
   | `getTargetsNearestFirst()` | Every target, sorted the same way |
   | `getBestTarget()` / `getBestTarget(label)` | The most confident target |
   | `getTrackedTarget(track)` | The same object as before, if it's still in view |
   | `getCaptureTimestampSeconds()` | When the picture was taken (FPGA time), for latency compensation |

   `t.cutOffBelow()` is `true` when the object runs off the bottom of the picture. It's still a target: `hX`/`hY` is the nearest floor the camera can see, and the object is at least that close. `t.clipped()` is `true` when the object is cut off by any edge of the picture, so its position is approximate.

4. Deploy, power the robot, and connect the Pi's Ethernet to the robot radio or switch. The dashboard's **Robot** line changes from `no link` to connected, and SmartDashboard shows `Testeye/HasTargets`, `Testeye/AgeMs` and `Testeye/Calibrated`.

To test the link without a camera or model, run this on the Pi. It publishes a fake target every second:

```bash
sudo testeye stop
TESTEYE_NT_SERVER=10.27.67.2 /opt/testeye/venv/bin/python /opt/testeye/robotApi.py
```

---

## If something's wrong

| Problem | Fix |
|---|---|
| Camera `WAITING` / `NOT READING` | Plug the camera straight into the Pi, not through a hub, and check `v4l2-ctl --list-devices`. It's picked up without a restart. |
| Model shows `best.pt`, or the update rate is very low | `best_rknn_model/` is missing from `/opt/testeye`. Redo steps 1–3. |
| "Invalid RKNN model version", or the model fails the installer's NPU test | The model and the Pi's runtime are from different versions. Run `prepare_rknn.ps1` again, copy **both** `best_rknn_model\` and `pi_runtime\`, and run the installer again. |
| Robot shows `no link` | Is the Pi on the robot network (`10.27.67.11`)? Is the team number 2767 on the dashboard? Is the robot on? |
| Robot gets no targets but the video shows boxes | Not calibrated, or the camera resolution changed since calibrating. The dashboard banner says which. |
| Positions are off | Has the camera moved? Open the Calibration page and check the dots sit on the tape marks. |
| Video smeared or dark | Set manual exposure lower and add gain or light. |
| Anything else | Run `testeye logs`, and check `/var/log/testeye-setup.log` for install problems. |

To run the program's self-checks on a PC: `python -m unittest discover -s tests`
