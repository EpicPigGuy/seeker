"""NetworkTables bridge between the vision pipeline and the robot code.

Publishes (table "Testeye"):
  Frame       JSON object  {"frame_id": int, "latency_ms": float, "targets": [...]}
              <- what the Java VisionSubsystem reads. One atomic string per frame,
                 so targets and latency can never get out of sync.
  TargetData  JSON array of the same targets (legacy format, unchanged).

Reads (from the roboRIO's driver station data):
  /FMSInfo/FMSControlData  -> robot_state() / robot_enabled(), used by the web
                              dashboard to pause video streaming while enabled.

Safe to import and call with no NetworkTables installed or no robot present.
"""
from __future__ import annotations

import json
import os
import threading

try:
    import ntcore
except ImportError:
    ntcore = None

try:
    import settings as _settings
except Exception:  # settings.py missing/broken must never take the vision loop down
    _settings = None

DEFAULT_PORT = 5810
TABLE_NAME = "Testeye"
CLIENT_IDENTITY = "testeye-vision"

_lock = threading.Lock()
_inst = None
_target_data_pub = None
_frame_pub = None
_fms_sub = None
_frame_counter = 0
_warned_messages: set[str] = set()


def _warn_once(message: str) -> None:
    """Print each distinct warning only once, so a persistently-down server
    doesn't spam the console every frame.
    """
    if message not in _warned_messages:
        print(f"[robotApi] {message}")
        _warned_messages.add(message)


def _config() -> tuple[int, str, int]:
    """(team, server, port). Precedence: TESTEYE_NT_SERVER env > team number > settings.py."""
    port = int(os.environ.get("TESTEYE_NT_PORT", getattr(_settings, "TESTEYE_NT_PORT", DEFAULT_PORT)))
    env_server = os.environ.get("TESTEYE_NT_SERVER")
    team = int(getattr(_settings, "TESTEYE_TEAM", 0) or 0)
    if env_server:
        return 0, env_server, port
    if team > 0:
        return team, "", port
    return 0, str(getattr(_settings, "TESTEYE_NT_SERVER", "127.0.0.1")), port


def _publish(topic, options):
    if options is None:
        return topic.publish()
    try:
        return topic.publish(options)
    except TypeError:  # very old ntcore without the options overload
        return topic.publish()


def _ensure_connected() -> bool:
    """Lazily create the NetworkTables client on first use, so importing this
    module (or running the pipeline with NT unconfigured) never fails.
    """
    global _inst, _target_data_pub, _frame_pub, _fms_sub

    if _inst is not None:  # fast path, taken every frame
        return True

    if ntcore is None:
        _warn_once("ntcore is not installed (pip install pyntcore); NetworkTables publishing disabled.")
        return False

    with _lock:
        if _inst is not None:  # re-check in case another thread connected first
            return True

        team, server, port = _config()

        inst = ntcore.NetworkTableInstance.getDefault()
        inst.startClient4(CLIENT_IDENTITY)
        if team > 0:
            inst.setServerTeam(team, port)
            where = f"team {team} (roboRIO auto-discovery)"
        else:
            inst.setServer(server, port)
            where = f"{server}:{port}"

        # periodic=5ms: don't sit on a value for the default 100ms before sending it.
        # keepDuplicates: an unchanged payload still counts as a fresh update.
        try:
            options = ntcore.PubSubOptions(periodic=0.005, keepDuplicates=True)
        except Exception:
            options = None

        table = inst.getTable(TABLE_NAME)
        _target_data_pub = _publish(table.getStringTopic("TargetData"), options)
        _frame_pub = _publish(table.getStringTopic("Frame"), options)
        _fms_sub = inst.getIntegerTopic("/FMSInfo/FMSControlData").subscribe(0)

        _inst = inst
        print(f"[robotApi] NetworkTables client started -> {where} (table '{TABLE_NAME}')")
        return True


def update(api_results: list[dict], current_positions: list[dict],
           frame_id: int | None = None, latency_ms: float | None = None) -> None:
    """Publish one frame's detections to NetworkTables.

    api_results:        list of dicts with 'label', 'confidence', 'corners' (pixel-space).
    current_positions:  list of dicts with 'id', 'name', 'confidence', 'x', 'y'
                        (ground-plane meters), same order as api_results.
    frame_id:           monotonically increasing camera frame number (auto if omitted).
    latency_ms:         camera-capture -> this call, so the robot can timestamp the
                        measurement at when the picture was actually taken.

    Silently returns if NetworkTables isn't configured/installed, so this is
    always safe to call from the vision loop.
    """
    global _frame_counter

    if not _ensure_connected():
        return

    target_data = []
    for api_item, position in zip(api_results, current_positions):
        target_data.append({
            "id": position.get("id", 0),
            "label": api_item.get("label", position.get("name", "")),
            "confidence": float(api_item.get("confidence", position.get("confidence", 0.0))),
            "h_x": float(position.get("x", 0.0)),
            "h_y": float(position.get("y", 0.0)),
        })

    if frame_id is None:
        _frame_counter += 1
        frame_id = _frame_counter

    try:
        _target_data_pub.set(json.dumps(target_data, separators=(",", ":")))
        _frame_pub.set(json.dumps({
            "frame_id": int(frame_id),
            "latency_ms": round(float(latency_ms or 0.0), 2),
            "targets": target_data,
        }, separators=(",", ":")))
        _inst.flush()  # push now instead of waiting for the next network tick
    except Exception as exc:  # never let a NetworkTables hiccup crash the vision loop
        _warn_once(f"NetworkTables publish failed ({exc}); will keep retrying.")


def robot_state() -> dict:
    """Driver-station state as the roboRIO publishes it (all False if NT is down)."""
    word = 0
    connected = False
    if _ensure_connected():
        try:
            connected = bool(_inst.isConnected())
            word = int(_fms_sub.get())
        except Exception:
            word = 0
    return {
        "connected": connected,
        "enabled": bool(word & 0x01),
        "auto": bool(word & 0x02),
        "test": bool(word & 0x04),
        "estop": bool(word & 0x08),
        "fms": bool(word & 0x10),
        "ds": bool(word & 0x20),
    }


def robot_enabled() -> bool:
    """True while the robot is enabled (auto/teleop/test). False when disabled or NT is down."""
    if _fms_sub is None and not _ensure_connected():
        return False
    try:
        return bool(int(_fms_sub.get()) & 0x01)
    except Exception:
        return False


def is_connected() -> bool:
    """True once the NetworkTables client has an actual connection to the robot."""
    try:
        return _inst is not None and bool(_inst.isConnected())
    except Exception:
        return False


if __name__ == "__main__":
    import time

    print("Publishing a fake detection every second. Ctrl+C to stop.")
    fake_api_results = [{"label": "test", "confidence": 0.99, "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}]
    fake_positions = [{"id": 0, "name": "test", "confidence": 0.99, "x": 1.23, "y": 4.56}]
    try:
        while True:
            update(fake_api_results, fake_positions, latency_ms=12.3)
            print(f"connected={is_connected()} state={robot_state()}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
