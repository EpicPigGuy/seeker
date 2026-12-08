from __future__ import annotations

import json
import os
import threading

try:
    import ntcore
except ImportError:
    ntcore = None

DEFAULT_PORT = 5810
TABLE_NAME = "Testeye"
CLIENT_IDENTITY = "testeye-vision"

_lock = threading.Lock()
_inst = None
_target_data_pub = None
_warned_messages: set[str] = set()


def _warn_once(message: str) -> None:
    """Print each distinct warning only once, so a persistently-down server
    doesn't spam the console every frame.
    """
    if message not in _warned_messages:
        print(f"[robotApi] {message}")
        _warned_messages.add(message)


def _ensure_connected() -> bool:
    """Lazily create the NetworkTables client on first use, so importing this
    module (or running the pipeline with NT unconfigured) never fails.
    """
    global _inst, _target_data_pub

    if ntcore is None:
        _warn_once("ntcore is not installed (pip install robotpy-ntcore); NetworkTables publishing disabled.")
        return False

    server = os.environ.get("TESTEYE_NT_SERVER")
    if not server:
        _warn_once("TESTEYE_NT_SERVER is not set; NetworkTables publishing disabled.")
        return False

    if _inst is not None:
        return True

    with _lock:
        if _inst is not None:  # re-check in case another thread connected first
            return True

        port = int(os.environ.get("TESTEYE_NT_PORT", DEFAULT_PORT))

        inst = ntcore.NetworkTableInstance.getDefault()
        inst.startClient4(CLIENT_IDENTITY)
        inst.setServer(server, port)

        table = inst.getTable(TABLE_NAME)
        _target_data_pub = table.getStringTopic("TargetData").publish()

        _inst = inst
        print(f"[robotApi] NetworkTables client started -> {server}:{port} (table '{TABLE_NAME}')")
        return True


def update(api_results: list[dict], current_positions: list[dict]) -> None:
    """Publish one frame's detections to NetworkTables.

    api_results:        list of dicts with 'label', 'confidence', 'corners' (pixel-space),
                         as built by camera.py / webgui.py.
    current_positions:  list of dicts with 'id', 'name', 'confidence', 'x', 'y'
                         (ground-plane meters), built in the same order/index
                         as api_results for the same frame.

    Silently returns (does nothing) if NetworkTables isn't configured/installed,
    so this is always safe to call from the vision loop.
    """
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

    try:
        _target_data_pub.set(json.dumps(target_data))
    except Exception as exc:  # never let a NetworkTables hiccup crash the vision loop
        _warn_once(f"NetworkTables publish failed ({exc}); will keep retrying.")


def is_connected() -> bool:
    """Best-effort connection check, for status displays (e.g. the web dashboard)."""
    return _inst is not None and ntcore is not None


if __name__ == "__main__":
    import time

    print("Publishing a fake detection every second. Ctrl+C to stop.")
    fake_api_results = [{"label": "test", "confidence": 0.99, "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}]
    fake_positions = [{"id": 0, "name": "test", "confidence": 0.99, "x": 1.23, "y": 4.56}]
    try:
        while True:
            update(fake_api_results, fake_positions)
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass