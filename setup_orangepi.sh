#!/usr/bin/env bash
#  RUN
#    cd <this folder>
#    sudo bash setup_orangepi.sh
#  Options (all optional):
#    --team 2767           team number (default 2767; only needed for another team).
#                          Without --team, an update keeps the team set on the dashboard.
#    --static-ip ADDRESS   extra fixed IP for the robot network (default 10.27.67.11)
#    --no-static-ip        don't add a fixed IP
#    --yes                 don't ask questions; use defaults
#    --no-start            install but don't start the program now

set -euo pipefail

INSTALL_DIR="${TESTEYE_INSTALL_DIR:-/opt/testeye}"
SERVICE_FILE="/etc/systemd/system/testeye.service"
HELPER="/usr/local/bin/testeye"
LOG_FILE="/var/log/testeye-setup.log"
PYTHON_VERSION="3.11"          # rknn-toolkit-lite2 supports up to 3.12
DASHBOARD_PORT=5801

# Code files copied to the Pi (always overwritten with the new version).
CODE_FILES=(webgui.py camera.py homography.py robotApi.py camera_time.py settings.py tracker.py
            README.md setup_orangepi.sh overview.txt)
# Files the Pi writes itself (dashboard settings, calibration). Never overwritten
# by an update; only copied the first time if this folder has them.
STATE_FILES=(webgui_settings.json calibrate.json calibrate_distances.json lens_calibration.json
             calibration/calibration_frame.jpg)

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEAM="2767"                    # FRC team 2767 (roboRIO 10.27.67.2); change with --team
TEAM_GIVEN=0                   # 1 = --team was passed, so it replaces the Pi's saved team
STATIC_IP=""
WANT_STATIC="ask"
ASSUME_YES=0
START_NOW=1
WARNINGS=()
WALLEYE=0                      # 1 = Walleye (2767's AprilTag program) is on this Pi

# output helpers
if [[ -t 1 ]]; then
    BOLD=$'\e[1m'; GREEN=$'\e[32m'; YELLOW=$'\e[33m'; RED=$'\e[31m'; RESET=$'\e[0m'
else
    BOLD=""; GREEN=""; YELLOW=""; RED=""; RESET=""
fi
step()  { echo; echo "${BOLD}==> $*${RESET}"; }
ok()    { echo "    ${GREEN}OK${RESET}  $*"; }
warn()  { echo "    ${YELLOW}WARNING${RESET}  $*"; WARNINGS+=("$*"); }
fail()  { echo; echo "${RED}${BOLD}FAILED:${RESET} $*"; echo "Full log: $LOG_FILE"; exit 1; }

ask() {  # ask "question" "default" -> echoes the answer
    local question="$1" default="$2" answer=""
    if [[ $ASSUME_YES -eq 1 || ! -t 0 ]]; then
        echo "$default"; return
    fi
    read -r -p "    $question " answer </dev/tty || true
    echo "${answer:-$default}"
}

# steps
parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --team)         TEAM="${2:-}"; TEAM_GIVEN=1; shift 2 ;;
            --static-ip)    STATIC_IP="${2:-}"; WANT_STATIC="yes"; shift 2 ;;
            --no-static-ip) WANT_STATIC="no"; shift ;;
            --yes|-y)       ASSUME_YES=1; shift ;;
            --no-start)     START_NOW=0; shift ;;
            -h|--help)      sed -n '2,/^$/p' "${BASH_SOURCE[0]}"; exit 0 ;;
            *) fail "Unknown option: $1 (see: sudo bash setup_orangepi.sh --help)" ;;
        esac
    done
}

require_root() {
    if [[ $EUID -ne 0 ]]; then
        echo "This installer needs administrator rights; re-running with sudo..."
        exec sudo bash "${BASH_SOURCE[0]}" "$@"
    fi
}

check_system() {
    step "Checking this computer"
    local arch board
    arch="$(uname -m)"
    [[ "$arch" == "aarch64" ]] || fail "This is a $arch computer. Run this on the Orange Pi (aarch64), not a PC."
    board="$(tr -d '\0' </proc/device-tree/compatible 2>/dev/null || true)"
    if [[ "$board" == *rk3588* ]]; then
        ok "Rockchip RK3588 board (Orange Pi 5 family)"
    elif [[ "$board" == *rockchip* ]]; then
        warn "Rockchip board, but not an RK3588. The model must be exported for this chip (prepare_rknn.ps1 -Target ...)."
    else
        warn "Not a Rockchip board ($board). The NPU won't be used; detection will be slow."
    fi
    command -v apt-get >/dev/null || fail "This installer needs a Debian/Ubuntu-based OS (apt-get not found)."
    command -v systemctl >/dev/null || fail "systemd not found; can't set up auto-start."
    [[ -f "$SRC_DIR/webgui.py" ]] || fail "webgui.py is not next to this script. Run it from the copied project folder."
    ok "$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown OS}")"
}

detect_walleye() {
    step "Checking for Walleye (2767's AprilTag program) on this Pi"
    if [[ -f /etc/systemd/system/walleye.service ]] || pgrep -fi '^[^ ]*python[0-9.]* ([^ ]+ )*[^ ]*walleye[^ ]*init\.py' >/dev/null 2>&1; then
        WALLEYE=1
        ok "Walleye found. Testeye will share this Pi without getting in its way:"
        echo "       - runs at LOWER priority than Walleye and isn't pinned to the fast CPU cores"
        echo "       - starts after Walleye and only uses a camera Walleye isn't using"
        echo "       - never changes the network settings (Walleye manages this Pi's IP address)"
        warn "Walleye opens every camera that isn't DISABLED. On Walleye's page (http://<this-pi>:5800) set the camera meant for Testeye to DISABLED, then restart Walleye."
    else
        ok "Walleye isn't installed on this Pi"
    fi
}

load_versions() {
    step "Reading what prepare_rknn.ps1 built"
    RKNN_VERSION=""; ULTRALYTICS_VERSION=""; TARGET=""; IMGSZ=""; QUANTIZE=""
    if [[ -f "$SRC_DIR/pi_runtime/versions.env" ]]; then
        # shellcheck disable=SC1091
        source <(tr -d '\r' <"$SRC_DIR/pi_runtime/versions.env")
        ok "Model built for ${TARGET:-?} at ${IMGSZ:-?} px (${QUANTIZE:-?}), rknn-toolkit ${RKNN_VERSION:-?}, ultralytics ${ULTRALYTICS_VERSION:-?}"
    else
        warn "pi_runtime/versions.env not found. Was prepare_rknn.ps1 run? Using default versions."
    fi
    RKNN_VERSION="${RKNN_VERSION:-2.3.2}"
    if [[ -d "$SRC_DIR/best_rknn_model" ]] && compgen -G "$SRC_DIR/best_rknn_model/*.rknn" >/dev/null; then
        ok "NPU model found: best_rknn_model/"
    elif [[ -d "$INSTALL_DIR/best_rknn_model" ]]; then
        ok "No new NPU model in this folder; keeping the one already installed."
    else
        warn "No best_rknn_model/ folder. The Pi will run best.pt on the CPU (very slow). Run prepare_rknn.ps1 on a PC."
    fi
}

ask_team() {
    step "Team number"
    if [[ ! "$TEAM" =~ ^[0-9]{1,5}$ ]]; then
        fail "Team number must be digits only (got '$TEAM')."
    fi
    ok "Team $TEAM -> roboRIO at 10.$((TEAM / 100)).$((TEAM % 100)).2"
}

check_internet() {
    step "Checking the internet connection (needed to download packages)"
    if curl -fsS --max-time 15 -o /dev/null https://pypi.org/simple/pip/ 2>/dev/null \
       || wget -q --timeout=15 -O /dev/null https://pypi.org/simple/pip/ 2>/dev/null; then
        ok "Internet works"
    else
        fail "No internet. Plug the Pi's Ethernet into a router with internet (not the robot radio) and run again."
    fi
}

install_system_packages() {
    step "Installing system packages (apt)"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >>"$LOG_FILE" 2>&1 || warn "apt-get update had errors (see log); continuing"
    apt-get install -y -qq curl ca-certificates v4l-utils libgl1 libglib2.0-0 python3 python3-venv \
        >>"$LOG_FILE" 2>&1 || fail "apt-get install failed (see $LOG_FILE)."
    apt-get install -y -qq avahi-daemon >>"$LOG_FILE" 2>&1 || true   # for http://<hostname>.local
    ok "curl, v4l-utils, OpenCV libraries"
}

copy_files() {
    step "Copying the program to $INSTALL_DIR"
    mkdir -p "$INSTALL_DIR/calibration/captures" "$INSTALL_DIR/backups"
    if [[ "$SRC_DIR" -ef "$INSTALL_DIR" ]]; then
        ok "Running from $INSTALL_DIR itself; nothing to copy"
        return
    fi

    # Keep a copy of the previous code so an update can be undone.
    if [[ -f "$INSTALL_DIR/webgui.py" ]]; then
        local stamp backup
        stamp="$(date +%Y%m%d-%H%M%S)"
        backup="$INSTALL_DIR/backups/code-$stamp.tar.gz"
        tar -czf "$backup" -C "$INSTALL_DIR" --ignore-failed-read "${CODE_FILES[@]}" best_rknn_model pi_runtime \
            >>"$LOG_FILE" 2>&1 || true
        ok "Previous version backed up to backups/code-$stamp.tar.gz"
        ls -1t "$INSTALL_DIR"/backups/code-*.tar.gz 2>/dev/null | tail -n +6 | xargs -r rm -f || true   # keep 5
    fi

    local f
    for f in "${CODE_FILES[@]}"; do
        if [[ -f "$SRC_DIR/$f" ]]; then install -m 644 "$SRC_DIR/$f" "$INSTALL_DIR/$f"; fi
    done
    if [[ -f "$SRC_DIR/calibration/calibrate.py" ]]; then install -m 644 "$SRC_DIR/calibration/calibrate.py" "$INSTALL_DIR/calibration/calibrate.py"; fi
    if [[ -f "$SRC_DIR/best.pt" ]]; then install -m 644 "$SRC_DIR/best.pt" "$INSTALL_DIR/best.pt"; fi
    if [[ -d "$SRC_DIR/best_rknn_model" ]]; then
        rm -rf "$INSTALL_DIR/best_rknn_model"
        cp -r "$SRC_DIR/best_rknn_model" "$INSTALL_DIR/best_rknn_model"
    fi
    if [[ -d "$SRC_DIR/pi_runtime" ]]; then
        rm -rf "$INSTALL_DIR/pi_runtime"
        cp -r "$SRC_DIR/pi_runtime" "$INSTALL_DIR/pi_runtime"
    fi
    ok "Program files, model and runtime files"

    # Settings + calibration belong to the Pi: never overwrite them.
    local kept=0 copied=0
    for f in "${STATE_FILES[@]}"; do
        if [[ -e "$INSTALL_DIR/$f" ]]; then
            kept=$((kept + 1))
        elif [[ -e "$SRC_DIR/$f" ]]; then
            install -D -m 644 "$SRC_DIR/$f" "$INSTALL_DIR/$f"
            copied=$((copied + 1))
        fi
    done
    if [[ $kept -gt 0 ]]; then ok "Kept the Pi's own settings/calibration ($kept file(s)), not overwritten"; fi
    if [[ $copied -gt 0 ]]; then ok "Copied starting settings/calibration from this folder ($copied file(s))"; fi

    # Let the normal user edit/copy files without sudo; the service itself runs as root.
    if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != "root" ]]; then
        chown -R "$SUDO_USER": "$INSTALL_DIR" 2>/dev/null || true
    fi
}

setup_python() {
    step "Setting up Python $PYTHON_VERSION (first time: a few minutes)"
    export UV_INSTALL_DIR="$INSTALL_DIR/.tools"
    export UV_PYTHON_INSTALL_DIR="$INSTALL_DIR/.python"
    export UV_CACHE_DIR="$INSTALL_DIR/.cache/uv"
    export UV_NO_MODIFY_PATH=1
    UV="$UV_INSTALL_DIR/uv"
    PY="$INSTALL_DIR/venv/bin/python"

    if [[ ! -x "$UV" ]]; then
        if curl -LsSf https://astral.sh/uv/install.sh | sh >>"$LOG_FILE" 2>&1 && [[ -x "$UV" ]]; then
            ok "Installed uv (Python installer)"
        else
            UV=""
            warn "Couldn't install uv; falling back to the system Python"
        fi
    fi

    local need_new=1
    if [[ -x "$PY" ]] && "$PY" -c "import sys; sys.exit(0 if sys.version_info[:2] <= (3, 12) else 1)" 2>/dev/null; then
        need_new=0
    fi
    if [[ $need_new -eq 1 ]]; then
        rm -rf "$INSTALL_DIR/venv"
        if [[ -n "$UV" ]]; then
            "$UV" venv --seed --python "$PYTHON_VERSION" "$INSTALL_DIR/venv" >>"$LOG_FILE" 2>&1 \
                || fail "Could not create the Python environment (see $LOG_FILE)."
        else
            python3 -c "import sys; sys.exit(0 if (3, 8) <= sys.version_info[:2] <= (3, 12) else 1)" \
                || fail "System Python is $(python3 -V 2>&1); the NPU library needs 3.8-3.12. Fix internet access so uv can install Python $PYTHON_VERSION."
            python3 -m venv "$INSTALL_DIR/venv" >>"$LOG_FILE" 2>&1 || fail "python3 -m venv failed (see $LOG_FILE)."
        fi
    fi
    ok "$("$PY" -V) at $INSTALL_DIR/venv"
}

pip_install() {  # pip_install <packages...>
    if [[ -n "$UV" ]]; then
        "$UV" pip install --python "$PY" "$@" >>"$LOG_FILE" 2>&1
    else
        "$PY" -m pip install --disable-pip-version-check "$@" >>"$LOG_FILE" 2>&1
    fi
}

install_python_packages() {
    step "Installing Python packages (first time: 5-15 minutes, ~1 GB)"
    local ultra="ultralytics"
    if [[ -n "${ULTRALYTICS_VERSION:-}" ]]; then ultra="ultralytics==$ULTRALYTICS_VERSION"; fi

    pip_install "$ultra" flask onnxruntime "setuptools<82" \
        || fail "Installing ultralytics/flask failed (see $LOG_FILE)."
    ok "$ultra, flask, onnxruntime"

    if pip_install pyntcore; then
        ok "pyntcore (NetworkTables)"
    else
        warn "pyntcore (NetworkTables) failed to install: the robot will NOT receive detections. See $LOG_FILE."
    fi

    # NPU runtime: same version the model was exported with.
    local pytag wheel=""
    pytag="cp$("$PY" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
    if pip_install "rknn-toolkit-lite2==$RKNN_VERSION"; then
        ok "rknn-toolkit-lite2 $RKNN_VERSION (NPU library)"
    else
        wheel="$(ls "$INSTALL_DIR"/pi_runtime/rknn_toolkit_lite2-"$RKNN_VERSION"-"$pytag"-*.whl 2>/dev/null | head -n1 || true)"
        if [[ -n "$wheel" ]] && pip_install "$wheel"; then
            ok "rknn-toolkit-lite2 $RKNN_VERSION from pi_runtime/"
        else
            warn "rknn-toolkit-lite2 $RKNN_VERSION could not be installed: the NPU model won't load. See $LOG_FILE."
        fi
    fi
}

librknnrt_version() {  # prints the version inside a librknnrt.so, or nothing
    grep -aoE 'librknnrt version: [0-9]+\.[0-9]+\.[0-9]+' "$1" 2>/dev/null | head -n1 | awk '{print $3}' || true
}

install_npu_runtime() {
    step "Checking the NPU driver library (librknnrt.so)"
    local target_lib="/usr/lib/librknnrt.so" bundled="$INSTALL_DIR/pi_runtime/librknnrt.so" have want
    have="$(librknnrt_version "$target_lib")"
    want="$RKNN_VERSION"

    if [[ "$have" == "$want" ]]; then
        ok "librknnrt $have already installed (matches the model)"
        return
    fi
    if [[ ! -f "$bundled" ]]; then
        local url="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v$want/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"
        curl -fsSL --max-time 120 -o "$bundled.tmp" "$url" >>"$LOG_FILE" 2>&1 || true
        if [[ -f "$bundled.tmp" && "$(head -c 4 "$bundled.tmp" | tail -c 3)" == "ELF" ]]; then
            mv "$bundled.tmp" "$bundled"
        else
            rm -f "$bundled.tmp"
        fi
    fi
    if [[ -f "$bundled" && "$(librknnrt_version "$bundled")" == "$want" ]]; then
        if [[ -f "$target_lib" ]]; then
            cp "$target_lib" "$target_lib.bak-$(date +%Y%m%d-%H%M%S)"
        fi
        install -m 755 "$bundled" "$target_lib"
        ldconfig || true
        ok "Installed librknnrt $want (was: ${have:-not installed}; old file backed up next to it)"
    else
        warn "librknnrt is ${have:-missing} but the model needs $want, and the matching file couldn't be found or downloaded. Get librknnrt.so v$want from github.com/airockchip/rknn-toolkit2 (rknpu2/runtime/Linux/librknn_api/aarch64) and copy it to /usr/lib/."
    fi
}

check_npu() {
    step "Testing the NPU with your model"
    local drv=""
    mountpoint -q /sys/kernel/debug || mount -t debugfs none /sys/kernel/debug 2>/dev/null || true
    drv="$(cat /sys/kernel/debug/rknpu/version 2>/dev/null || true)"
    if [[ -n "$drv" ]]; then
        ok "NPU kernel driver: $drv"
    else
        warn "Couldn't read the NPU driver version (/sys/kernel/debug/rknpu/version). Use an Orange Pi OS image with the RKNPU driver."
    fi

    local model
    model="$(ls "$INSTALL_DIR"/best_rknn_model/*.rknn 2>/dev/null | head -n1 || true)"
    if [[ -z "$model" ]]; then
        warn "No .rknn model to test."
        return
    fi
    if "$PY" - "$model" >>"$LOG_FILE" 2>&1 <<'PYEOF'
import sys
from rknnlite.api import RKNNLite
rknn = RKNNLite(verbose=False)
assert rknn.load_rknn(sys.argv[1]) == 0, "load_rknn failed"
assert rknn.init_runtime() == 0, "init_runtime failed (driver / librknnrt version mismatch?)"
rknn.release()
print("NPU test OK")
PYEOF
    then
        ok "Model loads and runs on the NPU"
    else
        warn "The model did NOT load on the NPU (see the end of $LOG_FILE). Usually a librknnrt / toolkit version mismatch."
    fi
}

check_camera() {
    step "Looking for the USB camera"
    local cams
    cams="$(ls /dev/v4l/by-id/usb-*-video-index0 2>/dev/null || true)"
    if [[ -n "$cams" ]]; then
        while read -r cam; do ok "$(basename "$cam")"; done <<<"$cams"
        if [[ $WALLEYE -eq 1 ]]; then
            ok "Testeye will use the first camera Walleye isn't using (the dashboard shows which, or why it's waiting)."
        elif [[ $(wc -l <<<"$cams") -gt 1 ]]; then
            warn "More than one USB camera; the first free one is used. To pick another, add --camera <path> to ExecStart in $SERVICE_FILE."
        fi
    else
        warn "No USB camera found right now. Plug it in; the program finds it automatically, no restart needed."
    fi
}

write_team_setting() {
    [[ -z "$TEAM" ]] && return 0
    local settings="$INSTALL_DIR/webgui_settings.json"
    # The team is a dashboard setting that belongs to the Pi: an update only writes it when
    # --team was given or the Pi has no saved team yet.
    if [[ $TEAM_GIVEN -eq 0 && -f "$settings" ]]        && "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if isinstance(d, dict) and "team" in d else 1)' "$settings" 2>/dev/null; then
        ok "Keeping the team number saved on the Pi (pass --team to change it)"
        return 0
    fi
    # A running copy would later save its own (old) team over this file: stop it first.
    # start_and_verify starts it again (or it starts at the next boot with --no-start).
    if systemctl is-active --quiet testeye.service 2>/dev/null; then
        systemctl stop testeye.service >>"$LOG_FILE" 2>&1 || true
    fi
    "$PY" - "$INSTALL_DIR/webgui_settings.json" "$TEAM" <<'PYEOF'
import json, os, sys
path, team = sys.argv[1], int(sys.argv[2])
try:
    data = json.load(open(path))
    if not isinstance(data, dict):
        data = {}
except Exception:
    data = {}
data["team"] = team
tmp = path + ".tmp"
with open(tmp, "w") as f:
    json.dump(data, f, indent=2, sort_keys=True)
    f.flush(); os.fsync(f.fileno())
os.replace(tmp, path)
PYEOF
    if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != "root" ]]; then
        chown "$SUDO_USER": "$INSTALL_DIR/webgui_settings.json" 2>/dev/null || true
    fi
}

install_service() {
    step "Setting up auto-start at boot"
    local nice_level=-10 after="network-online.target"
    if [[ $WALLEYE -eq 1 ]]; then
        nice_level=5                                   # Walleye's tag tracking comes first
        after="network-online.target walleye.service"  # let Walleye claim its cameras first
    fi
    cat >"$SERVICE_FILE" <<EOF
# Written by setup_orangepi.sh. Re-run the installer instead of editing this by hand.
[Unit]
Description=Testeye vision pipeline
After=$after
Wants=network-online.target

[Service]
WorkingDirectory=$INSTALL_DIR
Environment=PYTHONUNBUFFERED=1
Environment=TESTEYE_TEAM=${TEAM:-2767}
ExecStart=$INSTALL_DIR/venv/bin/python $INSTALL_DIR/webgui.py --port $DASHBOARD_PORT
Restart=always
RestartSec=2
Nice=$nice_level

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable testeye.service >>"$LOG_FILE" 2>&1
    ok "testeye service enabled (starts at every boot, restarts itself if it crashes)"

    cat >"$HELPER" <<'EOF'
#!/usr/bin/env bash
# testeye - shortcuts for the vision service (installed by setup_orangepi.sh)
case "${1:-status}" in
  status)  systemctl --no-pager status testeye; echo; echo "Dashboard: http://$(hostname -I | awk '{print $1}'):5801" ;;
  logs)    journalctl -u testeye -f -n 50 ;;
  restart) sudo systemctl restart testeye && echo "Restarted." ;;
  stop)    sudo systemctl stop testeye && echo "Stopped (it starts again at next boot)." ;;
  start)   sudo systemctl start testeye && echo "Started." ;;
  disable) sudo systemctl disable --now testeye && echo "Stopped and won't start at boot." ;;
  enable)  sudo systemctl enable --now testeye && echo "Started and will start at boot." ;;
  url)     for ip in $(hostname -I); do echo "http://$ip:5801"; done; echo "http://$(hostname).local:5801" ;;
  *)       echo "usage: testeye [status|logs|restart|stop|start|disable|enable|url]" ;;
esac
EOF
    chmod 755 "$HELPER"
    ok "Shortcut command installed: type  testeye  (status, logs, restart, url)"
}

setup_static_ip() {
    [[ -z "$TEAM" ]] && return 0
    [[ "$WANT_STATIC" == "no" ]] && return 0
    if [[ $WALLEYE -eq 1 ]]; then
        step "Fixed address on the robot network"
        ok "Skipped: Walleye sets this Pi's IP address itself (and would erase an extra one)."
        return 0
    fi
    local ip="${STATIC_IP:-10.$((TEAM / 100)).$((TEAM % 100)).11}"
    # Don't take an address another device (e.g. a Walleye Pi) already uses.
    if ! hostname -I 2>/dev/null | tr ' ' '\n' | grep -qx "$ip" && ping -c 1 -W 1 "$ip" >/dev/null 2>&1; then
        warn "Something on the network already answers at $ip (another Pi?), so it wasn't added. Pick a free address: sudo bash setup_orangepi.sh --static-ip 10.27.67.<n>"
        return 0
    fi
    if [[ "$WANT_STATIC" == "ask" ]]; then
        step "Fixed address on the robot network"
        echo "    The robot radio hands out changing addresses. Adding the fixed address $ip"
        echo "    means the dashboard is always at http://$ip:$DASHBOARD_PORT on the robot."
        echo "    (Normal DHCP keeps working too, so home/school networks are unaffected.)"
        local answer
        answer="$(ask "Add fixed address $ip? [Y/n]" "y")"
        [[ "$answer" =~ ^[Nn] ]] && return 0
    fi
    if ! command -v nmcli >/dev/null || ! nmcli -t general status >/dev/null 2>&1; then
        warn "NetworkManager isn't running, so the fixed IP wasn't set. Set $ip/24 on the Ethernet port by hand."
        return 0
    fi
    local con
    con="$(nmcli -t -f NAME,TYPE connection show --active | awk -F: '$2=="802-3-ethernet"{print $1; exit}')"
    if [[ -z "$con" ]]; then con="$(nmcli -t -f NAME,TYPE connection show | awk -F: '$2=="802-3-ethernet"{print $1; exit}')"; fi
    if [[ -z "$con" ]]; then
        warn "No Ethernet connection found in NetworkManager; fixed IP not set."
        return 0
    fi
    if nmcli -g ipv4.addresses connection show "$con" | tr ',' '\n' | grep -q "^ *$ip/"; then
        ok "Fixed address $ip already set on '$con'"
        return 0
    fi
    # Keep DHCP (ipv4.method auto) and ADD the fixed address next to it.
    if nmcli connection modify "$con" ipv4.method auto +ipv4.addresses "$ip/24" >>"$LOG_FILE" 2>&1; then
        nmcli device reapply "$(nmcli -g GENERAL.DEVICES connection show "$con" | head -n1)" >>"$LOG_FILE" 2>&1 \
            || warn "The fixed address takes effect after a reboot."
        ok "Added fixed address $ip on '$con' (DHCP still on)"
    else
        warn "Couldn't add the fixed address (see $LOG_FILE)."
    fi
}

start_and_verify() {
    if [[ $START_NOW -eq 0 ]]; then
        step "Not starting now (--no-start). It will start at the next boot."
        return
    fi
    step "Starting the vision program and checking it (up to 2 minutes)"
    systemctl restart testeye.service
    local status="" i
    for i in $(seq 1 60); do
        sleep 2
        status="$(curl -fsS --max-time 2 "http://127.0.0.1:$DASHBOARD_PORT/api/status" 2>/dev/null || true)"
        if [[ -n "$status" ]] && "$PY" -c 'import json,sys; s=json.loads(sys.argv[1]); sys.exit(0 if s.get("model_path") or s.get("error") else 1)' "$status" 2>/dev/null; then
            break
        fi
        if ! systemctl is-active --quiet testeye.service && [[ $i -gt 5 ]]; then
            break
        fi
    done
    if [[ -z "$status" ]]; then
        warn "The dashboard didn't answer. Look at the log: journalctl -u testeye -n 80"
        journalctl -u testeye -n 25 --no-pager || true
        return
    fi
    sleep 4   # let a few frames go through for the numbers below
    status="$(curl -fsS --max-time 2 "http://127.0.0.1:$DASHBOARD_PORT/api/status" 2>/dev/null || echo "$status")"
    "$PY" - "$status" <<'PYEOF' || true
import json, sys
s = json.loads(sys.argv[1])
G, Y, R, X = "\033[32m", "\033[33m", "\033[31m", "\033[0m"
def line(ok, label, text):
    print(f"    {(G + 'OK' if ok else Y + 'CHECK') + X}  {label}: {text}")
line(not s.get("error"), "Program", s.get("error") or "running")
line(s.get("rknn_mode"), "Model", (s.get("model_path") or "?") + (" (NPU)" if s.get("rknn_mode") else " (CPU - slow!)"))
line(s.get("workers", 0) >= 1, "Inference workers", s.get("workers"))
line(s.get("camera_ok"), "Camera", f'{s.get("frame_size")} @ {s.get("camera_fps")} fps' if s.get("camera_ok") else "not reading (plugged in?)")
line(bool(s.get("hz")), "Update rate", f'{s.get("hz")} Hz')
cal = s.get("calibration", {})
line(cal.get("calibrated"), "Calibration", f'{cal.get("points")} points' if cal.get("calibrated") else "not calibrated yet - use the Calibration page")
r = s.get("robot", {})
line(r.get("connected"), "Robot link", "connected" if r.get("connected") else f'not connected ({r.get("where") or "no team"}) - normal if the robot is off')
PYEOF
}

summary() {
    local ip
    echo
    echo "${BOLD}=============================================================${RESET}"
    echo "${BOLD} Testeye is installed.${RESET}"
    echo "${BOLD}=============================================================${RESET}"
    echo " Dashboard (from a laptop on the same network):"
    for ip in $(hostname -I 2>/dev/null); do
        [[ "$ip" == *:* ]] && continue
        echo "     http://$ip:$DASHBOARD_PORT"
    done
    echo "     http://$(hostname).local:$DASHBOARD_PORT"
    echo
    echo " Next steps:"
    echo "   1. Open the dashboard and check the camera picture."
    echo "   2. Calibration page: capture a frame, click the floor marks (README section 8)."
    echo "   3. Put the Pi on the robot; it starts by itself at every boot."
    echo
    echo " Handy commands on the Pi:  testeye status | testeye logs | testeye restart | testeye url"
    echo " Installed in: $INSTALL_DIR      Installer log: $LOG_FILE"
    if [[ ${#WARNINGS[@]} -gt 0 ]]; then
        echo
        echo "${YELLOW}${BOLD} Things to check (${#WARNINGS[@]}):${RESET}"
        local w
        for w in "${WARNINGS[@]}"; do echo "   - $w"; done
    fi
    echo
}

main() {
    parse_args "$@"
    require_root "$@"
    mkdir -p "$(dirname "$LOG_FILE")"
    echo "===== setup_orangepi.sh $(date) =====" >>"$LOG_FILE"
    echo "${BOLD}Testeye Orange Pi installer${RESET}  (log: $LOG_FILE)"

    check_system
    detect_walleye
    load_versions
    ask_team
    check_internet
    install_system_packages
    copy_files
    setup_python
    install_python_packages
    install_npu_runtime
    check_npu
    check_camera
    write_team_setting
    install_service
    setup_static_ip
    start_and_verify
    summary
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
