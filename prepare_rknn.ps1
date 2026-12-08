<#
=============================================================================
 Testeye - prepare the vision model for the Orange Pi (run on a Windows PC)
=============================================================================
 Converts best.pt into the Orange Pi NPU format (RKNN) using WSL (Linux on
 Windows), and puts the matching Orange Pi runtime files next to it. After
 this, copy the whole folder to the Pi and run setup_orangepi.sh there.

 HOW TO RUN
   1. Put all the project files in one folder (webgui.py, best.pt, this
      script, setup_orangepi.sh, ...).
   2. Right-click this file -> "Run with PowerShell".
      Or, in a PowerShell window in this folder:
        powershell -ExecutionPolicy Bypass -File .\prepare_rknn.ps1

   First run: installs Linux packages and about 2 GB of Python packages inside
   WSL (10-20 minutes). Later runs take 1-3 minutes.
   Needs internet. If WSL isn't installed yet, the script offers to install it
   (needs admin + a restart; then run the script again).

 OPTIONS (all optional)
   -Model best.pt            model file to convert
   -ImageSize 640            input size baked into the model (multiple of 32;
                             480 or 416 run faster)
   -Int8 -DataYaml C:\path\to\data.yaml
                             INT8: smaller and faster. Needs your training
                             dataset's YAML (its images are used to calibrate).
   -Target rk3588            chip: rk3588 = Orange Pi 5 / 5B / 5 Plus
   -ToolkitVersion 2.3.2     rknn-toolkit2 version (the Pi gets the same one)
   -Distro Ubuntu-24.04      which WSL distro to use (default: first Ubuntu)
   -NoPause                  don't wait for Enter at the end

 Example:  .\prepare_rknn.ps1 -ImageSize 480 -Int8 -DataYaml C:\datasets\robot\data.yaml

 OUTPUT (in this folder)
   best_rknn_model\      the NPU model (the Pi uses this automatically)
   pi_runtime\           versions.env + matching NPU runtime files for the Pi
   prepare_rknn.log      full log of the Linux side
=============================================================================
#>
[CmdletBinding()]
param(
    [string]$Model = "best.pt",
    [int]$ImageSize = 640,
    [ValidateSet("rk3588", "rk3576", "rk3566", "rk3568", "rk3562", "rk2118", "rv1126b",
                 "rv1103", "rv1106", "rv1103b", "rv1106b")]
    [string]$Target = "rk3588",
    [switch]$Int8,
    [string]$DataYaml = "",
    [string]$ToolkitVersion = "2.3.2",
    [string]$PythonVersion = "3.11",
    [string]$Distro = "",
    [switch]$NoPause
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Here
$BuildScript = Join-Path $Here ".wsl_build.sh"
$WindowsLog = Join-Path $Here "prepare_rknn_windows.log"
try { Start-Transcript -LiteralPath $WindowsLog -Force | Out-Null } catch { }

# ---------------------------------------------------------------------------- helpers
function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}
function Write-Ok([string]$Message) { Write-Host "    OK  $Message" -ForegroundColor Green }
function Write-Note([string]$Message) { Write-Host "    $Message" -ForegroundColor Yellow }
function Wait-ForEnter {
    if (-not $NoPause) {
        Write-Host ""
        Read-Host "Press Enter to close" | Out-Null
    }
}
function Exit-Script([int]$Code) {
    try { Stop-Transcript | Out-Null } catch { }
    Wait-ForEnter
    exit $Code
}
function Stop-WithError([string]$Message) {
    Write-Host ""
    Write-Host "FAILED: $Message" -ForegroundColor Red
    Write-Host "(This window's text is also saved in prepare_rknn_windows.log)" -ForegroundColor Yellow
    if (Test-Path -LiteralPath $BuildScript) { Remove-Item -LiteralPath $BuildScript -Force }
    Exit-Script 1
}
function Test-DistroReady([string]$Name, [int]$TimeoutSeconds) {
    # A distro that hasn't finished its first-time setup can make wsl.exe wait forever
    # without showing anything, so try it in the background with a time limit.
    $out = Join-Path $env:TEMP "testeye_wsl_check.txt"
    if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Force }
    $proc = Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", $Name, "-u", "root", "--exec", "echo", "testeye-ready") `
        -NoNewWindow -PassThru -RedirectStandardOutput $out
    if (-not $proc.WaitForExit($TimeoutSeconds * 1000)) {
        try { $proc.Kill() } catch { }
        return "timeout"
    }
    $text = ""
    if (Test-Path -LiteralPath $out) { $text = ([IO.File]::ReadAllText($out)) -replace "`0", "" }
    if ($text -match "testeye-ready") { return "ok" }
    return "failed"
}

# ---------------------------------------------------------------------------- the Linux side
# Runs inside WSL as root. Arguments are positional; "-" means "not set" (Windows
# PowerShell 5.1 silently drops empty-string arguments to programs like wsl.exe).
$LinuxScript = @'
#!/usr/bin/env bash
set -euo pipefail
SRC="$1"; MODEL_PATH="$2"; IMGSZ="$3"; TARGET="$4"; QUANT="$5"; DATA="$6"; TKVER="$7"; PYVER="$8"
LOG="$SRC/prepare_rknn.log"
exec > >(tee -a "$LOG") 2>&1
echo "===== prepare_rknn $(date) ====="

WORK=/root/testeye_rknn_build
VENV=/root/testeye_rknn_venv
export PATH="/root/.local/bin:$PATH" UV_INSTALL_DIR=/root/.local/bin UV_NO_MODIFY_PATH=1
step() { echo; echo "==> $*"; }
fail() { echo; echo "FAILED: $*"; exit 1; }

step "Linux packages (first time only)"
if ! command -v curl >/dev/null || ! dpkg -s libgl1 >/dev/null 2>&1 || ! dpkg -s libglib2.0-0 >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq curl ca-certificates libgl1 libglib2.0-0 >/dev/null || \
        apt-get install -y -qq curl ca-certificates libgl1 libglib2.0-0t64 >/dev/null
fi
echo "    OK"

step "Python $PYVER environment"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null || fail "could not install uv (check the internet connection)"
fi
if [[ ! -x "$VENV/bin/python" ]] || [[ "$("$VENV/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" != "$PYVER" ]]; then
    rm -rf "$VENV"
    uv venv --seed --python "$PYVER" "$VENV"
fi
echo "    OK  $("$VENV/bin/python" -V)"

step "ultralytics + rknn-toolkit2 $TKVER (first time: 10-20 minutes)"
uv pip install --python "$VENV/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    ultralytics "rknn-toolkit2==$TKVER" "setuptools<82" onnx onnxslim onnxruntime
TKV="$("$VENV/bin/python" -c "import importlib.metadata as m; print(m.version('rknn-toolkit2'))")"
ULV="$("$VENV/bin/python" -c "import importlib.metadata as m; print(m.version('ultralytics'))")"
echo "    OK  rknn-toolkit2 $TKV, ultralytics $ULV"

step "Preparing the build folder"
rm -rf "$WORK"; mkdir -p "$WORK"
MODEL_NAME="$(basename "$MODEL_PATH")"
cp "$MODEL_PATH" "$WORK/$MODEL_NAME"
cp "$SRC/export_rknn.py" "$WORK/"
ARGS=(--model "$MODEL_NAME" --target "$TARGET" --imgsz "$IMGSZ")
if [[ "$QUANT" == "8" ]]; then
    # Rewrite Windows paths in the dataset YAML so Linux can find the images.
    "$VENV/bin/python" - "$DATA" "$WORK/data_wsl.yaml" <<'PYEOF'
import os, re, subprocess, sys
import yaml
src, dst = sys.argv[1], sys.argv[2]
data = yaml.safe_load(open(src, encoding="utf-8"))
base = os.path.dirname(os.path.abspath(src))
def to_linux(value):
    value = str(value)
    if re.match(r"^[A-Za-z]:[\\/]", value):
        return subprocess.check_output(["wslpath", "-a", value]).decode().strip()
    return value.replace("\\", "/")
path = data.get("path")
if path in (None, ""):
    data["path"] = base
else:
    path = to_linux(path)
    data["path"] = path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))
for key in ("train", "val", "test"):
    if isinstance(data.get(key), str):
        data[key] = to_linux(data[key])
    elif isinstance(data.get(key), list):
        data[key] = [to_linux(v) for v in data[key]]
yaml.safe_dump(data, open(dst, "w", encoding="utf-8"), sort_keys=False)
print("    dataset root:", data["path"])
PYEOF
    ARGS+=(--quantize 8 --data "$WORK/data_wsl.yaml")
fi

step "Converting $MODEL_NAME to RKNN for $TARGET at ${IMGSZ}px ($([[ "$QUANT" == "8" ]] && echo INT8 || echo FP16))"
cd "$WORK"
"$VENV/bin/python" export_rknn.py "${ARGS[@]}" || fail "the RKNN export failed (see the messages above)"
OUT="$WORK/${MODEL_NAME%.*}_rknn_model"
[[ -d "$OUT" ]] || fail "export finished but $OUT was not created"
ls "$OUT"/*.rknn >/dev/null 2>&1 || fail "no .rknn file in $OUT"

step "Copying the model back to Windows as best_rknn_model"
rm -rf "$SRC/best_rknn_model"
cp -r "$OUT" "$SRC/best_rknn_model"
echo "    OK  $(ls "$SRC/best_rknn_model")"

step "Downloading the matching Orange Pi runtime files into pi_runtime"
mkdir -p "$SRC/pi_runtime"
rm -f "$SRC"/pi_runtime/rknn_toolkit_lite2-*.whl "$SRC/pi_runtime/librknnrt.so"
for py in 3.9 3.10 3.11 3.12; do
    "$VENV/bin/python" -m pip download --quiet --disable-pip-version-check --no-deps --only-binary=:all: \
        --platform manylinux2014_aarch64 --python-version "$py" -d "$SRC/pi_runtime" "rknn-toolkit-lite2==$TKV" \
        >/dev/null 2>&1 || echo "    (no rknn-toolkit-lite2 $TKV wheel for Python $py)"
done
LIB_URL="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v$TKV/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"
if curl -fsSL --max-time 180 -o "$WORK/librknnrt.so" "$LIB_URL" && head -c 4 "$WORK/librknnrt.so" | grep -qa ELF; then
    cp "$WORK/librknnrt.so" "$SRC/pi_runtime/librknnrt.so"
    echo "    OK  librknnrt.so ($(grep -aoE 'librknnrt version: [0-9.]+' "$WORK/librknnrt.so" | head -n1))"
else
    echo "    NOTE: couldn't download librknnrt.so v$TKV; the Pi installer will try again itself."
fi
echo "    OK  $(ls "$SRC/pi_runtime" | wc -l) file(s)"

cat > "$SRC/pi_runtime/versions.env" <<EOF
# Written by prepare_rknn.ps1 - read by setup_orangepi.sh. Don't edit by hand.
RKNN_VERSION=$TKV
ULTRALYTICS_VERSION=$ULV
TARGET=$TARGET
IMGSZ=$IMGSZ
QUANTIZE=$([[ "$QUANT" == "8" ]] && echo int8 || echo fp16)
MODEL=$MODEL_NAME
BUILT="$(date '+%Y-%m-%d %H:%M')"
EOF
echo
echo "LINUX SIDE DONE"
'@

# ---------------------------------------------------------------------------- main
try {
Write-Host "Testeye - prepare the model for the Orange Pi" -ForegroundColor White
Write-Host "Folder: $Here"

# 1. Inputs ------------------------------------------------------------------
Write-Step "Checking the project folder"
$required = @("webgui.py", "homography.py", "robotApi.py", "camera_time.py", "settings.py",
              "export_rknn.py", "setup_orangepi.sh")
$missing = @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Here $_)) })
if ($missing.Count -gt 0) {
    Stop-WithError ("Missing from this folder: " + ($missing -join ", ") + ". Put all project files in the same folder as this script.")
}
if ([IO.Path]::IsPathRooted($Model)) { $ModelPath = $Model } else { $ModelPath = Join-Path $Here $Model }
if (-not (Test-Path -LiteralPath $ModelPath)) {
    Stop-WithError "Model file not found: $ModelPath"
}
if ($ImageSize % 32 -ne 0 -or $ImageSize -lt 64) {
    Stop-WithError "-ImageSize must be a multiple of 32 (for example 640, 480, 416). Got $ImageSize."
}
if ($DataYaml -and -not $Int8) { $Int8 = $true }
if ($Int8) {
    if (-not $DataYaml) { Stop-WithError "-Int8 needs -DataYaml C:\path\to\your\data.yaml (your training dataset)." }
    if (-not (Test-Path -LiteralPath $DataYaml)) { Stop-WithError "Dataset YAML not found: $DataYaml" }
    $DataYaml = (Resolve-Path -LiteralPath $DataYaml).Path
}
Write-Ok ("Model {0}, {1}px, {2}, target {3}" -f (Split-Path -Leaf $ModelPath), $ImageSize, $(if ($Int8) { "INT8" } else { "FP16" }), $Target)

# 2. WSL ---------------------------------------------------------------------
Write-Step "Checking WSL (Linux on Windows)"
$env:WSL_UTF8 = "1"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Stop-WithError "wsl.exe not found. This needs Windows 10 (2004 or newer) or Windows 11."
}
# Windows PowerShell 5.1 turns anything a program prints on stderr into an error when
# errors are set to "Stop", so relax that just for this call.
$ErrorActionPreference = "Continue"
$rawList = & wsl.exe --list --quiet 2>$null
$listCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"
# Keep only real distro names (no spaces); WSL prints help sentences here when nothing is installed.
$names = @($rawList | ForEach-Object { ($_ -replace "`0", "").Trim() } | Where-Object { $_ -match "^[A-Za-z0-9._-]+$" })
$usable = @($names | Where-Object { $_ -notmatch "^docker-desktop" })

if ($listCode -ne 0 -or $usable.Count -eq 0) {
    Write-Note "WSL has no Linux installed on this PC yet."
    $answer = Read-Host "    Install Ubuntu 24.04 in WSL now? Needs administrator rights and a restart. [Y/n]"
    if ($answer -notmatch "^[Nn]") {
        Start-Process -FilePath "wsl.exe" -ArgumentList @("--install", "-d", "Ubuntu-24.04") -Verb RunAs -Wait
        Write-Host ""
        Write-Host "When it has finished:" -ForegroundColor Yellow
        Write-Host "  1. Restart the PC."
        Write-Host "  2. Open 'Ubuntu' from the Start menu once and create a username/password."
        Write-Host "  3. Run this script again."
    } else {
        Write-Host "Install it later with:  wsl --install -d Ubuntu-24.04   (as administrator), then restart."
    }
    Exit-Script 1
}

if ($Distro) {
    if ($names -notcontains $Distro) {
        Stop-WithError ("WSL distro '{0}' not found. Installed: {1}" -f $Distro, ($names -join ", "))
    }
    $UseDistro = $Distro
} else {
    $ubuntu = @($usable | Where-Object { $_ -match "^Ubuntu" })
    if ($ubuntu.Count -gt 0) { $UseDistro = $ubuntu[0] } else { $UseDistro = $usable[0] }
}

Write-Host "    Starting $UseDistro (can take a minute the first time)..."
$ready = Test-DistroReady $UseDistro 120
if ($ready -eq "timeout") {
    Stop-WithError ("WSL distro '{0}' didn't start within 2 minutes. It probably hasn't finished its first-time setup. Open '{0}' from the Start menu, create a username and password when it asks, close that window, then run this script again." -f $UseDistro)
}
if ($ready -ne "ok") {
    Stop-WithError ("WSL distro '{0}' doesn't start. Open '{0}' from the Start menu once to finish its setup (or run, as administrator: wsl --install -d Ubuntu-24.04), restart if asked, then run this script again." -f $UseDistro)
}
& wsl.exe -d $UseDistro -u root --exec bash -c "command -v apt-get >/dev/null"
if ($LASTEXITCODE -ne 0) {
    Stop-WithError ("WSL distro '{0}' doesn't work or isn't Debian/Ubuntu. Open it from the Start menu once to finish its setup, or install Ubuntu: wsl --install -d Ubuntu-24.04" -f $UseDistro)
}
Write-Ok "Using WSL distro: $UseDistro"

function ConvertTo-WslPath([string]$WindowsPath) {
    $out = & wsl.exe -d $UseDistro -u root --exec wslpath -a $WindowsPath
    if ($LASTEXITCODE -ne 0 -or -not $out) { Stop-WithError "Couldn't convert this path for WSL: $WindowsPath" }
    return ([string]($out | Select-Object -First 1)).Trim()
}
$WslHere = ConvertTo-WslPath $Here
$WslModel = ConvertTo-WslPath $ModelPath
if ($Int8) { $WslData = ConvertTo-WslPath $DataYaml; $Quant = "8" } else { $WslData = "-"; $Quant = "16" }

# 3. Run the Linux side ------------------------------------------------------
Write-Step "Building inside WSL (output below; full log in prepare_rknn.log)"
[IO.File]::WriteAllText($BuildScript, ($LinuxScript -replace "`r`n", "`n"), (New-Object System.Text.UTF8Encoding($false)))
$WslBuildScript = ConvertTo-WslPath $BuildScript

$started = Get-Date
& wsl.exe -d $UseDistro -u root --exec bash $WslBuildScript $WslHere $WslModel "$ImageSize" $Target $Quant $WslData $ToolkitVersion $PythonVersion
$buildCode = $LASTEXITCODE
Remove-Item -LiteralPath $BuildScript -Force -ErrorAction SilentlyContinue
if ($buildCode -ne 0) {
    Stop-WithError "The Linux side failed (exit code $buildCode). The messages above and prepare_rknn.log say why."
}

# 4. Make the Pi scripts safe to run --------------------------------------------
# Windows editors / git can turn line endings into CRLF, which breaks bash on the Pi.
Write-Step "Fixing line endings of the Pi scripts"
foreach ($name in @("setup_orangepi.sh", "pi_runtime\versions.env")) {
    $path = Join-Path $Here $name
    if (Test-Path -LiteralPath $path) {
        $text = [IO.File]::ReadAllText($path)
        [IO.File]::WriteAllText($path, ($text -replace "`r`n", "`n"), (New-Object System.Text.UTF8Encoding($false)))
    }
}
Write-Ok "setup_orangepi.sh uses Linux line endings"

# 5. Done ------------------------------------------------------------------------
$minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
$rknnFiles = @(Get-ChildItem -LiteralPath (Join-Path $Here "best_rknn_model") -Filter *.rknn)
if ($rknnFiles.Count -eq 0) { Stop-WithError "best_rknn_model has no .rknn file." }
$versions = Get-Content -LiteralPath (Join-Path $Here "pi_runtime\versions.env") | Where-Object { $_ -match "^[A-Z_]+=" }

Write-Host ""
Write-Host "=============================================================" -ForegroundColor Green
Write-Host " Done in $minutes min. The folder is ready for the Orange Pi." -ForegroundColor Green
Write-Host "=============================================================" -ForegroundColor Green
Write-Host " Model:   best_rknn_model\$($rknnFiles[0].Name)"
foreach ($line in $versions) { Write-Host "          $line" }
Write-Host ""
Write-Host " NEXT: copy this WHOLE folder to the Orange Pi, then run the installer there."
Write-Host ""
Write-Host "   Option A - USB stick: copy the folder onto the stick, plug it into the Pi, then"
Write-Host "              copy it to the Pi's home folder (e.g. ~/testeye_install)."
Write-Host "   Option B - over the network, from this PC (replace <pi-ip>):"
Write-Host "              scp -r `"$Here`" orangepi@<pi-ip>:~/testeye_install"
Write-Host ""
Write-Host "   Then on the Pi (Pi plugged into a network WITH internet):"
Write-Host "              cd ~/testeye_install"
Write-Host "              sudo bash setup_orangepi.sh"
Write-Host ""
Exit-Script 0
}
catch {
    # Anything unexpected: show it and keep the window open instead of vanishing.
    Write-Host ""
    Write-Host ("UNEXPECTED ERROR (line {0}): {1}" -f $_.InvocationInfo.ScriptLineNumber, $_.Exception.Message) -ForegroundColor Red
    Write-Host "Send prepare_rknn_windows.log from this folder to whoever maintains this." -ForegroundColor Yellow
    if (Test-Path -LiteralPath $BuildScript) { Remove-Item -LiteralPath $BuildScript -Force -ErrorAction SilentlyContinue }
    Exit-Script 1
}
