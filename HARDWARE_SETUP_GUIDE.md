# Raspberry Pi 4B commissioning

**BLOCKED for physical execution.** Use 64-bit Raspberry Pi OS, a 4 GB Pi 4B with cooling, a suitable regulated supply, stable storage, a rigid camera mount and diffuse lighting. Connect CSI only with power off. Use a local account with read access to the private project files and write access to runtime_data. Keep the server on loopback.

## Installation

From the private runtime copy at /opt/pcb, use [the model copy instructions](docs/DEPLOYMENT_ARM.md). Retain quality_gate_results/quality_gate_config.json. Select one camera installation, then run verification. No camera opens on startup.

~~~sh
cd /opt/pcb
uname -m
sudo apt update
sudo apt install -y python3-venv v4l-utils
mkdir -p runtime_data
# USB
sh deployment/install.sh
# Alternatively for CSI, use the system Python and system packages
sudo apt install -y python3-picamera2 rpicam-apps
PCB_CSI=1 sh deployment/install.sh
.venv-arm/bin/python -c 'import cv2, numpy, onnxruntime, picamera2'
.venv-arm/bin/python deployment/run.py deployment/config.json --verify
.venv-arm/bin/python deployment/run.py deployment/r2.json --verify
~~~

Expect aarch64. If the CSI import fails, check the distribution Python ABI and NumPy compatibility with system packages. USB needs no Picamera2 import. The installer uses binary wheels. Resolve wheel or system package conflicts on the target before enabling a service.

## Authorized camera checks only

~~~sh
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
v4l2-ctl -d /dev/video0 --list-ctrls
rpicam-hello --list-cameras
~~~

Run only the applicable diagnostics. Ensure the process account has camera access, and stop competing capture programs. Make a fresh local config alongside the shipped JSON. Set BACKEND to usb or csi. The example resolution is a starting request. Choose an advertised mode appropriate for the target feature size.

~~~sh
BACKEND=usb .venv-arm/bin/python - <<'PY'
from pathlib import Path
import json, os
d = json.loads(Path("deployment/r2.json").read_text())
d.update(camera=dict(backend=os.environ["BACKEND"], index=0, width=1920, height=1080),
         threads=4, retention="both", archive_depth=0, png_compression=None)
with open("deployment/local.json", "x") as out:
    json.dump(d, out, indent=2)
PY
.venv-arm/bin/python deployment/run.py deployment/local.json --verify
sh deployment/launch.sh local.json
~~~

Open http://127.0.0.1:8000 on the Pi. Select single capture first. Confirm native dimensions on the original, check a red/blue target, examine driver warnings and compare repeated captures. A configured device remains unverified until capture succeeds. Picamera2 RGB888 supplies BGR byte order for OpenCV per the [Picamera2 manual](https://pip-assets.raspberrypi.com/categories/652-raspberry-pi-camera-module-2/documents/RP-008156-DS-7-picamera2-manual.pdf#page=21). USB drivers differ in manual control support.

Set optional camera fields after measuring the scene. USB exposure and focus use driver units, white_balance requests WB temperature. CSI exposure uses microseconds, focus requests LensPosition and colour_gains is a two-number red/blue pair. Verify actual locks with repeated images and driver diagnostics. Unsupported controls can be declined. Fixed-focus lenses require mechanical setup. Do not treat requested settings as measured values.

For continuous use select **Start continuous**, then **Stop and flush**. Monitor warnings, completed counts and queue status. Capture continues if the browser closes. Stop explicitly before changing profiles. A blocked native driver read can delay shutdown. Resolve device hangs before unattended operation. Review the [storage policy](docs/ARCHITECTURE.md) before enabling depth 2. A 1 GiB budget can fill quickly at full resolution. Stop, checkpoint and archive the database and artifacts together. Never reuse an evidence directory.

## Optical commissioning

Fix the board plane against a keyed fixture and record lens, sensor mode, working distance, aperture, lighting positions and diffuser. Eliminate reflections and shadows before locking focus, exposure and white balance. Put a calibrated grid in the PCB plane. Measure known horizontal and vertical spans in native pixels at the center and corners. Repeat after remounting. For each measurement use the actual lengths and smallest feature of interest.

~~~sh
.venv-arm/bin/python optical_scale.py target.png --pixels "$PX_X" "$PX_Y" --mm "$MM_X" "$MM_Y" --defect-mm "$MIN_MM" --size 800
~~~

Compare native Laplacian variance and Tenengrad across a focus sweep on the same pattern and verify line separation visually. Determine minimum repeatably resolved trace and gap with a measured line-pair target in both orientations. A projected feature near or below one detector pixel may vanish during resizing. Pixel count alone cannot prove detectability. Repeat with a smaller ROI if necessary. Use --roi followed by a quoted JSON object with x, y, width, height and normalized fields. Set the same roi in the launch config for camera inspection. Keep full native originals and check that the ROI covers every relevant site.

## Benchmarks and stability

Use the private development copy only. The pinned files are listed in docs/r2_benchmark.json. Preserve datasets_real_world/defectdet/training_100/development_only/images and domain_adaptation_results/defectdet_training_readiness/development_manifest.json in their project-relative locations. Use a disk-backed directory with space for 110 full PNGs per trial plus SQLite. Stop dashboard activity for isolated tests.

~~~sh
df -h runtime_data
vcgencmd measure_temp
vcgencmd get_throttled
PCB_THREADS=4 PCB_DEPTH=0 PCB_RUNS=2 sh deployment/stability.sh runtime_data/pi_sync_01
PCB_THREADS=4 PCB_DEPTH=2 PCB_RUNS=2 sh deployment/stability.sh runtime_data/pi_async_01
PCB_THREADS=4 PCB_DEPTH=2 PCB_RUNS=100 sh deployment/stability.sh runtime_data/pi_soak_01
~~~

These are repeated fresh-process trials. Also perform a single continuous camera session for the planned operating duration and sample telemetry separately. Use the [physical protocol](PHYSICAL_VALIDATION_PROTOCOL.md). A nonzero get_throttled mask warrants checking current and historical power or thermal flags against [Raspberry Pi diagnostics](https://www.raspberrypi.com/documentation/computers/os.html#vcgencmd). Record before and after values. For systemd follow docs/DEPLOYMENT_ARM.md with PCB_CONFIG=local.json. Verify the service user can access cameras and storage.
