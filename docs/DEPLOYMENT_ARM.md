# Edge Deployment Preparation — Raspberry Pi 4B (4GB)

> **Status:** Preparation only. No physical Raspberry Pi 4B, camera, lighting rig, or bare PCB samples were available during this software phase. Do not assume laptop x86_64 latency or wheel compatibility transfers unchanged to ARM64.

## 1. Target Platform & OS
- **Target hardware:** Raspberry Pi 4B (4GB RAM) with active cooling/heatsink.
- **Recommended OS:** 64-bit Raspberry Pi OS (aarch64 / Debian Bookworm or newer) with Python 3.11/3.12.
- **Note:** Verify `onnxruntime` and `opencv-python-headless` aarch64 wheel availability on the target OS before locking package versions.

## 2. Runtime installation

Copy the repository runtime, `deployment/`, the quality JSON and the ONNX model. The validation image directory is optional for the dashboard and required for replay. Run these commands from the deployment root.

```bash
uname -m
sh deployment/install.sh
.venv-arm/bin/python deployment/run.py deployment/config.json --verify
sh deployment/launch.sh
```

Expect `aarch64` and verify the CPU session before starting. The installer uses wheels and fails when an appropriate wheel is unavailable for the OS and Python ABI. Check interpreter architecture and Python version first. If using distro OpenCV, use a venv with system site packages and avoid installing a second OpenCV package into it. No GPU, PyTorch or Ultralytics is required.

## 3. Model Deployment & Integrity Check
Copy the exported ONNX models privately to the device (do not publish weights without authorization) and verify SHA-256 checksums:
- `M2_FP32_640.onnx`: `3782070c7063a93bf9d10aaa832e94f738c70ea30ee857066a481436f2268e3a`
- `M2_FP32_800.onnx`: `abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759`
- `M2_FP32_960.onnx`: `f923dd42cb592d678258e70eb68c25294e871f405c023085f9b93ceccbf75fd8`

```bash
sha256sum onnx_export_results/M2_FP32_*.onnx
```

## 4. Configuration and service

Edit `deployment/config.json`. Model, database, replay and quality paths resolve relative to that JSON file. Set the model and corresponding SHA-256, CPU threads, quality mode, optional pixel or normalized ROI and storage budget. Camera configuration defaults to `null`. The dashboard is available on the Pi through `http://127.0.0.1:8000`.

```bash
.venv-arm/bin/python pcb_batch_replay.py --threads 4 batch --input-dir /path/to/images --output-csv results.csv
.venv-arm/bin/python deployment/run.py deployment/config.json --checkpoint
```

The optional `deployment/pcb-inspection.service` assumes a `pcb` account and an installation at `/opt/pcb`. Adapt those values and make the configured storage directory writable by the service account before installing the unit. Use the checkpoint command with the dashboard stopped for maintenance. For retention, stop the server, checkpoint and back up the database and sibling `artifacts/` as a unit. Configure a new database in a fresh directory to rotate storage while keeping the archive.

## 5. Mandatory Future ARM Benchmark Protocol

```bash
PCB_THREADS=4 sh deployment/benchmark.sh onnx_export_results/M2_FP32_800.onnx runtime_data/arm_trial_01
```

Create the output parent directory first and choose a fresh run directory. The script uses 50 validation frames, seed 42, five warmups and SQLite metadata persistence. Use `PCB_VALIDATION_DIR` to name another copy of the same manifest source. Measurements remain local to the board running the script.
Run the same preloaded sample manifest across:
- **Models:** `M2_FP32_640.onnx`, `M2_FP32_800.onnx`, `M2_FP32_960.onnx`, and the three R2 FP32 exports using manufactured PCB inputs.
- **Thread counts:** `1`, `2`, `4`.
- **Protocol:** Warmup runs followed by repeated measured runs; record mean, median, p95 latency, throughput (FPS), sampled RSS (MiB), CPU temperature / throttling (`vcgencmd measure_temp`, `vcgencmd get_throttled`), OS/ORT/OpenCV versions, accuracy verification, and physical camera loop latency separately.
- **Resolution lock:** Select the final edge resolution only after measuring actual ARM resource usage and accuracy tradeoffs.

## 6. Camera diagnostics and troubleshooting

Start with a supported USB or V4L2 capture device. Record the device node with `v4l2-ctl --list-devices` and inspect advertised formats with `v4l2-ctl --list-formats-ext -d /dev/video0`. If unavailable, check the data cable, user permissions and competing camera processes. CSI camera support depends on the capture backend and device exposure in the running OS.

For an authorized physical test, set `"camera": {"index": 0, "width": 1280, "height": 720}` in the deployment configuration. Optional `exposure` and `focus` fields use driver-specific units. Launch the dashboard and select **Capture Physical Camera Frame**. Verify actual resolution in the result, inspect driver warnings, and compare successive frames for exposure, focus and repeatability. On failure, the API reports camera unavailability or an inspection `ERROR`. Set `camera` back to `null` to disable capture. The older research `camera_diagnostics.py` has independent commands and outputs.

If startup fails, verify the configured model path and digest, the quality JSON and database permissions. If replay is unavailable, confirm the validation directory contains supported image files. If the budget is reached, inspect storage status, back up or rotate the store explicitly and keep the original archive.

## 7. Blocked hardware integration
- [ ] Close-focus camera, rigid stand, and controlled diffuse illumination.
- [ ] Representative bare PCB defect and defect-free samples + physical scale calibration.
- [ ] Camera acquisition diagnostics (`camera_diagnostics.py`) and exposure/focus calibration.
- [ ] Physical ROI verification and quality-gate recalibration on real camera frames (replace `synthetic_provisional` advisory thresholds).
- [ ] Physically independent holdout evaluation, board-level false acceptance/rejection, and repeatability testing.

[Physical calibration and evaluation checklist](../HARDWARE_VALIDATION_CHECKLIST.md)


## Private installation for both profiles

With the runtime already at /opt/pcb, mount the private export folder at /mnt/pcb with its repository layout. Run as the installation owner with the pcb service account able to read the files. No datasets or models come from Git.

~~~sh
cd /opt/pcb
r=domain_adaptation_results/R2_onnx_optimization
mkdir -p "$r" onnx_export_results runtime_data
cp -n /mnt/pcb/"$r"/R2_FP32_800.onnx "$r"/
cp -n /mnt/pcb/onnx_export_results/M2_FP32_800.onnx onnx_export_results/
sh deployment/install.sh
.venv-arm/bin/python deployment/run.py deployment/config.json --verify
.venv-arm/bin/python deployment/run.py deployment/r2.json --verify
sh deployment/launch.sh r2.json
~~~

Expected R2 SHA-256 is 4f5369860e3e1d4e1192ad07b2e2affd0ecbd18ddae2483feb45e543a3372b2c. If access fails, check read permission under the actual service account. Stop the manual server before installing the unit. Ensure runtime_data is writable by pcb. The unit defaults to M2. For R2 use a systemd override with [Service] and Environment=PCB_CONFIG=r2.json on separate lines.

~~~sh
sudo install -m 644 deployment/pcb-inspection.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl edit pcb-inspection.service
sudo systemctl enable --now pcb-inspection.service
journalctl -u pcb-inspection.service -n 30
~~~

Use the configured development_only/images directory for optional local R2 replay. For the full protocol use the same private development layout and development_manifest.json under domain_adaptation_results/defectdet_training_readiness. Stop the service and use a fresh writable project copy so the generated docs/r2_benchmark.json does not replace laptop measurements. Provide temporary disk space for both PNGs per image.

~~~sh
PCB_THREADS=4 PCB_VALIDATION_DIR=datasets_real_world/defectdet/training_100/development_only/images sh deployment/benchmark.sh domain_adaptation_results/R2_onnx_optimization/R2_FP32_800.onnx runtime_data/r2_trial01
.venv-arm/bin/python verify_r2_runtime.py
~~~

The first command preloads frames and persists metadata only. The second includes decoding and image storage. Native parity is a workstation-only check. No ARM performance has been measured.
## Continuous inspection and reproducible measurements

Use [HARDWARE_SETUP_GUIDE.md](../HARDWARE_SETUP_GUIDE.md) for USB and CSI installation, private configuration, optical scale measurement and health checks. The installer accepts PCB_CSI=1 to expose the OS Picamera2 package. Camera remains null by default. Set threads, archive_depth, retention and png_compression in the chosen JSON. Use deployment/stability.sh for pinned archival trials in new directories with disk-backed temporary files. This preserves historical laptop evidence. The older benchmark.sh measures preloaded metadata-only replay. Follow [PHYSICAL_VALIDATION_PROTOCOL.md](../PHYSICAL_VALIDATION_PROTOCOL.md) before accepting hardware results.
