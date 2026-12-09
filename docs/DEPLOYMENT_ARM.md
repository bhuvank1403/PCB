# Edge Deployment Preparation — Raspberry Pi 4B (4GB)

> **Status:** Preparation only. No physical Raspberry Pi 4B, camera, lighting rig, or bare PCB samples were available during this software phase. Do not assume laptop x86_64 latency or wheel compatibility transfers unchanged to ARM64.

## 1. Target Platform & OS
- **Target hardware:** Raspberry Pi 4B (4GB RAM) with active cooling/heatsink.
- **Recommended OS:** 64-bit Raspberry Pi OS (aarch64 / Debian Bookworm or newer) with Python 3.11/3.12.
- **Note:** Verify `onnxruntime` and `opencv-python-headless` aarch64 wheel availability on the target OS before locking package versions.

## 2. Runtime Installation (No PyTorch / Ultralytics / CUDA)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements_runtime.txt
```
If `opencv-python-headless` wheel build fails on ARM, use the OS package (`sudo apt install python3-opencv`) with `--system-site-packages` or pin a compatible wheel.

## 3. Model Deployment & Integrity Check
Copy the exported ONNX models privately to the device (do not publish weights without authorization) and verify SHA-256 checksums:
- `M2_FP32_640.onnx`: `3782070c7063a93bf9d10aaa832e94f738c70ea30ee857066a481436f2268e3a`
- `M2_FP32_800.onnx`: `abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759`
- `M2_FP32_960.onnx`: `f923dd42cb592d678258e70eb68c25294e871f405c023085f9b93ceccbf75fd8`

```bash
sha256sum onnx_export_results/M2_FP32_*.onnx
```

## 4. Headless Startup & Dashboard
```bash
# Headless batch inspection
python pcb_batch_replay.py --model onnx_export_results/M2_FP32_800.onnx --threads 4 batch --input-dir /path/to/images --output-csv results.csv

# Localhost dashboard
python pcb_dashboard.py --host 127.0.0.1 --port 8000 --model onnx_export_results/M2_FP32_800.onnx --quality-config quality_gate_results/quality_gate_config.json
```

## 5. Mandatory Future ARM Benchmark Protocol
Run the same preloaded sample manifest across:
- **Models:** `M2_FP32_640.onnx`, `M2_FP32_800.onnx`, `M2_FP32_960.onnx`, and `M2_INT8_QDQ_640.onnx` (candidate).
- **Thread counts:** `1`, `2`, `4`.
- **Protocol:** Warmup runs followed by repeated measured runs; record mean, median, p95 latency, throughput (FPS), sampled RSS (MiB), CPU temperature / throttling (`vcgencmd measure_temp`, `vcgencmd get_throttled`), OS/ORT/OpenCV versions, accuracy verification, and physical camera loop latency separately.
- **Resolution lock:** Select the final edge resolution only after measuring actual ARM resource usage and accuracy tradeoffs.

## 6. Blocked Hardware Integration Checklist
- [ ] Close-focus camera, rigid stand, and controlled diffuse illumination.
- [ ] Representative bare PCB defect and defect-free samples + physical scale calibration.
- [ ] Camera acquisition diagnostics (`camera_diagnostics.py`) and exposure/focus calibration.
- [ ] Physical ROI verification and quality-gate recalibration on real camera frames (replace `synthetic_provisional` advisory thresholds).
- [ ] Physically independent holdout evaluation, board-level false acceptance/rejection, and repeatability testing.
