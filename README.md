# Resource-Constrained Edge-AI System for Real-Time PCB Micro-Defect Inspection

A software prototype for quality-aware bare-PCB micro-defect inspection using a standalone ONNX Runtime YOLO11n detector (`M2_FP32_800.onnx`), configurable ROI extraction, native-resolution image quality assessment, two-level confidence categorization, SQLite persistence, and a localhost web dashboard.

> **Current Stage:** Verified **software prototype** evaluated on DeepPCB data (laptop x86_64). Physical camera acquisition, lighting rig, bare PCB samples, and Raspberry Pi 4B hardware benchmarking are pending hardware availability.

## Key Features
- **Zero-PyTorch Standalone Runtime:** Uses `onnxruntime`, `opencv-python-headless`, `numpy`, and `psutil` (`requirements_runtime.txt`). No `torch` or `ultralytics` in the inference/dashboard process.
- **Configurable ROI (`pcb_roi.py`):** Manual pixel or normalized ROI with full-image fallback and exact coordinate restoration.
- **Quality-Aware Policy (`pcb_quality.py`):** Computes 8 image quality metrics (Laplacian variance, Tenengrad, grayscale mean/std, dark/bright clipping %, 3×3 median residual noise proxy, P95–P5 dynamic range) with `disabled`, `advisory`, or `enforce` modes.
- **Two-Level Confidence & State Policy (`pcb_inspection.py`):**
  - High confidence (`score > 0.55`) -> `DEFECT_FLAGGED`
  - Review band (`0.25 < score <= 0.55`) or advisory quality warning -> `REVIEW_REQUIRED`
  - Enforced quality rejection -> `REACQUIRE_REQUIRED`
  - Acceptable quality & no detections `> 0.25` -> `NO_DEFECT_DETECTED` (not an electrical pass)
- **Localhost Dashboard & Persistence (`pcb_dashboard.py`, `pcb_storage.py`):** Upload inspection, deterministic validation-set replay simulation, paginated SQLite history, and formula-safe CSV export.

## Prerequisites
- Python 3.12 (or 3.11+)
- Local ONNX model at `onnx_export_results/M2_FP32_800.onnx` (models and datasets are excluded from Git).
- Optional validation dataset at `pcb_group_disjoint_yolo/images/val` for replay/experiments.

### Runtime Setup
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements_runtime.txt
```
*(The original research environment snapshot is preserved in `requirements.txt`.)*

## Usage

### 1. Launch Localhost Dashboard
```bash
python pcb_dashboard.py --host 127.0.0.1 --port 8000 --quality-config quality_gate_results/quality_gate_config.json
```
Open `http://127.0.0.1:8000` in a browser.

### 2. Batch Folder Inspection CLI
```bash
python pcb_batch_replay.py --quality-config quality_gate_results/quality_gate_config.json batch --input-dir path/to/images --output-csv batch_results.csv
```

### 3. Deterministic Dataset Replay Benchmark
```bash
python pcb_batch_replay.py --quality-config quality_gate_results/quality_gate_config.json replay --limit 50 --seed 42 --warmup 5 --output-json benchmark_results/replay_benchmark.json
```
Example measured output (laptop x86_64, 50 validation images, `M2_FP32_800.onnx`, 4 CPU threads, annotation + SQLite logging enabled):
- Engine inference: mean `43.16 ms` (`23.17 FPS` estimated engine throughput)
- End-to-end application: mean `76.33 ms`, p95 `82.82 ms` (`13.09 FPS` measured application throughput)
- Sampled RSS: `263.83–268.57 MiB`

### 4. Run Verification Tests
```bash
python -m unittest discover -s tests -v
```

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Pipeline data flow, state precedence, and HTTP API.
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Image quality robustness, provisional gate calibration, ROI verification, and replay benchmark results.
- [docs/DEPLOYMENT_ARM.md](docs/DEPLOYMENT_ARM.md) — Raspberry Pi 4B (4GB) deployment checklist and ARM benchmark protocol.
- [docs/PROGRESS.md](docs/PROGRESS.md) — Execution log, commands, and blockers.

## Known Limitations
- **Synthetic dataset only:** DeepPCB contains 0 defect-free validation images; board-level false rejection cannot be measured yet.
- **Provisional quality gate:** `quality_gate_results/quality_gate_config.json` is kept in `advisory` mode (`synthetic_provisional`) because DeepPCB group shifts lowered leave-one-group-out clean acceptance to 81.0%. Physical camera recalibration is required before enabling automatic rejection.
- **No physical hardware validation yet:** Camera acquisition, lighting, physical scale calibration, and Raspberry Pi 4B ARM64 benchmarks are blocked until hardware is available.
