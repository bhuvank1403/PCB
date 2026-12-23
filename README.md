# Resource-Constrained Edge-AI System for Real-Time PCB Micro-Defect Inspection

A software prototype for quality-aware bare-PCB micro-defect inspection using a standalone ONNX Runtime YOLO11n detector (DeepPCB M2 or manufactured PCB R2), configurable ROI extraction, native-resolution image quality assessment, profile-specific review rules, SQLite persistence, and a localhost web dashboard.

> **Current stage:** Hardened software prototype verified on Windows x86_64 with DeepPCB validation and R2 development data. Physical camera acquisition, lighting, bare PCB trials and Raspberry Pi benchmarking await hardware.

[Software completion report](FINAL_SOFTWARE_COMPLETION_REPORT.md) | [Algorithms](docs/ALGORITHMS.md) | [Review 3](docs/REVIEW_3_CONTENT.md)

From the repository root run .\.venv\Scripts\python.exe deployment/run.py deployment/r2.json for manufactured boards. Substitute deployment/config.json for DeepPCB. Open http://127.0.0.1:8000. See [private asset setup](docs/DEPLOYMENT_ARM.md) for the required local exports. Restart to switch profiles. R2 800 is exploratory. Every score above 0.25 requires review and quality thresholds are unvalidated.

[Final hardening report](FINAL_SOFTWARE_HARDENING_REPORT.md) · [Verification commands](SOFTWARE_VERIFICATION_REPORT.md) · [Hardware validation checklist](HARDWARE_VALIDATION_CHECKLIST.md)

## Key Features
- **Standalone CPU runtime.** Uses ONNX Runtime, OpenCV Headless, NumPy, Pillow for image-header checks, and psutil. The research environment is required only for selected verification experiments.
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
python pcb_dashboard.py
```
Open `http://127.0.0.1:8000` in a browser. On Windows PowerShell use `.\.venv\Scripts\python.exe pcb_dashboard.py` to use the existing environment directly. The default quality mode is advisory. Use `python deployment/run.py deployment/config.json` for file-based configuration. The configuration supports model, threads, storage budget, ROI and camera settings.

### 2. Batch Folder Inspection CLI
```bash
python pcb_batch_replay.py --quality-config quality_gate_results/quality_gate_config.json batch --input-dir path/to/images --output-csv batch_results.csv
```

### 3. Deterministic Dataset Replay Benchmark
```bash
python pcb_batch_replay.py --threads 4 replay --limit 50 --seed 42 --warmup 5 --db-path runtime_data/my_replay/history.sqlite --output-json benchmark_results/my_replay.json
```
Historical measured output (laptop x86_64, 50 validation images, `M2_FP32_800.onnx`, 4 CPU threads, annotation + SQLite logging enabled):
- Engine inference: mean `43.16 ms` (`23.17 FPS` estimated engine throughput)
- End-to-end application: mean `76.33 ms`, p95 `82.82 ms` (`13.09 FPS` measured application throughput)
- Sampled RSS: `263.83–268.57 MiB`

The fresh paired replay measured 118.95 ms before and 119.91 ms after hardening, with exactly matching detections. Use a fresh output filename and database for each run. [Comparison and methodology](FINAL_SOFTWARE_HARDENING_REPORT.md)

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
- **Dataset scope.** This validation split has zero defect-free images. DeepPCB uses PCB imagery with prepared defect examples, and the quality experiment adds synthetic corruptions. Validation results cannot establish physical inspection accuracy or board-level false rejection.
- **Provisional quality gate:** `quality_gate_results/quality_gate_config.json` is kept in `advisory` mode (`synthetic_provisional`) because DeepPCB group shifts lowered leave-one-group-out clean acceptance to 81.0%. Physical camera recalibration is required before enabling automatic rejection.
- **No physical hardware validation yet:** Camera acquisition, lighting, physical scale calibration, and Raspberry Pi 4B ARM64 benchmarks are blocked until hardware is available.
