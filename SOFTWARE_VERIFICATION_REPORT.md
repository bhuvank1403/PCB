# Software verification report

Run these commands in PowerShell from the repository root with the existing virtual environment.

```powershell
.\.venv\Scripts\python.exe pcb_dashboard.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_pcb_unit.py -v
.\.venv\Scripts\python.exe verify_roi_nonsquare.py
.\.venv\Scripts\python.exe verify_hardening_validation.py
.\.venv\Scripts\python.exe deployment/run.py deployment/config.json --verify
.\.venv\Scripts\python.exe verify_dashboard_browser.py 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
.\.venv\Scripts\python.exe verify_dashboard_browser.py 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe' --interactions
git diff --check
```

Open `http://127.0.0.1:8000` after launching. Ctrl+C stops the foreground server.

| Category | Result | Scope |
| --- | --- | --- |
| Original suite before editing | PASS | 8/8 |
| Model-free hardening tests | PASS | 11/11 new tests for resize/inverse/clipping, quality config, malformed and oversized requests, body timeout, concurrent requests, inference errors, pagination, filters, export, rollback, budget and mock camera |
| Existing mixed unit/runtime suite after editing | PASS | 8/8 existing tests, including model startup, dashboard, runtime isolation and batch |
| Standalone research verification | PASS | Four geometry cases, three exact crop equivalents and four Ultralytics cases |
| Clean validation and benchmark agreement | PASS | 200 images at two thresholds and 50 identical replay records containing 331 detections |
| FP32 export smoke | PASS | 640, 800 and 960 hashes match export records. First sorted validation image produced 4, 5 and 5 detections respectively |
| Dashboard JavaScript and browser | PASS | Node syntax and Edge health, preview, ROI upload, annotated artifact, zoom, replay, analytics, filtered history and CSV with a temporary profile |
| Deployment smoke | PASS | Windows CPU provider, model integrity and shell syntax |
| Physical camera and PCB evaluation | BLOCKED | Equipment and boards unavailable |
| Native Raspberry Pi runtime and profiling | BLOCKED | Pi and 64-bit Raspberry Pi OS unavailable |
| Retraining and repeated reserved test evaluations | SKIPPED | Excluded by design |

Runtime tests use temporary history stores. Browser verification starts a separate local server with a temporary database and camera disabled. The independent agreement script reads the isolated before-benchmark SQLite file in read-only mode.

## Replay reproduction

The commands below use dedicated folders under the ignored `runtime_data/` tree. Use a fresh folder and output filename for every run. The historical before command was run on `97505b5` before edits. The supplied agreement check expects the original two local evidence paths shown below.

```powershell
.\.venv\Scripts\python.exe pcb_batch_replay.py --threads 4 --quality-config quality_gate_results/quality_gate_config.json replay --limit 50 --seed 42 --warmup 5 --db-path runtime_data/hardening_before/history.sqlite --output-json benchmark_results/hardening_before.json
.\.venv\Scripts\python.exe pcb_batch_replay.py --threads 4 --quality-config quality_gate_results/quality_gate_config.json replay --limit 50 --seed 42 --warmup 5 --db-path runtime_data/hardening_after/history.sqlite --output-json benchmark_results/hardening_after.json
```

The benchmark runner preloads the manifest and saves SQLite metadata without PNGs. In-browser upload/replay writes images and incurs separate HTTP and encode overhead. [Measured results](FINAL_SOFTWARE_HARDENING_REPORT.md)
