# Software completion | 23 December 2026

Baseline a2ca4c9. Windows x86-64 prototype. The following statuses cover software evidence separately from hardware acceptance.

| Requirement | Status | Evidence |
|---|---|---|
| Existing work and frozen evaluation preserved | COMPLETE | No training, model replacement, holdout rerun or history migration |
| Engine and model configurations | COMPLETE | Six FP32 exports checked at 640, 800 and 960 |
| Inspection, quality and confidence | COMPLETE | Both 800 profiles exercised, R2 review-only detections |
| Storage compatibility, analytics and CSV | COMPLETE | Reopened mixed database and checked stored labels and hashes |
| Dashboard and model selection | COMPLETE | Both Edge workflows, startup-only choice, busy and unavailable paths tested |
| Algorithm and review documentation | COMPLETE | [Algorithms](docs/ALGORITHMS.md), [Review 3](docs/REVIEW_3_CONTENT.md) |
| Automated regression and numerical parity | COMPLETE | Results below |
| Laptop application benchmark | COMPLETE | [Timing and manifest](docs/r2_benchmark.json) |
| ARM deployment preparation | COMPLETE | Both configurations verified locally, three shell scripts syntax checked |
| Native Pi, physical camera and independent board trials | BLOCKED | [Hardware checklist](HARDWARE_VALIDATION_CHECKLIST.md) |

## Since Review 2

The project progressed from group-disjoint DeepPCB training, robustness and optimization to manufactured PCB adaptation and dual-profile operation. The current integration reuses ROI, quality measurement, replay, camera and persistence modules. No new training or holdout evaluation was performed.

R1 used generic YOLO11n initialization. R2 transferred DeepPCB M2 weights. Both used 199 development images with 957 labels from one linked family, AdamW, 100 epochs, 960 pixels, batch four and seed 42. At 960, five-class R1 versus R2 precision was 83.33% versus 82.20%, recall 83.33% versus 85.09%, and mAP50-95 54.11% versus 50.13%. R2 found two more defects but also produced two more false positives. Its selection is provisional.

Prior R2 CPU export measurements at 640/800/960 gave 34.53/53.48/78.59 ms mean raw inference and 70.64/98.43/99.79% development recall. The middle export preserves much of the in-sample recall at lower cost than 960. No thresholds were fitted in this integration.

Sources include domain_adaptation_results/defectdet_training_100/R1_R2_TRAINING_REPORT.md, defectdet_holdout_evaluation/metrics.csv and R2_onnx_optimization/comparison.csv under the same results directory.

## Processing and safety

Startup checks SHA-256, metadata order, static dimensions and FP32 types. R2 800 digest is 4f5369860e3e1d4e1192ad07b2e2affd0ecbd18ddae2483feb45e543a3372b2c. M2 outputs [1,10,N] for open, short, mousebite, spur, copper and pin-hole. R2 outputs [1,9,N] for open circuit, short circuit, spur, spurious copper and missing pad. N is 13,125 at 800.

Decode image -> extract ROI -> assess quality -> RGB letterbox and normalize -> YOLO11n FP32 CPU -> class-aware NMS at IoU 0.70 -> restore original coordinates -> assign verdict -> render -> SQLite and optional PNGs. The dashboard uses stored names for history and active hash for analytics. No schema change was needed.

ERROR overrides any verdict. Enforced rejection gives REACQUIRE_REQUIRED. M2 scores above 0.55 give DEFECT_FLAGGED. Remaining retained scores above 0.25 or advisory warnings give REVIEW_REQUIRED. R2 has no high band and forces unvalidated advisory quality. Scores are uncalibrated. NO_DEFECT_DETECTED provides no electrical or manufacturing certification.

## Verification

33 baseline tests passed. After fixing intermittent Windows socket resets on early rejection, 37 tests passed three consecutive runs. M2 clean validation on 200 images reproduced TP/FP/FN of 1092/358/93 at 0.25 and 1039/179/146 at 0.55 before and after. Odd and non-square native comparisons passed with maximum corner error 0.000123 px or less and score error below 0.000004.

R2 fused native CPU versus standalone ONNX on the same 50 hash-checked development images yielded 244 versus 244 detections with 244 one-to-one class matches. Max corner difference after mapping back to input space was 0.000123474 px and max score difference 0.000005037, within 0.01 px and 0.0001. [Parity manifest](docs/r2_parity.json).

Headless Edge exercised preview, ROI upload, annotation retrieval, zoom, replay, analytics, history search and CSV with temporary storage. Windows denied the external browser account direct read access to R2. The test server ran under the account with model access and Edge connected over loopback. Check model read access under the launch account. Camera was disabled.

## Integrated laptop measurements

Windows CPUExecutionProvider, four threads, batch one, seed 42, five warmups then 50 development PNGs. Full-frame ROI, native quality, annotation, both PNG writes and temporary SQLite included. Service startup, HTTP and browser excluded. Process samples after each measured frame averaged 237.60 MiB and reached 248.52 MiB. No Torch or Ultralytics imports in the benchmark process. Model size 10,761,924 bytes. Throughput 1.98 inspections/s.

| Stage (ms) | Mean | Median | P95 |
|---|---:|---:|---:|
| read_ms | 72.46 | 72.15 | 116.94 |
| roi_ms | 1.93 | 2.08 | 2.86 |
| quality_ms | 131.66 | 138.27 | 203.90 |
| preprocess_ms | 4.56 | 4.45 | 5.44 |
| inference_ms | 43.42 | 43.02 | 49.64 |
| postprocess_ms | 0.67 | 0.64 | 0.81 |
| draw_ms | 5.87 | 6.24 | 8.54 |
| total_ms | 504.32 | 532.89 | 715.09 |
| storage_ms | 238.83 | 259.55 | 345.09 |

The earlier 53.48 ms R2 figure measured raw inference across 199 development images. The present 43.42 ms session mean reflects another sample and run. No speedup is inferred. Prior M2 hardening replay averaged 119.91 ms with preloaded DeepPCB images and metadata logging. Its workload excluded decoding and PNG persistence. The present storage and quality costs dominate the full application. RSS samples may miss transient peaks.

## Reproduction from the repository root

~~~powershell
.\.venv\Scripts\python.exe deployment/run.py deployment/r2.json --verify
.\.venv\Scripts\python.exe deployment/run.py deployment/r2.json
# Stop with Ctrl+C before switching
.\.venv\Scripts\python.exe deployment/run.py deployment/config.json
~~~

Visit http://127.0.0.1:8000. For Pi installation, private model copies, systemd, camera checks, storage rotation and benchmark commands follow [ARM deployment](docs/DEPLOYMENT_ARM.md).

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe verify_roi_nonsquare.py --output "$env:TEMP/pcb_roi_final.json"
.\.venv\Scripts\python.exe -c "from verify_hardening_validation import verify_clean; print(verify_clean())"
.\.venv\Scripts\python.exe verify_r2_runtime.py
.\.venv\Scripts\python.exe verify_r2_runtime.py --parity
.\.venv\Scripts\python.exe verify_dashboard_browser.py "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" --interactions
.\.venv\Scripts\python.exe verify_dashboard_browser.py "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" --interactions --r2
~~~

## Limitations

R2 at 960 achieved 85.09% five-class recall (97/114), 86.17% shared four-class recall (81/94) and 78.26% short-circuit recall (18/23). The frozen holdout contains only 24 previously explored images from two candidate design families. R2 at 800 achieved 98.43% development recall in-sample. Generalization at 800 remains unverified. There is no verified defect-free board cohort. Independent physical PCB validation is necessary. Optical inspection cannot detect every electrical or hidden defect. No real-time or production readiness claim is supported.

## File inventory

Created this report, deployment/r2.json, docs/ALGORITHMS.md, docs/REVIEW_3_CONTENT.md, docs/r2_benchmark.json, docs/r2_parity.json, tests/test_profiles.py and verify_r2_runtime.py.

Modified README.md, config.example.json, HARDWARE_VALIDATION_CHECKLIST.md, deployment/config.json, deployment/run.py, deployment/pcb-inspection.service, docs/ARCHITECTURE.md, docs/DEPLOYMENT_ARM.md, docs/EXPERIMENTS.md, docs/PROGRESS.md, pcb_inference_engine.py, pcb_inspection.py, pcb_dashboard.py, pcb_storage.py, tests/test_pcb_unit.py and verify_dashboard_browser.py.
