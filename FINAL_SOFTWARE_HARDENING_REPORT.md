# Final software hardening report

## Executive summary

The existing ONNX Runtime inspection system was hardened in place at Git baseline `97505b5` on `main`. The odd-size reference comparison now clears the 0.99 IoU requirement. All 200 clean validation images reproduced the saved per-image ground-truth counts at both confidence thresholds. The runtime is ready for controlled Windows software trials and supervised physical integration. Production acceptance and Raspberry Pi performance remain pending physical validation.

| Workstream | Status | Evidence |
| --- | --- | --- |
| Starting baseline | COMPLETE | Clean `main`, 8/8 existing tests, historical artifact inspection and a fresh before replay |
| Geometry and model agreement | COMPLETE | 4 reference comparisons, 3 canvas checks, 200 clean validation images |
| Backend hardening | PARTIAL | Bounded workers, shared inspection operation lock, strict requests, connection cleanup, quota and rollback. Driver/inference deadlines and crash-orphan reconciliation remain open |
| Local dashboard | COMPLETE | HTTP integration, JavaScript check and headless Edge interaction workflow |
| Advisory quality gate | COMPLETE | Configuration validation and mode tests. Physical calibration is BLOCKED |
| Automated software verification | COMPLETE | 19/19 tests and both research checks. Long-running load and accessibility coverage remain limited |
| Laptop performance reproduction | COMPLETE | 50-image paired replay with identical detections. Baseline SQLite commit time was unavailable as a separate metric |
| ARM deployment package | COMPLETE | Windows integrity check and shell syntax checks. Package execution and profiling on ARM64 are BLOCKED |
| Physical camera, calibration and PCB validation | BLOCKED | Raspberry Pi, camera, optics, illumination and labeled boards required |
| Documentation and reproducibility | COMPLETE | Operating commands, API, evidence and hardware protocol below |

## Starting baseline and preserved evidence

- The initial worktree was clean at `97505b5`. The original suite passed **8/8** before any edits.
- `onnx_export_results/onnx_export_summary.csv` records 10.762847 MB for the 800 export. The M2 checkpoint has 2,606,098 parameters before layer fusion and 2,598,266 after in-memory layer fusion. The 800 INT8 export is 3.257552 MB and contains 2,598,435 INT8 initializer bytes. FP32 800 remains the deployment candidate.
- `benchmark_results/replay_benchmark.json` records 76.33 ms mean, 82.82 ms p95, 13.09 FPS and 268.57 MiB maximum sampled process RSS on the development laptop.
- `image_quality_robustness_results/robustness_per_image.csv` contains 22 conditions. The historical ROI report records 0.987443 minimum IoU for 639×479.

## Root causes and fixes

- The inverse transform divided both axes by the nominal aspect-preserving resize gain. The integer resize makes the effective gain differ on the shorter axis. The installed Ultralytics `scale_boxes` derives its gain independently for each rounded side. Runtime now uses `rounded_width / original_width` and `rounded_height / original_height`. It subtracts the actual integer left/top border before dividing and clips each axis to the continuous image extent. ROI restoration adds the integer crop origin and clips to the full image. Pixel padding and the model tensor are unchanged.
- The dashboard used the deprecated CGI parser, coerced replay inputs and accepted ambiguous body framing. It now checks multipart structure and field uniqueness, checks image dimensions before OpenCV decode, validates replay parameters, rejects invalid lengths and bounds connection workers. It binds to loopback and validates Host and Origin. Upload, camera and replay calls share a nonblocking operation lock.
- History interpolated stored strings into HTML and had an unbounded next button. It now renders text with DOM APIs, disables page controls at the corresponding boundaries and filters through parameterized SQL. CSV protects cells with formula prefixes including leading whitespace.
- Storage could leave image files on failed inserts and SQLite handles were left to garbage collection. Failed transactions clean up newly written artifacts and connections close explicitly. Dashboard quota warnings start at 80% and writes are refused at the configured budget. An explicit WAL checkpoint is available while retaining existing records. A hard process crash between file creation and commit can leave an orphan. SQLite page allocations can also overshoot the budget by one accepted record.
- The quality configuration accepted malformed values and silently discarded unknown threshold names. Startup validates ranges, names and mode. The advisory default and existing calibrated thresholds are preserved.

## Verification results

[Software verification](SOFTWARE_VERIFICATION_REPORT.md) lists commands and scope. The end-to-end HTTP test exercised upload, replay, history, export and image retrieval against a temporary SQLite store. Headless Edge verified model health, empty history, file preview, ROI, upload, annotated artifact retrieval, image zoom, replay, stored analytics, history filtering and CSV. Physical camera interaction and extended visual/accessibility testing remain pending. The camera mock verified timestamped acquisition, source labeling and resource release.

| Reference input | Matching detections | Minimum IoU | Maximum absolute coordinate error |
| --- | ---: | ---: | ---: |
| 480×640 | 3 | 0.999995708 | 0.0001221 px |
| 640×480 | 8 | 1.000000000 | 0 px |
| 639×479 | 10 | 0.999998093 | 0.0000610 px |
| 511×613 | 9 | 0.999997556 | 0.0000305 px |

Across the four cases the largest score difference was 0.00000343. Three embedded ROI crops reproduced their original detections with zero box and score difference after offset restoration. On the 50-image replay, all 331 detections matched the baseline exactly for class, score, box and band. All 50 inspection states were `DEFECT_FLAGGED` in both runs. Clean ground truth matched the saved per-image counts at 0.25 (1,092 TP, 358 FP, 93 FN) and at 0.55 (1,039 TP, 179 FP, 146 FN). [ROI evidence](roi_verification_results/hardening_roi_report.json) · [Validation evidence](benchmark_results/hardening_agreement.json)

## Laptop performance

Both local runs used 50 validation images in seed-42 order, 5 warmup calls, four CPU threads, annotations, and SQLite metadata logging. Decoded frames were preloaded. PNG persistence and HTTP time were outside the benchmark. RSS samples are process resident memory measured once per frame, in MiB.

| Metric | Historical | Fresh before | After | After minus fresh before |
| --- | ---: | ---: | ---: | ---: |
| Application mean (ms) | 76.33 | 118.95 | 119.91 | +0.95 |
| Application median (ms) | 75.87 | 110.06 | 115.28 | +5.22 |
| Application p95 (ms) | 82.82 | 158.63 | 149.51 | −9.12 |
| Application FPS | 13.09 | 8.40 | 8.34 | −0.07 |
| Maximum sampled RSS (MiB) | 268.57 | 269.07 | 265.62 | −3.45 |
| Inference mean (ms) | 43.16 | 61.83 | 72.45 | +10.62 |

| Stage mean (ms) | Fresh before | After |
| --- | ---: | ---: |
| Preprocessing | 7.12 | 8.35 |
| ROI | 0.51 | 0.58 |
| Quality | 18.85 | 20.57 |
| Postprocessing | 0.98 | 1.18 |
| Rendering | 1.94 | 2.31 |
| SQLite persistence | unavailable directly | 12.29 |

The fresh runs were slower than the historical record. Within the fresh pair, mean latency increased about 0.8%, median increased 4.7% and p95 decreased about 5.7%. The backend overhead attributable solely to the code changes cannot be separated from host variability with this pair. Most of the observed stage increase was within ONNX inference. [Fresh before](benchmark_results/hardening_before.json) · [Fresh after with stage statistics](benchmark_results/hardening_after.json)

## Quality gate and hardware blockers

The saved leave-one-group-out multi-rule results were 81.0% clean acceptance, 68.3% unreliable-image recall and 44.9% coverage. The noise proxy is the median absolute pixel residual after a 3×3 median filter. All 200 original validation images had a zero proxy, so calibration quantiles also gave zero. A cutoff of zero flags any nonzero median residual. Texture and sensor noise can change this distribution. The validation set and synthetic distortions cannot establish performance on physical boards or a safe automatic reject policy. [Quality comparison](quality_gate_results/policy_comparison_oof.csv) · [Hardware checklist](HARDWARE_VALIDATION_CHECKLIST.md)

## Deployment, commands and change inventory

- Launch from the Windows repository root with `.\.venv\Scripts\python.exe pcb_dashboard.py`. The dashboard listens on `127.0.0.1:8000`.
- On the Pi, use the runtime wheel requirements, `install.sh`, `run.py --verify`, `launch.sh`, `config.json`, `benchmark.sh` and optional systemd unit in `deployment/`. `run.py --checkpoint` provides explicit WAL maintenance. Exact commands and camera troubleshooting are in [deployment instructions](docs/DEPLOYMENT_ARM.md).
- Modified runtime files are `pcb_inference_engine.py`, `pcb_roi.py`, `pcb_inspection.py`, `pcb_dashboard.py`, `pcb_storage.py`, `pcb_batch_replay.py`, `pcb_quality.py` and `requirements_runtime.txt`. Updated `verify_roi_nonsquare.py`, root README, `config.example.json` and the four requested docs.
- Added `pcb_camera.py`, `tests/test_pcb_unit.py`, `verify_hardening_validation.py`, `verify_dashboard_browser.py`, `deployment/`, the three reports/checklists and separately named ROI and benchmark evidence. Run `git diff --stat` for tracked edits and `git status --short` for added files.
- All three FP32 exports matched the saved hashes and ran one validation-image inference on the laptop. The 800 SHA-256 is `abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759`. The clean replay validated all 200 validation image/label pairs containing 1,185 annotations. No model, dataset or historical result file was edited during the work. A full byte-level hash comparison of all dataset splits was outside this verification.
- No Git commit or push was performed. [Exact verification commands](SOFTWARE_VERIFICATION_REPORT.md)
