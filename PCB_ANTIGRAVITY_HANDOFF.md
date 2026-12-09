# PCB inspection — authoritative continuation brief for Antigravity

**Project:** Resource-Constrained Edge-AI System for Real-Time PCB Micro-Defect Inspection  
**Workspace:** `C:\PCB` (Windows PowerShell)  
**Repository:** https://github.com/bhuvank1403/PCB  
**Handoff date:** 2026-12-03  
**Last confirmed Git checkpoint:** `dc6c03e`, branch `main`, successfully pushed; 766 files.  
**Current next task:** image-quality degradation robustness experiment; execution not yet confirmed.  
**Hardware constraint:** no external camera, PCB samples, lighting or edge board currently available for testing. Complete software using existing dataset; do not block on hardware. Raspberry Pi 4B 4GB is intended target, availability must be confirmed later.

## 0. Instructions to the coding agent

Act as the implementation and verification engineer, not merely a planning assistant. Inspect the actual local workspace, reuse existing code and results, implement missing modules, execute tests and experiments, fix failures, and deliver a working software prototype. Do not re-train models or repeat successful experiments unless a reproducibility check fails or an explicit requirement warrants it. Do not invent results, hardware validation, novelty or performance claims. Never overwrite existing model weights, datasets, original labels or previous result directories. Use new versioned output directories if a result already exists; record provenance. Prefer simple, maintainable, testable modules and minimal dependencies. Work autonomously on software-only tasks in the order below, logging each command, failure, fix and actual result in `docs/PROGRESS.md`. If a task cannot proceed, document why, continue independent tasks, and report the blocker. Do not change OS security settings, install global software, delete files, expose secrets, publish artifacts or push Git commits without user authorization. Do not use the remote repository to reconstruct missing local datasets or models: they were deliberately excluded. Do not modify the project's title or core scope.

### Startup / preflight

```powershell
cd C:\PCB
.\.venv\Scripts\Activate.ps1
git status --short
git log -1 --oneline
git remote -v
python --version
python -c "import cv2,numpy,onnxruntime,torch,ultralytics; print(cv2.__version__,numpy.__version__,onnxruntime.__version__,torch.__version__,ultralytics.__version__); print(onnxruntime.get_available_providers()); print(torch.cuda.is_available())"
Get-ChildItem -Name
Test-Path .\onnx_export_results\M2_FP32_800.onnx
Test-Path .\pcb_group_disjoint_yolo\data.yaml
Test-Path .\evaluate_image_quality_robustness.py
```

Inspect the actual source and CSV/JSON schemas before coding. Do not assume files from this brief are present just because they are named. Check model hashes against `onnx_export_results/onnx_export_summary.csv`; verify dataset counts and the group-disjoint split manifest. If the quality experiment is already implemented and completed, validate its reports and continue to quality-gate calibration rather than re-running blindly. If it is partially completed, recover safely or run a new output directory; never label partial results complete. Existing scripts have hardcoded Windows paths; keep them intact and use `Path(__file__).resolve().parent`, CLI parameters or a config in new portable application code.

## 1. Environment and existing assets

- Laptop: Lenovo LOQ, Intel i5-12450HX, RTX 3050 Laptop GPU 6GB, 16GB DDR5; Windows. Existing Python 3.12.10 virtual environment `.venv`.
- Recorded versions: Ultralytics 8.4.177, PyTorch 2.11.0+cu128 (CUDA available), OpenCV 5.0.0, NumPy 2.5.4, ONNX Runtime 1.32.0, ONNX 1.23.2. Verify actual installed versions; do not upgrade the environment gratuitously. `requirements.txt` is a research environment snapshot, not a portable ARM runtime requirements file.
- Runtime stack: OpenCV, NumPy, ONNX Runtime CPUExecutionProvider. Research/verification may additionally use torch, ultralytics, matplotlib, psutil. Standalone inference must not depend on torch or ultralytics.
- Dataset: DeepPCB, source `C:\PCB\DeepPCB\PCBData`. Original YOLO data `pcb_yolo/` (800 train, 200 val, 500 test). Current selected dataset `pcb_group_disjoint_yolo/` (800 train / 200 val / 500 original test). Images are 640×640 in current validation set. Six classes in exact order: 0 open, 1 short, 2 mousebite, 3 spur, 4 copper, 5 pin-hole.
- Current train: 5688 annotations, groups 00041, 13000, 20085, 92000. Validation: 1185 annotations, groups 44000, 50600, 77000. Validation class counts 224,176,222,179,169,215. Zero train-validation group overlap; test shares groups with train/val, so do not call all splits mutually group-disjoint. Original test 500/3140 annotations is historically used by M1 and must not be used for further tuning. No known defect-free validation images.
- Current models: M1 original `runs/pcb_yolo11n_img960/weights/best.pt`; M2 selected `runs/pcb_M2_group_baseline_img960/weights/best.pt`; M3 rotation-aware `runs/pcb_M3_rotation_aware_img960/weights/best.pt`. M2 SHA256 `495193c2bdcf93d1795668f0956d1f891ba8bea9226a25f4a6a530bac01f3a63`; M3 `732c13a20d10c5c97ac226c5ca9db64ca2ebb198083abed6bbe24a4ad13f2f27`. Verify before use.
- Deployment candidates `onnx_export_results/M2_FP32_{640,800,960}.onnx`; INT8 alternatives `onnx_int8_results/M2_INT8_QDQ_{640,800,960}.onnx`. Static batch 1, input `[1,3,S,S]` float32 RGB normalized /255, output `[1,10,N]` where N=8400/13125/18900 respectively. First four channels decoded xywh in model pixels, six class scores, no separate objectness. NMS external. Do not re-export unless missing and provenance can be established.
- `pcb_inference_engine.py`: verified `PCBInferenceEngine(model_path, threads=4, confidence=0.25, iou_threshold=0.7, max_det=300)`, `.predict(BGR_uint8_image)` returns detections Nx6 `[x1,y1,x2,y2,score,class_id]` in original image coordinates and timing dict `preprocess_ms,inference_ms,postprocess_ms,total_ms`; `letterbox`, `decode_predictions`, `calculate_iou`, `class_aware_nms`, `draw_detections`, `CLASS_NAMES`. Verify exact interfaces locally.
- `optimize_confidence_threshold.py`: `load_dataset()` returns records `name,path,ground_truth` (Nx5 xyxy,class); `match_image(detections,ground_truth,threshold)` returns per-class `tp,fp,fn` and prediction count; confidence-ordered same-class one-to-one matching at IoU 0.50; `calculate_metrics(tp,fp,fn)` returns micro precision/recall/F1/F2 and counts.

## 2. Completed research — preserve, do not repeat

These are previously reported measurements, not results independently rerun for this handoff. Inspect corresponding local reports if exact decimals or configuration are needed.

| Work | Verified/reported outcome | Local evidence |
|---|---|---|
| M1 baseline | Original test mAP50 97.8%, mAP50–95 79.0%, P96.7%, R94.5%; not comparable directly to M2 group-disjoint validation | `runs/pcb_yolo11n_img960`, original evaluation outputs |
| Architecture | Fused YOLO11n 2,598,266 params; feature maps P3/P4/P5 at 960: 120×120,60×60,30×30 with 64/128/256 channels | `inspect_model_graph.py`, `inspect_feature_maps.py`, `feature_visualizations/` |
| ECC | Original 500 test pairs mean correlation .94412→.96155; adaptive val alignment .95164→.96950, 214.65ms; detection AP95 80.55→72.84% | `alignment_results/`, `adaptive_alignment_results/`, `alignment_evaluation/` |
| Oracle inverse alignment | Did not improve direct distorted detection AP95; repeated interpolation, clipping and transformed AABB differences are confounds | `oracle_correction_results/` |
| Dataset integrity | 1500 readable; zero exact stem/raw SHA256/decoded pixel duplicates across original splits; near duplicates not excluded | `dataset_integrity_audit/` |
| M1 seen/unseen groups | AP95 78.47% (168 seen test images) vs 80.40% (332 unseen), short recall 92.00 vs 85.04%; unequal group/class difficulty | `group_generalization_results/` |
| M2/M3 controlled ablation | Same generic pretrained YOLO11n, same 50 epochs, imgsz960, batch4, seed42; degrees0 vs12; one seed only | `runs/pcb_M2_group_baseline_img960/`, `runs/pcb_M3_rotation_aware_img960/` |
| Combined geometry M2/M3 | Clean AP95 74.49/66.04%; severe 56.31/58.56%; M3 improves severe robustness but loses clean accuracy | `rotation_robustness_results/` |
| Rotation only M2/M3 | Severe AP95 56.67/60.04%; M2 clean74.49 vs M3 66.04; M2 remains primary | `rotation_only_results/` |
| Resolution study | M2 AP95 at320/480/640/800/960 = 6.23/43.53/67.13/72.38/74.49%; 800 retains ~97% of 960 | `microdefect_resolution_results/` |
| PyTorch vs ONNX | FP32 validation metrics agree to reported precision; raw CPU speedups 1.90×/1.73×/1.56× at640/800/960 | `pytorch_onnx_comparison/` |
| INT8 | ~69–70% file compression, CPU latency increased 76.77–80.19%, RSS increased; no configuration passed all preliminary criteria | `fp32_int8_comparison/`, `onnx_int8_results/` |
| Standalone engine | 150 image checks (same 50 images ×3 sizes), 1119/1119 detections matched reference at IoU≥.99, confidence error≤.001 | `standalone_engine_results/` |
| Confidence sweep | 600 inference instances, 57 operating configs, 342 class evaluations; 800 and960 satisfy preliminary targets at .55, 640 does not at tested thresholds | `confidence_optimization_results/` |

ECC is NOT part of default pipeline. M3 and INT8 are preserved as experimental alternatives, not primary models. Do not claim INT8 is slower universally or that Raspberry Pi will perform the same. Group IDs are not proven independent PCB designs.

### Selected FP32 candidates and actual laptop results

| Size | mAP50 | mAP50–95 | GFLOPs | Model MB | Standalone latency ms | Estimated detection FPS | Sampled RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
|640|90.00%|67.14%|6.4|10.67|37.34|26.78|223.90|
|800|92.60%|72.36%|10.1|10.76|59.58|16.79|258.87|
|960|93.81%|74.47%|14.7|10.88|86.59|11.55|309.09|

Accuracy from full validation at low evaluation confidence, latency from separate 50-image standalone benchmark at .25, CPU 4 threads. FPS excludes camera, drawing and application overhead. RSS includes preloaded images and is sampled, not guaranteed peak. 800 primary laptop balance, 640 efficiency candidate (does not meet all current precision/critical recall criteria), 960 reference. Do not lock edge resolution without ARM benchmark.

### Operating threshold baseline (800 FP32, IoU .50, NMS .70)

| Threshold | TP | FP | FN | Precision | Recall | F1 | F2 | Open recall | Short recall | Images with missed critical defects |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|.25|1092|358|93|75.31%|92.15%|.8288|.8821|89.29%|90.34%|39|
|.55|1039|179|146|85.30%|87.68%|.8648|.8719|84.82%|82.39%|56|

At .55, FP halves but FN rises by 53; keep review detections. Preliminary thresholds P≥85%, open/short recall≥80%, not industrial standards. These are fixed-threshold micro metrics, not Ultralytics mAP or calibrated probabilities. No zero-detection images at either baseline threshold; does not imply all defects detected.

## 3. CURRENT TASK — image quality robustness (implement/run first)

File: `evaluate_image_quality_robustness.py`. The previous assistant supplied this script in chat; it may not have been created or run yet. If absent, implement it using this exact specification. No new dependencies or training. Use existing `PCBInferenceEngine`, `load_dataset`, `match_image`, `calculate_metrics`. Evaluate M2 FP32 800, 4 CPU threads, NMS .70, max_det 300, inference confidence .25, evaluate both .25 and .55 by filtering the same post-NMS predictions (strict `score > threshold`, consistent with engine). Use 200 validation images only. Seed 42. Ten warmup inferences outside measured totals.

### Degradation matrix

| Condition | Mild | Moderate | Severe | Implementation |
|---|---|---|---|---|
| original | — | — | — | unchanged copy, one clean condition |
| gaussian_blur | 1 | 2 | 4 | GaussianBlur automatic kernel, sigmaX/Y given, REFLECT_101 |
| motion_blur | 5 | 11 | 21 | normalized horizontal center-row kernel, filter2D, REFLECT_101 |
| underexposure | .75 | .50 | .25 | pixel multiplier, round/clip uint8 |
| overexposure | 1.25 | 1.50 | 2.00 | pixel multiplier, round/clip uint8 |
| low_contrast | .80 | .50 | .25 | center + factor*(pixel-center), center = original mean grayscale intensity |
| gaussian_noise | 5 | 15 | 30 | add standard-normal noise scaled by sigma, round/clip; stable per-image seed from SHA256 of `42:<filename>` first 8 bytes little endian, same noise realization for severities |
| jpeg_compression | 70 | 40 | 10 | OpenCV JPEG encode/decode with specified quality |

No spatial transform; retain original annotations, check dimensions. Synthetic degradation in memory; do not write thousands of dataset copies. Note JPEG source may already be compressed. Motion blur horizontal only, not representative of all motion. Severity values are controlled synthetic levels, not measured camera conditions.

Quality metrics at original image resolution: grayscale Laplacian variance (CV_64F), mean Sobel gradient squared sum (Tenengrad, CV_32F), grayscale mean, grayscale standard deviation, fraction of pixels <=10 and >=245 in percent, median absolute residual from 3×3 median filter (noise proxy, not sensor noise estimate), P95 minus P5 grayscale dynamic range. Record quality computation latency separately. Noise can raise sharpness estimates. Record all metrics and do not define acceptance thresholds yet.

For each condition, evaluate both confidence levels with one inference per image. For every image and threshold store filename, condition/severity/parameter, threshold, GT count, prediction count, TP/FP/FN, P/R/F1/F2, open/short TP/FP/FN, critical FN, all quality metrics, quality_ms and engine timing. Count images with zero detections, any missed critical defect, and critical-bearing images. Aggregate by sum of TP/FP/FN, not mean per-image metrics. Store per-class metrics and overall metrics, baseline-relative drops in percentage points, additional FP/FN and recall retention. Guard denominator zero. Store group ID or join split manifest for later grouped calibration. Record hashes, versions, seed, configuration, source manifests. Do not alter originals.

**Mandatory reproducibility gate:** clean counts at .25 = (1092,358,93), at .55 = (1039,179,146). If mismatch, stop degradation experiment and investigate engine version, model hash, preprocessing, threshold filtering, NMS, max_det, matching, dataset and precision. Original sweep cached at .001; current engine runs at .25. Score-ordered NMS should preserve higher-threshold detections, but verify rather than assume. Never rewrite expected baseline to make a mismatch pass without documenting cause. Check all 1185 annotations per condition/threshold, `TP+FN=1185`, class totals and prediction count `TP+FP`. Save progress atomically after each completed condition; optionally implement resume with metadata/hash compatibility checks. Use fixed run ID or new directory to avoid accidental overwrite.

Expected outputs in `image_quality_robustness_results/` (or versioned run directory):
- `experiment_metadata.json`, `robustness_summary.csv` (44 rows), `robustness_per_class.csv` (264 rows), `robustness_per_image.csv` (8800 rows), optional progress manifest.
- P/R/F1/F2/open recall/short recall curves vs severity at both confidences (12 PNGs), F2-drop heatmaps (2 PNGs), optional 3 preview pairs per condition (66 images, ignored by Git).
- Terminal final summary ranking worst degradation by F2 drop, critical recall, absolute FP/FN, zero detections. 22 conditions ×200 = 4400 measured inference instances, 200 unique source images, 44 threshold evaluations. Do not report 4400 independent samples.

Run:
```powershell
python evaluate_image_quality_robustness.py
```
Report actual results in `docs/PROGRESS.md` and continue to the next phase. If computation is expensive, run the clean baseline first, then full conditions. Do not silently reduce sample counts or severity levels.

## 4. Quality-aware inspection policy — next after robustness

Goal: route unreliable images to reacquisition/manual review instead of confidently issuing negative verdicts. Quality scores alone do not establish defect detectability. Do not use degradation name/severity, original reference image, labels or detector ground truth as runtime features. Do not claim novelty solely from a quality gate.

Implement `pcb_quality.py` with reusable quality metrics (same code as experiment, shared rather than divergent), finite input validation, explicit calibration configuration and status/reasons. Keep native metric scale consistent; if calculating on standardized ROI dimensions, re-calibrate under that exact policy. Image size/ROI shape and capture optics affect quality values. Avoid applying dataset-derived thresholds automatically to unknown physical capture domain.

Calibration: use per-image experiment results. Analyze each degradation and severity versus absolute misses and paired clean differences. Define unreliable as an explicit engineering label, e.g. additional FN >=1 compared to paired clean at .25 or additional critical FN >=1; report definitions and sensitivity. This label measures degradation-induced misses, not general detector correctness. Evaluate overall absolute misses separately. Split by original group (44000,50600,77000) using leave-one-group-out exploratory evaluation; all variants of an original must remain in the same fold, and tune rule cutoffs using only the other groups. If doing final fit on all 200 sources, report held-out fold metrics separately and label final configuration provisional. Only three groups, previously used for model/threshold decisions, so no independent final holdout. If sample support is weak, report that rather than claiming robust calibration.

Prefer interpretable rules (sharpness minimum, low/high brightness, saturation, contrast, noise proxy) and compare against no gate and simple sharpness-only gate. Never choose arbitrary universal cutoffs (e.g. Laplacian 100) without calibration. Optimize a conservative tradeoff: flag unreliable images while keeping adequate clean acceptance; report coverage, rejection fraction, bad-image detection recall, clean rejection, accepted-subset detection recall/critical misses, and rejected-subset misses. Evaluate workload and risk vs coverage, not just accepted-subset accuracy. Report actual missed defects across all inputs including abstentions separately. Do not count rejected images as successfully detected defects. Include uncertainty via source-level grouped resampling only if justified; do not treat correlated variants as independent observations. If no useful gate emerges, keep quality metrics advisory and require physical calibration before automatic rejection.

Suggested outputs: `quality_gate_results/` with fold assignments, candidate comparison, per-image decisions, risk-coverage curves, `quality_gate_config.json` including feature definitions, scale, provenance, version, and status `synthetic_provisional`. Script `calibrate_quality_gate.py` should consume existing CSVs without re-inference. Test constant/black/white/noisy/blurred frames and invalid input, and ensure no label leakage at runtime. Validate synthetic behavior but do not claim camera readiness.

## 5. ROI and non-square input verification

DeepPCB images are already cropped; do not apply arbitrary ROI extraction to them by default. Implement a manual configurable ROI first (x,y,width,height or normalized bounds with clearly documented rounding), full image fallback for dataset mode, explicit invalid/empty/out-of-bounds handling. On physical input require known positioning and ROI verification; do not invent automatic board localization from unavailable camera data. Optional automatic contour ROI only if separately justified and tested, not required for MVP. Quality metrics should be measured on the actual inspection ROI, not background.

Implement `pcb_roi.py` or equivalent. Restore predicted coordinates by adding ROI offsets after existing engine letterbox inversion, clip to full image, ensure no coordinate mixup. Test odd dimensions, portrait, landscape, square, nonzero offsets, edge boxes, empty detections, ROI clipping/rejection, input immutability. Use synthetic canvases with pasted original PCB images and known exact ROI. Verify cropped ROI equals original pixels exactly; identical detector outputs expected after offset restoration. Include padding and non-square cases and compare standalone output against same-model Ultralytics predict with `rect=False`, conf .25, iou .70, max_det300. Inspect actual Ultralytics preprocessing if mismatch; avoid weakening previous matching tolerances. Use known geometry unit tests in addition to detector agreement. Detection agreement criteria same as previous IoU >=.99, score error <=.001, zero unmatched on comparable inputs; differences due to padding rounding must be investigated. This checks coordinate correctness, not physical localization accuracy. Keep original engine unchanged unless a demonstrated bug requires a documented fix plus regression tests.

## 6. Integrate inspection service and confidence policy

Implement portable `pcb_inspection.py` (or package) wrapping ROI, quality and existing standalone engine. One ONNX session per application process; instantiate once, not every image. Input source abstraction: image upload, batch folder, replay of dataset images, optional future OpenCV camera adapter. All modes share the same processing path. Load model path/config through CLI/env or app settings. Default M2 FP32 800, threads4, NMS .70, max_det300. Retain inference at .25. Use one inference and categorize score >.55 as high, .25<score<=.55 as review. No score <=.25 retained. Confidence scores are not calibrated probabilities.

State policy (explicit, testable):
1. Invalid image, failed ROI, failed model, nonfinite output -> ERROR/REVIEW, never negative pass.
2. If active calibrated quality policy rejects -> REACQUIRE_REQUIRED; do not represent as defect-free; if only provisional/advisory config, display warning, mark unreliable inputs REVIEW_REQUIRED when appropriate. Uncalibrated physical domain must be advisory or require manual review.
3. Any high detection -> DEFECT_FLAGGED, also show intermediate detections; record quality warnings.
4. No high but at least one intermediate -> REVIEW_REQUIRED.
5. No retained detections and acceptable known input -> NO_DEFECT_DETECTED (not PASS, not electrically fault-free).

Document precedence and test all branches including high plus low detections, threshold boundary exactly .25/.55, no predictions, quality rejection, model exception and malformed image. Do not equate a flagged prediction with confirmed defect. Include class counts, bbox in original coordinates, confidence band, quality metrics/reasons, model ID/hash, resolution, stage timings and source metadata. Separate capture/read, quality, ROI, inference, postprocess, drawing, persistence, total latency; report actual wall clock for application, avoid adding overlapping timers. JSON serializable response, no numpy scalars leaking. Annotated images must show legend and state, not obscure defects unnecessarily. Validate on dataset sample, verify direct engine equivalence when full-image ROI and gate disabled.

## 7. Dashboard and persistence (software MVP)

Build a clean responsive web dashboard, preferably Flask with HTML/CSS/JS and SQLite (suggested implementation choice, not previously implemented); alternatively reuse existing framework if found and justify. No external AI APIs, authentication service or cloud requirement. Localhost only by default, no debug mode in deployment. Visual design: restrained white/black/neutral palette, accessible contrast, no neon/AI gradients. Show original and annotated image with accurate boxes, zoom if useful; six class counts, high/review labels, quality metrics and reasons, resolution/model, latency stages, inspection state, history and CSV export. Clear dataset replay vs physical camera labels; do not present simulated FPS as actual camera throughput. No fabricated dashboard stats or placeholder results presented as measurements.

Suggested endpoints: `/` dashboard; `POST /api/inspect` validated image upload; `GET /api/history` paginated; `GET /api/inspection/<id>` details; `GET /api/export` CSV; optional `POST /api/replay` or local replay CLI. Choose route design based on implementation. Enforce upload byte/pixel limit, allowed decoded formats, safe filenames/UUIDs, no arbitrary filesystem paths, reject invalid image and oversized requests, do not expose local path or stacktrace to client. Store uploads/results locally outside static public paths or serve via validated IDs. Do not save unnecessary raw camera frames by default. SQLite parameterized queries, schema version, transaction for inspection and detections, UTC timestamps, safe CSV escaping (prevent spreadsheet formula injection for user text), concurrent access handling. Suggested schema: inspections(id, timestamp, source, source_name, state, model_hash, resolution, quality_status, quality_json, timing_json, original_path, annotated_path, error); detections(inspection_id,class_id,score,x1,y1,x2,y2,band). Use foreign keys. Record errors/rejections as distinct states. Do not hardcode sample results. Keep mutable DB, uploads, generated previews ignored by Git.

Replay: deterministic ordered or seed-controlled subset from current validation folder; optional playback interval, pause/stop, avoid busy loops and duplicate frames. Process single frame at a time, bounded queue if asynchronous; track processed/skipped/dropped explicitly. Benchmark a fixed replay manifest after warmup, measure actual application throughput including selected drawing/logging; separate engine throughput. Batch inspection CLI should export per-image verdict/counts/timing and optionally annotations; handle invalid files individually. Do not use original test set to tune. Provide commands for starting dashboard and replay; validate browser/API flows if local GUI unavailable using automated HTTP tests. Avoid calling a dataset replay live camera.

## 8. Software integration verification and deliverables

Use existing test stack if present; otherwise `unittest` or small self-contained checks with standard library. Tests must cover:
- Engine regression on prior 50-image manifest (only rerun if engine/preprocess changed; otherwise existing evidence sufficient) and non-square/ROI tests.
- Quality metrics and gate logic, invalid input, calibration provenance.
- Two-level confidence policy, threshold boundaries, state precedence, coordinate restoration.
- End-to-end image upload with real existing dataset image, response schema, annotated image generation, persistence/history/export, invalid/oversized input handling.
- Batch/replay with deterministic manifest, no hidden camera requirement, error handling and real timing; resource use sampled explicitly.
- Runtime dependency isolation: no torch/ultralytics import in standalone application process. Verify startup with model absent gives actionable error. Verify portable paths and model hash.

Produce `docs/PROGRESS.md` with completed/pending/blockers and command outputs; `docs/EXPERIMENTS.md` with methods, actual numbers, limitations, plots paths; `docs/ARCHITECTURE.md` with data flow and APIs; `README.md` with accurate project description, setup (separate research/runtime dependencies), local model/dataset prerequisites, run commands, example output from actual execution, known limitations and future hardware work. Include `requirements_runtime.txt` generated based on actually tested compatible runtime packages; no CUDA or training dependencies in it. Add a portable config example; no absolute user path or secrets in public docs. Preserve original `requirements.txt` as historical research snapshot. Provide a simple application launcher or documented CLI. No need to restructure entire repo or move existing research files.

Document negative results (ECC, aggressive rotation augmentation tradeoff, INT8 slowdown) as valid experiments, not failed implementation. Distinguish M1 original test from M2 group-disjoint validation. Do not claim new neural architecture: existing detector is YOLO11n, work is system integration and controlled evaluation. Do not claim publication-level novelty without separate literature verification. Do not claim 100% accuracy from implementation agreement. Do not claim measured physical micro-defect sizes, industrial acceptance, or real-time Pi performance. Final deliverable at this stage is a tested **software prototype**, not completed physical system.

## 9. Deployment preparation (without hardware)

Prepare a deployment checklist and portable runtime package instructions for Raspberry Pi 4B 4GB, preferably 64-bit Raspberry Pi OS; actual Python/ORT/OpenCV ARM wheel availability must be checked against target when available. Do not promise laptop packages install unchanged on ARM. Exported ONNX models already exist; preserve hashes. Include separate runtime install guide, model copy instructions (do not publicly upload weights without permission), configuration, optional headless mode, startup and benchmark script. Do not attempt remote SSH to unavailable hardware. Future ARM benchmark: same preloaded sample manifest, FP32 640/800/960 and INT8 640 candidate, 1/2/4 threads, warmup and repeated measured runs, report mean/median/p95, throughput, RSS, temperature/throttling, OS/provider versions, accuracy verification and actual camera loop latency separately. Choose final resolution/model based on measured resource and accuracy needs, not laptop speed alone.

Future hardware phase (blocked): suitable close-focus camera, rigid stand, controlled diffuse illumination, representative bare PCB defect and defect-free samples, physical scale calibration, known annotations/reference inspection, physically independent holdout, exposure/focus/position calibration, camera acquisition diagnostics, ARM tests, board-level false acceptance/rejection, repeatability under lighting and positioning, real end-to-end throughput. No requirement to buy or configure now. Existing `camera_diagnostics.py` is available but physical execution not confirmed. Dataset contains no defect-free validation samples; cannot estimate board-level false rejection or certify electrical integrity. Physical quality thresholds must be recalibrated on actual imaging setup.

## 10. Git hygiene and final handoff

Current public remote `https://github.com/bhuvank1403/PCB.git`, `main`, last confirmed commit dc6c03e. Existing `.gitignore` excludes `.venv`, datasets, `runs`, weights (`*.pt`, `*.onnx`), camera captures, preview folders, DB files. Extend with application uploads/cache/runtime outputs as appropriate. Keep experiment CSVs, charts, source and docs unless privacy/licensing concerns. Review report metadata for local paths, credentials and personally identifiable information; third-party dataset-derived images require redistribution permission. No models or datasets in Git. Never force-push. User may run after reviewing changes:
```powershell
git status --short
git add <reviewed-files>
git diff --cached --stat
git diff --cached --name-only
git commit -m "Implement quality-aware PCB inspection and software prototype"
git push
```
Do not execute push automatically. Leave clear summary of changed files, tests passed/failed, output paths, exact commands to launch, measured results, decisions and limitations. If user authorizes pushing later, inspect staged contents and sizes first. Keep local excluded artifacts backed up separately.

## 11. Execution order / completion checklist

- [ ] Preflight actual local files, model hash and dataset identity; reconcile current state with this brief.
- [ ] Implement or reuse and complete image quality robustness experiment, baseline gate, 22 conditions and actual reports.
- [ ] Analyze quality metrics and calibrate/evaluate provisional gate using grouped folds; if ineffective keep advisory.
- [ ] Implement ROI and non-square verification; test coordinate restoration.
- [ ] Implement shared inspection service and two-level confidence states with explicit errors/reacquisition.
- [ ] Implement dashboard, SQLite, image upload, batch/replay, history/export.
- [ ] Run software integration tests and measured replay benchmark; fix defects; document actual results.
- [ ] Prepare portable runtime requirements/config and ARM deployment checklist; document limitations.
- [ ] Update README and experimental documentation; review Git changes, leave local changes ready for user-approved commit/push.
- [ ] Hardware camera, Pi and physical PCB validation — explicitly blocked until hardware available, do not fake completion.

**Start executing now from `C:\PCB`. Do not just return another plan. Work through independent software tasks, test each stage, and stop only when the software deliverables are verified or a genuine blocker prevents further progress.**
