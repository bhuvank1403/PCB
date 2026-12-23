# Experimental Results & Verification Summary

## 1. Image Quality Degradation & Detection Robustness (`evaluate_image_quality_robustness.py`)
- **Model:** `onnx_export_results/M2_FP32_800.onnx` (`abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759`), CPU 4 threads, NMS IoU `0.70`, `max_det=300`, seed `42`.
- **Dataset:** 200 group-disjoint validation images (`1,185` annotations across 6 classes: `open` 224, `short` 176, `mousebite` 222, `spur` 179, `copper` 169, `pin-hole` 215).
- **Scale:** 22 conditions × 200 images = 4,400 measured inferences (200 unique source images, 44 threshold evaluations).
- **Mandatory Reproducibility Gate (Clean Baseline):**
  - `conf > 0.25`: `TP=1092, FP=358, FN=93` (`Precision=75.31%, Recall=92.15%, F1=0.8288, F2=0.8821`, `OpenR=89.29%, ShortR=90.34%`). Exact match.
  - `conf > 0.55`: `TP=1039, FP=179, FN=146` (`Precision=85.30%, Recall=87.68%, F1=0.8648, F2=0.8719`, `OpenR=84.82%, ShortR=82.39%`). Exact match.

### Worst Degradations by F2 Drop (`conf > 0.25`)
| Condition | Severity | F2 | F2 Drop (pp) | Open Recall | Short Recall | +FP | +FN | Zero-Det Images |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_noise` | severe (σ=30) | 5.1% | 83.11 | 10.7% | 13.1% | -344 | +1043 | 150 |
| `gaussian_blur` | severe (σ=4) | 8.8% | 79.36 | 0.9% | 4.5% | -155 | +1003 | 39 |
| `motion_blur` | severe (k=21) | 11.4% | 76.82 | 13.4% | 19.9% | +95 | +971 | 14 |
| `gaussian_blur` | moderate (σ=2) | 41.1% | 47.08 | 44.2% | 48.3% | +113 | +625 | 1 |
| `gaussian_noise` | moderate (σ=15) | 43.2% | 44.97 | 62.5% | 61.9% | -238 | +632 | 12 |
| `motion_blur` | moderate (k=11) | 63.3% | 24.93 | 57.1% | 58.0% | -39 | +359 | 0 |
| `low_contrast` | severe (0.25) | 81.1% | 7.07 | 85.7% | 60.8% | -199 | +143 | 1 |

- **Outputs:** `image_quality_robustness_results/robustness_summary.csv` (44 rows), `robustness_per_class.csv` (264 rows), `robustness_per_image.csv` (8,800 rows), `experiment_metadata.json`, and 14 charts (`curve_*_conf_*.png`, `heatmap_f2_drop_conf_*.png`).
- **Limitations:** Synthetic degradations in memory (not measured camera optics/motion); horizontal-only motion blur; DeepPCB contains 0 defect-free validation images.

## 2. Provisional Quality-Gate Calibration (`calibrate_quality_gate.py`)
- **Label:** `unreliable_fn` defined as `add_fn >= 1` relative to paired clean image at `conf > 0.25`.
- **Evaluation:** Leave-one-group-out (LOGO) across groups `44000`, `50600`, `77000` (all variants of a source image kept in the same fold).
- **Out-of-Fold Comparison:**
  - `no_gate`: Coverage `100.0%`, Clean Acceptance `100.0%`, Unreliable Recall `0.0%`, Accepted Recall `71.7%`, Accepted Critical FN `2,517`.
  - `sharpness_only`: Coverage `59.0%`, Clean Acceptance `81.0%`, Unreliable Recall `44.8%`, Accepted Recall `72.7%`, Accepted Critical FN `1,491`.
  - `multi_rule`: Coverage `44.9%`, Clean Acceptance `81.0%`, Unreliable Recall `68.3%`, Accepted Recall `78.5%`, Accepted Critical FN `982`.
- **Finding & Decision:** `multi_rule` substantially outperforms `sharpness_only` (especially on `gaussian_noise`, which raises Laplacian/Tenengrad sharpness). However, baseline sharpness/contrast shifts across the 3 DeepPCB groups reduce OOF clean acceptance to `81.0%`. Therefore, `quality_gate_results/quality_gate_config.json` is kept in **`advisory`** mode (`status: "synthetic_provisional"`), requiring recalibration on physical camera captures before enabling automatic `enforce` rejection.
- **Outputs:** `quality_gate_results/logo_fold_comparison.csv`, `policy_comparison_oof.csv`, `provisional_per_image_decisions.csv`, `risk_coverage_curve.png`, `quality_gate_config.json`.

## 3. Historical ROI & Non-Square Input Verification
- **Canvas ROI Equivalence:** 3 synthetic canvases (`landscape_odd` 1023×751, `portrait_odd` 721×983, `square_padded` 800×800) with pasted DeepPCB images achieved `0.0 px` max box difference and `0.0` max score difference after coordinate restoration.
- **Ultralytics Non-Square Agreement (`rect=False, imgsz=800, conf=0.25, iou=0.70`):**
  - `portrait_480x640`: 3 detections, min IoU `0.999996`, max score err `4.77e-7`.
  - `landscape_640x480`: 8 detections, min IoU `1.000000`, max score err `1.61e-6`.
  - `odd_639x479`: 10 detections, min IoU `0.987443`, max score err `3.43e-6`. The historical floating-padding explanation was superseded by the effective gain comparison below.
  - `odd_511x613`: 9 detections, min IoU `0.994492`, max score err `2.50e-6`.
- **Output:** `roi_verification_results/roi_verification_report.json`.

## 4. Measured Replay Benchmark (`pcb_batch_replay.py`)
- **Setup:** 50 validation images (`seed=42`, 5 warmup runs), `M2_FP32_800.onnx`, CPU 4 threads, `advisory` quality gate, annotation rendering + SQLite logging enabled (`benchmark_results/replay_benchmark.json`).
- **Results (Laptop x86_64):**
  - Engine inference: mean `43.16 ms`, median `42.75 ms`, p95 `47.77 ms` (`23.17 FPS` estimated engine throughput).
  - Quality metrics: mean `10.93 ms`, p95 `11.92 ms`.
  - End-to-end application: mean `76.33 ms`, median `75.87 ms`, p95 `82.82 ms` (`13.09 FPS` measured application throughput).
  - Sampled RSS: `263.83–268.57 MiB` (mean `267.34 MiB`).

## 5. Preserved Negative & Tradeoff Research Results
- **ECC Alignment:** Improved correlation on test pairs but reduced detection AP95 (`80.55% -> 72.84%`) and added `214.65 ms` latency; excluded from default pipeline.
- **Rotation-Aware Training (M3):** Improved severe geometric robustness (`56.31% -> 58.56%`) at the cost of clean AP95 (`74.49% -> 66.04%`); preserved as experimental alternative, M2 remains primary.
- **INT8 QDQ Quantization:** Achieved ~69–70% file size reduction but increased laptop CPU latency (`+76.77%` to `+80.19%`) and RSS; preserved for future ARM evaluation only.

## 6. Hardening verification

The installed reference and hardened engine subtract the same integer left/top padding. The short side's effective resize gain is the rounded resized length divided by the original length. Using that gain improves 639×479 agreement to 0.999998093 IoU with 0.000061 px maximum coordinate error and identical detection count. The four cases cleared the 0.99 test threshold. Exact clean ground-truth metrics matched the stored per-image counts for all 200 images. All 331 detections in the paired 50-image replay matched exactly. [ROI results](../roi_verification_results/hardening_roi_report.json) · [Detection agreement](../benchmark_results/hardening_agreement.json)

All 200 clean validation images have median residual noise proxy zero. Clean-sample quantiles in calibration therefore offer a zero cutoff. Texture, compression and sensor noise can move this statistic on camera data. Retain advisory mode and estimate its performance on independent physical captures before any enforcement.

Fresh Windows replay measured 118.95 ms before hardening and 119.91 ms after. The observed maximum RSS changed from 269.07 to 265.62 MiB. Stage measurements and interpretation are in the [final hardening report](../FINAL_SOFTWARE_HARDENING_REPORT.md).

## Phase 2 roadmap for manufactured green PCB inspection

- [x] Research external releases and verify which documented stages match the deployment objective.
- [x] Replay frozen M2 with isolated preprocessing and evaluation on the existing binary control. Reproduce both historical operating thresholds and preserve the deployment assets.
- [ ] Acquire DefectDet and establish mask, finish, board family and unit provenance. Acquire PCB-Defect v2 and DsPCBSD+ or PCB-IND as exposed-copper controls.
- [ ] Audit external pixels, ground truth, duplicates, similarity and overlap. Collect or license independently identified, defect-annotated green boards and verified good boards.
- [ ] Lock target board-family splits and compare full-frame raw, dev-selected preprocessing and tiling. Report score uncertainty, open/short recall, board false alarms and edge resource costs.
- [ ] Compare same-architecture transfer learning only if the frozen target baseline misses its agreed acceptance criteria. Evaluate mixed and stage-specific training on the same target designs if justified.
- [ ] Profile capture-to-decision on native Raspberry Pi hardware and verify optical coverage using calibrated optics and externally adjudicated physical defects.

[Dataset audit](../REAL_WORLD_DATASET_AUDIT.md) · [Frozen baseline report](../DOMAIN_ADAPTATION_BASELINE_REPORT.md) · [Training plan](../REAL_WORLD_TRAINING_PLAN.md)


## Manufactured PCB follow-up

R1 used generic YOLO11n initialization. R2 transferred DeepPCB M2 weights. Both used 199 development images with 957 labels from one linked family, AdamW, 100 epochs, 960 pixels, batch four and seed 42. At 960, five-class R1 versus R2 precision was 83.33% versus 82.20%, recall 83.33% versus 85.09%, and mAP50-95 54.11% versus 50.13%. R2 found two more defects but also produced two more false positives. Its selection is provisional.

Prior R2 CPU export measurements at 640/800/960 gave 34.53/53.48/78.59 ms mean raw inference and 70.64/98.43/99.79% development recall. The middle export preserves much of the in-sample recall at lower cost than 960. No thresholds were fitted in this integration.

R2 at 960 achieved 85.09% five-class recall (97/114), 86.17% shared four-class recall (81/94) and 78.26% short-circuit recall (18/23). The frozen holdout contains only 24 previously explored images from two candidate design families. R2 at 800 achieved 98.43% development recall in-sample. Generalization at 800 remains unverified. There is no verified defect-free board cohort. Independent physical PCB validation is necessary. Optical inspection cannot detect every electrical or hidden defect.

See [integrated laptop timing](r2_benchmark.json) and [development parity](r2_parity.json).
