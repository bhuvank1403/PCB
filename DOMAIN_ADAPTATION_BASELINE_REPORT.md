# Frozen M2 domain adaptation baseline

**Decision.** Keep original RGB as the external baseline and acquire documented green solder-masked boards before deciding whether preprocessing or transfer learning is required. Green-board and external detection accuracy remain unmeasured. The only scored replay used the previously evaluated binary DeepPCB validation data.

## Protocol

The run used `M2_FP32_800.onnx` (SHA-256 `abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759`) and the production ONNX CPU inference engine with four threads. The variants used identical images and model weights. Group `44000` (50 images, 378 boxes) selected preprocessing polarities and the CLAHE-plus-Otsu variant by F2, then AP50 and mean latency. Groups `50600` and `77000` (150 images, 807 boxes) replayed the locked selections. These groups were already used in historical development and evaluation. Treat the split as an internal diagnostic. Reserve new and independently identified target designs for a final evaluation.

Class-aware NMS used IoU 0.70, with at most 1,000 detections per model call and score >0.001 for AP. AP uses 101 recall points and greedy score-ranked matching per class, with equal weight for classes with ground truth and ten IoU thresholds for mAP@50–95. Fixed-threshold counts use confidence >0.25 and same-class IoU ≥0.50. The project evaluator's policy differs from library COCO defaults for unsupported areas and max detections. Out-of-taxonomy model classes are unscored, and unmatched detections with at least half of their area in explicitly ignored regions are omitted. Zero-annotation and unlabeled images can be profiled. A known-good false-alarm rate requires verified negative labels. The local control had zero verified negatives.

C8 uses native 800 px tiles with nominal 200 px overlap, translates tile predictions into the original coordinate frame, then applies class-aware NMS. On 640×640 control images it uses exactly one tile, so this run does not estimate multi-tile throughput, seam behavior or small-object gains. Apply full-frame resizing with aspect-ratio-preserving letterboxing and compare it to C8 on whole-board target photos. Use native and effective box-size strata and inspect border misses and duplicated boxes before locking the tile policy.

## Measured control results

150 source-domain images. Precision, recall, F1 and F2 are micro-averaged at the fixed operating point. Reported latencies are for sequential laptop replay after image decode, including research preprocessing, tensor preparation, inference and postprocessing. They exclude acquisition, file hashing, visual output and dashboard persistence.

| Variant | Precision | Recall | F1 | F2 | mAP50 | mAP50–95 | TP / FP / FN | FP/image | Mean / median / P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| C1 Original | .739 | .947 | .830 | .896 | .937 | .754 | 764 / 270 / 43 | 1.80 | 59.91 / 57.72 / 83.20 |
| C2 Grayscale | .739 | .947 | .830 | .896 | .937 | .754 | 764 / 270 / 43 | 1.80 | 69.18 / 65.80 / 88.63 |
| C3 CLAHE | .743 | .938 | .829 | .891 | .931 | .700 | 757 / 262 / 50 | 1.75 | 67.18 / 63.21 / 91.36 |
| C4 Otsu | .730 | .942 | .823 | .890 | .936 | .735 | 760 / 281 / 47 | 1.87 | 59.05 / 58.35 / 67.67 |
| C5 Adaptive | .673 | .807 | .734 | .776 | .810 | .531 | 651 / 316 / 156 | 2.11 | 60.05 / 59.23 / 67.96 |
| C6 LAB a* mask | .000 | .000 | .000 | .000 | .000 | .000 | 0 / 0 / 807 | 0.00 | 60.32 / 58.93 / 70.84 |
| C7 CLAHE + Otsu | .730 | .942 | .823 | .890 | .936 | .735 | 760 / 281 / 47 | 1.87 | 75.23 / 70.79 / 107.29 |
| C8 Tiled, one tile | .739 | .947 | .830 | .896 | .937 | .754 | 764 / 270 / 43 | 1.80 | 64.04 / 63.74 / 71.10 |

C1 estimated throughput was 16.69 images/s with 51.28 ms mean ONNX inference and 274.36 MiB maximum frame-sampled RSS. All variants ran sequentially in the same process and measured values reflect allocator reuse, thermals and workload variation. Consequently the C1/C2/C8 latency differences are descriptive. The CSV contains preprocessing and letterbox mean times, per-frame latencies and RSS, and cap-hit indicators. The run measured total variant, letterbox and inference stages separately. These results cannot establish ARM timing. [Run summary CSV](domain_adaptation_results/deep_pcb_reference/results.csv) · [Structured results](domain_adaptation_results/deep_pcb_reference/results.json) · [Per-class CSV](domain_adaptation_results/deep_pcb_reference/per_class.csv)

Across all 200 source images, C1 reproduced historical counts at both operating thresholds. At 0.25 it produced 1,092 TP, 358 FP and 93 FN. At 0.55 it produced 1,039 TP, 179 FP and 146 FN. [Reproduction check](domain_adaptation_results/historical_reproduction.json)

## Failure analysis

- On development data, Otsu F2 was .846 with the selected polarity and .039 inverted. Adaptive F2 was .746 and .061. CLAHE plus Otsu yielded the same fixed-threshold counts as Otsu. There is no source-control gain from combining them.
- The binary control provides no useful LAB a* variation. C6 maps representative inputs to a uniform image, and both polarities produce zero testable useful detections in their evaluated cohorts. The result tests the failure mode of chroma segmentation on achromatic input. Green-mask performance remains unknown.
- Adaptive thresholding made solid black features appear as dark outlines with white interiors in the control comparison. Local contrast edges changed the apparent shape of narrow traces and bridges. Relative to C1 it newly missed 28 opens and 14 shorts, and recovered four opens and three shorts. Short false positives increased from 3 to 135. Visual crops identify affected regions. An individual classification failure may also come from confidence changes or box localization.
- Original input still produced 199 open false positives, eight missed opens and 14 missed shorts on the reference test groups. The per-image error CSVs and three highest-error frame panels locate misses and incorrect detections. No claim about normal vias or lighting on green boards follows from these frames.

[Original contact sheet](domain_adaptation_results/deep_pcb_reference/test_C1/originals.jpg) · [Annotated contact sheet](domain_adaptation_results/deep_pcb_reference/test_C1/annotated.jpg) · [Class examples](domain_adaptation_results/deep_pcb_reference/test_C1/class_examples.jpg) · [Preprocessing sheet](domain_adaptation_results/deep_pcb_reference/test_C1/preprocessing.jpg) · [Ground truth, predictions and errors](domain_adaptation_results/deep_pcb_reference/test_C1/predictions_and_errors.jpg) · [Paired micro-defect crops](domain_adaptation_results/deep_pcb_failure_analysis/newly_missed_microdefects.jpg) · [Paired error CSV](domain_adaptation_results/deep_pcb_failure_analysis/paired_errors.csv) · [Test graph](domain_adaptation_results/deep_pcb_reference/test_comparison.png) · [Development graph](domain_adaptation_results/deep_pcb_reference/dev_comparison.png)

## Reproduction and artifact locations

Run from `C:/PCB` with the existing virtual environment and fresh output paths.

```powershell
.venv/Scripts/python.exe -m domain_adaptation.download defectdet pcb_defect_v2 dspcbsd pcb_ind
.venv/Scripts/python.exe -m domain_adaptation.prepare deep_pcb_reference pcb_group_disjoint_yolo/images/val pcb_group_disjoint_yolo/labels/val domain_adaptation_results/replay_manifest.json --format yolo --class-names domain_adaptation/deep_pcb_classes.json --reference-prefix-groups
.venv/Scripts/python.exe -m domain_adaptation.evaluate domain_adaptation_results/replay_manifest.json domain_adaptation_results/replay
.venv/Scripts/python.exe -m domain_adaptation.analyze_failures domain_adaptation_results/replay_manifest.json domain_adaptation_results/replay domain_adaptation_results/replay_errors
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

For COCO use `domain_adaptation.prepare <dataset> <image-root> <annotation.json> <manifest.json> --format coco --groups <reviewed-groups.csv>`. The image root must match the file names stored inside COCO JSON. For YOLO supply the official ID-ordered class names and mirrored image/label roots. For VOC choose coordinate convention from the release. Use the groups template to mark each source-relative image as dev, test, exploratory or exclude, supply design and physical-board IDs where verified, and explicitly label verified negative samples. By default images are exploratory. Keep dev/test and their source metadata under review before inference. The audit flags cross-split exact copies, design IDs, board IDs and close dHash candidates. dHash cannot rule out overlapping crops or repeated designs. Resolve those using registration and provenance before scoring. Use the published COCO evaluation in its own protocol if directly comparing reported paper values.

Implementation and metadata live in [domain_adaptation](domain_adaptation). [Source registry](domain_adaptation/sources.json) · [Grouping template](domain_adaptation/groups_template.csv) · [Class mapping](domain_adaptation/class_mapping.json) · [Utility tests](tests/test_domain_adaptation.py). [Results root](domain_adaptation_results) holds the acquisition transcript, reference manifest, runtime outputs, failed-detection analysis, test transcript and hash snapshots. Each variant has a timing CSV, scored errors CSV when nonempty and low-floor prediction JSON. Local images are ignored by Git.

All 31 tests passed, comprising 19 production regressions and 12 Phase 2 tests. The 19 local ONNX/PT paths had identical before and after SHA-256 hashes. Git remained at `f145544`. [Test transcript](domain_adaptation_results/test_results.txt) · [Before hashes](domain_adaptation_results/model_hashes_before.json) · [After hashes](domain_adaptation_results/model_hashes_after.json)
