# Independent evaluator verification

The frozen M2 failure on the recovered DefectDet cohort reproduced through native Ultralytics PyTorch inference and independent COCO scoring. The checks covered the original RGB baseline and the two operating-point tiled successes. They also covered all saved E1–E5 outputs for independent scoring.

## Native PyTorch versus standalone ONNX

The comparison used the original M2 checkpoint at `runs/pcb_M2_group_baseline_img960/weights/best.pt` and the frozen `M2_FP32_800.onnx` export on CPU. It used 28 RGB whole frames, one top and bottom frame per candidate prefix, plus 46 CLAHE tiles from four photographs including both previously observed E5 successes. Both engines used an 800 square input, score >0.001, class-aware IoU 0.70 NMS and 1,000 detections per call. Native inference used Ultralytics letterboxing and postprocessing. After tile offsets, Torchvision independently merged native predictions with class-aware NMS.

- The 32 directly compared input tensors were bit-identical, including the RGB channel order and padding. On those calls, the maximum anchor-output coordinate difference was 0.001313 network pixels, the maximum class-score difference was 0.00000465, and 18,161 union-active anchors had zero argmax class-ID disagreements.
- At score >0.001, all 3,121 whole-frame and all 2,171 merged tiled detections matched one-to-one by class at IoU ≥0.95. The worst IoU was 0.999987 and the largest original-image coordinate difference was 0.00123 px. At score >0.25 the counts still matched exactly, including unsupported model classes.
- The 28-frame E1 subset scored 0 TP / 38 FP / 114 FN in both engines. The four E5 frames scored 2 TP / 11 FP / 15 FN in both engines. These selected sample counts are diagnostic.
- The fresh ONNX outputs also matched the stored frozen run counts and class/geometry associations on the same frames. The model and checkpoint hashes were unchanged. [Tensor and anchor parity](native_raw_and_tensor_parity.csv) · [Per-call parity](native_per_call_parity.csv) · [Merged parity](native_merged_parity.csv) · [Sample scores and hashes](native_parity_summary.json)

## Independent COCO evaluation

pycocotools 2.0.11 rescored all five saved variants on 223 images and 881 compatible boxes with 101 recall thresholds and IoU 0.50–0.95. Model-only classes stayed outside the four-class evaluation. In the strict comparison, both evaluators excluded missing-pad labels from the category set and gave no ignore-region credit. With the same retained scores and a nonbinding image/category cap, strict AP50 and AP50–95 agreed to floating-point precision for all variants and fixed-point TP/FP/FN matched exactly.

Duplicating missing-pad boxes as per-category COCO crowd regions reproduced the project fixed-point counts and AP50. COCO crowd uses intersection over detection area with a cutoff tied to each evaluation IoU threshold. The project holds the ignore cutoff at 0.50 throughout the AP sweep. Their E5 AP50–95 scores therefore differed by about 0.000000082 on the unit scale. The table shows the effects for E5, whose fixed-point recall was 2/881 across protocols.

| E5 protocol | mAP50 (unit scale) | mAP50–95 (unit scale) | TP / FP / FN at >0.25 |
| --- | ---: | ---: | --- |
| Project with missing-pad ignore | 0.000105886 | 0.000058259 | 2 / 485 / 879 |
| COCO crowd approximation, nonbinding cap | 0.000105886 | 0.000058177 | 2 / 485 / 879 |
| COCO strict, nonbinding cap, floor 0.001 | 0.000105267 | 0.000057893 | 2 / 488 / 879 |
| COCO strict, max 100 per image/category, floor 0.001 | 0.000102843 | 0.000056615 | 2 / 488 / 879 |
| COCO strict, max 100 per image/category, floor 0.25 | 0.000020372 | 0.000015016 | 2 / 488 / 879 |

The historical export floor and per-call NMS were already applied to the saved predictions. COCO's detection limit is applied per image/category to those detections after tile merging. It differs from the project's per-inference output cap. Raising the floor to 0.25 removed all E2 and E3 matches and lowered E5 AP. No tested policy raised fixed-point recall. [All COCO protocol metrics](independent_coco_metrics.csv) · [COCO per-class metrics](independent_coco_per_class.csv) · [Evaluator settings](independent_coco_settings.json)

## Geometry fixtures

The non-square fixture forward-encoded known fractional source boxes and decoded them through the production postprocessing with odd letterbox padding in both orientations. The two-axis tile fixture used a 1,517 × 1,443 raster with nine tiles and tested terminal offsets, full-frame reconstruction, class-aware duplicate suppression, and an edge detection unique to the final tile. Both tests passed. [Geometry tests](../../tests/test_defectdet_geometry.py)

Within the tested settings, neither engine differences nor scoring rules explain the target-domain failure. The result remains exploratory and applies to the recovered cohort.
