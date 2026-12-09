# DefectDet frozen M2 baseline

Exploratory replay on **223 recovered green solder-masked PCB photographs** with **881 compatible defect boxes**. **E5 (CLAHE tiled)** had the highest observed F2 (0.2493%). **E5 (CLAHE tiled)** had the highest mAP50 (0.0106%). The baseline E1 to best observed F2 change was **+0.2 percentage points**. Variant ranking is descriptive and uses the same images as the reported metrics. [Dataset integrity](DATASET_INTEGRITY_REPORT.md)

## Operating point and AP

| Variant | Precision | Recall | F1 | F2 | mAP50 | mAP50–95 | TP / FP / FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 · RGB whole | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 / 272 / 881 |
| E2 · Grayscale whole | 0.0% | 0.0% | 0.0% | 0.0% | 0.0009% | 0.0003% | 0 / 413 / 881 |
| E3 · CLAHE whole | 0.0% | 0.0% | 0.0% | 0.0% | 0.0003% | 0.0001% | 0 / 279 / 881 |
| E4 · RGB tiled | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 / 229 / 881 |
| E5 · CLAHE tiled | 0.4107% | 0.2270% | 0.2924% | 0.2493% | 0.0106% | 0.0058% | 2 / 485 / 879 |

Precision, recall, F1 and F2 are micro-averaged at score >0.25 and IoU ≥0.50. AP uses predictions above 0.001, class-wise 101-point interpolation, and equal class weights. mAP50–95 averages IoU 0.50 through 0.95 in 0.05 steps. At each IoU, score-ordered predictions match the highest-IoU unmatched ground truth of the same class in that image. Each ground-truth box can match once. Model classes 2 (mousebite) and 5 (pin-hole) are out of scope. After attempting compatible matching, a remaining compatible prediction is ignored when at least half its predicted area overlaps a missing-pad box. The results CSV includes strict precision with these ignored predictions counted as false positives. All unsupported predictions above the post-NMS score floor are retained in the raw JSONL files. Separate CSVs report those at the operating threshold. FP and FN counts describe this annotated cohort. No verified good-board false-alarm rate is available. [Results CSV](results.csv) · [Unsupported predictions](unsupported_predictions_summary.csv) · [Precision-recall curves](precision_recall.png)

## Per-class results

| Variant | Class | Support | AP50 | AP50–95 | Recall | TP / FP / FN |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | open | 226 | 0.0% | 0.0% | 0.0% | 0 / 2 / 226 |
| E1 | short | 223 | 0.0% | 0.0% | 0.0% | 0 / 34 / 223 |
| E1 | spur | 216 | 0.0% | 0.0% | 0.0% | 0 / 0 / 216 |
| E1 | copper | 216 | 0.0% | 0.0% | 0.0% | 0 / 236 / 216 |
| E2 | open | 226 | 0.0010% | 0.0005% | 0.0% | 0 / 300 / 226 |
| E2 | short | 223 | 0.0024% | 0.0006% | 0.0% | 0 / 44 / 223 |
| E2 | spur | 216 | 0.0% | 0.0% | 0.0% | 0 / 5 / 216 |
| E2 | copper | 216 | 0.0% | 0.0% | 0.0% | 0 / 64 / 216 |
| E3 | open | 226 | 0.0010% | 0.0003% | 0.0% | 0 / 201 / 226 |
| E3 | short | 223 | 0.0% | 0.0% | 0.0% | 0 / 33 / 223 |
| E3 | spur | 216 | 0.0% | 0.0% | 0.0% | 0 / 8 / 216 |
| E3 | copper | 216 | 0.0% | 0.0% | 0.0% | 0 / 37 / 216 |
| E4 | open | 226 | 0.0% | 0.0% | 0.0% | 0 / 15 / 226 |
| E4 | short | 223 | 0.0% | 0.0% | 0.0% | 0 / 191 / 223 |
| E4 | spur | 216 | 0.0% | 0.0% | 0.0% | 0 / 15 / 216 |
| E4 | copper | 216 | 0.0% | 0.0% | 0.0% | 0 / 8 / 216 |
| E5 | open | 226 | 0.0000% | 0.0000% | 0.0% | 0 / 217 / 226 |
| E5 | short | 223 | 0.0409% | 0.0229% | 0.8969% | 2 / 251 / 221 |
| E5 | spur | 216 | 0.0014% | 0.0004% | 0.0% | 0 / 6 / 216 |
| E5 | copper | 216 | 0.0% | 0.0% | 0.0% | 0 / 11 / 216 |

[Per-class CSV](per_class.csv) · [Per-class plots](per_class_performance.png) · [Prefix-level metrics](by_candidate_prefix.csv)

## Defect size

Size is the shorter ground-truth box edge in native pixels. Counts come from the same one-to-one matches as overall recall. Box size is an annotation measure and does not calibrate physical defect size. Very small and large bins have limited support.

| Variant | <32 px | 32–<64 px | 64–<128 px | ≥128 px |
| --- | --- | --- | --- | --- |
| E1 | 0/30 (0.0%) | 0/585 (0.0%) | 0/258 (0.0%) | 0/8 (0.0%) |
| E2 | 0/30 (0.0%) | 0/585 (0.0%) | 0/258 (0.0%) | 0/8 (0.0%) |
| E3 | 0/30 (0.0%) | 0/585 (0.0%) | 0/258 (0.0%) | 0/8 (0.0%) |
| E4 | 0/30 (0.0%) | 0/585 (0.0%) | 0/258 (0.0%) | 0/8 (0.0%) |
| E5 | 0/30 (0.0%) | 0/585 (0.0%) | 2/258 (0.7752%) | 0/8 (0.0%) |

[Size recall plot](recall_by_defect_size.png) · [Recall by size and class](defect_size_recall.csv)

## Latency, CPU memory and tiles

| Variant | Mean ms | P95 ms | Mean RSS MiB | Max sampled RSS MiB | Calls per frame min / mean / max | Total calls | Cap hits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 113.5 | 182.6 | 232.8 | 247.7 | 1 / 1.00 / 1 | 223 | 0 |
| E2 | 127.0 | 206.2 | 232.8 | 247.7 | 1 / 1.00 / 1 | 223 | 0 |
| E3 | 151.3 | 257.5 | 232.8 | 247.7 | 1 / 1.00 / 1 | 223 | 0 |
| E4 | 1263.9 | 2648.7 | 232.8 | 247.7 | 6 / 12.01 / 16 | 2679 | 0 |
| E5 | 1367.5 | 2832.3 | 232.8 | 247.7 | 6 / 12.01 / 16 | 2679 | 0 |

Measured on a Windows laptop with an Intel Core i5-12450HX using ONNX Runtime CPU (four intra-op threads), OpenCV (one thread), and the verified M2 FP32 800 model. One warmed process replayed all variants on every image. Image order was seeded and variant order rotated by image. Timings start after decode and hashing and include preprocessing, tile copies, letterboxing, inference, and local and merged NMS. Dataset I/O, metric scoring, and chart generation are outside the timing interval. RSS samples were taken after each frame/variant. The shared process measured 96.0 MiB before loading the model and 225.8 MiB after warmup. These samples include allocator reuse and do not measure instantaneous peak RSS or exclusive per-variant memory. Frame means and P95s describe this host and run. Each whole-frame variant uses one call. The replay used 6,027 model calls in total, excluding warmup. [Accuracy versus latency](accuracy_latency.png) · [Run settings](run_settings.json)

Whole frames use the production 800-pixel letterbox. E2 uses grayscale replicated across channels. E3 and E5 use grayscale CLAHE (clip limit 2.0, 8×8 grid) applied to the whole source frame before resizing or cropping, respectively. E4 and E5 use native 800×800 crops at 600 px stride, add terminal tiles flush to the far edges, translate detections to original coordinates and merge with class-aware NMS at IoU 0.70. Terminal overlap can exceed 200 px. The per-call cap is 1,000 output detections.

## DeepPCB domain gap

The historical 150-image binary DeepPCB reference was rescored using the same four classes, thresholds, and matching rules. DeepPCB source-only labels were treated as ignore regions using the same predicted-area rule as target missing pads. E1–E4 use historical C1, C2, C3, and C8 predictions. E5 uses C3 because each native 640×640 reference frame fits in one tile, so the preprocessed input is identical. This is a descriptive comparison across datasets. Historical timing was excluded.

| Variant | DeepPCB mAP50 | DefectDet mAP50 | DeepPCB recall | DefectDet recall | mAP50 change (pp) |
| --- | --- | --- | --- | --- | --- |
| E1 | 93.1% | 0.0% | 94.5% | 0.0% | -93.1 |
| E2 | 93.1% | 0.0009% | 94.5% | 0.0% | -93.1 |
| E3 | 92.5% | 0.0003% | 93.7% | 0.0% | -92.5 |
| E4 | 93.1% | 0.0% | 94.5% | 0.0% | -93.1 |
| E5 | 92.5% | 0.0106% | 93.7% | 0.2270% | -92.5 |

E1 mAP50 was 93.1 percentage points lower on DefectDet. Differences in trace contrast, mask texture, silkscreen and reflective pads coincide with a large framing and resolution change from 640×640 source images to roughly 2,000-pixel board photos. Downsampling can suppress defect detail. Class mix, box geometry, and design composition also differ, so the comparison cannot attribute the gap to mask or scale alone. [Domain comparison plot](deep_pcb_domain_gap.png) · [Source rescoring](deep_pcb_reference_rescored.csv) · [Source per class](deep_pcb_reference_per_class.csv)

## Failure analysis

E5 detected 2 of 223 short-circuit annotations and missed every open, spur and spurious-copper annotation at the operating point. Both hits were in the 64?<128 px native box stratum and candidate prefix 106. For E5, 476 of 485 compatible false positives had little overlap with the compatible released boxes under the diagnostic thresholds. Zero scored false positives overlapped same-class ground truth at IoU ?0.50 in any variant, so duplicate predictions at that IoU do not explain the operating-point failure. Separately reported unsupported predictions include 3,797 E1 pin-hole predictions on 215 images. In representative E1 false-positive crops, the model fired on silkscreen and exposed pad metal. Those examples illustrate plausible visual confounders without assigning a cause to every false positive. [FP overlap summary](false_positive_overlap_summary.csv) ? [E1 false-positive close-ups](E1_false_positives.jpg)

Across all retained scores, E1 and E4 matched zero boxes, E2 matched four, E3 matched one, and E5 matched 27. E5 achieved 3.06% recall at its retained score floor with 98,566 scored false positives. Threshold adjustment within this sweep cannot explain away the domain gap. The class-wise PR curves use IoU 0.50. The zoomed figure shows the low-recall region. [Confidence sweep](confidence_sensitivity.csv) ? [Low-score matches](target_matches_all_retained_scores.csv) ? [Zoomed PR curves](precision_recall_zoomed.png)

The median compatible short edge projected into the whole-frame network input was 21.92 px on DefectDet versus 41.25 px on DeepPCB. On DefectDet, 124 projected boxes had a short edge under 16 px, compared with zero on the reference. The two E5 hits had high IoU (0.924 and 0.749) but scores close to the fixed threshold (0.277 and 0.256). Native-resolution tiling alone failed to produce any compatible matches even at the low score floor. [Projected box scales](box_scale_domain_comparison.csv)

## Visual analysis

- **E1** [truth versus predictions](E1_ground_truth_vs_predictions.jpg) · [misses](E1_missed_defects.jpg) · [false positives](E1_false_positives.jpg)
- **E2** [truth versus predictions](E2_ground_truth_vs_predictions.jpg) · [misses](E2_missed_defects.jpg) · [false positives](E2_false_positives.jpg)
- **E3** [truth versus predictions](E3_ground_truth_vs_predictions.jpg) · [misses](E3_missed_defects.jpg) · [false positives](E3_false_positives.jpg)
- **E4** [truth versus predictions](E4_ground_truth_vs_predictions.jpg) · [misses](E4_missed_defects.jpg) · [false positives](E4_false_positives.jpg)
- **E5** [truth versus predictions](E5_ground_truth_vs_predictions.jpg) · [hits](E5_successful_detections.jpg) · [misses](E5_missed_defects.jpg) · [false positives](E5_false_positives.jpg)

E1 through E4 produced zero operating-point hits. E5 matched two short circuits, both under candidate prefix 106. They were the only target true positives at the operating point. Subthreshold examples show genuine IoU matches retained for AP. The DeepPCB control examples show source-domain hits at the same operating point. [Both DefectDet hits](E5_both_operating_point_hits.jpg) ? [E2 subthreshold](E2_subthreshold_matches.jpg) ? [E3 subthreshold](E3_subthreshold_matches.jpg) ? [E5 subthreshold](E5_subthreshold_matches.jpg) ? [DeepPCB hits](deep_pcb_successful_detections.jpg)

A fresh E1 replay of 10 historical DeepPCB frames reproduced 35 TP, 13 FP, 2 FN, and AP50 of 93.40% for the four scored classes. [Live positive control](live_deep_pcb_positive_control.json)

All variants use the same four whole-frame examples. Close-ups use per-class high-confidence hits and false positives, and large missed ground-truth boxes. They illustrate cases and do not estimate how common each visual failure is. [Selected cases and coordinates](visual_examples.csv)

## Reproducibility

The original archive, recovered PNGs, production dashboard, and model weights were preserved. The model SHA-256 matched the established frozen hash before and after replay. This run used no training. [Replay script](run_baseline.py) · [Analysis script](analyze_baseline.py) · [Transfer learning assessment](TRANSFER_LEARNING_RECOMMENDATION.md)
