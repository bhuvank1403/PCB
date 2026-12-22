# DefectDet frozen holdout

**Provisional choice — R2.** R2 missed one open and five shorts versus two and seven for R1. R1 localized better by five-class mAP50–95 (+3.98 points), including higher open and short AP50–95. Give the three fewer critical misses priority pending independent validation.

24 RGB images. Four shared classes cover 94 annotations. Adding missing pad gives 114. Scores in percent, latency in ms/image.

| Model | Classes | TP/FP/FN | P | R | F1 | F2 | mAP50 | mAP50–95 | Open R | Short R | Mean/P95 |
|---|---|---|---|---|---|---|---|---|---|---|
| M2 | 4 | 0/30/94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 9.82/10.14 |
| R1 | 4 | 78/19/16 | 80.41 | 82.98 | 81.68 | 82.45 | 88.29 | 49.35 | 91.67 | 69.57 | 9.72/9.75 |
| R1 | 5 | 95/19/19 | 83.33 | 83.33 | 83.33 | 83.33 | 88.09 | 54.11 | 91.67 | 69.57 | 9.72/9.75 |
| R2 | 4 | 81/16/13 | 83.51 | 86.17 | 84.82 | 85.62 | 86.21 | 47.15 | 95.83 | 78.26 | 9.71/9.72 |
| R2 | 5 | 97/21/17 | 82.20 | 85.09 | 83.62 | 84.49 | 86.09 | 50.13 | 95.83 | 78.26 | 9.71/9.72 |

## Per class

| Model | Class | TP/FP/FN | P | R | F1 | F2 | AP50 | AP50–95 |
|---|---|---|---|---|---|---|---|---|
| M2 | open_circuit | 0/2/24 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| M2 | short_circuit | 0/5/23 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| M2 | spur | 0/1/23 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| M2 | spurious_copper | 0/22/24 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R1 | open_circuit | 22/5/2 | 81.48 | 91.67 | 86.27 | 89.43 | 97.10 | 54.02 |
| R1 | short_circuit | 16/5/7 | 76.19 | 69.57 | 72.73 | 70.80 | 82.33 | 54.53 |
| R1 | spur | 20/1/3 | 95.24 | 86.96 | 90.91 | 88.50 | 92.86 | 55.64 |
| R1 | spurious_copper | 20/8/4 | 71.43 | 83.33 | 76.92 | 80.65 | 80.87 | 33.22 |
| R1 | missing_pad | 17/0/3 | 100.00 | 85.00 | 91.89 | 87.63 | 87.27 | 73.16 |
| R2 | open_circuit | 23/5/1 | 82.14 | 95.83 | 88.46 | 92.74 | 96.62 | 51.25 |
| R2 | short_circuit | 18/4/5 | 81.82 | 78.26 | 80.00 | 78.95 | 82.45 | 49.69 |
| R2 | spur | 20/3/3 | 86.96 | 86.96 | 86.96 | 86.96 | 85.15 | 54.22 |
| R2 | spurious_copper | 20/4/4 | 83.33 | 83.33 | 83.33 | 83.33 | 80.62 | 33.46 |
| R2 | missing_pad | 16/5/4 | 76.19 | 80.00 | 78.05 | 79.21 | 85.61 | 62.03 |

## Protocol and limits

SHA-256 matched the sealed manifest, 24 images, 24 labels, M2 best.pt and both epoch-100 last.pt files. Model JSON files contain hashes, predictions and timings. [CSV](metrics.csv) · [Evaluator](evaluate_holdout.py)

Ultralytics 8.4.177, GPU 0 (NVIDIA GeForce RTX 3050 6GB Laptop GPU), FP32, 960 square, batch 4, class-aware NMS IoU 0.7. Mean and P95 use six warmed batch forward times divided by four after three warmups, excluding preprocessing and NMS. P95 is approximate at this sample size.

Micro counts use confidence >0.25 and greedy one-to-one same-class matching at IoU ≥0.50. AP uses ranked detections above 0.001, 101 recall levels and class means, with IoU steps of 0.05 through 0.95. Shared scoring excludes missing pad, mousebite and pin-hole without ignore regions.

Previously explored holdout with only two design families and no verified defect-free boards. Clean-board false alarm rates and generalization to new designs remain unknown.

## Example crops

Cyan shows labels and orange shows predictions above 0.25. M2 had no true positives.

[M2 FN short_circuit (img18.png)](M2_FN.png) · [M2 FP open_circuit (img53.png)](M2_FP.png) · [R1 TP open_circuit (img18.png)](R1_TP.png) · [R1 FN short_circuit (img25.png)](R1_FN.png) · [R1 FP open_circuit (img63.png)](R1_FP.png) · [R2 TP open_circuit (img18.png)](R2_TP.png) · [R2 FN short_circuit (img25.png)](R2_FN.png) · [R2 FP short_circuit (img105.png)](R2_FP.png)
