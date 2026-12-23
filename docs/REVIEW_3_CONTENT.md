# Review 3 | Edge PCB inspection

## Since Review 2
Moved from DeepPCB experiments to manufactured-board transfer learning, exported the five-class model, validated the standalone decoder and integrated both profiles into the local dashboard.

## How the detector works
CNN filters learn edges and patterns. YOLO11n combines shallow detail with deep context through a multi-scale neck. Separate head branches estimate box distances and class scores at strides 8, 16 and 32. At 800 pixels the network examines 13,125 locations in one pass. Class-aware NMS removes redundant overlaps. ROI offsets and rounded scaling restore original coordinates.

## Adaptation and edge choice
R1 used generic YOLO11n initialization. R2 transferred DeepPCB M2 weights. Both used 199 development images with 957 labels from one linked family, AdamW, 100 epochs, 960 pixels, batch four and seed 42. At 960, five-class R1 versus R2 precision was 83.33% versus 82.20%, recall 83.33% versus 85.09%, and mAP50-95 54.11% versus 50.13%. R2 found two more defects but also produced two more false positives. Its selection is provisional.

Prior R2 CPU export measurements at 640/800/960 gave 34.53/53.48/78.59 ms mean raw inference and 70.64/98.43/99.79% development recall. The middle export preserves much of the in-sample recall at lower cost than 960. No thresholds were fitted in this integration.

## Demonstration
Start R2, check its hash, preview a development image, inspect an ROI and zoom the annotated image. Explain review scores and advisory sharpness, contrast and exposure warnings. Replay one frame, filter history and export CSV. Analytics follow the active model hash.

## Evidence
244/244 detections matched native classes on 50 development images. Laptop CPU means were 43.42 ms for inference and 504.32 ms including decode, quality, rendering and image persistence. Storage and quality dominated. No Pi timing yet.

R2 at 960 achieved 85.09% five-class recall (97/114), 86.17% shared four-class recall (81/94) and 78.26% short-circuit recall (18/23). The frozen holdout contains only 24 previously explored images from two candidate design families. R2 at 800 achieved 98.43% development recall in-sample. Generalization at 800 remains unverified. There is no verified defect-free board cohort. Independent physical PCB validation is necessary. Optical inspection cannot detect every electrical or hidden defect.

## Faculty questions

**What did you develop?** The data split and comparison workflow, standalone decoding, coordinate handling, inspection policies, persistence and dashboard integration. The detector architecture comes from Ultralytics.

**Why can recall rise while mAP falls?** Recall here counts matches at one operating point. mAP also reflects ranking and tighter localization across IoUs.

**Why skip INT8?** Earlier M2 quantization reduced file size but increased laptop latency and memory. ARM needs its own measurements.

**Does parity mean accuracy?** Parity checks whether two implementations agree. Both can miss the same defect.

**What remains?** Measure sustained Pi throughput and temperature, calibrate optics and quality rules, and evaluate independent board families including verified good boards.
