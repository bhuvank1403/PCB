# R2 FP32 CPU resolution comparison

**Provisional choice: 800 px.** Compared with 960, mean latency falls 32% while recall drops 1.36 percentage points and mAP50-95 drops 5.40 points. Keep 960 for localization-sensitive evaluations. At 640 short recall falls to 64.5%. Validate on independent designs and target hardware before deployment.

| px | Mean ms | P95 ms | FPS | RSS MiB | File MiB | P % | R % | Open R % | Short R % | mAP50 % | mAP50–95 % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 640 | 34.53 | 39.96 | 28.96 | 671.74 | 10.17 | 83.77 | 70.64 | 72.28 | 64.50 | 82.26 | 53.81 |
| 800 | 53.48 | 61.09 | 18.70 | 709.25 | 10.26 | 97.82 | 98.43 | 99.01 | 97.50 | 99.35 | 83.43 |
| 960 | 78.59 | 90.23 | 12.72 | 762.81 | 10.37 | 98.86 | 99.79 | 100.00 | 99.50 | 99.60 | 88.83 |

Intel Core i5-12450HX laptop, ONNX Runtime 1.32.0 CPU, four intra-op threads, sequential execution, batch one. Five warmups then one forward per image in manifest order. FPS is reciprocal mean latency. Excludes decoding, RGB letterboxing and NMS. RSS is maximum sampled process working set after inference including Python, PyTorch imports and image buffers (baseline ~545 MiB). File sizes use binary MiB. Single runs can vary with power and temperature. No Raspberry Pi measurements.

## Export and parity

Verified final R2 last.pt SHA-256 `7d13c84ad7fe8ca926eb93e328ee8be22b1dcc9561ea16187d9d99c76eadcffd`. Reused M2 export and benchmark helpers. ONNX checker passed, static FP32 input 1×3×H×W, opset 17, no embedded NMS. Ordered metadata verified for open_circuit, short_circuit, spur, spurious_copper, missing_pad.

| px | Output | Raw MAE | Max box error px | Max score error | Detections | Matching images |
|---|---|---|---|---|---|---|
| 640 | 1×9×8400 | 9.92e-06 | 0.0136 | 1.48e-05 | 807 | 199/199 |
| 800 | 1×9×13125 | 1.2e-05 | 0.0167 | 1.46e-05 | 963 | 199/199 |
| 960 | 1×9×18900 | 1.35e-05 | 0.0134 | 1.42e-05 | 966 | 199/199 |

All three exceeded the initial 0.01 px raw box check. Maximum raw difference was 0.01673 px. After NMS maximum corner error was 0.000123 px or less and confidence error below 0.000007. Fused PyTorch CPU FP32 vs ORT on identical tensors. Raw errors are absolute. Detection parity requires equal counts, one-to-one classes and corner errors below 0.01 input pixel with confidence error below 0.0001 after class-aware NMS at IoU 0.7 and confidence >0.25.

## Scope

All 199 training images and 957 labels verified against development hashes. In-sample results from one linked design family can overstate generalization. Frozen holdout untouched. Five-class scoring uses IoU ≥0.5 for precision and recall, ranked predictions above 0.001 for 101-point AP and IoUs 0.50 to 0.95 in 0.05 steps.

[Comparison and hashes](comparison.csv) · [Per-image parity](parity.csv) · [Script](optimize.py). Run optimize.py without arguments to repeat benchmarks with existing verified exports.
