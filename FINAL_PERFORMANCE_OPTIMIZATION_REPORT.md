# Performance and hardware readiness

Baseline a99a6a6. Software integration and laptop verification COMPLETE. Physical optics, USB/CSI acquisition, native ARM performance, power, thermal stability and independent accuracy BLOCKED.

## Paired archival experiment

Windows laptop, ONNX Runtime CPU, FP32 R2 800, batch one, four inference threads, five warmups, then the same 50 images in docs/r2_benchmark.json for each run. Source SHA-256 values checked against the development manifest. Each run used a fresh process and temporary database. Both full native original and annotated PNGs persisted for every inspection. No Torch or Ultralytics in timing processes. No holdout access or model changes. The harness verifies 55 rows and 110 images including warmups. No HTTP, UI, physical camera or dashboard storage budget scan in the measurements.

Run order was baseline, optimized, optimized, baseline, then two depth-two trials. Host performance varied substantially. The historical 504.32 ms mean, 715.09 ms P95 and 1.98 FPS remain a separate reference. Paired synchronous mean fell 26.8% from 605.89 to 443.34 ms. Compared with the historical run the observed reduction was 12.1%. No controlled speedup is inferred from separate host sessions.

| Run | Result-ready mean ms | End-to-end mean ms | Median | P95 | Completed/s | Max sampled MiB |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1 | 361.61 | 684.06 | 740.13 | 972.42 | 1.46 | 248.32 |
| Sync 1 | 198.24 | 510.59 | 476.16 | 800.32 | 1.96 | 249.96 |
| Sync 2 | 157.36 | 376.08 | 416.75 | 514.66 | 2.66 | 251.04 |
| Baseline 2 | 262.40 | 527.72 | 578.81 | 708.38 | 1.89 | 248.30 |
| Async 1 | 162.51 | 309.66 | 325.78 | 391.52 | 6.04 | 287.95 |
| Async 2 | 167.98 | 589.47 | 580.08 | 765.37 | 4.68 | 289.45 |

Stage cells below are averages of the two trial means, medians and P95s in milliseconds, respectively. Quantiles are averaged across trials, not pooled.

| Stage | Baseline | Optimized synchronous | Async depth 2 |
|---|---:|---:|---:|
| read | 85.80 / 86.58 / 138.76 | 81.49 / 79.51 / 134.36 | 75.63 / 77.34 / 116.21 |
| roi | 2.17 / 2.26 / 3.16 | 0.01 / 0.01 / 0.02 | 0.01 / 0.01 / 0.02 |
| quality | 153.06 / 157.92 / 243.19 | 29.86 / 29.56 / 47.21 | 27.94 / 28.83 / 41.06 |
| preprocess | 5.61 / 5.84 / 6.85 | 5.36 / 4.96 / 7.09 | 4.95 / 4.78 / 6.29 |
| inference | 52.80 / 52.71 / 60.33 | 52.12 / 53.80 / 66.25 | 48.87 / 48.86 / 58.65 |
| postprocess | 0.79 / 0.82 / 0.97 | 0.80 / 0.77 / 1.02 | 0.74 / 0.69 / 0.97 |
| draw | 6.20 / 6.36 / 9.15 | 6.17 / 6.32 / 9.26 | 5.93 / 6.24 / 8.34 |
| ready | 312.00 / 319.04 / 456.20 | 177.80 / 177.22 / 258.59 | 165.24 / 172.42 / 219.79 |
| storage | 293.89 / 324.36 / 438.80 | 265.54 / 251.52 / 422.22 | 284.32 / 286.26 / 375.23 |
| total | 605.89 / 659.47 / 840.40 | 443.34 / 446.46 / 657.49 | 449.57 / 452.93 / 578.45 |

Result-ready ends after annotation. Persistence runs from result-ready through completed writes and SQLite commit, including capacity waits. End-to-end spans file read through commit. The old implementation returned after imwrite and commit without explicit image fsync. Optimized runs additionally flush and fsync both files before commit. Device-level power-loss behavior remains untested. Async callbacks timestamp completion. Final throughput includes writer shutdown and drain. Across equal workloads, total frames divided by combined wall time gives 1.65, 2.26 and 5.28 completed inspections/s respectively. Queue peaks were 0, 0 and 2. No files were skipped. File replay is paced by backpressure, so zero replay drops cannot predict live capture drops. RSS samples after submissions can miss transient peaks. Storage concurrency uses extra workers beyond the four ONNX threads.

## Bottleneck evidence and decisions

[Component profile](docs/component_profile.json) covers ten originals, one OpenCV thread, separate file reads, decode, lossless encoding and flushed writes. Decode averaged 58.66 ms versus 4.01 ms file read. Single decode is retained. Camera BGR arrays bypass files entirely. The runtime borrows ROI pixels and preserves the original for annotation and archival.

| PNG setting | Encode ms | Write with fsync ms | Mean MB |
|---|---:|---:|---:|
| Default | 92.03 | 6.25 | 5.16 |
| 0 | 83.34 | 10.04 | 10.26 |
| 1 | 196.74 | 7.22 | 5.77 |
| 3 | 336.51 | 7.29 | 5.63 |

Decoded pixels matched every original. SQLite-only empty record insertion averaged 4.61 ms. This microbenchmark isolates costs and does not sum to full inspection time. Default compression and both images remain standard. Parallel image writes reduce the serial portion. Original-only retains native evidence and metadata-only saves disk space but cannot reproduce a visual record independently. Both reduced policies were functionally tested and excluded from speed comparisons.

Native quality profiling gave 1.66 ms grayscale, 22.11 Laplacian, 18.94 Sobel, 15.48 moments, 6.42 tails, 34.83 noise and 14.72 percentiles. Signed 16-bit Laplacian, OpenCV moments, in-place Sobel arithmetic, uint8 absolute difference and accumulated histograms eliminate large temporary arrays and repeated full-image sorts. No downsampling. Maximum measured metric deviation 5.69e-14 or less, identical warnings and states across paired runs. M2 policy is unchanged. R2 quality remains advisory and unvalidated.

## Verification

47 tests passed including the original 37. Coverage includes mock CSI/USB, stream endpoints and exclusion, capture drops, release, writer backpressure, rollback after failed fsync, file collisions, retention, invalid configuration, calibration arithmetic and channel order. Both headless Edge workflows passed upload, preview, ROI, annotation, zoom, replay, analytics, history search and CSV. R2 used a separate loopback test server for Windows account permissions. Both deployment profiles verified. All four shell scripts passed syntax checks.

All six runs produced the same detection digest. R2 native and ONNX matched 244 of 244 classes and detections with maximum corner error 0.000123474 input pixels and score error 0.000005037. M2 matched the historical 200-image TP/FP/FN counts of 1092/358/93 at 0.25 and 1039/179/146 at 0.55. Odd and non-square tests passed. These checks establish regression agreement only. R2 800 generalization is unverified.

## Reproduction and limits

Run from the repository root using the existing virtual environment in a separate working copy to preserve evidence.

~~~powershell
.\.venv\Scripts\python.exe profile_components.py
.\.venv\Scripts\python.exe benchmark_archival.py
.\.venv\Scripts\python.exe benchmark_archival.py --device async-new-1.json --depth 2
.\.venv\Scripts\python.exe benchmark_archival.py --device async-new-2.json --depth 2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

[Paired runs](docs/performance_runs.json) | [Async 1](docs/async_run1.json) | [Async 2](docs/async_run2.json) | [Tests](docs/performance_tests.txt)

[Architecture](docs/ARCHITECTURE.md) documents camera and writer lifecycle, storage limits and crash recovery. Pending work is volatile until committed. A hung driver can delay stop. Physical operation must follow the [setup guide](HARDWARE_SETUP_GUIDE.md) and [independent protocol](PHYSICAL_VALIDATION_PROTOCOL.md).
