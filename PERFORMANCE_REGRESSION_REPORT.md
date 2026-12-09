# PCB inspection performance regression

**Finding.** Windows CPU placement reproduced the major slowdown on both versions. In the unrestricted comparison, all 50 placement samples in each of the three slow processes were on efficiency cores. The baseline itself produced 322.43 ms mean ONNX inference in one unrestricted run. Pinning either build to the performance cores substantially reduced latency. The evidence supports a host execution effect and provides no basis for attributing the historical 5.3× increase to the software changes. The exact historical CPU placement, clock, and cause of the individual 84 ms draw remain unknown. No production code or settings were changed.

## Incident and timing boundaries

The history database was opened read-only. Inspections #14 and #24 both replayed `group44000_44000072_test.jpg` at full-frame 640×640, using `M2_FP32_800.onnx` with SHA-256 `abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759`. Both have quality status `OK`.

| Stage | #14 (ms) | #24 (ms) | Increase (ms) |
| --- | ---: | ---: | ---: |
| File read and decode | 3.63 | 7.15 | 3.52 |
| ROI | 0.41 | 1.37 | 0.96 |
| Quality | 17.02 | 58.37 | 41.35 |
| Preprocess | 7.24 | 25.63 | 18.39 |
| ONNX inference | 54.80 | 261.44 | 206.64 |
| Postprocess | 1.02 | 2.82 | 1.80 |
| Drawing | 0.95 | 84.00 | 83.05 |
| Stored total | 82.40 | 438.23 | 355.83 |

Rows #15 through #24 all exceeded 421 ms. The first was 689.58 ms and the tenth was 438.23 ms, so a cold first request alone cannot account for it. ONNX inference explains 206.64 ms of the 355.83 ms increase. Drawing and quality account for another 124.40 ms. The stored rows have no processor placement, frequency, process CPU, power or competing process telemetry from the incident.

For #24, summing all stage values at full precision gives **440.7726 ms**. `inspect_file` times file reading before it calls `inspect_image`. The `total_ms` stopwatch starts inside `inspect_image` and includes the in-memory pipeline. The named in-memory stages add to **433.6217 ms**. The remaining **4.6072 ms** covers uninstrumented work such as quality-rule evaluation, coordinate restoration and confidence categorization, creating the result, and instrumentation overhead. Hence `440.7726 − 7.1509 + 4.6072 = 438.2289 ms`. The difference is a measurement boundary, with only minor rounding in the displayed numbers.

The stored total excludes SQLite, PNG persistence, HTTP, rendering in the browser, and model initialization. The live dashboard's application value adds measured persistence to the stored total. A file replay's read stage still lies outside that value. This investigation uses an external stopwatch around the file read, complete inspection and persistence to measure application latency consistently for both versions.

## Controlled protocol

The runner extracts the five baseline runtime modules from Git object `97505b5` into a temporary directory and copies the current modules to a second directory. Every trial starts a fresh child process from its own working directory. Both versions use the same existing virtual environment, the same ONNX asset, advisory gate configuration, full-image ROI, confidence and IoU settings, frame selection, and annotation. One warmed service and ONNX Runtime session are reused throughout each trial. The seed-42 manifest contains 50 validation images. Each trial warms up with the first five images using the complete inference and annotation path, then measures all 50. The comparison alternates execution order and runs one worker at a time. Each worker writes original and annotated PNGs and SQLite records into its own temporary directory. No production database is used in the timed runs.

RSS is process resident memory sampled at frame boundaries. FPS is 1,000 divided by mean external application latency for sequential frames, excluding the sampling and hashing done between frames. The evidence includes model and image SHA-256 hashes, output signatures and individual stage timings. The Windows worker samples overall CPU utilization and process CPU-time deltas. The affinity trials also record the main thread's logical CPU after each frame and Windows power status. Those placement samples do not identify ORT worker placement on every inference or measure instantaneous CPU frequency.

## CPU placement, power and contention

Windows CPU-set information for the i5-12450HX reported 12 logical processors on eight physical cores. The placement group `0,2,4,6` contains one logical processor from each of the four performance cores. The group `8,9,10,11` contains the four efficiency cores. Each worker set its own affinity before importing OpenCV and ONNX Runtime. ORT used four intra-op threads and one inter-op thread in every placement trial. OpenCV used one thread. The experiments altered no system-wide power or affinity settings.

| Affinity | Round | Version | App mean / median / p95 (ms) | FPS | Max RSS (MiB) | Inspection mean (ms) | ORT mean (ms) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Performance | 1 | 97505b5 | 128.81 / 128.09 / 138.71 | 7.76 | 216.46 | 92.96 | 63.30 |
| Performance | 1 | Current | 117.88 / 116.09 / 131.76 | 8.48 | 210.54 | 90.78 | 61.73 |
| Efficiency | 1 | 97505b5 | 254.88 / 239.41 / 345.94 | 3.92 | 216.61 | 203.01 | 157.14 |
| Efficiency | 1 | Current | 240.35 / 238.03 / 267.98 | 4.16 | 210.11 | 193.73 | 145.38 |
| Efficiency | 2 | Current | 693.28 / 637.49 / 995.79 | 1.44 | 210.32 | 582.54 | 447.71 |
| Efficiency | 2 | 97505b5 | 486.87 / 451.83 / 651.14 | 2.05 | 214.42 | 401.21 | 303.23 |
| Performance | 2 | Current | 291.25 / 262.11 / 419.75 | 3.43 | 210.59 | 236.54 | 165.16 |
| Performance | 2 | 97505b5 | 250.78 / 248.32 / 286.20 | 3.99 | 214.34 | 195.35 | 137.50 |

For each build, the efficiency-core mean was 1.94–2.38× its performance-core mean in the corresponding round. The first performance-core pair was closely matched in quality, preprocessing, inference and drawing, and the current build was slightly faster. Both versions slowed substantially in round 2. On the exact image from #24, the five warmed inspection replays gave current medians of 92.6 and 194.7 ms on performance cores and 180.1 and 532.7 ms on efficiency cores. The baseline medians were 90.4 and 201.1 ms on performance cores and 198.9 and 351.4 ms on efficiency cores. All 50 results and annotation pixel hashes matched in all eight placement trials. [Placement samples and per-stage distributions](benchmark_results/performance_regression_cpu_placement.json)

The laptop ran Windows Balanced on battery at 57–59% during these trials. Battery Saver reported off and the configured AC/DC maximum processor state was 100%. During an efficiency-core run, Windows processor counters showed all four efficiency cores at 100% processor time and reported 1,466 MHz for those cores, versus 2,400 MHz on the performance cores in that sample. The reported whole-machine CPU load in the placement trials averaged 39.0–50.2% per run, while the inspection process consumed roughly 2.65–3.76 core equivalents. A whole-machine average can hide saturated cores on a 12-logical-processor system.

The slower interval coincided with higher Vivaldi, IDE, desktop compositor and system activity. One Vivaldi process used about 70% of one logical CPU during each slow efficiency-core run. Process-level CPU counters establish concurrent demand. They cannot attribute an individual timing spike to a process or establish the incident's historical clock, power or scheduling state. No applications were closed and no power plan was changed.

## Runtime review

- **Session reuse.** The dashboard creates one inspection service at server startup. The service constructs one ORT CPU session and reuses it for upload and replay. The paired runner verifies session identity after every measured image. The ORT timer measures `session.run`; initialization is a separate cold-start measurement. The baseline and current inference configuration use sequential graph execution, four intra-op and one inter-op threads at the default setting. Neither creates a session for each image.
- **OpenCV and oversubscription.** Both engines call `cv2.setNumThreads(1)`. There is no additional default OpenCV pool competing with the ORT pool inside these trials. ORT's four inference participants can still contend for eligible cores with Windows and other processes. The thread sweep uses separate fresh processes and is diagnostic, given the observed host variability.
- **Quality.** Both configurations ran all eight metrics at native resolution using the same advisory rules. In the first performance-core pair, mean quality time was 18.15 ms on the baseline and 17.73 ms on current. In the second efficiency-core pair it rose to 58.00 and 79.47 ms. This scales with the slowdown seen in other CPU stages. Validation changes run at configuration load, and defaulting to advisory does not add a second quality pass.
- **Drawing.** Both builds use the same annotation routine and render settings. First-round performance-core drawing averaged 1.41 ms in both builds with byte-identical annotations. The slowest efficiency-core run averaged 6.15 ms drawing. The specific 84 ms in #24 was not reproduced as a sustained drawing cost. The drawing timer is wall clock, so an interruption during a draw is counted there. PNG encoding and persistence occur after that timer.
- **Cold start.** On the first performance-core pair, service creation took 131.1 ms baseline and 100.1 ms current. The first ORT calls were 96.5 and 75.8 ms compared with medians of 62.3 and 61.2 ms for the measured frames. In the slow efficiency-core current run, the first inference was 153.4 ms, versus 408.6 ms median after warmup. Cold-start cost exists, and it does not explain a sustained slowdown across already-warmed frames.
- **Source changes.** The hardening change to letterbox gain is applied in postprocessing, after the timed ORT call. The inference session and pixel preprocessing operations are otherwise shared. SQLite and image-artifact hardening occur outside inspection stage timers.

## Unrestricted paired runs

Each row is a fresh process with 50 measured images and five warmup frames. Rows appear in execution order.

| Pair | Version | App mean / median / p95 (ms) | FPS | Max RSS (MiB) | In-memory inspection mean (ms) | Main-thread CPU samples P / E |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 97505b5 | 503.24 / 443.82 / 684.74 | 1.99 | 214.55 | 413.35 | 0 / 50 |
| 1 | Current | 435.76 / 428.41 / 475.99 | 2.29 | 210.65 | 360.51 | 0 / 50 |
| 2 | Current | 428.41 / 416.02 / 470.39 | 2.33 | 210.36 | 352.24 | 0 / 50 |
| 2 | 97505b5 | 133.53 / 132.65 / 157.72 | 7.49 | 214.05 | 95.49 | 49 / 1 |
| 3 | 97505b5 | 145.13 / 151.27 / 161.85 | 6.89 | 213.86 | 95.69 | 50 / 0 |
| 3 | Current | 120.31 / 117.04 / 134.79 | 8.31 | 210.29 | 96.60 | 48 / 2 |

Comparing pair 2 by version alone would misleadingly suggest a 3.2× regression. Pair 1, with both processes on efficiency cores throughout sampled frames, shows the current build faster. Pair 3, with both mostly on performance cores, shows essentially the same in-memory inspection time.

### Per-stage means (ms)

| Pair/version | Read | ROI | Quality | Preprocess | ONNX | Postprocess | Drawing | Storage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 baseline | 6.53 | 1.15 | 53.53 | 25.09 | 322.43 | 3.57 | 3.91 | 82.53 |
| 1 current | 6.35 | 1.01 | 50.80 | 23.10 | 275.54 | 3.42 | 3.37 | 68.12 |
| 2 current | 5.76 | 0.86 | 44.52 | 21.80 | 274.89 | 3.49 | 3.38 | 69.63 |
| 2 baseline | 2.24 | 0.43 | 17.42 | 6.80 | 66.88 | 1.14 | 1.43 | 35.47 |
| 3 baseline | 2.16 | 0.42 | 17.30 | 6.89 | 67.18 | 1.09 | 1.39 | 46.94 |
| 3 current | 2.11 | 0.42 | 17.70 | 7.03 | 67.59 | 1.11 | 1.41 | 21.30 |

Storage times include PNG writes and SQLite commit with a fresh store. Dashboard request parsing and storage quota scans were outside this controlled benchmark. All six four-thread trials gave exact output and annotation matches across the full manifest. [All stage means, medians, p95s, and frame samples](benchmark_results/performance_regression_pairs.json)

### Thread sweeps on the current implementation

The sweep ran sequentially after the unrestricted pairs, one fresh trial per configuration, with no affinity restriction.

| ORT intra-op / OpenCV threads | ORT mean (ms) | App mean / median / p95 (ms) | FPS | Max RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 2 / 1 | 112.12 | 175.40 / 169.61 / 223.47 | 5.70 | 210.18 |
| 8 / 1 | 59.29 | 116.21 / 112.21 / 127.46 | 8.61 | 211.30 |
| 4 / 4 | 70.70 | 126.97 / 127.09 / 138.97 | 7.88 | 210.55 |
| 1 / 1 | 302.80 | 387.09 / 351.16 / 455.95 | 2.58 | 209.06 |
| 4 / 1 | 68.81 | 126.91 / 127.61 / 137.96 | 7.88 | 210.31 |

Increasing OpenCV threads from one to four reduced mean preprocessing from 6.89 to 5.98 ms, with effectively unchanged application latency. Eight ORT threads reduced mean inference by 9.52 ms against the last four-thread trial. Whole-machine CPU utilization averaged 74.5% in that eight-thread run and 40.7% in the four-thread run. Eight-thread output retained every class, confidence band, inspection state, and annotated pixel, with maximum absolute differences of 0.000092 px and 0.00000072 score. Those small differences caused the first exploratory sweep's bit-for-bit aggregate assertion to fail. The repeated sweep separated exact hashes from numerical and classification agreement and retained the raw output. The mixed CPU placement and higher CPU use do not justify changing the default thread count based on these runs.

## Changes, verification and limitations

- Added `benchmark_performance_regression.py`, this report, and versioned-by-filename benchmark evidence. The dashboard, model, confidence thresholds, production runtime and inspection history were left untouched. No training, commit or push was performed.
- **PASS** for all 19 automated regression tests and `git diff --check`. The clean 200-image validation reproduced the historical counts at confidence 0.25 (1,092 TP, 358 FP, 93 FN) and 0.55 (1,039 TP, 179 FP, 146 FN). The 50-image historical replay check matched all 331 detections. The independent ROI regression passed every case, with minimum comparison IoU 0.9999957. [ROI verification](benchmark_results/performance_regression_roi.json)
- This investigation establishes CPU placement as a causal performance factor on this Windows laptop. Host activity and on-battery frequency behavior limit how precisely the paired scores estimate code overhead. AC power, thermal conditions during the original incident, and ORT worker-level scheduling were outside the measurements.

```powershell
.\.venv\Scripts\python.exe benchmark_performance_regression.py benchmark_results/my_pairs.json --sweep
.\.venv\Scripts\python.exe benchmark_performance_regression.py benchmark_results/my_placement.json --pairs 2 --placement-sweep
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe verify_roi_nonsquare.py --output benchmark_results/my_roi_check.json
.\.venv\Scripts\python.exe -c "from verify_hardening_validation import verify_replay, verify_clean; print(verify_replay()); print(verify_clean())"
```

Use new output filenames. The placement command uses the tested laptop's logical CPU IDs.
