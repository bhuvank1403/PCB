# System Architecture

## Overview
The PCB inspection software prototype is structured as a modular, dependency-isolated runtime pipeline built around ONNX Runtime (`CPUExecutionProvider`), OpenCV, and NumPy—with **zero** runtime dependency on PyTorch or Ultralytics.

```
Input Image (Upload / Batch / Dataset Replay / Explicit Physical Capture)
   │
   ▼
[pcb_roi.py]           Manual ROISpec (pixel or normalized) or full-image fallback
   │                   Extracts contiguous BGR copy; preserves input immutability
   ▼
[pcb_quality.py]       Computes 8 native-resolution quality metrics
   │                   Evaluates QualityGateConfig (disabled / advisory / enforce)
   ▼
[pcb_inference_engine.py]  Single ONNX Runtime session per process (M2 or R2 FP32)
   │                       Letterbox -> FP32 [1,3,800,800] -> Class-aware NMS (IoU 0.70, conf > 0.25)
   ▼
[pcb_roi.py]           Restores detection boxes to full-image coordinates & clips
   │
   ▼
[pcb_inspection.py]    M2 confidence categorization (High > 0.55, Review 0.25–0.55)
   │                   Explicit state precedence: ERROR > REACQUIRE_REQUIRED > DEFECT_FLAGGED > REVIEW_REQUIRED > NO_DEFECT_DETECTED
   ▼
[pcb_storage.py]       Transactional SQLite persistence (inspections + detections) & safe CSV export
[pcb_dashboard.py]     Localhost HTTP server (ThreadingHTTPServer) & responsive UI
```

## Runtime Modules
- `pcb_inference_engine.py`: Standalone ONNX Runtime inference engine (`PCBInferenceEngine`), letterbox preprocessing, decoding, and class-aware NMS.
- `pcb_roi.py`: `ROISpec`, `ResolvedROI`, `resolve_roi`, `extract_roi`, `restore_roi_detections`.
- `pcb_quality.py`: `compute_quality_metrics` (Laplacian variance, Tenengrad, grayscale mean/std, dark/bright clipping %, 3×3 median residual noise proxy, P95-P5 dynamic range), `QualityGateConfig`, `assess_image_quality`.
- `pcb_inspection.py`: `PCBInspectionService`, `categorize_detections`, `determine_inspection_state`, `draw_inspection_result`.
- `pcb_storage.py`: `InspectionStore` (SQLite with WAL mode, foreign keys, schema versioning, UUID artifact storage, formula-injection-safe CSV export).
- `pcb_batch_replay.py`: CLI for batch folder inspection and deterministic validation-set replay benchmarking.
- `pcb_dashboard.py` serves the loopback UI and API. It admits up to eight request workers and one upload, replay or capture operation at a time. Body reads have a ten-second deadline. Native model or camera calls can continue independently of a client timeout.
- `pcb_camera.py` opens a configured device only during an explicit capture, requests width/height and optional focus/exposure, reads and timestamps a frame, and releases the device even on failure. Availability is verified at capture time. Dataset replay, physical capture and simulated camera are distinct source categories.
- Pillow inspects image dimensions before OpenCV decode. NumPy converts to FP32 RGB NCHW, and ONNX Runtime runs on CPU. The inverse maps XYXY edges through actual integer letterbox borders and axis-specific rounded gains. ROI restoration adds the crop origin.

## HTTP API Endpoints (`pcb_dashboard.py`)
- `GET /`: Responsive HTML/CSS/JS dashboard UI.
- `GET /api/health` returns model, SHA-256, input resolution, platform, CPU threads, gate, camera/replay availability and storage budget.
- `POST /api/inspect` accepts one JPEG, PNG, BMP, WebP or TIFF file in the multipart `image` field. It accepts an optional `roi_json` object with numeric `x`, `y`, `width`, `height` and optional Boolean `normalized`. The body is limited to 16 MiB, and the decoded image to 16,777,216 pixels and 8192 pixels per side.
- `POST /api/replay` accepts a JSON object with integer `start_index` in the available dataset and `count` from 1 through 20. It returns `processed`, `next_index`, `measured_fps` and `last_inspection`. The browser requests one frame at a time to show progress.
- `POST /api/camera` accepts `{}` and captures one frame when a camera is configured. The default deployment disables hardware capture. It returns 503 when capture is unavailable.
- `GET /api/history?limit=25&offset=0` returns paginated records. Limit is 1 through 200. Optional filters are `search` (filename substring), `state`, `source` and `defect`.
- `GET /api/analytics` aggregates stored inspection states, classes, confidence bands and the latest 20 inspection timings.
- `GET /api/inspection/<id>`: Full inspection record, quality metrics, timings, and detections.
- `GET /api/inspection/<id>/image/<original|annotated>`: Validated PNG artifact bytes.
- `GET /api/export`: Downloadable CSV summary with spreadsheet formula-injection escaping.

The API returns 400 for malformed inputs, 403 for a nonlocal Host or Origin, 409 when another operation owns the inspection slot, 413 for oversized payloads, 422 for a persisted inspection `ERROR` and 507 when the storage budget is reached. A disconnected client may miss a completed transaction. Inspect history before retrying an uncertain operation.

## Storage and performance

The database uses WAL, foreign keys and transactional inspection/detection inserts. Original and annotated artifacts use UUID names alongside the database. Successful commits reference the written PNGs. Exception handling removes newly created files when an insert fails. A process crash can leave unreferenced files. The configurable dashboard budget includes database files, SQLite sidecars and artifact PNGs. There is an 80% warning and no automatic deletion. Live results report measured persistence and sampled RSS. Historical records keep the inspection stage timings, with application latency including persistence available in the live response.

## State Precedence Policy
1. **ERROR**: Invalid/unreadable image, failed ROI, model error, or non-finite output.
2. **REACQUIRE_REQUIRED**: Active `enforce` quality gate rejected the frame.
3. **DEFECT_FLAGGED**: M2 only. At least one detection with `score > 0.55` (also displays `review` detections and any quality warnings).
4. **REVIEW_REQUIRED**: R2 scores above 0.25 always require review. For M2, no high detections, but at least one `review` detection (`0.25 < score <= 0.55`) OR an `advisory` quality warning.
5. **NO_DEFECT_DETECTED**: The inspection retained zero visual detections above 0.25, and the quality policy did not require action. Electrical integrity requires separate testing.

Confidence scores are detector outputs and are not calibrated probabilities.


## Profile boundary

Startup pins one verified byte stream to a session. SHA-256 selects the expected profile and resolution. The engine checks metadata order and FP32 shapes before serving requests. No HTTP route changes the model. Upload, replay and camera capture share the same operation lock. R2 forces advisory quality even on per-image overrides. An inference exception produces ERROR without an annotated verdict.

Each inspection stores model filename, hash, resolution and per-detection names. History spans profiles and renders stored labels. Analytics use the active hash, including recent latency. Existing rows need no schema change. CSV includes the hash. See [algorithms](ALGORITHMS.md).
## Camera and storage lifecycle

The service borrows a read-only ROI view during synchronous computation. Public extract_roi still copies by default. Full-resolution grayscale histograms provide tails, linear percentiles and median residual. Model pixels and output coordinates remain unchanged.

POST /api/camera opens one frame. POST /api/camera/start and /api/camera/stop take an empty JSON object. GET /api/camera/status returns configuration and session counters without probing hardware. A configured USB or CSI device opens only after an explicit capture request. The capture thread keeps one latest frame. Overwritten frames and the unconsumed frame at stop count as dropped. Each consumed frame passes directly to the existing inspection service. UTC timestamps are host read-completion times. The dashboard excludes competing captures, uploads and replays while running.

Camera stream archive_depth defaults to 0 (synchronous). Values 1 through 8 bound accepted jobs including the active write. The single inspection producer blocks at capacity. Each submitted job owns its frame buffers until completion. Async futures expose individual completion or failure. Session status exposes pending, completed and failed counts and the latest committed ID. Errors stop the stream. Stop and server close join acquisition, then drain the writer. One-shot requests remain synchronous.

retention defaults to both. original skips annotated persistence and metadata skips both PNGs. Existing rows are never purged. png_compression defaults to null for the OpenCV default or accepts an integer 0 through 9. PNGs are lossless, written exclusively and flushed before SQLite commit. The two image tasks run concurrently. Ordinary exceptions clean only files created for the failed transaction. Forced termination can leave orphan files or lose RAM-only pending work. Reconcile after unclean shutdown. Monitor the storage budget, which scans existing artifacts. Backup and rotate explicitly. Storage timing for streams includes waiting for capacity. Use the [hardware guide](../HARDWARE_SETUP_GUIDE.md) for operation.
