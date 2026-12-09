# System Architecture

## Overview
The PCB inspection software prototype is structured as a modular, dependency-isolated runtime pipeline built around ONNX Runtime (`CPUExecutionProvider`), OpenCV, and NumPy—with **zero** runtime dependency on PyTorch or Ultralytics.

```
Input Image (Upload / Batch / Dataset Replay)
   │
   ▼
[pcb_roi.py]           Manual ROISpec (pixel or normalized) or full-image fallback
   │                   Extracts contiguous BGR copy; preserves input immutability
   ▼
[pcb_quality.py]       Computes 8 native-resolution quality metrics
   │                   Evaluates QualityGateConfig (disabled / advisory / enforce)
   ▼
[pcb_inference_engine.py]  Single ONNX Runtime session per process (M2_FP32_800.onnx)
   │                       Letterbox -> FP32 [1,3,800,800] -> Class-aware NMS (IoU 0.70, conf > 0.25)
   ▼
[pcb_roi.py]           Restores detection boxes to full-image coordinates & clips
   │
   ▼
[pcb_inspection.py]    Two-level confidence categorization (High > 0.55, Review 0.25–0.55)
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
- `pcb_dashboard.py`: Localhost-only (`127.0.0.1`) HTTP server using Python stdlib `ThreadingHTTPServer` (chosen over Flask to keep runtime dependencies minimal and portable).

## HTTP API Endpoints (`pcb_dashboard.py`)
- `GET /`: Responsive HTML/CSS/JS dashboard UI.
- `GET /api/health`: Model ID, SHA-256 hash, input resolution, quality-gate mode/status, replay availability.
- `POST /api/inspect`: Multipart image upload (max 16 MB, max 16.77 MP), optional `roi_json`, returns stored inspection JSON.
- `POST /api/replay`: Deterministic step replay from `pcb_group_disjoint_yolo/images/val` (labeled `dataset_replay`).
- `GET /api/history?limit=25&offset=0`: Paginated inspection history.
- `GET /api/inspection/<id>`: Full inspection record, quality metrics, timings, and detections.
- `GET /api/inspection/<id>/image/<original|annotated>`: Validated PNG artifact bytes.
- `GET /api/export`: Downloadable CSV summary with spreadsheet formula-injection escaping.

## State Precedence Policy
1. **ERROR**: Invalid/unreadable image, failed ROI, model error, or non-finite output.
2. **REACQUIRE_REQUIRED**: Active `enforce` quality gate rejected the frame.
3. **DEFECT_FLAGGED**: At least one detection with `score > 0.55` (also displays `review` detections and any quality warnings).
4. **REVIEW_REQUIRED**: No `high` detections, but at least one `review` detection (`0.25 < score <= 0.55`) OR an `advisory` quality warning.
5. **NO_DEFECT_DETECTED**: Acceptable quality and zero retained detections (`> 0.25`). Does **not** certify electrical integrity or industrial pass.
