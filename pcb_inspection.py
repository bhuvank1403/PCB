"""Portable PCB inspection service integrating ROI, quality gate, and ONNX inference."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from pcb_inference_engine import COLORS, NAMES, CLASS_NAMES, PCBInferenceEngine
from pcb_quality import QualityGateConfig, assess_image_quality
from pcb_roi import ROISpec, ResolvedROI, extract_roi, restore_roi_detections


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "onnx_export_results" / "M2_FP32_800.onnx"
DEFAULT_QUALITY_PATH = BASE_DIR / "quality_gate_results" / "quality_gate_config.json"

STATE_ERROR = "ERROR"
STATE_REACQUIRE = "REACQUIRE_REQUIRED"
STATE_DEFECT_FLAGGED = "DEFECT_FLAGGED"
STATE_REVIEW_REQUIRED = "REVIEW_REQUIRED"
STATE_NO_DEFECT = "NO_DEFECT_DETECTED"

HIGH_CONF_THRESHOLD = 0.55
REVIEW_CONF_THRESHOLD = 0.25


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def categorize_detections(
    detections: np.ndarray,
    review_threshold: float = REVIEW_CONF_THRESHOLD,
    high_threshold: float | None = HIGH_CONF_THRESHOLD,
    names=CLASS_NAMES,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Convert Nx6 detections into JSON-serializable records with confidence bands."""
    class_counts: dict[str, dict[str, int]] = {
        name: {"total": 0, "high": 0, "review": 0} for name in names.values()
    }
    records: list[dict[str, Any]] = []

    if detections is None or len(detections) == 0:
        return records, class_counts

    for row in detections:
        score = float(row[4])
        if score <= review_threshold:
            continue
        cls_id = int(row[5])
        cls_name = names[cls_id]
        band = "high" if high_threshold is not None and score > high_threshold else "review"

        if cls_name not in class_counts:
            class_counts[cls_name] = {"total": 0, "high": 0, "review": 0}
        class_counts[cls_name]["total"] += 1
        class_counts[cls_name][band] += 1

        records.append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "score": score,
                "x1": float(row[0]),
                "y1": float(row[1]),
                "x2": float(row[2]),
                "y2": float(row[3]),
                "band": band,
            }
        )

    return records, class_counts


def determine_inspection_state(
    detections: list[dict[str, Any]],
    quality_result: dict[str, Any] | None,
    error: str | None = None,
) -> str:
    """Explicit state precedence policy.

    1. Error -> ERROR
    2. Enforced quality rejection -> REACQUIRE_REQUIRED
    3. Any high-confidence detection -> DEFECT_FLAGGED
    4. Any review-band detection OR advisory quality warning -> REVIEW_REQUIRED
    5. Acceptable quality and zero retained detections -> NO_DEFECT_DETECTED
    """
    if error:
        return STATE_ERROR

    if quality_result is not None and bool(quality_result.get("rejected", False)):
        return STATE_REACQUIRE

    has_high = any(d["band"] == "high" for d in detections)
    if has_high:
        return STATE_DEFECT_FLAGGED

    has_review = any(d["band"] == "review" for d in detections)
    has_quality_warning = bool(quality_result and quality_result.get("reasons"))
    if has_review or has_quality_warning:
        return STATE_REVIEW_REQUIRED

    return STATE_NO_DEFECT


def draw_inspection_result(
    image: np.ndarray,
    result: dict[str, Any],
    resolved_roi: ResolvedROI | None = None,
) -> np.ndarray:
    """Render detections, ROI bounds, state banner, and compact legend without obscuring defects."""
    profile = result.get("profile", "M2")
    colors = COLORS[profile]
    canvas = image.copy()
    h, w = canvas.shape[:2]

    if resolved_roi is not None and not resolved_roi.is_full_image:
        cv2.rectangle(
            canvas,
            (resolved_roi.x1, resolved_roi.y1),
            (resolved_roi.x2 - 1, resolved_roi.y2 - 1),
            (200, 200, 200),
            1,
        )

    for det in result.get("detections", []):
        x1 = int(round(det["x1"]))
        y1 = int(round(det["y1"]))
        x2 = int(round(det["x2"]))
        y2 = int(round(det["y2"]))
        cls_id = int(det["class_id"])
        color = colors.get(cls_id, (255, 255, 255))
        thickness = 2 if det["band"] == "high" else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        tag = "H" if det["band"] == "high" else "R"
        label = f"{det['class_name']} {det['score']:.2f} [{tag}]"
        ty = y1 - 5 if y1 > 46 else min(h - 6, y2 + 14)
        cv2.putText(
            canvas,
            label,
            (max(2, x1), ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    state = result.get("state", STATE_ERROR)
    state_colors = {
        STATE_DEFECT_FLAGGED: (0, 0, 230),
        STATE_REVIEW_REQUIRED: (0, 165, 255),
        STATE_REACQUIRE: (0, 140, 255),
        STATE_NO_DEFECT: (0, 180, 0),
        STATE_ERROR: (0, 0, 200),
    }
    banner_color = state_colors.get(state, (220, 220, 220))
    high_cnt = sum(1 for d in result.get("detections", []) if d["band"] == "high")
    rev_cnt = sum(1 for d in result.get("detections", []) if d["band"] == "review")

    # Add header & footer strips outside original image area so defects near edges are never covered.
    header_h = 30
    footer_h = 24
    out = np.full((h + header_h + footer_h, w, 3), 24, dtype=np.uint8)
    out[header_h : header_h + h, :w] = canvas

    cv2.putText(
        out,
        f"{state} | High: {high_cnt} | Review: {rev_cnt}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        banner_color,
        1,
        cv2.LINE_AA,
    )

    x_cursor = 10
    for cls_id, cls_name in NAMES[profile].items():
        c = colors[cls_id]
        cv2.rectangle(out, (x_cursor, h + header_h + 7), (x_cursor + 10, h + header_h + 17), c, -1)
        cv2.putText(
            out,
            cls_name,
            (x_cursor + 14, h + header_h + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        x_cursor += max(92, 24 + 8 * len(cls_name))

    return out


class PCBInspectionService:
    """Thread-safe single-session inspection service wrapping ROI, quality gate, and ONNX engine."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        threads: int = 4,
        review_threshold: float = REVIEW_CONF_THRESHOLD,
        high_threshold: float = HIGH_CONF_THRESHOLD,
        iou_threshold: float = 0.70,
        max_det: int = 300,
        quality_config: QualityGateConfig | None = None,
        roi_spec: ROISpec | None = None,
        allow_roi_clip: bool = False,
        profile: str | None = None,
    ) -> None:
        env_model = os.environ.get("PCB_MODEL_PATH")
        if type(threads) is not int or threads < 1:
            raise ValueError("CPU threads must be a positive integer.")
        if not 0 <= review_threshold < high_threshold <= 1 or not 0 < iou_threshold <= 1:
            raise ValueError("Invalid confidence or IoU thresholds.")
        if type(max_det) is not int or max_det <= 0:
            raise ValueError("Maximum detections must be a positive integer.")
        self.threads = threads
        chosen_model = Path(model_path or env_model or DEFAULT_MODEL_PATH)
        if not chosen_model.exists():
            raise FileNotFoundError(
                f"ONNX model not found at '{chosen_model}'. "
                "Provide --model / PCB_MODEL_PATH pointing to an exported ONNX file."
            )

        self.model_path = chosen_model
        self.model_id = chosen_model.name
        self.review_threshold = float(review_threshold)
        self.high_threshold = float(high_threshold)
        self.quality_config = quality_config or QualityGateConfig.from_json(DEFAULT_QUALITY_PATH)
        self.default_roi_spec = roi_spec
        self.allow_roi_clip = allow_roi_clip

        self.engine = PCBInferenceEngine(
            chosen_model,
            threads=threads,
            confidence=self.review_threshold,
            iou_threshold=iou_threshold,
            max_det=max_det,
            profile=profile,
        )
        self.model_hash = self.engine.digest
        self.profile = self.engine.profile
        if self.profile == "R2":
            if review_threshold != 0.25:
                raise ValueError("R2 requires exploratory confidence >0.25")
            self.high_threshold = None
            self.quality_config = self._quality(self.quality_config)

    def _quality(self, config):
        if self.profile == "R2":
            return replace(config, mode="advisory", status="unvalidated_manufactured_pcb")
        return config

    def inspect_image(
        self,
        image: np.ndarray | None,
        source: str = "image",
        source_name: str = "unknown",
        roi_spec: ROISpec | None = None,
        quality_config: QualityGateConfig | None = None,
        render_annotated: bool = True,
        read_ms: float = 0.0,
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        """Run the full inspection pipeline on an in-memory BGR uint8 image."""
        wall_start = perf_counter()
        active_roi_spec = roi_spec if roi_spec is not None else self.default_roi_spec
        active_q_cfg = quality_config if quality_config is not None else self.quality_config

        active_q_cfg = self._quality(active_q_cfg)
        names = self.engine.names
        timings = {
            "read_ms": float(read_ms),
            "roi_ms": 0.0,
            "quality_ms": 0.0,
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "postprocess_ms": 0.0,
            "draw_ms": 0.0,
            "total_ms": 0.0,
        }
        timestamp_utc = datetime.now(timezone.utc).isoformat()

        def _error_response(err_msg: str, resolved: ResolvedROI | None = None) -> tuple[dict[str, Any], None]:
            timings["total_ms"] = (perf_counter() - wall_start) * 1000.0
            payload = {
                "state": STATE_ERROR,
                "source": source,
                "source_name": source_name,
                "timestamp_utc": timestamp_utc,
                "profile": self.profile, "model_id": self.model_id,
                "model_hash": self.model_hash,
                "resolution": int(self.engine.size),
                "review_threshold": self.review_threshold,
                "high_threshold": self.high_threshold,
                "detections": [],
                "class_counts": {n: {"total": 0, "high": 0, "review": 0} for n in names.values()},
                "roi": resolved.to_dict() if resolved is not None else None,
                "quality": None,
                "timings_ms": timings,
                "error": err_msg,
                "notes": [
                    "Confidence scores are not calibrated probabilities.",
                    "NO_DEFECT_DETECTED does not certify electrical integrity.",
                ],
            }
            return payload, None

        if image is None or not isinstance(image, np.ndarray):
            return _error_response("Input image is empty or unreadable.")
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            return _error_response(
                f"Expected uint8 HxWx3 BGR image, got shape={getattr(image, 'shape', None)}, "
                f"dtype={getattr(image, 'dtype', None)}."
            )

        try:
            roi_start = perf_counter()
            roi_crop, resolved_roi = extract_roi(
                image, roi_spec=active_roi_spec, allow_clip=self.allow_roi_clip, copy=False
            )
            timings["roi_ms"] = (perf_counter() - roi_start) * 1000.0
        except Exception as exc:
            return _error_response(f"ROI extraction failed: {exc}")

        try:
            quality_result = assess_image_quality(roi_crop, active_q_cfg)
            timings["quality_ms"] = float(quality_result["quality_ms"])
        except Exception as exc:
            return _error_response(f"Quality assessment failed: {exc}", resolved=resolved_roi)

        det_records: list[dict[str, Any]] = []
        class_counts = {n: {"total": 0, "high": 0, "review": 0} for n in names.values()}
        error_msg: str | None = None

        if not quality_result["rejected"]:
            try:
                raw_det, eng_timing = self.engine.predict(roi_crop)
                timings["preprocess_ms"] = float(eng_timing["preprocess_ms"])
                timings["inference_ms"] = float(eng_timing["inference_ms"])
                timings["postprocess_ms"] = float(eng_timing["postprocess_ms"])

                restored = restore_roi_detections(raw_det, resolved_roi, clip_to_full_image=True)
                det_records, class_counts = categorize_detections(
                    restored,
                    review_threshold=self.review_threshold,
                    high_threshold=self.high_threshold, names=names,
                )
            except Exception as exc:
                error_msg = f"Inference failed: {exc}"

        state = determine_inspection_state(det_records, quality_result, error=error_msg)

        result: dict[str, Any] = {
            "state": state,
            "source": source,
            "source_name": source_name,
            "timestamp_utc": timestamp_utc,
            "profile": self.profile, "model_id": self.model_id,
            "model_hash": self.model_hash,
            "resolution": int(self.engine.size),
            "review_threshold": self.review_threshold,
            "high_threshold": self.high_threshold,
            "detections": det_records,
            "class_counts": class_counts,
            "roi": resolved_roi.to_dict(),
            "quality": quality_result,
            "timings_ms": timings,
            "error": error_msg,
            "notes": [
                "Confidence scores are not calibrated probabilities.",
                "NO_DEFECT_DETECTED does not certify electrical integrity.",
            ],
        }

        annotated: np.ndarray | None = None
        if render_annotated and error_msg is None:
            draw_start = perf_counter()
            annotated = draw_inspection_result(image, result, resolved_roi=resolved_roi)
            timings["draw_ms"] = (perf_counter() - draw_start) * 1000.0

        timings["total_ms"] = (perf_counter() - wall_start) * 1000.0
        return result, annotated

    def inspect_file(
        self,
        path: Path | str,
        source: str = "file",
        roi_spec: ROISpec | None = None,
        quality_config: QualityGateConfig | None = None,
        render_annotated: bool = True,
    ) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
        """Read an image file from disk and inspect it."""
        file_path = Path(path)
        read_start = perf_counter()
        image = cv2.imread(str(file_path))
        read_ms = (perf_counter() - read_start) * 1000.0
        result, annotated = self.inspect_image(
            image=image,
            source=source,
            source_name=file_path.name,
            roi_spec=roi_spec,
            quality_config=quality_config,
            render_annotated=render_annotated,
            read_ms=read_ms,
        )
        return result, image, annotated
