"""Shared image quality metrics and provisional quality-gate evaluation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np


QUALITY_METRIC_NAMES = (
    "laplacian_var",
    "tenengrad",
    "gray_mean",
    "gray_std",
    "pct_dark",
    "pct_bright",
    "noise_proxy",
    "dynamic_range_p95_p5",
)


def validate_bgr_image(image: np.ndarray) -> None:
    """Validate that an image is a non-empty uint8 3-channel BGR array with finite values."""
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a numpy ndarray.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR image, got shape {image.shape}.")
    if image.shape[0] < 3 or image.shape[1] < 3:
        raise ValueError(f"Image dimensions too small for quality analysis: {image.shape[:2]}.")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got dtype {image.dtype}.")


def compute_quality_metrics(image: np.ndarray) -> tuple[dict[str, float], float]:
    """Compute image quality metrics at native resolution and return (metrics, elapsed_ms)."""
    validate_bgr_image(image)
    start = perf_counter()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_var = float(lap.var())

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    gray_mean = float(np.mean(gray))
    gray_std = float(np.std(gray))

    pct_dark = float(np.mean(gray <= 10) * 100.0)
    pct_bright = float(np.mean(gray >= 245) * 100.0)

    median_filtered = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - median_filtered.astype(np.float32))
    noise_proxy = float(np.median(residual))

    p5, p95 = np.percentile(gray, [5.0, 95.0])
    dynamic_range_p95_p5 = float(p95 - p5)

    metrics = {
        "laplacian_var": laplacian_var,
        "tenengrad": tenengrad,
        "gray_mean": gray_mean,
        "gray_std": gray_std,
        "pct_dark": pct_dark,
        "pct_bright": pct_bright,
        "noise_proxy": noise_proxy,
        "dynamic_range_p95_p5": dynamic_range_p95_p5,
    }

    for key, val in metrics.items():
        if not math.isfinite(val):
            raise ValueError(f"Non-finite quality metric '{key}': {val}")

    elapsed_ms = (perf_counter() - start) * 1000.0
    return metrics, elapsed_ms


@dataclass(frozen=True)
class QualityRuleThresholds:
    """Interpretable threshold rules for quality-gate evaluation."""

    min_laplacian_var: float | None = None
    min_tenengrad: float | None = None
    min_gray_mean: float | None = None
    max_gray_mean: float | None = None
    max_pct_dark: float | None = None
    max_pct_bright: float | None = None
    min_dynamic_range_p95_p5: float | None = None
    min_gray_std: float | None = None
    max_noise_proxy: float | None = None

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if value is None:
                continue
            ceiling = 100 if name.startswith("max_pct_") else (
                255 if name not in {"min_laplacian_var", "min_tenengrad"} else math.inf
            )
            if type(value) not in (int, float) or not 0 <= value <= ceiling or not math.isfinite(value):
                raise ValueError(f"Invalid quality threshold: {name}")
        if (self.min_gray_mean is not None and self.max_gray_mean is not None
                and self.min_gray_mean > self.max_gray_mean):
            raise ValueError("Minimum grayscale mean exceeds maximum grayscale mean.")

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


@dataclass(frozen=True)
class QualityGateConfig:
    """Configuration for quality-gate evaluation."""

    mode: str  # "disabled", "advisory", or "enforce"
    status: str  # e.g., "uncalibrated", "synthetic_provisional"
    version: str
    thresholds: QualityRuleThresholds
    provenance: dict[str, Any]

    def __post_init__(self) -> None:
        if self.mode not in ("disabled", "advisory", "enforce"):
            raise ValueError(f"Unsupported quality gate mode: {self.mode}")
        if not isinstance(self.thresholds, QualityRuleThresholds) or not isinstance(self.provenance, dict):
            raise ValueError("Invalid quality thresholds or provenance.")
        if not all(isinstance(v, str) and v.strip() for v in (self.status, self.version)):
            raise ValueError("Quality calibration status and version must be nonempty strings.")
        if self.mode == "enforce" and all(v is None for v in self.thresholds.to_dict().values()):
            raise ValueError("Enforce mode requires quality thresholds.")

    @classmethod
    def disabled(cls) -> "QualityGateConfig":
        return cls(
            mode="disabled",
            status="uncalibrated",
            version="1.0",
            thresholds=QualityRuleThresholds(),
            provenance={"note": "Quality gate disabled."},
        )

    @classmethod
    def from_json(cls, path: Path | str) -> "QualityGateConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Quality configuration must be an object.")
        thresh_data = data.get("thresholds", {})
        if not isinstance(thresh_data, dict) or thresh_data.keys() - QualityRuleThresholds.__dataclass_fields__.keys():
            raise ValueError("Unknown or malformed quality thresholds.")
        return cls(
            mode=data.get("mode", "advisory"),
            status=data.get("status", "synthetic_provisional"),
            version=data.get("version", "1.0"),
            thresholds=QualityRuleThresholds(**thresh_data),
            provenance=data.get("provenance", {}),
        )


def evaluate_quality_rules(
    metrics: dict[str, float],
    thresholds: QualityRuleThresholds,
) -> list[str]:
    """Return human-readable reasons for any violated quality thresholds."""
    reasons: list[str] = []

    for key in QUALITY_METRIC_NAMES:
        val = metrics.get(key)
        if val is None or not math.isfinite(float(val)):
            reasons.append(f"invalid_metric:{key}")
            return reasons

    checks = [
        ("min_laplacian_var", "laplacian_var", "<", "low_sharpness_laplacian"),
        ("min_tenengrad", "tenengrad", "<", "low_sharpness_tenengrad"),
        ("min_gray_mean", "gray_mean", "<", "underexposed_mean"),
        ("max_gray_mean", "gray_mean", ">", "overexposed_mean"),
        ("max_pct_dark", "pct_dark", ">", "excessive_dark_clipping"),
        ("max_pct_bright", "pct_bright", ">", "excessive_bright_clipping"),
        ("min_dynamic_range_p95_p5", "dynamic_range_p95_p5", "<", "low_dynamic_range"),
        ("min_gray_std", "gray_std", "<", "low_contrast_std"),
        ("max_noise_proxy", "noise_proxy", ">", "high_noise_proxy"),
    ]

    for thresh_attr, metric_key, op, reason_code in checks:
        cutoff = getattr(thresholds, thresh_attr)
        if cutoff is None:
            continue
        val = float(metrics[metric_key])
        if op == "<" and val < cutoff:
            reasons.append(f"{reason_code} ({metric_key}={val:.2f} < {cutoff:.2f})")
        elif op == ">" and val > cutoff:
            reasons.append(f"{reason_code} ({metric_key}={val:.2f} > {cutoff:.2f})")

    return reasons


def assess_image_quality(
    image: np.ndarray,
    config: QualityGateConfig | None = None,
) -> dict[str, Any]:
    """Compute quality metrics and evaluate against QualityGateConfig."""
    if config is None:
        config = QualityGateConfig.disabled()

    metrics, quality_ms = compute_quality_metrics(image)
    reasons = [] if config.mode == "disabled" else evaluate_quality_rules(metrics, config.thresholds)

    if config.mode == "disabled":
        gate_status = "DISABLED"
        rejected = False
    elif config.mode == "advisory":
        gate_status = "ADVISORY_WARNING" if reasons else "OK"
        rejected = False
    elif config.mode == "enforce":
        gate_status = "REJECTED" if reasons else "OK"
        rejected = bool(reasons)
    else:
        raise ValueError(f"Unsupported quality gate mode: {config.mode}")

    return {
        "metrics": metrics,
        "quality_ms": quality_ms,
        "gate_mode": config.mode,
        "calibration_status": config.status,
        "gate_status": gate_status,
        "rejected": rejected,
        "reasons": reasons,
    }
