"""Manual configurable ROI extraction and coordinate restoration for PCB inspection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ROISpec:
    """Manual ROI specification in pixel or normalized [0, 1] coordinates.

    For normalized coordinates, pixel bounds are computed with `round(norm * dim)`
    for x, y, width, and height.
    """

    x: float
    y: float
    width: float
    height: float
    normalized: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ROISpec | None":
        if data is None:
            return None
        if not isinstance(data, dict) or data.keys() - {"x", "y", "width", "height", "normalized"}:
            raise ValueError("ROI must contain x, y, width and height.")
        values = [data[key] for key in ("x", "y", "width", "height")]
        normalized = data.get("normalized", False)
        if type(normalized) is not bool or not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError("ROI coordinates must be finite numbers and normalized must be boolean.")
        x, y, width, height = values
        if min(x, y) < 0 or min(width, height) <= 0:
            raise ValueError("ROI origin must be nonnegative and dimensions positive.")
        if normalized and (x + width > 1 or y + height > 1):
            raise ValueError("Normalized ROI must fit within the image.")
        return cls(
            x=x, y=y, width=width, height=height, normalized=normalized,
        )


@dataclass(frozen=True)
class ResolvedROI:
    """Validated integer pixel ROI bounds in full-image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    full_width: int
    full_height: int
    is_full_image: bool

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "full_width": self.full_width,
            "full_height": self.full_height,
            "is_full_image": self.is_full_image,
        }


def resolve_roi(
    image_shape: tuple[int, ...],
    roi_spec: ROISpec | None = None,
    allow_clip: bool = False,
) -> ResolvedROI:
    """Validate and resolve an ROISpec against an image shape (H, W[, C])."""
    if len(image_shape) < 2:
        raise ValueError(f"Invalid image shape: {image_shape}")
    full_h = int(image_shape[0])
    full_w = int(image_shape[1])
    if full_h <= 0 or full_w <= 0:
        raise ValueError(f"Image dimensions must be positive, got {full_w}x{full_h}")

    if roi_spec is None:
        return ResolvedROI(
            x1=0,
            y1=0,
            x2=full_w,
            y2=full_h,
            full_width=full_w,
            full_height=full_h,
            is_full_image=True,
        )

    vals = (roi_spec.x, roi_spec.y, roi_spec.width, roi_spec.height)
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError(f"ROI values must be finite: {vals}")

    if roi_spec.normalized:
        if roi_spec.width <= 0.0 or roi_spec.height <= 0.0:
            raise ValueError("Normalized ROI width and height must be > 0.")
        x1 = int(round(roi_spec.x * full_w))
        y1 = int(round(roi_spec.y * full_h))
        w = int(round(roi_spec.width * full_w))
        h = int(round(roi_spec.height * full_h))
    else:
        if roi_spec.width <= 0.0 or roi_spec.height <= 0.0:
            raise ValueError("Pixel ROI width and height must be > 0.")
        x1 = int(round(roi_spec.x))
        y1 = int(round(roi_spec.y))
        w = int(round(roi_spec.width))
        h = int(round(roi_spec.height))

    x2 = x1 + w
    y2 = y1 + h

    if allow_clip:
        x1 = max(0, min(x1, full_w))
        y1 = max(0, min(y1, full_h))
        x2 = max(0, min(x2, full_w))
        y2 = max(0, min(y2, full_h))
    else:
        if x1 < 0 or y1 < 0 or x2 > full_w or y2 > full_h:
            raise ValueError(
                f"ROI ({x1}, {y1}, {x2}, {y2}) is out of bounds for image {full_w}x{full_h}."
            )

    if x2 - x1 < 3 or y2 - y1 < 3:
        raise ValueError(
            f"Resolved ROI ({x1}, {y1}, {x2}, {y2}) is empty or smaller than 3x3 pixels."
        )

    return ResolvedROI(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        full_width=full_w,
        full_height=full_h,
        is_full_image=(x1 == 0 and y1 == 0 and x2 == full_w and y2 == full_h),
    )


def extract_roi(
    image: np.ndarray,
    roi_spec: ROISpec | None = None,
    allow_clip: bool = False,
    copy: bool = True,
) -> tuple[np.ndarray, ResolvedROI]:
    """Extract a contiguous copy (or a borrowed view with copy=False) of the ROI from a BGR image without mutating the input."""
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a numpy ndarray.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR image, got shape {image.shape}.")

    resolved = resolve_roi(image.shape, roi_spec=roi_spec, allow_clip=allow_clip)
    crop = image[resolved.y1:resolved.y2, resolved.x1:resolved.x2]
    if copy:
        crop = crop.copy()
    return crop, resolved


def restore_roi_detections(
    detections: np.ndarray,
    resolved: ResolvedROI,
    clip_to_full_image: bool = True,
) -> np.ndarray:
    """Map ROI-relative Nx6 detections [x1, y1, x2, y2, score, cls] back to full-image coordinates."""
    if detections is None or len(detections) == 0:
        return np.empty((0, 6), dtype=np.float32)

    arr = np.asarray(detections, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Expected Nx6 detections array, got shape {arr.shape}.")

    restored = arr.copy()
    restored[:, [0, 2]] += float(resolved.x1)
    restored[:, [1, 3]] += float(resolved.y1)

    if clip_to_full_image:
        restored[:, [0, 2]] = np.clip(restored[:, [0, 2]], 0.0, float(resolved.full_width))
        restored[:, [1, 3]] = np.clip(restored[:, [1, 3]], 0.0, float(resolved.full_height))

    return restored.astype(np.float32)
