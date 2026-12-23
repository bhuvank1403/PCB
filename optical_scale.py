"""Measure a known planar target along each axis in an existing capture."""
import argparse
import json
import math

import cv2

from pcb_quality import compute_quality_metrics
from pcb_roi import ROISpec, extract_roi


def measure(image, pixels, mm, defect_mm, roi=None, size=800):
    if not all(math.isfinite(v) and v > 0 for v in (*pixels, *mm, defect_mm)):
        raise ValueError("Positive finite distances required")
    crop, bounds = extract_roi(image, roi, copy=False)
    scale = size / max(crop.shape[:2])
    ppm = [p / length for p, length in zip(pixels, mm)]
    gains = [round(n*scale)/n for n in (bounds.width, bounds.height)]
    return dict(roi=bounds.to_dict(), pixels_per_mm_xy=ppm,
                projected_defect_pixels_xy=[a*b*defect_mm for a,b in zip(ppm,gains)],
                native_metrics=compute_quality_metrics(crop)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--pixels", type=float, nargs=2, required=True)
    parser.add_argument("--mm", type=float, nargs=2, required=True)
    parser.add_argument("--defect-mm", type=float, required=True)
    parser.add_argument("--roi", type=json.loads)
    parser.add_argument("--size", type=int, choices=(640,800,960), default=800)
    a = parser.parse_args()
    print(json.dumps(measure(cv2.imread(a.image), a.pixels, a.mm, a.defect_mm,
                             ROISpec.from_dict(a.roi), a.size), indent=2))
