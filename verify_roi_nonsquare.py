"""Verification script for ROI extraction, coordinate restoration, and non-square inputs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from pcb_inference_engine import PCBInferenceEngine, calculate_iou
from pcb_roi import ROISpec, extract_roi, resolve_roi, restore_roi_detections


BASE_DIR = Path(__file__).resolve().parent
ONNX_MODEL = BASE_DIR / "onnx_export_results" / "M2_FP32_800.onnx"
PT_MODEL = BASE_DIR / "runs" / "pcb_M2_group_baseline_img960" / "weights" / "best.pt"
VAL_DIR = BASE_DIR / "pcb_group_disjoint_yolo" / "images" / "val"
OUT_DIR = BASE_DIR / "roi_verification_results"


def test_roi_geometry_unit() -> list[str]:
    notes: list[str] = []

    # 1. Full image fallback and immutability
    img = np.arange(101 * 73 * 3, dtype=np.uint8).reshape(101, 73, 3)
    img_before = img.copy()
    crop, resolved = extract_roi(img, None)
    assert resolved.is_full_image
    assert (resolved.x1, resolved.y1, resolved.x2, resolved.y2) == (0, 0, 73, 101)
    assert np.array_equal(crop, img)
    crop[0, 0, 0] ^= 0xFF
    assert np.array_equal(img, img_before), "Input image was mutated!"
    notes.append("full_image_and_immutability: PASS")

    # 2. Odd dimensions, nonzero offset, normalized rounding
    spec = ROISpec(x=11, y=17, width=41, height=53, normalized=False)
    crop2, res2 = extract_roi(img, spec)
    assert crop2.shape == (53, 41, 3)
    assert np.array_equal(crop2, img[17:70, 11:52])

    norm_spec = ROISpec(x=0.1, y=0.2, width=0.5, height=0.6, normalized=True)
    res_norm = resolve_roi(img.shape, norm_spec)
    assert res_norm.x1 == round(0.1 * 73)
    assert res_norm.y1 == round(0.2 * 101)
    assert res_norm.width == round(0.5 * 73)
    assert res_norm.height == round(0.6 * 101)
    notes.append("odd_dims_and_normalized_rounding: PASS")

    # 3. Empty detections and edge-box clipping
    empty_det = np.empty((0, 6), dtype=np.float32)
    restored_empty = restore_roi_detections(empty_det, res2)
    assert restored_empty.shape == (0, 6)

    edge_det = np.array([[-2.0, -1.0, 45.0, 60.0, 0.91, 1.0]], dtype=np.float32)
    restored_edge = restore_roi_detections(edge_det, res2, clip_to_full_image=True)
    assert np.allclose(restored_edge[0, :4], [9.0, 16.0, 56.0, 77.0])
    # Clipping to full image (73x101) when box exceeds full width/height
    overflow_det = np.array([[50.0, 70.0, 70.0, 95.0, 0.85, 0.0]], dtype=np.float32)
    restored_over = restore_roi_detections(overflow_det, res2, clip_to_full_image=True)
    assert restored_over[0, 2] == 73.0 and restored_over[0, 3] == 101.0
    notes.append("empty_and_edge_clipping: PASS")

    # 4. Clipping vs rejection for out-of-bounds/invalid ROIs
    oob_spec = ROISpec(x=50, y=50, width=40, height=60)
    try:
        resolve_roi(img.shape, oob_spec, allow_clip=False)
        raise AssertionError("Expected ValueError for OOB ROI")
    except ValueError:
        pass
    clipped = resolve_roi(img.shape, oob_spec, allow_clip=True)
    assert (clipped.x1, clipped.y1, clipped.x2, clipped.y2) == (50, 50, 73, 101)

    for bad_spec in [
        ROISpec(x=0, y=0, width=0, height=10),
        ROISpec(x=0, y=0, width=2, height=10),
        ROISpec(x=float("nan"), y=0, width=10, height=10),
    ]:
        try:
            resolve_roi(img.shape, bad_spec, allow_clip=False)
            raise AssertionError(f"Expected ValueError for {bad_spec}")
        except ValueError:
            pass
    notes.append("invalid_and_oob_rejection: PASS")
    return notes


def test_canvas_roi_exact_equivalence(engine: PCBInferenceEngine) -> list[dict]:
    val_images = sorted(VAL_DIR.glob("*.jpg"))[:3]
    canvases = [
        ("landscape_odd", (751, 1023, 3), 187, 63),
        ("portrait_odd", (983, 721, 3), 41, 193),
        ("square_padded", (800, 800, 3), 80, 80),
    ]
    results = []
    for img_path, (cname, cshape, ox, oy) in zip(val_images, canvases):
        orig = cv2.imread(str(img_path))
        assert orig is not None
        oh, ow = orig.shape[:2]

        rng = np.random.default_rng(123)
        canvas = rng.integers(20, 220, size=cshape, dtype=np.uint8)
        canvas[oy : oy + oh, ox : ox + ow] = orig

        spec = ROISpec(x=ox, y=oy, width=ow, height=oh, normalized=False)
        crop, resolved = extract_roi(canvas, spec)
        assert np.array_equal(crop, orig), f"Cropped ROI != original pixels for {cname}"

        det_orig, _ = engine.predict(orig)
        det_crop, _ = engine.predict(crop)
        det_restored = restore_roi_detections(det_crop, resolved)

        assert len(det_orig) == len(det_restored)
        if len(det_orig) > 0:
            expected_boxes = det_orig[:, :4].copy()
            expected_boxes[:, [0, 2]] += ox
            expected_boxes[:, [1, 3]] += oy
            max_box_diff = float(np.max(np.abs(det_restored[:, :4] - expected_boxes)))
            max_score_diff = float(np.max(np.abs(det_restored[:, 4] - det_orig[:, 4])))
            cls_match = bool(np.array_equal(det_restored[:, 5], det_orig[:, 5]))
        else:
            max_box_diff = 0.0
            max_score_diff = 0.0
            cls_match = True

        assert max_box_diff < 1e-4, f"Box diff {max_box_diff}"
        assert max_score_diff < 1e-6, f"Score diff {max_score_diff}"
        assert cls_match, "Class mismatch"

        results.append(
            {
                "case": cname,
                "image": img_path.name,
                "canvas_shape": list(cshape),
                "roi_offset": [ox, oy],
                "detections": int(len(det_orig)),
                "max_box_diff_px": max_box_diff,
                "max_score_diff": max_score_diff,
                "passed": True,
            }
        )
    return results


def test_ultralytics_nonsquare_agreement(engine: PCBInferenceEngine) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp_cfg:
        os.environ.setdefault("YOLO_CONFIG_DIR", tmp_cfg)
        from ultralytics import YOLO

        pt_model = YOLO(str(PT_MODEL))
        val_images = sorted(VAL_DIR.glob("*.jpg"))[:4]
        crop_specs = [
            ("portrait_480x640", (0, 0, 480, 640)),
            ("landscape_640x480", (0, 0, 640, 480)),
            ("odd_639x479", (1, 15, 639, 479)),
            ("odd_511x613", (64, 12, 511, 613)),
        ]

        results = []
        for img_path, (case_name, (x, y, w, h)) in zip(val_images, crop_specs):
            img = cv2.imread(str(img_path))
            assert img is not None
            crop, resolved = extract_roi(img, ROISpec(x=x, y=y, width=w, height=h))

            onnx_det, _ = engine.predict(crop)
            pt_res = pt_model.predict(
                source=crop,
                imgsz=800,
                rect=False,
                conf=0.25,
                iou=0.70,
                max_det=300,
                device="cpu",
                verbose=False,
            )[0]

            if pt_res.boxes is not None and len(pt_res.boxes) > 0:
                pt_det = np.column_stack(
                    [
                        pt_res.boxes.xyxy.cpu().numpy(),
                        pt_res.boxes.conf.cpu().numpy(),
                        pt_res.boxes.cls.cpu().numpy(),
                    ]
                ).astype(np.float32)
            else:
                pt_det = np.empty((0, 6), dtype=np.float32)

            assert len(onnx_det) == len(pt_det), (
                f"{case_name}: count mismatch onnx={len(onnx_det)} vs pt={len(pt_det)}"
            )

            min_iou = 1.0
            max_score_err = 0.0
            max_box_diff = 0.0
            matched = 0
            used = set()
            for row in onnx_det:
                cls_id = int(row[5])
                cands = [i for i in range(len(pt_det)) if i not in used and int(pt_det[i, 5]) == cls_id]
                assert cands, f"{case_name}: no PT candidate for class {cls_id}"
                ious = calculate_iou(row[:4], pt_det[cands, :4])
                best_idx = int(np.argmax(ious))
                best_iou = float(ious[best_idx])
                pt_idx = cands[best_idx]
                used.add(pt_idx)
                score_err = abs(float(row[4]) - float(pt_det[pt_idx, 4]))
                box_diff = float(np.max(np.abs(row[:4] - pt_det[pt_idx, :4])))
                min_iou = min(min_iou, best_iou)
                max_score_err = max(max_score_err, score_err)
                max_box_diff = max(max_box_diff, box_diff)
                assert best_iou >= 0.99, f"{case_name}: IoU {best_iou} < 0.99"
                assert box_diff <= 0.5, f"{case_name}: box_diff {box_diff} > 0.5 px"
                assert score_err <= 0.001, f"{case_name}: score_err {score_err} > 0.001"
                matched += 1

            # Also verify ROI coordinate restoration stays valid
            restored = restore_roi_detections(onnx_det, resolved)
            assert len(restored) == len(onnx_det)

            results.append(
                {
                    "case": case_name,
                    "image": img_path.name,
                    "crop_shape": list(crop.shape),
                    "detections": matched,
                    "min_iou": min_iou,
                    "max_score_err": max_score_err,
                    "max_box_diff_px": max_box_diff,
                    "passed": True,
                }
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT_DIR / "hardening_roi_report.json")
    output = parser.parse_args().output
    unit_notes = test_roi_geometry_unit()
    engine = PCBInferenceEngine(ONNX_MODEL, threads=4, confidence=0.25, iou_threshold=0.70, max_det=300)
    canvas_res = test_canvas_roi_exact_equivalence(engine)
    ultra_res = test_ultralytics_nonsquare_agreement(engine)

    report = {
        "unit_tests": unit_notes,
        "canvas_roi_equivalence": canvas_res,
        "ultralytics_nonsquare_agreement": ultra_res,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
