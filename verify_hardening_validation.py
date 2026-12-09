"""Reproduce clean validation metrics and compare local before/after replay records."""
import csv
from collections import Counter
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np

from optimize_confidence_threshold import load_ground_truth, match_image
from pcb_batch_replay import DEFAULT_VAL_DIR, build_deterministic_manifest
from pcb_inference_engine import PCBInferenceEngine
from pcb_inspection import DEFAULT_MODEL_PATH


def verify_replay():
    path = Path("benchmark_results/hardening_after.json")
    after = json.loads(path.read_text(encoding="utf-8"))
    with sqlite3.connect("file:runtime_data/hardening_before/history.sqlite?mode=ro", uri=True) as conn:
        before = conn.execute("SELECT id, source_name, timing_json FROM inspections ORDER BY id").fetchall()
        assert [row[1] for row in before] == after["manifest"]
        for (record_id, _, _), expected in zip(before, after["predictions"]):
            rows = conn.execute(
                "SELECT class_id, score, x1, y1, x2, y2, band FROM detections WHERE inspection_id=? ORDER BY id",
                (record_id,),
            ).fetchall()
            fields = ("class_id", "score", "x1", "y1", "x2", "y2", "band")
            assert rows == [tuple(detection[key] for key in fields) for detection in expected]
    timings = [json.loads(row[2]) for row in before]
    return {
        "exact_replay_images": len(before),
        "exact_replay_detections": sum(map(len, after["predictions"])),
        "baseline_stored_stage_means_ms": {
            key: float(np.mean([row[key] for row in timings])) for key in timings[0]
        },
    }


def verify_clean():
    engine = PCBInferenceEngine(DEFAULT_MODEL_PATH, threads=4)
    path = Path("image_quality_robustness_results/robustness_per_image.csv")
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    clean = {(row["filename"], float(row["threshold"])): row for row in rows if row["condition"] == "original"}
    counts = {threshold: Counter() for threshold in (0.25, 0.55)}
    manifest = build_deterministic_manifest(DEFAULT_VAL_DIR)
    assert manifest and len(manifest) * 2 == len(clean)
    labels = DEFAULT_VAL_DIR.parents[1] / "labels" / "val"
    for image_path in manifest:
        image = cv2.imread(str(image_path))
        assert image is not None
        detections, _ = engine.predict(image)
        height, width = image.shape[:2]
        truth = load_ground_truth(labels / (image_path.stem + ".txt"), width, height)
        for threshold, aggregate in counts.items():
            matches, predicted = match_image(detections, truth, threshold)
            totals = {key: sum(row[key] for row in matches.values()) for key in ("tp", "fp", "fn")}
            reference = clean[image_path.name, threshold]
            assert predicted == int(reference["pred_count"])
            assert totals == {key: int(reference[key]) for key in totals}
            aggregate.update(totals)
    noise = [float(row["noise_proxy"]) for (_, threshold), row in clean.items() if threshold == 0.25]
    return {"images": len(manifest), "conditions": len({(r["condition"], r["severity"], r["parameter"]) for r in rows}),
            "counts": counts, "clean_zero_noise_proxy_images": noise.count(0.0), "max_clean_noise_proxy": max(noise)}


if __name__ == "__main__":
    report = {"replay": verify_replay(), "ground_truth": verify_clean()}
    Path("benchmark_results/hardening_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
