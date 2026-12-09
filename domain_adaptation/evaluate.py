"""Replay a frozen M2 on an audited manifest and save evaluation artifacts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

from pcb_inference_engine import PCBInferenceEngine, class_aware_nms
from .metrics import evaluate
from .preprocess import VARIANTS, preprocess, tile_origins

MODEL = Path("onnx_export_results/M2_FP32_800.onnx")
SHA256 = "abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
CAP = 1000


def replay(engine, image, variant):
    start = perf_counter()
    prepared = preprocess(image, variant)
    transform_ms = (perf_counter() - start) * 1000
    h, w = image.shape[:2]
    tiled = variant == "C8"
    origins = [(x, y) for y in tile_origins(h) for x in tile_origins(w)] if tiled else [(0, 0)]
    predictions = []
    inference_ms = letterbox_ms = 0.0
    capped_calls = 0
    for x, y in origins:
        frame = prepared[y:y + 800, x:x + 800].copy() if tiled else prepared
        det, timing = engine.predict(frame)
        capped_calls += int(len(det) == CAP)
        det[:, :4] += [x, y, x, y]
        predictions.append(det)
        inference_ms += timing["inference_ms"]
        letterbox_ms += timing["preprocess_ms"]
    det = np.concatenate(predictions)
    if tiled and len(origins) > 1 and len(det):
        indices = class_aware_nms(det[:, :4], det[:, 4], det[:, 5], 0.70, len(det))
        det = det[indices]
    total_ms = (perf_counter() - start) * 1000
    return [dict(bbox=b[:4].tolist(), score=float(b[4]), class_id=int(b[5])) for b in det
            if b[0] < b[2] and b[1] < b[3]], dict(
        total_ms=total_ms, transform_ms=transform_ms, inference_ms=inference_ms,
        letterbox_ms=letterbox_ms, tiles=len(origins), capped_calls=capped_calls)


def audited_image(record):
    blob = Path(record["path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != record["sha256"]:
        raise ValueError(f"File changed after audit: {record['id']}")
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def overlay(image, boxes, color):
    out = image.copy()
    thickness = max(1, round(max(image.shape[:2]) / 640))
    for b in boxes:
        x1, y1, x2, y2 = map(round, b["bbox"])
        cls = b["class_id"]
        label = NAMES[cls] if cls is not None else b.get("source_class", "ignored")
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(out, label, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38 * thickness, color, thickness, cv2.LINE_AA)
    return out


def sheet(path, panels):
    if not panels:
        return
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, image) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def render_examples(output, records, failures, images, confidence):
    examples = list(records.values())
    sample = examples[:6]
    sheet(output / "originals.jpg", [(r["id"], images[r["id"]]) for r in sample])
    sheet(output / "annotated.jpg", [(r["id"], overlay(images[r["id"]], r["boxes"], (80, 220, 0)))
                                     for r in sample if r["status"] != "unannotated"])
    sheet(output / "verified_negatives.jpg", [(r["id"], images[r["id"]]) for r in examples
                                              if r["status"] == "verified_negative"][:6])
    classes = {}
    for r in examples:
        for b in r["boxes"]:
            classes.setdefault(b["source_class"], (r, b))
    panels = []
    for cls, (r, b) in sorted(classes.items()):
        img = overlay(images[r["id"]], [b], (80, 220, 0))
        x1, y1, x2, y2 = map(round, b["bbox"])
        pad = max(20, x2 - x1, y2 - y1)
        panels.append((cls, img[max(0, y1-pad):y2+pad, max(0, x1-pad):x2+pad]))
    sheet(output / "class_examples.jpg", panels)
    r = examples[0]
    image = images[r["id"]]
    sheet(output / "preprocessing.jpg", [(f"{v} {VARIANTS[v]}", preprocess(image, v))
                                         for v in ("C1", "C2", "C3", "C4", "C4_inv", "C5", "C5_inv", "C6", "C7_candidate")])
    by_image = {}
    for f in failures:
        by_image.setdefault(f["image_id"], []).append(f)
    chosen = sorted(examples, key=lambda r: -len(by_image.get(r["id"], [])))[:3]
    panels = []
    for r in chosen:
        image = images[r["id"]]
        errors = by_image.get(r["id"], [])
        marked = overlay(image, [f for f in errors if f["kind"] == "fn"], (0, 150, 255))
        marked = overlay(marked, [f for f in errors if f["kind"] == "fp"], (50, 35, 255))
        panels += [(r["id"] + " · ground truth", overlay(image, r["boxes"], (80, 220, 0))),
                   ("Predictions above operating threshold", overlay(image, [p for p in r["predictions"]
                                                                           if p["score"] > confidence], (255, 180, 30))),
                   ("Missed (orange) / incorrect (red)", marked)]
    sheet(output / "predictions_and_errors.jpg", panels)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_variant(engine, records, classes, variant, confidence, output):
    process = psutil.Process()
    timed, evaluated, timings = [], [], []
    for record in records:
        image = audited_image(record)
        predictions, stage = replay(engine, image, variant)
        stage.update(id=record["id"], rss_mib=process.memory_info().rss / (1024 ** 2))
        timings.append(stage)
        row = dict(record, predictions=predictions)
        timed.append(row)
        if record["status"] in {"annotated", "verified_negative"}:
            evaluated.append(row)
    # Unsupported model classes are outside scope. Regions with source-only
    # labels or difficult objects suppress unmatched predictions in metrics.
    result, failures = evaluate(evaluated, classes, confidence) if evaluated and classes else ({}, [])
    totals = [r["total_ms"] for r in timings]
    result.update(mean_ms=float(np.mean(totals)), p50_ms=float(np.median(totals)),
                  p95_ms=float(np.percentile(totals, 95)), throughput_fps=1000 / np.mean(totals),
                  sampled_max_rss_mib=max(row["rss_mib"] for row in timings),
                  evaluated_images=len(evaluated) if classes else 0, timed_images=len(timed))
    for field in ("inference_ms", "transform_ms", "letterbox_ms", "tiles", "capped_calls"):
        result["mean_" + field] = float(np.mean([r[field] for r in timings]))
    output.mkdir()
    write_csv(output / "timings.csv", timings)
    write_csv(output / "failures.csv", failures)
    (output / "detections.json").write_text(json.dumps(
        {r["id"]: r["predictions"] for r in timed}, separators=(",", ":")), encoding="utf-8")
    if variant == "C1":
        examples = {r["id"]: r for r in timed[:6]}
        for cls in classes:
            example = next((r for r in timed if any(b["class_id"] == cls for b in r["boxes"])), None)
            if example:
                examples[example["id"]] = example
        for r in [r for r in timed if r["status"] == "verified_negative"][:6]:
            examples[r["id"]] = r
        errors = {}
        for f in failures:
            errors[f["image_id"]] = errors.get(f["image_id"], 0) + 1
        for r in sorted(timed, key=lambda r: -errors.get(r["id"], 0))[:3]:
            examples[r["id"]] = r
        images = {k: audited_image(r) for k, r in examples.items()}
        render_examples(output, examples, failures, images, confidence)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not 0.001 < args.confidence < 1 or args.threads < 1:
        parser.error("require 0.001 < confidence < 1 and positive threads")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["split_conflicts"] or manifest["unreviewed_cross_split_near_duplicates"]:
        parser.error("resolve recorded split leakage before running")
    with MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            parser.error("frozen M2 hash mismatch")
    args.output.mkdir(parents=True)
    cv2.setNumThreads(1)
    engine = PCBInferenceEngine(MODEL, threads=args.threads, confidence=0.001, max_det=CAP)
    for _ in range(5):
        engine.predict(np.zeros((800, 800, 3), np.uint8))
    payload = dict(dataset=manifest["dataset"], domain=manifest["domain"],
                   manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), model_sha256=SHA256,
                   prediction_floor=0.001, operating_confidence=args.confidence,
                   class_aware_nms_iou=0.70, operating_iou=0.50, cap_per_call=CAP,
                   threads=args.threads, identity_coverage=manifest["identity_coverage"],
                   runs={})
    best = None
    selectors = list(VARIANTS)
    for split in ("dev", "test", "exploratory"):
        records = [r for r in manifest["records"] if r["split"] == split]
        if not records:
            continue
        variants = selectors if split == "dev" else ["C1", "C2", "C3", "C4", "C5", "C6", "C8"]
        chosen = [(v, v) for v in variants]
        if split == "test" and best:
            chosen = [(v, {"C4": best["C4"], "C5": best["C5"], "C6": best["C6"]}.get(v, v)) for v in variants]
            chosen.append(("C7", best["C7"]))
        results = {}
        for label, variant in chosen:
            print(f"{split} {label} ({variant}): {len(records)} images", flush=True)
            results[label] = dict(method=variant, **run_variant(
                engine, records, manifest["classes"], variant, args.confidence, args.output / f"{split}_{label}"))
        if split == "dev" and "map50" in results["C1"]:
            def rank(variant):
                return results[variant]["f2"], results[variant]["map50"] or 0, -results[variant]["mean_ms"]
            best = {v: max((v, v + "_inv"), key=rank) for v in ("C4", "C5", "C6")}
            best["C7"] = max(("C7_candidate", "C7_inverse"), key=rank)
            payload["dev_selection"] = best
            (args.output / "dev_selection.json").write_text(json.dumps(
                {"methods": best, "manifest_sha256": payload["manifest_sha256"]}, indent=2), encoding="utf-8")
        payload["runs"][split] = results
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, field, title in zip(axes, ("f2", "mean_ms"), ("F2 at the operating point", "Mean processing latency (ms)")):
            if field in results["C1"]:
                ax.bar(list(results), [r[field] for r in results.values()])
                ax.tick_params(axis="x", rotation=50)
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(args.output / f"{split}_comparison.png")
        plt.close(fig)
    (args.output / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(args.output / "results.csv", [dict(split=split, variant=variant,
              **{k: v for k, v in row.items() if k != "per_class"})
              for split, runs in payload["runs"].items() for variant, row in runs.items()])
    write_csv(args.output / "per_class.csv", [dict(split=split, variant=variant, class_id=k, **v)
              for split, runs in payload["runs"].items() for variant, row in runs.items()
              for k, v in row.get("per_class", {}).items()])


if __name__ == "__main__":
    main()
