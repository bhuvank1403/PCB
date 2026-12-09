"""Batch inspection CLI and deterministic dataset replay / benchmark tool."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import psutil

from pcb_inspection import DEFAULT_MODEL_PATH, PCBInspectionService
from pcb_quality import QualityGateConfig
from pcb_roi import ROISpec
from pcb_storage import InspectionStore, sanitize_csv_cell


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VAL_DIR = BASE_DIR / "pcb_group_disjoint_yolo" / "images" / "val"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_deterministic_manifest(
    source_dir: Path,
    limit: int | None = None,
    seed: int | None = None,
) -> list[Path]:
    """Return a deterministic ordered or seed-shuffled list of image paths."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Replay image directory is unavailable: {source_dir}")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Replay limit must be a positive integer.")
    files = sorted(
        p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )
    if seed is not None:
        rng = random.Random(int(seed))
        rng.shuffle(files)
    if limit is not None and limit > 0:
        files = files[: int(limit)]
    return files


def run_batch(
    service: PCBInspectionService,
    input_dir: Path,
    output_csv: Path,
    annotated_dir: Path | None = None,
    store: InspectionStore | None = None,
    roi_spec: ROISpec | None = None,
) -> dict[str, Any]:
    """Inspect all files in input_dir, handling invalid files individually."""
    files = sorted(p for p in input_dir.iterdir() if p.is_file())
    rows: list[dict[str, Any]] = []
    if annotated_dir is not None:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    counts_by_state: dict[str, int] = {}
    for path in files:
        result, orig, ann = service.inspect_file(
            path,
            source="batch",
            roi_spec=roi_spec,
            render_annotated=(annotated_dir is not None or store is not None),
        )
        state = result["state"]
        counts_by_state[state] = counts_by_state.get(state, 0) + 1

        if annotated_dir is not None and ann is not None:
            cv2.imwrite(str(annotated_dir / f"{path.stem}_annotated.png"), ann)

        if store is not None:
            store.save_inspection(result, orig, ann, save_images=False)

        dets = result.get("detections", [])
        high_cnt = sum(1 for d in dets if d["band"] == "high")
        rev_cnt = sum(1 for d in dets if d["band"] == "review")
        timings = result.get("timings_ms", {})
        quality = result.get("quality") or {}

        rows.append(
            {
                "filename": sanitize_csv_cell(path.name),
                "state": state,
                "quality_status": quality.get("gate_status", ""),
                "total_detections": len(dets),
                "high_detections": high_cnt,
                "review_detections": rev_cnt,
                "quality_ms": round(float(timings.get("quality_ms", 0.0)), 3),
                "inference_ms": round(float(timings.get("inference_ms", 0.0)), 3),
                "total_ms": round(float(timings.get("total_ms", 0.0)), 3),
                "error": sanitize_csv_cell(result.get("error") or ""),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return {
        "processed_files": len(files),
        "counts_by_state": counts_by_state,
        "output_csv": str(output_csv),
    }


def run_replay_benchmark(
    service: PCBInspectionService,
    manifest: list[Path],
    warmup: int = 5,
    render_annotated: bool = True,
    store: InspectionStore | None = None,
    interval_ms: float = 0.0,
) -> dict[str, Any]:
    """Run deterministic dataset replay and measure application vs engine throughput."""
    if not manifest:
        raise ValueError("Replay manifest is empty.")
    if type(warmup) is not int or warmup < 0:
        raise ValueError("Warmup must be a nonnegative integer.")

    preloaded: list[tuple[str, np.ndarray]] = []
    for p in manifest:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Unreadable replay image: {p}")
        preloaded.append((p.name, img))

    for i in range(max(0, warmup)):
        _, wimg = preloaded[i % len(preloaded)]
        result, _ = service.inspect_image(wimg, source="warmup", source_name="warmup", render_annotated=False)
        if result["state"] == "ERROR":
            raise RuntimeError(f"Replay warmup failed: {result['error']}")

    proc = psutil.Process()
    rss_samples_mb: list[float] = []
    app_latencies_ms: list[float] = []
    infer_latencies_ms: list[float] = []
    quality_latencies_ms: list[float] = []
    stages = {name: [] for name in ("preprocess_ms", "postprocess_ms", "roi_ms", "draw_ms", "storage_ms")}
    predictions = []
    state_counts: dict[str, int] = {}

    wall_start = perf_counter()
    for name, img in preloaded:
        iter_start = perf_counter()
        result, ann = service.inspect_image(
            img,
            source="dataset_replay",
            source_name=name,
            render_annotated=render_annotated,
        )
        storage_start = perf_counter()
        if store is not None:
            store.save_inspection(result, img, ann, save_images=False)
        storage_ms = (perf_counter() - storage_start) * 1000
        iter_ms = (perf_counter() - iter_start) * 1000.0

        app_latencies_ms.append(iter_ms)
        timings = result["timings_ms"]
        infer_latencies_ms.append(float(timings["inference_ms"]))
        quality_latencies_ms.append(float(timings["quality_ms"]))
        st = result["state"]
        if st == "ERROR":
            raise RuntimeError(f"Replay failed on {name}: {result['error']}")
        state_counts[st] = state_counts.get(st, 0) + 1
        rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))
        for key, samples in stages.items():
            if key == "storage_ms":
                if store is not None:
                    samples.append(storage_ms)
            else:
                samples.append(float(timings[key]))
        predictions.append(result["detections"])

        if interval_ms > 0.0:
            time.sleep(interval_ms / 1000.0)

    total_wall_s = perf_counter() - wall_start
    n = len(preloaded)
    mean_infer_ms = float(np.mean(infer_latencies_ms))
    mean_app_ms = float(np.mean(app_latencies_ms))

    return {
        "source_mode": "dataset_replay_simulation",
        "manifest_count": n,
        "manifest": [name for name, _ in preloaded],
        "cpu_threads": service.threads,
        "predictions": predictions,
        "stages_ms": {key: {"mean": float(np.mean(samples)), "median": float(np.median(samples)),
                           "p95": float(np.percentile(samples, 95))}
                      for key, samples in stages.items() if samples},
        "warmup_runs": warmup,
        "render_annotated": render_annotated,
        "sqlite_logging": store is not None,
        "model_id": service.model_id,
        "model_hash": service.model_hash,
        "resolution": int(service.engine.size),
        "state_counts": state_counts,
        "engine_inference_ms": {
            "mean": mean_infer_ms,
            "median": float(np.median(infer_latencies_ms)),
            "p95": float(np.percentile(infer_latencies_ms, 95)),
            "estimated_engine_fps": 1000.0 / mean_infer_ms if mean_infer_ms > 0 else 0.0,
        },
        "quality_ms": {
            "mean": float(np.mean(quality_latencies_ms)),
            "median": float(np.median(quality_latencies_ms)),
            "p95": float(np.percentile(quality_latencies_ms, 95)),
        },
        "application_e2e_ms": {
            "mean": mean_app_ms,
            "median": float(np.median(app_latencies_ms)),
            "p95": float(np.percentile(app_latencies_ms, 95)),
            "measured_app_fps": (n / total_wall_s) if total_wall_s > 0 and interval_ms == 0 else (1000.0 / mean_app_ms if mean_app_ms > 0 else 0.0),
        },
        "sampled_rss_mb": {
            "min": float(np.min(rss_samples_mb)),
            "mean": float(np.mean(rss_samples_mb)),
            "max": float(np.max(rss_samples_mb)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PCB batch inspection and dataset replay CLI")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quality-config", type=Path, default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_batch = sub.add_parser("batch", help="Inspect a folder of images")
    p_batch.add_argument("--input-dir", type=Path, required=True)
    p_batch.add_argument("--output-csv", type=Path, required=True)
    p_batch.add_argument("--annotated-dir", type=Path, default=None)

    p_rep = sub.add_parser("replay", help="Run deterministic dataset replay / benchmark")
    p_rep.add_argument("--val-dir", type=Path, default=DEFAULT_VAL_DIR)
    p_rep.add_argument("--limit", type=int, default=50)
    p_rep.add_argument("--seed", type=int, default=None)
    p_rep.add_argument("--warmup", type=int, default=5)
    p_rep.add_argument("--no-draw", action="store_true")
    p_rep.add_argument("--db-path", type=Path, default=None)
    p_rep.add_argument("--output-json", type=Path, default=None)

    args = parser.parse_args()
    q_cfg = (
        QualityGateConfig.from_json(args.quality_config)
        if args.quality_config is not None
        else None
    )
    service = PCBInspectionService(model_path=args.model, threads=args.threads, quality_config=q_cfg)

    if args.cmd == "batch":
        summary = run_batch(
            service=service,
            input_dir=args.input_dir,
            output_csv=args.output_csv,
            annotated_dir=args.annotated_dir,
        )
        print(json.dumps(summary, indent=2))
    elif args.cmd == "replay":
        manifest = build_deterministic_manifest(args.val_dir, limit=args.limit, seed=args.seed)
        store = InspectionStore(args.db_path) if args.db_path is not None else None
        summary = run_replay_benchmark(
            service=service,
            manifest=manifest,
            warmup=args.warmup,
            render_annotated=not args.no_draw,
            store=store,
        )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
