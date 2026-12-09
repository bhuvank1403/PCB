"""Image quality degradation and detection robustness experiment for M2 FP32 800."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

from optimize_confidence_threshold import (
    calculate_metrics,
    load_dataset,
    match_image,
)
from pcb_inference_engine import CLASS_NAMES, PCBInferenceEngine, draw_detections
from pcb_quality import QUALITY_METRIC_NAMES, compute_quality_metrics


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "onnx_export_results" / "M2_FP32_800.onnx"
OUTPUT_DIR = BASE_DIR / "image_quality_robustness_results"
PREVIEW_DIR = OUTPUT_DIR / "previews_robustness"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

SEED = 42
CPU_THREADS = 4
INFERENCE_CONF = 0.25
NMS_IOU = 0.70
MAX_DET = 300
EVAL_THRESHOLDS = [0.25, 0.55]
WARMUP_RUNS = 10
EXPECTED_ANNOTATIONS = 1185
EXPECTED_CLEAN = {
    0.25: (1092, 358, 93),
    0.55: (1039, 179, 146),
}

CONDITIONS: list[tuple[str, str, Any]] = [
    ("original", "clean", "none"),
    ("gaussian_blur", "mild", 1.0),
    ("gaussian_blur", "moderate", 2.0),
    ("gaussian_blur", "severe", 4.0),
    ("motion_blur", "mild", 5),
    ("motion_blur", "moderate", 11),
    ("motion_blur", "severe", 21),
    ("underexposure", "mild", 0.75),
    ("underexposure", "moderate", 0.50),
    ("underexposure", "severe", 0.25),
    ("overexposure", "mild", 1.25),
    ("overexposure", "moderate", 1.50),
    ("overexposure", "severe", 2.00),
    ("low_contrast", "mild", 0.80),
    ("low_contrast", "moderate", 0.50),
    ("low_contrast", "severe", 0.25),
    ("gaussian_noise", "mild", 5.0),
    ("gaussian_noise", "moderate", 15.0),
    ("gaussian_noise", "severe", 30.0),
    ("jpeg_compression", "mild", 70),
    ("jpeg_compression", "moderate", 40),
    ("jpeg_compression", "severe", 10),
]

SEVERITY_ORDER = ["mild", "moderate", "severe"]
DEGRADATION_FAMILIES = [
    "gaussian_blur",
    "motion_blur",
    "underexposure",
    "overexposure",
    "low_contrast",
    "gaussian_noise",
    "jpeg_compression",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_group_id(filename: str) -> str:
    prefix = filename.split("_", 1)[0]
    if prefix.startswith("group"):
        return prefix[len("group") :]
    return prefix


def atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def save_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def noise_for_image(filename: str, shape: tuple[int, ...]) -> np.ndarray:
    digest = hashlib.sha256(f"{SEED}:{filename}".encode("utf-8")).digest()
    img_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(img_seed)
    return rng.standard_normal(shape, dtype=np.float32)


def apply_degradation(
    image: np.ndarray,
    condition: str,
    param: Any,
    noise_unit: np.ndarray | None = None,
) -> np.ndarray:
    if condition == "original":
        return image.copy()
    if condition == "gaussian_blur":
        sigma = float(param)
        return cv2.GaussianBlur(
            image,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
    if condition == "motion_blur":
        k = int(param)
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / float(k)
        return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    if condition in ("underexposure", "overexposure"):
        factor = float(param)
        scaled = np.round(image.astype(np.float32) * factor)
        return np.clip(scaled, 0, 255).astype(np.uint8)
    if condition == "low_contrast":
        factor = float(param)
        center = float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
        adjusted = np.round(center + factor * (image.astype(np.float32) - center))
        return np.clip(adjusted, 0, 255).astype(np.uint8)
    if condition == "gaussian_noise":
        if noise_unit is None:
            raise ValueError("noise_unit is required for gaussian_noise.")
        sigma = float(param)
        noisy = np.round(image.astype(np.float32) + sigma * noise_unit)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if condition == "jpeg_compression":
        quality = int(param)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError(f"JPEG encode failed at quality={quality}")
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError(f"JPEG decode failed at quality={quality}")
        return decoded
    raise ValueError(f"Unknown condition: {condition}")


def condition_key(condition: str, severity: str) -> str:
    return f"{condition}__{severity}"


def evaluate_condition(
    engine: PCBInferenceEngine,
    dataset_records: list[dict[str, Any]],
    images_by_name: dict[str, np.ndarray],
    noise_by_name: dict[str, np.ndarray],
    condition: str,
    severity: str,
    param: Any,
    preview_names: set[str],
) -> dict[str, Any]:
    per_image_rows: list[dict[str, Any]] = []
    per_class_totals = {
        thr: {cls: {"tp": 0, "fp": 0, "fn": 0} for cls in CLASS_NAMES}
        for thr in EVAL_THRESHOLDS
    }
    agg_counts = {
        thr: {
            "zero_detection_images": 0,
            "critical_bearing_images": 0,
            "images_with_missed_critical": 0,
        }
        for thr in EVAL_THRESHOLDS
    }
    quality_ms_list: list[float] = []
    infer_ms_list: list[float] = []
    total_ms_list: list[float] = []
    quality_metric_lists: dict[str, list[float]] = {k: [] for k in QUALITY_METRIC_NAMES}

    for rec in dataset_records:
        name = rec["name"]
        orig_img = images_by_name[name]
        gt = rec["ground_truth"]
        group_id = extract_group_id(name)

        degraded = apply_degradation(
            orig_img,
            condition=condition,
            param=param,
            noise_unit=noise_by_name[name] if condition == "gaussian_noise" else None,
        )
        if degraded.shape != orig_img.shape:
            raise RuntimeError(
                f"Shape mismatch for {name} under {condition}/{severity}: "
                f"{degraded.shape} vs {orig_img.shape}"
            )

        q_metrics, q_ms = compute_quality_metrics(degraded)
        detections, timing = engine.predict(degraded)

        quality_ms_list.append(q_ms)
        infer_ms_list.append(float(timing["inference_ms"]))
        total_ms_list.append(float(timing["total_ms"]))
        for k in QUALITY_METRIC_NAMES:
            quality_metric_lists[k].append(float(q_metrics[k]))

        if name in preview_names:
            PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
            stem = Path(name).stem
            tag = condition_key(condition, severity)
            cv2.imwrite(str(PREVIEW_DIR / f"{tag}__{stem}_input.png"), degraded)
            vis = draw_detections(degraded, detections)
            cv2.imwrite(str(PREVIEW_DIR / f"{tag}__{stem}_pred025.png"), vis)

        has_critical_gt = int(np.any((gt[:, 4] == 0) | (gt[:, 4] == 1))) if len(gt) else 0

        for thr in EVAL_THRESHOLDS:
            stats, pred_count = match_image(detections, gt, thr)
            tp = sum(stats[c]["tp"] for c in CLASS_NAMES)
            fp = sum(stats[c]["fp"] for c in CLASS_NAMES)
            fn = sum(stats[c]["fn"] for c in CLASS_NAMES)

            if pred_count != tp + fp:
                raise RuntimeError(
                    f"Prediction count mismatch on {name} ({condition}/{severity}@{thr}): "
                    f"pred_count={pred_count}, tp+fp={tp + fp}"
                )
            if tp + fn != len(gt):
                raise RuntimeError(
                    f"GT count mismatch on {name} ({condition}/{severity}@{thr}): "
                    f"tp+fn={tp + fn}, gt={len(gt)}"
                )

            for c in CLASS_NAMES:
                per_class_totals[thr][c]["tp"] += stats[c]["tp"]
                per_class_totals[thr][c]["fp"] += stats[c]["fp"]
                per_class_totals[thr][c]["fn"] += stats[c]["fn"]

            metrics = calculate_metrics(tp, fp, fn)
            open_stats = stats[0]
            short_stats = stats[1]
            critical_fn = open_stats["fn"] + short_stats["fn"]
            zero_det = int(pred_count == 0)
            missed_crit = int(critical_fn > 0)

            agg_counts[thr]["zero_detection_images"] += zero_det
            agg_counts[thr]["critical_bearing_images"] += has_critical_gt
            agg_counts[thr]["images_with_missed_critical"] += missed_crit

            row: dict[str, Any] = {
                "filename": name,
                "group_id": group_id,
                "condition": condition,
                "severity": severity,
                "parameter": str(param),
                "threshold": thr,
                "gt_count": int(len(gt)),
                "pred_count": int(pred_count),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "f2": metrics["f2"],
                "open_tp": int(open_stats["tp"]),
                "open_fp": int(open_stats["fp"]),
                "open_fn": int(open_stats["fn"]),
                "short_tp": int(short_stats["tp"]),
                "short_fp": int(short_stats["fp"]),
                "short_fn": int(short_stats["fn"]),
                "critical_fn": int(critical_fn),
                "zero_detections": zero_det,
                "missed_critical": missed_crit,
                "has_critical_gt": has_critical_gt,
            }
            for k in QUALITY_METRIC_NAMES:
                row[k] = float(q_metrics[k])
            row["quality_ms"] = float(q_ms)
            row["preprocess_ms"] = float(timing["preprocess_ms"])
            row["inference_ms"] = float(timing["inference_ms"])
            row["postprocess_ms"] = float(timing["postprocess_ms"])
            row["total_ms"] = float(timing["total_ms"])
            per_image_rows.append(row)

    summary_by_thr: dict[float, dict[str, Any]] = {}
    per_class_rows: list[dict[str, Any]] = []

    for thr in EVAL_THRESHOLDS:
        tot_tp = sum(per_class_totals[thr][c]["tp"] for c in CLASS_NAMES)
        tot_fp = sum(per_class_totals[thr][c]["fp"] for c in CLASS_NAMES)
        tot_fn = sum(per_class_totals[thr][c]["fn"] for c in CLASS_NAMES)
        if tot_tp + tot_fn != EXPECTED_ANNOTATIONS:
            raise RuntimeError(
                f"Annotation sum mismatch for {condition}/{severity}@{thr}: "
                f"{tot_tp + tot_fn} != {EXPECTED_ANNOTATIONS}"
            )

        if condition == "original":
            expected = EXPECTED_CLEAN[thr]
            actual = (tot_tp, tot_fp, tot_fn)
            if actual != expected:
                raise RuntimeError(
                    f"MANDATORY REPRODUCIBILITY GATE FAILED at threshold {thr}: "
                    f"expected {expected}, got {actual}"
                )

        overall = calculate_metrics(tot_tp, tot_fp, tot_fn)
        open_m = calculate_metrics(
            per_class_totals[thr][0]["tp"],
            per_class_totals[thr][0]["fp"],
            per_class_totals[thr][0]["fn"],
        )
        short_m = calculate_metrics(
            per_class_totals[thr][1]["tp"],
            per_class_totals[thr][1]["fp"],
            per_class_totals[thr][1]["fn"],
        )

        srow: dict[str, Any] = {
            "condition": condition,
            "severity": severity,
            "parameter": str(param),
            "threshold": thr,
            "images": len(dataset_records),
            "gt_count": EXPECTED_ANNOTATIONS,
            "pred_count": int(tot_tp + tot_fp),
            "tp": int(tot_tp),
            "fp": int(tot_fp),
            "fn": int(tot_fn),
            "precision": overall["precision"],
            "recall": overall["recall"],
            "f1": overall["f1"],
            "f2": overall["f2"],
            "open_tp": open_m["tp"],
            "open_fp": open_m["fp"],
            "open_fn": open_m["fn"],
            "open_recall": open_m["recall"],
            "short_tp": short_m["tp"],
            "short_fp": short_m["fp"],
            "short_fn": short_m["fn"],
            "short_recall": short_m["recall"],
            "zero_detection_images": agg_counts[thr]["zero_detection_images"],
            "critical_bearing_images": agg_counts[thr]["critical_bearing_images"],
            "images_with_missed_critical": agg_counts[thr]["images_with_missed_critical"],
            "mean_quality_ms": float(np.mean(quality_ms_list)),
            "mean_inference_ms": float(np.mean(infer_ms_list)),
            "mean_total_ms": float(np.mean(total_ms_list)),
        }
        for k in QUALITY_METRIC_NAMES:
            srow[f"mean_{k}"] = float(np.mean(quality_metric_lists[k]))

        summary_by_thr[thr] = srow

        for c, cname in CLASS_NAMES.items():
            cm = calculate_metrics(
                per_class_totals[thr][c]["tp"],
                per_class_totals[thr][c]["fp"],
                per_class_totals[thr][c]["fn"],
            )
            per_class_rows.append(
                {
                    "condition": condition,
                    "severity": severity,
                    "parameter": str(param),
                    "threshold": thr,
                    "class_id": c,
                    "class_name": cname,
                    "tp": cm["tp"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "precision": cm["precision"],
                    "recall": cm["recall"],
                    "f1": cm["f1"],
                    "f2": cm["f2"],
                }
            )

    return {
        "condition": condition,
        "severity": severity,
        "parameter": str(param),
        "summary_rows": [summary_by_thr[t] for t in EVAL_THRESHOLDS],
        "per_class_rows": per_class_rows,
        "per_image_rows": per_image_rows,
    }


def add_baseline_deltas(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean_by_thr = {
        float(r["threshold"]): r for r in summary_rows if r["condition"] == "original"
    }
    enriched: list[dict[str, Any]] = []
    for row in summary_rows:
        thr = float(row["threshold"])
        base = clean_by_thr[thr]
        out = dict(row)
        out["f2_drop_pp"] = (base["f2"] - row["f2"]) * 100.0
        out["recall_drop_pp"] = (base["recall"] - row["recall"]) * 100.0
        out["precision_drop_pp"] = (base["precision"] - row["precision"]) * 100.0
        out["open_recall_drop_pp"] = (base["open_recall"] - row["open_recall"]) * 100.0
        out["short_recall_drop_pp"] = (base["short_recall"] - row["short_recall"]) * 100.0
        out["additional_fp"] = int(row["fp"]) - int(base["fp"])
        out["additional_fn"] = int(row["fn"]) - int(base["fn"])
        out["recall_retention"] = (
            row["recall"] / base["recall"] if base["recall"] > 0 else 0.0
        )
        enriched.append(out)
    return enriched


def generate_plots(summary_rows: list[dict[str, Any]]) -> list[str]:
    generated: list[str] = []
    metric_specs = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1 Score"),
        ("f2", "F2 Score"),
        ("open_recall", "Open Recall"),
        ("short_recall", "Short Recall"),
    ]
    x_labels = ["clean", "mild", "moderate", "severe"]
    x_pos = np.arange(len(x_labels))

    for thr in EVAL_THRESHOLDS:
        thr_tag = f"{int(round(thr * 100)):03d}"
        rows_thr = [r for r in summary_rows if abs(float(r["threshold"]) - thr) < 1e-9]
        lookup = {(r["condition"], r["severity"]): r for r in rows_thr}
        clean_row = lookup[("original", "clean")]

        for metric_key, metric_label in metric_specs:
            fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=140)
            for fam in DEGRADATION_FAMILIES:
                y_vals = [clean_row[metric_key] * 100.0] + [
                    lookup[(fam, sev)][metric_key] * 100.0 for sev in SEVERITY_ORDER
                ]
                ax.plot(x_pos, y_vals, marker="o", linewidth=1.8, label=fam)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels)
            ax.set_ylabel(f"{metric_label} (%)")
            ax.set_ylim(0, 105)
            ax.set_title(f"{metric_label} vs Degradation Severity (conf > {thr:.2f})")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="lower left", fontsize=8, ncol=2)
            fig.tight_layout()
            out_path = OUTPUT_DIR / f"curve_{metric_key}_conf_{thr_tag}.png"
            fig.savefig(out_path)
            plt.close(fig)
            generated.append(out_path.name)

        # F2 drop heatmap
        matrix = np.zeros((len(DEGRADATION_FAMILIES), len(SEVERITY_ORDER)), dtype=np.float64)
        for i, fam in enumerate(DEGRADATION_FAMILIES):
            for j, sev in enumerate(SEVERITY_ORDER):
                matrix[i, j] = lookup[(fam, sev)]["f2_drop_pp"]

        fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=140)
        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(np.arange(len(SEVERITY_ORDER)))
        ax.set_xticklabels(SEVERITY_ORDER)
        ax.set_yticks(np.arange(len(DEGRADATION_FAMILIES)))
        ax.set_yticklabels(DEGRADATION_FAMILIES)
        ax.set_title(f"F2 Drop vs Clean Baseline (pp, conf > {thr:.2f})")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                txt_color = "white" if val > (matrix.max() * 0.6) else "black"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=9)
        fig.colorbar(im, ax=ax, label="F2 Drop (pp)")
        fig.tight_layout()
        hm_path = OUTPUT_DIR / f"heatmap_f2_drop_conf_{thr_tag}.png"
        fig.savefig(hm_path)
        plt.close(fig)
        generated.append(hm_path.name)

    return generated


def print_terminal_summary(summary_rows: list[dict[str, Any]]) -> None:
    for thr in EVAL_THRESHOLDS:
        print("\n" + "=" * 80)
        print(f"ROBUSTNESS RANKING BY F2 DROP (conf > {thr:.2f})")
        print("=" * 80)
        rows = [
            r
            for r in summary_rows
            if abs(float(r["threshold"]) - thr) < 1e-9 and r["condition"] != "original"
        ]
        rows.sort(key=lambda r: r["f2_drop_pp"], reverse=True)
        header = (
            f"{'Condition':18s} {'Sev':8s} {'F2':>6s} {'F2Drop':>7s} "
            f"{'OpenR':>6s} {'ShortR':>6s} {'+FP':>6s} {'+FN':>6s} {'ZeroDet':>7s}"
        )
        print(header)
        for r in rows:
            print(
                f"{r['condition']:18s} {r['severity']:8s} "
                f"{r['f2']*100:5.1f}% {r['f2_drop_pp']:6.2f} "
                f"{r['open_recall']*100:5.1f}% {r['short_recall']*100:5.1f}% "
                f"{r['additional_fp']:+6d} {r['additional_fn']:+6d} "
                f"{r['zero_detection_images']:7d}"
            )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    model_hash = sha256_file(MODEL_PATH)
    dataset_records = load_dataset()
    images_by_name: dict[str, np.ndarray] = {}
    noise_by_name: dict[str, np.ndarray] = {}

    for rec in dataset_records:
        img = cv2.imread(str(rec["path"]))
        if img is None:
            raise RuntimeError(f"Failed to read {rec['path']}")
        images_by_name[rec["name"]] = img
        noise_by_name[rec["name"]] = noise_for_image(rec["name"], img.shape)

    preview_names = {dataset_records[0]["name"], dataset_records[100]["name"], dataset_records[-1]["name"]}

    meta = {
        "model_path": str(MODEL_PATH.relative_to(BASE_DIR)),
        "model_sha256": model_hash,
        "seed": SEED,
        "cpu_threads": CPU_THREADS,
        "inference_confidence": INFERENCE_CONF,
        "nms_iou": NMS_IOU,
        "max_det": MAX_DET,
        "eval_thresholds": EVAL_THRESHOLDS,
        "dataset_images": len(dataset_records),
        "dataset_annotations": EXPECTED_ANNOTATIONS,
        "conditions_count": len(CONDITIONS),
        "measured_inferences": len(CONDITIONS) * len(dataset_records),
        "versions": {
            "python": platform.python_version(),
            "cv2": cv2.__version__,
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    atomic_write_text(OUTPUT_DIR / "experiment_metadata.json", json.dumps(meta, indent=2))

    engine = PCBInferenceEngine(
        MODEL_PATH,
        threads=CPU_THREADS,
        confidence=INFERENCE_CONF,
        iou_threshold=NMS_IOU,
        max_det=MAX_DET,
    )

    # Warmup outside measured totals
    warmup_img = images_by_name[dataset_records[0]["name"]]
    for _ in range(WARMUP_RUNS):
        engine.predict(warmup_img)

    all_summary_rows: list[dict[str, Any]] = []
    all_per_class_rows: list[dict[str, Any]] = []
    all_per_image_rows: list[dict[str, Any]] = []

    for idx, (cond, sev, param) in enumerate(CONDITIONS, 1):
        ckpt_path = CHECKPOINT_DIR / f"{condition_key(cond, sev)}.json"
        if ckpt_path.exists():
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if ckpt.get("model_sha256") == model_hash and ckpt.get("seed") == SEED:
                print(f"[{idx:02d}/{len(CONDITIONS)}] Resuming {cond}/{sev} from checkpoint.")
                res = ckpt["result"]
                all_summary_rows.extend(res["summary_rows"])
                all_per_class_rows.extend(res["per_class_rows"])
                all_per_image_rows.extend(res["per_image_rows"])
                continue

        print(f"[{idx:02d}/{len(CONDITIONS)}] Evaluating {cond} ({sev}, param={param})...")
        res = evaluate_condition(
            engine=engine,
            dataset_records=dataset_records,
            images_by_name=images_by_name,
            noise_by_name=noise_by_name,
            condition=cond,
            severity=sev,
            param=param,
            preview_names=preview_names,
        )
        ckpt_payload = {
            "model_sha256": model_hash,
            "seed": SEED,
            "result": res,
        }
        atomic_write_text(ckpt_path, json.dumps(ckpt_payload))
        all_summary_rows.extend(res["summary_rows"])
        all_per_class_rows.extend(res["per_class_rows"])
        all_per_image_rows.extend(res["per_image_rows"])

    enriched_summary = add_baseline_deltas(all_summary_rows)
    assert len(enriched_summary) == 44, f"Expected 44 summary rows, got {len(enriched_summary)}"
    assert len(all_per_class_rows) == 264, f"Expected 264 per-class rows, got {len(all_per_class_rows)}"
    assert len(all_per_image_rows) == 8800, f"Expected 8800 per-image rows, got {len(all_per_image_rows)}"

    save_csv_atomic(OUTPUT_DIR / "robustness_summary.csv", enriched_summary)
    save_csv_atomic(OUTPUT_DIR / "robustness_per_class.csv", all_per_class_rows)
    save_csv_atomic(OUTPUT_DIR / "robustness_per_image.csv", all_per_image_rows)

    plots = generate_plots(enriched_summary)
    meta["generated_plots"] = plots
    atomic_write_text(OUTPUT_DIR / "experiment_metadata.json", json.dumps(meta, indent=2))

    print_terminal_summary(enriched_summary)
    print(f"\nSaved outputs to {OUTPUT_DIR} ({len(plots)} charts).")


if __name__ == "__main__":
    main()
