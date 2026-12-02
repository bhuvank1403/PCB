from pathlib import Path
from collections import Counter
import csv
import json

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pcb_inference_engine import (
    PCBInferenceEngine,
    CLASS_NAMES,
    calculate_iou
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

DATASET = BASE / "pcb_group_disjoint_yolo"

IMAGE_DIR = DATASET / "images/val"
LABEL_DIR = DATASET / "labels/val"

MODEL_DIR = BASE / "onnx_export_results"

OUTPUT = BASE / "confidence_optimization_results"

RESOLUTIONS = [640, 800, 960]

THRESHOLDS = [
    round(i * 0.05, 2)
    for i in range(1, 20)
]

CPU_THREADS = 4

CACHE_CONFIDENCE = 0.001

NMS_IOU = 0.7
MATCH_IOU = 0.5

MAX_DET = 300

EXPECTED_IMAGES = 200
EXPECTED_ANNOTATIONS = 1185

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

CRITICAL_CLASSES = [0, 1]

# Preliminary operating targets.
# Not industrial certification standards.

MIN_PRECISION = 0.85
MIN_OPEN_RECALL = 0.80
MIN_SHORT_RECALL = 0.80


# ==========================================
# UTILITIES
# ==========================================

def save_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def safe_divide(a, b):

    return a / b if b else 0.0


def calculate_metrics(tp, fp, fn):

    precision = safe_divide(
        tp, tp + fp
    )

    recall = safe_divide(
        tp, tp + fn
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    f2 = safe_divide(
        5 * precision * recall,
        4 * precision + recall
    )

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2
    }


# ==========================================
# LOAD GROUND TRUTH
# ==========================================

def load_ground_truth(
    label_path,
    width,
    height
):

    if not label_path.exists():

        raise FileNotFoundError(label_path)

    records = []

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:

            raise RuntimeError(
                f"Invalid label: {label_path}"
            )

        cls, xc, yc, bw, bh = map(
            float, values
        )

        cls = int(cls)

        if cls not in CLASS_NAMES:

            raise RuntimeError(
                f"Invalid class: {cls}"
            )

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height

        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        records.append([
            x1, y1, x2, y2, cls
        ])

    return np.asarray(
        records,
        dtype=np.float32
    ).reshape(-1, 5)


# ==========================================
# VERIFY VALIDATION DATASET
# ==========================================

def load_dataset():

    paths = sorted([
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in EXTENSIONS
    ])

    if len(paths) != EXPECTED_IMAGES:

        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} images, "
            f"found {len(paths)}"
        )

    records = []
    class_counts = Counter()

    for path in paths:

        image = cv2.imread(str(path))

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {path}"
            )

        height, width = image.shape[:2]

        gt = load_ground_truth(
            LABEL_DIR / f"{path.stem}.txt",
            width,
            height
        )

        for row in gt:

            class_counts[
                CLASS_NAMES[int(row[4])]
            ] += 1

        records.append({
            "name": path.name,
            "path": path,
            "ground_truth": gt
        })

    total_annotations = sum(
        len(r["ground_truth"])
        for r in records
    )

    if total_annotations != EXPECTED_ANNOTATIONS:

        raise RuntimeError(
            f"Expected {EXPECTED_ANNOTATIONS} "
            f"annotations, found {total_annotations}"
        )

    print("Validation images:", len(records))

    print(
        "Ground-truth annotations:",
        total_annotations
    )

    print("\nCLASS DISTRIBUTION")

    for cls, name in CLASS_NAMES.items():

        print(
            f"{name:12s}: {class_counts[name]}"
        )

    print(
        "Defect-free validation images:",
        sum(
            len(r["ground_truth"]) == 0
            for r in records
        )
    )

    return records


# ==========================================
# CACHE MODEL PREDICTIONS
# ==========================================

def cache_predictions(size, dataset):

    print("\n" + "=" * 75)

    print(
        f"CACHING PREDICTIONS: "
        f"{size} x {size}"
    )

    print("=" * 75)

    model_path = (
        MODEL_DIR / f"M2_FP32_{size}.onnx"
    )

    engine = PCBInferenceEngine(
        model_path,
        threads=CPU_THREADS,
        confidence=CACHE_CONFIDENCE,
        iou_threshold=NMS_IOU,
        max_det=MAX_DET
    )

    cache = {}
    detection_counts = []

    for index, record in enumerate(
        dataset, 1
    ):

        image = cv2.imread(
            str(record["path"])
        )

        detections, _ = engine.predict(image)

        cache[record["name"]] = detections

        detection_counts.append(
            len(detections)
        )

        if index % 25 == 0:

            print(
                f"Processed {index}/{len(dataset)}"
            )

    serializable = {
        name: detections.tolist()
        for name, detections in cache.items()
    }

    cache_path = (
        OUTPUT / f"predictions_{size}.json"
    )

    cache_path.write_text(
        json.dumps(serializable),
        encoding="utf-8"
    )

    print(
        "Cached predictions:",
        sum(detection_counts)
    )

    print(
        "Images reaching max_det:",
        sum(
            count >= MAX_DET
            for count in detection_counts
        )
    )

    return cache


# ==========================================
# CLASS-AWARE GROUND-TRUTH MATCHING
# ==========================================

def match_image(
    detections,
    ground_truth,
    threshold
):

    detections = detections[
        detections[:, 4] > threshold
    ]

    # Sort detections by decreasing confidence.

    order = np.argsort(
        -detections[:, 4],
        kind="stable"
    )

    detections = detections[order]

    matched_gt = set()

    stats = {
        cls: {
            "tp": 0,
            "fp": 0,
            "fn": 0
        }
        for cls in CLASS_NAMES
    }

    for prediction in detections:

        cls = int(prediction[5])

        candidates = [
            index
            for index in range(
                len(ground_truth)
            )
            if index not in matched_gt
            and int(
                ground_truth[index, 4]
            ) == cls
        ]

        if not candidates:

            stats[cls]["fp"] += 1
            continue

        ious = calculate_iou(
            prediction[:4],
            ground_truth[candidates, :4]
        )

        best_local = int(
            np.argmax(ious)
        )

        best_iou = float(
            ious[best_local]
        )

        if best_iou >= MATCH_IOU:

            matched_index = candidates[
                best_local
            ]

            matched_gt.add(matched_index)

            stats[cls]["tp"] += 1

        else:

            stats[cls]["fp"] += 1

    for index, gt in enumerate(
        ground_truth
    ):

        if index not in matched_gt:

            cls = int(gt[4])

            stats[cls]["fn"] += 1

    return stats, len(detections)


# ==========================================
# EVALUATE ONE CONFIDENCE THRESHOLD
# ==========================================

def evaluate_threshold(
    size,
    threshold,
    dataset,
    cache
):

    totals = {
        cls: {
            "tp": 0,
            "fp": 0,
            "fn": 0
        }
        for cls in CLASS_NAMES
    }

    defective_images = 0
    missed_defective_images = 0

    images_with_any_missed_defect = 0

    images_with_critical_defects = 0

    images_with_missed_critical_defect = 0

    for record in dataset:

        gt = record["ground_truth"]

        predictions = cache[
            record["name"]
        ]

        stats, prediction_count = (
            match_image(
                predictions,
                gt,
                threshold
            )
        )

        for cls in CLASS_NAMES:

            for key in ["tp", "fp", "fn"]:

                totals[cls][key] += (
                    stats[cls][key]
                )

        if len(gt) > 0:

            defective_images += 1

            # Inspection verdict would contain
            # no detected defect at all.

            if prediction_count == 0:

                missed_defective_images += 1

        if any(
            stats[cls]["fn"] > 0
            for cls in CLASS_NAMES
        ):

            images_with_any_missed_defect += 1

        critical_gt = sum(
            int(row[4]) in CRITICAL_CLASSES
            for row in gt
        )

        if critical_gt > 0:

            images_with_critical_defects += 1

            if any(
                stats[cls]["fn"] > 0
                for cls in CRITICAL_CLASSES
            ):

                images_with_missed_critical_defect += 1

    class_rows = []

    for cls, name in CLASS_NAMES.items():

        metrics = calculate_metrics(
            totals[cls]["tp"],
            totals[cls]["fp"],
            totals[cls]["fn"]
        )

        class_rows.append({
            "resolution": size,
            "threshold": threshold,
            "class": name,
            **metrics
        })

    total_tp = sum(
        r["tp"] for r in totals.values()
    )

    total_fp = sum(
        r["fp"] for r in totals.values()
    )

    total_fn = sum(
        r["fn"] for r in totals.values()
    )

    overall = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    if total_tp + total_fn != EXPECTED_ANNOTATIONS:

        raise RuntimeError(
            "Ground-truth count mismatch."
        )

    lookup = {
        row["class"]: row
        for row in class_rows
    }

    open_recall = lookup["open"]["recall"]
    short_recall = lookup["short"]["recall"]

    target_pass = (
        overall["precision"] >= MIN_PRECISION
        and open_recall >= MIN_OPEN_RECALL
        and short_recall >= MIN_SHORT_RECALL
    )

    summary = {
        "resolution": size,
        "threshold": threshold,
        **overall,
        "open_recall": open_recall,
        "short_recall": short_recall,
        "defective_images": defective_images,
        "missed_defective_images":
            missed_defective_images,
        "image_level_miss_rate":
            safe_divide(
                missed_defective_images,
                defective_images
            ),
        "images_with_any_missed_defect":
            images_with_any_missed_defect,
        "images_with_critical_defects":
            images_with_critical_defects,
        "images_with_missed_critical_defect":
            images_with_missed_critical_defect,
        "critical_image_miss_rate":
            safe_divide(
                images_with_missed_critical_defect,
                images_with_critical_defects
            ),
        "operating_targets_met": target_pass
    }

    return summary, class_rows


# ==========================================
# SELECT OPERATING THRESHOLDS
# ==========================================

def select_thresholds(results):

    selections = []

    print("\n" + "=" * 90)

    print("OPERATING THRESHOLD SELECTION")

    print("=" * 90)

    for size in RESOLUTIONS:

        rows = [
            row for row in results
            if row["resolution"] == size
        ]

        best_f1 = max(
            rows,
            key=lambda r: (
                r["f1"],
                r["recall"],
                r["precision"]
            )
        )

        best_f2 = max(
            rows,
            key=lambda r: (
                r["f2"],
                r["recall"],
                r["precision"]
            )
        )

        feasible = [
            row for row in rows
            if row["operating_targets_met"]
        ]

        baseline = next(
            row for row in rows
            if row["threshold"] == 0.25
        )

        candidates = [
            ("baseline_025", baseline),
            ("maximum_F1", best_f1),
            ("maximum_F2", best_f2)
        ]

        if feasible:

            best_constrained = max(
                feasible,
                key=lambda r: (
                    r["f2"],
                    r["recall"],
                    r["precision"]
                )
            )

            candidates.append(
                (
                    "constrained_F2",
                    best_constrained
                )
            )

        print(f"\nRESOLUTION: {size}")

        for selection, row in candidates:

            selections.append({
                "selection": selection,
                **row
            })

            print(
                f"{selection:18s} | "
                f"Conf: {row['threshold']:.2f} | "
                f"P: {row['precision']*100:.2f}% | "
                f"R: {row['recall']*100:.2f}% | "
                f"F1: {row['f1']:.4f} | "
                f"F2: {row['f2']:.4f}"
            )

            print(
                f"    TP={row['tp']} | "
                f"FP={row['fp']} | "
                f"FN={row['fn']} | "
                f"Open recall="
                f"{row['open_recall']*100:.2f}% | "
                f"Short recall="
                f"{row['short_recall']*100:.2f}%"
            )

            print(
                f"    Images with zero detections: "
                f"{row['missed_defective_images']} | "
                f"Images with missed critical defects: "
                f"{row['images_with_missed_critical_defect']}"
            )

        if not feasible:

            print(
                "No confidence threshold meets "
                "all preliminary operating targets."
            )

    save_csv(
        OUTPUT / "selected_thresholds.csv",
        selections
    )

    return selections


# ==========================================
# GENERATE PLOTS
# ==========================================

def generate_plots(results, class_rows):

    for size in RESOLUTIONS:

        rows = [
            row for row in results
            if row["resolution"] == size
        ]

        x = [
            row["threshold"] for row in rows
        ]

        # Precision, recall, F1 and F2.

        plt.figure(figsize=(10, 6))

        for metric in [
            "precision",
            "recall",
            "f1",
            "f2"
        ]:

            plt.plot(
                x,
                [r[metric] for r in rows],
                marker="o",
                label=metric.upper()
            )

        plt.axvline(
            0.25,
            linestyle="--",
            label="Current confidence 0.25"
        )

        plt.xlabel("Confidence threshold")
        plt.ylabel("Metric")
        plt.ylim(0, 1.05)

        plt.title(
            f"Operating Threshold Analysis - {size}"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"metrics_{size}.png",
            dpi=300
        )

        plt.close()

        # Critical class recall.

        plt.figure(figsize=(10, 6))

        for defect in ["open", "short"]:

            subset = [
                row for row in class_rows
                if row["resolution"] == size
                and row["class"] == defect
            ]

            plt.plot(
                [r["threshold"] for r in subset],
                [r["recall"] for r in subset],
                marker="o",
                label=defect
            )

        plt.axhline(
            0.80,
            linestyle="--",
            label="Proposed recall target"
        )

        plt.xlabel("Confidence threshold")
        plt.ylabel("Recall")
        plt.ylim(0, 1.05)

        plt.title(
            f"Critical Defect Recall - {size}"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"critical_recall_{size}.png",
            dpi=300
        )

        plt.close()

        # False positives and missed defects.

        plt.figure(figsize=(10, 6))

        plt.plot(
            x,
            [r["fp"] for r in rows],
            marker="o",
            label="False positives"
        )

        plt.plot(
            x,
            [r["fn"] for r in rows],
            marker="o",
            label="Missed defects"
        )

        plt.xlabel("Confidence threshold")
        plt.ylabel("Detection count")

        plt.title(
            f"False Positive / Miss Trade-off - {size}"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"errors_{size}.png",
            dpi=300
        )

        plt.close()


# ==========================================
# MAIN CONTROLLER
# ==========================================

def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)

    print("PCB CONFIDENCE THRESHOLD OPTIMIZATION")

    print("=" * 75)

    print("Resolutions:", RESOLUTIONS)

    print("Thresholds:", THRESHOLDS)

    print("Matching IoU:", MATCH_IOU)

    print("NMS IoU:", NMS_IOU)

    print("CPU threads:", CPU_THREADS)

    print("\nPRELIMINARY OPERATING TARGETS")

    print("Minimum precision:", MIN_PRECISION)

    print("Minimum open recall:", MIN_OPEN_RECALL)

    print("Minimum short recall:", MIN_SHORT_RECALL)

    dataset = load_dataset()

    all_results = []
    all_class_results = []

    for size in RESOLUTIONS:

        cache = cache_predictions(
            size, dataset
        )

        print(
            f"\nTHRESHOLD EVALUATION: {size}"
        )

        print(
            f"{'Conf':>6s}"
            f"{'TP':>8s}"
            f"{'FP':>8s}"
            f"{'FN':>8s}"
            f"{'P':>10s}"
            f"{'R':>10s}"
            f"{'F1':>10s}"
            f"{'F2':>10s}"
        )

        for threshold in THRESHOLDS:

            row, per_class = evaluate_threshold(
                size,
                threshold,
                dataset,
                cache
            )

            all_results.append(row)
            all_class_results.extend(per_class)

            print(
                f"{threshold:6.2f}"
                f"{row['tp']:8d}"
                f"{row['fp']:8d}"
                f"{row['fn']:8d}"
                f"{row['precision']*100:9.2f}%"
                f"{row['recall']*100:9.2f}%"
                f"{row['f1']:10.4f}"
                f"{row['f2']:10.4f}"
            )

        save_csv(
            OUTPUT / "threshold_summary.csv",
            all_results
        )

        save_csv(
            OUTPUT / "threshold_per_class.csv",
            all_class_results
        )

        del cache

    selections = select_thresholds(
        all_results
    )

    generate_plots(
        all_results,
        all_class_results
    )

    print("\n" + "=" * 75)

    print("EXPERIMENT COMPLETE")

    print("=" * 75)

    print(
        "Model inference instances:",
        len(dataset) * len(RESOLUTIONS)
    )

    print(
        "Threshold configurations:",
        len(all_results)
    )

    print(
        "Class-wise evaluations:",
        len(all_class_results)
    )

    print(
        "Operating threshold selections:",
        len(selections)
    )

    print("Output directory:", OUTPUT)

    print("\nIMPORTANT LIMITATIONS:")

    print(
        "Metrics use confidence-ordered, "
        "class-aware greedy matching at IoU 0.50."
    )

    print(
        "These metrics are fixed-threshold "
        "micro-averaged metrics, not mAP."
    )

    print(
        "They may differ from Ultralytics "
        "validation precision and recall."
    )

    print(
        "Confidence thresholds are selected "
        "on the validation dataset."
    )

    print(
        "The dataset contains no known "
        "defect-free validation images."
    )

    print(
        "False-positive detections are not "
        "equivalent to defective-board false "
        "rejection rates."
    )

    print(
        "Cached predictions use NMS IoU 0.70 "
        "and max_det 300."
    )

    print(
        "Operating targets are preliminary "
        "engineering choices."
    )

    print(
        "Physical PCB validation remains necessary."
    )

    print(
        "The original test dataset was not used."
    )

    print(
        "\nCONFIDENCE THRESHOLD OPTIMIZATION COMPLETE"
    )


if __name__ == "__main__":

    main()