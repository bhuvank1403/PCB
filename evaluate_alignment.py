
from pathlib import Path
import csv
import time

import torch
import numpy as np
from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

MODEL_PATH = (
    BASE / "runs/pcb_yolo11n_img960/weights/best.pt"
)

ORIGINAL_DATA = BASE / "pcb_yolo/data.yaml"
ALIGNED_DATA = BASE / "pcb_aligned_yolo/data.yaml"

ALIGNMENT_REPORT = (
    BASE / "adaptive_alignment_results"
    / "adaptive_alignment_report.csv"
)

OUTPUT = BASE / "alignment_evaluation"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 960
BATCH_SIZE = 4
CONFIDENCE = 0.001
NMS_IOU = 0.7

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ==========================================
# VERIFY REQUIRED FILES
# ==========================================

for path in [
    MODEL_PATH,
    ORIGINAL_DATA,
    ALIGNED_DATA,
    ALIGNMENT_REPORT
]:
    if not path.exists():
        raise FileNotFoundError(path)


# ==========================================
# VERIFY MATCHING DATASETS
# ==========================================

def image_stems(directory):

    files = [
        p for p in directory.iterdir()
        if p.suffix.lower()
        in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    stems = {p.stem for p in files}

    if len(stems) != len(files):
        raise RuntimeError("Duplicate image stems")

    return stems


def label_stems(directory):

    return {
        p.stem for p in directory.glob("*.txt")
    }


original_images = image_stems(
    BASE / "pcb_yolo/images/val"
)

aligned_images = image_stems(
    BASE / "pcb_aligned_yolo/images/val"
)

original_labels = label_stems(
    BASE / "pcb_yolo/labels/val"
)

aligned_labels = label_stems(
    BASE / "pcb_aligned_yolo/labels/val"
)

if not (
    original_images
    == aligned_images
    == original_labels
    == aligned_labels
):
    raise RuntimeError(
        "Original and aligned dataset samples differ."
    )

if len(original_images) != 200:
    raise RuntimeError(
        "Expected exactly 200 validation samples."
    )


print("=" * 65)
print("PCB ALIGNMENT ABLATION EXPERIMENT")
print("=" * 65)

print("Model:", MODEL_PATH)
print("Device:", DEVICE)
print("CUDA available:", torch.cuda.is_available())
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Matching validation samples:", len(original_images))


# ==========================================
# READ ALIGNMENT LATENCY
# ==========================================

with ALIGNMENT_REPORT.open(
    "r", encoding="utf-8", newline=""
) as file:

    alignment_rows = list(
        csv.DictReader(file)
    )

alignment_stems = {
    Path(row["image"]).stem
    for row in alignment_rows
}

if (
    alignment_stems != original_images
    or len(alignment_rows) != len(original_images)
):
    raise RuntimeError(
        "Alignment report does not match validation samples."
    )

alignment_latencies = [
    float(row["total_latency_ms"])
    for row in alignment_rows
]

mean_alignment_ms = float(
    np.mean(alignment_latencies)
)

print(
    f"Mean alignment latency: "
    f"{mean_alignment_ms:.2f} ms"
)


# ==========================================
# MODEL EVALUATION FUNCTION
# ==========================================

def evaluate(name, dataset_yaml, alignment_ms):

    print("\n" + "=" * 65)
    print("EXPERIMENT:", name)
    print("=" * 65)

    model = YOLO(str(MODEL_PATH))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    start = time.perf_counter()

    metrics = model.val(

        data=str(dataset_yaml),
        split="val",

        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        conf=CONFIDENCE,
        iou=NMS_IOU,

        device=DEVICE,
        workers=0,

        rect=False,
        half=False,
        augment=False,

        max_det=300,
        plots=True,

        project=str(OUTPUT),
        name=name,
        exist_ok=True,

        verbose=True

    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    wall_time = (
        time.perf_counter() - start
    )


    # ======================================
    # ACCURACY METRICS
    # ======================================

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    f1_from_means = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)


    # ======================================
    # LATENCY METRICS
    # ======================================

    preprocess_ms = float(
        metrics.speed.get("preprocess", 0)
    )

    inference_ms = float(
        metrics.speed.get("inference", 0)
    )

    postprocess_ms = float(
        metrics.speed.get("postprocess", 0)
    )

    detection_ms = (
        preprocess_ms
        + inference_ms
        + postprocess_ms
    )

    estimated_total_ms = (
        alignment_ms + detection_ms
    )

    estimated_fps = (
        1000 / max(estimated_total_ms, 1e-12)
    )


    # ======================================
    # STORE OVERALL RESULTS
    # ======================================

    result = {

        "experiment": name,

        "precision": precision,

        "recall": recall,

        "f1_from_mean_precision_recall":
            f1_from_means,

        "mAP50": map50,

        "mAP50_95": map50_95,

        "preprocess_ms": preprocess_ms,

        "inference_ms": inference_ms,

        "postprocess_ms": postprocess_ms,

        "alignment_ms": alignment_ms,

        "detection_ms": detection_ms,

        "estimated_combined_ms":
            estimated_total_ms,

        "estimated_processing_fps":
            estimated_fps,

        "validation_wall_time_seconds":
            wall_time

    }


    # ======================================
    # PER-CLASS RESULTS
    # ======================================

    class_results = []

    print("\nPER-CLASS PERFORMANCE")

    for index, cls in enumerate(
        metrics.box.ap_class_index
    ):

        cls = int(cls)

        p, r, ap50, ap = (
            metrics.box.class_result(index)
        )

        row = {

            "experiment": name,

            "class": model.names[cls],

            "precision": float(p),

            "recall": float(r),

            "mAP50": float(ap50),

            "mAP50_95": float(ap)

        }

        class_results.append(row)

        print(
            f"{model.names[cls]:12s} | "
            f"P={p:.4f} | "
            f"R={r:.4f} | "
            f"mAP50={ap50:.4f} | "
            f"mAP50-95={ap:.4f}"
        )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, class_results


# ==========================================
# EXPERIMENT 1: BASELINE YOLO11n
# ==========================================

baseline, baseline_classes = evaluate(

    name="E1_baseline",

    dataset_yaml=ORIGINAL_DATA,

    alignment_ms=0.0

)


# ==========================================
# EXPERIMENT 2: ALIGNMENT + YOLO11n
# ==========================================

aligned, aligned_classes = evaluate(

    name="E2_adaptive_alignment",

    dataset_yaml=ALIGNED_DATA,

    alignment_ms=mean_alignment_ms

)


# ==========================================
# SAVE OVERALL COMPARISON
# ==========================================

summary_path = OUTPUT / "comparison_summary.csv"

with summary_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=list(baseline.keys())

    )

    writer.writeheader()

    writer.writerows([
        baseline,
        aligned
    ])


# ==========================================
# SAVE PER-CLASS COMPARISON
# ==========================================

class_rows = (
    baseline_classes + aligned_classes
)

class_path = OUTPUT / "per_class_comparison.csv"

with class_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=list(class_rows[0].keys())

    )

    writer.writeheader()
    writer.writerows(class_rows)


# ==========================================
# PRINT FINAL COMPARISON
# ==========================================

print("\n" + "=" * 78)
print("FINAL ALIGNMENT ABLATION RESULTS")
print("=" * 78)

print(
    f"{'Metric':25s}"
    f"{'Baseline':>14s}"
    f"{'Aligned':>14s}"
    f"{'Difference':>14s}"
)

print("-" * 78)


# ==========================================
# ACCURACY COMPARISON
# ==========================================

accuracy_metrics = {

    "Precision": "precision",

    "Recall": "recall",

    "F1 from mean P/R":
        "f1_from_mean_precision_recall",

    "mAP@50": "mAP50",

    "mAP@50-95": "mAP50_95"

}

for label, key in accuracy_metrics.items():

    a = baseline[key] * 100
    b = aligned[key] * 100

    print(
        f"{label:25s}"
        f"{a:13.2f}%"
        f"{b:13.2f}%"
        f"{b-a:13.2f} pp"
    )

print("-" * 78)


# ==========================================
# LATENCY COMPARISON
# ==========================================

speed_metrics = {

    "Preprocess (ms)": "preprocess_ms",

    "Inference (ms)": "inference_ms",

    "Postprocess (ms)": "postprocess_ms",

    "Alignment (ms)": "alignment_ms",

    "Detection total (ms)": "detection_ms",

    "Est. combined (ms)": "estimated_combined_ms",

    "Est. processing FPS": "estimated_processing_fps"

}

for label, key in speed_metrics.items():

    a = baseline[key]
    b = aligned[key]

    print(
        f"{label:25s}"
        f"{a:14.2f}"
        f"{b:14.2f}"
        f"{b-a:14.2f}"
    )


# ==========================================
# PER-CLASS COMPARISON TABLE
# ==========================================

print("\n" + "=" * 78)
print("PER-CLASS mAP50-95 COMPARISON")
print("=" * 78)

baseline_lookup = {
    row["class"]: row
    for row in baseline_classes
}

aligned_lookup = {
    row["class"]: row
    for row in aligned_classes
}

print(
    f"{'Class':15s}"
    f"{'Baseline':>15s}"
    f"{'Aligned':>15s}"
    f"{'Difference':>15s}"
)

print("-" * 60)

for name, original in baseline_lookup.items():

    if name not in aligned_lookup:
        continue

    updated = aligned_lookup[name]

    a = original["mAP50_95"] * 100
    b = updated["mAP50_95"] * 100

    print(
        f"{name:15s}"
        f"{a:14.2f}%"
        f"{b:14.2f}%"
        f"{b-a:14.2f} pp"
    )


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nSaved reports:")

print(summary_path)
print(class_path)

print("\nIMPORTANT:")

print(
    "Combined latency is an estimate from "
    "separate alignment and detection measurements."
)

print(
    "Validation throughput is not measured "
    "live-camera FPS."
)

print(
    "F1 is calculated from mean precision "
    "and mean recall."
)

print("\nALIGNMENT ABLATION COMPLETE")
