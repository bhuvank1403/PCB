
from pathlib import Path
import csv
import time

import torch
import numpy as np
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

MODEL_PATH = (
    BASE / "runs/pcb_yolo11n_img960/weights/best.pt"
)

DISTORTION_ROOT = BASE / "pcb_distorted_yolo"

OUTPUT = BASE / "distortion_evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 960
BATCH_SIZE = 4
CONFIDENCE = 0.001
NMS_IOU = 0.7

DEVICE = 0 if torch.cuda.is_available() else "cpu"

DATASETS = {

    "D0_original": {
        "yaml": BASE / "pcb_yolo/data.yaml",
        "images": BASE / "pcb_yolo/images/val",
        "labels": BASE / "pcb_yolo/labels/val",
        "expected_boxes": 1388
    },

    "D1_mild": {
        "yaml": DISTORTION_ROOT / "D1_mild/data.yaml",
        "images": DISTORTION_ROOT / "D1_mild/images/val",
        "labels": DISTORTION_ROOT / "D1_mild/labels/val",
        "expected_boxes": 1388
    },

    "D2_moderate": {
        "yaml": DISTORTION_ROOT / "D2_moderate/data.yaml",
        "images": DISTORTION_ROOT / "D2_moderate/images/val",
        "labels": DISTORTION_ROOT / "D2_moderate/labels/val",
        "expected_boxes": 1388
    },

    "D3_severe": {
        "yaml": DISTORTION_ROOT / "D3_severe/data.yaml",
        "images": DISTORTION_ROOT / "D3_severe/images/val",
        "labels": DISTORTION_ROOT / "D3_severe/labels/val",
        "expected_boxes": 1385
    }
}


# ==========================================
# VERIFY MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)


# ==========================================
# DATASET VERIFICATION
# ==========================================

def verify_dataset(name, config):

    if not config["yaml"].exists():
        raise FileNotFoundError(config["yaml"])

    images = sorted([
        p for p in config["images"].iterdir()
        if p.suffix.lower()
        in [".jpg", ".jpeg", ".png", ".bmp"]
    ])

    if len(images) != 200:
        raise RuntimeError(
            f"{name}: Expected 200 images, "
            f"found {len(images)}"
        )

    stems = {p.stem for p in images}

    if len(stems) != len(images):
        raise RuntimeError(
            f"{name}: Duplicate image stems"
        )

    label_files = list(
        config["labels"].glob("*.txt")
    )

    label_stems = {
        p.stem for p in label_files
    }

    if stems != label_stems:
        raise RuntimeError(
            f"{name}: Image-label mismatch"
        )

    annotation_count = 0

    for image_path in images:

        label_path = (
            config["labels"]
            / f"{image_path.stem}.txt"
        )

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        annotation_count += sum(
            bool(line.strip())
            for line in lines
        )

    if annotation_count != config["expected_boxes"]:

        raise RuntimeError(
            f"{name}: Expected "
            f"{config['expected_boxes']} boxes, "
            f"found {annotation_count}"
        )

    print(
        f"{name:16s} | "
        f"Images: {len(images)} | "
        f"Annotations: {annotation_count}"
    )

    return stems, annotation_count


print("=" * 70)
print("YOLO11n GEOMETRIC ROBUSTNESS EXPERIMENT")
print("=" * 70)

print("Model:", MODEL_PATH)
print("Device:", DEVICE)
print("CUDA:", torch.cuda.is_available())
print("Input resolution:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)

print("\nDATASET VERIFICATION")

baseline_stems = None
verified_counts = {}

for name, config in DATASETS.items():

    stems, count = verify_dataset(
        name, config
    )

    verified_counts[name] = count

    if baseline_stems is None:
        baseline_stems = stems

    elif stems != baseline_stems:

        raise RuntimeError(
            f"{name}: Sample identities differ "
            "from original validation dataset."
        )


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate(name, config):

    print("\n" + "=" * 70)
    print("EXPERIMENT:", name)
    print("=" * 70)

    model = YOLO(str(MODEL_PATH))

    if torch.cuda.is_available():

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    start = time.perf_counter()

    metrics = model.val(

        data=str(config["yaml"]),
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
    # OVERALL ACCURACY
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
    # PROCESSING LATENCY
    # ======================================

    preprocess_ms = float(
        metrics.speed["preprocess"]
    )

    inference_ms = float(
        metrics.speed["inference"]
    )

    postprocess_ms = float(
        metrics.speed["postprocess"]
    )

    detection_ms = (
        preprocess_ms
        + inference_ms
        + postprocess_ms
    )

    result = {

        "experiment": name,

        "images": 200,

        "annotations": verified_counts[name],

        "precision": precision,

        "recall": recall,

        "f1_from_mean_precision_recall":
            f1_from_means,

        "mAP50": map50,

        "mAP50_95": map50_95,

        "preprocess_ms": preprocess_ms,

        "inference_ms": inference_ms,

        "postprocess_ms": postprocess_ms,

        "detection_ms": detection_ms,

        "estimated_processing_fps":
            1000 / max(detection_ms, 1e-12),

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
# RUN ALL FOUR EXPERIMENTS
# ==========================================

overall_results = []
all_class_results = []

for name, config in DATASETS.items():

    result, class_results = evaluate(
        name,
        config
    )

    overall_results.append(result)

    all_class_results.extend(
        class_results
    )


# ==========================================
# CALCULATE PERFORMANCE DIFFERENCES
# ==========================================

baseline = overall_results[0]

for row in overall_results:

    row["mAP50_change_pp"] = (
        row["mAP50"]
        - baseline["mAP50"]
    ) * 100

    row["mAP50_95_change_pp"] = (
        row["mAP50_95"]
        - baseline["mAP50_95"]
    ) * 100

    row["recall_change_pp"] = (
        row["recall"]
        - baseline["recall"]
    ) * 100

    row["mAP50_95_retention_pct"] = (
        row["mAP50_95"]
        / max(baseline["mAP50_95"], 1e-12)
    ) * 100


# ==========================================
# SAVE OVERALL CSV
# ==========================================

summary_path = (
    OUTPUT / "distortion_accuracy_summary.csv"
)

with summary_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(
            overall_results[0].keys()
        )
    )

    writer.writeheader()
    writer.writerows(overall_results)


# ==========================================
# SAVE PER-CLASS CSV
# ==========================================

class_path = (
    OUTPUT / "distortion_per_class.csv"
)

with class_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(
            all_class_results[0].keys()
        )
    )

    writer.writeheader()
    writer.writerows(all_class_results)


# ==========================================
# PLOT 1: OVERALL ACCURACY
# ==========================================

levels = ["D0", "D1", "D2", "D3"]

plt.figure(figsize=(10, 6))

for key, label in [

    ("precision", "Precision"),

    ("recall", "Recall"),

    ("mAP50", "mAP@50"),

    ("mAP50_95", "mAP@50-95")
]:

    values = [
        row[key] * 100
        for row in overall_results
    ]

    plt.plot(
        levels,
        values,
        marker="o",
        linewidth=2,
        label=label
    )

plt.xlabel("Geometric distortion level")
plt.ylabel("Performance (%)")

plt.title(
    "YOLO11n Robustness Against "
    "Geometric PCB Distortion"
)

plt.ylim(0, 101)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "01_robustness_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# PLOT 2: STRICT LOCALIZATION ACCURACY
# ==========================================

values = [
    row["mAP50_95"] * 100
    for row in overall_results
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    levels,
    values
)

for bar, value in zip(bars, values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.5,
        f"{value:.2f}%",
        ha="center"
    )

plt.xlabel("Geometric distortion level")
plt.ylabel("mAP@50-95 (%)")

plt.title(
    "Strict Defect Localization Accuracy"
)

plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "02_localization_accuracy.png",
    dpi=300
)

plt.close()


# ==========================================
# PLOT 3: PER-CLASS ROBUSTNESS
# ==========================================

class_names = [

    "open",
    "short",
    "mousebite",
    "spur",
    "copper",
    "pin-hole"
]

lookup = {

    (row["experiment"], row["class"]): row

    for row in all_class_results
}

plt.figure(figsize=(11, 7))

for class_name in class_names:

    values = [

        lookup[
            (experiment, class_name)
        ]["mAP50_95"] * 100

        for experiment in DATASETS
    ]

    plt.plot(

        levels,
        values,

        marker="o",
        linewidth=2,

        label=class_name
    )

plt.xlabel("Geometric distortion level")
plt.ylabel("mAP@50-95 (%)")

plt.title(
    "Class-wise PCB Defect Robustness"
)

plt.ylim(0, 101)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "03_per_class_robustness.png",
    dpi=300
)

plt.close()


# ==========================================
# FINAL OVERALL RESULTS
# ==========================================

print("\n" + "=" * 105)
print("FINAL GEOMETRIC ROBUSTNESS RESULTS")
print("=" * 105)

print(

    f"{'Experiment':18s}"

    f"{'Precision':>12s}"

    f"{'Recall':>12s}"

    f"{'F1':>12s}"

    f"{'mAP50':>12s}"

    f"{'mAP50-95':>12s}"

    f"{'Change':>12s}"

)

print("-" * 105)

for row in overall_results:

    print(

        f"{row['experiment']:18s}"

        f"{row['precision']*100:11.2f}%"

        f"{row['recall']*100:11.2f}%"

        f"{row['f1_from_mean_precision_recall']*100:11.2f}%"

        f"{row['mAP50']*100:11.2f}%"

        f"{row['mAP50_95']*100:11.2f}%"

        f"{row['mAP50_95_change_pp']:9.2f} pp"
    )


# ==========================================
# FINAL LATENCY RESULTS
# ==========================================

print("\n" + "=" * 85)
print("PROCESSING LATENCY COMPARISON")
print("=" * 85)

print(

    f"{'Experiment':18s}"

    f"{'Preprocess':>13s}"

    f"{'Inference':>13s}"

    f"{'Postprocess':>13s}"

    f"{'Total ms':>12s}"

    f"{'Est. FPS':>12s}"
)

for row in overall_results:

    print(

        f"{row['experiment']:18s}"

        f"{row['preprocess_ms']:13.2f}"

        f"{row['inference_ms']:13.2f}"

        f"{row['postprocess_ms']:13.2f}"

        f"{row['detection_ms']:12.2f}"

        f"{row['estimated_processing_fps']:12.2f}"
    )


# ==========================================
# FINAL PER-CLASS COMPARISON
# ==========================================

print("\n" + "=" * 80)
print("PER-CLASS mAP50-95 COMPARISON")
print("=" * 80)

print(

    f"{'Class':15s}"

    f"{'D0':>12s}"

    f"{'D1':>12s}"

    f"{'D2':>12s}"

    f"{'D3':>12s}"
)

for class_name in class_names:

    values = [

        lookup[
            (experiment, class_name)
        ]["mAP50_95"] * 100

        for experiment in DATASETS
    ]

    print(

        f"{class_name:15s}"

        + "".join(
            f"{value:11.2f}%"
            for value in values
        )
    )


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nSaved reports:")

print(summary_path)
print(class_path)

print("\nSaved graphs:")

print(OUTPUT / "01_robustness_comparison.png")
print(OUTPUT / "02_localization_accuracy.png")
print(OUTPUT / "03_per_class_robustness.png")

print("\nIMPORTANT LIMITATIONS:")

print(
    "D3 has three fewer visible annotations "
    "than the original dataset."
)

print(
    "All results are validation-set results "
    "under synthetic distortions."
)

print(
    "F1 is calculated from mean precision "
    "and mean recall."
)

print(
    "Estimated FPS is not measured "
    "live-camera throughput."
)

print("\nGEOMETRIC ROBUSTNESS EVALUATION COMPLETE")
