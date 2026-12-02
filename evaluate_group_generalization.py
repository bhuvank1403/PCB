
from pathlib import Path
from collections import Counter
import csv
import shutil

import cv2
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

SOURCE_IMAGES = BASE / "pcb_yolo/images/test"
SOURCE_LABELS = BASE / "pcb_yolo/labels/test"

AUDIT = BASE / "dataset_integrity_audit"

DATASET_ROOT = BASE / "pcb_group_evaluation_yolo"

OUTPUT = BASE / "group_generalization_results"

DATASET_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 960
BATCH_SIZE = 4

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole"
}

CONFIGS = {

    "G1_seen": {

        "manifest":
            AUDIT / "seen_test_images.csv",

        "expected_images": 168
    },

    "G2_unseen": {

        "manifest":
            AUDIT / "unseen_test_images.csv",

        "expected_images": 332
    }
}


# ==========================================
# VERIFY REQUIRED FILES
# ==========================================

for path in [
    MODEL_PATH,
    SOURCE_IMAGES,
    SOURCE_LABELS
]:

    if not path.exists():
        raise FileNotFoundError(path)


# ==========================================
# CSV UTILITY
# ==========================================

def save_csv(path, rows):

    if not rows:
        raise RuntimeError(
            f"No rows available: {path}"
        )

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


# ==========================================
# PREPARE TEST SUBSETS
# ==========================================

def prepare_subset(name, config):

    print("\n" + "=" * 70)
    print("PREPARING DATASET:", name)
    print("=" * 70)

    manifest = config["manifest"]

    if not manifest.exists():
        raise FileNotFoundError(manifest)

    with manifest.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        records = list(
            csv.DictReader(file)
        )

    if len(records) != config["expected_images"]:

        raise RuntimeError(

            f"{name}: Expected "
            f"{config['expected_images']} images, "
            f"found {len(records)}"

        )

    root = DATASET_ROOT / name

    image_dir = root / "images/test"
    label_dir = root / "labels/test"

    image_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    label_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    sample_stems = set()
    class_counts = Counter()
    group_counts = Counter()

    total_boxes = 0

    for row in records:

        image_name = row["image"]

        if row["split"] != "test":

            raise RuntimeError(
                "Non-test sample in manifest"
            )

        source_image = (
            SOURCE_IMAGES / image_name
        )

        stem = source_image.stem

        source_label = (
            SOURCE_LABELS / f"{stem}.txt"
        )

        if stem in sample_stems:

            raise RuntimeError(
                f"Duplicate sample: {stem}"
            )

        sample_stems.add(stem)

        for path in [
            source_image,
            source_label
        ]:

            if not path.exists():
                raise FileNotFoundError(path)

        image = cv2.imread(
            str(source_image)
        )

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {image_name}"
            )

        if image.shape[:2] != (640, 640):

            raise RuntimeError(
                f"Unexpected image dimensions: "
                f"{image_name}"
            )

        # Verify annotations.

        lines = source_label.read_text(
            encoding="utf-8"
        ).splitlines()

        for line in lines:

            if not line.strip():
                continue

            values = list(
                map(float, line.split())
            )

            if len(values) != 5:

                raise ValueError(
                    f"Invalid label: {source_label}"
                )

            cls, xc, yc, bw, bh = values

            if (
                not np.isfinite(values).all()
                or cls != int(cls)
                or int(cls) not in CLASS_NAMES
                or not 0 <= xc <= 1
                or not 0 <= yc <= 1
                or not 0 < bw <= 1
                or not 0 < bh <= 1
            ):

                raise ValueError(
                    f"Invalid annotation: "
                    f"{source_label}"
                )

            class_counts[int(cls)] += 1
            total_boxes += 1

        group = stem.split("_")[0]

        if group != row["group"]:

            raise RuntimeError(
                f"Group mismatch: {stem}"
            )

        group_counts[group] += 1

        # Copy original images and labels.
        # No resizing or transformation.

        shutil.copy2(

            source_image,

            image_dir / source_image.name

        )

        shutil.copy2(

            source_label,

            label_dir / source_label.name

        )

    # Verify output sample identities.

    output_images = {

        p.stem for p in image_dir.iterdir()

        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp"]
    }

    output_labels = {

        p.stem for p in label_dir.glob("*.txt")

    }

    if not (
        output_images
        == output_labels
        == sample_stems
    ):

        raise RuntimeError(
            f"Output dataset mismatch: {name}"
        )

    # Evaluation-only YAML.
    # Do not train using this file.

    yaml_path = root / "data.yaml"

    yaml_content = (

        f"path: {root.as_posix()}\n"

        "train: images/test\n"

        "val: images/test\n"

        "test: images/test\n"

        "nc: 6\n"

        "names:\n"
    )

    for cls, class_name in CLASS_NAMES.items():

        yaml_content += (
            f"  {cls}: {class_name}\n"
        )

    yaml_path.write_text(

        yaml_content,

        encoding="utf-8"

    )

    print("Images:", len(records))
    print("PCB groups:", len(group_counts))
    print("Total annotations:", total_boxes)

    print("\nGROUP DISTRIBUTION")

    for group, count in sorted(
        group_counts.items()
    ):

        print(f"{group}: {count}")

    print("\nDEFECT CLASS DISTRIBUTION")

    for cls, class_name in CLASS_NAMES.items():

        print(
            f"{class_name:12s}: "
            f"{class_counts[cls]}"
        )

    class_rows = [

        {

            "subset": name,

            "class": class_name,

            "instances": class_counts[cls]
        }

        for cls, class_name in CLASS_NAMES.items()

    ]

    group_rows = [

        {

            "subset": name,

            "group": group,

            "images": count

        }

        for group, count in sorted(
            group_counts.items()
        )

    ]

    return {

        "yaml": yaml_path,

        "images": len(records),

        "annotations": total_boxes,

        "groups": set(group_counts),

        "stems": sample_stems,

        "class_counts": class_counts,

        "class_rows": class_rows,

        "group_rows": group_rows
    }


# ==========================================
# PREPARE BOTH SUBSETS
# ==========================================

print("=" * 70)
print("PCB GROUP GENERALIZATION EXPERIMENT")
print("=" * 70)

print("Model:", MODEL_PATH)
print("Device:", DEVICE)
print("CUDA:", torch.cuda.is_available())
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)

datasets = {}

for name, config in CONFIGS.items():

    datasets[name] = prepare_subset(
        name, config
    )

seen = datasets["G1_seen"]
unseen = datasets["G2_unseen"]

if seen["stems"] & unseen["stems"]:

    raise RuntimeError(
        "Seen and unseen subsets overlap."
    )

if seen["groups"] & unseen["groups"]:

    raise RuntimeError(
        "PCB group overlap between subsets."
    )

original_test_stems = {

    p.stem

    for p in SOURCE_IMAGES.iterdir()

    if p.suffix.lower() in
    [".jpg", ".jpeg", ".png", ".bmp"]
}

if (
    seen["stems"] | unseen["stems"]
) != original_test_stems:

    raise RuntimeError(
        "Subsets do not cover the original test set."
    )

# Verify against development groups.

development_groups = set()

for split in ["train", "val"]:

    directory = (
        BASE / "pcb_yolo/images" / split
    )

    development_groups.update(

        p.stem.split("_")[0]

        for p in directory.iterdir()

        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp"]
    )

if unseen["groups"] & development_groups:

    raise RuntimeError(
        "Unseen groups occur in development data."
    )

if not seen["groups"] <= development_groups:

    raise RuntimeError(
        "Unexpected group in seen subset."
    )

print("\nSUBSET VERIFICATION PASSED")

print("Total images:",
      seen["images"] + unseen["images"])

print("Total annotations:",
      seen["annotations"] + unseen["annotations"])

print("Shared groups: 0")
print("Shared sample IDs: 0")


# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluate(name, dataset):

    print("\n" + "=" * 70)
    print("EVALUATING:", name)
    print("=" * 70)

    model = YOLO(str(MODEL_PATH))

    if torch.cuda.is_available():

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    metrics = model.val(

        data=str(dataset["yaml"]),

        split="test",

        imgsz=IMAGE_SIZE,

        batch=BATCH_SIZE,

        conf=0.001,

        iou=0.7,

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

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    f1 = (

        2 * precision * recall

        / max(precision + recall, 1e-12)

    )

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

        "images": dataset["images"],

        "groups": len(dataset["groups"]),

        "annotations": dataset["annotations"],

        "precision": precision,

        "recall": recall,

        "f1_from_mean_precision_recall": f1,

        "mAP50": float(metrics.box.map50),

        "mAP50_95": float(metrics.box.map),

        "preprocess_ms": preprocess_ms,

        "inference_ms": inference_ms,

        "postprocess_ms": postprocess_ms,

        "detection_ms": detection_ms,

        "estimated_fps":

            1000 / max(detection_ms, 1e-12)
    }

    class_rows = []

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

            "instances":
                dataset["class_counts"][cls],

            "precision": float(p),

            "recall": float(r),

            "mAP50": float(ap50),

            "mAP50_95": float(ap)
        }

        class_rows.append(row)

        print(

            f"{model.names[cls]:12s} | "

            f"N={row['instances']:4d} | "

            f"P={p:.4f} | "

            f"R={r:.4f} | "

            f"mAP50={ap50:.4f} | "

            f"mAP50-95={ap:.4f}"
        )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, class_rows


# ==========================================
# RUN EVALUATION
# ==========================================

results = []
all_class_rows = []

for name, dataset in datasets.items():

    result, class_rows = evaluate(

        name, dataset

    )

    results.append(result)

    all_class_rows.extend(class_rows)


# ==========================================
# SAVE REPORTS
# ==========================================

save_csv(

    OUTPUT / "generalization_summary.csv",

    results
)

save_csv(

    OUTPUT / "generalization_per_class.csv",

    all_class_rows
)

save_csv(

    OUTPUT / "class_distribution.csv",

    seen["class_rows"]
    + unseen["class_rows"]
)

save_csv(

    OUTPUT / "group_distribution.csv",

    seen["group_rows"]
    + unseen["group_rows"]
)


# ==========================================
# PRINT OVERALL COMPARISON
# ==========================================

a, b = results

print("\n" + "=" * 85)
print("FINAL GROUP GENERALIZATION RESULTS")
print("=" * 85)

print(

    f"{'Metric':25s}"

    f"{'Seen groups':>16s}"

    f"{'Unseen groups':>18s}"

    f"{'Difference':>16s}"
)

print("-" * 85)

accuracy_metrics = {

    "Precision": "precision",

    "Recall": "recall",

    "F1 from mean P/R":
        "f1_from_mean_precision_recall",

    "mAP@50": "mAP50",

    "mAP@50-95": "mAP50_95"
}

for label, key in accuracy_metrics.items():

    x = a[key] * 100

    y = b[key] * 100

    print(

        f"{label:25s}"

        f"{x:15.2f}%"

        f"{y:17.2f}%"

        f"{y-x:13.2f} pp"
    )

print("-" * 85)

for label, key in {

    "Images": "images",

    "Annotations": "annotations",

    "PCB groups": "groups",

    "Detection latency (ms)": "detection_ms",

    "Estimated FPS": "estimated_fps"

}.items():

    print(

        f"{label:25s}"

        f"{a[key]:16.2f}"

        f"{b[key]:18.2f}"

        f"{b[key]-a[key]:16.2f}"
    )


# ==========================================
# PER-CLASS COMPARISON
# ==========================================

lookup = {

    (row["experiment"], row["class"]): row

    for row in all_class_rows
}

print("\n" + "=" * 85)
print("PER-CLASS GENERALIZATION COMPARISON")
print("=" * 85)

print(

    f"{'Class':14s}"

    f"{'Seen N':>9s}"

    f"{'Unseen N':>10s}"

    f"{'Seen AP':>13s}"

    f"{'Unseen AP':>13s}"

    f"{'Change':>13s}"
)

for class_name in CLASS_NAMES.values():

    x = lookup.get(
        ("G1_seen", class_name)
    )

    y = lookup.get(
        ("G2_unseen", class_name)
    )

    if x is None or y is None:

        print(
            f"{class_name}: "
            "Class unavailable in one subset"
        )

        continue

    ap_seen = x["mAP50_95"] * 100
    ap_unseen = y["mAP50_95"] * 100

    print(

        f"{class_name:14s}"

        f"{x['instances']:9d}"

        f"{y['instances']:10d}"

        f"{ap_seen:12.2f}%"

        f"{ap_unseen:12.2f}%"

        f"{ap_unseen-ap_seen:10.2f} pp"
    )


# ==========================================
# PLOT 1: OVERALL COMPARISON
# ==========================================

keys = list(
    accuracy_metrics.values()
)

labels = [

    "Precision",

    "Recall",

    "F1",

    "mAP50",

    "mAP50-95"
]

seen_values = [
    a[key] * 100 for key in keys
]

unseen_values = [
    b[key] * 100 for key in keys
]

positions = np.arange(len(keys))

plt.figure(figsize=(11, 6))

plt.bar(

    positions - 0.18,

    seen_values,

    width=0.36,

    label="Seen groups"
)

plt.bar(

    positions + 0.18,

    unseen_values,

    width=0.36,

    label="Unseen groups"
)

plt.xticks(positions, labels)
plt.ylabel("Performance (%)")

plt.title(
    "PCB Defect Detection: "
    "Seen vs Unseen Group Generalization"
)

plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(

    OUTPUT / "01_generalization_comparison.png",

    dpi=300
)

plt.close()


# ==========================================
# PLOT 2: CLASS-WISE COMPARISON
# ==========================================

names = [

    name for name in CLASS_NAMES.values()

    if ("G1_seen", name) in lookup

    and ("G2_unseen", name) in lookup
]

positions = np.arange(len(names))

seen_ap = [

    lookup[
        ("G1_seen", name)
    ]["mAP50_95"] * 100

    for name in names
]

unseen_ap = [

    lookup[
        ("G2_unseen", name)
    ]["mAP50_95"] * 100

    for name in names
]

plt.figure(figsize=(11, 6))

plt.bar(

    positions - 0.18,

    seen_ap,

    width=0.36,

    label="Seen groups"
)

plt.bar(

    positions + 0.18,

    unseen_ap,

    width=0.36,

    label="Unseen groups"
)

plt.xticks(positions, names)

plt.ylabel("mAP@50-95 (%)")

plt.title(
    "Class-wise PCB Group Generalization"
)

plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(

    OUTPUT / "02_per_class_generalization.png",

    dpi=300
)

plt.close()


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nSaved reports:")

print(OUTPUT / "generalization_summary.csv")
print(OUTPUT / "generalization_per_class.csv")
print(OUTPUT / "class_distribution.csv")
print(OUTPUT / "group_distribution.csv")

print("\nSaved graphs:")

print(OUTPUT / "01_generalization_comparison.png")
print(OUTPUT / "02_per_class_generalization.png")

print("\nIMPORTANT LIMITATIONS:")

print(
    "Seen and unseen groups have different "
    "sample sizes and class distributions."
)

print(
    "Group identities do not necessarily "
    "represent independent physical PCB designs."
)

print(
    "This is a retrospective analysis of "
    "the existing test set."
)

print(
    "The difference in mAP cannot be attributed "
    "exclusively to group familiarity."
)

print(
    "Estimated FPS is not measured "
    "live-camera throughput."
)

print("\nGROUP GENERALIZATION EVALUATION COMPLETE")
