
from pathlib import Path
import csv
import json
import shutil
import time

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

MODEL_PATH = (
    BASE / "runs/pcb_yolo11n_img960/weights/best.pt"
)

ORIGINAL_IMAGES = BASE / "pcb_yolo/images/val"
ORIGINAL_LABELS = BASE / "pcb_yolo/labels/val"

DISTORTED_ROOT = BASE / "pcb_distorted_yolo"

OUTPUT = BASE / "oracle_correction_results"
OUTPUT.mkdir(parents=True, exist_ok=True)

PREVIOUS_REPORT = (
    BASE / "distortion_evaluation"
    / "distortion_accuracy_summary.csv"
)

LEVELS = [
    "D1_mild",
    "D2_moderate",
    "D3_severe"
]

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


# ==========================================
# VERIFY REQUIRED FILES
# ==========================================

for path in [
    MODEL_PATH,
    PREVIOUS_REPORT,
    ORIGINAL_IMAGES,
    ORIGINAL_LABELS
]:

    if not path.exists():
        raise FileNotFoundError(path)


original_images = sorted([
    p for p in ORIGINAL_IMAGES.iterdir()
    if p.suffix.lower() in
    [".jpg", ".jpeg", ".png", ".bmp"]
])

if len(original_images) != 200:
    raise RuntimeError(
        "Expected 200 original validation images."
    )

original_stems = {
    p.stem for p in original_images
}

if len(original_stems) != 200:
    raise RuntimeError("Duplicate source image stems.")


annotation_count = 0

for path in original_images:

    label_path = (
        ORIGINAL_LABELS / f"{path.stem}.txt"
    )

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    annotation_count += sum(
        bool(line.strip())
        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines()
    )

if annotation_count != 1388:
    raise RuntimeError(
        f"Expected 1388 annotations, "
        f"found {annotation_count}"
    )


# ==========================================
# LOAD PREVIOUS EXPERIMENT RESULTS
# ==========================================

with PREVIOUS_REPORT.open(
    "r", newline="", encoding="utf-8"
) as file:

    previous = {
        row["experiment"]: row
        for row in csv.DictReader(file)
    }

for name in ["D0_original"] + LEVELS:

    if name not in previous:
        raise RuntimeError(
            f"Missing previous result: {name}"
        )


# ==========================================
# IMAGE SIMILARITY
# ==========================================

def correlation(a, b, mask):

    a = a[mask].astype(np.float64)
    b = b[mask].astype(np.float64)

    if a.size < 100:
        return 0.0

    a -= a.mean()
    b -= b.mean()

    denom = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denom < 1e-12:
        return 0.0

    return float(np.sum(a * b) / denom)


# ==========================================
# GENERATE CORRECTED DATASET
# ==========================================

def generate_corrected_dataset(level):

    print("\n" + "=" * 65)
    print("GENERATING ORACLE CORRECTION:", level)
    print("=" * 65)

    source = DISTORTED_ROOT / level

    root = OUTPUT / level

    image_dir = root / "images/val"
    label_dir = root / "labels/val"
    preview_dir = root / "previews"

    for directory in [
        image_dir,
        label_dir,
        preview_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    report = []

    for index, original_path in enumerate(
        original_images, 1
    ):

        stem = original_path.stem

        distorted_path = (
            source / "images/val"
            / f"{stem}.png"
        )

        matrix_path = (
            source / "matrices"
            / f"{stem}.json"
        )

        label_path = (
            ORIGINAL_LABELS
            / f"{stem}.txt"
        )

        for path in [
            distorted_path,
            matrix_path,
            label_path
        ]:

            if not path.exists():
                raise FileNotFoundError(path)

        original = cv2.imread(
            str(original_path)
        )

        distorted = cv2.imread(
            str(distorted_path)
        )

        if original is None or distorted is None:
            raise ValueError(
                f"Image loading failed: {stem}"
            )

        height, width = original.shape[:2]

        if distorted.shape != original.shape:
            raise ValueError(
                f"Image shape mismatch: {stem}"
            )

        metadata = json.loads(
            matrix_path.read_text(
                encoding="utf-8"
            )
        )

        if metadata["image"] != original_path.name:
            raise ValueError(
                f"Matrix metadata mismatch: {stem}"
            )

        forward = np.asarray(
            metadata["original_to_distorted"],
            dtype=np.float64
        )

        inverse = np.asarray(
            metadata["distorted_to_original"],
            dtype=np.float64
        )

        if (
            forward.shape != (2, 3)
            or inverse.shape != (2, 3)
            or not np.isfinite(forward).all()
            or not np.isfinite(inverse).all()
        ):
            raise ValueError(
                f"Invalid transformation: {stem}"
            )

        # Verify forward and inverse matrices.

        forward_h = np.vstack([
            forward, [0, 0, 1]
        ])

        inverse_h = np.vstack([
            inverse, [0, 0, 1]
        ])

        matrix_error = float(
            np.max(
                np.abs(
                    inverse_h @ forward_h
                    - np.eye(3)
                )
            )
        )

        if matrix_error > 1e-6:
            raise ValueError(
                f"Invalid inverse matrix: {stem}"
            )

        # ==================================
        # APPLY KNOWN INVERSE TRANSFORMATION
        # ==================================

        start = time.perf_counter()

        corrected = cv2.warpAffine(
            distorted,
            inverse,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        correction_ms = (
            time.perf_counter() - start
        ) * 1000

        # ==================================
        # CALCULATE RETAINED IMAGE COVERAGE
        # ==================================

        original_mask = np.ones(
            (height, width),
            dtype=np.float32
        )

        distorted_mask = cv2.warpAffine(
            original_mask,
            forward,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        restored_mask = cv2.warpAffine(
            distorted_mask,
            inverse,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        valid = restored_mask >= 0.999

        retained_coverage = float(
            valid.mean()
        )

        original_gray = cv2.cvtColor(
            original,
            cv2.COLOR_BGR2GRAY
        )

        corrected_gray = cv2.cvtColor(
            corrected,
            cv2.COLOR_BGR2GRAY
        )

        corrected_correlation = correlation(
            original_gray,
            corrected_gray,
            valid
        )

        # ==================================
        # SAVE CORRECTED IMAGE
        # ==================================

        image_path = image_dir / f"{stem}.png"

        if not cv2.imwrite(
            str(image_path),
            corrected
        ):
            raise IOError(image_path)

        # Keep all original annotations.
        #
        # This evaluates restored images in
        # the original coordinate system.
        #
        # Cropped defects remain part of the
        # evaluation rather than being removed.

        shutil.copy2(
            label_path,
            label_dir / label_path.name
        )

        # Generate visual previews.

        if index <= 10:

            preview = np.hstack([
                original,
                distorted,
                corrected
            ])

            cv2.imwrite(
                str(
                    preview_dir / f"{stem}.jpg"
                ),
                preview
            )

        report.append({

            "image": original_path.name,

            "correction_ms": correction_ms,

            "retained_coverage":
                retained_coverage,

            "corrected_correlation":
                corrected_correlation,

            "inverse_matrix_error":
                matrix_error

        })

        if index % 20 == 0:
            print(
                f"Processed {index}/200"
            )

    # Verify generated dataset.

    generated_stems = {
        p.stem
        for p in image_dir.glob("*.png")
    }

    generated_labels = {
        p.stem
        for p in label_dir.glob("*.txt")
    }

    if (
        generated_stems != original_stems
        or generated_labels != original_stems
    ):
        raise RuntimeError(
            "Generated dataset mismatch."
        )

    # Save correction report.

    report_path = root / "correction_report.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(report[0].keys())
        )

        writer.writeheader()
        writer.writerows(report)

    # Validation-only YAML.

    yaml_path = root / "data.yaml"

    yaml_text = (
        f"path: {root.as_posix()}\n"
        "train: images/val\n"
        "val: images/val\n"
        "nc: 6\n"
        "names:\n"
    )

    for cls, name in CLASS_NAMES.items():

        yaml_text += f"  {cls}: {name}\n"

    yaml_path.write_text(
        yaml_text,
        encoding="utf-8"
    )

    mean_correction = float(
        np.mean([
            r["correction_ms"]
            for r in report
        ])
    )

    mean_coverage = float(
        np.mean([
            r["retained_coverage"]
            for r in report
        ])
    )

    mean_correlation = float(
        np.mean([
            r["corrected_correlation"]
            for r in report
        ])
    )

    print("\nCORRECTION SUMMARY")

    print("Corrected images:", len(report))

    print("Original annotations retained:",
          annotation_count)

    print(
        f"Mean restored coverage: "
        f"{mean_coverage * 100:.2f}%"
    )

    print(
        f"Mean valid-region correlation: "
        f"{mean_correlation:.6f}"
    )

    print(
        f"Mean inverse warp latency: "
        f"{mean_correction:.2f} ms"
    )

    return (
        yaml_path,
        mean_correction,
        mean_coverage,
        mean_correlation
    )


# ==========================================
# EVALUATE CORRECTED DATASET
# ==========================================

def evaluate_corrected(
    level,
    dataset_yaml,
    correction_ms,
    coverage,
    similarity
):

    print("\n" + "=" * 65)
    print("EVALUATING ORACLE CORRECTION:", level)
    print("=" * 65)

    model = YOLO(str(MODEL_PATH))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = model.val(

        data=str(dataset_yaml),
        split="val",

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

        project=str(
            OUTPUT / "evaluation"
        ),

        name=level,
        exist_ok=True,
        verbose=True
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    map50 = float(metrics.box.map50)
    map95 = float(metrics.box.map)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    detection_ms = sum(
        float(metrics.speed[key])
        for key in [
            "preprocess",
            "inference",
            "postprocess"
        ]
    )

    combined_ms = (
        detection_ms + correction_ms
    )

    original_map = float(
        previous["D0_original"]["mAP50_95"]
    )

    distorted_map = float(
        previous[level]["mAP50_95"]
    )

    result = {

        "level": level,

        "images": 200,

        "annotations": 1388,

        "precision": precision,

        "recall": recall,

        "f1_from_mean_precision_recall": f1,

        "mAP50": map50,

        "mAP50_95": map95,

        "original_mAP50_95":
            original_map,

        "distorted_mAP50_95":
            distorted_map,

        "change_vs_distorted_pp":
            (map95 - distorted_map) * 100,

        "change_vs_original_pp":
            (map95 - original_map) * 100,

        "restored_coverage": coverage,

        "valid_region_correlation": similarity,

        "inverse_warp_ms": correction_ms,

        "detection_ms": detection_ms,

        "estimated_combined_ms":
            combined_ms,

        "estimated_fps":
            1000 / max(combined_ms, 1e-12)
    }

    class_rows = []

    for index, cls in enumerate(
        metrics.box.ap_class_index
    ):

        cls = int(cls)

        p, r, ap50, ap = (
            metrics.box.class_result(index)
        )

        class_rows.append({

            "level": level,

            "class": model.names[cls],

            "precision": float(p),

            "recall": float(r),

            "mAP50": float(ap50),

            "mAP50_95": float(ap)

        })

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, class_rows


# ==========================================
# RUN ALL EXPERIMENTS
# ==========================================

print("=" * 70)
print("ORACLE GEOMETRIC CORRECTION EXPERIMENT")
print("=" * 70)

print("Device:", DEVICE)
print("Original images:", len(original_images))
print("Original annotations:", annotation_count)

results = []
per_class = []

for level in LEVELS:

    (
        dataset_yaml,
        correction_ms,
        coverage,
        similarity

    ) = generate_corrected_dataset(level)

    result, class_rows = evaluate_corrected(

        level,

        dataset_yaml,

        correction_ms,

        coverage,

        similarity
    )

    results.append(result)
    per_class.extend(class_rows)


# ==========================================
# SAVE CSV REPORTS
# ==========================================

def save_csv(path, rows):

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    OUTPUT / "oracle_comparison.csv",
    results
)

save_csv(
    OUTPUT / "oracle_per_class.csv",
    per_class
)


# ==========================================
# GENERATE COMPARATIVE GRAPH
# ==========================================

x = np.arange(len(LEVELS))

original_values = [
    r["original_mAP50_95"] * 100
    for r in results
]

distorted_values = [
    r["distorted_mAP50_95"] * 100
    for r in results
]

corrected_values = [
    r["mAP50_95"] * 100
    for r in results
]

plt.figure(figsize=(10, 6))

plt.bar(
    x - 0.25,
    original_values,
    width=0.25,
    label="Original"
)

plt.bar(
    x,
    distorted_values,
    width=0.25,
    label="Distorted"
)

plt.bar(
    x + 0.25,
    corrected_values,
    width=0.25,
    label="Oracle corrected"
)

plt.xticks(x, ["Mild", "Moderate", "Severe"])

plt.ylabel("mAP@50-95 (%)")

plt.title(
    "PCB Defect Detection: "
    "Oracle Geometric Correction"
)

plt.ylim(0, 100)

plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "oracle_accuracy_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# FINAL ACCURACY COMPARISON
# ==========================================

print("\n" + "=" * 95)
print("FINAL ORACLE CORRECTION RESULTS")
print("=" * 95)

print(

    f"{'Level':18s}"

    f"{'Original':>12s}"

    f"{'Distorted':>12s}"

    f"{'Corrected':>12s}"

    f"{'Change':>12s}"
)

print("-" * 70)

for row in results:

    print(

        f"{row['level']:18s}"

        f"{row['original_mAP50_95']*100:11.2f}%"

        f"{row['distorted_mAP50_95']*100:11.2f}%"

        f"{row['mAP50_95']*100:11.2f}%"

        f"{row['change_vs_distorted_pp']:9.2f} pp"
    )


# ==========================================
# CORRECTION LATENCY COMPARISON
# ==========================================

print("\n" + "=" * 85)
print("ORACLE CORRECTION LATENCY")
print("=" * 85)

print(

    f"{'Level':18s}"

    f"{'Warp ms':>12s}"

    f"{'YOLO ms':>12s}"

    f"{'Total ms':>12s}"

    f"{'Est. FPS':>12s}"
)

for row in results:

    print(

        f"{row['level']:18s}"

        f"{row['inverse_warp_ms']:12.2f}"

        f"{row['detection_ms']:12.2f}"

        f"{row['estimated_combined_ms']:12.2f}"

        f"{row['estimated_fps']:12.2f}"
    )


# ==========================================
# CORRECTED ACCURACY METRICS
# ==========================================

print("\nCORRECTED DETECTION PERFORMANCE")

for row in results:

    print(

        f"{row['level']:18s} | "

        f"P={row['precision']*100:.2f}% | "

        f"R={row['recall']*100:.2f}% | "

        f"mAP50={row['mAP50']*100:.2f}% | "

        f"mAP50-95={row['mAP50_95']*100:.2f}%"
    )


print("\nIMPORTANT LIMITATIONS:")

print(
    "Oracle correction uses known synthetic "
    "transformation matrices."
)

print(
    "Warp latency excludes real-world "
    "transformation estimation."
)

print(
    "Corrected datasets retain all original "
    "1388 annotations, including cropped defects."
)

print(
    "Direct distorted results use transformed "
    "annotations, so the comparison is descriptive."
)

print(
    "Estimated FPS is not live-camera throughput."
)

print("\nOutput folder:", OUTPUT)

print("\nORACLE CORRECTION EXPERIMENT COMPLETE")
