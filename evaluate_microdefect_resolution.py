
from pathlib import Path
from collections import Counter
import csv
import math

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

DATASET_ROOT = BASE / "pcb_group_disjoint_yolo"

DATASET = DATASET_ROOT / "data.yaml"

MODEL_PATH = (
    BASE
    / "runs/pcb_M2_group_baseline_img960"
    / "weights/best.pt"
)

OUTPUT = BASE / "microdefect_resolution_results"

RESOLUTIONS = [320, 480, 640, 800, 960]

CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole"
}

EXPECTED_IMAGES = {
    "train": 800,
    "val": 200
}

EXPECTED_BOXES = {
    "train": 5688,
    "val": 1185
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

BATCH_SIZE = 4
SEED = 42


# ==========================================
# CSV UTILITY
# ==========================================

def save_csv(path, rows):

    if not rows:
        raise RuntimeError(f"No rows: {path}")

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
# VERIFY ENVIRONMENT
# ==========================================

def verify_environment():

    for path in [DATASET, MODEL_PATH]:

        if not path.exists():
            raise FileNotFoundError(path)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable."
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("PCB MICRO-DEFECT RESOLUTION AUDIT")
    print("=" * 75)

    print("Model:", MODEL_PATH)
    print("Dataset:", DATASET)

    print("PyTorch:", torch.__version__)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Resolutions:", RESOLUTIONS)

    print("Batch size:", BATCH_SIZE)


# ==========================================
# DEFECT SIZE AUDIT
# ==========================================

def audit_defect_sizes():

    print("\n" + "=" * 75)
    print("DEFECT SIZE DISTRIBUTION AUDIT")
    print("=" * 75)

    records = []

    groups = {}

    for split in ["train", "val"]:

        image_dir = (
            DATASET_ROOT / "images" / split
        )

        label_dir = (
            DATASET_ROOT / "labels" / split
        )

        images = sorted([

            p for p in image_dir.iterdir()

            if p.suffix.lower() in EXTENSIONS
        ])

        if len(images) != EXPECTED_IMAGES[split]:

            raise RuntimeError(
                f"Unexpected image count: {split}"
            )

        groups[split] = {

            p.stem.split("_")[0]

            for p in images
        }

        class_counts = Counter()

        for index, path in enumerate(images, 1):

            image = cv2.imread(str(path))

            if image is None:

                raise RuntimeError(
                    f"Unreadable image: {path}"
                )

            h, w = image.shape[:2]

            label = (
                label_dir / f"{path.stem}.txt"
            )

            if not label.exists():
                raise FileNotFoundError(label)

            lines = label.read_text(
                encoding="utf-8"
            ).splitlines()

            for box_index, line in enumerate(lines):

                if not line.strip():
                    continue

                values = list(
                    map(float, line.split())
                )

                if len(values) != 5:

                    raise RuntimeError(
                        f"Invalid label: {label}"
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

                    raise RuntimeError(
                        f"Invalid annotation: {label}"
                    )

                cls = int(cls)

                width_px = bw * w
                height_px = bh * h

                area_px = width_px * height_px

                row = {
                    "split": split,
                    "image": path.name,
                    "box_index": box_index,
                    "class": CLASS_NAMES[cls],
                    "image_width": w,
                    "image_height": h,
                    "width_px": width_px,
                    "height_px": height_px,
                    "area_px2": area_px,
                    "min_side_px": min(
                        width_px,
                        height_px
                    ),
                    "aspect_ratio": (
                        max(width_px, height_px)
                        / min(width_px, height_px)
                    )
                }

                # Estimate defect dimensions after
                # aspect-ratio-preserving resizing.

                for size in RESOLUTIONS:

                    resize_gain = min(
                        size / w,
                        size / h
                    )

                    row[f"width_at_{size}"] = (
                        width_px * resize_gain
                    )

                    row[f"height_at_{size}"] = (
                        height_px * resize_gain
                    )

                    row[f"min_side_at_{size}"] = (

                        min(width_px, height_px)

                        * resize_gain
                    )

                records.append(row)

                class_counts[cls] += 1

            if index % 100 == 0:

                print(
                    f"{split}: "
                    f"{index}/{len(images)} images"
                )

        total = sum(class_counts.values())

        if total != EXPECTED_BOXES[split]:

            raise RuntimeError(

                f"{split}: Expected "
                f"{EXPECTED_BOXES[split]} annotations, "
                f"found {total}"
            )

        print(f"\n{split.upper()} SUMMARY")

        print("Images:", len(images))
        print("Annotations:", total)

        for cls, name in CLASS_NAMES.items():

            print(
                f"{name:12s}: {class_counts[cls]}"
            )

    if groups["train"] & groups["val"]:

        raise RuntimeError(
            "Training-validation group overlap."
        )

    save_csv(
        OUTPUT / "defect_dimensions.csv",
        records
    )

    return records


# ==========================================
# CLASS-WISE DEFECT STATISTICS
# ==========================================

def summarize_sizes(records):

    summary = []

    print("\n" + "=" * 95)
    print("VALIDATION DEFECT SIZE STATISTICS")
    print("=" * 95)

    print(

        f"{'Class':14s}"

        f"{'Instances':>11s}"

        f"{'Median W':>12s}"

        f"{'Median H':>12s}"

        f"{'Median area':>15s}"

        f"{'P10 min side':>15s}"
    )

    for split in ["train", "val"]:

        for name in CLASS_NAMES.values():

            subset = [

                row for row in records

                if row["split"] == split

                and row["class"] == name
            ]

            widths = np.array([

                r["width_px"] for r in subset
            ])

            heights = np.array([

                r["height_px"] for r in subset
            ])

            areas = np.array([

                r["area_px2"] for r in subset
            ])

            min_sides = np.array([

                r["min_side_px"] for r in subset
            ])

            result = {
                "split": split,
                "class": name,
                "instances": len(subset),
                "median_width_px":
                    float(np.median(widths)),
                "median_height_px":
                    float(np.median(heights)),
                "median_area_px2":
                    float(np.median(areas)),
                "median_min_side_px":
                    float(np.median(min_sides)),
                "p10_min_side_px":
                    float(np.percentile(min_sides, 10)),
                "p90_min_side_px":
                    float(np.percentile(min_sides, 90)),
                "median_aspect_ratio":
                    float(np.median([
                        r["aspect_ratio"]
                        for r in subset
                    ]))
            }

            # Diagnostic size thresholds, not
            # hard detector capability limits.

            for size in RESOLUTIONS:

                scaled_sides = np.array([

                    r[f"min_side_at_{size}"]

                    for r in subset
                ])

                result[f"median_min_side_at_{size}"] = (

                    float(np.median(scaled_sides))
                )

                result[f"below_4px_at_{size}_pct"] = (

                    float(
                        np.mean(scaled_sides < 4)
                        * 100
                    )
                )

                result[f"below_8px_at_{size}_pct"] = (

                    float(
                        np.mean(scaled_sides < 8)
                        * 100
                    )
                )

            summary.append(result)

            if split == "val":

                print(

                    f"{name:14s}"

                    f"{len(subset):11d}"

                    f"{np.median(widths):12.2f}"

                    f"{np.median(heights):12.2f}"

                    f"{np.median(areas):15.2f}"

                    f"{np.percentile(min_sides, 10):15.2f}"
                )

    save_csv(

        OUTPUT / "defect_size_summary.csv",

        summary
    )

    return summary


# ==========================================
# INFERENCE RESOLUTION EVALUATION
# ==========================================

def evaluate_resolution(size):

    print("\n" + "=" * 75)

    print(
        f"EVALUATING M2 AT {size} x {size}"
    )

    print("=" * 75)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    model = YOLO(str(MODEL_PATH))

    if model.names != CLASS_NAMES:

        raise RuntimeError(
            f"Unexpected class mapping: {model.names}"
        )

    metrics = model.val(

        data=str(DATASET),

        split="val",

        imgsz=size,

        batch=BATCH_SIZE,

        conf=0.001,

        iou=0.7,

        device=0,

        workers=0,

        rect=False,

        half=False,

        augment=False,

        max_det=300,

        seed=SEED,

        plots=True,

        project=str(OUTPUT),

        name=f"M2_img{size}",

        exist_ok=True,

        verbose=True
    )

    torch.cuda.synchronize()

    precision = float(metrics.box.mp)

    recall = float(metrics.box.mr)

    f1 = (

        2 * precision * recall

        / max(precision + recall, 1e-12)
    )

    preprocess = float(
        metrics.speed["preprocess"]
    )

    inference = float(
        metrics.speed["inference"]
    )

    postprocess = float(
        metrics.speed["postprocess"]
    )

    total_ms = (
        preprocess + inference + postprocess
    )

    summary = {
        "resolution": size,
        "images": EXPECTED_IMAGES["val"],
        "annotations": EXPECTED_BOXES["val"],
        "input_pixels": size * size,
        "relative_input_pixels_pct":
            size * size / (960 * 960) * 100,
        "precision": precision,
        "recall": recall,
        "f1_from_mean_precision_recall": f1,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "preprocess_ms": preprocess,
        "inference_ms": inference,
        "postprocess_ms": postprocess,
        "detection_ms": total_ms,
        "estimated_fps":
            1000 / max(total_ms, 1e-12)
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
            "resolution": size,
            "class": CLASS_NAMES[cls],
            "precision": float(p),
            "recall": float(r),
            "mAP50": float(ap50),
            "mAP50_95": float(ap)
        })

    del metrics
    del model

    torch.cuda.empty_cache()

    return summary, class_rows


# ==========================================
# FINAL RESOLUTION COMPARISON
# ==========================================

def print_results(results, class_rows):

    reference = next(

        row for row in results

        if row["resolution"] == 960
    )

    print("\n" + "=" * 100)

    print("FINAL INFERENCE RESOLUTION COMPARISON")

    print("=" * 100)

    print(

        f"{'Size':8s}"

        f"{'Precision':>12s}"

        f"{'Recall':>12s}"

        f"{'mAP50':>12s}"

        f"{'mAP50-95':>12s}"

        f"{'Latency':>12s}"

        f"{'Est. FPS':>12s}"

        f"{'AP drop':>12s}"
    )

    for row in results:

        drop = (

            reference["mAP50_95"]

            - row["mAP50_95"]

        ) * 100

        row["mAP_drop_vs_960_pp"] = drop

        row["relative_detection_speedup"] = (

            reference["detection_ms"]

            / max(row["detection_ms"], 1e-12)
        )

        print(

            f"{row['resolution']:8d}"

            f"{row['precision']*100:11.2f}%"

            f"{row['recall']*100:11.2f}%"

            f"{row['mAP50']*100:11.2f}%"

            f"{row['mAP50_95']*100:11.2f}%"

            f"{row['detection_ms']:9.2f} ms"

            f"{row['estimated_fps']:12.2f}"

            f"{drop:9.2f} pp"
        )

    print("\n" + "=" * 85)

    print("CLASS-WISE LOCALIZATION ACCURACY")

    print("=" * 85)

    lookup = {

        (row["resolution"], row["class"]): row

        for row in class_rows
    }

    header = f"{'Class':15s}"

    for size in RESOLUTIONS:

        header += f"{size:>12d}"

    print(header)

    for name in CLASS_NAMES.values():

        line = f"{name:15s}"

        for size in RESOLUTIONS:

            row = lookup.get((size, name))

            if row is None:

                line += f"{'N/A':>12s}"

            else:

                line += (

                    f"{row['mAP50_95']*100:11.2f}%"
                )

        print(line)

    save_csv(

        OUTPUT / "resolution_summary.csv",

        results
    )

    save_csv(

        OUTPUT / "resolution_per_class.csv",

        class_rows
    )


# ==========================================
# GENERATE GRAPHS
# ==========================================

def generate_plots(
    results,
    class_rows,
    size_summary
):

    sizes = [
        row["resolution"] for row in results
    ]

    # Plot 1: Accuracy versus resolution.

    plt.figure(figsize=(10, 6))

    for key, label in [

        ("mAP50", "mAP@50"),

        ("mAP50_95", "mAP@50-95"),

        ("recall", "Recall")
    ]:

        plt.plot(

            sizes,

            [r[key] * 100 for r in results],

            marker="o",

            label=label
        )

    plt.xticks(sizes)
    plt.xlabel("Input resolution")
    plt.ylabel("Performance (%)")
    plt.title("PCB Detection Accuracy vs Resolution")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(

        OUTPUT / "01_accuracy_vs_resolution.png",

        dpi=300
    )

    plt.close()

    # Plot 2: Detection latency.

    plt.figure(figsize=(10, 6))

    plt.plot(

        sizes,

        [r["detection_ms"] for r in results],

        marker="o"
    )

    plt.xticks(sizes)
    plt.xlabel("Input resolution")
    plt.ylabel("Detection latency (ms)")
    plt.title("Resolution vs Detection Latency")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        OUTPUT / "02_latency_vs_resolution.png",

        dpi=300
    )

    plt.close()

    # Plot 3: Class-wise accuracy.

    plt.figure(figsize=(11, 6))

    lookup = {

        (r["resolution"], r["class"]):

            r["mAP50_95"] * 100

        for r in class_rows
    }

    for name in CLASS_NAMES.values():

        values = [

            lookup.get((s, name), np.nan)

            for s in sizes
        ]

        plt.plot(

            sizes,

            values,

            marker="o",

            label=name
        )

    plt.xticks(sizes)
    plt.xlabel("Input resolution")
    plt.ylabel("AP@50-95 (%)")
    plt.title("Class-wise Resolution Sensitivity")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(

        OUTPUT / "03_classwise_resolution.png",

        dpi=300
    )

    plt.close()

    # Plot 4: Accuracy-latency trade-off.

    plt.figure(figsize=(10, 6))

    for row in results:

        x = row["detection_ms"]

        y = row["mAP50_95"] * 100

        plt.scatter(x, y, s=70)

        plt.annotate(

            str(row["resolution"]),

            (x, y),

            xytext=(6, 6),

            textcoords="offset points"
        )

    plt.xlabel("Detection latency (ms)")
    plt.ylabel("mAP@50-95 (%)")
    plt.title("Accuracy-Latency Trade-off")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        OUTPUT / "04_accuracy_latency_tradeoff.png",

        dpi=300
    )

    plt.close()

    # Plot 5: Defect dimensions after resizing.

    val_rows = [

        r for r in size_summary

        if r["split"] == "val"
    ]

    plt.figure(figsize=(11, 6))

    for row in val_rows:

        values = [

            row[f"median_min_side_at_{size}"]

            for size in RESOLUTIONS
        ]

        plt.plot(

            RESOLUTIONS,

            values,

            marker="o",

            label=row["class"]
        )

    plt.axhline(

        8,

        linestyle="--",

        label="8-pixel diagnostic threshold"
    )

    plt.xticks(RESOLUTIONS)
    plt.xlabel("Input resolution")
    plt.ylabel("Median minimum box side (pixels)")
    plt.title("Micro-Defect Dimensions After Resizing")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(

        OUTPUT / "05_defect_size_after_resize.png",

        dpi=300
    )

    plt.close()


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    verify_environment()

    records = audit_defect_sizes()

    size_summary = summarize_sizes(records)

    results = []

    all_class_rows = []

    for size in RESOLUTIONS:

        result, class_rows = (
            evaluate_resolution(size)
        )

        results.append(result)

        all_class_rows.extend(class_rows)

        save_csv(

            OUTPUT / "evaluation_progress.csv",

            results
        )

        save_csv(

            OUTPUT / "class_evaluation_progress.csv",

            all_class_rows
        )

    print_results(
        results,
        all_class_rows
    )

    generate_plots(
        results,
        all_class_rows,
        size_summary
    )

    print("\n" + "=" * 75)

    print("EXPERIMENT OUTPUTS")

    print("=" * 75)

    print("Total audited annotations:", len(records))

    print("Total evaluated resolutions:", len(results))

    print(

        "Total image inference instances:",

        sum(r["images"] for r in results)
    )

    for path in sorted(OUTPUT.glob("*.csv")):

        print(path)

    for path in sorted(OUTPUT.glob("*.png")):

        print(path)

    print("\nIMPORTANT LIMITATIONS:")

    print(

        "Box dimensions describe annotations, "

        "not exact physical defect dimensions."
    )

    print(

        "The 4-pixel and 8-pixel thresholds "

        "are descriptive diagnostics only."
    )

    print(

        "The same model trained at 960 is used "

        "at every inference resolution."
    )

    print(

        "GPU timing is not Raspberry Pi timing."
    )

    print(

        "Estimated FPS excludes live-camera "

        "acquisition and full application overhead."
    )

    print(

        "Original test set was not used."
    )

    print(

        "\nMICRO-DEFECT RESOLUTION AUDIT COMPLETE"
    )


if __name__ == "__main__":

    main()
