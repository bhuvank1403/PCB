
from pathlib import Path
from collections import Counter
import csv
import hashlib

import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

RUNS = BASE / "runs"

M2_DIR = RUNS / "pcb_M2_group_baseline_img960"

M3_DIR = RUNS / "pcb_M3_rotation_aware_img960"

CLEAN_ROOT = BASE / "pcb_group_disjoint_yolo"

DISTORTED_ROOT = (
    BASE / "pcb_group_distorted_yolo"
)

OUTPUT = BASE / "rotation_robustness_results"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = {

    "M2_baseline":
        M2_DIR / "weights/best.pt",

    "M3_rotation_aware":
        M3_DIR / "weights/best.pt"
}

DATASETS = {

    "D0_original":
        CLEAN_ROOT / "data.yaml",

    "D1_mild":
        DISTORTED_ROOT / "D1_mild/data.yaml",

    "D2_moderate":
        DISTORTED_ROOT / "D2_moderate/data.yaml",

    "D3_severe":
        DISTORTED_ROOT / "D3_severe/data.yaml"
}

EXPECTED_INSTANCES = {

    "D0_original": 1185,

    "D1_mild": 1185,

    "D2_moderate": 1184,

    "D3_severe": 1178
}

EXPECTED_IMAGES = 200

CLASS_NAMES = {

    0: "open",

    1: "short",

    2: "mousebite",

    3: "spur",

    4: "copper",

    5: "pin-hole"
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

IMAGE_SIZE = 960
BATCH_SIZE = 4

SEED = 42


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
# CHECKPOINT VERIFICATION
# ==========================================

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_models():

    print("\n" + "=" * 75)
    print("MODEL CONFIGURATION VERIFICATION")
    print("=" * 75)

    required = [

        M2_DIR / "args.yaml",

        M3_DIR / "args.yaml",

        M2_DIR / "pretrained_sha256.txt",

        M3_DIR / "pretrained_sha256.txt"
    ]

    required.extend(MODELS.values())

    for path in required:

        if not path.exists():
            raise FileNotFoundError(path)

    m2_hash = (

        M2_DIR / "pretrained_sha256.txt"

    ).read_text(encoding="utf-8").strip()

    m3_hash = (

        M3_DIR / "pretrained_sha256.txt"

    ).read_text(encoding="utf-8").strip()

    if m2_hash != m3_hash:

        raise RuntimeError(
            "Pretrained hashes differ."
        )

    print("Identical pretrained hashes: VERIFIED")

    m2_args = yaml.safe_load(

        (M2_DIR / "args.yaml").read_text(
            encoding="utf-8"
        )
    )

    m3_args = yaml.safe_load(

        (M3_DIR / "args.yaml").read_text(
            encoding="utf-8"
        )
    )

    allowed_differences = {

        "degrees",

        "name",

        "save_dir"
    }

    differences = []

    for key in sorted(
        set(m2_args) | set(m3_args)
    ):

        a = m2_args.get(key)
        b = m3_args.get(key)

        if a != b:

            print(
                f"{key}: M2={a} | M3={b}"
            )

            if key not in allowed_differences:

                differences.append(key)

    if differences:

        raise RuntimeError(

            "Unexpected configuration "
            f"differences: {differences}"
        )

    if float(m2_args["degrees"]) != 0.0:

        raise RuntimeError(
            "Unexpected M2 rotation setting."
        )

    if float(m3_args["degrees"]) != 12.0:

        raise RuntimeError(
            "Unexpected M3 rotation setting."
        )

    print("\nCONTROLLED ABLATION VERIFIED")

    for name, path in MODELS.items():

        print(f"\n{name}")

        print("Checkpoint:", path)

        print(
            f"Size: {path.stat().st_size / 1e6:.2f} MB"
        )

        print("SHA-256:", sha256(path))


# ==========================================
# DATASET VERIFICATION
# ==========================================

def verify_datasets():

    print("\n" + "=" * 75)
    print("DATASET VERIFICATION")
    print("=" * 75)

    dataset_info = {}

    clean_stems = None

    train_dir = CLEAN_ROOT / "images/train"

    training_groups = {

        p.stem.split("_")[0]

        for p in train_dir.iterdir()

        if p.suffix.lower() in EXTENSIONS
    }

    validation_groups = {

        "group44000",

        "group50600",

        "group77000"
    }

    for level, yaml_path in DATASETS.items():

        if not yaml_path.exists():

            raise FileNotFoundError(yaml_path)

        root = yaml_path.parent

        image_dir = root / "images/val"

        label_dir = root / "labels/val"

        images = sorted([

            p for p in image_dir.iterdir()

            if p.suffix.lower() in EXTENSIONS
        ])

        if len(images) != EXPECTED_IMAGES:

            raise RuntimeError(

                f"{level}: Expected "
                f"{EXPECTED_IMAGES} images, "
                f"found {len(images)}"
            )

        stems = {p.stem for p in images}

        if len(stems) != len(images):

            raise RuntimeError(
                f"Duplicate image stems: {level}"
            )

        label_stems = {

            p.stem

            for p in label_dir.glob("*.txt")
        }

        if stems != label_stems:

            raise RuntimeError(
                f"Image-label mismatch: {level}"
            )

        if clean_stems is None:

            clean_stems = stems

        elif stems != clean_stems:

            raise RuntimeError(
                f"Sample identity mismatch: {level}"
            )

        groups = {

            p.stem.split("_")[0]

            for p in images
        }

        if groups != validation_groups:

            raise RuntimeError(
                f"Unexpected validation groups: {level}"
            )

        if groups & training_groups:

            raise RuntimeError(
                f"Training group leakage: {level}"
            )

        class_counts = Counter()

        for path in images:

            label = (
                label_dir / f"{path.stem}.txt"
            )

            for line in label.read_text(
                encoding="utf-8"
            ).splitlines():

                if not line.strip():
                    continue

                values = list(
                    map(float, line.split())
                )

                if len(values) != 5:

                    raise RuntimeError(
                        f"Invalid annotation: {label}"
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
                        f"Invalid label values: {label}"
                    )

                class_counts[int(cls)] += 1

        instances = sum(class_counts.values())

        if instances != EXPECTED_INSTANCES[level]:

            raise RuntimeError(

                f"{level}: Expected "
                f"{EXPECTED_INSTANCES[level]} instances, "
                f"found {instances}"
            )

        if any(

            class_counts[c] == 0

            for c in CLASS_NAMES
        ):

            raise RuntimeError(
                f"Missing defect class: {level}"
            )

        dataset_info[level] = {

            "images": len(images),

            "instances": instances,

            "class_counts": class_counts
        }

        print(

            f"{level:16s} | "

            f"Images={len(images):3d} | "

            f"Instances={instances:4d} | "

            f"Groups={len(groups)}"
        )

    print("\nDATASET VERIFICATION PASSED")

    print("Identical source sample IDs: YES")

    print("Training-validation group overlap: 0")

    return dataset_info


# ==========================================
# SINGLE MODEL EVALUATION
# ==========================================

def evaluate(

    model_name,

    model_path,

    level,

    yaml_path,

    dataset_info
):

    experiment = f"{model_name}_{level}"

    print("\n" + "=" * 75)
    print("EVALUATING:", experiment)
    print("=" * 75)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    model = YOLO(str(model_path))

    names = model.names

    if names != CLASS_NAMES:

        raise RuntimeError(

            f"Unexpected model classes: {names}"
        )

    metrics = model.val(

        data=str(yaml_path),

        split="val",

        imgsz=IMAGE_SIZE,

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

        name=experiment,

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

    detection_ms = (

        preprocess

        + inference

        + postprocess
    )

    summary = {

        "model": model_name,

        "condition": level,

        "images": dataset_info["images"],

        "instances": dataset_info["instances"],

        "precision": precision,

        "recall": recall,

        "f1_from_mean_precision_recall": f1,

        "mAP50": float(metrics.box.map50),

        "mAP50_95": float(metrics.box.map),

        "preprocess_ms": preprocess,

        "inference_ms": inference,

        "postprocess_ms": postprocess,

        "detection_ms": detection_ms,

        "estimated_fps":

            1000 / max(detection_ms, 1e-12)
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

            "model": model_name,

            "condition": level,

            "class": CLASS_NAMES[cls],

            "instances":

                dataset_info["class_counts"][cls],

            "precision": float(p),

            "recall": float(r),

            "mAP50": float(ap50),

            "mAP50_95": float(ap)
        })

    del model
    del metrics

    torch.cuda.empty_cache()

    return summary, class_rows


# ==========================================
# ROBUSTNESS METRICS
# ==========================================

def calculate_robustness(results):

    clean_lookup = {

        row["model"]: row["mAP50_95"]

        for row in results

        if row["condition"] == "D0_original"
    }

    for row in results:

        clean = clean_lookup[row["model"]]

        current = row["mAP50_95"]

        row["mAP_drop_pp"] = (

            (clean - current) * 100
        )

        row["robustness_retention_pct"] = (

            current / max(clean, 1e-12) * 100
        )

    return results


# ==========================================
# FINAL COMPARISON TABLES
# ==========================================

def print_comparison(results, class_rows):

    lookup = {

        (row["model"], row["condition"]): row

        for row in results
    }

    print("\n" + "=" * 85)
    print("FINAL ROTATION ROBUSTNESS COMPARISON")
    print("=" * 85)

    print(

        f"{'Condition':18s}"

        f"{'M2 mAP50-95':>17s}"

        f"{'M3 mAP50-95':>17s}"

        f"{'M3-M2':>14s}"

        f"{'Winner':>12s}"
    )

    for level in DATASETS:

        a = lookup[
            ("M2_baseline", level)
        ]["mAP50_95"] * 100

        b = lookup[
            ("M3_rotation_aware", level)
        ]["mAP50_95"] * 100

        winner = (

            "M3" if b > a

            else "M2" if a > b

            else "TIE"
        )

        print(

            f"{level:18s}"

            f"{a:16.2f}%"

            f"{b:16.2f}%"

            f"{b-a:11.2f} pp"

            f"{winner:>12s}"
        )

    print("\n" + "=" * 85)
    print("ROBUSTNESS RETENTION")
    print("=" * 85)

    print(

        f"{'Condition':18s}"

        f"{'M2 retention':>18s}"

        f"{'M3 retention':>18s}"

        f"{'M2 drop':>14s}"

        f"{'M3 drop':>14s}"
    )

    for level in DATASETS:

        a = lookup[
            ("M2_baseline", level)
        ]

        b = lookup[
            ("M3_rotation_aware", level)
        ]

        print(

            f"{level:18s}"

            f"{a['robustness_retention_pct']:17.2f}%"

            f"{b['robustness_retention_pct']:17.2f}%"

            f"{a['mAP_drop_pp']:11.2f} pp"

            f"{b['mAP_drop_pp']:11.2f} pp"
        )

    print("\n" + "=" * 85)
    print("AVERAGE DISTORTED PERFORMANCE")
    print("=" * 85)

    aggregate_rows = []

    for name in MODELS:

        subset = [

            row for row in results

            if row["model"] == name

            and row["condition"] != "D0_original"
        ]

        all_conditions = [

            row for row in results

            if row["model"] == name
        ]

        mean_ap = float(np.mean([

            row["mAP50_95"]

            for row in subset
        ]))

        worst_ap = min(

            row["mAP50_95"]

            for row in subset
        )

        mean_retention = float(np.mean([

            row["robustness_retention_pct"]

            for row in subset
        ]))

        mean_all = float(np.mean([

            row["mAP50_95"]

            for row in all_conditions
        ]))

        aggregate_rows.append({

            "model": name,

            "mean_distorted_mAP50_95": mean_ap,

            "worst_distorted_mAP50_95": worst_ap,

            "mean_distorted_retention_pct":
                mean_retention,

            "mean_all_conditions_mAP50_95":
                mean_all
        })

        print(f"\n{name}")

        print(

            f"Mean distorted mAP50-95: "
            f"{mean_ap * 100:.2f}%"
        )

        print(

            f"Worst distorted mAP50-95: "
            f"{worst_ap * 100:.2f}%"
        )

        print(

            f"Mean robustness retention: "
            f"{mean_retention:.2f}%"
        )

        print(

            f"Mean across D0-D3: "
            f"{mean_all * 100:.2f}%"
        )

    class_lookup = {

        (

            row["model"],

            row["condition"],

            row["class"]

        ): row

        for row in class_rows
    }

    print("\n" + "=" * 85)
    print("SHORT-CIRCUIT DETECTION COMPARISON")
    print("=" * 85)

    print(

        f"{'Condition':18s}"

        f"{'M2 AP':>12s}"

        f"{'M3 AP':>12s}"

        f"{'Change':>13s}"

        f"{'M2 Recall':>14s}"

        f"{'M3 Recall':>14s}"
    )

    for level in DATASETS:

        a = class_lookup[
            ("M2_baseline", level, "short")
        ]

        b = class_lookup[
            ("M3_rotation_aware", level, "short")
        ]

        x = a["mAP50_95"] * 100

        y = b["mAP50_95"] * 100

        print(

            f"{level:18s}"

            f"{x:11.2f}%"

            f"{y:11.2f}%"

            f"{y-x:10.2f} pp"

            f"{a['recall']*100:13.2f}%"

            f"{b['recall']*100:13.2f}%"
        )

    print("\n" + "=" * 85)
    print("DETECTION LATENCY COMPARISON")
    print("=" * 85)

    for level in DATASETS:

        a = lookup[
            ("M2_baseline", level)
        ]

        b = lookup[
            ("M3_rotation_aware", level)
        ]

        print(

            f"{level:18s} | "

            f"M2: {a['detection_ms']:.2f} ms | "

            f"M3: {b['detection_ms']:.2f} ms"
        )

    save_csv(

        OUTPUT / "robustness_aggregate.csv",

        aggregate_rows
    )


# ==========================================
# GENERATE COMPARISON GRAPHS
# ==========================================

def generate_plots(results, class_rows):

    lookup = {

        (row["model"], row["condition"]): row

        for row in results
    }

    levels = list(DATASETS)

    labels = [

        "D0 Clean",

        "D1 Mild",

        "D2 Moderate",

        "D3 Severe"
    ]

    positions = np.arange(len(levels))

    # --------------------------------------
    # Plot 1: Absolute localization accuracy
    # --------------------------------------

    plt.figure(figsize=(10, 6))

    for name in MODELS:

        values = [

            lookup[
                (name, level)
            ]["mAP50_95"] * 100

            for level in levels
        ]

        plt.plot(

            positions,

            values,

            marker="o",

            linewidth=2,

            label=name
        )

        for x, y in zip(positions, values):

            plt.annotate(

                f"{y:.2f}",

                (x, y),

                textcoords="offset points",

                xytext=(0, 8),

                ha="center"
            )

    plt.xticks(positions, labels)

    plt.ylabel("mAP@50-95 (%)")

    plt.title(
        "Absolute Geometric Robustness"
    )

    plt.ylim(0, 105)

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT / "01_absolute_robustness.png",

        dpi=300
    )

    plt.close()

    # --------------------------------------
    # Plot 2: Robustness retention
    # --------------------------------------

    plt.figure(figsize=(10, 6))

    for name in MODELS:

        values = [

            lookup[
                (name, level)
            ]["robustness_retention_pct"]

            for level in levels
        ]

        plt.plot(

            positions,

            values,

            marker="o",

            linewidth=2,

            label=name
        )

    plt.axhline(

        100,

        linestyle="--",

        alpha=0.5
    )

    plt.xticks(positions, labels)

    plt.ylabel("Retained accuracy (%)")

    plt.title(
        "Robustness Relative to Clean Accuracy"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        OUTPUT / "02_robustness_retention.png",

        dpi=300
    )

    plt.close()

    # --------------------------------------
    # Plot 3: Precision and recall
    # --------------------------------------

    plt.figure(figsize=(11, 6))

    for name in MODELS:

        for metric in ["precision", "recall"]:

            values = [

                lookup[
                    (name, level)
                ][metric] * 100

                for level in levels
            ]

            plt.plot(

                positions,

                values,

                marker="o",

                label=f"{name} - {metric}"
            )

    plt.xticks(positions, labels)

    plt.ylabel("Performance (%)")

    plt.title(
        "Precision and Recall Under Distortion"
    )

    plt.ylim(0, 105)

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        OUTPUT / "03_precision_recall.png",

        dpi=300
    )

    plt.close()

    # --------------------------------------
    # Plot 4: Severe-distortion class accuracy
    # --------------------------------------

    class_lookup = {

        (

            row["model"],

            row["condition"],

            row["class"]

        ): row

        for row in class_rows
    }

    names = list(CLASS_NAMES.values())

    x = np.arange(len(names))

    plt.figure(figsize=(11, 6))

    for index, model_name in enumerate(MODELS):

        values = [

            class_lookup[

                (

                    model_name,

                    "D3_severe",

                    name

                )

            ]["mAP50_95"] * 100

            for name in names
        ]

        plt.bar(

            x + (-0.18 if index == 0 else 0.18),

            values,

            width=0.36,

            label=model_name
        )

    plt.xticks(x, names)

    plt.ylabel("mAP@50-95 (%)")

    plt.title(
        "Class-wise Severe Distortion Robustness"
    )

    plt.ylim(0, 105)

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        OUTPUT / "04_severe_class_comparison.png",

        dpi=300
    )

    plt.close()

    # --------------------------------------
    # Plot 5: Short-circuit robustness
    # --------------------------------------

    plt.figure(figsize=(10, 6))

    for name in MODELS:

        values = [

            class_lookup[

                (name, level, "short")

            ]["mAP50_95"] * 100

            for level in levels
        ]

        plt.plot(

            positions,

            values,

            marker="o",

            linewidth=2,

            label=name
        )

    plt.xticks(positions, labels)

    plt.ylabel("Short-circuit AP@50-95 (%)")

    plt.title(
        "Short-Circuit Detection Robustness"
    )

    plt.ylim(0, 105)

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        OUTPUT / "05_short_robustness.png",

        dpi=300
    )

    plt.close()


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 75)
    print("CONTROLLED ROTATION ROBUSTNESS ABLATION")
    print("=" * 75)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    print("PyTorch:", torch.__version__)

    print("Image size:", IMAGE_SIZE)

    print("Batch size:", BATCH_SIZE)

    verify_models()

    dataset_info = verify_datasets()

    results = []

    all_class_rows = []

    # Evaluate both models on the same dataset
    # before moving to the next condition.

    for level, yaml_path in DATASETS.items():

        for model_name, model_path in MODELS.items():

            result, class_rows = evaluate(

                model_name,

                model_path,

                level,

                yaml_path,

                dataset_info[level]
            )

            results.append(result)

            all_class_rows.extend(class_rows)

            # Incremental reports preserve completed
            # results if a later evaluation fails.

            save_csv(

                OUTPUT / "evaluation_progress.csv",

                results
            )

            save_csv(

                OUTPUT / "class_evaluation_progress.csv",

                all_class_rows
            )

    results = calculate_robustness(results)

    save_csv(

        OUTPUT / "rotation_robustness_summary.csv",

        results
    )

    save_csv(

        OUTPUT / "rotation_robustness_per_class.csv",

        all_class_rows
    )

    print_comparison(

        results,

        all_class_rows
    )

    generate_plots(

        results,

        all_class_rows
    )

    print("\n" + "=" * 75)
    print("EXPERIMENT OUTPUTS")
    print("=" * 75)

    for path in sorted(OUTPUT.glob("*.csv")):

        print(path)

    for path in sorted(OUTPUT.glob("*.png")):

        print(path)

    print("\nTotal evaluations:", len(results))

    print(

        "Total image inference instances:",

        sum(row["images"] for row in results)
    )

    print("\nIMPORTANT LIMITATIONS:")

    print(

        "Combined distortions include rotation, "
        "translation, scaling and interpolation."
    )

    print(

        "Annotation clipping changes the ground-truth "
        "population across distortion levels."
    )

    print(

        "Both models use identical datasets "
        "within each evaluation condition."
    )

    print(

        "Results represent one training seed "
        "and one distortion realization."
    )

    print(

        "Latency estimates are not equivalent "
        "to live-camera throughput."
    )

    print(

        "Original test set has not been used "
        "in this experiment."
    )

    print("\nROTATION ROBUSTNESS ABLATION COMPLETE")


if __name__ == "__main__":

    main()
