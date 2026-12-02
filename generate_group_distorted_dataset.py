
from pathlib import Path
import csv
import json
import shutil

import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

SOURCE_IMAGES = BASE / "pcb_group_disjoint_yolo/images/val"
SOURCE_LABELS = BASE / "pcb_group_disjoint_yolo/labels/val"

OUTPUT = BASE / "pcb_group_distorted_yolo"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

# Keep one image per original sample
# at each distortion level.

LEVELS = {
    "D1_mild": {
        "angle": 3,
        "translation": 10,
        "scale_min": 0.98,
        "scale_max": 1.02
    },

    "D2_moderate": {
        "angle": 7,
        "translation": 25,
        "scale_min": 0.95,
        "scale_max": 1.05
    },

    "D3_severe": {
        "angle": 12,
        "translation": 40,
        "scale_min": 0.90,
        "scale_max": 1.10
    }
}

CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole"
}


# ==========================================
# LOAD YOLO ANNOTATIONS
# ==========================================

def load_labels(path):

    labels = []

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        values = list(
            map(float, line.split())
        )

        if len(values) != 5:
            raise ValueError(
                f"Invalid annotation: {path}"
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
                f"Invalid label values: {path}"
            )

        labels.append(values)

    return labels


# ==========================================
# TRANSFORM BOUNDING BOXES
# ==========================================

def transform_box(label, matrix, width, height):

    cls, xc, yc, bw, bh = label

    x1 = (xc - bw / 2) * width
    y1 = (yc - bh / 2) * height

    x2 = (xc + bw / 2) * width
    y2 = (yc + bh / 2) * height

    corners = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float64)

    transformed = (
        corners @ matrix[:, :2].T
        + matrix[:, 2]
    )

    xmin = float(transformed[:, 0].min())
    ymin = float(transformed[:, 1].min())

    xmax = float(transformed[:, 0].max())
    ymax = float(transformed[:, 1].max())

    original_area = (
        (xmax - xmin) *
        (ymax - ymin)
    )

    cxmin = np.clip(xmin, 0, width)
    cymin = np.clip(ymin, 0, height)

    cxmax = np.clip(xmax, 0, width)
    cymax = np.clip(ymax, 0, height)

    new_width = cxmax - cxmin
    new_height = cymax - cymin

    clipped = (
        xmin < 0 or ymin < 0
        or xmax > width or ymax > height
    )

    if new_width <= 0 or new_height <= 0:

        return None, True, 0.0

    retained = (
        new_width * new_height
    ) / max(original_area, 1e-12)

    new_label = [
        int(cls),

        ((cxmin + cxmax) / 2) / width,

        ((cymin + cymax) / 2) / height,

        new_width / width,

        new_height / height
    ]

    return new_label, clipped, float(retained)


# ==========================================
# DRAW ANNOTATION PREVIEW
# ==========================================

def draw_boxes(image, labels):

    preview = image.copy()

    height, width = image.shape[:2]

    for cls, xc, yc, bw, bh in labels:

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)

        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2, y2),
            (0, 180, 0),
            2
        )

        cv2.putText(
            preview,
            CLASS_NAMES[int(cls)],
            (max(0, x1), max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 180, 0),
            1
        )

    return preview


# ==========================================
# VERIFY SOURCE DATASET
# ==========================================

images = sorted([
    p for p in SOURCE_IMAGES.iterdir()
    if p.suffix.lower()
    in [".jpg", ".jpeg", ".png", ".bmp"]
])

if len(images) != 200:

    raise RuntimeError(
        f"Expected 200 images, found {len(images)}"
    )

samples = []

for path in images:

    label_path = (
        SOURCE_LABELS / f"{path.stem}.txt"
    )

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    samples.append(
        (path, load_labels(label_path))
    )

original_box_count = sum(
    len(labels)
    for _, labels in samples
)

if original_box_count != 1185:

    raise RuntimeError(
        f"Expected 1185 annotations, "
        f"found {original_box_count}"
    )

print("=" * 65)
print("CONTROLLED PCB DISTORTION GENERATION")
print("=" * 65)

print("Source images:", len(images))
print("Source annotations:", original_box_count)
print("Random seed:", SEED)


# ==========================================
# GENERATE EACH DISTORTION LEVEL
# ==========================================

summary = []

for level_name, config in LEVELS.items():

    print("\n" + "=" * 65)
    print("GENERATING:", level_name)
    print("=" * 65)

    rng = np.random.default_rng(SEED)

    level_root = OUTPUT / level_name

    image_dir = level_root / "images/val"
    label_dir = level_root / "labels/val"
    matrix_dir = level_root / "matrices"
    preview_dir = level_root / "previews"

    for folder in [
        image_dir,
        label_dir,
        matrix_dir,
        preview_dir
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    report = []

    total_original = 0
    total_retained = 0
    total_clipped = 0
    total_removed = 0

    class_before = {
        cls: 0 for cls in CLASS_NAMES
    }

    class_after = {
        cls: 0 for cls in CLASS_NAMES
    }

    for index, (path, labels) in enumerate(
        samples, 1
    ):

        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(
                f"Unreadable image: {path}"
            )

        height, width = image.shape[:2]

        if (width, height) != (640, 640):
            raise ValueError(
                f"Unexpected dimensions: {path}"
            )

        # Generate reproducible parameters.

        angle = float(
            rng.uniform(
                -config["angle"],
                config["angle"]
            )
        )

        tx = float(
            rng.uniform(
                -config["translation"],
                config["translation"]
            )
        )

        ty = float(
            rng.uniform(
                -config["translation"],
                config["translation"]
            )
        )

        scale = float(
            rng.uniform(
                config["scale_min"],
                config["scale_max"]
            )
        )

        # Original image to distorted image.

        matrix = cv2.getRotationMatrix2D(
            ((width - 1) / 2, (height - 1) / 2),
            angle,
            scale
        )

        matrix[0, 2] += tx
        matrix[1, 2] += ty

        distorted = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        # Calculate valid image coverage.

        valid_mask = cv2.warpAffine(
            np.ones(
                (height, width),
                dtype=np.float32
            ),
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        valid_overlap = float(
            np.mean(valid_mask >= 0.999)
        )

        # Transform every annotation.

        new_labels = []

        clipped_count = 0
        removed_count = 0

        retained_fractions = []

        for label in labels:

            class_before[int(label[0])] += 1

            new_label, clipped, retained = (
                transform_box(
                    label,
                    matrix,
                    width,
                    height
                )
            )

            retained_fractions.append(retained)

            if clipped:
                clipped_count += 1

            if new_label is None:

                removed_count += 1
                continue

            new_labels.append(new_label)

            class_after[
                int(new_label[0])
            ] += 1

        # Save distorted image.

        output_image = (
            image_dir / f"{path.stem}.png"
        )

        if not cv2.imwrite(
            str(output_image),
            distorted
        ):
            raise IOError(output_image)

        # Save transformed labels.

        output_label = (
            label_dir / f"{path.stem}.txt"
        )

        with output_label.open(
            "w", encoding="utf-8"
        ) as file:

            for cls, xc, yc, bw, bh in new_labels:

                file.write(
                    f"{int(cls)} "
                    f"{xc:.8f} "
                    f"{yc:.8f} "
                    f"{bw:.8f} "
                    f"{bh:.8f}\n"
                )

        # Save known geometric transformations.

        inverse_matrix = cv2.invertAffineTransform(
            matrix
        )

        matrix_data = {

            "image": path.name,

            "distortion_level": level_name,

            "angle_deg": angle,

            "translation_x": tx,

            "translation_y": ty,

            "scale": scale,

            "original_to_distorted":
                matrix.tolist(),

            "distorted_to_original":
                inverse_matrix.tolist(),

            "valid_overlap": valid_overlap,

            "image_width": width,

            "image_height": height
        }

        matrix_path = (
            matrix_dir / f"{path.stem}.json"
        )

        matrix_path.write_text(
            json.dumps(matrix_data, indent=2),
            encoding="utf-8"
        )

        # Generate previews.

        if index <= 10:

            original_preview = draw_boxes(
                image,
                labels
            )

            distorted_preview = draw_boxes(
                distorted,
                new_labels
            )

            combined = np.hstack([
                original_preview,
                distorted_preview
            ])

            cv2.imwrite(
                str(
                    preview_dir /
                    f"{path.stem}.jpg"
                ),
                combined
            )

        total_original += len(labels)
        total_retained += len(new_labels)

        total_clipped += clipped_count
        total_removed += removed_count

        report.append({

            "image": path.name,

            "angle_deg": angle,

            "translation_x": tx,

            "translation_y": ty,

            "scale": scale,

            "valid_overlap": valid_overlap,

            "original_boxes": len(labels),

            "retained_boxes": len(new_labels),

            "clipped_boxes": clipped_count,

            "removed_boxes": removed_count,

            "min_retained_aabb_fraction":
                min(retained_fractions)
                if retained_fractions else 1.0
        })

        if index % 20 == 0:

            print(
                f"Processed {index}/{len(images)}"
            )

    # Save distortion report.

    report_path = level_root / "distortion_report.csv"

    with report_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(report[0].keys())
        )

        writer.writeheader()
        writer.writerows(report)

    # Validation-only dataset YAML.

    yaml_path = level_root / "data.yaml"

    yaml_content = (
        f"path: {level_root.as_posix()}\n"
        "train: images/val\n"
        "val: images/val\n"
        "nc: 6\n"
        "names:\n"
        "  0: open\n"
        "  1: short\n"
        "  2: mousebite\n"
        "  3: spur\n"
        "  4: copper\n"
        "  5: pin-hole\n"
    )

    yaml_path.write_text(
        yaml_content,
        encoding="utf-8"
    )

    mean_overlap = float(
        np.mean([
            row["valid_overlap"]
            for row in report
        ])
    )

    print("\n--- DISTORTION SUMMARY ---")

    print("Level:", level_name)
    print("Images:", len(report))
    print("Original boxes:", total_original)
    print("Retained boxes:", total_retained)
    print("Clipped boxes:", total_clipped)
    print("Removed boxes:", total_removed)
    print(f"Mean valid overlap: {mean_overlap:.4f}")

    print("\nClass distribution:")

    for cls, name in CLASS_NAMES.items():

        print(
            f"{name:12s} | "
            f"Before: {class_before[cls]:4d} | "
            f"After: {class_after[cls]:4d}"
        )

    summary.append({

        "level": level_name,

        "images": len(report),

        "original_boxes": total_original,

        "retained_boxes": total_retained,

        "clipped_boxes": total_clipped,

        "removed_boxes": total_removed,

        "mean_valid_overlap": mean_overlap
    })


# ==========================================
# SAVE OVERALL SUMMARY
# ==========================================

summary_path = OUTPUT / "distortion_summary.csv"

with summary_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


# ==========================================
# PRINT FINAL COMPARISON
# ==========================================

print("\n" + "=" * 78)
print("FINAL DISTORTION DATASET SUMMARY")
print("=" * 78)

print(
    f"{'Level':18s}"
    f"{'Images':>9s}"
    f"{'Retained':>11s}"
    f"{'Clipped':>10s}"
    f"{'Removed':>10s}"
    f"{'Overlap':>11s}"
)

for row in summary:

    print(
        f"{row['level']:18s}"
        f"{row['images']:9d}"
        f"{row['retained_boxes']:11d}"
        f"{row['clipped_boxes']:10d}"
        f"{row['removed_boxes']:10d}"
        f"{row['mean_valid_overlap']:11.4f}"
    )

print("\nTotal distorted images generated:",
      sum(row["images"] for row in summary))

print("\nOutput directory:", OUTPUT)
print("Summary report:", summary_path)

print("\nCONTROLLED DISTORTION GENERATION COMPLETE")
