
from pathlib import Path
import json
import csv
import shutil

import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

ORIGINAL_IMAGES = BASE / "pcb_yolo/images/val"
ORIGINAL_LABELS = BASE / "pcb_yolo/labels/val"

ALIGNMENT_ROOT = BASE / "adaptive_alignment_results"

ALIGNED_IMAGES = ALIGNMENT_ROOT / "aligned_images"
MATRICES = ALIGNMENT_ROOT / "transformation_matrices"

OUTPUT = BASE / "pcb_aligned_yolo"

OUTPUT_IMAGES = OUTPUT / "images/val"
OUTPUT_LABELS = OUTPUT / "labels/val"
PREVIEWS = OUTPUT / "annotation_previews"

for directory in [
    OUTPUT_IMAGES,
    OUTPUT_LABELS,
    PREVIEWS
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole"
}


# ==========================================
# TRANSFORM BOUNDING BOX
# ==========================================

def transform_box(
    label,
    matrix,
    original_width,
    original_height,
    aligned_width,
    aligned_height
):

    cls, xc, yc, bw, bh = label

    cls = int(cls)

    # YOLO normalized coordinates to pixels

    x1 = (xc - bw / 2) * original_width
    y1 = (yc - bh / 2) * original_height

    x2 = (xc + bw / 2) * original_width
    y2 = (yc + bh / 2) * original_height

    # Four bounding-box corners

    corners = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float64)

    # Apply original-to-aligned transformation

    transformed = (
        corners @ matrix[:, :2].T
        + matrix[:, 2]
    )

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Invalid transformed coordinates"
        )

    # Construct axis-aligned bounding box

    xmin = float(transformed[:, 0].min())
    ymin = float(transformed[:, 1].min())

    xmax = float(transformed[:, 0].max())
    ymax = float(transformed[:, 1].max())

    original_area = (
        (xmax - xmin) *
        (ymax - ymin)
    )

    # Clip coordinates to aligned image boundaries

    cxmin = float(
        np.clip(xmin, 0, aligned_width)
    )

    cymin = float(
        np.clip(ymin, 0, aligned_height)
    )

    cxmax = float(
        np.clip(xmax, 0, aligned_width)
    )

    cymax = float(
        np.clip(ymax, 0, aligned_height)
    )

    clipped = (
        xmin < 0 or
        ymin < 0 or
        xmax > aligned_width or
        ymax > aligned_height
    )

    new_width = cxmax - cxmin
    new_height = cymax - cymin

    if new_width <= 0 or new_height <= 0:
        return None, True, 0.0

    retained_fraction = (
        new_width * new_height
    ) / max(original_area, 1e-10)

    # Convert back into normalized YOLO format

    new_xc = (
        (cxmin + cxmax) / 2
    ) / aligned_width

    new_yc = (
        (cymin + cymax) / 2
    ) / aligned_height

    new_bw = new_width / aligned_width
    new_bh = new_height / aligned_height

    return (
        [cls, new_xc, new_yc, new_bw, new_bh],
        clipped,
        retained_fraction
    )


# ==========================================
# PROCESS VALIDATION DATASET
# ==========================================

images = sorted([
    path for path in ORIGINAL_IMAGES.iterdir()
    if path.suffix.lower()
    in [".jpg", ".jpeg", ".png", ".bmp"]
])

if not images:
    raise RuntimeError(
        "No original validation images found."
    )

total_original_boxes = 0
total_transformed_boxes = 0
total_clipped_boxes = 0
total_removed_boxes = 0

processed = 0
errors = []

report = []

class_before = {
    cls: 0 for cls in CLASS_NAMES
}

class_after = {
    cls: 0 for cls in CLASS_NAMES
}

print("=" * 60)
print("ALIGNED DATASET PREPARATION")
print("=" * 60)

print("Original validation images:", len(images))

for index, source_image in enumerate(images, 1):

    stem = source_image.stem

    aligned_path = ALIGNED_IMAGES / f"{stem}.png"
    matrix_path = MATRICES / f"{stem}.json"
    label_path = ORIGINAL_LABELS / f"{stem}.txt"

    try:

        for path in [
            aligned_path,
            matrix_path,
            label_path
        ]:

            if not path.exists():
                raise FileNotFoundError(path)

        original = cv2.imread(
            str(source_image)
        )

        aligned = cv2.imread(
            str(aligned_path)
        )

        if original is None or aligned is None:
            raise ValueError("Image loading failed")

        oh, ow = original.shape[:2]
        ah, aw = aligned.shape[:2]

        with matrix_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            matrix_data = json.load(file)

        matrix = np.asarray(
            matrix_data["original_to_aligned"],
            dtype=np.float64
        )

        if matrix.shape != (2, 3):
            raise ValueError(
                "Invalid affine matrix shape"
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                "Non-finite affine matrix"
            )

        if (ow, oh) != (aw, ah):
            raise ValueError(
                "Image dimensions differ"
            )

        if (
            matrix_data["image_width"] != aw
            or matrix_data["image_height"] != ah
            or matrix_data["image"] != source_image.name
        ):
            raise ValueError(
                "Matrix metadata mismatch"
            )

        labels = []

        with label_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if not line.strip():
                    continue

                values = list(
                    map(float, line.split())
                )

                if len(values) != 5:
                    raise ValueError(
                        "Invalid YOLO annotation"
                    )

                if not np.isfinite(values).all():
                    raise ValueError(
                        "Non-finite annotation"
                    )

                cls, xc, yc, bw, bh = values

                if (
                    cls != int(cls)
                    or int(cls) not in CLASS_NAMES
                    or not 0 <= xc <= 1
                    or not 0 <= yc <= 1
                    or not 0 < bw <= 1
                    or not 0 < bh <= 1
                ):
                    raise ValueError(
                        "Invalid annotation values"
                    )

                labels.append(values)

        new_labels = []

        clipped_count = 0
        removed_count = 0
        retained_fractions = []

        for label in labels:

            result, clipped, retained = transform_box(
                label,
                matrix,
                ow,
                oh,
                aw,
                ah
            )

            retained_fractions.append(retained)

            if clipped:
                clipped_count += 1

            if result is None:

                removed_count += 1
                continue

            new_labels.append(result)

        # Save aligned PCB image

        shutil.copy2(
            aligned_path,
            OUTPUT_IMAGES / aligned_path.name
        )

        # Save transformed annotations

        new_label_path = (
            OUTPUT_LABELS / f"{stem}.txt"
        )

        with new_label_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            for label in new_labels:

                cls, xc, yc, bw, bh = label

                file.write(
                    f"{int(cls)} "
                    f"{xc:.8f} "
                    f"{yc:.8f} "
                    f"{bw:.8f} "
                    f"{bh:.8f}\n"
                )

        # Generate previews for selected samples

        if (
            index <= 10
            or clipped_count > 0
            or removed_count > 0
        ):

            preview = aligned.copy()

            for label in new_labels:

                cls, xc, yc, bw, bh = label

                x1 = int(
                    (xc - bw / 2) * aw
                )

                y1 = int(
                    (yc - bh / 2) * ah
                )

                x2 = int(
                    (xc + bw / 2) * aw
                )

                y2 = int(
                    (yc + bh / 2) * ah
                )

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
                    (
                        max(0, x1),
                        max(15, y1 - 5)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 180, 0),
                    1
                )

            cv2.imwrite(
                str(PREVIEWS / f"{stem}.jpg"),
                preview
            )

        # Update statistics after processing

        for label in labels:
            class_before[int(label[0])] += 1

        for label in new_labels:
            class_after[int(label[0])] += 1

        total_original_boxes += len(labels)
        total_transformed_boxes += len(new_labels)

        total_clipped_boxes += clipped_count
        total_removed_boxes += removed_count

        processed += 1

        report.append({

            "image": source_image.name,

            "method":
                matrix_data["selected_method"],

            "original_boxes":
                len(labels),

            "transformed_boxes":
                len(new_labels),

            "clipped_boxes":
                clipped_count,

            "removed_boxes":
                removed_count,

            "min_retained_aabb_fraction":
                min(retained_fractions)
                if retained_fractions
                else 1.0

        })

    except Exception as error:

        errors.append({
            "image": source_image.name,
            "error": str(error)
        })

        print(
            "ERROR:",
            source_image.name,
            error
        )

    if index % 20 == 0 or index == len(images):

        print(
            f"Processed {index}/{len(images)}"
        )


# ==========================================
# SAVE REPORT
# ==========================================

if not report:
    raise RuntimeError(
        "No aligned samples were generated."
    )

report_path = OUTPUT / "annotation_report.csv"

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


# ==========================================
# CREATE YOLO DATASET YAML
# ==========================================

yaml_path = OUTPUT / "data.yaml"

yaml_content = """path: C:/PCB/pcb_aligned_yolo
train: images/val
val: images/val

nc: 6
names:
  0: open
  1: short
  2: mousebite
  3: spur
  4: copper
  5: pin-hole
"""

yaml_path.write_text(
    yaml_content,
    encoding="utf-8"
)


# ==========================================
# PRINT FINAL RESULTS
# ==========================================

print("\n" + "=" * 60)
print("ALIGNED DATASET SUMMARY")
print("=" * 60)

print("Total source images:", len(images))
print("Successfully processed:", processed)
print("Errors:", len(errors))

print("\nOriginal bounding boxes:", total_original_boxes)
print("Transformed bounding boxes:", total_transformed_boxes)
print("Clipped bounding boxes:", total_clipped_boxes)
print("Removed bounding boxes:", total_removed_boxes)

print("\nClass distribution:")

for cls, name in CLASS_NAMES.items():

    print(
        f"{name:12s} | "
        f"Before: {class_before[cls]:4d} | "
        f"After: {class_after[cls]:4d}"
    )

print("\nOutput dataset:", OUTPUT)
print("Dataset YAML:", yaml_path)
print("Annotation report:", report_path)
print("Annotation previews:", PREVIEWS)

if errors:

    print("\nWARNING: Some images failed.")

    for error in errors:
        print(error)

if total_removed_boxes > 0:

    print(
        "\nWARNING: Some bounding boxes "
        "fell outside the aligned image."
    )

    print(
        "Review before conducting "
        "comparative evaluation."
    )

print("\nALIGNED DATASET PREPARATION COMPLETE")
