
from pathlib import Path
from collections import Counter

import csv
import json
import math

import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

SOURCE = BASE / "pcb_group_disjoint_yolo"

DISTORTED = BASE / "pcb_group_distorted_yolo"

OUTPUT = BASE / "pcb_rotation_only_yolo"

IMAGE_DIR = SOURCE / "images/val"

LABEL_DIR = SOURCE / "labels/val"

LEVELS = {
    "R1_mild": ("D1_mild", 3.0),
    "R2_moderate": ("D2_moderate", 7.0),
    "R3_severe": ("D3_severe", 12.0)
}

CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole"
}

EXPECTED_IMAGES = 200
EXPECTED_BOXES = 1185

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}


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
# DATASET VERIFICATION
# ==========================================

images = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in EXTENSIONS
])

if len(images) != EXPECTED_IMAGES:
    raise RuntimeError(
        f"Expected 200 images, found {len(images)}"
    )

source_groups = {
    p.stem.split("_")[0]
    for p in images
}

expected_groups = {
    "group44000",
    "group50600",
    "group77000"
}

if source_groups != expected_groups:
    raise RuntimeError(
        "Unexpected validation groups."
    )

source_boxes = 0

for path in images:

    label = LABEL_DIR / f"{path.stem}.txt"

    if not label.exists():
        raise FileNotFoundError(label)

    source_boxes += sum(
        bool(line.strip())
        for line in label.read_text(
            encoding="utf-8"
        ).splitlines()
    )

if source_boxes != EXPECTED_BOXES:

    raise RuntimeError(
        f"Expected {EXPECTED_BOXES} annotations, "
        f"found {source_boxes}"
    )


# ==========================================
# VERIFY ANGLE METADATA BEFORE GENERATION
# ==========================================

angles = {}

for level, (old_level, limit) in LEVELS.items():

    for path in images:

        metadata = (
            DISTORTED
            / old_level
            / "matrices"
            / f"{path.stem}.json"
        )

        if not metadata.exists():
            raise FileNotFoundError(metadata)

        data = json.loads(
            metadata.read_text(encoding="utf-8")
        )

        angle = float(data["angle_deg"])

        if (
            not math.isfinite(angle)
            or abs(angle) > limit + 1e-6
        ):
            raise RuntimeError(
                f"Invalid angle: {metadata}"
            )

        angles[(level, path.stem)] = angle

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}"
    )

OUTPUT.mkdir(parents=True)

print("=" * 70)
print("ROTATION-ONLY PCB DISTORTION GENERATION")
print("=" * 70)

print("Source images:", len(images))
print("Source annotations:", source_boxes)
print("Validation groups:", sorted(source_groups))
print("Matched rotation angles: VERIFIED")
print("Translation: 0")
print("Scale: 1.0")


# ==========================================
# TRANSFORM YOLO BOUNDING BOX
# ==========================================

def transform_box(values, matrix, w, h):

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
            f"Invalid annotation: {values}"
        )

    x1 = (xc - bw / 2) * w
    x2 = (xc + bw / 2) * w

    y1 = (yc - bh / 2) * h
    y2 = (yc + bh / 2) * h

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
    xmax = float(transformed[:, 0].max())

    ymin = float(transformed[:, 1].min())
    ymax = float(transformed[:, 1].max())

    cxmin = np.clip(xmin, 0, w)
    cxmax = np.clip(xmax, 0, w)

    cymin = np.clip(ymin, 0, h)
    cymax = np.clip(ymax, 0, h)

    clipped = (
        xmin < 0
        or ymin < 0
        or xmax > w
        or ymax > h
    )

    new_width = cxmax - cxmin
    new_height = cymax - cymin

    if new_width <= 0 or new_height <= 0:
        return None, clipped

    new_x = (cxmin + cxmax) / (2 * w)

    new_y = (cymin + cymax) / (2 * h)

    result = (
        f"{int(cls)} "
        f"{new_x:.8f} "
        f"{new_y:.8f} "
        f"{new_width / w:.8f} "
        f"{new_height / h:.8f}"
    )

    return result, clipped


# ==========================================
# GENERATE ROTATION-ONLY DATASETS
# ==========================================

summary_rows = []

for level, (old_level, limit) in LEVELS.items():

    print("\n" + "=" * 70)
    print("GENERATING:", level)
    print("Rotation range:", -limit, "to", limit)
    print("=" * 70)

    root = OUTPUT / level

    image_output = root / "images/val"
    label_output = root / "labels/val"
    matrix_output = root / "matrices"
    preview_output = root / "previews"

    for directory in [
        image_output,
        label_output,
        matrix_output,
        preview_output
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    total_retained = 0
    total_clipped = 0
    total_removed = 0

    class_counts = Counter()

    overlaps = []

    image_rows = []

    for index, path in enumerate(images, 1):

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise RuntimeError(
                f"Unreadable image: {path}"
            )

        h, w = image.shape[:2]

        if (h, w) != (640, 640):
            raise RuntimeError(
                f"Unexpected dimensions: {path}"
            )

        angle = angles[(level, path.stem)]

        # Rotation only.
        # No translation and no scaling.

        matrix = cv2.getRotationMatrix2D(
            ((w - 1) / 2, (h - 1) / 2),
            angle,
            1.0
        )

        rotated = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        valid_mask = cv2.warpAffine(
            np.ones(
                (h, w),
                dtype=np.float32
            ),
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        overlap = float(
            np.mean(valid_mask >= 0.999)
        )

        overlaps.append(overlap)

        source_label = (
            LABEL_DIR / f"{path.stem}.txt"
        )

        transformed_labels = []

        original_count = 0
        clipped_count = 0
        removed_count = 0

        for line in source_label.read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            values = list(
                map(float, line.split())
            )

            if len(values) != 5:
                raise RuntimeError(
                    f"Invalid label: {source_label}"
                )

            original_count += 1

            new_label, clipped = transform_box(
                values,
                matrix,
                w,
                h
            )

            if clipped:
                clipped_count += 1

            if new_label is None:

                removed_count += 1
                continue

            transformed_labels.append(new_label)

            class_counts[int(values[0])] += 1

        retained = len(transformed_labels)

        total_retained += retained
        total_clipped += clipped_count
        total_removed += removed_count

        output_image = (
            image_output / f"{path.stem}.png"
        )

        if not cv2.imwrite(
            str(output_image),
            rotated
        ):
            raise RuntimeError(
                f"Could not save: {output_image}"
            )

        output_label = (
            label_output / f"{path.stem}.txt"
        )

        output_label.write_text(
            "\n".join(transformed_labels)
            + ("\n" if transformed_labels else ""),
            encoding="utf-8"
        )

        metadata = {
            "image": path.name,
            "rotation_level": level,
            "matched_distortion_level": old_level,
            "angle_deg": angle,
            "translation_x": 0.0,
            "translation_y": 0.0,
            "scale": 1.0,
            "original_to_rotated":
                matrix.tolist(),
            "rotated_to_original":
                cv2.invertAffineTransform(
                    matrix
                ).tolist(),
            "valid_overlap": overlap
        }

        (matrix_output / f"{path.stem}.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8"
        )

        # Save visual verification previews.

        if index <= 10 or removed_count > 0:

            preview = rotated.copy()

            for line in transformed_labels:

                cls, xc, yc, bw, bh = map(
                    float,
                    line.split()
                )

                x1 = int((xc - bw / 2) * w)
                x2 = int((xc + bw / 2) * w)

                y1 = int((yc - bh / 2) * h)
                y2 = int((yc + bh / 2) * h)

                cv2.rectangle(
                    preview,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    1
                )

                cv2.putText(
                    preview,
                    CLASS_NAMES[int(cls)],
                    (x1, max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (0, 255, 0),
                    1
                )

            cv2.imwrite(
                str(
                    preview_output
                    / f"{path.stem}.png"
                ),
                preview
            )

        image_rows.append({
            "image": path.name,
            "angle_deg": angle,
            "original_boxes": original_count,
            "retained_boxes": retained,
            "clipped_boxes": clipped_count,
            "removed_boxes": removed_count,
            "valid_overlap": overlap
        })

        if index % 20 == 0:
            print(
                f"Processed {index}/{len(images)}"
            )

    if total_retained + total_removed != EXPECTED_BOXES:
        raise RuntimeError(
            "Annotation count mismatch."
        )

    if any(
        class_counts[c] == 0
        for c in CLASS_NAMES
    ):
        raise RuntimeError(
            f"Missing defect class: {level}"
        )

    # Evaluation-only dataset YAML.

    yaml_text = (
        f"path: {root.as_posix()}\n"
        "train: images/val\n"
        "val: images/val\n"
        "nc: 6\n"
        "names:\n"
    )

    for cls, name in CLASS_NAMES.items():
        yaml_text += f"  {cls}: {name}\n"

    (root / "data.yaml").write_text(
        yaml_text,
        encoding="utf-8"
    )

    save_csv(
        root / "rotation_report.csv",
        image_rows
    )

    mean_overlap = float(
        np.mean(overlaps)
    )

    summary_rows.append({
        "level": level,
        "images": len(images),
        "original_boxes": EXPECTED_BOXES,
        "retained_boxes": total_retained,
        "clipped_boxes": total_clipped,
        "removed_boxes": total_removed,
        "mean_valid_overlap": mean_overlap
    })

    print("\nROTATION SUMMARY")

    print("Images:", len(images))

    print("Original boxes:", EXPECTED_BOXES)

    print("Retained boxes:", total_retained)

    print("Clipped boxes:", total_clipped)

    print("Removed boxes:", total_removed)

    print(
        f"Mean valid overlap: "
        f"{mean_overlap:.4f}"
    )

    print("\nClass distribution:")

    for cls, name in CLASS_NAMES.items():

        print(
            f"{name:12s}: "
            f"{class_counts[cls]}"
        )


# ==========================================
# FINAL REPORT
# ==========================================

save_csv(
    OUTPUT / "rotation_summary.csv",
    summary_rows
)

print("\n" + "=" * 75)
print("FINAL ROTATION-ONLY DATASET SUMMARY")
print("=" * 75)

print(
    f"{'Level':18s}"
    f"{'Images':>9s}"
    f"{'Retained':>12s}"
    f"{'Clipped':>11s}"
    f"{'Removed':>11s}"
    f"{'Overlap':>11s}"
)

for row in summary_rows:

    print(
        f"{row['level']:18s}"
        f"{row['images']:9d}"
        f"{row['retained_boxes']:12d}"
        f"{row['clipped_boxes']:11d}"
        f"{row['removed_boxes']:11d}"
        f"{row['mean_valid_overlap']:11.4f}"
    )

print(
    "\nTotal generated images:",
    sum(r["images"] for r in summary_rows)
)

print("Matched angles: VERIFIED")
print("Translation: 0")
print("Scale: 1.0")

print("Output directory:", OUTPUT)

print(
    "Summary:",
    OUTPUT / "rotation_summary.csv"
)

print(
    "\nNote: Rotation still introduces "
    "interpolation and boundary cropping."
)

print(
    "Generated YAML files are for evaluation only."
)

print("\nROTATION-ONLY GENERATION COMPLETE")
