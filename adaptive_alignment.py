
from pathlib import Path
import csv
import json
import time
import re

import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

REFERENCE_ROOT = BASE / "DeepPCB" / "PCBData"

VAL_IMAGES = BASE / "pcb_yolo" / "images" / "val"
VAL_LABELS = BASE / "pcb_yolo" / "labels" / "val"

OUTPUT = BASE / "adaptive_alignment_results"
ALIGNED_DIR = OUTPUT / "aligned_images"
MATRIX_DIR = OUTPUT / "transformation_matrices"

OUTPUT.mkdir(parents=True, exist_ok=True)
ALIGNED_DIR.mkdir(parents=True, exist_ok=True)
MATRIX_DIR.mkdir(parents=True, exist_ok=True)

MAX_ROTATION = 10.0
MAX_TRANSLATION_RATIO = 0.05

MIN_SCALE = 0.95
MAX_SCALE = 1.05
MAX_SHEAR = 0.05

MIN_OVERLAP = 0.90
MIN_GAIN = 0.0001

CRITERIA = (
    cv2.TERM_CRITERIA_EPS |
    cv2.TERM_CRITERIA_COUNT,
    150,
    1e-6
)

METHODS = {
    "EUCLIDEAN": cv2.MOTION_EUCLIDEAN,
    "AFFINE": cv2.MOTION_AFFINE
}


# ==========================================
# IMAGE SIMILARITY
# ==========================================

def similarity(a, b):

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    a -= a.mean()
    b -= b.mean()

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator < 1e-10:
        return 0.0

    return float(
        np.sum(a * b) / denominator
    )


# ==========================================
# FIND MATCHING REFERENCE
# ==========================================

def find_reference(image_path):

    match = re.fullmatch(
        r"(group\d+)_(\d+)_test",
        image_path.stem
    )

    if match is None:
        raise ValueError(
            f"Unexpected filename: {image_path.name}"
        )

    group, image_id = match.groups()

    folder = group.replace("group", "", 1)

    return (
        REFERENCE_ROOT /
        group /
        folder /
        f"{image_id}_temp.jpg"
    )


# ==========================================
# GEOMETRIC VALIDATION
# ==========================================

def validate_transform(warp, width, height):

    if not np.isfinite(warp).all():
        return False, "NON_FINITE_MATRIX"

    linear = warp[:, :2].astype(np.float64)

    determinant = np.linalg.det(linear)

    if determinant <= 0:
        return False, "INVALID_DETERMINANT"

    u, scales, vt = np.linalg.svd(linear)

    rotation_matrix = u @ vt

    rotation = np.degrees(
        np.arctan2(
            rotation_matrix[1, 0],
            rotation_matrix[0, 0]
        )
    )

    if abs(rotation) > MAX_ROTATION:
        return False, "EXCESS_ROTATION"

    center = np.array(
        [width / 2, height / 2]
    )

    displacement = (
        linear @ center +
        warp[:, 2] -
        center
    )

    if (
        abs(displacement[0]) >
        width * MAX_TRANSLATION_RATIO
        or
        abs(displacement[1]) >
        height * MAX_TRANSLATION_RATIO
    ):
        return False, "EXCESS_TRANSLATION"

    if (
        scales.min() < MIN_SCALE
        or scales.max() > MAX_SCALE
    ):
        return False, "INVALID_SCALE"

    col1 = linear[:, 0]
    col2 = linear[:, 1]

    denominator = (
        np.linalg.norm(col1) *
        np.linalg.norm(col2)
    )

    shear = abs(
        np.dot(col1, col2) / denominator
    )

    if shear > MAX_SHEAR:
        return False, "EXCESS_SHEAR"

    return True, "VALID"


# ==========================================
# ECC REGISTRATION
# ==========================================

def register_candidate(
    reference,
    inspected_gray,
    inspected_color,
    method,
    motion_type,
    baseline
):

    start = time.perf_counter()

    height, width = reference.shape

    warp = np.eye(
        2, 3,
        dtype=np.float32
    )

    result = {
        "method": method,
        "accepted": False,
        "reason": "",
        "similarity": None,
        "overlap": None,
        "warp": None,
        "image": None,
        "latency_ms": 0.0
    }

    try:

        ecc_score, warp = cv2.findTransformECC(
            reference,
            inspected_gray,
            warp,
            motion_type,
            CRITERIA,
            None,
            5
        )

        if not np.isfinite(ecc_score):
            result["reason"] = "INVALID_ECC_SCORE"
            return result

        valid, reason = validate_transform(
            warp, width, height
        )

        if not valid:
            result["reason"] = reason
            return result

        # Check valid image coverage

        mask = np.ones(
            inspected_gray.shape,
            dtype=np.float32
        )

        warped_mask = cv2.warpAffine(
            mask,
            warp,
            (width, height),
            flags=(
                cv2.INTER_LINEAR |
                cv2.WARP_INVERSE_MAP
            ),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        overlap = float(
            np.mean(warped_mask >= 0.999)
        )

        result["overlap"] = overlap

        if overlap < MIN_OVERLAP:
            result["reason"] = "LOW_OVERLAP"
            return result

        # Apply candidate transformation

        aligned = cv2.warpAffine(
            inspected_color,
            warp,
            (width, height),
            flags=(
                cv2.INTER_LINEAR |
                cv2.WARP_INVERSE_MAP
            ),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        aligned_gray = cv2.cvtColor(
            aligned,
            cv2.COLOR_BGR2GRAY
        )

        score = similarity(
            reference,
            aligned_gray
        )

        result["similarity"] = score

        gain = score - baseline

        if gain < MIN_GAIN:
            result["reason"] = (
                "INSUFFICIENT_CORRELATION_GAIN"
            )
            return result

        result["accepted"] = True
        result["reason"] = "ACCEPTED"
        result["warp"] = warp.copy()
        result["image"] = aligned

        return result

    except cv2.error:

        result["reason"] = "ECC_FAILED"

        return result

    finally:

        result["latency_ms"] = (
            time.perf_counter() - start
        ) * 1000


# ==========================================
# VALIDATION DATASET PROCESSING
# ==========================================

images = sorted([
    path for path in VAL_IMAGES.iterdir()
    if path.suffix.lower() in
    [".jpg", ".jpeg", ".png", ".bmp"]
])

if not images:
    raise RuntimeError("No validation images found.")

print("=" * 60)
print("ADAPTIVE PCB ALIGNMENT")
print("=" * 60)

print("Validation images:", len(images))

report = []
skipped = []

for index, image_path in enumerate(images, 1):

    try:

        reference_path = find_reference(
            image_path
        )

        label_path = (
            VAL_LABELS /
            f"{image_path.stem}.txt"
        )

        if not reference_path.exists():
            raise FileNotFoundError(
                reference_path
            )

        if not label_path.exists():
            raise FileNotFoundError(
                label_path
            )

        reference = cv2.imread(
            str(reference_path),
            cv2.IMREAD_GRAYSCALE
        )

        inspected = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if reference is None or inspected is None:
            raise ValueError("Image loading failed")

        inspected_gray = cv2.cvtColor(
            inspected,
            cv2.COLOR_BGR2GRAY
        )

        if reference.shape != inspected_gray.shape:
            raise ValueError(
                "Reference and test dimensions differ"
            )

        start = time.perf_counter()

        before = similarity(
            reference,
            inspected_gray
        )

        best = {
            "method": "ORIGINAL",
            "similarity": before,
            "warp": np.eye(
                2, 3,
                dtype=np.float32
            ),
            "image": inspected,
            "overlap": 1.0
        }

        candidates = {}

        for method, motion_type in METHODS.items():

            candidate = register_candidate(
                reference,
                inspected_gray,
                inspected,
                method,
                motion_type,
                before
            )

            candidates[method] = candidate

            if (
                candidate["accepted"]
                and candidate["similarity"] >
                best["similarity"]
            ):

                best = candidate

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        # Save selected image

        output_image = (
            ALIGNED_DIR /
            f"{image_path.stem}.png"
        )

        saved = cv2.imwrite(
            str(output_image),
            best["image"]
        )

        if not saved:
            raise IOError(
                f"Could not save {output_image}"
            )

        # ECC matrix maps reference coordinates
        # to inspected-image coordinates.
        #
        # Its inverse maps original inspected
        # coordinates to aligned-image coordinates.

        inverse_warp = cv2.invertAffineTransform(
            best["warp"]
        )

        matrix_data = {
            "image": image_path.name,
            "selected_method": best["method"],
            "reference_to_original":
                best["warp"].tolist(),
            "original_to_aligned":
                inverse_warp.tolist(),
            "image_width": reference.shape[1],
            "image_height": reference.shape[0]
        }

        matrix_path = (
            MATRIX_DIR /
            f"{image_path.stem}.json"
        )

        with matrix_path.open(
            "w", encoding="utf-8"
        ) as file:

            json.dump(
                matrix_data,
                file,
                indent=2
            )

        # Save diagnostic information

        euclidean = candidates["EUCLIDEAN"]
        affine = candidates["AFFINE"]

        report.append({

            "image": image_path.name,

            "selected_method": best["method"],

            "similarity_before": before,

            "similarity_after":
                best["similarity"],

            "similarity_gain":
                best["similarity"] - before,

            "selected_overlap":
                best["overlap"],

            "euclidean_similarity":
                euclidean["similarity"],

            "euclidean_status":
                euclidean["reason"],

            "euclidean_latency_ms":
                euclidean["latency_ms"],

            "affine_similarity":
                affine["similarity"],

            "affine_status":
                affine["reason"],

            "affine_latency_ms":
                affine["latency_ms"],

            "total_latency_ms":
                elapsed_ms

        })

    except (
        FileNotFoundError,
        ValueError,
        IOError,
        cv2.error
    ) as error:

        skipped.append({
            "image": image_path.name,
            "reason": str(error)
        })

        print(
            "SKIPPED:",
            image_path.name,
            "|",
            error
        )

    if index % 10 == 0 or index == len(images):

        print(
            f"Processed {index}/{len(images)}"
        )


# ==========================================
# SAVE EXPERIMENTAL REPORT
# ==========================================

if skipped:

    skipped_path = OUTPUT / "skipped_images.csv"

    with skipped_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["image", "reason"]
        )

        writer.writeheader()
        writer.writerows(skipped)


if not report:
    raise RuntimeError(
        "No image pairs processed successfully."
    )

csv_path = OUTPUT / "adaptive_alignment_report.csv"

with csv_path.open(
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
# FINAL STATISTICS
# ==========================================

print("\n" + "=" * 60)
print("ADAPTIVE ALIGNMENT SUMMARY")
print("=" * 60)

print("Total images:", len(images))
print("Processed images:", len(report))
print("Skipped images:", len(skipped))

for method in [
    "ORIGINAL",
    "EUCLIDEAN",
    "AFFINE"
]:

    count = sum(
        row["selected_method"] == method
        for row in report
    )

    print(f"{method} selected:", count)

mean_before = np.mean([
    row["similarity_before"]
    for row in report
])

mean_after = np.mean([
    row["similarity_after"]
    for row in report
])

mean_gain = np.mean([
    row["similarity_gain"]
    for row in report
])

degraded = sum(
    row["similarity_gain"] < 0
    for row in report
)

latencies = [
    row["total_latency_ms"]
    for row in report
]

print(f"\nMean similarity before: {mean_before:.8f}")
print(f"Mean similarity after:  {mean_after:.8f}")
print(f"Mean improvement:       {mean_gain:.8f}")

print("Images degraded:", degraded)

print(
    f"\nMean alignment latency: "
    f"{np.mean(latencies):.2f} ms"
)

print(
    f"Median alignment latency: "
    f"{np.median(latencies):.2f} ms"
)

print(
    f"P95 alignment latency: "
    f"{np.percentile(latencies, 95):.2f} ms"
)

print("\nReport:", csv_path)
print("Aligned images:", ALIGNED_DIR)
print("Transformation matrices:", MATRIX_DIR)

print("\nADAPTIVE ALIGNMENT COMPLETE")
