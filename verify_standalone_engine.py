from pathlib import Path
from collections import Counter
import csv
import json
import sys
import subprocess

import cv2
import numpy as np
import psutil
import os

from pcb_inference_engine import (
    PCBInferenceEngine,
    CLASS_NAMES,
    calculate_iou,
    draw_detections
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

IMAGE_DIR = (
    BASE
    / "pcb_group_disjoint_yolo/images/val"
)

MODEL_DIR = (
    BASE / "onnx_export_results"
)

MANIFEST = (
    BASE
    / "cpu_inference_benchmark"
    / "benchmark_manifest.csv"
)

OUTPUT = (
    BASE / "standalone_engine_results"
)

RESOLUTIONS = [640, 800, 960]

CPU_THREADS = 4

CONFIDENCE = 0.25

NMS_IOU = 0.7

MAX_DET = 300

WARMUP = 10

EXPECTED_IMAGES = 50

PROCESS = psutil.Process(os.getpid())


# ==========================================
# UTILITIES
# ==========================================

def model_path(size):

    return (
        MODEL_DIR
        / f"M2_FP32_{size}.onnx"
    )


def save_csv(path, rows):

    if not rows:
        return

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


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def memory_mib():

    return (
        PROCESS.memory_info().rss
        / (1024 ** 2)
    )


def load_images():

    with MANIFEST.open(
        encoding="utf-8-sig"
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    names = [
        row["image"]
        for row in rows
    ]

    if (
        len(names) != EXPECTED_IMAGES
        or len(set(names)) != EXPECTED_IMAGES
    ):

        raise RuntimeError(
            "Invalid benchmark manifest."
        )

    images = []

    for name in names:

        if Path(name).name != name:

            raise RuntimeError(
                "Invalid image filename."
            )

        image = cv2.imread(
            str(IMAGE_DIR / name)
        )

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {name}"
            )

        images.append(
            (name, image)
        )

    return images


# ==========================================
# REFERENCE ULTRALYTICS PREDICTIONS
# ==========================================

def generate_reference(size):

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(
        CPU_THREADS
    )

    torch.set_num_interop_threads(1)

    cv2.setNumThreads(1)

    images = load_images()

    model = YOLO(
        str(model_path(size)),
        task="detect"
    )

    records = {}

    print(
        f"\nULTRALYTICS REFERENCE: {size}"
    )

    for index, (name, image) in enumerate(
        images, 1
    ):

        result = model.predict(
            source=image,
            imgsz=size,
            device="cpu",
            batch=1,
            conf=CONFIDENCE,
            iou=NMS_IOU,
            max_det=MAX_DET,
            rect=False,
            augment=False,
            agnostic_nms=False,
            verbose=False,
            save=False
        )[0]

        boxes = (
            result.boxes.xyxy
            .cpu().numpy()
        )

        scores = (
            result.boxes.conf
            .cpu().numpy()
        )

        classes = (
            result.boxes.cls
            .cpu().numpy()
        )

        detections = np.column_stack(
            (boxes, scores, classes)
        )

        records[name] = (
            detections.tolist()
        )

        if index % 10 == 0:

            print(
                f"Reference: {index}/{len(images)}"
            )

    save_json(
        OUTPUT / f"reference_{size}.json",
        records
    )

    print(
        f"REFERENCE {size} COMPLETE"
    )


# ==========================================
# DETECTION MATCHING
# ==========================================

def compare_detections(
    reference,
    standalone
):

    reference = np.asarray(
        reference,
        dtype=np.float32
    ).reshape(-1, 6)

    standalone = np.asarray(
        standalone,
        dtype=np.float32
    ).reshape(-1, 6)

    used = set()

    matched = 0

    iou_values = []

    confidence_errors = []

    coordinate_errors = []

    order = np.argsort(
        -reference[:, 4]
    )

    for ref_index in order:

        ref = reference[ref_index]

        candidates = [

            index

            for index in range(len(standalone))

            if index not in used

            and int(standalone[index, 5])
            == int(ref[5])
        ]

        if not candidates:
            continue

        ious = calculate_iou(
            ref[:4],
            standalone[candidates, :4]
        )

        best_local = int(
            np.argmax(ious)
        )

        best_iou = float(
            ious[best_local]
        )

        if best_iou < 0.99:
            continue

        best_index = (
            candidates[best_local]
        )

        candidate = standalone[
            best_index
        ]

        score_error = abs(
            float(ref[4])
            - float(candidate[4])
        )

        used.add(best_index)

        matched += 1

        iou_values.append(best_iou)

        confidence_errors.append(
            score_error
        )

        coordinate_errors.append(
            float(
                np.max(
                    np.abs(
                        ref[:4]
                        - candidate[:4]
                    )
                )
            )
        )

    unmatched_reference = (
        len(reference) - matched
    )

    unmatched_standalone = (
        len(standalone) - matched
    )

    max_score_error = (
        max(confidence_errors)
        if confidence_errors
        else 0.0
    )

    passed = (
        unmatched_reference == 0
        and unmatched_standalone == 0
        and max_score_error <= 0.001
    )

    return {

        "reference_detections":
            len(reference),

        "standalone_detections":
            len(standalone),

        "matched_detections":
            matched,

        "unmatched_reference":
            unmatched_reference,

        "unmatched_standalone":
            unmatched_standalone,

        "mean_matched_iou":
            float(np.mean(iou_values))
            if iou_values else None,

        "min_matched_iou":
            min(iou_values)
            if iou_values else None,

        "max_confidence_error":
            max_score_error,

        "max_coordinate_error_px":
            max(coordinate_errors)
            if coordinate_errors else 0.0,

        "verification_pass":
            passed
    }


# ==========================================
# STANDALONE WORKER
# ==========================================

def benchmark_engine(size):

    if (
        "torch" in sys.modules
        or "ultralytics" in sys.modules
    ):

        raise RuntimeError(
            "Unexpected framework import."
        )

    images = load_images()

    references = load_json(
        OUTPUT / f"reference_{size}.json"
    )

    preview_dir = (
        OUTPUT / f"previews_{size}"
    )

    preview_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline_rss = memory_mib()

    engine = PCBInferenceEngine(
        model_path(size),
        threads=CPU_THREADS,
        confidence=CONFIDENCE,
        iou_threshold=NMS_IOU,
        max_det=MAX_DET
    )

    print(
        f"\nSTANDALONE ENGINE: {size}"
    )

    print("Performing warmup...")

    for index in range(WARMUP):

        engine.predict(
            images[index][1]
        )

    sampled_peak = max(
        baseline_rss,
        memory_mib()
    )

    rows = []

    class_counts = Counter()

    for index, (name, image) in enumerate(
        images, 1
    ):

        detections, timing = (
            engine.predict(image)
        )

        sampled_peak = max(
            sampled_peak,
            memory_mib()
        )

        verification = compare_detections(
            references[name],
            detections
        )

        for detection in detections:

            cls = int(detection[5])

            class_counts[
                CLASS_NAMES[cls]
            ] += 1

        rows.append({

            "resolution": size,

            "image": name,

            **timing,

            **verification
        })

        # Save sample images or mismatches.
        # Visualization is outside timing.

        if (
            index <= 5
            or not verification[
                "verification_pass"
            ]
        ):

            preview = draw_detections(
                image,
                detections
            )

            cv2.imwrite(
                str(
                    preview_dir
                    / f"{Path(name).stem}.png"
                ),
                preview
            )

        if index % 10 == 0:

            print(

                f"Processed {index}/{len(images)}"

                f" | Mean total: "

                f"{np.mean([r['total_ms'] for r in rows]):.2f} ms"
            )

    total_times = np.array([
        row["total_ms"]
        for row in rows
    ])

    mean_total = float(
        total_times.mean()
    )

    summary = {

        "resolution": size,

        "images": len(rows),

        "mean_preprocess_ms":
            float(np.mean([
                r["preprocess_ms"]
                for r in rows
            ])),

        "mean_inference_ms":
            float(np.mean([
                r["inference_ms"]
                for r in rows
            ])),

        "mean_postprocess_ms":
            float(np.mean([
                r["postprocess_ms"]
                for r in rows
            ])),

        "mean_total_ms":
            mean_total,

        "median_total_ms":
            float(np.median(total_times)),

        "p95_total_ms":
            float(np.percentile(
                total_times, 95
            )),

        "estimated_detection_fps":
            1000 / max(mean_total, 1e-12),

        "reference_detections":
            sum(
                r["reference_detections"]
                for r in rows
            ),

        "standalone_detections":
            sum(
                r["standalone_detections"]
                for r in rows
            ),

        "matched_detections":
            sum(
                r["matched_detections"]
                for r in rows
            ),

        "unmatched_reference":
            sum(
                r["unmatched_reference"]
                for r in rows
            ),

        "unmatched_standalone":
            sum(
                r["unmatched_standalone"]
                for r in rows
            ),

        "verified_images":
            sum(
                r["verification_pass"]
                for r in rows
            ),

        "sampled_peak_rss_mib":
            sampled_peak,

        "baseline_rss_mib":
            baseline_rss
    }

    save_csv(
        OUTPUT / f"per_image_{size}.csv",
        rows
    )

    save_json(
        OUTPUT / f"summary_{size}.json",
        summary
    )

    save_json(
        OUTPUT / f"class_counts_{size}.json",
        dict(class_counts)
    )

    print("\nVERIFICATION SUMMARY")

    print(
        "Reference detections:",
        summary["reference_detections"]
    )

    print(
        "Standalone detections:",
        summary["standalone_detections"]
    )

    print(
        "Matched detections:",
        summary["matched_detections"]
    )

    print(
        "Unmatched reference:",
        summary["unmatched_reference"]
    )

    print(
        "Unmatched standalone:",
        summary["unmatched_standalone"]
    )

    print(
        f"Verified images: "
        f"{summary['verified_images']}/{len(rows)}"
    )

    print(
        f"Mean detection latency: "
        f"{mean_total:.2f} ms"
    )

    print(
        f"Estimated detection FPS: "
        f"{summary['estimated_detection_fps']:.2f}"
    )

    print(
        f"Sampled process RSS: "
        f"{sampled_peak:.2f} MiB"
    )

    print(
        f"STANDALONE {size} COMPLETE"
    )


# ==========================================
# FRESH WORKER PROCESS
# ==========================================

def run_worker(mode, size):

    env = os.environ.copy()

    env["OMP_NUM_THREADS"] = str(
        CPU_THREADS
    )

    env["MKL_NUM_THREADS"] = str(
        CPU_THREADS
    )

    env["OPENBLAS_NUM_THREADS"] = "1"

    subprocess.run(

        [
            sys.executable,

            str(Path(__file__).resolve()),

            "--worker",

            mode,

            str(size)
        ],

        env=env,

        check=True
    )


# ==========================================
# MAIN CONTROLLER
# ==========================================

def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)

    print(
        "STANDALONE PCB INFERENCE "
        "ENGINE VERIFICATION"
    )

    print("=" * 75)

    print("Resolutions:", RESOLUTIONS)

    print("CPU threads:", CPU_THREADS)

    print("Confidence:", CONFIDENCE)

    print("NMS IoU:", NMS_IOU)

    print("Benchmark images:", EXPECTED_IMAGES)

    for size in RESOLUTIONS:

        if not model_path(size).exists():

            raise FileNotFoundError(
                model_path(size)
            )

    for size in RESOLUTIONS:

        run_worker(
            "reference",
            size
        )

    for size in RESOLUTIONS:

        run_worker(
            "standalone",
            size
        )

    results = [

        load_json(
            OUTPUT / f"summary_{size}.json"
        )

        for size in RESOLUTIONS
    ]

    save_csv(
        OUTPUT / "standalone_summary.csv",
        results
    )

    print("\n" + "=" * 105)

    print(
        "FINAL STANDALONE ENGINE COMPARISON"
    )

    print("=" * 105)

    print(

        f"{'Size':8s}"

        f"{'Pre ms':>10s}"

        f"{'Infer ms':>12s}"

        f"{'Post ms':>11s}"

        f"{'Total ms':>12s}"

        f"{'FPS':>10s}"

        f"{'RSS MiB':>12s}"

        f"{'Verified':>12s}"
    )

    for row in results:

        print(

            f"{row['resolution']:8d}"

            f"{row['mean_preprocess_ms']:10.2f}"

            f"{row['mean_inference_ms']:12.2f}"

            f"{row['mean_postprocess_ms']:11.2f}"

            f"{row['mean_total_ms']:12.2f}"

            f"{row['estimated_detection_fps']:10.2f}"

            f"{row['sampled_peak_rss_mib']:12.2f}"

            f"{row['verified_images']:8d}"
            f"/{EXPECTED_IMAGES}"
        )

    all_passed = all(

        row["verified_images"]
        == EXPECTED_IMAGES

        for row in results
    )

    print("\nOutput directory:", OUTPUT)

    print("Total reference images: 150")

    print("Total standalone images: 150")

    print("Fresh worker processes: 6")

    print("\nIMPORTANT LIMITATIONS:")

    print(

        "Verification checks agreement with "
        "Ultralytics, not ground-truth accuracy."
    )

    print(

        "Confidence 0.25 is provisional and "
        "not an optimized operating threshold."
    )

    print(

        "No defect detected does not certify "
        "that a PCB is electrically fault-free."
    )

    print(

        "Timing includes preprocessing, inference "
        "and NMS, but excludes acquisition and drawing."
    )

    print(

        "Memory includes 50 preloaded images "
        "and Python runtime overhead."
    )

    if all_passed:

        print(
            "\nSTANDALONE ENGINE "
            "VERIFICATION COMPLETE"
        )

    else:

        print(
            "\nSTANDALONE ENGINE COMPLETE "
            "- DETECTION REVIEW REQUIRED"
        )


if __name__ == "__main__":

    if (
        len(sys.argv) == 4
        and sys.argv[1] == "--worker"
    ):

        mode = sys.argv[2]

        size = int(sys.argv[3])

        if mode == "reference":

            generate_reference(size)

        elif mode == "standalone":

            benchmark_engine(size)

        else:

            raise ValueError(mode)

    else:

        main()