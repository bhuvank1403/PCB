from pathlib import Path
from time import perf_counter

import csv
import json
import os
import sys
import hashlib
import subprocess

import cv2
import numpy as np
import psutil
import onnxruntime as ort


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

FP32_DIR = BASE / "onnx_export_results"
INT8_DIR = BASE / "onnx_int8_results"

DATASET_ROOT = BASE / "pcb_group_disjoint_yolo"

DATASET = DATASET_ROOT / "data.yaml"

IMAGE_DIR = DATASET_ROOT / "images/val"

MANIFEST = (
    BASE
    / "cpu_inference_benchmark"
    / "benchmark_manifest.csv"
)

OUTPUT = BASE / "fp32_int8_comparison"

RESOLUTIONS = [640, 800, 960]

PRECISIONS = ["FP32", "INT8"]

CPU_THREADS = 4

WARMUP_ITERATIONS = 10

BENCHMARK_IMAGES = 50

EXPECTED_VAL_IMAGES = 200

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

PROCESS = psutil.Process(os.getpid())

# Preliminary engineering acceptance criteria.

MAX_MAP_LOSS_PP = 2.0
MAX_RECALL_LOSS_PP = 2.0
MAX_CRITICAL_AP_LOSS_PP = 2.0

MIN_SIZE_REDUCTION_PCT = 50.0


# ==========================================
# GENERAL UTILITIES
# ==========================================

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):
    with path.open(
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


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


def model_path(precision, size):

    if precision == "FP32":

        return (
            FP32_DIR
            / f"M2_FP32_{size}.onnx"
        )

    if precision == "INT8":

        return (
            INT8_DIR
            / f"M2_INT8_QDQ_{size}.onnx"
        )

    raise ValueError(
        f"Unknown precision: {precision}"
    )


# ==========================================
# ENVIRONMENT VERIFICATION
# ==========================================

def verify_environment():

    print("=" * 75)
    print("ONNX FP32 VS INT8 COMPARISON")
    print("=" * 75)

    required = [
        DATASET,
        IMAGE_DIR,
        MANIFEST,

        FP32_DIR
        / "onnx_export_summary.csv",

        INT8_DIR
        / "int8_quantization_summary.csv",

        INT8_DIR
        / "calibration_manifest.csv"
    ]

    for size in RESOLUTIONS:

        for precision in PRECISIONS:

            required.append(
                model_path(precision, size)
            )

    for path in required:

        if not path.exists():
            raise FileNotFoundError(path)

    fp32_rows = read_csv(
        FP32_DIR
        / "onnx_export_summary.csv"
    )

    int8_rows = read_csv(
        INT8_DIR
        / "int8_quantization_summary.csv"
    )

    fp32_lookup = {
        int(row["resolution"]): row
        for row in fp32_rows
    }

    int8_lookup = {
        int(row["resolution"]): row
        for row in int8_rows
    }

    for size in RESOLUTIONS:

        fp32_path = model_path("FP32", size)

        int8_path = model_path("INT8", size)

        fp32_hash = sha256(fp32_path)

        int8_hash = sha256(int8_path)

        if (
            fp32_hash
            != fp32_lookup[size]["onnx_sha256"]
        ):

            raise RuntimeError(
                f"FP32 hash mismatch: {size}"
            )

        if (
            fp32_hash
            != int8_lookup[size]["fp32_sha256"]
        ):

            raise RuntimeError(
                f"Quantization source mismatch: {size}"
            )

        if (
            int8_hash
            != int8_lookup[size]["int8_sha256"]
        ):

            raise RuntimeError(
                f"INT8 hash mismatch: {size}"
            )

        if (
            int(int8_lookup[size]["finite_checks"])
            != 5
        ):

            raise RuntimeError(
                f"INT8 verification incomplete: {size}"
            )

    calibration = read_csv(
        INT8_DIR / "calibration_manifest.csv"
    )

    if len(calibration) != 100:

        raise RuntimeError(
            "Expected 100 calibration images."
        )

    if any(
        row["split"] != "train"
        for row in calibration
    ):

        raise RuntimeError(
            "Non-training calibration image found."
        )

    val_images = [

        path for path in IMAGE_DIR.iterdir()

        if path.suffix.lower() in EXTENSIONS
    ]

    if len(val_images) != EXPECTED_VAL_IMAGES:

        raise RuntimeError(
            "Unexpected validation image count."
        )

    val_groups = {

        path.stem.split("_")[0]

        for path in val_images
    }

    calibration_groups = {

        row["group"]

        for row in calibration
    }

    if calibration_groups & val_groups:

        raise RuntimeError(
            "Calibration-validation group overlap."
        )

    if (
        "CPUExecutionProvider"
        not in ort.get_available_providers()
    ):

        raise RuntimeError(
            "ONNX CPU provider unavailable."
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("ONNX Runtime:", ort.__version__)

    print(
        "Available providers:",
        ort.get_available_providers()
    )

    print("FP32 model hashes: VERIFIED")
    print("INT8 model hashes: VERIFIED")
    print("Quantization source identity: VERIFIED")

    print("Calibration images:", len(calibration))

    print("Calibration-validation group overlap: 0")

    print("Validation images:", len(val_images))

    print("Resolutions:", RESOLUTIONS)

    print("Precisions:", PRECISIONS)

    print("Batch size: 1")

    print("Runtime CPU threads:", CPU_THREADS)

    print(
        "Standalone runtime benchmark:",
        "No PyTorch or Ultralytics imports"
    )


# ==========================================
# LOAD IDENTICAL BENCHMARK IMAGES
# ==========================================

def load_benchmark_images():

    manifest = read_csv(MANIFEST)

    names = [
        row["image"]
        for row in manifest
    ]

    if len(names) != BENCHMARK_IMAGES:

        raise RuntimeError(
            "Incorrect benchmark manifest size."
        )

    if len(set(names)) != BENCHMARK_IMAGES:

        raise RuntimeError(
            "Duplicate benchmark image names."
        )

    images = []

    for name in names:

        if Path(name).name != name:

            raise RuntimeError(
                "Invalid benchmark image filename."
            )

        image = cv2.imread(
            str(IMAGE_DIR / name)
        )

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {name}"
            )

        if image.shape[:2] != (640, 640):

            raise RuntimeError(
                f"Unexpected image shape: {name}"
            )

        images.append(
            (name, image)
        )

    return images


# ==========================================
# IDENTICAL PREPROCESSING
# ==========================================

def preprocess(image, size):

    resized = cv2.resize(
        image,
        (size, size),
        interpolation=cv2.INTER_LINEAR
    )

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    tensor = np.ascontiguousarray(

        rgb.transpose(2, 0, 1),

        dtype=np.float32
    )

    tensor /= 255.0

    return tensor[None, ...]


# ==========================================
# ACCURACY EVALUATION WORKER
# ==========================================

def evaluate_accuracy(precision, size):

    # These imports are intentionally local.
    # The raw runtime worker does not use them.

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)

    cv2.setNumThreads(1)

    path = model_path(precision, size)

    print("\n" + "=" * 75)

    print(
        f"ACCURACY EVALUATION: "
        f"{precision} | {size}"
    )

    print("=" * 75)

    model = YOLO(
        str(path),
        task="detect"
    )

    metrics = model.val(

        data=str(DATASET),

        split="val",

        imgsz=size,

        batch=1,

        conf=0.001,

        iou=0.7,

        device="cpu",

        workers=0,

        rect=False,

        augment=False,

        max_det=300,

        seed=42,

        plots=True,

        project=str(
            OUTPUT / "validation_runs"
        ),

        name=f"{precision}_{size}",

        exist_ok=True,

        verbose=True
    )

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)

    summary = {

        "precision_format": precision,

        "resolution": size,

        "images": EXPECTED_VAL_IMAGES,

        "precision": p,

        "recall": r,

        "f1_from_mean_precision_recall":

            2 * p * r
            / max(p + r, 1e-12),

        "mAP50":
            float(metrics.box.map50),

        "mAP50_95":
            float(metrics.box.map)
    }

    per_class = []

    for index, cls in enumerate(
        metrics.box.ap_class_index
    ):

        cls = int(cls)

        cp, cr, ap50, ap = (
            metrics.box.class_result(index)
        )

        per_class.append({

            "precision_format": precision,

            "resolution": size,

            "class": CLASS_NAMES[cls],

            "precision": float(cp),

            "recall": float(cr),

            "mAP50": float(ap50),

            "mAP50_95": float(ap)
        })

    if len(per_class) != 6:

        raise RuntimeError(
            "Incomplete per-class evaluation."
        )

    save_json(

        OUTPUT
        / f"accuracy_{precision}_{size}.json",

        {
            "summary": summary,
            "per_class": per_class
        }
    )

    print("\nACCURACY EVALUATION COMPLETE")

    print(
        f"Precision: {p * 100:.2f}%"
    )

    print(
        f"Recall: {r * 100:.2f}%"
    )

    print(
        f"mAP50: "
        f"{summary['mAP50'] * 100:.2f}%"
    )

    print(
        f"mAP50-95: "
        f"{summary['mAP50_95'] * 100:.2f}%"
    )


# ==========================================
# CREATE ONNX CPU SESSION
# ==========================================

def create_session(path):

    options = ort.SessionOptions()

    options.intra_op_num_threads = (
        CPU_THREADS
    )

    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(

        str(path),

        sess_options=options,

        providers=["CPUExecutionProvider"]
    )

    return session


# ==========================================
# STANDALONE RUNTIME BENCHMARK
# ==========================================

def benchmark_runtime(precision, size):

    cv2.setNumThreads(1)

    # Confirm the lightweight worker does
    # not import the training frameworks.

    if (
        "torch" in sys.modules
        or "ultralytics" in sys.modules
    ):

        raise RuntimeError(
            "Unexpected training-framework import."
        )

    print("\n" + "=" * 75)

    print(
        f"STANDALONE RUNTIME: "
        f"{precision} | {size}"
    )

    print("=" * 75)

    images = load_benchmark_images()

    path = model_path(precision, size)

    baseline_memory = memory_mib()

    start = perf_counter()

    session = create_session(path)

    initialization_ms = (
        perf_counter() - start
    ) * 1000

    input_info = session.get_inputs()[0]

    output_info = session.get_outputs()[0]

    input_name = input_info.name

    output_name = output_info.name

    expected_predictions = sum(

        (size // stride) ** 2

        for stride in [8, 16, 32]
    )

    expected_shape = (
        1,
        10,
        expected_predictions
    )

    if list(input_info.shape) != [
        1, 3, size, size
    ]:

        raise RuntimeError(
            "Unexpected model input shape."
        )

    if input_info.type != "tensor(float)":

        raise RuntimeError(
            "Unexpected external input type."
        )

    print(
        "Execution providers:",
        session.get_providers()
    )

    print(
        "ORT intra-op threads:",
        session.get_session_options()
        .intra_op_num_threads
    )

    print(
        "Initialization:",
        f"{initialization_ms:.2f} ms"
    )

    print("Input shape:", input_info.shape)

    print("Output shape:", output_info.shape)

    print("PyTorch imported: NO")
    print("Ultralytics imported: NO")

    def forward(x):

        return session.run(

            [output_name],

            {input_name: x}

        )[0]

    # ======================================
    # INITIALIZATION INFERENCE
    # ======================================

    initial = forward(

        preprocess(
            images[0][1],
            size
        )
    )

    if initial.shape != expected_shape:

        raise RuntimeError(
            "Unexpected inference output shape."
        )

    if initial.dtype != np.float32:

        raise RuntimeError(
            "Unexpected external output precision."
        )

    if not np.isfinite(initial).all():

        raise RuntimeError(
            "Non-finite initial output."
        )

    del initial

    # ======================================
    # WARMUP
    # ======================================

    print("\nPerforming warmup...")

    for index in range(WARMUP_ITERATIONS):

        output = forward(

            preprocess(

                images[index][1],

                size
            )
        )

        del output

    warm_memory = memory_mib()

    sampled_peak = max(

        baseline_memory,

        warm_memory
    )

    print("Warmup complete.")

    # ======================================
    # TIMED INFERENCE
    # ======================================

    rows = []

    for index, (name, image) in enumerate(
        images, 1
    ):

        total_start = perf_counter()

        pre_start = perf_counter()

        x = preprocess(
            image,
            size
        )

        preprocess_ms = (

            perf_counter() - pre_start

        ) * 1000

        infer_start = perf_counter()

        prediction = forward(x)

        inference_ms = (

            perf_counter() - infer_start

        ) * 1000

        total_ms = (

            perf_counter() - total_start

        ) * 1000

        # Validation is outside the timed region.

        if prediction.shape != expected_shape:

            raise RuntimeError(
                "Inference output shape changed."
            )

        if not np.isfinite(prediction).all():

            raise RuntimeError(
                "Non-finite inference output."
            )

        rss = memory_mib()

        sampled_peak = max(

            sampled_peak,

            rss
        )

        rows.append({

            "precision_format": precision,

            "resolution": size,

            "threads": CPU_THREADS,

            "image": name,

            "preprocess_ms":
                preprocess_ms,

            "raw_inference_ms":
                inference_ms,

            "preprocess_plus_inference_ms":
                total_ms,

            "rss_mib":
                rss
        })

        del prediction
        del x

        if index % 10 == 0:

            mean = np.mean([

                row["raw_inference_ms"]

                for row in rows
            ])

            print(

                f"Processed {index}/{len(images)}"

                f" | Mean inference: "

                f"{mean:.2f} ms"
            )

    # ======================================
    # STATISTICAL SUMMARY
    # ======================================

    inference = np.array([

        row["raw_inference_ms"]

        for row in rows
    ])

    preprocessing = np.array([

        row["preprocess_ms"]

        for row in rows
    ])

    total = np.array([

        row["preprocess_plus_inference_ms"]

        for row in rows
    ])

    summary = {

        "precision_format": precision,

        "resolution": size,

        "threads": CPU_THREADS,

        "images": len(rows),

        "model_size_mb":
            path.stat().st_size / 1e6,

        "initialization_ms":
            initialization_ms,

        "mean_preprocess_ms":
            float(preprocessing.mean()),

        "mean_inference_ms":
            float(inference.mean()),

        "median_inference_ms":
            float(np.median(inference)),

        "p95_inference_ms":
            float(np.percentile(inference, 95)),

        "std_inference_ms":
            float(inference.std()),

        "mean_preprocess_inference_ms":
            float(total.mean()),

        "p95_preprocess_inference_ms":
            float(np.percentile(total, 95)),

        "estimated_pre_nms_fps":
            1000 / max(float(total.mean()), 1e-12),

        "baseline_rss_mib":
            baseline_memory,

        "warm_rss_mib":
            warm_memory,

        "sampled_peak_rss_mib":
            sampled_peak,

        "rss_increase_mib":
            sampled_peak - baseline_memory
    }

    save_json(

        OUTPUT
        / f"runtime_{precision}_{size}.json",

        {

            "summary": summary,

            "per_image": rows
        }
    )

    print("\nSTANDALONE RUNTIME SUMMARY")

    print(

        f"Mean inference: "

        f"{summary['mean_inference_ms']:.2f} ms"
    )

    print(

        f"Median inference: "

        f"{summary['median_inference_ms']:.2f} ms"
    )

    print(

        f"P95 inference: "

        f"{summary['p95_inference_ms']:.2f} ms"
    )

    print(

        f"Preprocessing + inference: "

        f"{summary['mean_preprocess_inference_ms']:.2f} ms"
    )

    print(

        f"Estimated pre-NMS FPS: "

        f"{summary['estimated_pre_nms_fps']:.2f}"
    )

    print(

        f"Sampled peak process RSS: "

        f"{sampled_peak:.2f} MiB"
    )

    print(

        f"RSS increase: "

        f"{summary['rss_increase_mib']:.2f} MiB"
    )

    print("\nSTANDALONE RUNTIME COMPLETE")


# ==========================================
# FRESH PROCESS EXECUTION
# ==========================================

def run_worker(mode, precision, size):

    env = os.environ.copy()

    env["OMP_NUM_THREADS"] = str(
        CPU_THREADS
    )

    env["MKL_NUM_THREADS"] = str(
        CPU_THREADS
    )

    env["OPENBLAS_NUM_THREADS"] = "1"

    command = [

        sys.executable,

        str(Path(__file__).resolve()),

        "--worker",

        mode,

        precision,

        str(size)
    ]

    subprocess.run(

        command,

        env=env,

        check=True
    )


# ==========================================
# COLLECT EXPERIMENT RESULTS
# ==========================================

def collect_results():

    accuracy_rows = []

    class_rows = []

    runtime_rows = []

    image_rows = []

    for size in RESOLUTIONS:

        for precision in PRECISIONS:

            accuracy = load_json(

                OUTPUT
                / f"accuracy_{precision}_{size}.json"
            )

            runtime = load_json(

                OUTPUT
                / f"runtime_{precision}_{size}.json"
            )

            accuracy_rows.append(
                accuracy["summary"]
            )

            class_rows.extend(
                accuracy["per_class"]
            )

            runtime_rows.append(
                runtime["summary"]
            )

            image_rows.extend(
                runtime["per_image"]
            )

    save_csv(
        OUTPUT / "accuracy_summary.csv",
        accuracy_rows
    )

    save_csv(
        OUTPUT / "accuracy_per_class.csv",
        class_rows
    )

    save_csv(
        OUTPUT / "runtime_summary.csv",
        runtime_rows
    )

    save_csv(
        OUTPUT / "runtime_per_image.csv",
        image_rows
    )

    return (

        accuracy_rows,

        class_rows,

        runtime_rows
    )


# ==========================================
# FINAL COMPARISON AND ACCEPTANCE
# ==========================================

def compare_results(
    accuracy_rows,
    class_rows,
    runtime_rows
):

    accuracy = {

        (
            row["precision_format"],
            row["resolution"]
        ): row

        for row in accuracy_rows
    }

    runtime = {

        (
            row["precision_format"],
            row["resolution"]
        ): row

        for row in runtime_rows
    }

    classes = {

        (
            row["precision_format"],
            row["resolution"],
            row["class"]
        ): row

        for row in class_rows
    }

    comparison = []

    for size in RESOLUTIONS:

        f = accuracy[("FP32", size)]

        q = accuracy[("INT8", size)]

        fr = runtime[("FP32", size)]

        qr = runtime[("INT8", size)]

        map_loss = (

            f["mAP50_95"]

            - q["mAP50_95"]

        ) * 100

        recall_loss = (

            f["recall"]

            - q["recall"]

        ) * 100

        open_loss = (

            classes[
                ("FP32", size, "open")
            ]["mAP50_95"]

            -

            classes[
                ("INT8", size, "open")
            ]["mAP50_95"]

        ) * 100

        short_loss = (

            classes[
                ("FP32", size, "short")
            ]["mAP50_95"]

            -

            classes[
                ("INT8", size, "short")
            ]["mAP50_95"]

        ) * 100

        size_reduction = (

            1

            - qr["model_size_mb"]

            / fr["model_size_mb"]

        ) * 100

        speedup = (

            fr["mean_inference_ms"]

            / qr["mean_inference_ms"]
        )

        latency_reduction = (

            1

            - qr["mean_inference_ms"]

            / fr["mean_inference_ms"]

        ) * 100

        memory_reduction = (

            1

            - qr["sampled_peak_rss_mib"]

            / fr["sampled_peak_rss_mib"]

        ) * 100

        accuracy_pass = (

            map_loss <= MAX_MAP_LOSS_PP

            and recall_loss <= MAX_RECALL_LOSS_PP

            and open_loss <= MAX_CRITICAL_AP_LOSS_PP

            and short_loss <= MAX_CRITICAL_AP_LOSS_PP
        )

        size_pass = (

            size_reduction
            >= MIN_SIZE_REDUCTION_PCT
        )

        latency_pass = (

            qr["mean_inference_ms"]
            < fr["mean_inference_ms"]
        )

        p95_pass = (

            qr["p95_inference_ms"]
            <= fr["p95_inference_ms"]
        )

        accepted = (

            accuracy_pass

            and size_pass

            and latency_pass

            and p95_pass
        )

        comparison.append({

            "resolution": size,

            "fp32_mAP50_95":
                f["mAP50_95"],

            "int8_mAP50_95":
                q["mAP50_95"],

            "mAP_loss_pp":
                map_loss,

            "recall_loss_pp":
                recall_loss,

            "open_AP_loss_pp":
                open_loss,

            "short_AP_loss_pp":
                short_loss,

            "fp32_size_mb":
                fr["model_size_mb"],

            "int8_size_mb":
                qr["model_size_mb"],

            "model_size_reduction_pct":
                size_reduction,

            "fp32_inference_ms":
                fr["mean_inference_ms"],

            "int8_inference_ms":
                qr["mean_inference_ms"],

            "speedup":
                speedup,

            "latency_reduction_pct":
                latency_reduction,

            "fp32_p95_ms":
                fr["p95_inference_ms"],

            "int8_p95_ms":
                qr["p95_inference_ms"],

            "fp32_pre_nms_fps":
                fr["estimated_pre_nms_fps"],

            "int8_pre_nms_fps":
                qr["estimated_pre_nms_fps"],

            "fp32_sampled_rss_mib":
                fr["sampled_peak_rss_mib"],

            "int8_sampled_rss_mib":
                qr["sampled_peak_rss_mib"],

            "sampled_rss_reduction_pct":
                memory_reduction,

            "accuracy_target_pass":
                accuracy_pass,

            "compression_target_pass":
                size_pass,

            "latency_target_pass":
                latency_pass,

            "p95_target_pass":
                p95_pass,

            "preliminary_acceptance":
                "PASS" if accepted else "REVIEW"
        })

    save_csv(

        OUTPUT / "fp32_int8_comparison.csv",

        comparison
    )

    print("\n" + "=" * 100)

    print("FINAL DETECTION ACCURACY COMPARISON")

    print("=" * 100)

    print(

        f"{'Size':8s}"

        f"{'FP32 AP':>13s}"

        f"{'INT8 AP':>13s}"

        f"{'AP loss pp':>14s}"

        f"{'Recall loss':>15s}"
    )

    for row in comparison:

        print(

            f"{row['resolution']:8d}"

            f"{row['fp32_mAP50_95']*100:12.2f}%"

            f"{row['int8_mAP50_95']*100:12.2f}%"

            f"{row['mAP_loss_pp']:14.3f}"

            f"{row['recall_loss_pp']:15.3f}"
        )

    print("\n" + "=" * 100)

    print("FINAL INFERENCE LATENCY COMPARISON")

    print("=" * 100)

    print(

        f"{'Size':8s}"

        f"{'FP32 ms':>13s}"

        f"{'INT8 ms':>13s}"

        f"{'Speedup':>13s}"

        f"{'Reduction':>14s}"
    )

    for row in comparison:

        print(

            f"{row['resolution']:8d}"

            f"{row['fp32_inference_ms']:13.2f}"

            f"{row['int8_inference_ms']:13.2f}"

            f"{row['speedup']:12.2f}x"

            f"{row['latency_reduction_pct']:13.2f}%"
        )

    print("\n" + "=" * 100)

    print("CRITICAL DEFECT ACCURACY COMPARISON")

    print("=" * 100)

    for size in RESOLUTIONS:

        for defect in ["open", "short"]:

            f = classes[
                ("FP32", size, defect)
            ]["mAP50_95"] * 100

            q = classes[
                ("INT8", size, defect)
            ]["mAP50_95"] * 100

            print(

                f"{size} | "

                f"{defect:8s} | "

                f"FP32: {f:.2f}% | "

                f"INT8: {q:.2f}% | "

                f"Loss: {f-q:+.3f} pp"
            )

    print("\n" + "=" * 100)

    print("STANDALONE PROCESS MEMORY COMPARISON")

    print("=" * 100)

    for row in comparison:

        print(

            f"{row['resolution']} | "

            f"FP32: "

            f"{row['fp32_sampled_rss_mib']:.2f} MiB | "

            f"INT8: "

            f"{row['int8_sampled_rss_mib']:.2f} MiB | "

            f"Reduction: "

            f"{row['sampled_rss_reduction_pct']:.2f}%"
        )

    print("\n" + "=" * 100)

    print("PRELIMINARY ACCEPTANCE REPORT")

    print("=" * 100)

    for row in comparison:

        print(

            f"\nResolution: "

            f"{row['resolution']}"
        )

        print(

            "Accuracy target:",

            "PASS"

            if row["accuracy_target_pass"]

            else "FAIL"
        )

        print(

            "Compression target:",

            "PASS"

            if row["compression_target_pass"]

            else "FAIL"
        )

        print(

            "Mean latency target:",

            "PASS"

            if row["latency_target_pass"]

            else "FAIL"
        )

        print(

            "P95 latency target:",

            "PASS"

            if row["p95_target_pass"]

            else "FAIL"
        )

        print(

            "Preliminary decision:",

            row["preliminary_acceptance"]
        )

    return comparison


# ==========================================
# GENERATE COMPARISON GRAPHS
# ==========================================

def generate_plots(
    accuracy_rows,
    class_rows,
    runtime_rows
):

    # Matplotlib is imported only by the
    # parent reporting process.

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    plot_specs = [

        (
            accuracy_rows,
            "mAP50_95",
            100,
            "mAP@50-95 (%)",
            "Detection Accuracy",
            "01_accuracy_comparison.png"
        ),

        (
            accuracy_rows,
            "recall",
            100,
            "Recall (%)",
            "Detection Recall",
            "02_recall_comparison.png"
        ),

        (
            runtime_rows,
            "mean_inference_ms",
            1,
            "Mean inference latency (ms)",
            "CPU Inference Latency",
            "03_latency_comparison.png"
        ),

        (
            runtime_rows,
            "p95_inference_ms",
            1,
            "P95 inference latency (ms)",
            "Tail Latency",
            "04_p95_latency_comparison.png"
        ),

        (
            runtime_rows,
            "estimated_pre_nms_fps",
            1,
            "Estimated pre-NMS FPS",
            "CPU Processing Throughput",
            "05_throughput_comparison.png"
        ),

        (
            runtime_rows,
            "sampled_peak_rss_mib",
            1,
            "Sampled process RSS (MiB)",
            "Standalone Process Memory",
            "06_memory_comparison.png"
        ),

        (
            runtime_rows,
            "model_size_mb",
            1,
            "Model size (MB)",
            "Model Storage Comparison",
            "07_model_size_comparison.png"
        )
    ]

    x = np.arange(len(RESOLUTIONS))

    for rows, metric, multiplier, ylabel, title, filename in plot_specs:

        lookup = {

            (
                row["precision_format"],
                row["resolution"]
            ):

                row[metric] * multiplier

            for row in rows
        }

        plt.figure(figsize=(10, 6))

        for index, precision in enumerate(
            PRECISIONS
        ):

            values = [

                lookup[(precision, size)]

                for size in RESOLUTIONS
            ]

            offset = (

                -0.18 if index == 0

                else 0.18
            )

            bars = plt.bar(

                x + offset,

                values,

                width=0.36,

                label=precision
            )

            plt.bar_label(

                bars,

                fmt="%.2f",

                padding=3
            )

        plt.xticks(x, RESOLUTIONS)

        plt.xlabel("Input resolution")

        plt.ylabel(ylabel)

        plt.title(title)

        plt.legend()

        plt.grid(
            axis="y",
            alpha=0.25
        )

        plt.margins(y=0.15)

        plt.tight_layout()

        plt.savefig(

            OUTPUT / filename,

            dpi=300
        )

        plt.close()

    # ======================================
    # CLASS-WISE AP COMPARISON
    # ======================================

    lookup = {

        (
            row["precision_format"],
            row["resolution"],
            row["class"]
        ):

            row["mAP50_95"] * 100

        for row in class_rows
    }

    class_names = list(
        CLASS_NAMES.values()
    )

    for size in RESOLUTIONS:

        x = np.arange(len(class_names))

        plt.figure(figsize=(12, 6))

        for index, precision in enumerate(
            PRECISIONS
        ):

            values = [

                lookup[
                    (precision, size, defect)
                ]

                for defect in class_names
            ]

            offset = (

                -0.18 if index == 0

                else 0.18
            )

            bars = plt.bar(

                x + offset,

                values,

                width=0.36,

                label=precision
            )

            plt.bar_label(

                bars,

                fmt="%.1f",

                padding=3
            )

        plt.xticks(

            x,

            class_names,

            rotation=20
        )

        plt.ylabel("AP@50-95 (%)")

        plt.title(

            f"Class-wise Accuracy: "

            f"{size} x {size}"
        )

        plt.legend()

        plt.grid(
            axis="y",
            alpha=0.25
        )

        plt.margins(y=0.15)

        plt.tight_layout()

        plt.savefig(

            OUTPUT
            / f"classwise_accuracy_{size}.png",

            dpi=300
        )

        plt.close()


# ==========================================
# MAIN CONTROLLER
# ==========================================

def main():

    verify_environment()

    print("\nPHASE 1: DETECTION ACCURACY")

    for size in RESOLUTIONS:

        for precision in PRECISIONS:

            run_worker(

                "accuracy",

                precision,

                size
            )

    print("\nPHASE 2: STANDALONE CPU RUNTIME")

    for size in RESOLUTIONS:

        for precision in PRECISIONS:

            run_worker(

                "runtime",

                precision,

                size
            )

    print("\nPHASE 3: FINAL COMPARISON")

    (

        accuracy_rows,

        class_rows,

        runtime_rows

    ) = collect_results()

    comparison = compare_results(

        accuracy_rows,

        class_rows,

        runtime_rows
    )

    generate_plots(

        accuracy_rows,

        class_rows,

        runtime_rows
    )

    accepted = [

        row["resolution"]

        for row in comparison

        if row["preliminary_acceptance"]
        == "PASS"
    ]

    print("\n" + "=" * 75)

    print("EXPERIMENT COMPLETE")

    print("=" * 75)

    print("Accuracy evaluations: 6")

    print(
        "Accuracy evaluation image instances: 1200"
    )

    print("Runtime configurations: 6")

    print("Timed runtime inferences: 300")

    print("Warmup inferences: 60")

    print("Initialization inferences: 6")

    print("Fresh worker processes: 12")

    print(

        "Accepted INT8 resolutions:",

        accepted if accepted else "NONE"
    )

    print("Output directory:", OUTPUT)

    print("\nGENERATED REPORTS:")

    for path in sorted(OUTPUT.glob("*.csv")):

        print(path)

    for path in sorted(OUTPUT.glob("*.png")):

        print(path)

    print("\nIMPORTANT LIMITATIONS:")

    print(

        "Accuracy evaluation and runtime "

        "benchmarking are separate experiments."
    )

    print(

        "Raw inference timing excludes NMS, "

        "drawing, disk and camera acquisition."
    )

    print(

        "Pre-NMS FPS is not live inspection FPS."
    )

    print(

        "Standalone runtime workers do not "

        "import PyTorch or Ultralytics."
    )

    print(

        "RSS measurements include Python, OpenCV, "

        "ONNX Runtime and preloaded images."
    )

    print(

        "Sampled RSS is not guaranteed peak RAM."
    )

    print(

        "QDQ models may use mixed precision kernels."
    )

    print(

        "Laptop results do not establish "

        "Raspberry Pi performance."
    )

    print(

        "Acceptance thresholds are preliminary "

        "engineering criteria."
    )

    print(

        "The original test set was not used."
    )

    print(

        "\nFP32 VS INT8 COMPARISON COMPLETE"
    )


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":

    if (

        len(sys.argv) == 5

        and sys.argv[1] == "--worker"
    ):

        mode = sys.argv[2]

        precision = sys.argv[3]

        size = int(sys.argv[4])

        if mode == "accuracy":

            evaluate_accuracy(

                precision,

                size
            )

        elif mode == "runtime":

            benchmark_runtime(

                precision,

                size
            )

        else:

            raise ValueError(

                f"Unknown mode: {mode}"
            )

    else:

        main()