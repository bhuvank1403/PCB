
from pathlib import Path
from time import perf_counter

import csv
import json
import sys
import os
import subprocess
import hashlib

import cv2
import torch
import psutil
import numpy as np
import onnxruntime as ort
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

MODEL_PATH = (
    BASE
    / "runs/pcb_M2_group_baseline_img960"
    / "weights/best.pt"
)

DATASET_ROOT = (
    BASE / "pcb_group_disjoint_yolo"
)

DATASET = DATASET_ROOT / "data.yaml"

IMAGE_DIR = DATASET_ROOT / "images/val"

ONNX_ROOT = BASE / "onnx_export_results"

OUTPUT = BASE / "pytorch_onnx_comparison"

MANIFEST = (
    BASE
    / "cpu_inference_benchmark"
    / "benchmark_manifest.csv"
)

RESOLUTIONS = [640, 800, 960]

BACKENDS = ["PyTorch", "ONNX"]

CPU_THREADS = 4

WARMUP_ITERATIONS = 10

BENCHMARK_IMAGES = 50

EXPECTED_VAL_IMAGES = 200

EXPECTED_HASH = (
    "495193c2bdcf93d1795668f0956d1f891"
    "ba8bea9226a25f4a6a530bac01f3a63"
)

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


# ==========================================
# GENERAL UTILITIES
# ==========================================

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def memory_mib():

    return (
        PROCESS.memory_info().rss
        / (1024 ** 2)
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


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def get_model_path(backend, size):

    if backend == "PyTorch":
        return MODEL_PATH

    if backend == "ONNX":

        return (
            ONNX_ROOT
            / f"M2_FP32_{size}.onnx"
        )

    raise ValueError(
        f"Unknown backend: {backend}"
    )


def configure_threads():

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    cv2.setNumThreads(1)


# ==========================================
# ENVIRONMENT VERIFICATION
# ==========================================

def verify_environment():

    print("=" * 75)
    print("PYTORCH VS ONNX FP32 COMPARISON")
    print("=" * 75)

    required = [
        MODEL_PATH,
        DATASET,
        MANIFEST,
        ONNX_ROOT / "onnx_export_summary.csv"
    ]

    for size in RESOLUTIONS:

        required.append(
            get_model_path("ONNX", size)
        )

    for path in required:

        if not path.exists():
            raise FileNotFoundError(path)

    if sha256(MODEL_PATH) != EXPECTED_HASH:

        raise RuntimeError(
            "M2 checkpoint hash mismatch."
        )

    with (
        ONNX_ROOT / "onnx_export_summary.csv"
    ).open(
        encoding="utf-8-sig"
    ) as file:

        export_rows = list(
            csv.DictReader(file)
        )

    export_lookup = {

        int(row["resolution"]): row

        for row in export_rows
    }

    for size in RESOLUTIONS:

        row = export_lookup[size]

        path = get_model_path("ONNX", size)

        if sha256(path) != row["onnx_sha256"]:

            raise RuntimeError(
                f"ONNX hash mismatch: {path}"
            )

        if (
            row["source_checkpoint_sha256"]
            != EXPECTED_HASH
        ):

            raise RuntimeError(
                f"Incorrect source checkpoint: {path}"
            )

        if (
            int(row["numerical_passes"])
            != int(row["numerical_checks"])
        ):

            raise RuntimeError(
                f"Numerical verification incomplete: {path}"
            )

    if (
        "CPUExecutionProvider"
        not in ort.get_available_providers()
    ):

        raise RuntimeError(
            "ONNX CPU provider unavailable."
        )

    val_images = [

        p for p in IMAGE_DIR.iterdir()

        if p.suffix.lower() in EXTENSIONS
    ]

    if len(val_images) != EXPECTED_VAL_IMAGES:

        raise RuntimeError(
            "Unexpected validation image count."
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("PyTorch:", torch.__version__)

    print("ONNX Runtime:", ort.__version__)

    print(
        "ONNX providers:",
        ort.get_available_providers()
    )

    print("Checkpoint identity: VERIFIED")

    print("ONNX model hashes: VERIFIED")

    print("Numerical export checks: VERIFIED")

    print("Validation images:", len(val_images))

    print("Resolutions:", RESOLUTIONS)

    print("Backends:", BACKENDS)

    print("Benchmark CPU threads:", CPU_THREADS)

    print("Batch size: 1")

    print("Precision: FP32")


# ==========================================
# LOAD ORIGINAL BENCHMARK SUBSET
# ==========================================

def load_benchmark_images():

    with MANIFEST.open(
        encoding="utf-8-sig"
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    names = [
        row["image"] for row in rows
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
                "Invalid image name in manifest."
            )

        path = IMAGE_DIR / name

        image = cv2.imread(str(path))

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {path}"
            )

        if image.shape[:2] != (640, 640):

            raise RuntimeError(
                f"Unexpected image dimensions: {path}"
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

    x = np.ascontiguousarray(
        rgb.transpose(2, 0, 1),
        dtype=np.float32
    )

    x /= 255.0

    return x[None, ...]


def extract_tensor(output):

    if isinstance(output, torch.Tensor):

        return output

    if isinstance(output, (tuple, list)):

        for item in output:

            if isinstance(item, torch.Tensor):

                return item

    raise RuntimeError(
        "Cannot extract PyTorch output tensor."
    )


# ==========================================
# ACCURACY EVALUATION WORKER
# ==========================================

def evaluate_accuracy(backend, size):

    configure_threads()

    path = get_model_path(
        backend,
        size
    )

    print("\n" + "=" * 75)

    print(
        f"ACCURACY EVALUATION: "
        f"{backend} | {size}"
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

        name=f"{backend}_{size}",

        exist_ok=True,

        verbose=True
    )

    p = float(metrics.box.mp)

    r = float(metrics.box.mr)

    summary = {

        "backend": backend,

        "resolution": size,

        "images": EXPECTED_VAL_IMAGES,

        "precision": p,

        "recall": r,

        "f1_from_mean_precision_recall":
            2 * p * r / max(p + r, 1e-12),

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

            "backend": backend,

            "resolution": size,

            "class": CLASS_NAMES[cls],

            "precision": float(cp),

            "recall": float(cr),

            "mAP50": float(ap50),

            "mAP50_95": float(ap)
        })

    if len(per_class) != 6:

        raise RuntimeError(
            "Incomplete class evaluation."
        )

    write_json(

        OUTPUT
        / f"accuracy_{backend}_{size}.json",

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
# RUNTIME BENCHMARK WORKER
# ==========================================

def benchmark_runtime(backend, size):

    configure_threads()

    print("\n" + "=" * 75)

    print(
        f"RUNTIME BENCHMARK: "
        f"{backend} | {size}"
    )

    print("=" * 75)

    images = load_benchmark_images()

    path = get_model_path(
        backend,
        size
    )

    baseline_memory = memory_mib()

    load_start = perf_counter()

    # ======================================
    # PYTORCH FP32 BACKEND
    # ======================================

    if backend == "PyTorch":

        wrapper = YOLO(str(path))

        network = wrapper.model

        network = network.to("cpu").float()

        network.eval()

        network.fuse()

        network.eval()

        torch.set_num_threads(CPU_THREADS)

        def forward(x):

            with torch.inference_mode():

                prediction = network(
                    torch.from_numpy(x)
                )

                return (
                    extract_tensor(prediction)
                    .detach()
                    .cpu()
                    .numpy()
                )

    # ======================================
    # ONNX RUNTIME FP32 BACKEND
    # ======================================

    elif backend == "ONNX":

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

        input_name = (
            session.get_inputs()[0].name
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

        def forward(x):

            return session.run(

                None,

                {input_name: x}

            )[0]

    else:

        raise ValueError(
            f"Unknown backend: {backend}"
        )

    load_ms = (
        perf_counter() - load_start
    ) * 1000

    print(
        f"Model/session initialization: "
        f"{load_ms:.2f} ms"
    )

    # ======================================
    # OUTPUT SHAPE VERIFICATION
    # ======================================

    expected_predictions = sum(

        (size // stride) ** 2

        for stride in [8, 16, 32]
    )

    expected_shape = (
        1,
        10,
        expected_predictions
    )

    initial = forward(

        preprocess(
            images[0][1],
            size
        )
    )

    if initial.shape != expected_shape:

        raise RuntimeError(
            f"Unexpected output shape: "
            f"{initial.shape}"
        )

    if initial.dtype != np.float32:

        raise RuntimeError(
            f"Unexpected output dtype: "
            f"{initial.dtype}"
        )

    if not np.isfinite(initial).all():

        raise RuntimeError(
            "Non-finite model output."
        )

    del initial

    print(
        "Output shape:",
        expected_shape
    )

    print(
        "Output precision: FP32 VERIFIED"
    )

    # ======================================
    # WARMUP
    # ======================================

    print("\nPerforming warmup...")

    for index in range(
        WARMUP_ITERATIONS
    ):

        image = images[index][1]

        result = forward(
            preprocess(image, size)
        )

        del result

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
        images,
        1
    ):

        total_start = perf_counter()

        preprocess_start = perf_counter()

        x = preprocess(
            image,
            size
        )

        preprocess_ms = (
            perf_counter()
            - preprocess_start
        ) * 1000

        inference_start = perf_counter()

        result = forward(x)

        inference_ms = (
            perf_counter()
            - inference_start
        ) * 1000

        total_ms = (
            perf_counter()
            - total_start
        ) * 1000

        # Validation outside timed section.

        if result.shape != expected_shape:

            raise RuntimeError(
                "Output shape changed."
            )

        if not np.isfinite(result).all():

            raise RuntimeError(
                "Invalid numerical output."
            )

        current_memory = memory_mib()

        sampled_peak = max(
            sampled_peak,
            current_memory
        )

        rows.append({

            "backend": backend,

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
                current_memory
        })

        del result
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
    # SUMMARY STATISTICS
    # ======================================

    inference = np.array([

        row["raw_inference_ms"]

        for row in rows
    ])

    total = np.array([

        row["preprocess_plus_inference_ms"]

        for row in rows
    ])

    preprocessing = np.array([

        row["preprocess_ms"]

        for row in rows
    ])

    mean_inference = float(
        inference.mean()
    )

    mean_total = float(
        total.mean()
    )

    summary = {

        "backend": backend,

        "resolution": size,

        "threads": CPU_THREADS,

        "images": len(rows),

        "model_size_mb":
            path.stat().st_size / 1e6,

        "initialization_ms":
            load_ms,

        "mean_preprocess_ms":
            float(preprocessing.mean()),

        "mean_inference_ms":
            mean_inference,

        "median_inference_ms":
            float(np.median(inference)),

        "p95_inference_ms":
            float(np.percentile(inference, 95)),

        "std_inference_ms":
            float(inference.std()),

        "mean_preprocess_inference_ms":
            mean_total,

        "p95_preprocess_inference_ms":
            float(np.percentile(total, 95)),

        "estimated_pre_nms_fps":
            1000 / max(mean_total, 1e-12),

        "baseline_rss_mib":
            baseline_memory,

        "warm_rss_mib":
            warm_memory,

        "sampled_peak_rss_mib":
            sampled_peak,

        "rss_increase_mib":
            sampled_peak - baseline_memory
    }

    write_json(

        OUTPUT
        / f"runtime_{backend}_{size}.json",

        {
            "summary": summary,
            "per_image": rows
        }
    )

    print("\nRUNTIME SUMMARY")

    print(
        f"Mean raw inference: "
        f"{mean_inference:.2f} ms"
    )

    print(
        f"P95 raw inference: "
        f"{summary['p95_inference_ms']:.2f} ms"
    )

    print(
        f"Preprocessing + inference: "
        f"{mean_total:.2f} ms"
    )

    print(
        f"Estimated pre-NMS FPS: "
        f"{summary['estimated_pre_nms_fps']:.2f}"
    )

    print(
        f"Sampled peak RSS: "
        f"{sampled_peak:.2f} MiB"
    )

    print(
        f"RSS increase: "
        f"{summary['rss_increase_mib']:.2f} MiB"
    )

    print(
        "\nRUNTIME BENCHMARK COMPLETE"
    )


# ==========================================
# RUN IN ISOLATED PROCESS
# ==========================================

def run_worker(mode, backend, size):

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

        backend,

        str(size)
    ]

    subprocess.run(

        command,

        env=env,

        check=True
    )


# ==========================================
# GENERATE FINAL REPORT
# ==========================================

def generate_report():

    accuracy_rows = []

    class_rows = []

    runtime_rows = []

    image_rows = []

    for size in RESOLUTIONS:

        for backend in BACKENDS:

            accuracy = json.loads(

                (
                    OUTPUT
                    / f"accuracy_{backend}_{size}.json"
                ).read_text(
                    encoding="utf-8"
                )
            )

            runtime = json.loads(

                (
                    OUTPUT
                    / f"runtime_{backend}_{size}.json"
                ).read_text(
                    encoding="utf-8"
                )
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

    acc = {

        (r["backend"], r["resolution"]): r

        for r in accuracy_rows
    }

    run = {

        (r["backend"], r["resolution"]): r

        for r in runtime_rows
    }

    comparison = []

    print("\n" + "=" * 100)

    print("FINAL ACCURACY COMPARISON")

    print("=" * 100)

    print(

        f"{'Size':8s}"

        f"{'PT AP50-95':>15s}"

        f"{'ONNX AP50-95':>17s}"

        f"{'Change pp':>14s}"

        f"{'PT Recall':>14s}"

        f"{'ONNX Recall':>15s}"
    )

    for size in RESOLUTIONS:

        a = acc[("PyTorch", size)]

        b = acc[("ONNX", size)]

        x = a["mAP50_95"] * 100

        y = b["mAP50_95"] * 100

        print(

            f"{size:8d}"

            f"{x:14.2f}%"

            f"{y:16.2f}%"

            f"{y-x:14.4f}"

            f"{a['recall']*100:13.2f}%"

            f"{b['recall']*100:14.2f}%"
        )

        p = run[("PyTorch", size)]

        q = run[("ONNX", size)]

        pt_ms = p["mean_inference_ms"]

        ort_ms = q["mean_inference_ms"]

        comparison.append({

            "resolution": size,

            "pytorch_mAP50_95":
                a["mAP50_95"],

            "onnx_mAP50_95":
                b["mAP50_95"],

            "onnx_accuracy_change_pp":
                y - x,

            "pytorch_inference_ms":
                pt_ms,

            "onnx_inference_ms":
                ort_ms,

            "onnx_speedup":
                pt_ms / max(ort_ms, 1e-12),

            "onnx_latency_reduction_pct":
                (pt_ms - ort_ms)
                / max(pt_ms, 1e-12) * 100,

            "pytorch_pre_nms_fps":
                p["estimated_pre_nms_fps"],

            "onnx_pre_nms_fps":
                q["estimated_pre_nms_fps"],

            "pytorch_sampled_rss_mib":
                p["sampled_peak_rss_mib"],

            "onnx_sampled_rss_mib":
                q["sampled_peak_rss_mib"]
        })

    print("\n" + "=" * 100)

    print("FINAL RAW INFERENCE COMPARISON")

    print("=" * 100)

    print(

        f"{'Size':8s}"

        f"{'PT ms':>12s}"

        f"{'ONNX ms':>12s}"

        f"{'Speedup':>12s}"

        f"{'Reduction':>15s}"
    )

    for row in comparison:

        print(

            f"{row['resolution']:8d}"

            f"{row['pytorch_inference_ms']:12.2f}"

            f"{row['onnx_inference_ms']:12.2f}"

            f"{row['onnx_speedup']:11.2f}x"

            f"{row['onnx_latency_reduction_pct']:14.2f}%"
        )

    print("\n" + "=" * 100)

    print("SAMPLED PROCESS MEMORY COMPARISON")

    print("=" * 100)

    for size in RESOLUTIONS:

        p = run[("PyTorch", size)]

        q = run[("ONNX", size)]

        print(

            f"{size} | "

            f"PyTorch: "
            f"{p['sampled_peak_rss_mib']:.2f} MiB"

            f" | ONNX: "
            f"{q['sampled_peak_rss_mib']:.2f} MiB"
        )

    print("\nSHORT DEFECT AP COMPARISON")

    class_lookup = {

        (
            row["backend"],
            row["resolution"],
            row["class"]
        ): row

        for row in class_rows
    }

    for size in RESOLUTIONS:

        a = class_lookup[
            ("PyTorch", size, "short")
        ]

        b = class_lookup[
            ("ONNX", size, "short")
        ]

        x = a["mAP50_95"] * 100

        y = b["mAP50_95"] * 100

        print(

            f"{size} | "

            f"PyTorch: {x:.2f}% | "

            f"ONNX: {y:.2f}% | "

            f"Change: {y-x:+.4f} pp"
        )

    save_csv(

        OUTPUT / "backend_comparison.csv",

        comparison
    )

    generate_plots(
        accuracy_rows,
        runtime_rows
    )


# ==========================================
# GENERATE COMPARISON GRAPHS
# ==========================================

def generate_plots(
    accuracy_rows,
    runtime_rows
):

    plots = [

        (
            accuracy_rows,
            "mAP50_95",
            "mAP@50-95 (%)",
            "Detection Accuracy Comparison",
            "01_accuracy_comparison.png",
            100
        ),

        (
            runtime_rows,
            "mean_inference_ms",
            "Mean raw inference latency (ms)",
            "CPU Inference Latency",
            "02_latency_comparison.png",
            1
        ),

        (
            runtime_rows,
            "estimated_pre_nms_fps",
            "Estimated pre-NMS FPS",
            "Preprocessing and Inference Throughput",
            "03_throughput_comparison.png",
            1
        ),

        (
            runtime_rows,
            "sampled_peak_rss_mib",
            "Sampled process RSS (MiB)",
            "Process Memory Comparison",
            "04_memory_comparison.png",
            1
        ),

        (
            runtime_rows,
            "p95_inference_ms",
            "P95 raw inference latency (ms)",
            "Tail Latency Comparison",
            "05_p95_latency_comparison.png",
            1
        )
    ]

    for rows, metric, ylabel, title, filename, multiplier in plots:

        lookup = {

            (row["backend"], row["resolution"]):

                row[metric] * multiplier

            for row in rows
        }

        x = np.arange(
            len(RESOLUTIONS)
        )

        plt.figure(figsize=(10, 6))

        for index, backend in enumerate(
            BACKENDS
        ):

            values = [

                lookup[(backend, size)]

                for size in RESOLUTIONS
            ]

            offset = (
                -0.18 if index == 0 else 0.18
            )

            bars = plt.bar(

                x + offset,

                values,

                width=0.36,

                label=backend
            )

            plt.bar_label(

                bars,

                fmt="%.2f",

                padding=3
            )

        plt.xticks(
            x,
            RESOLUTIONS
        )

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


# ==========================================
# MAIN CONTROLLER
# ==========================================

def main():

    verify_environment()

    print("\nPHASE 1: ACCURACY EVALUATION")

    for size in RESOLUTIONS:

        for backend in BACKENDS:

            run_worker(

                "accuracy",

                backend,

                size
            )

    print("\nPHASE 2: RUNTIME BENCHMARKING")

    for size in RESOLUTIONS:

        for backend in BACKENDS:

            run_worker(

                "runtime",

                backend,

                size
            )

    print("\nPHASE 3: GENERATING FINAL REPORT")

    generate_report()

    if sha256(MODEL_PATH) != EXPECTED_HASH:

        raise RuntimeError(
            "Original checkpoint changed."
        )

    print("\n" + "=" * 75)

    print("EXPERIMENT COMPLETE")

    print("=" * 75)

    print("Accuracy evaluations: 6")

    print(
        "Accuracy evaluation image instances: 1200"
    )

    print("Runtime configurations: 6")

    print("Timed benchmark inferences: 300")

    print("Warmup inferences: 60")

    print("Fresh worker processes: 12")

    print("Original checkpoint unchanged: YES")

    print("Output directory:", OUTPUT)

    print("\nGENERATED REPORTS:")

    for path in sorted(OUTPUT.glob("*.csv")):

        print(path)

    for path in sorted(OUTPUT.glob("*.png")):

        print(path)

    print("\nIMPORTANT LIMITATIONS:")

    print(
        "Accuracy validation and raw runtime "
        "benchmarking are separate experiments."
    )

    print(
        "Runtime measurements exclude NMS, "
        "drawing, camera acquisition and disk I/O."
    )

    print(
        "Pre-NMS FPS is not live inspection FPS."
    )

    print(
        "RSS includes Python and imported libraries."
    )

    print(
        "Sampled RSS is not guaranteed peak memory."
    )

    print(
        "Four runtime threads do not imply "
        "four exclusively allocated CPU cores."
    )

    print(
        "Validation runtime threading is managed "
        "by the Ultralytics backend."
    )

    print(
        "Laptop CPU results do not establish "
        "Raspberry Pi performance."
    )

    print(
        "No model quantization was performed."
    )

    print(
        "Original test dataset was not used."
    )

    print(
        "\nPYTORCH VS ONNX COMPARISON COMPLETE"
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

        backend = sys.argv[3]

        size = int(sys.argv[4])

        if mode == "accuracy":

            evaluate_accuracy(
                backend,
                size
            )

        elif mode == "runtime":

            benchmark_runtime(
                backend,
                size
            )

        else:

            raise ValueError(
                f"Unknown worker mode: {mode}"
            )

    else:

        main()
