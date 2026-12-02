
from pathlib import Path
from time import perf_counter
import csv
import gc
import os
import random
import platform
import hashlib

import cv2
import torch
import psutil
import numpy as np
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

IMAGE_DIR = (
    BASE
    / "pcb_group_disjoint_yolo/images/val"
)

OUTPUT = BASE / "cpu_inference_benchmark"

RESOLUTIONS = [640, 800, 960]

THREAD_COUNTS = [1, 2, 4]

WARMUP_ITERATIONS = 10
BENCHMARK_IMAGES = 50

CONFIDENCE = 0.25
NMS_IOU = 0.7

SEED = 42

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

PROCESS = psutil.Process(os.getpid())


# ==========================================
# CSV UTILITY
# ==========================================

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


# ==========================================
# MEMORY MEASUREMENT
# ==========================================

def memory_mb():

    return (
        PROCESS.memory_info().rss
        / (1024 ** 2)
    )


# ==========================================
# ENVIRONMENT VERIFICATION
# ==========================================

def verify_environment():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("PCB CPU INFERENCE BENCHMARK")
    print("=" * 75)

    print("Model:", MODEL_PATH)

    print(
        "Model SHA-256:",
        hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest()
    )

    print("Platform:", platform.platform())
    print("Processor:", platform.processor())

    print("PyTorch:", torch.__version__)
    print("OpenCV:", cv2.__version__)

    print(
        "Physical CPU cores:",
        psutil.cpu_count(logical=False)
    )

    print(
        "Logical CPU cores:",
        psutil.cpu_count(logical=True)
    )

    print(
        "System RAM:",
        round(
            psutil.virtual_memory().total
            / (1024 ** 3),
            2
        ),
        "GiB"
    )

    print("Inference device: CPU")
    print("Batch size: 1")
    print("Precision: FP32")

    print("Resolutions:", RESOLUTIONS)

    print(
        "Thread configurations:",
        THREAD_COUNTS
    )

    print(
        "Warmup iterations:",
        WARMUP_ITERATIONS
    )

    print(
        "Benchmark images:",
        BENCHMARK_IMAGES
    )

    print(
        "Confidence threshold:",
        CONFIDENCE
    )

    print(
        "NMS IoU threshold:",
        NMS_IOU
    )


# ==========================================
# SELECT IDENTICAL BENCHMARK IMAGES
# ==========================================

def load_benchmark_images():

    images = sorted([
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in EXTENSIONS
    ])

    if len(images) != 200:

        raise RuntimeError(
            f"Expected 200 validation images, "
            f"found {len(images)}"
        )

    rng = random.Random(SEED)

    selected = rng.sample(
        images,
        BENCHMARK_IMAGES
    )

    loaded = []
    manifest = []

    for path in selected:

        image = cv2.imread(str(path))

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {path}"
            )

        loaded.append(
            (path.name, image)
        )

        manifest.append({
            "image": path.name,
            "group": path.stem.split("_")[0],
            "width": image.shape[1],
            "height": image.shape[0]
        })

    save_csv(
        OUTPUT / "benchmark_manifest.csv",
        manifest
    )

    print(
        "\nIdentical benchmark image subset "
        "prepared for all configurations."
    )

    print("Loaded images:", len(loaded))

    return loaded


# ==========================================
# PREDICTION UTILITY
# ==========================================

def predict_image(model, image, size):

    return model.predict(

        source=image,

        imgsz=size,

        device="cpu",

        batch=1,

        conf=CONFIDENCE,

        iou=NMS_IOU,

        max_det=300,

        rect=False,

        half=False,

        verbose=False,

        save=False
    )


# ==========================================
# SINGLE CPU BENCHMARK
# ==========================================

def benchmark(size, threads, images):

    print("\n" + "=" * 75)

    print(
        f"BENCHMARKING: {size} x {size} "
        f"| CPU threads: {threads}"
    )

    print("=" * 75)

    gc.collect()

    torch.set_num_threads(threads)
    cv2.setNumThreads(1)

    print(
        "Actual PyTorch intra-op threads:",
        torch.get_num_threads()
    )

    baseline_memory = memory_mb()

    # ======================================
    # MODEL LOADING
    # ======================================

    load_start = perf_counter()

    model = YOLO(str(MODEL_PATH))

    model.to("cpu")

    load_ms = (
        perf_counter() - load_start
    ) * 1000

    print(
        f"Model load time: {load_ms:.2f} ms"
    )

    # ======================================
    # PREDICTOR INITIALIZATION
    # ======================================

    with torch.inference_mode():

        initial_result = predict_image(
            model,
            images[0][1],
            size
        )

        del initial_result

    # Reapply the thread count after
    # Ultralytics predictor initialization.

    torch.set_num_threads(threads)
    cv2.setNumThreads(1)

    if torch.get_num_threads() != threads:

        raise RuntimeError(
            "Unexpected PyTorch thread count."
        )

    print(
        "Verified benchmark thread count:",
        torch.get_num_threads()
    )

    # ======================================
    # WARMUP
    # ======================================

    print("\nPerforming warmup...")

    with torch.inference_mode():

        for index in range(WARMUP_ITERATIONS):

            image = images[
                index % len(images)
            ][1]

            results = predict_image(
                model,
                image,
                size
            )

            del results

    warm_memory = memory_mb()

    sampled_peak_memory = max(
        baseline_memory,
        warm_memory
    )

    print("Warmup complete.")

    # ======================================
    # TIMED INFERENCE
    # ======================================

    latencies = []

    preprocess_times = []
    inference_times = []
    postprocess_times = []

    detailed_rows = []

    total_detections = 0

    print("\nStarting timed inference...")

    with torch.inference_mode():

        for index, (name, image) in enumerate(
            images, 1
        ):

            start = perf_counter()

            results = predict_image(
                model,
                image,
                size
            )

            elapsed = (
                perf_counter() - start
            ) * 1000

            result = results[0]

            speed = result.speed

            preprocess = float(
                speed["preprocess"]
            )

            inference = float(
                speed["inference"]
            )

            postprocess = float(
                speed["postprocess"]
            )

            detections = (
                len(result.boxes)
                if result.boxes is not None
                else 0
            )

            total_detections += detections

            latencies.append(elapsed)

            preprocess_times.append(preprocess)
            inference_times.append(inference)
            postprocess_times.append(postprocess)

            current_memory = memory_mb()

            sampled_peak_memory = max(
                sampled_peak_memory,
                current_memory
            )

            detailed_rows.append({

                "resolution": size,

                "cpu_threads": threads,

                "image": name,

                "wall_latency_ms": elapsed,

                "preprocess_ms": preprocess,

                "inference_ms": inference,

                "postprocess_ms": postprocess,

                "detections": detections,

                "process_rss_mib": current_memory
            })

            del result
            del results

            if index % 10 == 0:

                print(
                    f"Processed {index}/{len(images)}"
                    f" | Mean latency: "
                    f"{np.mean(latencies):.2f} ms"
                )

    if torch.get_num_threads() != threads:

        raise RuntimeError(
            "Thread count changed during inference."
        )

    # ======================================
    # COMPUTE STATISTICS
    # ======================================

    mean_ms = float(
        np.mean(latencies)
    )

    median_ms = float(
        np.median(latencies)
    )

    p95_ms = float(
        np.percentile(latencies, 95)
    )

    std_ms = float(
        np.std(latencies)
    )

    summary = {

        "resolution": size,

        "cpu_threads": threads,

        "images": len(images),

        "model_load_ms": load_ms,

        "mean_latency_ms": mean_ms,

        "median_latency_ms": median_ms,

        "p95_latency_ms": p95_ms,

        "std_latency_ms": std_ms,

        "min_latency_ms": min(latencies),

        "max_latency_ms": max(latencies),

        "mean_preprocess_ms":
            float(np.mean(preprocess_times)),

        "mean_inference_ms":
            float(np.mean(inference_times)),

        "mean_postprocess_ms":
            float(np.mean(postprocess_times)),

        "estimated_fps":
            1000 / max(mean_ms, 1e-12),

        "baseline_rss_mib":
            baseline_memory,

        "post_warmup_rss_mib":
            warm_memory,

        "sampled_peak_rss_mib":
            sampled_peak_memory,

        "rss_increase_from_baseline_mib":
            sampled_peak_memory - baseline_memory,

        "total_detections":
            total_detections
    }

    print("\nBENCHMARK SUMMARY")

    print(
        f"Mean latency: {mean_ms:.2f} ms"
    )

    print(
        f"Median latency: {median_ms:.2f} ms"
    )

    print(
        f"P95 latency: {p95_ms:.2f} ms"
    )

    print(
        f"Standard deviation: {std_ms:.2f} ms"
    )

    print(
        f"Mean preprocessing: "
        f"{summary['mean_preprocess_ms']:.2f} ms"
    )

    print(
        f"Mean inference: "
        f"{summary['mean_inference_ms']:.2f} ms"
    )

    print(
        f"Mean postprocessing: "
        f"{summary['mean_postprocess_ms']:.2f} ms"
    )

    print(
        f"Estimated FPS: "
        f"{summary['estimated_fps']:.2f}"
    )

    print(
        f"Sampled peak process RSS: "
        f"{sampled_peak_memory:.2f} MiB"
    )

    print(
        "Total detections:",
        total_detections
    )

    del model

    gc.collect()

    return summary, detailed_rows


# ==========================================
# FINAL COMPARISON
# ==========================================

def print_comparison(results):

    print("\n" + "=" * 105)

    print("FINAL CPU INFERENCE COMPARISON")

    print("=" * 105)

    print(

        f"{'Size':8s}"

        f"{'Threads':>10s}"

        f"{'Mean ms':>14s}"

        f"{'Median ms':>14s}"

        f"{'P95 ms':>14s}"

        f"{'Est. FPS':>14s}"

        f"{'RSS MiB':>14s}"
    )

    for row in results:

        print(

            f"{row['resolution']:8d}"

            f"{row['cpu_threads']:10d}"

            f"{row['mean_latency_ms']:14.2f}"

            f"{row['median_latency_ms']:14.2f}"

            f"{row['p95_latency_ms']:14.2f}"

            f"{row['estimated_fps']:14.2f}"

            f"{row['sampled_peak_rss_mib']:14.2f}"
        )

    print("\nFASTEST CONFIGURATION PER RESOLUTION")

    for size in RESOLUTIONS:

        candidates = [
            row for row in results
            if row["resolution"] == size
        ]

        best = min(
            candidates,
            key=lambda row:
                row["mean_latency_ms"]
        )

        print(

            f"{size} x {size} | "

            f"Threads: {best['cpu_threads']} | "

            f"Latency: "
            f"{best['mean_latency_ms']:.2f} ms | "

            f"FPS: {best['estimated_fps']:.2f}"
        )

    # ======================================
    # CPU THREAD SCALING
    # ======================================

    print("\nCPU THREAD SCALING")

    for size in RESOLUTIONS:

        subset = {
            row["cpu_threads"]: row
            for row in results
            if row["resolution"] == size
        }

        baseline = subset[1]["mean_latency_ms"]

        for threads in THREAD_COUNTS:

            current = (
                subset[threads]["mean_latency_ms"]
            )

            speedup = baseline / current

            efficiency = (
                speedup / threads * 100
            )

            print(

                f"{size} | "

                f"Threads: {threads} | "

                f"Speedup: {speedup:.2f}x | "

                f"Thread scaling efficiency: "
                f"{efficiency:.2f}%"
            )


# ==========================================
# GENERATE COMPARISON GRAPHS
# ==========================================

def generate_plots(results):

    lookup = {
        (r["resolution"], r["cpu_threads"]): r
        for r in results
    }

    # ======================================
    # GRAPH 1: CPU LATENCY
    # ======================================

    plt.figure(figsize=(10, 6))

    for threads in THREAD_COUNTS:

        values = [

            lookup[
                (size, threads)
            ]["mean_latency_ms"]

            for size in RESOLUTIONS
        ]

        plt.plot(

            RESOLUTIONS,

            values,

            marker="o",

            linewidth=2,

            label=f"{threads} thread(s)"
        )

    plt.xticks(RESOLUTIONS)

    plt.xlabel("Inference resolution")
    plt.ylabel("Mean wall latency (ms)")

    plt.title(
        "CPU Inference Latency Comparison"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "01_cpu_latency.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # GRAPH 2: CPU THROUGHPUT
    # ======================================

    plt.figure(figsize=(10, 6))

    for threads in THREAD_COUNTS:

        values = [

            lookup[
                (size, threads)
            ]["estimated_fps"]

            for size in RESOLUTIONS
        ]

        plt.plot(

            RESOLUTIONS,

            values,

            marker="o",

            linewidth=2,

            label=f"{threads} thread(s)"
        )

    plt.xticks(RESOLUTIONS)

    plt.xlabel("Inference resolution")
    plt.ylabel("Estimated processing FPS")

    plt.title("CPU Processing Throughput")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "02_cpu_throughput.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # GRAPH 3: MEAN VS P95 LATENCY
    # ======================================

    names = [

        f"{r['resolution']}/T{r['cpu_threads']}"

        for r in results
    ]

    x = np.arange(len(results))

    plt.figure(figsize=(12, 6))

    plt.bar(

        x - 0.18,

        [r["mean_latency_ms"] for r in results],

        width=0.36,

        label="Mean"
    )

    plt.bar(

        x + 0.18,

        [r["p95_latency_ms"] for r in results],

        width=0.36,

        label="P95"
    )

    plt.xticks(x, names, rotation=30)

    plt.ylabel("Latency (ms)")

    plt.title(
        "CPU Latency and Tail Latency"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "03_cpu_tail_latency.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # GRAPH 4: PROCESS MEMORY
    # ======================================

    plt.figure(figsize=(12, 6))

    plt.bar(

        names,

        [
            r["sampled_peak_rss_mib"]
            for r in results
        ]
    )

    plt.xticks(rotation=30)

    plt.ylabel("Sampled process RSS (MiB)")

    plt.title(
        "CPU Inference Process Memory"
    )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "04_cpu_memory.png",
        dpi=300
    )

    plt.close()


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    torch.set_num_interop_threads(1)

    verify_environment()

    images = load_benchmark_images()

    results = []

    all_detailed_rows = []

    total_configurations = (
        len(RESOLUTIONS)
        * len(THREAD_COUNTS)
    )

    configuration = 0

    for size in RESOLUTIONS:

        for threads in THREAD_COUNTS:

            configuration += 1

            print(
                f"\nCONFIGURATION "
                f"{configuration}/{total_configurations}"
            )

            summary, details = benchmark(

                size,

                threads,

                images
            )

            results.append(summary)

            all_detailed_rows.extend(details)

            # Save completed configurations
            # incrementally.

            save_csv(

                OUTPUT / "cpu_benchmark_summary.csv",

                results
            )

            save_csv(

                OUTPUT / "cpu_benchmark_per_image.csv",

                all_detailed_rows
            )

    print_comparison(results)

    generate_plots(results)

    print("\n" + "=" * 75)

    print("CPU BENCHMARK COMPLETE")

    print("=" * 75)

    print("Configurations:", len(results))

    print(

        "Timed image inference instances:",

        sum(r["images"] for r in results)
    )

    print(
        "Warmup inferences:",
        len(results) * WARMUP_ITERATIONS
    )

    print(
        "Predictor initialization inferences:",
        len(results)
    )

    print("\nOutput directory:", OUTPUT)

    print("\nGENERATED REPORTS:")

    for path in sorted(OUTPUT.glob("*.csv")):

        print(path)

    for path in sorted(OUTPUT.glob("*.png")):

        print(path)

    print("\nIMPORTANT LIMITATIONS:")

    print(
        "Laptop CPU performance does not "
        "represent Raspberry Pi performance."
    )

    print(
        "Process RSS includes Python, libraries, "
        "preloaded images and allocator overhead."
    )

    print(
        "Sampled RSS is not the guaranteed "
        "instantaneous peak memory."
    )

    print(
        "Memory allocations may persist "
        "between benchmark configurations."
    )

    print(
        "Thread count is not CPU core affinity."
    )

    print(
        "Wall latency includes predict() overhead "
        "but excludes camera and disk acquisition."
    )

    print(
        "Detection counts are not accuracy metrics."
    )

    print(
        "The original test set was not used."
    )

    print("\nCPU INFERENCE BENCHMARK COMPLETE")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
