from pathlib import Path
from time import perf_counter
from datetime import datetime

import argparse
import csv
import platform

import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "camera_diagnostic_results"

REQUEST_WIDTH = 1920
REQUEST_HEIGHT = 1080
REQUEST_FPS = 30

WARMUP_FRAMES = 30
BENCHMARK_FRAMES = 100

SAVE_INTERVAL = 10


# ==========================================
# IMAGE QUALITY ASSESSMENT
# ==========================================

def assess_quality(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    sharpness = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    brightness = float(
        gray.mean()
    )

    contrast = float(
        gray.std()
    )

    dark_percentage = float(
        np.mean(gray <= 10) * 100
    )

    bright_percentage = float(
        np.mean(gray >= 245) * 100
    )

    height, width = gray.shape

    return {
        "width": width,
        "height": height,
        "laplacian_variance": sharpness,
        "mean_brightness": brightness,
        "contrast_std": contrast,
        "dark_pixels_pct": dark_percentage,
        "bright_pixels_pct": bright_percentage
    }


# ==========================================
# CAMERA INITIALIZATION
# ==========================================

def open_camera(index):

    if platform.system() == "Windows":

        backend = cv2.CAP_DSHOW

    else:

        backend = cv2.CAP_ANY

    camera = cv2.VideoCapture(
        index,
        backend
    )

    if not camera.isOpened():

        camera.release()

        camera = cv2.VideoCapture(
            index,
            cv2.CAP_ANY
        )

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            f"Could not open camera index {index}."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        REQUEST_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        REQUEST_HEIGHT
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        REQUEST_FPS
    )

    return camera


# ==========================================
# SAVE CSV REPORTS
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
# MAIN CAMERA BENCHMARK
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    parser.add_argument(
        "--preview",
        action="store_true"
    )

    args = parser.parse_args()

    cv2.setNumThreads(1)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_dir = OUTPUT / timestamp

    frame_dir = run_dir / "frames"

    frame_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("=" * 75)
    print("PCB CAMERA ACQUISITION DIAGNOSTICS")
    print("=" * 75)

    print("Platform:", platform.platform())
    print("OpenCV:", cv2.__version__)
    print("Camera index:", args.camera)

    print(
        "Requested resolution:",
        REQUEST_WIDTH,
        "x",
        REQUEST_HEIGHT
    )

    print("Requested FPS:", REQUEST_FPS)

    camera = open_camera(args.camera)

    rows = []
    failed_reads = 0
    warmup_failures = 0
    saved_frames = 0

    try:

        print(
            "Camera backend:",
            camera.getBackendName()
        )

        print(
            "Reported resolution:",
            int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "x",
            int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        )

        print(
            "Reported camera FPS:",
            camera.get(cv2.CAP_PROP_FPS)
        )

        print("\nWarming up camera...")

        for _ in range(WARMUP_FRAMES):

            success, frame = camera.read()

            if not success or frame is None:

                warmup_failures += 1

        print("Warmup complete.")
        print("Warmup failures:", warmup_failures)

        print("\nStarting frame acquisition...")

        benchmark_start = perf_counter()

        for index in range(
            1,
            BENCHMARK_FRAMES + 1
        ):

            acquisition_start = perf_counter()

            success, frame = camera.read()

            acquisition_ms = (
                perf_counter() - acquisition_start
            ) * 1000

            if not success or frame is None:

                failed_reads += 1

                print(
                    f"Frame {index}: READ FAILED"
                )

                continue

            quality_start = perf_counter()

            quality = assess_quality(frame)

            quality_ms = (
                perf_counter() - quality_start
            ) * 1000

            rows.append({

                "frame": index,

                "acquisition_ms": acquisition_ms,

                "quality_assessment_ms": quality_ms,

                **quality
            })

            if (
                index == 1
                or index % SAVE_INTERVAL == 0
            ):

                saved = cv2.imwrite(

                    str(
                        frame_dir
                        / f"frame_{index:04d}.png"
                    ),

                    frame
                )

                if saved:
                    saved_frames += 1

            if index % 10 == 0:

                print(

                    f"Frame {index:03d} | "

                    f"Size: {quality['width']}x"
                    f"{quality['height']} | "

                    f"Sharpness: "
                    f"{quality['laplacian_variance']:.2f} | "

                    f"Brightness: "
                    f"{quality['mean_brightness']:.2f} | "

                    f"Read: {acquisition_ms:.2f} ms"
                )

            if args.preview:

                display = frame.copy()

                cv2.putText(

                    display,

                    f"Sharpness: "
                    f"{quality['laplacian_variance']:.1f}",

                    (15, 35),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.8,

                    (0, 255, 0),

                    2
                )

                cv2.putText(

                    display,

                    f"Brightness: "
                    f"{quality['mean_brightness']:.1f}",

                    (15, 70),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.8,

                    (0, 255, 0),

                    2
                )

                preview = cv2.resize(

                    display,

                    (960, 540)
                )

                cv2.imshow(
                    "PCB Camera Diagnostics",
                    preview
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    print("Stopped by user.")
                    break

        elapsed = (
            perf_counter() - benchmark_start
        )

    finally:

        camera.release()

        if args.preview:

            cv2.destroyAllWindows()

    if not rows:

        raise RuntimeError(
            "No valid camera frames acquired."
        )

    save_csv(

        run_dir / "frame_quality.csv",

        rows
    )

    acquisition_times = np.array([

        row["acquisition_ms"]

        for row in rows
    ])

    quality_times = np.array([

        row["quality_assessment_ms"]

        for row in rows
    ])

    summary = {

        "camera_index": args.camera,

        "successful_frames": len(rows),

        "failed_reads": failed_reads,

        "warmup_failures": warmup_failures,

        "saved_frames": saved_frames,

        "captured_width": rows[0]["width"],

        "captured_height": rows[0]["height"],

        "mean_acquisition_ms":
            float(acquisition_times.mean()),

        "p95_acquisition_ms":
            float(
                np.percentile(
                    acquisition_times, 95
                )
            ),

        "mean_quality_assessment_ms":
            float(quality_times.mean()),

        "observed_diagnostic_loop_fps":
            len(rows) / max(elapsed, 1e-12),

        "mean_sharpness":
            float(np.mean([
                row["laplacian_variance"]
                for row in rows
            ])),

        "mean_brightness":
            float(np.mean([
                row["mean_brightness"]
                for row in rows
            ])),

        "mean_contrast":
            float(np.mean([
                row["contrast_std"]
                for row in rows
            ])),

        "mean_dark_pixels_pct":
            float(np.mean([
                row["dark_pixels_pct"]
                for row in rows
            ])),

        "mean_bright_pixels_pct":
            float(np.mean([
                row["bright_pixels_pct"]
                for row in rows
            ]))
    }

    save_csv(

        run_dir / "camera_summary.csv",

        [summary]
    )

    print("\n" + "=" * 75)
    print("FINAL CAMERA DIAGNOSTIC SUMMARY")
    print("=" * 75)

    for key, value in summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\nOutput directory:", run_dir)

    print("\nIMPORTANT LIMITATIONS:")

    print(
        "Camera-reported FPS may differ "
        "from actual capture throughput."
    )

    print(
        "Diagnostic loop FPS includes quality "
        "assessment, image saving and optional preview."
    )

    print(
        "Frame read duration does not measure "
        "sensor-to-application latency."
    )

    print(
        "Sharpness and exposure thresholds "
        "have not been calibrated."
    )

    print(
        "No defect inference was performed."
    )

    print(
        "\nCAMERA DIAGNOSTICS COMPLETE"
    )


if __name__ == "__main__":

    main()