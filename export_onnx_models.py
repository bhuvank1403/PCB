
from pathlib import Path
from time import perf_counter

import csv
import json
import shutil
import hashlib

import cv2
import torch
import numpy as np
import onnx
import onnxruntime as ort
import ultralytics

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

OUTPUT = BASE / "onnx_export_results"

RESOLUTIONS = [640, 800, 960]

OPSET = 17
CLASS_COUNT = 6
CPU_THREADS = 4
VERIFY_IMAGES = 5

EXPECTED_HASH = (
    "495193c2bdcf93d1795668f0956d1f891"
    "ba8bea9226a25f4a6a530bac01f3a63"
)

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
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
# UTILITY FUNCTIONS
# ==========================================

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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
# ENVIRONMENT VERIFICATION
# ==========================================

def verify_environment():

    print("=" * 75)
    print("PCB ONNX MODEL EXPORT AND VERIFICATION")
    print("=" * 75)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    model_hash = sha256(MODEL_PATH)

    if model_hash != EXPECTED_HASH:

        raise RuntimeError(
            "M2 checkpoint hash mismatch."
        )

    if (
        "CPUExecutionProvider"
        not in ort.get_available_providers()
    ):

        raise RuntimeError(
            "ONNX CPU provider unavailable."
        )

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output directory already exists: "
            f"{OUTPUT}"
        )

    OUTPUT.mkdir(parents=True)

    print("Checkpoint:", MODEL_PATH)

    print("Checkpoint SHA-256:", model_hash)

    print("M2 checkpoint identity: VERIFIED")

    print("PyTorch:", torch.__version__)
    print("Ultralytics:", ultralytics.__version__)
    print("ONNX:", onnx.__version__)
    print("ONNX Runtime:", ort.__version__)
    print("NumPy:", np.__version__)

    print(
        "Available providers:",
        ort.get_available_providers()
    )

    print("Export resolutions:", RESOLUTIONS)
    print("Precision: FP32")
    print("Batch size: 1")
    print("ONNX opset:", OPSET)
    print("Dynamic input: False")
    print("Embedded NMS: False")
    print("Inference provider: CPU")


# ==========================================
# LOAD VERIFICATION IMAGES
# ==========================================

def load_verification_images():

    paths = sorted([

        p for p in IMAGE_DIR.iterdir()

        if p.suffix.lower() in EXTENSIONS
    ])

    if len(paths) != 200:

        raise RuntimeError(
            f"Expected 200 validation images, "
            f"found {len(paths)}"
        )

    indices = np.linspace(
        0,
        len(paths) - 1,
        VERIFY_IMAGES,
        dtype=int
    )

    samples = []

    for index in indices:

        path = paths[index]

        image = cv2.imread(str(path))

        if image is None:

            raise RuntimeError(
                f"Unreadable image: {path}"
            )

        if image.shape[:2] != (640, 640):

            raise RuntimeError(
                f"Unexpected image shape: {path}"
            )

        samples.append(
            (path.name, image)
        )

    print("\nVerification images:")

    for name, _ in samples:

        print(name)

    return samples


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess(image, size):

    # Resize square source image.

    resized = cv2.resize(

        image,

        (size, size),

        interpolation=cv2.INTER_LINEAR
    )

    # BGR to RGB.

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    # HWC to CHW.

    tensor = rgb.transpose(2, 0, 1)

    # Convert to FP32 and normalize.

    tensor = np.ascontiguousarray(

        tensor,

        dtype=np.float32
    )

    tensor /= 255.0

    # Add batch dimension.

    tensor = tensor[None, ...]

    return tensor


# ==========================================
# EXTRACT PYTORCH OUTPUT TENSOR
# ==========================================

def extract_tensor(output):

    if isinstance(output, torch.Tensor):

        return output

    if isinstance(output, (tuple, list)):

        for item in output:

            if isinstance(item, torch.Tensor):

                return item

    raise RuntimeError(
        "Could not extract PyTorch output tensor."
    )


# ==========================================
# LOAD PYTORCH REFERENCE MODEL
# ==========================================

def load_pytorch_reference():

    model = YOLO(str(MODEL_PATH))

    if model.names != CLASS_NAMES:

        raise RuntimeError(
            f"Unexpected class mapping: {model.names}"
        )

    network = model.model

    network = network.to("cpu")

    network = network.float()

    network.eval()

    network.fuse()

    network.eval()

    print("\nPyTorch FP32 reference loaded.")

    return network


# ==========================================
# EXPORT ONE ONNX MODEL
# ==========================================

def export_model(size):

    print("\n" + "=" * 75)

    print(
        f"EXPORTING M2 ONNX: {size} x {size}"
    )

    print("=" * 75)

    export_dir = OUTPUT / f"export_{size}"

    export_dir.mkdir()

    # Copy checkpoint to preserve
    # the original training directory.

    checkpoint_copy = (
        export_dir / f"M2_FP32_{size}.pt"
    )

    shutil.copy2(

        MODEL_PATH,

        checkpoint_copy
    )

    if sha256(checkpoint_copy) != EXPECTED_HASH:

        raise RuntimeError(
            "Checkpoint copy verification failed."
        )

    model = YOLO(str(checkpoint_copy))

    start = perf_counter()

    exported = model.export(

        format="onnx",

        imgsz=size,

        batch=1,

        device="cpu",

        dynamic=False,

        simplify=True,

        opset=OPSET,

        nms=False
    )

    export_seconds = (
        perf_counter() - start
    )

    exported_path = Path(exported)

    if not exported_path.exists():

        raise FileNotFoundError(
            exported_path
        )

    final_path = (
        OUTPUT / f"M2_FP32_{size}.onnx"
    )

    shutil.move(

        str(exported_path),

        str(final_path)
    )

    del model

    # Remove only the temporary checkpoint.

    checkpoint_copy.unlink()

    print("\nExport successful.")

    print("ONNX model:", final_path)

    print(
        f"ONNX size: "
        f"{final_path.stat().st_size / 1e6:.2f} MB"
    )

    print(
        f"Export duration: "
        f"{export_seconds:.2f} seconds"
    )

    return final_path, export_seconds


# ==========================================
# ONNX STRUCTURAL VALIDATION
# ==========================================

def validate_onnx(path, size):

    graph = onnx.load(str(path))

    onnx.checker.check_model(graph)

    print("\nONNX graph validation: PASSED")

    operators = sorted({

        node.op_type

        for node in graph.graph.node
    })

    node_count = len(graph.graph.node)

    print("Graph nodes:", node_count)

    print("Operator types:", operators)

    # Verify floating-point initializer precision.

    floating_types = {

        onnx.TensorProto.FLOAT,

        onnx.TensorProto.FLOAT16,

        onnx.TensorProto.DOUBLE,

        onnx.TensorProto.BFLOAT16
    }

    non_fp32 = [

        initializer.name

        for initializer in graph.graph.initializer

        if initializer.data_type in floating_types

        and initializer.data_type
        != onnx.TensorProto.FLOAT
    ]

    if non_fp32:

        raise RuntimeError(
            f"Non-FP32 floating initializers: "
            f"{non_fp32[:10]}"
        )

    print(
        "Floating-point initializer check: PASSED"
    )

    # Configure ONNX Runtime.

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS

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

    inputs = session.get_inputs()

    outputs = session.get_outputs()

    if len(inputs) != 1:

        raise RuntimeError(
            "Unexpected number of ONNX inputs."
        )

    if len(outputs) != 1:

        raise RuntimeError(
            "Unexpected number of ONNX outputs."
        )

    input_info = inputs[0]

    output_info = outputs[0]

    expected_input_shape = [
        1, 3, size, size
    ]

    if (
        list(input_info.shape)
        != expected_input_shape
    ):

        raise RuntimeError(

            f"Unexpected input shape: "
            f"{input_info.shape}"
        )

    if input_info.type != "tensor(float)":

        raise RuntimeError(
            f"Expected FP32 input: "
            f"{input_info.type}"
        )

    if output_info.type != "tensor(float)":

        raise RuntimeError(
            f"Expected FP32 output: "
            f"{output_info.type}"
        )

    # Calculate detection candidates from
    # P3, P4 and P5 detection scales.

    expected_predictions = sum(

        (size // stride) ** 2

        for stride in [8, 16, 32]
    )

    expected_output_shape = [

        1,

        4 + CLASS_COUNT,

        expected_predictions
    ]

    if (
        list(output_info.shape)
        != expected_output_shape
    ):

        raise RuntimeError(

            f"Unexpected output shape: "
            f"{output_info.shape}"
        )

    print(
        "Execution providers:",
        session.get_providers()
    )

    print("Input name:", input_info.name)

    print("Input shape:", input_info.shape)

    print("Input type:", input_info.type)

    print("Output name:", output_info.name)

    print("Output shape:", output_info.shape)

    print("Output type:", output_info.type)

    print(
        "Expected predictions:",
        expected_predictions
    )

    print("Static tensor verification: PASSED")

    return (

        session,

        input_info.name,

        node_count,

        operators
    )


# ==========================================
# PYTORCH VS ONNX NUMERICAL COMPARISON
# ==========================================

def compare_outputs(
    reference,
    session,
    input_name,
    size,
    images
):

    print("\nPYTORCH VS ONNX NUMERICAL COMPARISON")

    rows = []

    for name, image in images:

        x = preprocess(image, size)

        # PyTorch inference.

        with torch.inference_mode():

            pt_result = reference(

                torch.from_numpy(x)
            )

            pt_output = (

                extract_tensor(pt_result)

                .detach()

                .cpu()

                .numpy()
            )

        # ONNX Runtime inference.

        ort_output = session.run(

            None,

            {input_name: x}

        )[0]

        if pt_output.shape != ort_output.shape:

            raise RuntimeError(

                f"Output shape mismatch: "

                f"PT={pt_output.shape}, "

                f"ONNX={ort_output.shape}"
            )

        if (

            not np.isfinite(pt_output).all()

            or not np.isfinite(ort_output).all()
        ):

            raise RuntimeError(
                "Non-finite inference output."
            )

        difference = np.abs(

            pt_output - ort_output
        )

        # First four channels:
        # decoded bounding-box coordinates.

        box_diff = difference[:, :4, :]

        # Remaining six channels:
        # defect classification scores.

        score_diff = difference[:, 4:, :]

        box_close = np.allclose(

            pt_output[:, :4, :],

            ort_output[:, :4, :],

            rtol=1e-4,

            atol=0.05
        )

        score_close = np.allclose(

            pt_output[:, 4:, :],

            ort_output[:, 4:, :],

            rtol=1e-3,

            atol=1e-4
        )

        passed = bool(
            box_close and score_close
        )

        row = {

            "resolution": size,

            "image": name,

            "mean_box_abs_error":

                float(box_diff.mean()),

            "max_box_abs_error":

                float(box_diff.max()),

            "mean_score_abs_error":

                float(score_diff.mean()),

            "max_score_abs_error":

                float(score_diff.max()),

            "box_check_passed": bool(box_close),

            "score_check_passed": bool(score_close),

            "numerical_check_passed": passed
        }

        rows.append(row)

        print(

            f"{name} | "

            f"Box max error: "
            f"{row['max_box_abs_error']:.6f} | "

            f"Score max error: "
            f"{row['max_score_abs_error']:.8f} | "

            f"{'PASS' if passed else 'REVIEW'}"
        )

    return rows


# ==========================================
# FINAL EXPORT SUMMARY
# ==========================================

def print_summary(summary):

    print("\n" + "=" * 100)

    print("FINAL ONNX EXPORT SUMMARY")

    print("=" * 100)

    print(

        f"{'Resolution':14s}"

        f"{'Size MB':>12s}"

        f"{'Nodes':>10s}"

        f"{'Predictions':>15s}"

        f"{'Checks':>12s}"

        f"{'Status':>12s}"
    )

    for row in summary:

        status = (

            "PASS"

            if row["numerical_passes"]
            == VERIFY_IMAGES

            else "REVIEW"
        )

        print(

            f"{row['resolution']:14d}"

            f"{row['onnx_size_mb']:12.2f}"

            f"{row['graph_nodes']:10d}"

            f"{row['predictions']:15d}"

            f"{row['numerical_passes']:>7d}"

            f"/{VERIFY_IMAGES:<4d}"

            f"{status:>12s}"
        )


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    cv2.setNumThreads(1)

    verify_environment()

    images = load_verification_images()

    reference = load_pytorch_reference()

    summary = []

    numerical_rows = []

    for size in RESOLUTIONS:

        path, export_seconds = (
            export_model(size)
        )

        (
            session,
            input_name,
            nodes,
            operators
        ) = validate_onnx(path, size)

        rows = compare_outputs(

            reference,

            session,

            input_name,

            size,

            images
        )

        numerical_rows.extend(rows)

        passes = sum(

            r["numerical_check_passed"]

            for r in rows
        )

        predictions = sum(

            (size // stride) ** 2

            for stride in [8, 16, 32]
        )

        summary.append({

            "resolution": size,

            "onnx_model": str(path),

            "onnx_size_mb":

                path.stat().st_size / 1e6,

            "onnx_sha256": sha256(path),

            "source_checkpoint_sha256":

                EXPECTED_HASH,

            "graph_nodes": nodes,

            "predictions": predictions,

            "export_seconds": export_seconds,

            "opset": OPSET,

            "numerical_passes": passes,

            "numerical_checks": VERIFY_IMAGES,

            "precision": "FP32"
        })

        metadata = {

            "resolution": size,

            "source_checkpoint": str(MODEL_PATH),

            "source_checkpoint_sha256":

                EXPECTED_HASH,

            "input_shape": [1, 3, size, size],

            "output_shape": [

                1,

                CLASS_COUNT + 4,

                predictions
            ],

            "class_names": CLASS_NAMES,

            "operators": operators,

            "opset": OPSET,

            "onnx_runtime_version":
                ort.__version__,

            "onnx_version":
                onnx.__version__,

            "ultralytics_version":
                ultralytics.__version__,

            "pytorch_version":
                torch.__version__,

            "precision": "FP32",

            "embedded_nms": False,

            "dynamic_input": False
        }

        metadata_path = (

            OUTPUT

            / f"M2_FP32_{size}_metadata.json"
        )

        metadata_path.write_text(

            json.dumps(metadata, indent=2),

            encoding="utf-8"
        )

        # Save incremental results.

        save_csv(

            OUTPUT / "onnx_export_summary.csv",

            summary
        )

        save_csv(

            OUTPUT / "onnx_numerical_comparison.csv",

            numerical_rows
        )

        del session

    print_summary(summary)

    # Verify that the original trained
    # model has not been modified.

    if sha256(MODEL_PATH) != EXPECTED_HASH:

        raise RuntimeError(
            "Original checkpoint was modified."
        )

    print("\nOriginal checkpoint unchanged: YES")

    print("Total exported models:", len(summary))

    print(
        "Numerical comparisons:",
        len(numerical_rows)
    )

    print(

        "Numerical checks passed:",

        sum(

            r["numerical_check_passed"]

            for r in numerical_rows
        )
    )

    print("\nOutput directory:", OUTPUT)

    print("\nGenerated ONNX files:")

    for path in sorted(OUTPUT.glob("*.onnx")):

        print(path)

    print("\nIMPORTANT LIMITATIONS:")

    print(

        "Numerical similarity does not replace "

        "dataset-wide detection evaluation."
    )

    print(

        "ONNX files do not contain embedded NMS."
    )

    print(

        "No model quantization was performed."
    )

    print(

        "The original test set was not used."
    )

    if all(

        r["numerical_check_passed"]

        for r in numerical_rows
    ):

        print(

            "\nONNX EXPORT AND VERIFICATION COMPLETE"
        )

    else:

        print(

            "\nONNX EXPORT COMPLETE - "

            "NUMERICAL REVIEW REQUIRED"
        )


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
