from pathlib import Path
from time import perf_counter
from collections import Counter, defaultdict

import csv
import json
import random
import hashlib
import shutil
import gc

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod
)

from onnxruntime.quantization.shape_inference import (
    quant_pre_process
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

DATASET = BASE / "pcb_group_disjoint_yolo"

TRAIN_DIR = DATASET / "images/train"
VAL_DIR = DATASET / "images/val"

SOURCE = BASE / "onnx_export_results"

OUTPUT = BASE / "onnx_int8_results"

RESOLUTIONS = [640, 800, 960]

CALIBRATION_IMAGES = 100
VERIFICATION_IMAGES = 5

CPU_THREADS = 4
SEED = 42

EXPECTED_TRAIN_IMAGES = 800
EXPECTED_VAL_IMAGES = 200

EXPECTED_HASH = (
    "495193c2bdcf93d1795668f0956d1f891"
    "ba8bea9226a25f4a6a530bac01f3a63"
)

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}


# ==========================================
# GENERAL UTILITIES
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


def list_images(directory):

    return sorted([

        path for path in directory.iterdir()

        if path.suffix.lower() in EXTENSIONS
    ])


def group_id(path):

    return path.stem.split("_")[0]


def model_size_mb(path):

    return path.stat().st_size / 1e6


# ==========================================
# ENVIRONMENT VERIFICATION
# ==========================================

def verify_environment():

    print("=" * 75)
    print("PCB ONNX INT8 STATIC QUANTIZATION")
    print("=" * 75)

    print("ONNX:", onnx.__version__)
    print("ONNX Runtime:", ort.__version__)

    print(
        "Available providers:",
        ort.get_available_providers()
    )

    if (
        "CPUExecutionProvider"
        not in ort.get_available_providers()
    ):

        raise RuntimeError(
            "CPUExecutionProvider unavailable."
        )

    required = [

        TRAIN_DIR,
        VAL_DIR,

        SOURCE / "onnx_export_summary.csv"
    ]

    for size in RESOLUTIONS:

        required.append(

            SOURCE / f"M2_FP32_{size}.onnx"
        )

    for path in required:

        if not path.exists():
            raise FileNotFoundError(path)

    with (
        SOURCE / "onnx_export_summary.csv"
    ).open(
        encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    lookup = {

        int(row["resolution"]): row

        for row in rows
    }

    for size in RESOLUTIONS:

        path = SOURCE / f"M2_FP32_{size}.onnx"

        row = lookup[size]

        if sha256(path) != row["onnx_sha256"]:

            raise RuntimeError(
                f"ONNX source hash mismatch: {path}"
            )

        if (
            row["source_checkpoint_sha256"]
            != EXPECTED_HASH
        ):

            raise RuntimeError(
                "Source checkpoint mismatch."
            )

        if (
            int(row["numerical_passes"])
            != int(row["numerical_checks"])
        ):

            raise RuntimeError(
                "Source numerical checks incomplete."
            )

    if OUTPUT.exists():

        raise FileExistsError(

            f"Output already exists: {OUTPUT}. "

            "Preserve or rename the previous "
            "experiment directory before rerunning."
        )

    OUTPUT.mkdir(parents=True)

    print("Source ONNX models: VERIFIED")
    print("Source checkpoint identity: VERIFIED")

    print("Quantization format: QDQ")
    print("Activation quantization: QInt8")
    print("Weight quantization: QInt8")
    print("Per-channel weights: True")
    print("Calibration method: MinMax")
    print("Target operators: Conv")

    print("Resolutions:", RESOLUTIONS)
    print("Calibration images:", CALIBRATION_IMAGES)


# ==========================================
# CALIBRATION DATASET SELECTION
# ==========================================

def select_calibration_images():

    train = list_images(TRAIN_DIR)

    val = list_images(VAL_DIR)

    if len(train) != EXPECTED_TRAIN_IMAGES:

        raise RuntimeError(
            f"Unexpected training count: {len(train)}"
        )

    if len(val) != EXPECTED_VAL_IMAGES:

        raise RuntimeError(
            f"Unexpected validation count: {len(val)}"
        )

    train_groups = {
        group_id(path) for path in train
    }

    val_groups = {
        group_id(path) for path in val
    }

    overlap = train_groups & val_groups

    if overlap:

        raise RuntimeError(
            f"Training-validation group overlap: "
            f"{overlap}"
        )

    print("\nTraining groups:", sorted(train_groups))

    print("Validation groups:", sorted(val_groups))

    print("Training-validation group overlap: 0")

    # Stratified selection by training group.

    grouped = defaultdict(list)

    for path in train:

        grouped[group_id(path)].append(path)

    rng = random.Random(SEED)

    # Allocate calibration images roughly
    # proportional to the group populations.

    allocations = {}

    fractions = []

    for group, paths in sorted(grouped.items()):

        exact = (

            CALIBRATION_IMAGES

            * len(paths)

            / len(train)
        )

        allocations[group] = int(exact)

        fractions.append(

            (exact - int(exact), group)
        )

    remaining = (

        CALIBRATION_IMAGES

        - sum(allocations.values())
    )

    for _, group in sorted(

        fractions,

        reverse=True

    )[:remaining]:

        allocations[group] += 1

    selected = []

    for group, paths in sorted(grouped.items()):

        chosen = rng.sample(

            paths,

            allocations[group]
        )

        selected.extend(chosen)

    rng.shuffle(selected)

    if len(selected) != CALIBRATION_IMAGES:

        raise RuntimeError(
            "Incorrect calibration image count."
        )

    if len(set(selected)) != CALIBRATION_IMAGES:

        raise RuntimeError(
            "Duplicate calibration images."
        )

    manifest = []

    for path in selected:

        manifest.append({

            "image": path.name,

            "group": group_id(path),

            "split": "train",

            "sha256": sha256(path)
        })

    save_csv(

        OUTPUT / "calibration_manifest.csv",

        manifest
    )

    print("\nCALIBRATION GROUP DISTRIBUTION")

    for group, count in sorted(

        Counter(
            group_id(path)
            for path in selected
        ).items()
    ):

        print(f"{group}: {count}")

    print(
        "Calibration images:",
        len(selected)
    )

    print("Validation images used for calibration: 0")

    print("Test images used for calibration: 0")

    return selected


# ==========================================
# SELECT VERIFICATION IMAGES
# ==========================================

def select_verification_images():

    paths = list_images(VAL_DIR)

    indices = np.linspace(

        0,

        len(paths) - 1,

        VERIFICATION_IMAGES,

        dtype=int
    )

    selected = [

        paths[index]

        for index in indices
    ]

    save_csv(

        OUTPUT / "verification_manifest.csv",

        [

            {
                "image": path.name,

                "group": group_id(path),

                "split": "val"
            }

            for path in selected
        ]
    )

    return selected


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess(path, size):

    image = cv2.imread(str(path))

    if image is None:

        raise RuntimeError(
            f"Unreadable image: {path}"
        )

    if image.shape[:2] != (640, 640):

        raise RuntimeError(
            f"Unexpected image shape: {path}"
        )

    image = cv2.resize(

        image,

        (size, size),

        interpolation=cv2.INTER_LINEAR
    )

    image = cv2.cvtColor(

        image,

        cv2.COLOR_BGR2RGB
    )

    tensor = np.ascontiguousarray(

        image.transpose(2, 0, 1),

        dtype=np.float32
    )

    tensor /= 255.0

    return tensor[None, ...]


# ==========================================
# ONNX CALIBRATION DATA READER
# ==========================================

class PCBDataReader(CalibrationDataReader):

    def __init__(
        self,
        paths,
        size,
        input_name
    ):

        self.paths = paths

        self.size = size

        self.input_name = input_name

        self.index = 0

    def get_next(self):

        if self.index >= len(self.paths):

            return None

        path = self.paths[self.index]

        self.index += 1

        tensor = preprocess(

            path,

            self.size
        )

        if self.index % 20 == 0:

            print(

                f"Calibration inputs supplied: "

                f"{self.index}/{len(self.paths)}"
            )

        return {

            self.input_name: tensor
        }

    def rewind(self):

        self.index = 0


# ==========================================
# CREATE CPU SESSION
# ==========================================

def create_session(path):

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS

    options.inter_op_num_threads = 1

    options.execution_mode = (

        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (

        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(

        str(path),

        sess_options=options,

        providers=["CPUExecutionProvider"]
    )


# ==========================================
# QUANTIZE ONE MODEL
# ==========================================

def quantize_model(size, calibration_paths):

    print("\n" + "=" * 75)

    print(

        f"STATIC INT8 QUANTIZATION: "

        f"{size} x {size}"
    )

    print("=" * 75)

    source_path = (

        SOURCE / f"M2_FP32_{size}.onnx"
    )

    prepared_path = (

        OUTPUT / f"M2_FP32_{size}_prepared.onnx"
    )

    int8_path = (

        OUTPUT / f"M2_INT8_QDQ_{size}.onnx"
    )

    source_hash = sha256(source_path)

    print("\nPreparing ONNX graph...")

    preprocess_start = perf_counter()

    quant_pre_process(

        input_model_path=str(source_path),

        output_model_path=str(prepared_path),

        skip_optimization=True,

        skip_onnx_shape=False,

        skip_symbolic_shape=False
    )

    preprocess_seconds = (

        perf_counter() - preprocess_start
    )

    onnx.checker.check_model(

        str(prepared_path)
    )

    original = onnx.load(str(source_path))

    original_metadata = {

        item.key: item.value

        for item in original.metadata_props
    }

    del original

    prepared = onnx.load(str(prepared_path))

    input_name = prepared.graph.input[0].name

    del prepared

    reader = PCBDataReader(

        calibration_paths,

        size,

        input_name
    )

    print("\nStarting static calibration...")

    start = perf_counter()

    quantize_static(

        model_input=str(prepared_path),

        model_output=str(int8_path),

        calibration_data_reader=reader,

        quant_format=QuantFormat.QDQ,

        activation_type=QuantType.QInt8,

        weight_type=QuantType.QInt8,

        per_channel=True,

        reduce_range=False,

        calibrate_method=CalibrationMethod.MinMax,

        op_types_to_quantize=["Conv"]
    )

    quant_seconds = (

        perf_counter() - start
    )

    if not int8_path.exists():

        raise FileNotFoundError(int8_path)

    # Preserve Ultralytics metadata required
    # for subsequent detection evaluation.

    quantized = onnx.load(str(int8_path))

    metadata = {

        item.key: item.value

        for item in quantized.metadata_props
    }

    metadata.update(original_metadata)

    metadata["pcb_quantization"] = (

        "static QDQ Conv S8S8 per-channel MinMax"
    )

    onnx.helper.set_model_props(

        quantized,

        metadata
    )

    onnx.save(

        quantized,

        str(int8_path)
    )

    del quantized

    if sha256(source_path) != source_hash:

        raise RuntimeError(
            "Original FP32 model was modified."
        )

    print("\nQuantization completed.")

    print(

        f"Graph preparation: "

        f"{preprocess_seconds:.2f} seconds"
    )

    print(

        f"Calibration and quantization: "

        f"{quant_seconds:.2f} seconds"
    )

    print("INT8 model:", int8_path)

    return (

        source_path,

        int8_path,

        preprocess_seconds,

        quant_seconds
    )


# ==========================================
# VALIDATE QUANTIZED STRUCTURE
# ==========================================

def verify_quantized_model(path, size):

    graph = onnx.load(str(path))

    onnx.checker.check_model(graph)

    operators = Counter(

        node.op_type

        for node in graph.graph.node
    )

    int8_initializers = [

        tensor

        for tensor in graph.graph.initializer

        if tensor.data_type == onnx.TensorProto.INT8
    ]

    int8_initializer_bytes = sum(

        onnx.numpy_helper.to_array(tensor).nbytes

        for tensor in int8_initializers
    )

    initializer_count = len(

        graph.graph.initializer
    )

    if not int8_initializers:

        raise RuntimeError(

            "No signed INT8 initializers found."
        )

    if operators["QuantizeLinear"] == 0:

        raise RuntimeError(

            "No QuantizeLinear nodes found."
        )

    if operators["DequantizeLinear"] == 0:

        raise RuntimeError(

            "No DequantizeLinear nodes found."
        )

    session = create_session(path)

    expected_predictions = sum(

        (size // stride) ** 2

        for stride in [8, 16, 32]
    )

    expected_input = [

        1, 3, size, size
    ]

    expected_output = [

        1, 10, expected_predictions
    ]

    inputs = session.get_inputs()

    outputs = session.get_outputs()

    if len(inputs) != 1 or len(outputs) != 1:

        raise RuntimeError(
            "Unexpected input/output tensor count."
        )

    if list(inputs[0].shape) != expected_input:

        raise RuntimeError(
            f"Unexpected input shape: {inputs[0].shape}"
        )

    if list(outputs[0].shape) != expected_output:

        raise RuntimeError(
            f"Unexpected output shape: {outputs[0].shape}"
        )

    # QDQ models retain FP32 external interfaces.

    if inputs[0].type != "tensor(float)":

        raise RuntimeError(
            "Unexpected external input dtype."
        )

    if outputs[0].type != "tensor(float)":

        raise RuntimeError(
            "Unexpected external output dtype."
        )

    report = {

        "graph_nodes": len(graph.graph.node),

        "conv_nodes": operators["Conv"],

        "quantize_nodes":
            operators["QuantizeLinear"],

        "dequantize_nodes":
            operators["DequantizeLinear"],

        "total_initializers":
            initializer_count,

        "int8_initializers":
            len(int8_initializers),

        "int8_initializer_bytes":
            int8_initializer_bytes,

        "predictions":
            expected_predictions
    }

    print("\nQUANTIZED GRAPH VERIFICATION")

    print("ONNX checker: PASSED")

    print("Graph nodes:", report["graph_nodes"])

    print(

        "QuantizeLinear nodes:",

        report["quantize_nodes"]
    )

    print(

        "DequantizeLinear nodes:",

        report["dequantize_nodes"]
    )

    print(

        "INT8 initializers:",

        report["int8_initializers"]
    )

    print(

        "INT8 initializer bytes:",

        int8_initializer_bytes
    )

    print("Input shape:", inputs[0].shape)

    print("Output shape:", outputs[0].shape)

    print("External tensor precision: FP32")

    print("CPU session creation: PASSED")

    del graph

    return report, session


# ==========================================
# FP32 VS INT8 OUTPUT DIAGNOSTICS
# ==========================================

def compare_outputs(
    fp32_path,
    int8_session,
    size,
    verification_paths
):

    fp32_session = create_session(fp32_path)

    fp32_input = fp32_session.get_inputs()[0].name

    int8_input = int8_session.get_inputs()[0].name

    rows = []

    print("\nFP32 VS INT8 OUTPUT DIAGNOSTICS")

    for path in verification_paths:

        tensor = preprocess(path, size)

        fp32_output = fp32_session.run(

            None,

            {fp32_input: tensor}

        )[0]

        int8_output = int8_session.run(

            None,

            {int8_input: tensor}

        )[0]

        if fp32_output.shape != int8_output.shape:

            raise RuntimeError(

                "FP32 and INT8 output shape mismatch."
            )

        if not np.isfinite(fp32_output).all():

            raise RuntimeError(
                "Non-finite FP32 output."
            )

        if not np.isfinite(int8_output).all():

            raise RuntimeError(
                "Non-finite INT8 output."
            )

        # Separate coordinates and class scores.

        box_error = np.abs(

            fp32_output[:, :4, :]

            - int8_output[:, :4, :]
        )

        score_error = np.abs(

            fp32_output[:, 4:, :]

            - int8_output[:, 4:, :]
        )

        # Restrict an additional diagnostic to
        # FP32 candidates above confidence 0.25.

        fp32_conf = fp32_output[0, 4:, :].max(

            axis=0
        )

        active = fp32_conf >= 0.25

        active_count = int(active.sum())

        if active_count:

            active_box_error = float(

                box_error[0][:, active].mean()
            )

            active_score_error = float(

                score_error[0][:, active].mean()
            )

            fp32_classes = (

                fp32_output[0, 4:, :]

                .argmax(axis=0)
            )

            int8_classes = (

                int8_output[0, 4:, :]

                .argmax(axis=0)
            )

            active_class_agreement = float(

                np.mean(

                    fp32_classes[active]

                    == int8_classes[active]
                )
            )

        else:

            active_box_error = None

            active_score_error = None

            active_class_agreement = None

        row = {

            "resolution": size,

            "image": path.name,

            "mean_box_abs_error":
                float(box_error.mean()),

            "max_box_abs_error":
                float(box_error.max()),

            "mean_score_abs_error":
                float(score_error.mean()),

            "max_score_abs_error":
                float(score_error.max()),

            "active_fp32_candidates":
                active_count,

            "active_mean_box_error":
                active_box_error,

            "active_mean_score_error":
                active_score_error,

            "active_class_agreement":
                active_class_agreement,

            "finite_outputs": True
        }

        rows.append(row)

        print(

            f"{path.name} | "

            f"Mean box error: "

            f"{row['mean_box_abs_error']:.4f} | "

            f"Mean score error: "

            f"{row['mean_score_abs_error']:.6f} | "

            f"Finite: YES"
        )

    del fp32_session

    return rows


# ==========================================
# FINAL SUMMARY
# ==========================================

def print_summary(rows):

    print("\n" + "=" * 105)

    print("FINAL INT8 QUANTIZATION SUMMARY")

    print("=" * 105)

    print(

        f"{'Size':8s}"

        f"{'FP32 MB':>12s}"

        f"{'INT8 MB':>12s}"

        f"{'Reduction':>14s}"

        f"{'Q nodes':>12s}"

        f"{'DQ nodes':>12s}"

        f"{'Checks':>12s}"
    )

    for row in rows:

        print(

            f"{row['resolution']:8d}"

            f"{row['fp32_size_mb']:12.2f}"

            f"{row['int8_size_mb']:12.2f}"

            f"{row['size_reduction_pct']:13.2f}%"

            f"{row['quantize_nodes']:12d}"

            f"{row['dequantize_nodes']:12d}"

            f"{row['finite_checks']:6d}"

            f"/{VERIFICATION_IMAGES:<5d}"
        )


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    cv2.setNumThreads(1)

    verify_environment()

    calibration_paths = (

        select_calibration_images()
    )

    verification_paths = (

        select_verification_images()
    )

    summary = []

    diagnostics = []

    for size in RESOLUTIONS:

        (

            fp32_path,

            int8_path,

            preprocess_seconds,

            quant_seconds

        ) = quantize_model(

            size,

            calibration_paths
        )

        graph_report, session = (

            verify_quantized_model(

                int8_path,

                size
            )
        )

        rows = compare_outputs(

            fp32_path,

            session,

            size,

            verification_paths
        )

        diagnostics.extend(rows)

        fp32_size = model_size_mb(fp32_path)

        int8_size = model_size_mb(int8_path)

        reduction = (

            1 - int8_size / fp32_size

        ) * 100

        row = {

            "resolution": size,

            "fp32_model": str(fp32_path),

            "int8_model": str(int8_path),

            "fp32_sha256": sha256(fp32_path),

            "int8_sha256": sha256(int8_path),

            "fp32_size_mb": fp32_size,

            "int8_size_mb": int8_size,

            "size_reduction_pct": reduction,

            "compression_ratio":
                fp32_size / int8_size,

            "calibration_images":
                len(calibration_paths),

            "preprocess_seconds":
                preprocess_seconds,

            "quantization_seconds":
                quant_seconds,

            "finite_checks": sum(

                r["finite_outputs"]

                for r in rows
            ),

            **graph_report
        }

        summary.append(row)

        metadata = {

            **row,

            "format": "QDQ",

            "activation_type": "QInt8",

            "weight_type": "QInt8",

            "per_channel": True,

            "calibration_method": "MinMax",

            "quantized_operator_types": ["Conv"],

            "calibration_split": "train",

            "validation_split": "val",

            "seed": SEED,

            "onnx_version": onnx.__version__,

            "onnxruntime_version":
                ort.__version__
        }

        (

            OUTPUT

            / f"M2_INT8_QDQ_{size}_metadata.json"

        ).write_text(

            json.dumps(metadata, indent=2),

            encoding="utf-8"
        )

        save_csv(

            OUTPUT / "int8_quantization_summary.csv",

            summary
        )

        save_csv(

            OUTPUT / "fp32_int8_output_diagnostics.csv",

            diagnostics
        )

        print(

            f"\nFP32 file size: "

            f"{fp32_size:.2f} MB"
        )

        print(

            f"INT8 file size: "

            f"{int8_size:.2f} MB"
        )

        print(

            f"Model size reduction: "

            f"{reduction:.2f}%"
        )

        del session

        gc.collect()

    print_summary(summary)

    # Recheck original FP32 model hashes.

    with (

        SOURCE / "onnx_export_summary.csv"

    ).open(

        encoding="utf-8-sig"

    ) as file:

        source_rows = list(

            csv.DictReader(file)
        )

    for row in source_rows:

        size = int(row["resolution"])

        if size not in RESOLUTIONS:

            continue

        path = SOURCE / f"M2_FP32_{size}.onnx"

        if sha256(path) != row["onnx_sha256"]:

            raise RuntimeError(

                f"Original FP32 model changed: {path}"
            )

    print("\nOriginal FP32 models unchanged: YES")

    print("Quantized models:", len(summary))

    print(

        "Calibration images per model:",

        CALIBRATION_IMAGES
    )

    print(

        "Output diagnostic comparisons:",

        len(diagnostics)
    )

    print("Output directory:", OUTPUT)

    print("\nIMPORTANT LIMITATIONS:")

    print(

        "Finite output checks do not establish "

        "detection accuracy."
    )

    print(

        "INT8 outputs are not expected to be "

        "numerically identical to FP32."
    )

    print(

        "QDQ graph nodes do not prove that every "

        "operation executes using INT8 kernels."
    )

    print(

        "Model compression does not establish "

        "runtime speedup or lower peak memory."
    )

    print(

        "Actual INT8 accuracy and latency "

        "must be evaluated separately."
    )

    print(

        "No validation or test images were "

        "used for calibration."
    )

    print(

        "\nINT8 QUANTIZATION AND "

        "STRUCTURAL VERIFICATION COMPLETE"
    )


if __name__ == "__main__":

    main()