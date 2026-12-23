import ast
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort


# ==========================================
# CLASS CONFIGURATION
# ==========================================

CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole"
}

CLASS_COLORS = {
    0: (0, 0, 255),
    1: (0, 165, 255),
    2: (255, 0, 255),
    3: (255, 0, 0),
    4: (0, 180, 0),
    5: (0, 220, 220)
}


# ==========================================
# LETTERBOX PREPROCESSING
# ==========================================

NAMES = {
    "M2": CLASS_NAMES,
    "R2": dict(enumerate(("open_circuit", "short_circuit", "spur", "spurious_copper", "missing_pad"))),
}
COLORS = {"M2": CLASS_COLORS, "R2": {i: CLASS_COLORS[j] for i, j in enumerate((0, 1, 3, 4, 5))}}
EXPORTS = {
    "3782070c7063a93bf9d10aaa832e94f738c70ea30ee857066a481436f2268e3a": ('M2', 640),
    "abfd1b470a6f6feca30da347ea3645250c31f3d30f95e18f551da2e54372c759": ('M2', 800),
    "f923dd42cb592d678258e70eb68c25294e871f405c023085f9b93ceccbf75fd8": ('M2', 960),
    "b0e7520d0971fb3182dd2a751ede7cc3eaa2e89d6a53aa141c582333cf9df17d": ('R2', 640),
    "4f5369860e3e1d4e1192ad07b2e2affd0ecbd18ddae2483feb45e543a3372b2c": ('R2', 800),
    "e8baacd47984e00447014a8f53260223a0e829eecde830b90f169a3f16a3f1b0": ('R2', 960),
}


def letterbox(image, size):

    height, width = image.shape[:2]

    ratio = min(
        size / width,
        size / height
    )

    new_width = round(width * ratio)
    new_height = round(height * ratio)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    dw = (size - new_width) / 2
    dh = (size - new_height) / 2

    left = round(dw - 0.1)
    right = round(dw + 0.1)

    top = round(dh - 0.1)
    bottom = round(dh + 0.1)

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    rgb = cv2.cvtColor(
        padded,
        cv2.COLOR_BGR2RGB
    )

    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1),
        dtype=np.float32
    )

    tensor /= 255.0

    return (
        tensor[None, ...],
        (new_width / width, new_height / height),
        left,
        top
    )


# ==========================================
# BOUNDING BOX CONVERSION
# ==========================================

def xywh_to_xyxy(boxes):

    converted = np.empty_like(boxes)

    converted[:, 0] = (
        boxes[:, 0] - boxes[:, 2] / 2
    )

    converted[:, 1] = (
        boxes[:, 1] - boxes[:, 3] / 2
    )

    converted[:, 2] = (
        boxes[:, 0] + boxes[:, 2] / 2
    )

    converted[:, 3] = (
        boxes[:, 1] + boxes[:, 3] / 2
    )

    return converted


# ==========================================
# IOU CALCULATION
# ==========================================

def calculate_iou(box, boxes):

    x1 = np.maximum(
        box[0], boxes[:, 0]
    )

    y1 = np.maximum(
        box[1], boxes[:, 1]
    )

    x2 = np.minimum(
        box[2], boxes[:, 2]
    )

    y2 = np.minimum(
        box[3], boxes[:, 3]
    )

    intersection = (
        np.maximum(0, x2 - x1)
        * np.maximum(0, y2 - y1)
    )

    area_a = (
        max(0, box[2] - box[0])
        * max(0, box[3] - box[1])
    )

    area_b = (
        np.maximum(
            0,
            boxes[:, 2] - boxes[:, 0]
        )
        *
        np.maximum(
            0,
            boxes[:, 3] - boxes[:, 1]
        )
    )

    union = (
        area_a + area_b - intersection
    )

    return intersection / np.maximum(
        union, 1e-9
    )


# ==========================================
# CLASS-AWARE NON-MAXIMUM SUPPRESSION
# ==========================================

def class_aware_nms(
    boxes,
    scores,
    classes,
    iou_threshold,
    max_det
):

    order = np.argsort(
        -scores,
        kind="stable"
    )

    selected = []

    while len(order) > 0:

        current = order[0]

        selected.append(current)

        if len(selected) >= max_det:
            break

        remaining = order[1:]

        if len(remaining) == 0:
            break

        ious = calculate_iou(
            boxes[current],
            boxes[remaining]
        )

        same_class = (
            classes[remaining]
            == classes[current]
        )

        suppress = (
            same_class
            & (ious > iou_threshold)
        )

        order = remaining[~suppress]

    return np.asarray(
        selected,
        dtype=np.int64
    )


# ==========================================
# YOLO OUTPUT DECODING
# ==========================================

def decode_predictions(
    prediction,
    original_shape,
    ratio,
    pad_x,
    pad_y,
    confidence=0.25,
    iou_threshold=0.7,
    max_det=300
):

    if (
        prediction.ndim != 3
        or prediction.shape[0] != 1
        or prediction.shape[1] not in (9, 10) or prediction.shape[2] == 0
    ):

        raise RuntimeError(
            f"Unexpected output shape: "
            f"{prediction.shape}"
        )

    if not np.isfinite(prediction).all():

        raise RuntimeError(
            "Non-finite inference output."
        )

    predictions = prediction[0].T

    boxes = predictions[:, :4]

    class_scores = predictions[:, 4:]

    classes = np.argmax(
        class_scores,
        axis=1
    )

    scores = class_scores[
        np.arange(len(classes)),
        classes
    ]

    valid = scores > confidence

    boxes = boxes[valid]
    scores = scores[valid]
    classes = classes[valid]

    if len(boxes) == 0:

        return np.empty(
            (0, 6),
            dtype=np.float32
        )

    boxes = xywh_to_xyxy(boxes)

    selected = class_aware_nms(
        boxes,
        scores,
        classes,
        iou_threshold,
        max_det
    )

    boxes = boxes[selected].copy()
    scores = scores[selected]
    classes = classes[selected]

    # Restore original image coordinates.

    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y

    if np.isscalar(ratio):
        boxes /= ratio
    else:
        scale_x, scale_y = ratio
        boxes[:, [0, 2]] /= scale_x
        boxes[:, [1, 3]] /= scale_y

    height, width = original_shape[:2]

    boxes[:, [0, 2]] = np.clip(
        boxes[:, [0, 2]],
        0,
        width
    )

    boxes[:, [1, 3]] = np.clip(
        boxes[:, [1, 3]],
        0,
        height
    )

    detections = np.column_stack(
        (boxes, scores, classes)
    )

    return detections.astype(
        np.float32
    )


# ==========================================
# MAIN INFERENCE ENGINE
# ==========================================

class PCBInferenceEngine:

    def __init__(
        self,
        model_path,
        threads=4,
        confidence=0.25,
        iou_threshold=0.7,
        max_det=300,
        profile=None,
    ):

        self.model_path = Path(
            model_path
        )

        if not self.model_path.exists():

            raise FileNotFoundError(
                self.model_path
            )

        data = self.model_path.read_bytes()
        self.digest = hashlib.sha256(data).hexdigest()
        if self.digest not in EXPORTS:
            raise ValueError("Unknown model SHA-256")
        self.profile, expected_size = EXPORTS[self.digest]
        if profile is not None and profile != self.profile:
            raise ValueError("Model profile mismatch")
        self.names = NAMES[self.profile]
        self.confidence = confidence

        self.iou_threshold = (
            iou_threshold
        )

        self.max_det = max_det

        cv2.setNumThreads(1)

        options = ort.SessionOptions()

        options.intra_op_num_threads = (
            threads
        )

        options.inter_op_num_threads = 1

        options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel
            .ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            data,
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        metadata = self.session.get_modelmeta().custom_metadata_map
        if ast.literal_eval(metadata.get("names", "{}")) != self.names:
            raise ValueError("Invalid class order")
        if len(self.session.get_inputs()) != 1 or len(self.session.get_outputs()) != 1:
            raise ValueError("Expected one input and one output")
        input_info = (
            self.session.get_inputs()[0]
        )

        output_info = (
            self.session.get_outputs()[0]
        )

        self.input_name = input_info.name

        self.output_name = output_info.name

        shape = input_info.shape

        if (
            len(shape) != 4
            or shape[0] != 1
            or shape[1] != 3
            or not isinstance(shape[2], int)
            or shape[2] != shape[3]
        ):

            raise RuntimeError(
                f"Unsupported input shape: {shape}"
            )

        self.size = shape[2]

        if self.size != expected_size or any(t.type != "tensor(float)" for t in (input_info, output_info)):

            raise RuntimeError(
                "Invalid export resolution or tensor type."
            )

        expected_candidates = sum(
            (self.size // stride) ** 2
            for stride in [8, 16, 32]
        )

        expected_output = [
            1, 4 + len(self.names), expected_candidates
        ]

        if list(output_info.shape) != expected_output:

            raise RuntimeError(
                f"Unexpected output shape: "
                f"{output_info.shape}"
            )

        self.output_shape = tuple(expected_output)
        print(
            "PCB inference engine initialized."
        )

        print("Model:", self.model_path)

        print("Input size:", self.size)

        print(
            "Provider:",
            self.session.get_providers()
        )

        print("CPU threads:", threads)

    def predict(self, image):

        if image is None:

            raise ValueError(
                "Input image is empty."
            )

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):

            raise ValueError(
                "Expected uint8 BGR image."
            )

        total_start = perf_counter()

        pre_start = perf_counter()

        (
            tensor,
            ratio,
            pad_x,
            pad_y
        ) = letterbox(
            image,
            self.size
        )

        pre_ms = (
            perf_counter() - pre_start
        ) * 1000

        inference_start = perf_counter()

        prediction = self.session.run(
            [self.output_name],
            {self.input_name: tensor}
        )[0]

        inference_ms = (
            perf_counter()
            - inference_start
        ) * 1000

        post_start = perf_counter()

        if prediction.shape != self.output_shape:
            raise RuntimeError("Invalid runtime output shape")
        detections = decode_predictions(
            prediction=prediction,
            original_shape=image.shape,
            ratio=ratio,
            pad_x=pad_x,
            pad_y=pad_y,
            confidence=self.confidence,
            iou_threshold=self.iou_threshold,
            max_det=self.max_det
        )

        post_ms = (
            perf_counter() - post_start
        ) * 1000

        total_ms = (
            perf_counter() - total_start
        ) * 1000

        timing = {
            "preprocess_ms": pre_ms,
            "inference_ms": inference_ms,
            "postprocess_ms": post_ms,
            "total_ms": total_ms
        }

        return detections, timing


# ==========================================
# VISUALIZATION
# ==========================================

def draw_detections(image, detections, profile="M2"):

    result = image.copy()

    for detection in detections:

        x1, y1, x2, y2 = map(
            int,
            detection[:4]
        )

        score = float(detection[4])

        cls = int(detection[5])

        color = COLORS[profile][cls]

        label = (
            f"{NAMES[profile][cls]} "
            f"{score:.2f}"
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            result,
            label,
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    status = (
        "DEFECT DETECTED"
        if len(detections)
        else "NO DEFECT DETECTED"
    )

    status_color = (
        (0, 0, 255)
        if len(detections)
        else (0, 180, 0)
    )

    cv2.rectangle(
        result,
        (0, 0),
        (result.shape[1], 34),
        (20, 20, 20),
        -1
    )

    cv2.putText(
        result,
        f"{status} | Count: {len(detections)}",
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        2,
        cv2.LINE_AA
    )

    return result
