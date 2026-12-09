"""Explicit single-frame acquisition for physical PCB inspection."""
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from time import perf_counter

import cv2


class CameraUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    exposure: float | None = None
    focus: float | None = None

    def __post_init__(self):
        if type(self.index) is not int or self.index < 0:
            raise ValueError("Camera index must be a nonnegative integer.")
        if any(type(n) is not int or not 1 <= n <= 8192 for n in (self.width, self.height)):
            raise ValueError("Camera dimensions must be positive integers up to 8192.")
        if any(n is not None and (type(n) not in (float, int) or not math.isfinite(n))
               for n in (self.exposure, self.focus)):
            raise ValueError("Camera exposure and focus must be finite numbers.")


def inspect_camera(service, config: CameraConfig, open_device=cv2.VideoCapture):
    """Open, configure and capture one frame when explicitly invoked."""
    start = perf_counter()
    device = open_device(config.index)
    try:
        if not device.isOpened():
            raise CameraUnavailable(f"Camera {config.index} could not be opened.")
        warnings = []
        for name, prop, value in (
            ("width", cv2.CAP_PROP_FRAME_WIDTH, config.width),
            ("height", cv2.CAP_PROP_FRAME_HEIGHT, config.height),
            ("exposure", cv2.CAP_PROP_EXPOSURE, config.exposure),
            ("focus", cv2.CAP_PROP_FOCUS, config.focus),
        ):
            if value is not None and not device.set(prop, value):
                warnings.append(f"Driver declined camera setting {name}.")
        ok, frame = device.read()
        if not ok or frame is None or frame.size == 0:
            raise CameraUnavailable(f"Camera {config.index} returned no frame.")
        timestamp = datetime.now(timezone.utc).isoformat()
        capture_ms = (perf_counter() - start) * 1000
    finally:
        device.release()
    result, annotated = service.inspect_image(
        frame, source="physical_camera", source_name=f"camera:{config.index}"
    )
    result["timestamp_utc"] = timestamp
    result["timings_ms"]["capture_ms"] = capture_ms
    return result, frame, annotated, warnings
