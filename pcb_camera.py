"""Explicit USB and CSI acquisition for physical PCB inspection."""
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import threading
from contextlib import contextmanager
from pcb_storage import ArchiveWriter
from pcb_quality import validate_bgr_image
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

    backend: str = "usb"
    white_balance: float | None = None
    colour_gains: tuple | None = None

    def __post_init__(self):
        if self.backend not in ("usb", "csi"):
            raise ValueError("Expected usb or csi")
        if self.backend == "csi" and self.exposure is not None and (
                type(self.exposure) not in (int, float) or self.exposure < 1):
            raise ValueError("CSI exposure must be positive microseconds")
        if self.backend == "csi" and self.white_balance is not None:
            raise ValueError("CSI uses colour_gains")
        if self.colour_gains is not None and (
            self.backend != "csi" or not isinstance(self.colour_gains, (tuple, list))
            or len(self.colour_gains) != 2 or any(type(x) not in (int, float)
            or not math.isfinite(x) or x <= 0 for x in self.colour_gains)
        ):
            raise ValueError("CSI requires two positive colour gains")
        if type(self.index) is not int or self.index < 0:
            raise ValueError("Camera index must be a nonnegative integer.")
        if any(type(n) is not int or not 1 <= n <= 8192 for n in (self.width, self.height)):
            raise ValueError("Camera dimensions must be positive integers up to 8192.")
        if any(n is not None and (type(n) not in (float, int) or not math.isfinite(n))
               for n in (self.exposure, self.focus, self.white_balance)):
            raise ValueError("Camera exposure and focus must be finite numbers.")


@contextmanager
def open_camera(config, open_device=None):
    warnings = []
    device = None
    try:
        if config.backend == "usb":
            device = (open_device or cv2.VideoCapture)(config.index)
            if not device.isOpened():
                raise CameraUnavailable(f"Camera {config.index} could not be opened.")
            for prop, value in (
                ("FRAME_WIDTH", config.width), ("FRAME_HEIGHT", config.height),
                ("AUTO_EXPOSURE", .25 if config.exposure is not None else None),
                ("EXPOSURE", config.exposure),
                ("AUTOFOCUS", 0 if config.focus is not None else None),
                ("FOCUS", config.focus),
                ("AUTO_WB", 0 if config.white_balance is not None else None),
                ("WB_TEMPERATURE", config.white_balance),
            ):
                if value is not None and not device.set(getattr(cv2, "CAP_PROP_"+prop), value):
                    warnings.append(f"Driver declined {prop}")

            def read():
                ok, frame = device.read()
                return frame if ok else None
        else:
            if open_device is None:
                from picamera2 import Picamera2
                open_device = Picamera2
            device = open_device(config.index)
            # Picamera2 RGB888 buffers are in B,G,R byte order.
            main = dict(size=(config.width, config.height), format="RGB888")
            device.configure(device.create_video_configuration(main=main))
            controls = {}
            if config.exposure is not None:
                controls.update(AeEnable=False, ExposureTime=int(config.exposure))
            if config.focus is not None:
                controls.update(AfMode=0, LensPosition=config.focus)
            if config.colour_gains is not None:
                controls.update(AwbEnable=False, ColourGains=tuple(config.colour_gains))
            for key in list(controls):
                if key not in device.camera_controls:
                    warnings.append(f"Unsupported {key}")
                    del controls[key]
            for manual, auto in (("ExposureTime", "AeEnable"), ("LensPosition", "AfMode"),
                                 ("ColourGains", "AwbEnable")):
                if manual not in controls:
                    controls.pop(auto, None)
            if controls:
                device.set_controls(controls)
            device.start()
            read = device.capture_array
    except Exception as exc:
        if device is not None:
            (device.release if config.backend == "usb" else device.close)()
        raise CameraUnavailable(str(exc)) from exc

    def capture():
        start = perf_counter()
        try:
            frame = read()
            validate_bgr_image(frame)
        except Exception as exc:
            raise CameraUnavailable(f"Frame unavailable: {exc}") from exc
        if frame.shape[:2] != (config.height, config.width) and "Resolution mismatch" not in warnings:
            warnings.append("Resolution mismatch")
        return frame, datetime.now(timezone.utc).isoformat(), (perf_counter()-start)*1000

    try:
        yield capture, warnings
    finally:
        if config.backend == "usb":
            device.release()
        else:
            try:
                device.stop()
            finally:
                device.close()


def inspect_frame(service, config, sample):
    frame, timestamp, capture_ms = sample
    result, annotated = service.inspect_image(frame, source="physical_camera",
                                              source_name=f"{config.backend}:{config.index}")
    result["timestamp_utc"] = timestamp
    result["timings_ms"]["capture_ms"] = capture_ms
    return result, frame, annotated


def inspect_camera(service, config, open_device=None):
    start = perf_counter()
    with open_camera(config, open_device) as (capture, warnings):
        sample = capture()
        elapsed = (perf_counter()-start)*1000
    result, frame, ann = inspect_frame(service, config, sample)
    result["timings_ms"]["capture_ms"] = elapsed
    return result, frame, ann, warnings


class ContinuousCamera:
    """One latest-frame slot. The producer never waits for inference or SQLite."""

    def __init__(self, service, config, store, depth=0, open_device=None):
        self.service, self.config, self.open_device = service, config, open_device
        self.writer = ArchiveWriter(store, depth)
        self.cv = threading.Condition()
        self.stopping = threading.Event()
        self.worker = threading.Thread(target=self._run, name="inspection")
        self.frame = self.error = self.end = None
        self.last_capture = None
        self.captured = self.dropped = self.inspected = 0
        self.timings = {}
        self.warnings = []
        self.start_time = perf_counter()

    def start(self):
        self.start_time = perf_counter()
        self.worker.start()

    def _signal(self):
        self.stopping.set()
        with self.cv:
            self.cv.notify_all()

    def stop(self):
        self._signal()
        if self.worker.ident is not None:
            self.worker.join()

    def _produce(self):
        try:
            with open_camera(self.config, self.open_device) as (capture, warnings):
                self.warnings = warnings
                while not self.stopping.is_set():
                    sample = capture()
                    with self.cv:
                        self.captured += 1
                        self.dropped += int(self.frame is not None)
                        self.frame = sample
                        self.cv.notify()
        except Exception as exc:
            self.error = str(exc)
            self._signal()

    def _check_write(self, future):
        if future.exception():
            self._signal()

    def _run(self):
        producer = threading.Thread(target=self._produce, name="capture")
        producer.start()
        try:
            while not self.stopping.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.frame is not None or self.stopping.is_set())
                    if self.stopping.is_set():
                        break
                    sample, self.frame = self.frame, None
                result, original, ann = inspect_frame(self.service, self.config, sample)
                self.timings = result["timings_ms"]
                self.last_capture = result["timestamp_utc"]
                self.inspected += 1
                pending = self.writer.submit(result, original, ann)
                if self.writer.pool:
                    pending.add_done_callback(self._check_write)
                if result["state"] == "ERROR":
                    raise RuntimeError(result["error"])
        except Exception as exc:
            self.error = str(exc)
        finally:
            self._signal()
            producer.join()
            self.dropped += int(self.frame is not None)
            self.frame = None
            try:
                self.writer.close()
            except Exception as exc:
                self.error = str(exc)
            self.end = perf_counter()

    def status(self):
        seconds = max(.000001, (self.end or perf_counter())-self.start_time)
        data = self.writer.status()
        return dict(data, running=self.worker.is_alive(), captured=self.captured, inspected=self.inspected,
                    dropped=self.dropped, last_capture=self.last_capture, error=self.error, timings=self.timings, warnings=self.warnings,
                    capture_fps=self.captured/seconds, completed_fps=data["completed"]/seconds)
