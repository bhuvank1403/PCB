"""Component profiling on the pinned development sample, independent of camera hardware."""
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import numpy as np

from verify_r2_runtime import folder
from pcb_storage import InspectionStore

cv2.setNumThreads(1)
times = {}


def measure(name, fn, *args):
    t = perf_counter()
    result = fn(*args)
    times.setdefault(name, []).append((perf_counter()-t)*1000)
    return result


def write(path, data):
    with path.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


with tempfile.TemporaryDirectory() as tmp:
    store = InspectionStore(Path(tmp)/"test.db")
    for name in json.loads(Path("docs/r2_benchmark.json").read_bytes())["images"][:10]:
        data = measure("file_read", (folder/name).read_bytes)
        image = measure("decode", cv2.imdecode, np.frombuffer(data, np.uint8), 1)
        gray = measure("gray", cv2.cvtColor, image, cv2.COLOR_BGR2GRAY)
        measure("lap", lambda: cv2.Laplacian(gray, cv2.CV_64F).var())
        measure("sobel", lambda: np.mean(cv2.Sobel(gray, 5, 1, 0)**2 + cv2.Sobel(gray, 5, 0, 1)**2))
        measure("moments", lambda: (gray.mean(), gray.std()))
        measure("tails", lambda: ((gray <= 10).mean(), (gray >= 245).mean()))
        measure("noise", lambda: np.median(abs(gray.astype('f')-cv2.medianBlur(gray, 3).astype('f'))))
        measure("percentiles", np.percentile, gray, [5, 95])
        for level in ("default", 0, 1, 3):
            params = [] if level == "default" else [cv2.IMWRITE_PNG_COMPRESSION, level]
            ok, buf = measure(f"encode_{level}", cv2.imencode, ".png", image, params)
            assert ok and np.array_equal(cv2.imdecode(buf, 1), image)
            times.setdefault(f"bytes_{level}", []).append(buf.size)
            measure(f"write_sync_{level}", write, Path(tmp)/name, buf)
        measure("sqlite", store.save_inspection, {}, None, None, False)
stats = {k: round(float(np.mean(v)), 3) for k,v in times.items()}
print(stats)
Path("docs/component_profile.json").write_text(json.dumps(stats, indent=2))
