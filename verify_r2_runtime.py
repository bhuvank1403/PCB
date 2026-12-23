"""Development-only integrated timing or independent native parity."""
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil

from pcb_batch_replay import build_deterministic_manifest
from pcb_inference_engine import letterbox
from pcb_inspection import PCBInspectionService, compute_sha256
from pcb_storage import InspectionStore

root = Path("datasets_real_world/defectdet/training_100")
folder = root / "development_only/images"
model = Path("domain_adaptation_results/R2_onnx_optimization/R2_FP32_800.onnx")


def benchmark(service, paths, tmp):
    store = InspectionStore(tmp / "history.sqlite")
    proc = psutil.Process()
    rows, rss = [], []
    for i, path in enumerate(paths[:5] + paths):
        if i == 5:
            start = perf_counter()
        t = perf_counter()
        result, image, annotated = service.inspect_file(path)
        assert annotated is not None, result["error"]
        before = perf_counter()
        store.save_inspection(result, image, annotated, save_images=True)
        end = perf_counter()
        if i >= 5:
            rows.append(dict(result["timings_ms"], storage_ms=1000*(end-before), total_ms=1000*(end-t)))
            rss.append(proc.memory_info().rss / 2**20)
    elapsed = perf_counter()-start
    assert not {"torch", "ultralytics"}.intersection(sys.modules)
    stats = {}
    for k in rows[0]:
        a = [r[k] for r in rows]
        stats[k] = [np.mean(a), np.median(a), np.percentile(a, 95)]
    return dict(mean_median_p95=stats, fps=len(paths)/elapsed, rss_mean_max_mib=[np.mean(rss), max(rss)],
                model_bytes=model.stat().st_size, sha256=service.model_hash, seed=42, threads=4, warmups=5)


def parity(service, paths, tmp):
    import os
    os.environ.update(YOLO_CONFIG_DIR=str(tmp), YOLO_AUTOINSTALL="false")
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.nms import non_max_suppression
    torch.set_num_threads(4)
    pt = root / "runs/R2/weights/last.pt"
    assert compute_sha256(pt) == "7d13c84ad7fe8ca926eb93e328ee8be22b1dcc9561ea16187d9d99c76eadcffd"
    net = YOLO(str(pt)).model.cpu().float().eval()
    net.fuse()
    errors = []
    total = 0
    for path in paths:
        im = cv2.imread(str(path))
        x, gains, left, top = letterbox(im, 800)
        with torch.inference_mode():
            raw = net(torch.from_numpy(x))[0]
            ref = non_max_suppression(raw, .25, .7, nc=5)[0].numpy()
        det, _ = service.engine.predict(im)
        assert len(det) == len(ref)
        total += len(ref)
        for row in det:
            box = row[:4] * (gains*2) + (left, top)*2
            delta = np.max(abs(ref[:, :4]-box), axis=1)
            j = np.argmin(np.where(ref[:, 5] == row[5], delta, np.inf))
            assert ref[j, 5] == row[5]
            errors.append((float(delta[j]), float(abs(ref[j, 4]-row[4]))))
            ref = np.delete(ref, j, axis=0)
    xy, score = np.max(errors, axis=0)
    assert xy < .01 and score < .0001
    return dict(native=total, standalone=len(errors), class_matches=len(errors), max_input_px=xy, max_score=score)


if __name__ == "__main__":
    paths = build_deterministic_manifest(folder, 50, 42)
    manifest = json.loads(Path("domain_adaptation_results/defectdet_training_readiness/development_manifest.json").read_bytes())
    hashes = {r["id"]: r["image_sha256"] for r in manifest if r["split"] == "development"}
    assert len(paths) == 50 and all(compute_sha256(p) == hashes[p.name] for p in paths)
    task = parity if "--parity" in sys.argv else benchmark
    with tempfile.TemporaryDirectory() as tmp:
        report = task(PCBInspectionService(model, profile="R2"), paths, Path(tmp))
    print(report)
    report["images"] = [p.name for p in paths]
    Path(f"docs/r2_{task.__name__}.json").write_text(json.dumps(report, indent=2))
