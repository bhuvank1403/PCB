"""Repeat the pinned archival workload with isolated processes and temporary stores."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

evidence = Path("docs/performance_runs.json")
manifest = json.loads(Path("docs/r2_benchmark.json").read_bytes())


def run(tmp, depth=0, threads=4):
    from verify_r2_runtime import folder, model, PCBInspectionService, InspectionStore, compute_sha256
    from pcb_quality import compute_quality_metrics
    import cv2
    import hashlib
    paths = [folder/name for name in manifest["images"]]
    hashes = json.loads(Path("domain_adaptation_results/defectdet_training_readiness/development_manifest.json").read_bytes())
    expected = {r["id"]: r["image_sha256"] for r in hashes if r["split"] == "development"}
    assert len(paths) == 50 and all(compute_sha256(p) == expected[p.name] for p in paths)
    svc = PCBInspectionService(model, threads=threads, profile="R2")
    assert svc.model_hash == manifest["sha256"]
    store = InspectionStore(tmp/"run.db")
    writer = None
    if depth:
        from pcb_storage import ArchiveWriter
        writer = ArchiveWriter(store, depth)
    proc = psutil.Process()
    rows, rss, metrics, decisions = [], [], [], []
    digest = hashlib.sha256()
    for i, p in enumerate(paths[:5]+paths):
        if i == 5:
            start = perf_counter()
        t = perf_counter()
        result, img, ann = svc.inspect_file(p)
        ready = perf_counter()
        assert ann is not None
        row = dict(result["timings_ms"], ready_ms=(ready-t)*1000)
        def finish(future=None, row=row, ready=ready, t=t):
            end = perf_counter()
            row.update(storage_ms=(end-ready)*1000, total_ms=(end-t)*1000)

        if writer and i >= 5:
            writer.submit(result, img, ann).add_done_callback(finish)
        else:
            store.save_inspection(result, img, ann, save_images=True)
            finish()
        if i >= 5:
            rows.append(row)
            rss.append(proc.memory_info().rss/2**20)
            digest.update(json.dumps(result["detections"], sort_keys=True).encode())
            metrics.append(list(result["quality"]["metrics"].values()))
            decisions.append([result["state"], result["quality"]["reasons"]])
    if writer:
        writer.close()
        assert writer.completed == 50
    elapsed = perf_counter()-start
    assert store.analytics()["inspection_count"] == 55
    assert len(list(store.artifacts_dir.glob("*/*.png"))) == 110
    assert not {"torch","ultralytics"}.intersection(sys.modules)
    stats = {}
    for k in rows[0]:
        a = [r[k] for r in rows]
        stats[k] = [np.mean(a), np.median(a), np.percentile(a,95)]
    return dict(stats=stats, fps=50/elapsed, rss=max(rss), digest=digest.hexdigest(),
                metrics=metrics, decisions=decisions, queue_depth=writer.peak if writer else 0, dropped=0, threads=threads)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--device"]:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--device", type=Path, required=True)
        parser.add_argument("--depth", type=int, default=0)
        parser.add_argument("--threads", type=int, default=4)
        options = parser.parse_args()
        with options.device.open("x") as output, tempfile.TemporaryDirectory() as tmp:
            data = run(Path(tmp), options.depth, options.threads)
            data.pop("metrics")
            data.pop("decisions")
            data.update(model=manifest["sha256"], images=manifest["images"], depth=options.depth)
            json.dump(data,output,indent=2)
            print(data["stats"]["total_ms"],data["fps"],data["rss"],data["queue_depth"])
    elif len(sys.argv) > 1:
        if sys.argv[1] == "baseline":
            sys.path.insert(0, sys.argv[2])
        with tempfile.TemporaryDirectory() as tmp:
            Path(sys.argv[3]).write_text(json.dumps(run(Path(tmp))))
    else:
        runs = []
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("pcb_storage", "pcb_quality", "pcb_roi", "pcb_inspection", "pcb_inference_engine"):
                (Path(tmp)/(name+".py")).write_bytes(subprocess.check_output(["git","show",f"a99a6a6:{name}.py"]))
            # Baseline defaults resolve quality configuration relative to its module.
            q = Path("quality_gate_results/quality_gate_config.json")
            (Path(tmp)/q.parent).mkdir()
            (Path(tmp)/q).write_bytes(q.read_bytes())
            output = Path(tmp)/"trial.json"
            for mode in ("baseline", "optimized", "optimized", "baseline"):
                subprocess.run([sys.executable,__file__,mode,tmp,str(output)],check=True)
                data = json.loads(output.read_bytes())
                values = np.array(data.pop("metrics"))
                states = data.pop("decisions")
                if not runs:
                    ref, decisions = values, states
                data.update(mode=mode, max_metric_errors=np.max(abs(values-ref),axis=0).tolist(),
                            identical_decisions=states == decisions)
                runs.append(data)
                evidence.write_text(json.dumps(runs,indent=2))
                print(mode,data["stats"]["total_ms"],data["fps"],flush=True)
        assert len({r["digest"] for r in runs}) == 1 and all(r["identical_decisions"] for r in runs)
