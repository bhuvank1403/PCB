"""Run isolated matched PCB performance trials and record raw samples."""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
from time import perf_counter

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parent
MODULES = ("pcb_inference_engine", "pcb_inspection", "pcb_quality", "pcb_roi", "pcb_storage")
BASELINE = "97505b5"


def summary(values):
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def utilization():
    return {(p.pid, p.info["name"]): p.info["cpu_times"].user + p.info["cpu_times"].system
            for p in psutil.process_iter(["name", "cpu_times"]) if p.info["cpu_times"] is not None}


def windows_power_status():
    if os.name != "nt":
        return None
    status = (ctypes.c_ubyte * 12)()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    return {"ac_line_status": status[0], "battery_percent": status[2], "battery_saver": status[3]}


def worker(source, manifest, threads, cv_threads, workload, model, quality, storage, output, cpu_list=None):
    process = psutil.Process()
    if cpu_list:
        process.cpu_affinity(cpu_list)
    sys.path.insert(0, str(source))
    import cv2
    from pcb_inspection import PCBInspectionService
    from pcb_quality import QualityGateConfig
    from pcb_storage import InspectionStore

    cpu_number = ctypes.windll.kernel32.GetCurrentProcessorNumber if os.name == "nt" else lambda: -1
    placements = Counter()
    power_start = windows_power_status()
    init = perf_counter()
    service = PCBInspectionService(model_path=model, threads=threads, quality_config=QualityGateConfig.from_json(quality))
    init_ms = (perf_counter() - init) * 1000
    session = service.engine.session
    session_options = session.get_session_options()
    if cv_threads is not None:
        cv2.setNumThreads(cv_threads)
    store = InspectionStore(storage)
    frames = json.loads(manifest.read_text(encoding="utf-8"))
    warmup = []
    for name in frames[:5]:
        result, _, _ = service.inspect_file(name)
        if result["state"] == "ERROR":
            raise RuntimeError(result["error"])
        warmup.append(result["timings_ms"])
    samples = []
    signatures = []
    detections = []
    host_cpu = []
    affinity = process.cpu_affinity()
    background_start = utilization()
    started = perf_counter()
    stop = threading.Event()

    def sample_host():
        psutil.cpu_percent()
        while not stop.wait(0.5):
            host_cpu.append(psutil.cpu_percent())

    sampler = threading.Thread(target=sample_host, daemon=True)
    sampler.start()
    cpu_start = process.cpu_times()
    try:
        for name in frames:
            overall = perf_counter()
            result, original, annotated = service.inspect_file(name)
            storage_start = perf_counter()
            store.save_inspection(result, original, annotated, save_images=True)
            end = perf_counter()
            if result["state"] == "ERROR":
                raise RuntimeError(result["error"])
            sample = result["timings_ms"].copy()
            sample["storage_ms"] = (end - storage_start) * 1000
            sample["external_application_ms"] = (end - overall) * 1000
            sample["rss_mib"] = process.memory_info().rss / 2**20
            placements[cpu_number()] += 1
            samples.append(sample)
            quality = result["quality"]
            evidence = [result["state"], result["detections"], quality["metrics"], quality["reasons"]]
            signatures.append({
                "output": hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest(),
                "annotation": hashlib.sha256(annotated).hexdigest(),
            })
            detections.append([result["state"], result["detections"]])
            assert service.engine.session is session
    finally:
        stop.set()
        sampler.join()
    cpu_end = process.cpu_times()
    duration = perf_counter() - started
    background = utilization()
    usage = sorted(((round(max(0, elapsed - background_start.get(key, elapsed)) / duration * 100, 2), key[1])
                    for key, elapsed in background.items()
                    if key[0] != process.pid and key[1] != "System Idle Process"), reverse=True)[:12]
    overall = [item["external_application_ms"] for item in samples]
    specific_image = Path(frames[0]).with_name("group44000_44000072_test.jpg")
    specific_samples = []
    if specific_image.is_file():
        for _ in range(5):
            case, _, _ = service.inspect_file(specific_image)
            if case["state"] == "ERROR":
                raise RuntimeError(case["error"])
            specific_samples.append(case["timings_ms"])
    report = {
        "workload": workload, "init_ms": init_ms, "model_hash": service.model_hash, "pid": process.pid,
        "ort_threads": session_options.intra_op_num_threads, "ort_inter_threads": session_options.inter_op_num_threads,
        "opencv_threads": cv2.getNumThreads(), "process_threads": process.num_threads(), "affinity": affinity,
        "host_cpu_pct_samples": host_cpu, "background_cpu_pct_of_one_core": usage,
        "worker_cpu_pct_of_one_core": (cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system) / duration * 100,
        "warmup": warmup, "fps": 1000.0 / np.mean(overall), "elapsed_s_including_sampling": duration,
        "main_thread_cpu_after_frame": dict(placements), "power_start": power_start, "power_end": windows_power_status(),
        "case_24_replays": specific_samples,
        "statistics": {key: summary([item[key] for item in samples]) for key in samples[0]},
        "peak_sampled_rss_mib": max(item["rss_mib"] for item in samples),
        "samples": samples, "signatures": signatures, "detections": detections,
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def paired(output, pairs, sweep, placement_sweep=False):
    images = sorted((ROOT / "pcb_group_disjoint_yolo/images/val").glob("*.jpg"))
    random.Random(42).shuffle(images)
    images = images[:50]
    assert len(images) == 50
    model = ROOT / "onnx_export_results/M2_FP32_800.onnx"
    quality = ROOT / "quality_gate_results/quality_gate_config.json"
    current = "current"
    initial = "baseline"
    with tempfile.TemporaryDirectory(prefix="pcb-paired-") as directory:
        temp = Path(directory)
        sources = {name: temp / name for name in (initial, current)}
        for folder in sources.values():
            folder.mkdir()
        for module in MODULES:
            filename = module + ".py"
            (sources[initial] / filename).write_bytes(
                subprocess.check_output(["git", "show", f"{BASELINE}:{filename}"], cwd=ROOT)
            )
            shutil.copy2(ROOT / filename, sources[current] / filename)
        manifest = temp / "manifest.json"
        manifest.write_text(json.dumps([str(p) for p in images]), encoding="utf-8")
        results = []

        def trial(name, thread_count, cv_count=None, cpus=None):
            run = temp / f"run{len(results)}"
            run.mkdir()
            command = [sys.executable, str(__file__), "--worker", str(sources[name]), str(manifest),
                       str(thread_count), str(cv_count or 0), name, str(model), str(quality),
                       str(run / "history.sqlite"), str(run / "results.json"),
                       ",".join(map(str, cpus)) if cpus else "all"]
            subprocess.run(command, check=True, cwd=run)
            data = json.loads((run / "results.json").read_text(encoding="utf-8"))
            results.append(data)
            print(name, thread_count, cv_count, data["statistics"]["external_application_ms"], flush=True)

        groups = ([0, 2, 4, 6], [8, 9, 10, 11]) if placement_sweep else (None,)
        for index in range(pairs):
            for cpus in (groups if index % 2 == 0 else reversed(groups)):
                for name in ((initial, current) if index % 2 == 0 else (current, initial)):
                    trial(name, 4, cpus=cpus)
        if sweep:
            for threads, cv_threads in ((2, 1), (8, 1), (4, 4), (1, 1), (4, 1)):
                trial(current, threads, cv_threads)
        for trial in results:
            expected = results[0]
            report = {
                "exact_result_images": sum(a["output"] == b["output"]
                                           for a, b in zip(trial["signatures"], expected["signatures"], strict=True)),
                "exact_annotation_images": sum(a["annotation"] == b["annotation"]
                                               for a, b in zip(trial["signatures"], expected["signatures"], strict=True)),
            }
            if "detections" in trial and "detections" in expected:
                mismatches = 0
                max_box_error = max_score_error = 0
                for (state, current_det), (ref_state, ref_det) in zip(trial["detections"], expected["detections"], strict=True):
                    identity = ("class_id", "band")
                    if state != ref_state or [[d[k] for k in identity] for d in current_det] != [
                        [d[k] for k in identity] for d in ref_det
                    ]:
                        mismatches += 1
                        continue
                    for current_box, ref_box in zip(current_det, ref_det, strict=True):
                        max_box_error = max(max_box_error, *(abs(current_box[k] - ref_box[k])
                                             for k in ("x1", "y1", "x2", "y2")))
                        max_score_error = max(max_score_error, abs(current_box["score"] - ref_box["score"]))
                report.update(class_band_state_mismatches=mismatches, max_box_error_px=max_box_error,
                              max_score_error=max_score_error)
            trial["agreement"] = report
        payload = {
            "baseline_commit": BASELINE, "python": sys.version, "platform": sys.platform,
            "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
            "manifest": [{"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in images],
            "seed": 42, "warmup_count": 5,
            "settings": {"quality_mode": "advisory", "roi": "full image", "persist_pngs": True},
            "source_hashes": {name: {module: hashlib.sha256((path / (module + ".py")).read_bytes()).hexdigest()
                                     for module in MODULES} for name, path in sources.items()},
            "runs": results,
        }
        if os.name == "nt":
            payload["power_scheme"] = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as target:
            json.dump(payload, target, indent=2)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        source, manifest, threads, cv_threads, label, model, quality, db, output, *affinity = sys.argv[2:]
        cpu_list = list(map(int, affinity[0].split(","))) if affinity and affinity[0] != "all" else None
        worker(Path(source), Path(manifest), int(threads), int(cv_threads) or None,
               label, Path(model), Path(quality), Path(db), Path(output), cpu_list)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--pairs", type=int, default=3)
        parser.add_argument("--sweep", action="store_true")
        parser.add_argument("--placement-sweep", action="store_true",
                            help="Compare CPU groups 0,2,4,6 and 8,9,10,11 on this laptop.")
        options = parser.parse_args()
        if options.pairs < 1:
            parser.error("--pairs must be positive")
        paired(options.output, options.pairs, options.sweep, options.placement_sweep)
