"""Verify DefectDet and replay the frozen M2 CPU model."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile
import zlib
from collections import Counter

import cv2
import numpy as np
from PIL import Image
import psutil

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from domain_adaptation.evaluate import MODEL, SHA256, CAP, audited_image
from domain_adaptation.preprocess import preprocess, tile_origins
from pcb_inference_engine import PCBInferenceEngine, class_aware_nms

BASE = ROOT / "datasets_real_world/defectdet"
ARCHIVE = BASE / "DefectDet.zip"
RECOVERED = BASE / "DefectDet.partial"
PUBLISHER_HASH = "250fc8f60e8ee40ae20bfcb00ff2b16366b395fe2fc9aac29e79a10793080b31"
CLASSES = {1: ("MP", None), 2: ("OC", 0), 3: ("SC", 1), 4: ("SP", 3), 5: ("SPC", 4)}
VARIANTS = {"E1": ("RGB whole", "C1", False), "E2": ("Grayscale whole", "C2", False),
            "E3": ("CLAHE whole", "C3", False), "E4": ("RGB tiled", "C1", True),
            "E5": ("CLAHE tiled", "C3", True)}
CONFIDENCE = 0.25


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_out(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def csv_out(name, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_dataset():
    annotation = RECOVERED / "annotation/defect_annotations.json"
    records, inventory = [], []
    with zipfile.ZipFile(ARCHIVE) as archive:
        raw_annotations = archive.read("DefectDet/annotation/defect_annotations.json")
        assert raw_annotations == annotation.read_bytes()
        data = json.loads(raw_annotations)
        assert {c["id"]: c["name"] for c in data["categories"]} == {k: v[0] for k, v in CLASSES.items()}
        imgs = {i["id"]: i for i in data["images"]}
        assert len(imgs) == len(data["images"]) == len({i["file_name"] for i in imgs.values()})
        assert len({a["id"] for a in data["annotations"]}) == len(data["annotations"])
        members = {f.filename for f in archive.infolist() if f.filename.startswith("DefectDet/images/") and not f.is_dir()}
        assert members == {"DefectDet/images/" + i["file_name"] for i in imgs.values()}
        boxes = {i: [] for i in imgs}
        for a in data["annotations"]:
            width, height = imgs[a["image_id"]]["width"], imgs[a["image_id"]]["height"]
            x, y, w, h = a["bbox"]
            assert all(np.isfinite([x,y,w,h])) and x >= 0 and y >= 0 and w > 0 and h > 0
            assert x + w <= width and y + h <= height
            code, cls = CLASSES[a["category_id"]]
            boxes[a["image_id"]].append(dict(annotation_id=a["id"], source_class=code, class_id=cls,
                                              bbox=[x, y, x+w, y+h]))
        for i, ref in imgs.items():
            name = ref["file_name"]
            path = RECOVERED / "images" / name
            member = "DefectDet/images/" + name
            err = ""
            digest = ""
            try:
                raw = archive.read(member)
            except (zipfile.BadZipFile, zlib.error) as exc:
                assert not path.exists()
                err = f"{type(exc).__name__}: {exc}"
            else:
                assert raw == path.read_bytes()
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    assert image.size == (ref["width"], ref["height"])
                decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                assert decoded is not None and decoded.shape[:2] == (ref["height"], ref["width"])
                digest = hashlib.sha256(raw).hexdigest()
            original = ref["extra"]["name"]
            prefix, token, side, suffix = Path(original).stem.split("_")
            counts = Counter(b["source_class"] for b in boxes[i])
            meta = dict(id=name, coco_image_id=i, original=original, prefix=int(prefix), token=token,
                        side=side, suffix=suffix, width=ref["width"], height=ref["height"],
                        zip_crc32=f"{archive.getinfo(member).CRC:08x}", zip_crc_pass=not err,
                        status="missing" if err else "valid", error=err, sha256=digest,
                        annotations=len(boxes[i]), **{code: counts[code] for code,_ in CLASSES.values()})
            inventory.append(meta)
            if not err:
                records.append(dict(meta, path=str(path), status="annotated", split="exploratory", boxes=boxes[i]))
    assert {p.name for p in (RECOVERED/"images").iterdir()} == {r["id"] for r in records}
    csv_out("image_manifest.csv", inventory)
    json_out("valid_manifest.json", records)
    json_out("missing_manifest.json", [r for r in inventory if r["status"]=="missing"])
    counts = []
    for key in sorted({r["prefix"] for r in inventory}) + ["all"]:
        for status in ("valid","missing"):
            subset = [r for r in inventory if (key == "all" or r["prefix"] == key) and r["status"] == status]
            counts.append(dict(prefix=key,status=status,images=len(subset),top=sum(r["side"]=="TOP" for r in subset),
                               bottom=sum(r["side"]=="BOTTOM" for r in subset), boxes=sum(r["annotations"] for r in subset),
                               **{code:sum(r[code] for r in subset) for code,_ in CLASSES.values()}))
    csv_out("coverage_by_group.csv", counts)
    json_out("integrity.json", dict(archive_bytes=ARCHIVE.stat().st_size, archive_sha256=sha(ARCHIVE),
                                     publisher_sha256=PUBLISHER_HASH, annotation_sha256=sha(annotation),
                                     valid=len(records), missing=len(inventory)-len(records),
                                     verified_negatives=0, coverage=counts))
    return records


def predict(engine, image, mode, tiled):
    start = perf_counter()
    ready = preprocess(image, mode)
    transform_ms = (perf_counter()-start)*1000
    h,w = image.shape[:2]
    origins = [(x,y) for y in tile_origins(h) for x in tile_origins(w)] if tiled else [(0,0)]
    parts = []
    inference_ms = letterbox_ms = 0.0
    capped = 0
    for x,y in origins:
        view = ready[y:y+800,x:x+800].copy() if tiled else ready
        det, timing = engine.predict(view)
        inference_ms += timing["inference_ms"]
        letterbox_ms += timing["preprocess_ms"]
        capped += len(det) == CAP
        det[:, :4] += [x,y,x,y]
        parts.append(det)
    det = np.concatenate(parts)
    if tiled and len(origins) > 1 and len(det):
        indices = class_aware_nms(det[:, :4], det[:,4], det[:,5], .70, len(det))
        det = det[indices]
    latency = (perf_counter()-start)*1000
    predictions = [dict(bbox=row[:4].tolist(), score=float(row[4]), class_id=int(row[5]))
                   for row in det if row[2]>row[0] and row[3]>row[1]]
    return predictions, dict(total_ms=latency, transform_ms=transform_ms, inference_ms=inference_ms,
                             letterbox_ms=letterbox_ms, tiles=len(origins), capped_calls=capped)


def run(records):
    model = ROOT / MODEL
    model_before = sha(model)
    assert model_before == SHA256
    cv2.setNumThreads(1)
    process = psutil.Process()
    initial_rss = process.memory_info().rss / 2**20
    engine = PCBInferenceEngine(model, threads=4, confidence=.001, max_det=CAP)
    for _ in range(5):
        engine.predict(np.zeros((800,800,3),np.uint8))
    warmed_rss = process.memory_info().rss / 2**20
    order = list(VARIANTS)
    timings = {key: [] for key in order}
    handles = {key: (OUT/f"{key}_predictions.jsonl").open("x",encoding="utf-8") for key in order}
    rng = np.random.default_rng(20261209)
    try:
        for index, i in enumerate(rng.permutation(len(records))):
            record = records[i]
            image = audited_image(record)
            pos = index % len(order)
            for key in order[pos:] + order[:pos]:
                _, mode, tiled = VARIANTS[key]
                predictions, stage = predict(engine, image, mode, tiled)
                stage.update(id=record["id"], rss_mib=process.memory_info().rss / 2**20)
                timings[key].append(stage)
                handles[key].write(json.dumps(dict(id=record["id"],predictions=predictions),separators=(",",":"))+"\n")
            if (index+1)%20 == 0 or index+1 == len(records):
                print(f"{index+1}/{len(records)} boards across all five variants",flush=True)
    finally:
        for handle in handles.values():
            handle.close()
        for key in order:
            csv_out(f"{key}_timings.csv",timings[key])
    model_after = sha(model)
    assert model_before == model_after == SHA256
    json_out("run_settings.json", dict(model=str(MODEL), model_sha256_before=model_before,
             model_sha256_after=model_after, host=__import__("platform").platform(), threads=4,
             opencv_threads=1, confidence=CONFIDENCE, floor=.001, nms_iou=.70, cap=CAP,
             tile_size=800, stride=600, initial_rss_mib=initial_rss, warmed_rss_mib=warmed_rss,
             variants=VARIANTS, images=len(records), opencv=cv2.__version__,
             onnxruntime=__import__("onnxruntime").__version__))


if __name__ == "__main__":
    data = verify_dataset()
    print(f"Verified {len(data)} recovered CRC- and decode-valid images",flush=True)
    run(data)
