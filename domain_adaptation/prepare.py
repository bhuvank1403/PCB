"""Build audited manifests from preserved originals."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np

MAPPINGS = Path(__file__).with_name("class_mapping.json")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def xyxy(values, fmt, width, height):
    values = [float(v) for v in values]
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite box")
    if fmt == "polygon":
        if len(values) != 8:
            raise ValueError("expected four oriented corners")
        xs, ys = values[::2], values[1::2]
        values = [min(xs), min(ys), max(xs), max(ys)]
    elif fmt == "coco":
        x, y, w, h = values
        values = [x, y, x + w, y + h]
    elif fmt == "yolo":
        x, y, w, h = values
        values = [(x - w / 2) * width, (y - h / 2) * height,
                  (x + w / 2) * width, (y + h / 2) * height]
    x1, y1, x2, y2 = values
    eps = max(width, height) * 1e-6 if fmt == "yolo" else 1e-6
    if not (-eps <= x1 < x2 <= width + eps and -eps <= y1 < y2 <= height + eps):
        raise ValueError(f"out-of-bounds or degenerate box {values}")
    return [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]


def coco_index(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i for i in data["images"]}
    labels = defaultdict(list)
    for ann in data["annotations"]:
        if ann["image_id"] not in images:
            raise ValueError(f"Orphan COCO annotation {ann.get('id')}")
        labels[ann["image_id"]].append((cats[ann["category_id"]], ann["bbox"], "coco",
                                        bool(ann.get("iscrowd") or ann.get("ignore"))))
    index = {Path(i["file_name"]).as_posix(): (i, labels[i["id"]]) for i in images.values()}
    if len(index) != len(images):
        raise ValueError("Duplicate COCO image file names")
    return index


def read_labels(args, relative, index, class_names):
    if args.format == "coco":
        metadata, labels = index.get(relative.as_posix(), (None, []))
        return labels, metadata is not None, metadata
    suffix = ".xml" if args.format == "voc" else ".txt"
    path = args.labels / relative.with_suffix(suffix)
    if not path.is_file():
        return [], False, None
    if args.format == "voc":
        root = ET.parse(path).getroot()
        labels = []
        for obj in root.findall("object"):
            xmin, ymin, xmax, ymax = [float(obj.findtext("bndbox/" + k))
                                       for k in ("xmin", "ymin", "xmax", "ymax")]
            if args.voc_one_based:
                xmin -= 1
                ymin -= 1
            labels.append((obj.findtext("name"), [xmin, ymin, xmax, ymax],
                           "xyxy", obj.findtext("difficult") == "1"))
        return labels, True, None
    labels = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            cls, *coords = line.split()
            labels.append((class_names[int(cls)], coords, "yolo", False))
    return labels, True, None


def fingerprint(image):
    sample = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(sample[:, 1:] > sample[:, :-1]).tobytes(), "big")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("images", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", choices=("coco", "voc", "yolo"), required=True)
    parser.add_argument("--class-names", type=Path, help="JSON list of names in YOLO class-ID order")
    parser.add_argument("--voc-one-based", action="store_true")
    parser.add_argument("--domain", choices=("binary", "exposed_copper", "etched_AOI",
                                            "green_solder_mask", "other_coloured"),
                        help="Override only after verifying the physical domain for the supplied image subset")
    parser.add_argument("--groups", type=Path, help="CSV with image,split,design_id,board_id,status")
    parser.add_argument("--reference-prefix-groups", action="store_true",
                        help="Use only for the local DeepPCB reference filenames")
    args = parser.parse_args()
    source = json.loads(MAPPINGS.read_text(encoding="utf-8-sig"))[args.dataset]
    mapping = {key(k): v for k, v in source["classes"].items()}
    index = coco_index(args.labels) if args.format == "coco" else {}
    class_names = json.loads(args.class_names.read_text(encoding="utf-8-sig")) if args.class_names else []
    groups = {}
    if args.groups:
        with args.groups.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["image"] in groups:
                    raise ValueError(f"Duplicate grouping row: {row['image']}")
                groups[row["image"]] = row
    if args.reference_prefix_groups and args.dataset != "deep_pcb_reference":
        parser.error("prefix grouping is specific to the local reference")
    records, issues, duplicates = [], [], []
    seen_hashes = defaultdict(list)
    seen_coco, seen_images = set(), set()
    for path in sorted(args.images.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        relative = path.relative_to(args.images)
        image_id = relative.as_posix()
        seen_images.add(image_id)
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            issues.append([image_id, "unreadable"])
            continue
        h, w = image.shape[:2]
        row = groups.get(image_id, {})
        design = row.get("design_id") or None
        board = row.get("board_id") or None
        split = row.get("split", "exploratory")
        if split not in {"dev", "test", "exploratory", "exclude"}:
            raise ValueError(f"Invalid split for {image_id}: {split}")
        if args.reference_prefix_groups:
            design = path.stem.split("_")[0]
            split = "dev" if design == "group44000" else "test"
        boxes = []
        try:
            labels, present, metadata = read_labels(args, relative, index, class_names)
            if metadata:
                seen_coco.add(image_id)
                if (metadata["width"], metadata["height"]) != (w, h):
                    raise ValueError("annotation dimensions differ from decoded image")
            for name, coords, fmt, ignored in labels:
                if key(name) not in mapping:
                    raise ValueError(f"unknown category: {name}")
                boxes.append({"bbox": xyxy(coords, fmt, w, h), "class_id": mapping[key(name)],
                              "source_class": name, "ignore": ignored})
        except (ValueError, IndexError, TypeError, KeyError, ET.ParseError) as err:
            issues.append([image_id, str(err)])
            continue
        status = "annotated" if boxes else "zero_annotation" if present else "unannotated"
        if row.get("status") == "verified_negative":
            if boxes:
                raise ValueError(f"Negative status conflicts with labels for {image_id}")
            status = "verified_negative"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        seen_hashes[digest].append(image_id)
        records.append(dict(id=image_id, path=path.as_posix(), width=w, height=h, sha256=digest,
                            dhash=fingerprint(image), split=split, design_id=design, board_id=board,
                            status=status, boxes=boxes))
    issues.extend([name, "grouping entry has no image"] for name in sorted(groups.keys() - seen_images))
    issues.extend([name, "COCO image unavailable or unreadable"] for name in sorted(index.keys() - seen_coco))
    for ids in seen_hashes.values():
        if len(ids) > 1:
            duplicates.append(ids)
    near_pairs = []
    for i, left in enumerate(records):
        for right in records[:i]:
            if left["sha256"] == right["sha256"]:
                continue
            distance = (left["dhash"] ^ right["dhash"]).bit_count()
            if distance <= 4:
                near_pairs.append([left["id"], right["id"], distance])
    seen_splits = defaultdict(set)
    for r in records:
        if r["split"] in {"dev", "test"}:
            for field in ("design_id", "board_id", "sha256"):
                if r[field]:
                    seen_splits[(field, r[field])].add(r["split"])
    leakage = [list(k) for k, v in seen_splits.items() if len(v) > 1]
    splits = {r["id"]: r["split"] for r in records}
    unresolved = [[a, b, d] for a, b, d in near_pairs if {splits[a], splits[b]} == {"dev", "test"}]
    eligible = [r for r in records if r["split"] in {"dev", "test"}]
    manifest = dict(dataset=args.dataset, domain=args.domain or source["domain"], classes=sorted(
        {c for c in mapping.values() if c is not None}), records=records, issues=issues,
        exact_duplicates=duplicates, near_duplicate_candidates=near_pairs, split_conflicts=leakage,
        unreviewed_cross_split_near_duplicates=unresolved, identity_coverage={
            field: sum(bool(r[field]) for r in eligible) for field in ("design_id", "board_id")},
        dimensions=Counter(f'{r["width"]}x{r["height"]}' for r in records),
        statuses=Counter(r["status"] for r in records),
        class_counts=Counter(b["source_class"] for r in records for b in r["boxes"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    print(f"{len(records)} decoded and audited, {len(issues)} issues, {len(near_pairs)} near pairs")


if __name__ == "__main__":
    main()
