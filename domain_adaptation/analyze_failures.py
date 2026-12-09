"""Inspect paired changes in detection errors without rerunning inference."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .evaluate import audited_image, overlay, sheet, write_csv
from .preprocess import preprocess


def read_failures(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        failures = list(csv.DictReader(stream))
    for row in failures:
        row["class_id"] = int(row["class_id"])
        row["bbox"] = json.loads(row["bbox"])
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("dev", "test", "exploratory"), default="test")
    args = parser.parse_args()
    data = json.loads(args.manifest.read_bytes())
    results = json.loads((args.run / "results.json").read_bytes())["runs"][args.split]
    c1_errors = read_failures(args.run / f"{args.split}_C1" / "failures.csv")
    records = {r["id"]: r for r in data["records"] if r["split"] == args.split}

    def missed_ids(failures):
        return {(r["image_id"], r["class_id"], tuple(r["bbox"])) for r in failures if r["kind"] == "fn"}

    baseline = missed_ids(c1_errors)
    summaries, examples = [], []
    args.output.mkdir(parents=True)
    for name, condition in results.items():
        failures = read_failures(args.run / f"{args.split}_{name}" / "failures.csv")
        missed = missed_ids(failures)
        regressions = missed - baseline
        for cls in data["classes"]:
            summaries.append(dict(variant=name, class_id=cls,
                                  newly_missed=sum(k[1] == cls for k in regressions),
                                  recovered=sum(k[1] == cls for k in baseline - missed),
                                  false_positives=sum(r["class_id"] == cls and r["kind"] == "fp"
                                                      for r in failures)))
        if name in {"C3", "C4", "C5", "C6", "C7"}:
            for cls in (0, 1):
                candidates = sorted(k for k in regressions if k[1] == cls)
                if not candidates:
                    continue
                image_id, class_id, box = candidates[0]
                r = records[image_id]
                image = audited_image(r)
                marked = {"bbox": box, "class_id": class_id}
                x1, y1, x2, y2 = map(round, box)
                pad = max(20, x2 - x1, y2 - y1)
                roi = slice(max(0, y1-pad), y2+pad), slice(max(0, x1-pad), x2+pad)
                original = overlay(image, [marked], (80, 220, 0))[roi]
                processed = overlay(preprocess(image, condition["method"]), [marked], (0, 150, 255))[roi]
                label = "open" if cls == 0 else "short"
                examples.extend([(f"{name} {label}: original (GT)", original),
                                 (f"{name} {label}: newly missed", processed)])
    write_csv(args.output / "paired_errors.csv", summaries)
    sheet(args.output / "newly_missed_microdefects.jpg", examples)
    boxes = [b["bbox"] for r in records.values() for b in r["boxes"] if not b.get("ignore")]
    scale_rows = []
    for r in records.values():
        gain = 800 / max(r["width"], r["height"])
        for b in r["boxes"]:
            x1, y1, x2, y2 = b["bbox"]
            scale_rows.append(dict(id=r["id"], class_id=b["class_id"],
                                   native_min_side_px=min(x2 - x1, y2 - y1),
                                   full_frame_min_side_px=gain * min(x2 - x1, y2 - y1)))
    write_csv(args.output / "box_scale.csv", scale_rows)
    print(f"{len(records)} images; {len(boxes)} scored-size labels; {len(examples)//2} visual pairs")


if __name__ == "__main__":
    main()
