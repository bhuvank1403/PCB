
from pathlib import Path
from collections import defaultdict
import csv
import json

ROOT = Path(r"C:\PCB\pcb_yolo")
RESULT = Path(r"C:\PCB\runs\pcb_yolo11n_img960_error_analysis")
IOU_THRESHOLD = 0.50
CONF_THRESHOLD = 0.25

NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole",
}

# Load exported predictions
with open(RESULT / "predictions.json", encoding="utf-8") as f:
    records = json.load(f)

predictions = defaultdict(list)
for r in records:
    predictions[r["image_id"]].append({
        "cls": int(r["category_id"]) - 1,
        "box": [
            r["bbox"][0], r["bbox"][1],
            r["bbox"][0] + r["bbox"][2],
            r["bbox"][1] + r["bbox"][3],
        ],
        "score": float(r["score"]),
    })

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0

def load_gt(label_path):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        cls, xc, yc, w, h = int(p[0]), *map(float, p[1:])
        boxes.append({
            "cls": cls,
            "box": [
                (xc-w/2)*640, (yc-h/2)*640,
                (xc+w/2)*640, (yc+h/2)*640,
            ],
        })
    return boxes

rows = []
total_fp = total_fn = total_tp = 0

for image_path in sorted((ROOT / "images" / "val").glob("*")):
    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    stem = image_path.stem
    gt = load_gt(ROOT / "labels" / "val" / f"{stem}.txt")
    preds = [
        p for p in predictions.get(stem, [])
        if p["score"] >= CONF_THRESHOLD and p["cls"] in NAMES
    ]
    preds.sort(key=lambda p: p["score"], reverse=True)
    used_gt = set()
    fp_by_class = defaultdict(int)
    fn_by_class = defaultdict(int)
    tp = fp = 0

    for p in preds:
        candidates = [
            (iou(p["box"], g["box"]), j)
            for j, g in enumerate(gt)
            if j not in used_gt and g["cls"] == p["cls"]
        ]
        best_iou, best_j = max(candidates, default=(0.0, -1))
        if best_iou >= IOU_THRESHOLD:
            used_gt.add(best_j)
            tp += 1
        else:
            fp += 1
            fp_by_class[NAMES[p["cls"]]] += 1

    for j, g in enumerate(gt):
        if j not in used_gt:
            fn_by_class[NAMES.get(g["cls"], str(g["cls"]))] += 1

    fn = len(gt) - len(used_gt)
    total_tp += tp
    total_fp += fp
    total_fn += fn

    errors = fp + fn
    if errors:
        rows.append({
            "image": image_path.name,
            "false_positives": fp,
            "missed_defects": fn,
            "matched_detections": tp,
            "details": (
                "FP: " + ", ".join(f"{k}={v}" for k, v in fp_by_class.items())
                + " | FN: " + ", ".join(f"{k}={v}" for k, v in fn_by_class.items())
            ),
            "_errors": errors,
        })

rows.sort(key=lambda r: (-r["_errors"], -r["missed_defects"],
                         -r["false_positives"]))

out = RESULT / "ranked_errors.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    fields = ["image", "false_positives", "missed_defects",
              "matched_detections", "details"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row[k] for k in fields})

print("\n--- AUTOMATED VALIDATION ERROR REPORT ---")
print("Confidence threshold:", CONF_THRESHOLD)
print("IoU matching threshold:", IOU_THRESHOLD)
print("Matched detections:", total_tp)
print("Unmatched predictions (FP):", total_fp)
print("Missed ground-truth defects (FN):", total_fn)
print("\nTop 15 images to inspect:")
for r in rows[:15]:
    print(
        f'{r["image"]}: FP={r["false_positives"]}, '
        f'FN={r["missed_defects"]} | {r["details"]}'
    )

print("\nFull report saved to:", out)

