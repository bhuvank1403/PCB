import csv
from pathlib import Path

ROOT = Path(r"C:\PCB")

with (ROOT / "validation_missed_classes.csv").open(
    newline="", encoding="utf-8-sig"
) as f:
    missed = [
        r for r in csv.DictReader(f)
        if r["missed_class"] == "short"
    ]

with (ROOT / "missed_short_predictions.csv").open(
    newline="", encoding="utf-8-sig"
) as f:
    predictions = list(csv.DictReader(f))

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0

print(f"{'IMAGE':38} {'BEST CLASS':12} {'CONF':>6} {'IoU':>6}")
print("-" * 70)

for gt in missed:
    a = [float(gt[k]) for k in ("x1", "y1", "x2", "y2")]
    candidates = []

    for p in predictions:
        if p["image"] != gt["image"]:
            continue
        b = [float(p[k]) for k in ("x1", "y1", "x2", "y2")]
        candidates.append((iou(a, b), p))

    if not candidates:
        print(f"{gt['image']:38} {'NO PREDICTION':12} {'-':>6} {'0.000':>6}")
        continue

    score, p = max(candidates, key=lambda x: x[0])
    print(
        f"{gt['image']:38} {p['predicted_class']:12} "
        f"{float(p['confidence']):6.3f} {score:6.3f}"
    )
