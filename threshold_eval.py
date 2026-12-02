from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
import csv
import yaml
import numpy as np

ROOT = Path(r"C:\PCB")
CFG = ROOT / "pcb_yolo" / "data.yaml"
MODEL_PATH = ROOT / "runs" / "pcb_yolo11n_img960" / "weights" / "best.pt"

with CFG.open("r", encoding="utf-8-sig") as f:
    cfg = yaml.safe_load(f)

val_dir = Path(cfg["path"]) / cfg["val"]
label_dir = ROOT / "pcb_yolo" / "labels" / "val"

model = YOLO(str(MODEL_PATH))
thresholds = [0.05, 0.10, 0.15, 0.25]
all_predictions = []
total_gt = 0

def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0

gt_by_image = {}
images = sorted(val_dir.glob("*"))

for image_path in images:
    if image_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
        continue

    label_path = label_dir / (image_path.stem + ".txt")
    gt = []

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            W = H = 640
            gt.append((cls, [
                (xc-w/2)*W, (yc-h/2)*H,
                (xc+w/2)*W, (yc+h/2)*H
            ]))

    gt_by_image[image_path.name] = gt
    total_gt += len(gt)

    result = model.predict(
        source=str(image_path),
        imgsz=960,
        conf=0.001,
        iou=0.7,
        verbose=False
    )[0]

    if result.boxes is None:
        continue

    for b in result.boxes:
        all_predictions.append({
            "image": image_path.name,
            "cls": int(b.cls.item()),
            "conf": float(b.conf.item()),
            "box": [float(v) for v in b.xyxy[0].tolist()]
        })

print(f"Validation images: {len(gt_by_image)}")
print(f"Ground-truth boxes: {total_gt}")
print("\nThreshold  Precision  Recall  TP  FP  FN")
print("-" * 48)

for threshold in thresholds:
    tp = fp = fn = 0

    for image_name, gt_list in gt_by_image.items():
        preds = [
            p for p in all_predictions
            if p["image"] == image_name and p["conf"] >= threshold
        ]
        preds.sort(key=lambda p: p["conf"], reverse=True)
        used_gt = set()

        for p in preds:
            best_iou, best_j = 0.0, None
            for j, (gt_cls, gt_box) in enumerate(gt_list):
                if j in used_gt or gt_cls != p["cls"]:
                    continue
                score = box_iou(p["box"], gt_box)
                if score > best_iou:
                    best_iou, best_j = score, j

            if best_j is not None and best_iou >= 0.5:
                tp += 1
                used_gt.add(best_j)
            else:
                fp += 1

        fn += len(gt_list) - len(used_gt)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    print(f"{threshold:9.2f}  {precision:9.4f}  {recall:6.4f}  {tp:3} {fp:3} {fn:3}")

print("\nNote: This is a custom class-aware IoU@0.5 threshold analysis.")
print("Use it for threshold comparison, not as a replacement for official mAP.")
