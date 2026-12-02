from pathlib import Path
import csv
from ultralytics import YOLO

ROOT = Path(r"C:\PCB")
DATA = ROOT / "pcb_yolo"
MODEL_PATH = ROOT / "runs" / "pcb_yolo11n_img960" / "weights" / "best.pt"
MISSED_CSV = ROOT / "validation_missed_classes.csv"

with MISSED_CSV.open("r", newline="", encoding="utf-8-sig") as f:
    missed = [row for row in csv.DictReader(f)
              if row["missed_class"] == "short"]

image_names = list(dict.fromkeys(row["image"] for row in missed))
model = YOLO(str(MODEL_PATH))
rows = []

for image_name in image_names:
    image_path = DATA / "images" / "val" / image_name

    if not image_path.exists():
        print(f"\nIMAGE NOT FOUND: {image_path}")
        continue

    result = model.predict(
        source=str(image_path), imgsz=960,
        conf=0.05, iou=0.5, verbose=False
    )[0]

    print(f"\nIMAGE: {image_name}")
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        print("  No predictions at confidence >= 0.05")
        continue

    for box in boxes:
        cls_id = int(box.cls.item())
        confidence = float(box.conf.item())
        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        class_name = model.names[cls_id]

        rows.append({
            "image": image_name,
            "predicted_class": class_name,
            "confidence": round(confidence, 4),
            "x1": xyxy[0], "y1": xyxy[1],
            "x2": xyxy[2], "y2": xyxy[3]
        })
        print(f"  {class_name:10s} conf={confidence:.3f} box={xyxy}")

out = ROOT / "missed_short_predictions.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["image", "predicted_class", "confidence",
                       "x1", "y1", "x2", "y2"]
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved predictions to: {out}")
