
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

BASE = Path(r"C:\PCB")

MODEL_PATH = (
    BASE / "runs/pcb_yolo11n_img960/weights/best.pt"
)

IMAGE_PATH = (
    BASE / "pcb_yolo/images/test/"
    "group00041_00041200_test.jpg"
)

LABEL_PATH = (
    BASE / "pcb_yolo/labels/test"
    / f"{IMAGE_PATH.stem}.txt"
)

OUTPUT_DIR = BASE / "ground_truth_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = YOLO(str(MODEL_PATH))
names = model.names

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

if not LABEL_PATH.exists():
    raise FileNotFoundError(LABEL_PATH)

height, width = image.shape[:2]

ground_truth = image.copy()

print("=" * 50)
print("GROUND TRUTH ANNOTATIONS")
print("=" * 50)

gt_count = 0

# Read YOLO-format annotations
with open(LABEL_PATH, "r") as file:
    for line in file:

        if not line.strip():
            continue

        cls, xc, yc, bw, bh = map(
            float, line.split()
        )

        cls = int(cls)

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        name = names[cls]
        gt_count += 1

        print(
            f"Defect {gt_count}: {name} | "
            f"Box: ({x1}, {y1}, {x2}, {y2})"
        )

        cv2.rectangle(
            ground_truth,
            (x1, y1),
            (x2, y2),
            (0, 180, 0),
            2
        )

        cv2.putText(
            ground_truth,
            name,
            (max(0, x1), max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 180, 0),
            1
        )

print("\nTotal annotated defects:", gt_count)

# Run actual YOLO inference
results = model.predict(
    source=str(IMAGE_PATH),
    imgsz=960,
    conf=0.25,
    iou=0.7,
    device=device,
    verbose=False
)

result = results[0]
prediction = result.plot()

print("\n" + "=" * 50)
print("MODEL PREDICTIONS")
print("=" * 50)

for index, box in enumerate(result.boxes, start=1):

    cls = int(box.cls.item())
    confidence = box.conf.item()

    coords = box.xyxy[0].cpu().tolist()
    coords = [round(v, 1) for v in coords]

    print(
        f"Prediction {index}: {names[cls]} | "
        f"Confidence: {confidence:.4f} | "
        f"Box: {coords}"
    )

print("\nTotal annotated defects:", gt_count)
print("Total predicted defects:", len(result.boxes))

print("\nInference speed:")
for key, value in result.speed.items():
    print(f"{key}: {value:.2f} ms")

# Save output images
cv2.imwrite(
    str(OUTPUT_DIR / "01_original.jpg"),
    image
)

cv2.imwrite(
    str(OUTPUT_DIR / "02_ground_truth.jpg"),
    ground_truth
)

cv2.imwrite(
    str(OUTPUT_DIR / "03_prediction.jpg"),
    prediction
)

print("\nComparison completed.")
print("Output folder:", OUTPUT_DIR)
