
from pathlib import Path
from collections import Counter
from PIL import Image

ROOT = Path(r"C:\PCB\pcb_yolo")
SPLITS = ["train", "val", "test"]

class_counts = Counter()
total_images = 0
total_boxes = 0
errors = []

for split in SPLITS:
    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    images = sorted(image_dir.glob("*.jpg"))
    total_images += len(images)

    print(f"\n--- {split.upper()} ---")
    print(f"Images: {len(images)}")

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.is_file():
            errors.append(f"Missing label: {label_path}")
            continue

        try:
            with Image.open(image_path) as image:
                width, height = image.size

            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                if not line.strip():
                    continue

                values = line.split()

                if len(values) != 5:
                    errors.append(
                        f"Malformed label: {label_path}:{line_number}"
                    )
                    continue

                cls = int(values[0])
                x, y, w, h = map(float, values[1:])

                if cls not in range(6):
                    errors.append(
                        f"Invalid class {cls}: {label_path}:{line_number}"
                    )
                    continue

                if not (
                    0 <= x <= 1 and 0 <= y <= 1
                    and 0 < w <= 1 and 0 < h <= 1
                    and x - w / 2 >= -1e-6
                    and y - h / 2 >= -1e-6
                    and x + w / 2 <= 1 + 1e-6
                    and y + h / 2 <= 1 + 1e-6
                ):
                    errors.append(
                        f"Invalid YOLO coordinates: "
                        f"{label_path}:{line_number}"
                    )
                    continue

                class_counts[cls] += 1
                total_boxes += 1

        except Exception as exc:
            errors.append(f"{label_path}: {exc}")

print("\n" + "=" * 45)
print("DATASET VERIFICATION")
print("=" * 45)
print(f"Total images: {total_images}")
print(f"Total valid boxes: {total_boxes}")

names = [
    "open", "short", "mousebite",
    "spur", "copper", "pin-hole"
]

print("\nBounding boxes per class:")
for cls, name in enumerate(names):
    print(f"{cls}: {name}: {class_counts[cls]}")

if errors:
    print(f"\nERRORS FOUND: {len(errors)}")
    for error in errors[:30]:
        print(error)
else:
    print("\nPASS: All checked labels are valid.")
