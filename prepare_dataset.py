
from pathlib import Path
import random
import shutil

from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"C:\PCB\DeepPCB\PCBData")
OUT = Path(r"C:\PCB\pcb_yolo")

TRAINVAL_FILE = ROOT / "trainval.txt"
TEST_FILE = ROOT / "test.txt"

VAL_RATIO = 0.20
RANDOM_SEED = 42

# Official DeepPCB class IDs -> YOLO class IDs
CLASS_MAP = {
    1: 0,  # open
    2: 1,  # short
    3: 2,  # mousebite
    4: 3,  # spur
    5: 4,  # copper / spurious copper
    6: 5,  # pin-hole
}

CLASS_NAMES = [
    "open",
    "short",
    "mousebite",
    "spur",
    "copper",
    "pin-hole",
]


# ============================================================
# READ IMAGE-ANNOTATION PAIRS
# ============================================================

def read_pairs(list_file):
    pairs = []

    if not list_file.is_file():
        raise FileNotFoundError(
            f"Dataset list not found: {list_file}"
        )

    for line_number, line in enumerate(
        list_file.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 2:
            raise ValueError(
                f"Invalid entry at {list_file}, "
                f"line {line_number}: {line}"
            )

        # The lists omit _test.jpg and _temp.jpg.
        # Defect annotations correspond to the tested PCB image.
        listed_image_path = ROOT / parts[0]

        image_path = listed_image_path.with_name(
            listed_image_path.stem + "_test.jpg"
        )

        # Annotation filenames do not need modification.
        label_path = ROOT / parts[1]

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing tested image: {image_path}"
            )

        if not label_path.is_file():
            raise FileNotFoundError(
                f"Missing annotation: {label_path}"
            )

        pairs.append((image_path, label_path))

    if not pairs:
        raise ValueError(f"No entries found in {list_file}")

    return pairs


# ============================================================
# CONVERT ORIGINAL ANNOTATIONS TO YOLO FORMAT
# ============================================================

def convert_annotation(label_path, image_width, image_height):
    converted = []

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = line.strip()

        if not line:
            continue

        values = line.split()

        if len(values) != 5:
            raise ValueError(
                f"Invalid annotation in {label_path}, "
                f"line {line_number}: {line}"
            )

        try:
            x1, y1, x2, y2 = map(float, values[:4])
            original_class = int(values[4])
        except ValueError as exc:
            raise ValueError(
                f"Invalid annotation values in {label_path}, "
                f"line {line_number}: {line}"
            ) from exc

        if original_class not in CLASS_MAP:
            raise ValueError(
                f"Unknown class ID {original_class} "
                f"in {label_path}, line {line_number}"
            )

        # Check bounding-box coordinates against actual image size.
        if not (
            0 <= x1 < x2 <= image_width
            and 0 <= y1 < y2 <= image_height
        ):
            raise ValueError(
                f"Invalid bounding box in {label_path}, "
                f"image size {image_width}x{image_height}: {line}"
            )

        # Convert pixel coordinates to normalized YOLO coordinates.
        x_center = ((x1 + x2) / 2.0) / image_width
        y_center = ((y1 + y2) / 2.0) / image_height
        box_width = (x2 - x1) / image_width
        box_height = (y2 - y1) / image_height

        yolo_class = CLASS_MAP[original_class]

        converted.append(
            f"{yolo_class} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

    return converted


# ============================================================
# COPY IMAGES AND WRITE YOLO LABELS
# ============================================================

def process_pairs(pairs, split):
    image_dir = OUT / "images" / split
    label_dir = OUT / "labels" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for index, (image_path, label_path) in enumerate(
        pairs, start=1
    ):
        # Include the group name to avoid filename collisions.
        group_name = image_path.parent.parent.name
        output_stem = f"{group_name}_{image_path.stem}"

        destination_image = image_dir / f"{output_stem}.jpg"
        destination_label = label_dir / f"{output_stem}.txt"

        # Read actual dimensions instead of assuming 640x640.
        with Image.open(image_path) as image:
            image_width, image_height = image.size

        yolo_labels = convert_annotation(
            label_path,
            image_width,
            image_height,
        )

        # Copy original image without resizing or altering it.
        shutil.copy2(image_path, destination_image)

        # Write one YOLO annotation per defect.
        destination_label.write_text(
            "\n".join(yolo_labels)
            + ("\n" if yolo_labels else ""),
            encoding="utf-8",
        )

        if index % 100 == 0 or index == len(pairs):
            print(
                f"{split}: processed {index}/{len(pairs)}"
            )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("DeepPCB -> YOLO Dataset Preparation")
    print("=" * 60)

    # Prevent accidental overwriting of an existing dataset.
    if OUT.exists():
        raise FileExistsError(
            f"\nOutput folder already exists:\n{OUT}\n"
            "No files were overwritten. Inspect the folder "
            "before deciding whether to rename or remove it."
        )

    print("\nReading official dataset lists...")

    trainval_pairs = read_pairs(TRAINVAL_FILE)
    test_pairs = read_pairs(TEST_FILE)

    # Check for overlap between official trainval and test lists.
    trainval_images = {
        str(image.resolve())
        for image, _ in trainval_pairs
    }

    test_images = {
        str(image.resolve())
        for image, _ in test_pairs
    }

    overlap = trainval_images.intersection(test_images)

    if overlap:
        raise ValueError(
            f"Trainval and test lists overlap: {len(overlap)} images"
        )

    # Create a reproducible 80/20 train-validation split.
    random.seed(RANDOM_SEED)

    shuffled_pairs = trainval_pairs.copy()
    random.shuffle(shuffled_pairs)

    validation_count = round(
        len(shuffled_pairs) * VAL_RATIO
    )

    val_pairs = shuffled_pairs[:validation_count]
    train_pairs = shuffled_pairs[validation_count:]

    print(f"\nTrainval pool: {len(trainval_pairs)}")
    print(f"Training set: {len(train_pairs)}")
    print(f"Validation set: {len(val_pairs)}")
    print(f"Official test set: {len(test_pairs)}")

    print("\nConverting training images...")
    process_pairs(train_pairs, "train")

    print("\nConverting validation images...")
    process_pairs(val_pairs, "val")

    print("\nConverting official test images...")
    process_pairs(test_pairs, "test")

    # Write the Ultralytics YOLO configuration.
    yaml_text = (
        f"path: '{OUT.as_posix()}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(CLASS_NAMES)}\n"
        "names:\n"
        + "".join(
            f"  {index}: '{name}'\n"
            for index, name in enumerate(CLASS_NAMES)
        )
    )

    (OUT / "data.yaml").write_text(
        yaml_text,
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 60)
    print(f"Dataset directory: {OUT}")
    print(f"YOLO configuration: {OUT / 'data.yaml'}")
    print("\nFinal image counts:")
    print(f"  Train      : {len(train_pairs)}")
    print(f"  Validation : {len(val_pairs)}")
    print(f"  Test       : {len(test_pairs)}")
    print("\nClass names:")
    for index, name in enumerate(CLASS_NAMES):
        print(f"  {index}: {name}")


if __name__ == "__main__":
    main()
