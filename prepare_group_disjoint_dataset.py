
from pathlib import Path
from collections import Counter
import shutil
import csv
import hashlib
import math

# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

SOURCE = BASE / "pcb_yolo"

OUTPUT = BASE / "pcb_group_disjoint_yolo"

TRAIN_GROUPS = {
    "group00041",
    "group13000",
    "group20085",
    "group92000"
}

VAL_GROUPS = {
    "group44000",
    "group50600",
    "group77000"
}

CLASS_NAMES = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole"
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

EXPECTED_COUNTS = {
    "train": 800,
    "val": 200,
    "test": 500
}


# ==========================================
# VERIFY GROUP CONFIGURATION
# ==========================================

if TRAIN_GROUPS & VAL_GROUPS:
    raise RuntimeError(
        "Training and validation groups overlap."
    )

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

print("=" * 70)
print("GROUP-DISJOINT PCB DATASET PREPARATION")
print("=" * 70)

print("Source:", SOURCE)
print("Output:", OUTPUT)

print("\nTraining groups:")
for group in sorted(TRAIN_GROUPS):
    print(group)

print("\nValidation groups:")
for group in sorted(VAL_GROUPS):
    print(group)


# ==========================================
# COLLECT ALL SOURCE RECORDS
# ==========================================

records = []

sample_ids = set()

for old_split in ["train", "val", "test"]:

    image_dir = SOURCE / "images" / old_split
    label_dir = SOURCE / "labels" / old_split

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    if not label_dir.exists():
        raise FileNotFoundError(label_dir)

    images = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS
    ])

    for image_path in images:

        stem = image_path.stem
        group = stem.split("_")[0]

        if stem in sample_ids:
            raise RuntimeError(
                f"Duplicate sample ID: {stem}"
            )

        sample_ids.add(stem)

        label_path = (
            label_dir / f"{stem}.txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        # Keep the original test set unchanged.

        if old_split == "test":

            new_split = "test"

        elif group in TRAIN_GROUPS:

            new_split = "train"

        elif group in VAL_GROUPS:

            new_split = "val"

        else:

            raise RuntimeError(
                f"Unassigned development group: {group}"
            )

        # Validate annotation values.

        class_counts = Counter()

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        for line in lines:

            if not line.strip():
                continue

            values = list(
                map(float, line.split())
            )

            if len(values) != 5:
                raise ValueError(
                    f"Invalid annotation: {label_path}"
                )

            cls, xc, yc, bw, bh = values

            if (
                not all(
                    math.isfinite(v)
                    for v in values
                )
                or cls != int(cls)
                or int(cls) not in CLASS_NAMES
                or not 0 <= xc <= 1
                or not 0 <= yc <= 1
                or not 0 < bw <= 1
                or not 0 < bh <= 1
            ):
                raise ValueError(
                    f"Invalid label values: {label_path}"
                )

            class_counts[int(cls)] += 1

        records.append({

            "image_path": image_path,

            "label_path": label_path,

            "image": image_path.name,

            "stem": stem,

            "group": group,

            "original_split": old_split,

            "new_split": new_split,

            "class_counts": class_counts,

            "annotations": sum(
                class_counts.values()
            )
        })


# ==========================================
# VERIFY PROPOSED SPLIT BEFORE COPYING
# ==========================================

if len(records) != 1500:
    raise RuntimeError(
        f"Expected 1500 samples, found {len(records)}"
    )

split_counts = Counter(
    r["new_split"]
    for r in records
)

for split, expected in EXPECTED_COUNTS.items():

    if split_counts[split] != expected:

        raise RuntimeError(
            f"{split}: Expected {expected}, "
            f"found {split_counts[split]}"
        )

split_groups = {}
split_classes = {}

for split in ["train", "val", "test"]:

    subset = [
        r for r in records
        if r["new_split"] == split
    ]

    split_groups[split] = {
        r["group"] for r in subset
    }

    class_counts = Counter()

    for row in subset:

        class_counts.update(
            row["class_counts"]
        )

    split_classes[split] = class_counts

    # Ensure all six classes occur in each split.

    missing = [

        CLASS_NAMES[cls]

        for cls in CLASS_NAMES

        if class_counts[cls] == 0
    ]

    if missing:

        raise RuntimeError(
            f"{split}: Missing classes: {missing}"
        )

if split_groups["train"] != TRAIN_GROUPS:
    raise RuntimeError(
        "Training group verification failed."
    )

if split_groups["val"] != VAL_GROUPS:
    raise RuntimeError(
        "Validation group verification failed."
    )

if split_groups["train"] & split_groups["val"]:
    raise RuntimeError(
        "Train-validation group overlap detected."
    )

original_test = {

    r["stem"] for r in records

    if r["original_split"] == "test"
}

new_test = {

    r["stem"] for r in records

    if r["new_split"] == "test"
}

if original_test != new_test:
    raise RuntimeError(
        "Original test set has been changed."
    )

print("\nPRE-COPY VERIFICATION PASSED")


# ==========================================
# CREATE OUTPUT DIRECTORIES
# ==========================================

for split in ["train", "val", "test"]:

    (OUTPUT / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# COPY IMAGES AND LABELS
# ==========================================

print("\nCOPYING DATASET")

for index, row in enumerate(records, 1):

    split = row["new_split"]

    destination_image = (

        OUTPUT / "images" / split

        / row["image_path"].name
    )

    destination_label = (

        OUTPUT / "labels" / split

        / row["label_path"].name
    )

    shutil.copy2(
        row["image_path"],
        destination_image
    )

    shutil.copy2(
        row["label_path"],
        destination_label
    )

    if index % 100 == 0:

        print(
            f"Copied {index}/{len(records)}"
        )


# ==========================================
# VERIFY COPIED DATASET
# ==========================================

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


for split in ["train", "val", "test"]:

    subset = [
        r for r in records
        if r["new_split"] == split
    ]

    expected_images = {
        r["image_path"].name
        for r in subset
    }

    expected_labels = {
        r["label_path"].name
        for r in subset
    }

    image_dir = OUTPUT / "images" / split
    label_dir = OUTPUT / "labels" / split

    actual_images = {

        p.name for p in image_dir.iterdir()

        if p.suffix.lower() in EXTENSIONS
    }

    actual_labels = {

        p.name for p in label_dir.glob("*.txt")
    }

    if actual_images != expected_images:
        raise RuntimeError(
            f"{split}: Copied image mismatch."
        )

    if actual_labels != expected_labels:
        raise RuntimeError(
            f"{split}: Copied label mismatch."
        )

    for row in subset:

        copied_image = (
            image_dir / row["image_path"].name
        )

        copied_label = (
            label_dir / row["label_path"].name
        )

        if (
            sha256(copied_image)
            != sha256(row["image_path"])
        ):

            raise RuntimeError(
                f"Image hash mismatch: {copied_image}"
            )

        if (
            sha256(copied_label)
            != sha256(row["label_path"])
        ):

            raise RuntimeError(
                f"Label hash mismatch: {copied_label}"
            )


# ==========================================
# CREATE DATASET YAML
# ==========================================

yaml_path = OUTPUT / "data.yaml"

yaml_text = (

    f"path: {OUTPUT.as_posix()}\n"

    "train: images/train\n"

    "val: images/val\n"

    "test: images/test\n"

    "nc: 6\n"

    "names:\n"
)

for cls, name in CLASS_NAMES.items():

    yaml_text += f"  {cls}: {name}\n"

yaml_path.write_text(

    yaml_text,

    encoding="utf-8"
)


# ==========================================
# SAVE DATASET MANIFEST
# ==========================================

manifest_path = (
    OUTPUT / "split_manifest.csv"
)

with manifest_path.open(

    "w",

    newline="",

    encoding="utf-8"

) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=[

            "image",

            "group",

            "original_split",

            "new_split",

            "annotations"

        ]
    )

    writer.writeheader()

    for row in records:

        writer.writerow({

            "image": row["image"],

            "group": row["group"],

            "original_split":
                row["original_split"],

            "new_split":
                row["new_split"],

            "annotations":
                row["annotations"]

        })


# ==========================================
# FINAL SPLIT SUMMARY
# ==========================================

print("\n" + "=" * 70)
print("FINAL DATASET SPLIT SUMMARY")
print("=" * 70)

for split in ["train", "val", "test"]:

    print(f"\n=== {split.upper()} ===")

    print("Images:", split_counts[split])

    print(
        "Groups:",
        len(split_groups[split])
    )

    print(
        "Annotations:",
        sum(split_classes[split].values())
    )

    group_counts = Counter(

        r["group"] for r in records

        if r["new_split"] == split
    )

    for group, count in sorted(
        group_counts.items()
    ):

        print(f"{group}: {count}")


# ==========================================
# CLASS DISTRIBUTION COMPARISON
# ==========================================

print("\n" + "=" * 65)
print("DEFECT CLASS DISTRIBUTION")
print("=" * 65)

print(

    f"{'Class':15s}"

    f"{'Train':>12s}"

    f"{'Val':>12s}"

    f"{'Test':>12s}"
)

for cls, name in CLASS_NAMES.items():

    print(

        f"{name:15s}"

        f"{split_classes['train'][cls]:12d}"

        f"{split_classes['val'][cls]:12d}"

        f"{split_classes['test'][cls]:12d}"
    )


# ==========================================
# GROUP OVERLAP AUDIT
# ==========================================

print("\n=== GROUP OVERLAP ===")

for a, b in [

    ("train", "val"),

    ("train", "test"),

    ("val", "test")

]:

    overlap = (
        split_groups[a] & split_groups[b]
    )

    print(

        f"{a} vs {b}: "

        f"{len(overlap)} shared groups"

    )

    print(sorted(overlap))


# ==========================================
# FINAL INTEGRITY REPORT
# ==========================================

print("\n=== INTEGRITY VERIFICATION ===")

print("Total images:", len(records))

print(
    "Train-validation group overlap:",
    len(
        split_groups["train"]
        & split_groups["val"]
    )
)

print("All six classes present in every split: YES")

print("Original test sample identities unchanged: YES")

print("Copied image and label hashes verified: YES")

print("Original dataset preserved: YES")

print("\nDataset YAML:", yaml_path)

print("Manifest:", manifest_path)

print(
    "\nNOTE: Training and validation are group-disjoint."
)

print(
    "The preserved test set still shares "
    "groups with development data."
)

print(
    "\nGROUP-DISJOINT DATASET PREPARATION COMPLETE"
)
