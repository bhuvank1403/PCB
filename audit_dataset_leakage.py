
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import csv

import cv2


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

ROOT = BASE / "pcb_yolo/images"

OUTPUT = BASE / "dataset_integrity_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}


# ==========================================
# STORAGE
# ==========================================

file_hashes = defaultdict(list)
pixel_hashes = defaultdict(list)
sample_ids = defaultdict(list)

split_groups = {}
split_counts = {}

unreadable = []

records = []


# ==========================================
# AUDIT ALL DATASET IMAGES
# ==========================================

print("=" * 70)
print("PCB DATASET INTEGRITY AND LEAKAGE AUDIT")
print("=" * 70)

for split in SPLITS:

    images = sorted([
        p for p in (ROOT / split).iterdir()
        if p.suffix.lower() in EXTENSIONS
    ])

    groups = Counter()

    print(f"\nProcessing {split}: {len(images)} images")

    split_counts[split] = len(images)

    for index, path in enumerate(images, 1):

        group = path.stem.split("_")[0]

        groups[group] += 1

        item = {
            "split": split,
            "group": group,
            "image": path.name,
            "path": str(path)
        }

        # Check duplicate sample identifiers.

        sample_ids[path.stem].append(item)

        # Check exact file duplicates.

        file_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        file_hashes[file_hash].append(item)

        # Check identical decoded image pixels.

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR
        )

        if image is None:

            unreadable.append(item)
            continue

        hasher = hashlib.sha256()

        hasher.update(
            str(image.shape).encode("utf-8")
        )

        hasher.update(
            str(image.dtype).encode("utf-8")
        )

        hasher.update(image.tobytes())

        pixel_hash = hasher.hexdigest()

        pixel_hashes[pixel_hash].append(item)

        records.append({

            **item,

            "file_sha256": file_hash,

            "pixel_sha256": pixel_hash

        })

        if index % 100 == 0:

            print(
                f"Processed {index}/{len(images)}"
            )

    split_groups[split] = set(groups)

    print("PCB groups:", len(groups))


# ==========================================
# CROSS-SPLIT DUPLICATE DETECTION
# ==========================================

def find_cross_split_duplicates(
    mapping,
    category
):

    duplicate_groups = []

    rows = []

    for key, items in mapping.items():

        involved_splits = {
            item["split"]
            for item in items
        }

        if len(involved_splits) < 2:
            continue

        duplicate_groups.append(items)

        for item in items:

            rows.append({

                "category": category,

                "duplicate_key": key,

                **item

            })

    return duplicate_groups, rows


id_duplicates, id_rows = (
    find_cross_split_duplicates(
        sample_ids,
        "SAMPLE_ID"
    )
)

file_duplicates, file_rows = (
    find_cross_split_duplicates(
        file_hashes,
        "FILE_HASH"
    )
)

pixel_duplicates, pixel_rows = (
    find_cross_split_duplicates(
        pixel_hashes,
        "PIXEL_HASH"
    )
)


# ==========================================
# SEEN VS UNSEEN TEST GROUPS
# ==========================================

train_groups = split_groups["train"]

development_groups = (
    split_groups["train"]
    | split_groups["val"]
)

test_records = [
    row for row in records
    if row["split"] == "test"
]

seen = [
    row for row in test_records
    if row["group"] in train_groups
]

unseen = [
    row for row in test_records
    if row["group"] not in development_groups
]


# ==========================================
# CSV REPORTS
# ==========================================

def save_csv(path, rows, fieldnames=None):

    if fieldnames is None:

        fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(

    OUTPUT / "image_integrity_manifest.csv",

    records

)

duplicate_rows = (
    id_rows
    + file_rows
    + pixel_rows
)

save_csv(

    OUTPUT / "cross_split_duplicates.csv",

    duplicate_rows,

    fieldnames=[
        "category",
        "duplicate_key",
        "split",
        "group",
        "image",
        "path"
    ]

)

save_csv(

    OUTPUT / "seen_test_images.csv",

    seen,

    fieldnames=[
        "split",
        "group",
        "image",
        "path",
        "file_sha256",
        "pixel_sha256"
    ]

)

save_csv(

    OUTPUT / "unseen_test_images.csv",

    unseen,

    fieldnames=[
        "split",
        "group",
        "image",
        "path",
        "file_sha256",
        "pixel_sha256"
    ]

)


# ==========================================
# FINAL AUDIT RESULTS
# ==========================================

print("\n" + "=" * 70)
print("DATASET INTEGRITY SUMMARY")
print("=" * 70)

print(
    "Total dataset images:",
    sum(split_counts.values())
)

print("Readable images:", len(records))

print("Unreadable images:", len(unreadable))

print("\nCROSS-SPLIT DUPLICATES")

print(
    "Duplicate sample ID groups:",
    len(id_duplicates)
)

print(
    "Exact file duplicate groups:",
    len(file_duplicates)
)

print(
    "Exact decoded pixel duplicate groups:",
    len(pixel_duplicates)
)

print("\nGROUP OVERLAP")

for a, b in [

    ("train", "val"),

    ("train", "test"),

    ("val", "test")

]:

    overlap = (
        split_groups[a]
        & split_groups[b]
    )

    print(
        f"{a} vs {b}: "
        f"{len(overlap)} shared groups"
    )

print("\nTEST GROUP GENERALIZATION")

print("Seen-group test images:", len(seen))

print("Unseen-group test images:", len(unseen))

print(
    "Unseen groups:",
    sorted({
        item["group"]
        for item in unseen
    })
)

print("\nLEAKAGE ASSESSMENT")

if id_duplicates or file_duplicates or pixel_duplicates:

    print(
        "WARNING: Cross-split exact duplicates "
        "or duplicate sample IDs detected."
    )

else:

    print(
        "No cross-split exact duplicate files, "
        "decoded pixels or sample IDs detected."
    )

print(
    "Note: Near-duplicates and overlapping "
    "PCB patches are not ruled out."
)

print("\nOutput directory:", OUTPUT)

print("\nDATASET INTEGRITY AUDIT COMPLETE")
