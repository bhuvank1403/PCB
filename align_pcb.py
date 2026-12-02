from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(r"C:\PCB\DeepPCB\PCBData")
OUT = Path(r"C:\PCB\alignment_results")
ALIGNED = OUT / "aligned_images"
OUT.mkdir(parents=True, exist_ok=True)
ALIGNED.mkdir(parents=True, exist_ok=True)

ECC_MOTION = cv2.MOTION_AFFINE
CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    150,
    1e-6,
)

def gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image

def similarity(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-8:
        return 0.0
    return float(np.sum(a * b) / denom)

entries = (ROOT / "test.txt").read_text(encoding="utf-8").splitlines()
report = []
success_count = 0

for index, line in enumerate(entries, 1):
    parts = line.split()
    if len(parts) < 2:
        continue

    rel = Path(parts[0])
    stem = rel.stem
    folder = ROOT / rel.parent
    reference_path = folder / f"{stem}_temp.jpg"
    inspected_path = folder / f"{stem}_test.jpg"

    reference = gray(reference_path)
    inspected = gray(inspected_path)

    if reference.shape != inspected.shape:
        inspected = cv2.resize(
            inspected,
            (reference.shape[1], reference.shape[0])
        )

    before = similarity(reference, inspected)
    warp = np.eye(2, 3, dtype=np.float32)
    status = "OK"

    try:
        _, warp = cv2.findTransformECC(
            reference,
            inspected,
            warp,
            ECC_MOTION,
            CRITERIA,
            None,
            5,
        )
        aligned = cv2.warpAffine(
            inspected,
            warp,
            (reference.shape[1], reference.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        after = similarity(reference, aligned)
        success_count += 1
        cv2.imwrite(str(ALIGNED / f"{stem}_aligned.png"), aligned)
    except cv2.error:
        status = "ECC_FAILED"
        after = before

    report.append({
        "image": f"{stem}_test.jpg",
        "status": status,
        "similarity_before": round(before, 5),
        "similarity_after": round(after, 5),
        "similarity_change": round(after - before, 5),
    })

    if index % 50 == 0:
        print(f"Processed {index}/{len(entries)} pairs")

csv_path = OUT / "alignment_report.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "image", "status", "similarity_before",
        "similarity_after", "similarity_change"
    ])
    writer.writeheader()
    writer.writerows(report)

valid = [r for r in report if r["status"] == "OK"]
print("\n=== ALIGNMENT SUMMARY ===")
print("Pairs processed:", len(report))
print("ECC successful:", success_count)
print("ECC failed:", len(report) - success_count)

if valid:
    print("Mean similarity before:", round(
        np.mean([r["similarity_before"] for r in valid]), 5))
    print("Mean similarity after:", round(
        np.mean([r["similarity_after"] for r in valid]), 5))
    print("Mean similarity change:", round(
        np.mean([r["similarity_change"] for r in valid]), 5))

print("Report:", csv_path)
print("Aligned images:", ALIGNED)
