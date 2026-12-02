
from pathlib import Path
import hashlib
import torch
from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

DATASET = BASE / "pcb_group_disjoint_yolo/data.yaml"

PRETRAINED = BASE / "yolo11n.pt"

PROJECT = BASE / "runs"

RUN_NAME = "pcb_M2_group_baseline_img960"

RUN_DIR = PROJECT / RUN_NAME

IMAGE_SIZE = 960
BATCH_SIZE = 4
EPOCHS = 50
SEED = 42


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("=" * 70)
    print("M2 - GROUP-DISJOINT BASELINE TRAINING")
    print("=" * 70)

    # ======================================
    # VERIFY REQUIRED FILES
    # ======================================

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    if not PRETRAINED.exists():
        raise FileNotFoundError(PRETRAINED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check PyTorch GPU installation."
        )

    if RUN_DIR.exists():
        raise FileExistsError(
            f"Training directory already exists: {RUN_DIR}"
        )

    # ======================================
    # GPU VERIFICATION
    # ======================================

    print("PyTorch version:", torch.__version__)

    print("CUDA available:", torch.cuda.is_available())

    print("GPU:", torch.cuda.get_device_name(0))

    gpu_memory = (
        torch.cuda.get_device_properties(0)
        .total_memory / (1024 ** 3)
    )

    print(f"GPU memory: {gpu_memory:.2f} GiB")

    # ======================================
    # TRAINING CONFIGURATION
    # ======================================

    print("\nDataset:", DATASET)

    print("Pretrained checkpoint:", PRETRAINED)

    print("Image size:", IMAGE_SIZE)

    print("Batch size:", BATCH_SIZE)

    print("Epochs:", EPOCHS)

    print("Random seed:", SEED)

    print("Rotation augmentation: 0 degrees")

    # ======================================
    # VERIFY PRETRAINED CHECKPOINT HASH
    # ======================================

    sha256 = hashlib.sha256(
        PRETRAINED.read_bytes()
    ).hexdigest()

    print("\nPretrained checkpoint SHA-256:")

    print(sha256)

    # ======================================
    # LOAD PRETRAINED YOLO11n
    # ======================================

    model = YOLO(str(PRETRAINED))

    print("\nPretrained model loaded successfully.")

    model.info()

    # ======================================
    # TRAIN M2 BASELINE
    # ======================================

    model.train(

        # Dataset

        data=str(DATASET),

        # Training configuration

        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        device=0,
        workers=4,

        pretrained=True,

        optimizer="auto",

        patience=100,

        seed=SEED,
        deterministic=True,

        amp=True,
        cache=False,

        # Learning-rate configuration

        lr0=0.01,
        lrf=0.01,

        momentum=0.937,
        weight_decay=0.0005,

        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,

        cos_lr=False,
        nbs=64,

        # Loss weights

        box=7.5,
        cls=0.5,
        dfl=1.5,

        # Geometric augmentation
        # Original baseline configuration

        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,

        flipud=0.0,
        fliplr=0.5,

        # Photometric augmentation

        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        bgr=0.0,

        # Image composition augmentation

        mosaic=1.0,
        close_mosaic=10,

        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,

        # Other training settings

        rect=False,
        multi_scale=0.0,
        dropout=0.0,

        fraction=1.0,
        resume=False,

        # Validation settings

        val=True,
        iou=0.7,
        max_det=300,

        # Save model and training results

        save=True,
        save_period=-1,
        plots=True,

        project=str(PROJECT),
        name=RUN_NAME,

        exist_ok=False,
        verbose=True

    )

    # ======================================
    # VERIFY SAVED CHECKPOINTS
    # ======================================

    best_path = RUN_DIR / "weights/best.pt"

    last_path = RUN_DIR / "weights/last.pt"

    print("\n" + "=" * 70)
    print("M2 BASELINE TRAINING COMPLETE")
    print("=" * 70)

    for path in [best_path, last_path]:

        if not path.exists():
            raise FileNotFoundError(path)

        print(
            f"{path.name}: "
            f"{path.stat().st_size / 1e6:.2f} MB"
        )

        print("Location:", path)

    # ======================================
    # SAVE INITIALIZATION HASH
    # ======================================

    hash_path = RUN_DIR / "pretrained_sha256.txt"

    hash_path.write_text(
        sha256 + "\n",
        encoding="utf-8"
    )

    # ======================================
    # FINAL OUTPUT
    # ======================================

    print("\nResults directory:", RUN_DIR)

    print("Training metrics:", RUN_DIR / "results.csv")

    print("Training curves:", RUN_DIR / "results.png")

    print("Training configuration:", RUN_DIR / "args.yaml")

    print("Pretrained hash:", hash_path)

    print("\nIMPORTANT:")

    print("Original M1 model remains unchanged.")

    print("Do not evaluate the test set yet.")

    print(
        "M2 and M3 will be compared using "
        "the same group-disjoint validation dataset."
    )

    print("\nM2 TRAINING COMPLETE")


# ==========================================
# WINDOWS MULTIPROCESSING ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
