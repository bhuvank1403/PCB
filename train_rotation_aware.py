
from pathlib import Path
import hashlib

import torch
from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(r"C:\PCB")

DATASET = (
    BASE / "pcb_group_disjoint_yolo/data.yaml"
)

PRETRAINED = BASE / "yolo11n.pt"

PROJECT = BASE / "runs"

BASELINE_DIR = (
    PROJECT / "pcb_M2_group_baseline_img960"
)

BASELINE_HASH = (
    BASELINE_DIR / "pretrained_sha256.txt"
)

RUN_NAME = "pcb_M3_rotation_aware_img960"

RUN_DIR = PROJECT / RUN_NAME

IMAGE_SIZE = 960
BATCH_SIZE = 4
EPOCHS = 50
SEED = 42

ROTATION_DEGREES = 12.0


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("=" * 70)
    print("M3 - ROTATION-AWARE YOLO11n TRAINING")
    print("=" * 70)

    # ======================================
    # VERIFY REQUIRED FILES
    # ======================================

    for path in [
        DATASET,
        PRETRAINED,
        BASELINE_HASH
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable."
        )

    if RUN_DIR.exists():

        raise FileExistsError(
            f"Training directory already exists: "
            f"{RUN_DIR}"
        )

    # ======================================
    # VERIFY PRETRAINED CHECKPOINT
    # ======================================

    current_hash = hashlib.sha256(
        PRETRAINED.read_bytes()
    ).hexdigest()

    baseline_hash = BASELINE_HASH.read_text(
        encoding="utf-8"
    ).strip()

    if current_hash != baseline_hash:

        raise RuntimeError(
            "Pretrained checkpoint differs from M2."
        )

    print("\nPRETRAINED CHECKPOINT VERIFICATION")

    print("M2 SHA-256:", baseline_hash)
    print("M3 SHA-256:", current_hash)

    print("Identical initialization: VERIFIED")

    # ======================================
    # GPU VERIFICATION
    # ======================================

    print("\nPyTorch:", torch.__version__)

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

    print("Pretrained model:", PRETRAINED)

    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Random seed:", SEED)

    print(
        "Rotation augmentation:",
        ROTATION_DEGREES
    )

    # ======================================
    # LOAD ORIGINAL PRETRAINED MODEL
    # ======================================

    model = YOLO(str(PRETRAINED))

    print("\nPretrained model loaded.")

    model.info()

    # ======================================
    # TRAIN M3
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

        # ==================================
        # GEOMETRIC AUGMENTATION
        #
        # Only degrees differs from M2
        # ==================================

        degrees=ROTATION_DEGREES,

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
    print("M3 ROTATION-AWARE TRAINING COMPLETE")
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

    hash_path = (
        RUN_DIR / "pretrained_sha256.txt"
    )

    hash_path.write_text(

        current_hash + "\n",

        encoding="utf-8"

    )

    # ======================================
    # VERIFY CONTROLLED TRAINING PARAMETERS
    # ======================================

    import yaml

    m2_args_path = BASELINE_DIR / "args.yaml"
    m3_args_path = RUN_DIR / "args.yaml"

    m2_args = yaml.safe_load(
        m2_args_path.read_text(
            encoding="utf-8"
        )
    )

    m3_args = yaml.safe_load(
        m3_args_path.read_text(
            encoding="utf-8"
        )
    )

    allowed_differences = {

        "degrees",
        "name",
        "save_dir"

    }

    unexpected = []

    all_keys = (
        set(m2_args) | set(m3_args)
    )

    print("\nTRAINING CONFIGURATION COMPARISON")

    for key in sorted(all_keys):

        a = m2_args.get(key)
        b = m3_args.get(key)

        if a != b:

            print(
                f"{key}: M2={a} | M3={b}"
            )

            if key not in allowed_differences:

                unexpected.append(key)

    if unexpected:

        print(
            "\nWARNING: Additional configuration "
            "differences detected:",
            unexpected
        )

    elif (
        float(m2_args["degrees"]) == 0.0

        and float(m3_args["degrees"]) == 12.0
    ):

        print(
            "\nCONTROLLED ROTATION ABLATION VERIFIED"
        )

    else:

        print(
            "\nWARNING: Unexpected rotation values."
        )

    # ======================================
    # FINAL OUTPUT
    # ======================================

    print("\nResults directory:", RUN_DIR)

    print(
        "Training metrics:",
        RUN_DIR / "results.csv"
    )

    print(
        "Training curves:",
        RUN_DIR / "results.png"
    )

    print(
        "Training configuration:",
        RUN_DIR / "args.yaml"
    )

    print("Pretrained hash:", hash_path)

    print("\nIMPORTANT:")

    print("M1 and M2 models remain unchanged.")

    print(
        "Do not evaluate the original test set yet."
    )

    print(
        "Next: Compare M2 and M3 on clean and "
        "distorted group-disjoint validation images."
    )

    print("\nM3 TRAINING COMPLETE")


# ==========================================
# WINDOWS MULTIPROCESSING ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
