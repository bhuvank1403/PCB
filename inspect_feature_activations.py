
import os
from pathlib import Path
import cv2
import torch
import numpy as np
from ultralytics import YOLO

MODEL_PATH = r"C:\PCB\runs\pcb_yolo11n_img960\weights\best.pt"
IMAGE_DIR = Path(r"C:\PCB\pcb_yolo\images\test")
OUTPUT_DIR = Path(r"C:\PCB\feature_visualizations")
INPUT_SIZE = 960

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading trained YOLO11n model...")
print("Device:", device)

yolo = YOLO(MODEL_PATH)
network = yolo.model.to(device)
network.eval()

# Select a PCB image
image_files = sorted([
    p for p in IMAGE_DIR.glob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
])

if not image_files:
    raise FileNotFoundError(f"No images found in {IMAGE_DIR}")

image_path = image_files[0]
print("Selected image:", image_path)

original = cv2.imread(str(image_path))

if original is None:
    raise ValueError("Could not read image.")

# Preserve aspect ratio using letterbox preprocessing
from ultralytics.data.augment import LetterBox

letterbox = LetterBox(
    new_shape=(INPUT_SIZE, INPUT_SIZE),
    auto=False
)

resized = letterbox(image=original)

rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

tensor = torch.from_numpy(rgb).permute(2, 0, 1)
tensor = tensor.unsqueeze(0).float() / 255.0
tensor = tensor.to(device)

# Capture feature activations
activations = {}
handles = []

target_layers = {
    16: "P3",
    19: "P4",
    22: "P5"
}

def capture_activation(name):
    def hook(module, inputs, output):
        if isinstance(output, torch.Tensor):
            activations[name] = output.detach().float().cpu()
    return hook

for layer_index, name in target_layers.items():
    handle = network.model[layer_index].register_forward_hook(
        capture_activation(name)
    )
    handles.append(handle)

print("\nRunning model on PCB image...")

try:
    with torch.inference_mode():
        network(tensor)
finally:
    for handle in handles:
        handle.remove()

cv2.imwrite(
    str(OUTPUT_DIR / "original_input.jpg"),
    resized
)

# Generate heatmaps
for name, feature_map in activations.items():

    print(f"{name} feature-map shape: {tuple(feature_map.shape)}")

    activation = feature_map[0].abs().mean(dim=0).numpy()

    activation = cv2.normalize(
        activation,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    activation = cv2.resize(
        activation,
        (INPUT_SIZE, INPUT_SIZE)
    )

    heatmap = cv2.applyColorMap(
        activation,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        resized,
        0.55,
        heatmap,
        0.45,
        0
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_heatmap.jpg"),
        heatmap
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_overlay.jpg"),
        overlay
    )

    print(f"{name} visualization saved.")

print("\nActivation visualization complete.")
print("Output folder:", OUTPUT_DIR)
