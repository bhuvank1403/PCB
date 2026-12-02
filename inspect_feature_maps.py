
import torch
from ultralytics import YOLO

MODEL_PATH = r"C:\PCB\runs\pcb_yolo11n_img960\weights\best.pt"
INPUT_SIZE = 960

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading trained YOLO11n model...")
print("Device:", device)

yolo = YOLO(MODEL_PATH)
network = yolo.model.to(device)
network.eval()

target_layers = [16, 19, 22]
hooks = []

def capture_shape(layer_index):
    def hook(module, inputs, output):
        if isinstance(output, torch.Tensor):
            print(
                f"Layer {layer_index}: "
                f"Feature map shape = {tuple(output.shape)}"
            )
        else:
            print(
                f"Layer {layer_index}: "
                f"Output type = {type(output)}"
            )
    return hook

for index in target_layers:
    handle = network.model[index].register_forward_hook(
        capture_shape(index)
    )
    hooks.append(handle)

dummy_input = torch.zeros(
    1, 3, INPUT_SIZE, INPUT_SIZE,
    device=device
)

print("\nRunning forward pass...")

try:
    with torch.inference_mode():
        network(dummy_input)
finally:
    for handle in hooks:
        handle.remove()

print("\nFeature-map verification complete.")
