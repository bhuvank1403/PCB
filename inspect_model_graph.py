
from ultralytics import YOLO

model = YOLO(
    r"C:\PCB\runs\pcb_yolo11n_img960\weights\best.pt"
)

network = model.model

print("\n========== YOLO11n COMPUTATION GRAPH ==========\n")

for i, layer in enumerate(network.model):

    layer_type = layer.__class__.__name__

    # Identify the source layer(s)
    connections = getattr(layer, "f", "Not available")

    # Count trainable and non-trainable parameters
    params = sum(p.numel() for p in layer.parameters())

    print(
        f"Layer {i:02d} | "
        f"From: {str(connections):15} | "
        f"Module: {layer_type:12} | "
        f"Parameters: {params}"
    )

print("\n========== GRAPH EXTRACTION COMPLETE ==========")
