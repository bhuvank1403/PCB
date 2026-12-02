
from ultralytics import YOLO

# Load our trained YOLO11n model
model = YOLO(
    r"C:\PCB\runs\pcb_yolo11n_img960\weights\best.pt"
)

# Access the underlying PyTorch model
network = model.model

print("\n========== YOLO11n MODEL SUMMARY ==========\n")

# Display model information
network.info()

print("\n========== LAYER-WISE ARCHITECTURE ==========\n")

# Print individual layers
for i, layer in enumerate(network.model):

    print(f"\nLayer {i}")
    print("Module:", layer.__class__.__name__)

    # Print layer configuration
    print(layer)

    # Count parameters
    parameters = sum(
        p.numel() for p in layer.parameters()
    )

    print("Parameters:", parameters)

print("\n========== MODEL DETAILS ==========")

print("Number of layers:", len(network.model))

print("Number of classes:", model.names)

print("\n========== INSPECTION COMPLETE ==========")
