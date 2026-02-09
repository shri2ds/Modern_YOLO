from ultralytics import YOLO

# Load the best model you just trained
model = YOLO('models/yolo11_pothole_v14/weights/best.pt')

# Run the export again
success = model.export(format='onnx')
print(f"Export successful: {success}")