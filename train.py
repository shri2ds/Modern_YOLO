from ultralytics import YOLO
import os

def main():
    # 1. Initialize the Model (YOLOv11 Nano for speed, or 'yolo11s.pt' for better accuracy)
    # We start with 'n' (nano) to test the pipeline.
    model = YOLO('models/yolo11n.pt')

    # 2. Dataset Setup
    dataset_yaml = 'data/pothole_dataset/Pothole-ATIKUR-RAHMAN-CHITHOLIAN-1/data.yaml'

    print(f"Starting training on {dataset_yaml}...")

    # 3. Train the Model
    # epochs=50: Enough to converge for potholes
    # imgsz=640: Standard YOLO resolution
    # plots=True: Generates confusion matrices and loss curves automatically
    results = model.train(
        data=dataset_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        name='yolo11_pothole_v1',
        project='models',
        device='mps',  # Use 0 for GPU, 'cpu' for CPU
        patience=10  # Early stopping if no improvement for 10 epochs
    )


if __name__ == '__main__':
    main()