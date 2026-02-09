import cv2
import numpy as np
from ultralytics import YOLO


class PotholeDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def predict_image(self, image_path, conf_threshold=0.25):
        """
        Runs inference on a single image and returns annotated frame + raw data.
        """
        # Run inference
        results = self.model(image_path, conf=conf_threshold)
        result = results[0]  # Get first image result

        # Plot predictions on the image (returns BGR numpy array)
        annotated_frame = result.plot()

        # Extract raw box data (useful for API response later)
        # Format: [x_center, y_center, width, height, conf, class_id]
        boxes = result.boxes.data.cpu().numpy().tolist()

        return annotated_frame, boxes

    def count_potholes(self, boxes):
        return len(boxes)