import argparse
import os
import cv2
from inference_utils import PotholeDetector

def run():
    parser = argparse.ArgumentParser(description="Run Pothole Detection Inference")
    parser.add_argument("--source", type=str, required=True, help="Path to image file")
    parser.add_argument("--model", type=str, required=True, help="Path to .pt model file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    # Initialize Detector
    detector = PotholeDetector(model_path=args.model)

    # Run Prediction
    print(f"Running inference on {args.source}...")
    annotated_frame, boxes = detector.predict_image(args.source, args.conf)

    # Print Results
    print(f"✅ Found {len(boxes)} potholes.")
    for box in boxes:
        # box format: [x1, y1, x2, y2, conf, class_id]
        conf = box[4]
        print(f"   - Pothole detected (Confidence: {conf:.2f})")

    # Save Output
    output_path = "output_" + os.path.basename(args.source)
    cv2.imwrite(output_path, annotated_frame)
    print(f"🖼️ Saved result to {output_path}")

if __name__ == "__main__":
    run()