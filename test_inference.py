from src.inference_utils import PotholeDetector
import cv2
import os
import glob

# Initialize with your best trained model
MODEL_PATH = "models/yolo11_pothole_v14/weights/best.pt"
TEST_IMAGES_DIR = "data/pothole_dataset/Pothole-ATIKUR-RAHMAN-CHITHOLIAN-1/test/images"

def test():
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        return

    # Pick the first image from the test set
    test_images = glob.glob(os.path.join(TEST_IMAGES_DIR, "*.jpg"))
    if not test_images:
        print("❌ Error: No test images found.")
        return

    image_path = test_images[0]  # Pick the first one
    print(f"🧪 Testing on image: {image_path}")

    # 2. RUN INFERENCE
    detector = PotholeDetector(model_path=MODEL_PATH)
    frame, boxes = detector.predict_image(image_path)

    # 3. REPORT
    print(f"✅ Success! Detected {len(boxes)} potholes.")
    print("Test passed.")


if __name__ == "__main__":
    test()