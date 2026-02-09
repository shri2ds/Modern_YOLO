from roboflow import Roboflow
import os

# REPLACE with your actual details from the Roboflow "Download" tab
API_KEY = "7epJutd1mdzFczq8nrMt"
WORKSPACE = "computer-vision-z8xoc"  # e.g., "pothole-project"
PROJECT = "pothole-atikur-rahman-chitholian"  # e.g., "pothole-detection-v1"
VERSION = 1  # usually 1 or 2


def download_dataset():
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)

    # Download dataset in YOLOv8 format (compatible with v11)
    # This creates a folder named after the project inside 'data/'
    dataset = project.version(VERSION).download("yolov8")

    print(f"\n✅ Dataset downloaded to: {dataset.location}")
    print("Update your train.py 'data' path to point to the data.yaml file inside this folder.")


if __name__ == "__main__":
    # Ensure we are in the project root or data directory
    if not os.path.exists("pothole_dataset"):
        os.makedirs("pothole_dataset", exist_ok=True)

    # Change directory to keep things organized
    os.chdir("pothole_dataset")
    download_dataset()