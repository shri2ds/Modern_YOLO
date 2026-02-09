# 🛣️ Modern Pothole Detection (YOLOv11)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![YOLO](https://img.shields.io/badge/YOLO-v11-green)
![Pytorch](https://img.shields.io/badge/PyTorch-MPS%20Supported-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A high-performance, real-time Pothole Detection system built using **Ultralytics YOLOv11**. This project leverages modern Computer Vision techniques including Anchor-Free detection, Mosaic Augmentation, and C3k2 backbones to achieve high accuracy on road damage datasets.

**Key Feature:** Optimized for **Apple Silicon (M1/M2/M3)** training using Metal Performance Shaders (MPS).

## 📂 Directory Structure

```text
modern-pothole-detection/
│
├── data/                   # Data management
│   ├── download_data.py    # Automated script to fetch dataset from Roboflow
│   └── pothole_dataset/    # (Generated) The actual image data
│
├── models/                 # Model artifacts
│   ├── yolo11n.pt          # Base weights
│   └── yolo**/             # Training logs & best weights
│
├── notebooks/              # Analysis & Experiments
│   ├── 01_EDA.ipynb        # Exploratory Data Analysis
│   └── 02_Error_Analysis.ipynb # Post-training metrics
│
├── src/                    # Source code
│   └── inference_utils.py  # Production inference logic
│   └── export_model.py     # Convert model to onnx format
│   └── inference.py        # A script to run the model on a single video or image.
│   └── plots.py            # Custom code to draw bounding boxes
│
├── train.py                # Main training entry point
├── requirements.txt        # Dependencies
└── README.md               # You are here

```

## 🚀 Getting Started
### 1. Installation
Clone the repository and install dependencies.

``` bash
git clone [https://github.com/YOUR_USERNAME/modern-pothole-detection.git](https://github.com/YOUR_USERNAME/modern-pothole-detection.git)
cd modern-pothole-detection
pip install -r requirements.txt
```

### 2. Data Setup
We use the **Atikur Rahman Chitholian Pothole Dataset** (~665 images) hosted on Roboflow.

1.  **Get your API Key:** Sign up/Log in to [Roboflow](https://roboflow.com) and retrieve your API Key from your Workspace Settings.
2.  **Configure Script:** Open `data/download_data.py` and paste your key into the `API_KEY` variable:
    ```python
    # data/download_data.py
    API_KEY = "xyZ..." # Replace with your actual key
    ```
3.  **Run Ingestion:**
    ```bash
    python data/download_data.py
    python fix_paths.py
    ```

### 3. Training 
Start the training pipeline. The script automatically detects if you are on Apple Silicon (Mac) and enables MPS acceleration.
```bash
python train.py
```
Epochs: 50
Image Size: 640x640
Batch Size: 16
Device: MPS (Mac) / CUDA (NVIDIA) / CPU (Fallback)

## 🕵️‍♂️ Usage & Inference

### A. Quick Sanity Check
Run this to verify the model is working on a random test image immediately after training.

```bash
python test_inference.py
```

### B. Run on a Specific Image (CLI)
Use the command-line tool to detect potholes in any image.

```bash
# Syntax: python src/inference.py --model [PATH_TO_WEIGHTS] --source [IMAGE_PATH]
python src/inference.py --model models/yolo11_pothole_v14/weights/best.pt --source data/pothole_dataset/Pothole-ATIKUR-RAHMAN-CHITHOLIAN-1/test/images/img-10.jpg
```

* **Result**: Saves an annotated image (e.g., output_img-10.jpg) to the root directory.

### C. Analysis Notebooks
* **notebooks/01_EDA.ipynb**: Run this before training to check class balance and image quality.
* **notebooks/02_Error_Analysis.ipynb**: Run this after training to visualize Loss Curves, Precision-Recall curves, and Confusion Matrices.

### D. Export to ONNX
To generate a model ready for deployment (e.g., C++, Triton, Mobile):

```bash
python src/export_model.py
```

## 📊 Performance & Results

| Model | Image Size | Precision | Recall | mAP@50 | Speed (MPS/CPU) |
| :--- | :--- |:----------|:-------|:-------|:----------------|
| **YOLOv11-Nano** | 640 | 0.763     | 0.693  | 0.77   | ~50ms           |


## 📉 Training Metrics

**Loss Curves & mAP:**
![Loss Curves](models/yolo11_pothole_v14/results.png)

**Confusion Matrix:**
*(Shows where the model might be confusing potholes with background)*
![Confusion Matrix](models/yolo11_pothole_v14/confusion_matrix.png)

## 🧠 Architecture Highlights
* **Backbone:** Uses **C3k2** (CSP with customizable kernel sizes) for efficient feature extraction.
* **Head:** Anchor-free detection head reduces hyperparameter tuning requirements for irregular pothole shapes.
* **Loss Function:** Uses **CIoU** (Complete Intersection over Union) and **DFL** (Distribution Focal Loss) for precise bounding box regression.

### 🛠️ Tech Stack
* **Framework:** PyTorch, Ultralytics YOLO
* **Data Ops:** Roboflow
* **Visualization:** Matplotlib, OpenCV, Pandas
* **Hardware:** Apple M3 Pro (MPS)



