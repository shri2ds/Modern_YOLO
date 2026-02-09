# Model Architecture & Design Choices

## 1. Why YOLOv11?
We chose YOLOv11 (2024) over previous iterations (v1, v3, v5) for three specific architectural improvements that directly impact pothole detection:

### A. Anchor-Free Detection (The "Why")
* **Legacy (YOLOv1-v5):** Used predefined "Anchor Boxes" (fixed rectangles). If a pothole was smaller or flatter than the anchor, the model struggled to detect it.
* **Modern (YOLOv11):** Uses an **Anchor-Free** head. It predicts the center of the object and the distance to the four sides directly.
* **Benefit:** Potholes have irregular, non-standard shapes. Anchor-free heads adapt much better to these irregularities without needing manual "anchor tuning."

### B. C3k2 and C2f Modules (The Backbone)
* **Concept:** The backbone uses "Cross Stage Partial" (CSP) connections.
* **Benefit:** It splits the gradient flow, allowing the network to learn deeper features (texture of the road vs. texture of a hole) without the "vanishing gradient" problem. It is lighter and faster than the old ResNet blocks.

### C. SPPF (Spatial Pyramid Pooling - Fast)
* **Concept:** A layer at the end of the backbone that pools features at different scales (5x5, 9x9, 13x13).
* **Benefit:** This allows the model to detect **both** massive potholes that cover the whole lane and tiny potholes in the distance simultaneously.

## 2. Advanced Training Techniques

### A. Mosaic Augmentation
* **What it is:** During training, we don't just feed one image. We stitch **4 images together** into a single mosaic.
* **Why it matters:** This forces the model to learn context. It simulates "zoom out" behavior and helps the model detect smaller objects (small potholes) by effectively shrinking the other 3 images in the mosaic.

### B. CIoU (Complete Intersection over Union) Loss
* **Old Way (YOLOv1):** Used simple MSE (Mean Squared Error) for box coordinates.
* **Problem:** MSE doesn't care if the boxes overlap or not.
* **New Way (CIoU):** Considers three geometric factors:
    1.  **Overlap Area** (IoU)
    2.  **Central Point Distance** (How far off is the center?)
    3.  **Aspect Ratio** (Is the box the right shape?)
* **Result:** Much tighter bounding boxes around the pothole edges.

## 3. Performance Metrics
* **Target mAP@50:** >90%
* **Inference Speed:** ~4ms per image on T4 GPU (Real-time ready).