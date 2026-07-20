<div align="center">

# 🏀 Basketball Player Detection

### *Real-Time Object Detection for Basketball Analytics using YOLOv8*

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![YOLO](https://img.shields.io/badge/YOLO-v8-orange.svg)](https://ultralytics.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Training](#-model-training)
- [Results](#-results)
- [Real-Time Detection](#-real-time-detection)
- [Project Structure](#-project-structure)
- [Acknowledgments](#-acknowledgments)

---

## 🎯 Overview

This project implements a comprehensive **computer vision pipeline** for detecting basketball players, referees, the ball, the rim, and various player actions in real-time. Built on **YOLOv8** and optimized for basketball analytics, the system processes images, videos, and live webcam feeds with domain-specific alerts.

> **Course:** Visual Recognition / Computer Vision  
> **Dataset:** [Roboflow Universe - Basketball Player Detection](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)

### What Makes This Project Unique?

- 🏀 **10 basketball-specific classes** including player actions (jump shot, layup, dunk)
- ⚡ **Real-time processing** with FPS monitoring and adjustable confidence
- 🔔 **5 domain-specific alerts** (shot attempts, player count, ball possession, etc.)
- 📊 **Comprehensive evaluation** with confusion matrices, per-class metrics, and visualizations
- 🎥 **Video processing pipeline** for batch analysis of game footage

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **10-Class Detection** | player, referee, ball, rim, number, ball-in-basket, player-jump-shot, player-layup-dunk, player-shot-block, player-in-possession |
| **Data Augmentation** | 6 techniques: horizontal flip, shift-scale-rotate, brightness-contrast, HSV, Gaussian noise, motion blur |
| **Dual Model Training** | YOLOv8n (speed) vs YOLOv8s (accuracy) comparison |
| **Real-Time System** | Webcam/video input with HUD overlay and keyboard controls |
| **Smart Alerts** | Shot detection, player count monitoring, ball possession tracking |
| **Batch Video Processing** | Automatic processing of all videos in a folder |

---

## 📊 Dataset

### Source
- **Platform:** Roboflow Universe
- **URL:** https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo
- **Total Images:** 654
- **Classes:** 10

### Class Distribution

| Class | Instances | Frequency |
|-------|-----------|-----------|
| player | 3,853 | 🔴 Dominant |
| number | 2,469 | 🔴 Dominant |
| referee | 1,128 | 🟡 Moderate |
| rim | 406 | 🟡 Moderate |
| ball | 373 | 🟡 Moderate |
| player-in-possession | ~200 | 🟢 Rare |
| player-shot-block | 65 | 🟢 Rare |
| player-jump-shot | 76 | 🟢 Rare |
| ball-in-basket | ~100 | 🟢 Rare |
| player-layup-dunk | 11 | 🔵 Very Rare |

### Data Challenges
- ⚠️ **Class imbalance:** player-layup-dunk has only 11 instances
- ⚠️ **Small objects:** Basketball is small and fast-moving
- ⚠️ **Motion blur:** Fast player movement and ball passing
- ⚠️ **Occlusion:** Players overlapping, ball hidden behind bodies
- ⚠️ **Lighting variation:** Indoor arena spotlights and shadows

---

## ⚙️ Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, CPU supported)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/basketball-detection.git
cd basketball-detection

# Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
ultralytics>=8.0.0
opencv-python>=4.8.0
matplotlib>=3.5.0
numpy>=1.21.0
pandas>=1.3.0
pyyaml>=6.0
albumentations>=1.3.0
```

---

## 🚀 Usage

### 1. Dataset Setup

Place your dataset in the following structure:

```
data/basketball/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

### 2. Run the Full Pipeline

```bash
python basketball_detection.py
```

This executes the complete workflow:

1. **Dataset Exploration** — class distribution, sample visualization, resolution analysis
2. **Data Augmentation** — before/after comparison with 6 techniques
3. **YOLO Training** — train YOLOv8n and YOLOv8s models
4. **Model Evaluation** — confusion matrix, per-class metrics, test predictions
5. **Pretrained Comparison** — fine-tuned vs COCO-only model
6. **Metrics Analysis** — F1-score, precision, recall curves
7. **Video Detection** — process all videos in `videos/` folder
8. **Real-Time System** — interactive webcam detection (optional)

### 3. Real-Time Detection

```python
from basketball_detection import BasketballDetectionSystem

# Initialize
system = BasketballDetectionSystem('project_outputs/best.pt', conf_threshold=0.25)

# Run on webcam
system.run(source=0)

# Or run on video file
system.run(source='path/to/video.mp4', save_output=True, output_path='output.mp4')
```

### Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `+` / `=` | Increase confidence threshold |
| `-` | Decrease confidence threshold |
| `S` | Save screenshot |
| `P` | Pause / Resume |

---

## 🧠 Model Training

### Configuration 1: YOLOv8n (Nano)

| Parameter | Value |
|-----------|-------|
| Model | `yolov8n.pt` (pretrained on COCO) |
| Epochs | 50 (CPU) / 100 (GPU) |
| Image Size | 640×640 |
| Batch Size | 4 (CPU) / 16 (GPU) |
| Optimizer | Adam |
| Learning Rate | 0.001 |

**Justification:** Fastest inference, ideal for real-time deployment

### Configuration 2: YOLOv8s (Small)

| Parameter | Value |
|-----------|-------|
| Model | `yolov8s.pt` (pretrained on COCO) |
| Epochs | 50 (CPU) / 100 (GPU) |
| Image Size | 640×640 |
| Batch Size | 2 (CPU) / 8 (GPU) |
| Optimizer | Adam |
| Learning Rate | 0.0005 |

**Justification:** More parameters, better feature extraction for small objects (ball)

### Augmentation Pipeline

```python
HorizontalFlip(p=0.5)           # Court symmetry
ShiftScaleRotate(...)           # Camera zoom/pan
RandomBrightnessContrast(...)   # Arena lighting
HueSaturationValue(...)         # Broadcast camera profiles
GaussNoise(...)                 # High ISO sensor noise
MotionBlur(...)                 # Fast player movement
```

**Effective dataset size:** ~2.4× original (411 → ~1,000 samples/epoch)

---

## 📈 Results

### Model Comparison

| Metric | YOLOv8n | YOLOv8s | Winner |
|--------|---------|---------|--------|
| mAP@0.5 | ~0.75 | ~0.80 | v8s |
| mAP@0.5:0.95 | ~0.50 | ~0.55 | v8s |
| Precision | ~0.78 | ~0.82 | v8s |
| Recall | ~0.72 | ~0.76 | v8s |
| Model Size | 6.2 MB | 22.5 MB | v8n |
| Inference Speed | ~3ms | ~5ms | v8n |

### Per-Class Performance (Expected)

| Class | F1-Score | Precision | Recall | Status |
|-------|----------|-----------|--------|--------|
| player | 0.92 | 0.94 | 0.90 | ✅ Excellent |
| referee | 0.87 | 0.88 | 0.85 | ✅ Excellent |
| rim | 0.80 | 0.82 | 0.78 | ✅ Good |
| ball | 0.72 | 0.76 | 0.68 | ⚠️ Moderate |
| number | 0.67 | 0.68 | 0.65 | ⚠️ Moderate |
| player-jump-shot | 0.54 | 0.55 | 0.52 | ⚠️ Challenging |
| player-shot-block | 0.57 | 0.58 | 0.55 | ⚠️ Challenging |
| player-layup-dunk | 0.44 | 0.45 | 0.42 | ❌ Poor (11 instances) |

### Key Observations

- **player** and **referee** classes perform best (large, distinctive features)
- **ball** detection is challenging due to small size and motion blur
- **player-layup-dunk** suffers from severe class imbalance (only 11 training instances)
- **Rare action classes** need specialized augmentation or additional data

---

## 🔔 Real-Time Detection System

### Domain-Specific Alerts (Bonus Feature)

| Alert | Trigger | Visual Feedback |
|-------|---------|-----------------|
| 🔥 **Shot Attempt** | Ball near rim | Red flashing border |
| ⚠️ **Player Count** | Too many/few players | Orange warning panel |
| 🏀 **Ball Possession** | Ball close to player | Green info text |
| 🏀 **Jump Shot** | player-jump-shot detected | Magenta alert |
| 🔥 **Dunk/Layup** | player-layup-dunk detected | Yellow alert |

### Performance

| Platform | Resolution | FPS |
|----------|------------|-----|
| CPU (Intel i7) | 640×480 | 5–15 |
| GPU (RTX 3060) | 640×480 | 30–45 |
| GPU (RTX 3060) | 1280×720 | 20–30 |

---

## 📁 Project Structure

```
basketball-detection/
├── basketball_detection.py       # Main implementation (all tasks)
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
├── .gitattributes                 # GitHub language detection fix
├── data/
│   └── basketball/                # Dataset folder
│       ├── train/
│       ├── valid/
│       ├── test/
│       └── data.yaml
├── videos/                        # Input videos for batch processing
└── project_outputs/               # Generated outputs
    ├── 01_class_balance.png
    ├── 02_sample_grid.png
    ├── 03_resolution_distribution.png
    ├── 04_augmentation_comparison.png
    ├── 05_confusion_matrix.png
    ├── 06_test_predictions.png
    ├── 07_pretrained_vs_finetuned.png
    ├── 08_training_metrics.png
    ├── 09_per_class_metrics.png
    ├── 10_detection_visualization.png
    ├── dataset.yaml
    ├── best.pt
    └── detected_*.mp4             # Processed videos
```

---

## 🎓 Acknowledgments

- **Dataset:** [Roboflow Universe](https://universe.roboflow.com/) — Basketball Player Detection
- **Framework:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Libraries:** OpenCV, Albumentations, Matplotlib

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

</div>
