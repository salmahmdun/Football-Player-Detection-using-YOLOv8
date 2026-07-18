# ⚽ Football Player Detection using YOLOv8

---

<p align="center">
  <b>Multi-Class Football Object Detection using YOLOv8</b>
</p>

<p align="center">
  <img src="Assets/results.png" width="750">
</p>

---

✒️ **Author:** Salma Hamdun | 📅 **Date:** 30/06/2026 | 🔖 **Version:** 1.0

---

## 📑 Table of Contents

- [🎥 Demo](#-demo)
- [📌 Project Overview](#1-project-overview)
- [🎯 Project Objectives](#2-project-objectives)
- [📋 Prerequisites](#3-prerequisites)
- [📚 Libraries and Technologies](#4-libraries-and-technologies)
- [⚽ Dataset](#5-dataset)
- [🚀 Computer Vision Workflow](#6-computer-vision-workflow)
- [🏗️ System Architecture](#7-system-architecture)
- [📂 Project Structure](#8-project-structure)
- [🧠 Model Information](#9-model-information)
- [🎯 Object Detection Pipeline](#10-object-detection-pipeline)
- [🔍 Inference](#11-inference)
- [📊 Evaluation](#12-evaluation)
- [📈 Model Performance and Results](#13-model-performance-and-results)
- [⚙️ Environment Setup](#14-environment-setup)
- [▶️ Usage](#15-usage)
- [📦 Requirements](#16-requirements)
- [🧠 Computer Vision Concepts Applied](#17-computer-vision-concepts-applied)
- [✅ Expected Final Result](#18-expected-final-results)
- [🔮 Future Improvements](#19-future-improvements)
- [📌 Final Notes](#20-final-notes)

---

# 🎥 Demo

This project uses a fine-tuned YOLOv8 object detection model to detect football-related objects from images and videos.

The model detects five classes:

- ⚽ Ball
- 👤 Player
- 🧤 Goalkeeper
- 🧑‍🏫 Coach
- 🏁 Referee

---

## 🖼️ Image Detection Results

<p align="center">
  <img src="Assets/random_test1.png" width="32%">
  <img src="Assets/random_test2.png" width="32%">
  <img src="Assets/random_test3.png" width="32%">
</p>

<p align="center">
  <img src="Assets/random_test4.png" width="32%">
  <img src="Assets/random_test5.png" width="32%">
</p>

---

## 🎬 Video Inference

The trained model was also tested on football videos to perform frame-by-frame object detection.

### Video 1

<p align="center">
  <video src="Assets/istockphoto-1426217303-640_adpp_is.mp4" width="700" controls></video>
</p>

### Video 2

<p align="center">
  <video src="Assets/istockphoto-1858962759-640_adpp_is.mp4" width="700" controls></video>
</p>

> **Note:** GitHub README pages may not render HTML video players consistently. If the videos do not play directly, they can be opened from the repository's `Assets/` folder.

---

## 📊 Training Results

<p align="center">
  <img src="Assets/results.png" width="750">
</p>

---

## 🔥 Confusion Matrix

<p align="center">
  <img src="Assets/confusion_matrix.png" width="650">
</p>

---

## 🔍 Validation Predictions

<p align="center">
  <img src="Assets/val_batch0_pred.jpg" width="750">
</p>

---

# 1. 📌 Project Overview

Football is a challenging Computer Vision environment due to:

- Multiple objects appearing simultaneously
- Small objects such as the football
- Different camera angles
- Player occlusion
- Similar visual appearances between players and goalkeepers
- Fast movement and changing scenes

This project implements an end-to-end multi-class object detection system using YOLOv8.

The model was fine-tuned to detect football-related entities from images and videos.

The project covers a complete Computer Vision workflow:

```text
Dataset Preparation
        ↓
Model Training
        ↓
Validation
        ↓
Evaluation
        ↓
Image Inference
        ↓
Video Inference

```

---

## 📌 Project Goals

- Learn object detection workflows.
- Learn sports analytics pipelines.
- Fine-tune YOLOv8.
- Implement multi-class object detection.
- Build a tracking-ready system.
- Understand football computer vision.
- Build an end-to-end AI project.

---

## 🎓 What You'll Learn

- Computer Vision
- Object Detection
- Sports Analytics
- YOLO Architecture
- Dataset Preparation
- Transfer Learning
- Model Evaluation
- Practical AI Engineering

---

# 2. 🎯 Project Objectives

The main objectives of this project are:

- Build a multi-class football object detection system.
- Fine-tune a pre-trained YOLOv8 model on a custom dataset.
- Work with YOLO-format annotated datasets.
- Implement a modular Python-based Computer Vision project.
- Evaluate object detection performance using standard metrics.
- Run inference on unseen images and videos.
- Understand the complete object detection lifecycle from training to deployment-ready inference.

# 3. 📋 Prerequisites

Basic knowledge of the following concepts is recommended:

- Python
- NumPy
- Pandas
- Deep Learning fundamentals
- Computer Vision fundamentals
- Object Detection concepts
- PyTorch basics
- YOLO architecture

Recommended tools:

- Python 3.10+
- VS Code
- Git
- Google Colab or CUDA-enabled GPU for training

---

# 4. 📚 Libraries and Technologies

```txt
ultralytics
torch
opencv-python
numpy
pandas
matplotlib
pillow
scikit-learn
jupyter
Roboflow
```

Main Technologies :
| Technology | Purpose |
| ----------- | ---------------------------------- |
| Python | Core programming language |
| PyTorch | Deep Learning framework |
| Ultralytics | YOLOv8 implementation |
| YOLOv8 | Object Detection model |
| Roboflow | Dataset preparation and annotation |
| OpenCV | Image and video processing |
| NumPy | Numerical computation |
| Pandas | Data analysis |
| Matplotlib | Visualization |

---

# 5. ⚽ Dataset

The dataset was prepared and exported using:

```text
Roboflow
```

Detection Classes:

The model detects 5 classes :
| Class ID | Class |
| -------: | ---------- |
| 0 | Ball |
| 1 | Coach |
| 2 | Goalkeeper |
| 3 | Player |
| 4 | Referee |

Dataset structure:

```text
data/
│
dataset/
├── train/
|   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   └── labels/
├── data.yaml
|
├── raw/
|     └── data/raw/football_detection.v1i.yolov8.zip
|
└── videos (For inference)
```

The dataset uses the YOLO annotation format.

Each annotation contains:

```
class_id
x_center
y_center
width
height
```

## The bounding box coordinates are normalized between 0 and 1.

# 6. 🚀 Computer Vision Workflow

```text
Dataset
   ↓
Dataset Preparation
   ↓
YOLO Annotation Format
   ↓
Transfer Learning
   ↓
YOLOv8 Training
   ↓
Validation
   ↓
Evaluation
   ↓
Image / Video Inference
```

## Workflow Steps

### 1. Dataset Preparation

The dataset was organized into training and validation subsets using the YOLO format.

### 2. Model Initialization

A pre-trained YOLOv8s model was used as the base model.

### 3. Transfer Learning

The pre-trained model was fine-tuned on the custom football detection dataset.

### 4. Model Training

The model was trained using:

```
Epochs: 25
Image Size: 640 × 640
Workers: 8
```

### 5. Validation

The trained model was evaluated using:

- Precision
- Recall
- mAP@50
- mAP@50–95

### 6. Inference

The trained model was used to perform object detection on:

- Individual images
- Image datasets
- Football videos

---

# 7. 🏗️ System Architecture

```text
                ┌─────────────────────┐
                │   Image / Video     │
                │       Input         │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │   YOLOv8 Model      │
                │    best.pt          │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Feature Extraction  │
                │   + Detection Head  │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Bounding Boxes      │
                │ Class Predictions   │
                │ Confidence Scores   │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Annotated Image or  │
                │ Video Output        │
                └─────────────────────┘
```

---

# 8. 📂 Project Structure

```text
football-player-detection/
│
├──Assets/
|      ├── results.png
|      ├── confusion_matrix.png
|      ├── val_batch0_pred.jpg
|      ├── random_test1.png
|      ├── random_test2.png
|      ├── random_test3.png
|      ├── random_test4.png
|      ├── random_test5.png
|      ├── istockphoto-1426217303-640_adpp_is.mp4
|      └── istockphoto-1858962759-640_adpp_is.mp4
│
├── data/
│   ├── dataset/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   │
│   │   ├── valid/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   │
│   │   ├── test/
│   │   │   └── images/
│   │   │
│   │   └── data.yaml
│   │
|   |──raw
|   |
│   └── videos/
│
├── models/
│   └── best.pt
│   ├── last.pt
│
├── outputs/
│   ├── train/
│   ├── predictions/
│   └── metrics/
│
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── validate.py
│   ├── evaluate.py
│   └── config.py
│
|
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 9. 🧠 Model Information

## Base Model

```text
YOLOv8s
```

## Framework

```text
Ultralytics YOLOv8
```

## Task

```
Multi-Class Object Detection
```

## Hardware

```text
Tesla T4 GPU
CUDA
```

## Training Configuration

```text
Epochs: 25
Image Size: 640
Workers: 8
```

## Model Classes

```
Ball
Coach
Goalkeeper
Player
Referee
```

## Model Architecture

YOLOv8 consists of:

```
Input Image
      ↓
Backbone
      ↓
Feature Extraction
      ↓
Neck
      ↓
Feature Fusion
      ↓
Detection Head
      ↓
Bounding Boxes
      ↓
Class Predictions
```

The model performs:

- Feature extraction
- Object localization
- Class prediction
- Confidence estimation

---

# 10. 🎯 Object Detection Pipeline

The detection pipeline performs multi-class object detection :

- Player Detection
- Goalkeeper Detection
- Referee Detection
- Coach Detection
- Ball Detection

Pipeline:

```text
Input Image / Video
        ↓
Image Preprocessing
        ↓
YOLOv8 Backbone
        ↓
Feature Extraction
        ↓
Detection Head
        ↓
Bounding Boxes
        ↓
Class Prediction
        ↓
Confidence Filtering
        ↓
Annotated Output
```

The model returns:

- Bounding box coordinates
- Detected object class
- Confidence score

Example:

```
Detection:
    Class: Player
    Confidence: 0.94
    Bounding Box: [x1, y1, x2, y2]
```

---

# 11. 🔍 Inference

Inference is performed using the trained:

```
models/best.pt
```

The inference logic is implemented in:

```
src/predict.py
```

The prediction pipeline supports:

- Image inference
- Video inference
- Test dataset inference
- Random validation image inference

### Image inference

```
python -m src.predict \
    --source path/to/image.jpg
```

Example :

```
python -m src.predict \
    --source data/inference/images/football.jpg
```

### Video Inference

```
python -m src.predict \
    --source path/to/video.mp4
```

Example:

```
python -m src.predict \
    --source data/videos/match.mp4
```

### Custom Confidence Threshold

```
python -m src.predict \
    --source data/videos/match.mp4 \
    --conf 0.15
```

The confidence threshold controls the minimum confidence required for a detection to be displayed.

### Inference Output

The annotated prediction results are saved inside:

```
outputs/inference/
```

The output contains:

- Detected bounding boxes
- Class labels
- Confidence scores

---

# 12. 📊 Evaluation

The trained model is evaluated using the validation dataset.

The evaluation logic is implemented in:

```
src/validate.py
```

The model is evaluated using standard object detection metrics.

### Precision

Precision measures how many of the model's predicted detections are correct.

```
Precision =
True Positives /
(True Positives + False Positives)
```

### Recall

Recall measures how many of the actual objects were successfully detected.

```
Recall =
True Positives /
(True Positives + False Negatives)
```

### mAP@50

Mean Average Precision calculated using an IoU threshold of 0.50.

### mAP@50–95

Mean Average Precision averaged across IoU thresholds from:

```
0.50 → 0.95
```

This provides a stricter evaluation of localization quality.

---

# 13. 📈 Model Performance and Results

The trained YOLOv8 model achieved the following validation results:

```
| Metric    |      Score |
| --------- | ---------: |
| Precision | **91.60%** |
| Recall    | **85.61%** |
| mAP@50    | **91.50%** |
| mAP@50–95 | **70.90%** |
```

### Per-Class Performance

```
| Class      | Precision | Recall | mAP@50 | mAP@50–95 |
| ---------- | --------: | -----: | -----: | --------: |
| Ball       |     94.8% |  55.4% |  73.1% |     37.2% |
| Coach      |     80.7% |  91.6% |  92.9% |     75.7% |
| Goalkeeper |     90.7% |  87.3% |  93.5% |     75.0% |
| Player     |     97.2% |  97.8% |  99.2% |     85.0% |
| Referee    |     95.3% |  95.0% |  98.2% |     80.2% |
```

The model achieved its strongest performance on players and referees.

The football class was more challenging due to:

- Small object size
- Fast movement
- Motion blur
- Occlusion
- Complex backgrounds

### Training Results

<p align="center"> <img src="Assets/results.png" width="750"> </p>

### Confusion Matrix

<p align="center"> <img src="Assets/confusion_matrix.png" width="650"> </p>

### Validation Predictions

## <p align="center"> <img src="Assets/val_batch0_pred.jpg" width="750"> </p>

# 15. ⚙️ Environment Setup

### Clone the Repository

```
git clone "https://github.com/salmahmdun/Football-Player-Detection-using-YOLOv8"
cd football-player-detection
```

### Create a Virtual Environment

```python -m venv venv

```

### Activate the Environment

#### Windows

```
venv\Scripts\activate
```

#### Git Bash

```
source venv/Scripts/activate
```

#### Linux / macOS

```
source venv/bin/activate
```

### Install Dependencies

```pip install -r requirements.txt

```

---

# 15. ▶️ Usage

## Train the Model

```
python -m src.train
```

## Validate the Model

```
python -m src.validate
```

## Run Visual Evaluation

```
python -m src.evaluate
```

## Run Image or Video Inference

```
python -m src.predict \
    --source path/to/image_or_video
```

---

# 16. 📦 Requirements

The main dependencies include:

```
ultralytics
torch
opencv-python
numpy
pandas
matplotlib
pillow
scikit-learn
```

Install all dependencies using:

```
pip install -r requirements.txt
```

## Hardware

### Training

Recommended:

```
NVIDIA GPU
12GB+ VRAM recommended
```

The model was trained using a GPU environment.

### Inference

Inference can run on:

- CPU
- GPU

GPU inference is recommended for faster video processing.

---

# 17. 🧠 Computer Vision Concepts Applied

```
| Concept                       | Applied In                      |
| ----------------------------- | ------------------------------- |
| Convolutional Neural Networks | Visual Feature Extraction       |
| Object Detection              | YOLOv8                          |
| Transfer Learning             | Fine-Tuning a Pre-Trained Model |
| Bounding Boxes                | Object Localization             |
| IoU                           | Detection Evaluation            |
| Non-Maximum Suppression       | Duplicate Detection Filtering   |
| Confidence Scores             | Prediction Filtering            |
| Multi-Class Detection         | Football Entity Classification  |
| Image Inference               | Object Prediction               |
| Video Inference               | Frame-by-Frame Detection        |
```

---

# 18. ✅ Expected Final Result

A football analytics AI system capable of:

- Detecting football players
- Detecting goalkeepers
- Detecting referees
- Detecting coaches
- Detecting footballs
- Running real-time inference
- Supporting multi-object tracking
- Supporting sports analytics workflows

---

# 19. 🔮 Future Improvements

Potential future improvements include:

- Multi-object tracking using ByteTrack or DeepSORT
- Player re-identification
- Team classification based on jersey appearance
- Ball possession analysis
- Player trajectory analysis
- Heatmap generation
- Tactical analysis
- Event detection
- Real-time camera inference
- Real-time deployment

---

# 20. 📌 Final Notes

This project demonstrates a complete Computer Vision workflow:

```
Dataset
    ↓
Dataset Preparation
    ↓
Transfer Learning
    ↓
YOLOv8 Training
    ↓
Validation
    ↓
Evaluation
    ↓
Image Inference
    ↓
Video Inference
```

The project focuses on:

- Computer Vision
- Object Detection
- YOLOv8 Fine-Tuning
- Transfer Learning
- Multi-Class Detection
- Model Evaluation
- Image Inference
- Video Inference
- Practical AI Engineering

The codebase is organized as a modular Python project, separating:

```
Configuration
    ↓
Training
    ↓
Validation
    ↓
Evaluation
    ↓
Inference
```

This structure makes the project easier to maintain, reuse, and extend for future football analytics applications.
