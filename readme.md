# ⚽ Football Player Detection using YOLOv8

---

✒️ **Author:** Salma Hamdun | **Date:** 30/6/2026 | **Version:** 1.0

---

## 📑 Table of Contents

- [🎥 Demo](#-demo)
- [📌 Project Overview & Introduction](#1-project-overview--introduction)
- [📋 Prerequisites](#2-prerequisites)
- [📚 Libraries](#3-libraries)
- [⚽ Dataset Structure](#4-dataset-structure)
- [🚀 Computer Vision Workflow](#5-computer-vision-workflow)
- [🏗️ System Architecture](#6-system-architecture)
- [📂 Project Structure](#7-project-structure)
- [🧠 Model Information](#8-model-information)
- [🎯 Object Detection Pipeline](#9-object-detection-pipeline)
- [🏃 Object Tracking Pipeline](#10-object-tracking-pipeline)
- [📊 Evaluation Pipeline](#11-evaluation-pipeline)
- [📈 Model Performance & Results](#12-model-performance--results)
- [⚙️ Environment Setup](#13-environment-setup)
- [📦 Requirements](#14-requirements)
- [🎯 Development Plan](#15-development-plan)
- [🧠 Computer Vision Concepts Applied](#16-computer-vision-concepts-applied)
- [🎯 First Coding Goals](#17-first-coding-goals)
- [✅ Expected Final Result](#18-expected-final-result)
- [🔮 Future Improvements](#19-future-improvements)
- [📌 Final Notes](#20-final-notes)

---

# 🎥 Demo

This project focuses on football player detection and tracking using YOLOv8.

The model is capable of:

- Detecting football players
- Detecting goalkeepers
- Detecting referees
- Detecting coaches
- Detecting the football
- Supporting real-time object tracking
- Providing a foundation for football analytics

These are some randome images of its results :
<img src='![test1](Assets/random_test1.jpg)'>
<img src='![test2](Assets/random_test2.jpg)'>
<img src='![test3](Assets/random_test3.jpg)'>
<img src='![test4](Assets/random_test4.jpg)'>
<img src='![test5](Assets/random_test5.jpg)'>

### Demo Assets

```text
Assets/
├── results.png
├── confusion_matrix.png
├── random_test1.png
├── random_test2.png
├── random_test3.png
├── random_test4.png
├── random_test5.png
└── val_batch0_pred.jpg
```

---

# 1. 📌 Project Overview & Introduction

## 👀 Project Overview

Football analytics has become one of the most important applications of Computer Vision and Artificial Intelligence.

This project demonstrates how modern object detection models can automatically identify and track football entities using YOLOv8.

The model detects:

- Players
- Goalkeepers
- Referees
- Coaches
- Football

The project covers a complete computer vision workflow:

- Dataset preparation
- Data preprocessing
- Model training
- Evaluation
- Inference
- Tracking preparation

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

# 2. 📋 Prerequisites

- Python 3.10+
- PyTorch Fundamentals
- Computer Vision Basics
- Deep Learning Fundamentals
- NumPy & Pandas
- VSCode / Jupyter Notebook

---

# 3. 📚 Libraries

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
```

---

# 4. ⚽ Dataset Structure

Dataset source:

```text
Roboflow
```

Classes:

- Ball
- Coach
- Goalkeeper
- Player
- Referee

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
└── raw/
    └── data/raw/football_detection.v1i.yolov8.zip
```

---

# 5. 🚀 Computer Vision Workflow

```text
Dataset Collection
        ↓
EDA
        ↓
Preprocessing
        ↓
Training
        ↓
Evaluation
        ↓
Inference
        ↓
Tracking
```

## Workflow Steps

### 1. Dataset Collection

- Collect football images
- Annotate players and objects
- Export YOLO dataset

### 2. Exploratory Data Analysis

- Analyze class distribution
- Analyze image quality
- Validate annotations

### 3. Data Preprocessing

- Resize images
- Validate labels
- Prepare train/validation splits

### 4. Model Training

Train YOLOv8 using transfer learning.

### 5. Evaluation

Evaluate using:

- Precision
- Recall
- mAP50
- mAP50-95

### 6. Inference

Run predictions on unseen football images.

### 7. Tracking

Prepare integration with tracking algorithms.

---

# 6. 🏗️ System Architecture

```text
Football Image
       │
       ▼
Preprocessing
       │
       ▼
YOLO Backbone
       │
       ▼
Feature Extraction
       │
       ▼
Detection Head
       │
       ▼
Bounding Boxes
       │
       ├── Player
       ├── Goalkeeper
       ├── Referee
       ├── Coach
       └── Ball
```

---

# 7. 📂 Project Structure

```text
football-player-detection/

Assets/
├── results.png
├── confusion_matrix.png
├── random_test1.png
├── random_test2.png
├── random_test3.png
├── random_test4.png
├── random_test5.png
└── val_batch0_pred.jpg
│
├── data/
│   └── dataset/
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
├── notebooks/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 8. 🧠 Model Information

## Base Model

```text
YOLOv8s
```

## Framework

```text
Ultralytics YOLOv8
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

---

# 9. 🎯 Object Detection Pipeline

The detection pipeline performs:

- Player Detection
- Goalkeeper Detection
- Referee Detection
- Coach Detection
- Ball Detection

Pipeline:

```text
Input Image
      ↓
Preprocessing
      ↓
YOLOv8
      ↓
Bounding Boxes
      ↓
Class Prediction
      ↓
Confidence Scores
```

---

# 10. 🏃 Object Tracking Pipeline

Future tracking pipeline:

```text
Video Input
      ↓
YOLO Detection
      ↓
Object Association
      ↓
ByteTrack / DeepSORT
      ↓
Persistent IDs
      ↓
Football Analytics
```

---

# 11. 📊 Evaluation Pipeline

Metrics used:

- Precision
- Recall
- mAP50
- mAP50-95

Evaluation command:

```bash
python src/validate.py
```

---

# 12. 📈 Model Performance & Results

## Overall Performance

| Metric    | Score  |
| --------- | ------ |
| Precision | 91.60% |
| Recall    | 85.61% |
| mAP50     | 91.50% |
| mAP50-95  | 70.90% |

---

## Per-Class Performance

| Class      | Precision | Recall | mAP50 | mAP50-95 |
| ---------- | --------- | ------ | ----- | -------- |
| Ball       | 94.7%     | 55.6%  | 73.4% | 38.0%    |
| Coach      | 80.1%     | 92.1%  | 92.9% | 75.6%    |
| Goalkeeper | 90.6%     | 87.4%  | 93.7% | 75.0%    |
| Player     | 97.2%     | 97.8%  | 99.2% | 85.3%    |
| Referee    | 95.4%     | 95.2%  | 98.3% | 80.5%    |

---

## Model Summary

```text
Ultralytics YOLOv8.2.103
Python 3.12.13
Torch 2.11.0 + CUDA 12.8

Model: YOLOv8s

Layers: 168
Parameters: 11,127,519
GFLOPs: 28.4
```

---

## Results Visualization

### Training Results

<img src='![Results](Assets/results.png)'>

### Confusion Matrix

<img src='![confusionMatrix](Assets/confusion_matrix.png)'>

### Validation Predictions

<img src='![predictions](Assets/val_batch0_pred.jpg)'>

---

# 13. ⚙️ Environment Setup

```bash
python -m venv env
```

Activate environment:

Windows:

```bash
env\Scripts\activate
```

Git Bash:

```bash
source env/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 14. 📦 Requirements

## Software

- Python 3.10+
- VSCode
- Git
- Jupyter Notebook

## Hardware

### Training

- Tesla T4 / RTX GPU
- 12GB+ VRAM

### Inference

- CPU Supported
- GPU Recommended

---

# 15. 🎯 Development Plan

## Phase 1

- Environment setup

## Phase 2

- Dataset exploration

## Phase 3

- Data preprocessing

## Phase 4

- YOLOv8 training

## Phase 5

- Evaluation

## Phase 6

- Inference

## Phase 7

- Object tracking

---

# 16. 🧠 Computer Vision Concepts Applied

| Concept               | Applied In         |
| --------------------- | ------------------ |
| CNN                   | Feature Extraction |
| Object Detection      | YOLOv8             |
| Transfer Learning     | Fine-Tuning        |
| Bounding Boxes        | Localization       |
| IoU                   | Evaluation         |
| NMS                   | Post Processing    |
| Multi-Object Tracking | Future Work        |

---

# 17. 🎯 First Coding Goals

### Goal 1

Prepare the dataset.

### Goal 2

Train YOLOv8.

### Goal 3

Evaluate the model.

### Goal 4

Run inference.

### Goal 5

Implement tracking.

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

- YOLO11 Migration
- ByteTrack Integration
- DeepSORT Integration
- Team Classification
- Player Re-identification
- Ball Possession Analysis
- Heatmaps
- Tactical Analysis
- Event Detection
- Real-Time Deployment

---

# 20. 📌 Final Notes

This project focuses on:

- Computer Vision
- Object Detection
- Multi-Object Tracking
- Sports Analytics
- YOLOv8 Fine-Tuning
- Practical AI Engineering

Pipeline:

```text
Dataset
    ↓
Preprocessing
    ↓
Training
    ↓
Evaluation
    ↓
Inference
    ↓
Tracking
    ↓
Deployment
```

Main Focus Areas:

- Football Analytics
- Object Detection
- Multi-Object Tracking
- Sports AI
- Practical AI Engineering
