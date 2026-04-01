# Traffic Sign Detection System

A real-time traffic sign detection application using a **Convolutional Neural Network (CNN)** trained on the **GTSRB** (German Traffic Sign Recognition Benchmark) dataset.

## Features

- Recognises **43 types** of traffic signs
- Real-time webcam detection with confidence overlay
- Data augmentation for robust training
- Easy-to-use CLI for training and testing

## Architecture

```
Camera → Frame Capture → Resize (32×32) → Normalise → CNN → Predicted Sign Name
```

**CNN Model:**

| Layer | Details |
|---|---|
| Conv2D (32, 5×5) × 2 + BatchNorm | Feature extraction block 1 |
| MaxPool + Dropout (0.25) | Spatial down-sampling |
| Conv2D (64, 3×3) × 2 + BatchNorm | Feature extraction block 2 |
| MaxPool + Dropout (0.25) | Spatial down-sampling |
| Dense (256) + Dropout (0.5) | Classifier head |
| Dense (43, softmax) | Output layer |

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

This automatically downloads the GTSRB dataset (~300 MB) and trains the CNN.

```bash
python train.py
```

Training produces:
- `traffic_sign_model.h5` — saved model weights
- `training_history.png` — accuracy/loss learning curves

### 3. Test on a Static Image

```bash
python test_image.py path/to/sign_image.jpg
```

### 4. Real-Time Detection (Webcam)

```bash
python detect.py
```

Press **Q** to quit the video feed.

## Project Structure

```
├── requirements.txt     # Python dependencies
├── labels.py            # Class ID → sign name mapping (43 classes)
├── preprocess.py        # Dataset download, loading, preprocessing
├── model.py             # CNN model definition
├── train.py             # Training script with augmentation & callbacks
├── detect.py            # Real-time webcam detection
├── test_image.py        # Static image testing
└── data/                # GTSRB dataset (auto-downloaded)
```

## Requirements

- Python 3.8+
- Webcam (for real-time detection)
- ~300 MB disk space for the dataset
- GPU recommended but not required for training

## Dataset

The [GTSRB dataset](https://benchmark.ini.rub.de/gtsrb_news.html) contains over 50,000 images of 43 traffic sign classes captured under varying conditions (lighting, weather, angle).
