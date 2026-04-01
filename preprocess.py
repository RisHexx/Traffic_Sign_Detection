# -*- coding: utf-8 -*-
"""
Data preprocessing module for the GTSRB dataset.
Uses Hugging Face datasets library (matches how the notebook trains the model).
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE = 32
NUM_CLASSES = 43


def load_data():
    """
    Load and preprocess the GTSRB dataset from Hugging Face.
    This matches exactly how the notebook loads data.

    Returns
    -------
    X_train, X_val, X_test : np.ndarray  – normalised images (0-1), shape (N, 32, 32, 3)
    y_train, y_val, y_test : np.ndarray  – one-hot encoded labels, shape (N, 43)
    """
    from datasets import load_dataset

    print("Downloading GTSRB dataset from Hugging Face...")
    print("(This is cached locally — only downloads once)\n")

    hf_dataset = load_dataset("tanganke/gtsrb")

    print(f"\n✅ Dataset loaded!")
    print(f"   Train split : {len(hf_dataset['train'])} images")
    print(f"   Test split  : {len(hf_dataset['test'])} images")

    # Convert to numpy arrays (same as notebook)
    def hf_to_numpy(split):
        images, labels = [], []
        for i, sample in enumerate(split):
            img = sample["image"].convert("RGB").resize(
                (IMG_SIZE, IMG_SIZE), Image.LANCZOS
            )
            images.append(np.array(img))
            labels.append(sample["label"])
            if (i + 1) % 10000 == 0:
                print(f"  Processed {i + 1} images...")
        return np.array(images, dtype="float32") / 255.0, np.array(labels)

    print("Converting training images...")
    X_train_full, y_train_full = hf_to_numpy(hf_dataset["train"])
    print(f"  ✓ {len(X_train_full)} training images")

    print("Converting test images...")
    X_test, y_test_raw = hf_to_numpy(hf_dataset["test"])
    print(f"  ✓ {len(X_test)} test images")

    # Train / validation split (80 / 20)
    X_train, X_val, y_train_raw, y_val_raw = train_test_split(
        X_train_full, y_train_full,
        test_size=0.2, random_state=42, stratify=y_train_full,
    )

    # One-hot encode labels
    y_train = to_categorical(y_train_raw, NUM_CLASSES)
    y_val = to_categorical(y_val_raw, NUM_CLASSES)
    y_test = to_categorical(y_test_raw, NUM_CLASSES)

    print(f"\nDataset ready:")
    print(f"  Train : {X_train.shape}")
    print(f"  Val   : {X_val.shape}")
    print(f"  Test  : {X_test.shape}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def get_data_augmentor():
    """Return a Keras ImageDataGenerator with augmentation matching the notebook."""
    return ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=0.1,
        fill_mode="nearest",
    )


# Quick test
if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
