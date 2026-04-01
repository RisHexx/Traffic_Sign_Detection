# -*- coding: utf-8 -*-
"""
CNN model architecture for traffic sign classification.
Matches the 3-block architecture used in project.ipynb (96.5% accuracy).
Designed for 32x32x3 input images, 43 output classes (GTSRB).
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization,
    Input,
)


def build_model(input_shape=(32, 32, 3), num_classes=43):
    """
    Build and return a compiled CNN model.

    Architecture (must match the notebook that produced traffic_sign_model.h5)
    --------------------------------------------------------------------------
    Block 1: Conv(32, 5x5) -> BN -> Conv(32, 5x5) -> BN -> MaxPool -> Drop(0.25)
    Block 2: Conv(64, 3x3) -> BN -> Conv(64, 3x3) -> BN -> MaxPool -> Drop(0.25)
    Block 3: Conv(128,3x3) -> BN -> Conv(128,3x3) -> BN -> MaxPool -> Drop(0.25)
    Head   : Flatten -> Dense(512) -> BN -> Drop(0.5) -> Dense(43, softmax)
    """
    model = Sequential([
        Input(shape=input_shape),

        # Block 1
        Conv2D(32, (5, 5), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(32, (5, 5), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 2
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 3
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Classifier head
        Flatten(),
        Dense(512, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# Quick test
if __name__ == "__main__":
    m = build_model()
    m.summary()
