# -*- coding: utf-8 -*-
"""
Real-time traffic sign detection using a webcam and the trained CNN model.
Press 'Q' to quit the video feed.

IMPORTANT: The model was trained on RGB images (PIL / Hugging Face).
           OpenCV captures frames as BGR, so we convert BGR -> RGB before prediction.
"""

import sys
import os

# Fix Windows terminal Unicode crash (cp1252 can't print emoji)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from labels import SIGN_NAMES

# ── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE = 32
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic_sign_model.h5")
CONFIDENCE_THRESHOLD = 0.60  # minimum confidence to display a prediction

# ── Colours & fonts ──────────────────────────────────────────────────────────
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.8
THICKNESS = 2


def preprocess_frame(frame):
    """Resize, normalise, and reshape a single frame for model input."""
    # OpenCV captures BGR — convert to RGB to match training
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)  # (1, 32, 32, 3)
    return img


def draw_label(frame, text, confidence):
    """Overlay predicted label + confidence on the top-left of the frame."""
    label = f"{text} ({confidence:.1%})"

    # Dark background rectangle for readability
    (text_w, text_h), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, THICKNESS)
    cv2.rectangle(frame, (10, 10), (20 + text_w, 40 + text_h), BLACK, cv2.FILLED)
    cv2.putText(frame, label, (15, 35), FONT, FONT_SCALE, GREEN, THICKNESS)


def main():
    # ── Load model ───────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"❌  Model not found at {MODEL_PATH}")
        print("   Run the notebook first to train and save the model.")
        return

    print("Loading model...")
    model = load_model(MODEL_PATH)
    print("  ✓ Model loaded.\n")

    # ── Open webcam ──────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌  Could not open webcam. Make sure a camera is connected.")
        return

    print("=" * 50)
    print("  Traffic Sign Detection — Press Q to quit")
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠  Could not read frame from webcam.")
            break

        # Preprocess the full frame and predict
        processed = preprocess_frame(frame)
        predictions = model.predict(processed, verbose=0)[0]
        class_id = int(np.argmax(predictions))
        confidence = float(predictions[class_id])

        # Only show prediction if confidence exceeds threshold
        if confidence >= CONFIDENCE_THRESHOLD:
            sign_name = SIGN_NAMES.get(class_id, f"Unknown ({class_id})")
            draw_label(frame, sign_name, confidence)

        # Display the frame
        cv2.imshow("Traffic Sign Detection", frame)

        # Quit on 'Q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅  Detection stopped.")


if __name__ == "__main__":
    main()
