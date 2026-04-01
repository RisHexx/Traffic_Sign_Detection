# -*- coding: utf-8 -*-
"""
Training script for the traffic sign classification CNN.
Uses Hugging Face datasets (matches the notebook pipeline).
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from preprocess import load_data, get_data_augmentor
from model import build_model

# ── Configuration ────────────────────────────────────────────────────────────
EPOCHS = 30
BATCH_SIZE = 64
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic_sign_model.h5")
HISTORY_IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_history.png")


def plot_history(history):
    """Save accuracy and loss curves to an image file."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
    ax1.set_title("Model Accuracy", fontsize=14)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"], label="Train Loss", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    ax2.set_title("Model Loss", fontsize=14)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(HISTORY_IMG, dpi=150)
    plt.close()
    print(f"  ✓ Training curves saved to {HISTORY_IMG}")


def main():
    # ── 1. Load data ─────────────────────────────────────────────────────
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    # ── 2. Build model ───────────────────────────────────────────────────
    model = build_model()
    model.summary()

    # ── 3. Data augmentation generator ───────────────────────────────────
    augmentor = get_data_augmentor()
    train_gen = augmentor.flow(X_train, y_train, batch_size=BATCH_SIZE)

    # ── 4. Callbacks ─────────────────────────────────────────────────────
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # ── 5. Train ─────────────────────────────────────────────────────────
    steps_per_epoch = len(X_train) // BATCH_SIZE

    print("\n" + "=" * 60)
    print(f"Training for up to {EPOCHS} epochs  |  {steps_per_epoch} steps/epoch")
    print("=" * 60)

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    # ── 6. Evaluate on test set ──────────────────────────────────────────
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  📊 Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  📊 Test Loss     : {test_loss:.4f}")

    # ── 7. Save model ───────────────────────────────────────────────────
    model.save(MODEL_PATH)
    print(f"\n  ✓ Model saved to {MODEL_PATH}")

    # ── 8. Plot training history ─────────────────────────────────────────
    plot_history(history)

    print("\n✅  Training complete!")


if __name__ == "__main__":
    main()
