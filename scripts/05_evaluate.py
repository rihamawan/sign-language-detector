"""
05_evaluate.py
--------------
Evaluate the trained from-scratch LSTM:
    - Training / validation curves       -> reports/training_curves.png
    - Confusion matrix heatmap           -> reports/confusion_matrix.png
    - Per-class classification report    -> reports/classification_report.txt
    - Top-1 and Top-3 accuracy           -> printed
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (classification_report,
                             confusion_matrix, top_k_accuracy_score)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mylib import (Sequential, LSTM, Dense, Dropout, ReLU,
                   CategoricalCrossEntropy)

DATA_DIR    = os.path.join(ROOT, "data")
MODELS_DIR  = os.path.join(ROOT, "models")
REPORTS_DIR = os.path.join(ROOT, "reports")


def build_model(num_classes):
    """Must match scripts/04_train_model.py exactly."""
    return Sequential([
        LSTM(258, 64,  return_sequences=True),
        Dropout(0.3),
        LSTM(64,  128, return_sequences=True),
        Dropout(0.3),
        LSTM(128, 64,  return_sequences=False),
        Dense(64, 32), ReLU(),
        Dropout(0.4),
        Dense(32, num_classes),
    ])


def plot_curves(history, out_path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["loss"],     label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss");      ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["acc"],      label="train")
    ax[1].plot(history["val_acc"],  label="val")
    ax[1].set_title("Accuracy");  ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"  saved {out_path}")


def plot_confusion(cm, labels, out_path):
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"  saved {out_path}")


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    label_map = json.load(open(os.path.join(MODELS_DIR, "label_map.json"),
                               encoding="utf-8"))
    # JSON saves int keys as strings — restore order.
    idx_to_label = [label_map["index_to_label"][str(i)]
                    for i in range(len(label_map["index_to_label"]))]
    num_classes = len(idx_to_label)

    # Load model.
    model = build_model(num_classes)
    model.load(os.path.join(MODELS_DIR, "weights.pkl"))

    # Curves.
    if os.path.isfile(os.path.join(MODELS_DIR, "history.json")):
        history = json.load(open(os.path.join(MODELS_DIR, "history.json")))
        plot_curves(history, os.path.join(REPORTS_DIR, "training_curves.png"))

    # Predict.
    logits = model.predict(X_test, batch_size=16)
    probs  = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    y_pred = np.argmax(logits, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Metrics.
    top1 = float(np.mean(y_pred == y_true))
    top3 = top_k_accuracy_score(y_true, probs, k=3, labels=list(range(num_classes)))
    print(f"\nTop-1 accuracy: {top1:.4f}")
    print(f"Top-3 accuracy: {top3:.4f}")

    report = classification_report(y_true, y_pred,
                                   target_names=idx_to_label,
                                   zero_division=0)
    print("\n" + report)
    with open(os.path.join(REPORTS_DIR, "classification_report.txt"), "w",
              encoding="utf-8") as f:
        f.write(f"Top-1: {top1:.4f}\nTop-3: {top3:.4f}\n\n{report}")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    plot_confusion(cm, idx_to_label,
                   os.path.join(REPORTS_DIR, "confusion_matrix.png"))


if __name__ == "__main__":
    main()
