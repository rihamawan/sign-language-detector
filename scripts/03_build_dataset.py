"""
03_build_dataset.py
-------------------
Load all .npy clips from processed/{word}/, stack into X, y arrays,
stratified train/test split, save to data/ for fast loading by the
training script. Also writes models/label_map.json.

X shape: (N_clips, 30, 258)
y shape: (N_clips, num_classes)
"""

import os
import json
import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed")
DATA_DIR      = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR    = os.path.join(PROJECT_ROOT, "models")

TEST_SIZE = 0.15
SEED      = 42


def one_hot(idx, num_classes):
    v = np.zeros(num_classes, dtype=np.float32)
    v[idx] = 1.0
    return v


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    words = sorted(os.listdir(PROCESSED_DIR))
    label_map = {word: i for i, word in enumerate(words)}
    inv_map   = {i: word for word, i in label_map.items()}
    num_classes = len(words)
    print(f"Classes: {num_classes}")

    X, y = [], []
    for word in words:
        wp = os.path.join(PROCESSED_DIR, word)
        for npy in sorted(os.listdir(wp)):
            arr = np.load(os.path.join(wp, npy))
            if arr.shape != (30, 258):
                print(f"  Skipping malformed clip {npy} (shape={arr.shape})")
                continue
            X.append(arr.astype(np.float32))
            y.append(one_hot(label_map[word], num_classes))

    X = np.stack(X, axis=0)               # (N, 30, 258)
    y = np.stack(y, axis=0)               # (N, C)
    print(f"Total clips: {len(X)}   shape={X.shape}")

    # Stratify by class index.
    y_idx = np.argmax(y, axis=1)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y_idx, random_state=SEED)

    print(f"Train: {len(X_train)}    Test: {len(X_test)}")

    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(DATA_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(DATA_DIR, "y_test.npy"),  y_test)

    with open(os.path.join(MODELS_DIR, "label_map.json"), "w") as f:
        json.dump({"label_to_index": label_map,
                   "index_to_label": inv_map}, f, indent=2, ensure_ascii=False)

    print(f"Saved arrays to {DATA_DIR}")
    print(f"Saved label map to {MODELS_DIR}/label_map.json")


if __name__ == "__main__":
    main()
