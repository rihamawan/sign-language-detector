"""
04_train_model.py
-----------------
Train the from-scratch LSTM classifier on the PSL landmark sequences.

Pipeline:
    1. Load X_train, X_test, y_train, y_test from data/
    2. Optional augmentation: mirror flip + gaussian noise on landmarks
    3. Build Sequential(LSTM, Dropout, LSTM, Dropout, LSTM, Dense, ...)
    4. Train with Adam + CategoricalCrossEntropy + early stopping
    5. Save weights to models/weights.pkl

NOTE: This file does NOT import any deep-learning library layers.
Everything comes from mylib/.
"""

import os
import sys
import json
import numpy as np

# Make mylib importable.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mylib import (Sequential, LSTM, Dense, Dropout,
                   ReLU, CategoricalCrossEntropy, Adam)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR   = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
EPOCHS     = 200
BATCH_SIZE = 16
LR         = 1e-3
SEED       = 42
PATIENCE   = 30
USE_AUGMENTATION = True   # essential with only ~17 samples/class
CLIP_NORM  = 1e9          # effectively disabled — was killing the gradient signal


# ---------------------------------------------------------------------------
# Landmark-level augmentations (cheap, applied on-the-fly)
# ---------------------------------------------------------------------------
def augment_batch(X_batch, rng):
    """
    Apply landmark-level augmentation to a batch.
        - 50% chance: horizontal flip (negate x-coordinate, swap hands)
        - Always:    add gaussian noise sigma=0.01
        - 30% chance: random frame dropout (zero out 1-3 frames)
    """
    Xa = X_batch.copy()
    B, T, D = Xa.shape

    # Horizontal flip per-sample.
    for i in range(B):
        if rng.random() < 0.5:
            # Pose layout: 33 landmarks * 4 (x, y, z, vis) = 132
            # Flip x for pose:
            Xa[i, :, 0:132:4] = 1.0 - Xa[i, :, 0:132:4]
            # Hands layout: 21 * 3 each, x at offsets [0,3,6,...,60]
            # Flip x of left and right hand:
            Xa[i, :, 132:195:3] = 1.0 - Xa[i, :, 132:195:3]
            Xa[i, :, 195:258:3] = 1.0 - Xa[i, :, 195:258:3]
            # Swap left and right hand vectors:
            lh = Xa[i, :, 132:195].copy()
            rh = Xa[i, :, 195:258].copy()
            Xa[i, :, 132:195] = rh
            Xa[i, :, 195:258] = lh

    # Gaussian noise.
    Xa += rng.normal(0.0, 0.01, size=Xa.shape).astype(Xa.dtype)

    # Frame dropout.
    for i in range(B):
        if rng.random() < 0.3:
            n_drop = rng.integers(1, 4)
            drop_idx = rng.choice(T, size=n_drop, replace=False)
            Xa[i, drop_idx, :] = 0.0

    return Xa


# ---------------------------------------------------------------------------
# Custom fit loop with augmentation (lightly modified version of model.fit)
# ---------------------------------------------------------------------------
def train(model, X, y, X_val, y_val, optimizer, loss_fn,
          epochs, batch_size, patience):
    rng = np.random.default_rng(SEED)
    best_val = float("inf")
    bad = 0
    best_weights = None

    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(X))
        ep_loss, ep_correct, ep_seen = 0.0, 0, 0

        for s in range(0, len(X), batch_size):
            bi = idx[s:s+batch_size]
            Xb, yb = X[bi], y[bi]
            if USE_AUGMENTATION:
                Xb = augment_batch(Xb, rng)

            logits = model.forward(Xb, training=True)
            loss = loss_fn.forward(logits, yb)
            optimizer.zero_grad()
            model.backward(loss_fn.backward())

            # --- Gradient clipping (global L2-norm) -----------------------
            # Compute the combined L2 norm of every parameter's gradient.
            # If it exceeds CLIP_NORM, scale all gradients down. This stops
            # rare large-batch gradients from blowing the LSTM into a
            # saturated regime from which gradients can no longer escape.
            total_norm_sq = 0.0
            for L in model.layers:
                if getattr(L, "has_params", False):
                    for g in L.grads():
                        total_norm_sq += float(np.sum(g * g))
            total_norm = total_norm_sq ** 0.5
            if total_norm > CLIP_NORM:
                scale = CLIP_NORM / (total_norm + 1e-6)
                for L in model.layers:
                    if getattr(L, "has_params", False):
                        for g in L.grads():
                            g *= scale
            # --------------------------------------------------------------

            optimizer.step()

            ep_loss += loss * len(bi)
            ep_correct += int(np.sum(np.argmax(logits, -1) == np.argmax(yb, -1)))
            ep_seen += len(bi)

        train_loss = ep_loss / ep_seen
        train_acc  = ep_correct / ep_seen

        val_logits = model.predict(X_val, batch_size=batch_size)
        val_loss   = loss_fn.forward(val_logits, y_val)
        val_acc    = float(np.mean(np.argmax(val_logits, -1) == np.argmax(y_val, -1)))

        model.history["loss"].append(train_loss)
        model.history["acc"].append(train_acc)
        model.history["val_loss"].append(val_loss)
        model.history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:3d}/{epochs}  "
              f"loss={train_loss:.4f}  acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            bad = 0
            best_weights = model.get_weights()
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping (no val_loss improvement for {patience} epochs).")
                if best_weights:
                    model.set_weights(best_weights)
                break

    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    np.random.seed(SEED)

    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_test  = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    num_classes = y_train.shape[1]
    print(f"Train: {X_train.shape}   Test: {X_test.shape}   Classes: {num_classes}")

    # Single-layer LSTM + small classifier head.
    # The 3-layer version we tried earlier had ~234k params for 1050 samples —
    # too overparameterized; the gradient signal couldn't get past the first
    # layer in a reasonable number of epochs. This version has ~90k params
    # which is a much more reasonable parameter-to-sample ratio.
    model = Sequential([
        LSTM(input_size=258, hidden_size=128, return_sequences=False),
        Dropout(0.3),
        Dense(128, 64), ReLU(),
        Dropout(0.4),
        Dense(64, num_classes),
    ])
    model.summary()

    loss_fn   = CategoricalCrossEntropy()
    optimizer = Adam(model.layers, lr=LR)

    train(model, X_train, y_train, X_test, y_test,
          optimizer, loss_fn, EPOCHS, BATCH_SIZE, PATIENCE)

    # Save model and history.
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(os.path.join(MODELS_DIR, "weights.pkl"))
    with open(os.path.join(MODELS_DIR, "history.json"), "w") as f:
        json.dump(model.history, f, indent=2)
    print(f"\nSaved weights to {MODELS_DIR}/weights.pkl")


if __name__ == "__main__":
    main()
