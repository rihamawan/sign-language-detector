"""
Sequential model container + training loop.

This is the Keras-style API but implemented entirely on top of our
custom NumPy layers.

Example:
    model = Sequential([
        LSTM(258, 64, return_sequences=True),
        Dropout(0.3),
        LSTM(64, 128, return_sequences=True),
        Dropout(0.3),
        LSTM(128, 64, return_sequences=False),
        Dense(64, 32), ReLU(),
        Dropout(0.4),
        Dense(32, 50),
    ])
    loss_fn   = CategoricalCrossEntropy()
    optimizer = Adam(model.layers, lr=1e-3)

    model.fit(X_train, y_train,
              X_val, y_val,
              epochs=100, batch_size=16,
              loss_fn=loss_fn, optimizer=optimizer)
"""

import pickle
import time
import numpy as np


class Sequential:
    def __init__(self, layers):
        self.layers = layers
        self.history = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}

    # ---------- Forward / backward ----------
    def forward(self, X, training=True):
        out = X
        for L in self.layers:
            out = L.forward(out, training=training)
        return out

    def backward(self, dY):
        for L in reversed(self.layers):
            dY = L.backward(dY)
        return dY

    # ---------- Convenience ----------
    def predict(self, X, batch_size=32):
        outs = []
        for i in range(0, len(X), batch_size):
            outs.append(self.forward(X[i:i+batch_size], training=False))
        return np.concatenate(outs, axis=0)

    def summary(self):
        print("Model Summary")
        print("-" * 60)
        total = 0
        for L in self.layers:
            n = sum(p.size for p in L.params()) if getattr(L, "has_params", False) else 0
            total += n
            print(f"  {repr(L):<55} params={n}")
        print("-" * 60)
        print(f"  Total trainable parameters: {total:,}")

    # ---------- Training loop ----------
    def fit(self, X, y, X_val=None, y_val=None, *,
            epochs=100, batch_size=16,
            loss_fn=None, optimizer=None,
            shuffle=True, verbose=True,
            early_stopping_patience=None):
        """
        Mini-batch training loop.

        Arrays:
            X : (N, T, D)   sequence inputs
            y : (N, C)      one-hot targets

        Optional:
            X_val, y_val               — validation data
            early_stopping_patience    — stop if val_loss doesn't improve for K epochs
        """
        assert loss_fn is not None and optimizer is not None, \
            "Provide loss_fn and optimizer."

        N = len(X)
        best_val_loss = float("inf")
        epochs_since_improvement = 0
        best_weights = None

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # Shuffle each epoch.
            idx = np.random.permutation(N) if shuffle else np.arange(N)

            epoch_loss = 0.0
            epoch_correct = 0
            epoch_seen = 0

            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                bi  = idx[start:end]
                Xb, yb = X[bi], y[bi]

                # Forward.
                logits = self.forward(Xb, training=True)
                loss   = loss_fn.forward(logits, yb)

                # Backward.
                optimizer.zero_grad()
                dlogits = loss_fn.backward()
                self.backward(dlogits)
                optimizer.step()

                # Bookkeeping.
                epoch_loss   += loss * (end - start)
                epoch_correct += int(np.sum(np.argmax(logits, axis=-1) ==
                                            np.argmax(yb,     axis=-1)))
                epoch_seen   += (end - start)

            train_loss = epoch_loss / epoch_seen
            train_acc  = epoch_correct / epoch_seen
            self.history["loss"].append(train_loss)
            self.history["acc"].append(train_acc)

            # Validation pass (no dropout, no grad updates).
            val_msg = ""
            if X_val is not None:
                val_logits = self.predict(X_val, batch_size=batch_size)
                val_loss   = loss_fn.forward(val_logits, y_val)
                val_acc    = float(np.mean(np.argmax(val_logits, axis=-1) ==
                                           np.argmax(y_val,     axis=-1)))
                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)
                val_msg = f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"

                # Early stopping.
                if early_stopping_patience is not None:
                    if val_loss < best_val_loss - 1e-4:
                        best_val_loss = val_loss
                        epochs_since_improvement = 0
                        best_weights = self.get_weights()
                    else:
                        epochs_since_improvement += 1
                        if epochs_since_improvement >= early_stopping_patience:
                            if verbose:
                                print(f"Early stopping at epoch {epoch} "
                                      f"(no val_loss improvement for "
                                      f"{early_stopping_patience} epochs).")
                            if best_weights is not None:
                                self.set_weights(best_weights)
                            return self.history

            if verbose:
                dt = time.time() - t0
                print(f"Epoch {epoch:3d}/{epochs}  "
                      f"loss={train_loss:.4f}  acc={train_acc:.4f}{val_msg}  "
                      f"({dt:.1f}s)")

        return self.history

    # ---------- Save / load weights ----------
    def get_weights(self):
        """Return a list of lists of arrays (deep copy)."""
        return [[p.copy() for p in L.params()] for L in self.layers]

    def set_weights(self, weights):
        for L, ws in zip(self.layers, weights):
            if getattr(L, "has_params", False):
                L.assign_params(ws)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.get_weights(), f)

    def load(self, path):
        with open(path, "rb") as f:
            self.set_weights(pickle.load(f))
