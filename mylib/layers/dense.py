"""
Dense (fully-connected / linear) layer — implemented from scratch.

A Dense layer applies an affine transformation:

    Y = X @ W + b

Where:
    X has shape (batch, in_features)
    W has shape (in_features, out_features)   — trainable
    b has shape (out_features,)               — trainable
    Y has shape (batch, out_features)

Backward pass (using chain rule). Given upstream gradient
dY = dL/dY of shape (batch, out_features), we want:

    dL/dW = X^T @ dY              shape (in_features, out_features)
    dL/db = sum over batch of dY  shape (out_features,)
    dL/dX = dY @ W^T              shape (batch, in_features)

Derivations:
    Y[n, j] = sum_i X[n, i] W[i, j] + b[j]

    dL/dW[i, j] = sum_n dL/dY[n, j] * dY[n, j]/dW[i, j]
                = sum_n dY[n, j] * X[n, i]
                = (X^T @ dY)[i, j]

    dL/db[j]    = sum_n dL/dY[n, j] * dY[n, j]/db[j]
                = sum_n dY[n, j] * 1
                = sum_n dY[n, j]

    dL/dX[n, i] = sum_j dL/dY[n, j] * dY[n, j]/dX[n, i]
                = sum_j dY[n, j] * W[i, j]
                = (dY @ W^T)[n, i]
"""

import numpy as np
from mylib.initializers import he, zeros


class Dense:
    """
    Fully-connected layer.

    Parameters
    ----------
    in_features : int
        Size of the input feature vector.
    out_features : int
        Size of the output feature vector.
    initializer : {"he", "xavier"}
        Weight initialization scheme. Default "he" — works well with ReLU
        and is also a reasonable default for the rest of the network.
    """
    has_params = True

    def __init__(self, in_features, out_features, initializer="he"):
        self.in_features  = in_features
        self.out_features = out_features

        if initializer == "he":
            self.W = he(in_features, out_features)
        elif initializer == "xavier":
            from mylib.initializers import xavier
            self.W = xavier(in_features, out_features)
        else:
            raise ValueError(f"Unknown initializer: {initializer}")

        self.b = zeros(out_features)

        # Gradient buffers — filled during backward().
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        # Cache for backward pass.
        self._X = None

    # ---------- Sequential / optimizer interface ----------
    def params(self):
        """Return list of parameter arrays (in a fixed order)."""
        return [self.W, self.b]

    def grads(self):
        """Return list of gradient arrays matching params() order."""
        return [self.dW, self.db]

    def zero_grad(self):
        self.dW.fill(0.0)
        self.db.fill(0.0)

    def assign_params(self, new_params):
        """Used by Adam/SGD to write updated weights back in-place."""
        self.W[...] = new_params[0]
        self.b[...] = new_params[1]

    # ---------- Forward / backward ----------
    def forward(self, X, training=True):
        """
        X : (batch, in_features)
        Returns Y : (batch, out_features)
        """
        self._X = X
        return X @ self.W + self.b   # broadcasting on b

    def backward(self, dY):
        """
        dY : (batch, out_features)   upstream gradient
        Returns dX : (batch, in_features)  gradient for previous layer.
        Stores dW, db in self.dW, self.db.
        """
        X = self._X

        # dW = X^T @ dY
        self.dW = X.T @ dY
        # db = sum over batch
        self.db = dY.sum(axis=0)
        # dX = dY @ W^T   (gradient that flows to the previous layer)
        dX = dY @ self.W.T
        return dX

    def __repr__(self):
        return f"Dense(in={self.in_features}, out={self.out_features})"
