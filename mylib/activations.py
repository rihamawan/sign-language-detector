"""
Activation functions — implemented as layer-style classes with forward()
and backward() methods so they slot directly into the Sequential container.

Each activation caches whatever it needs from the forward pass to compute
its local gradient in the backward pass.

Math reference (let f be the activation, dY = upstream gradient):
    Forward:  Y = f(X)
    Backward: dX = dY * f'(X)
"""

import numpy as np


class _Activation:
    """Base interface. Activations have no trainable parameters."""
    has_params = False
    def params(self):  return []
    def grads(self):   return []
    def zero_grad(self): pass


class ReLU(_Activation):
    """
    Rectified Linear Unit.
        forward:  y = max(0, x)
        backward: dx = dy * (x > 0)

    Caches the boolean mask (x > 0) so the backward pass is a single multiply.
    """
    def __init__(self):
        self.mask = None

    def forward(self, X, training=True):
        self.mask = (X > 0)
        return X * self.mask

    def backward(self, dY):
        return dY * self.mask


class Sigmoid(_Activation):
    """
    Sigmoid activation.
        forward:  y = 1 / (1 + exp(-x))
        backward: dx = dy * y * (1 - y)

    Caches the output y, not the input x, because the gradient is cleaner
    in terms of y. Uses a numerically stable form to avoid overflow on
    large negative inputs.
    """
    def __init__(self):
        self.Y = None

    def forward(self, X, training=True):
        # Numerically stable sigmoid:
        # for x >= 0: 1 / (1 + exp(-x))
        # for x  < 0: exp(x) / (1 + exp(x))
        pos = X >= 0
        Y = np.empty_like(X)
        Y[pos]  = 1.0 / (1.0 + np.exp(-X[pos]))
        Y[~pos] = np.exp(X[~pos]) / (1.0 + np.exp(X[~pos]))
        self.Y = Y
        return Y

    def backward(self, dY):
        return dY * self.Y * (1.0 - self.Y)


class Tanh(_Activation):
    """
    Hyperbolic tangent.
        forward:  y = tanh(x)
        backward: dx = dy * (1 - y^2)
    """
    def __init__(self):
        self.Y = None

    def forward(self, X, training=True):
        self.Y = np.tanh(X)
        return self.Y

    def backward(self, dY):
        return dY * (1.0 - self.Y ** 2)


class Softmax(_Activation):
    """
    Softmax activation.
        forward (row-wise):  y_i = exp(x_i - max) / sum_j exp(x_j - max)

    NOTE: We typically DO NOT use Softmax as a separate layer. The
    CategoricalCrossEntropy loss in losses.py applies softmax internally and
    returns the simple gradient (pred - y_true), which is more numerically
    stable than backprop-ing through softmax + log separately.

    This class is provided for cases where you want to inspect probabilities
    at inference time, or for use outside a loss function.
    """
    def __init__(self):
        self.Y = None

    def forward(self, X, training=True):
        # Subtract max for numerical stability (this doesn't change the output).
        X_shift = X - np.max(X, axis=-1, keepdims=True)
        exp = np.exp(X_shift)
        self.Y = exp / np.sum(exp, axis=-1, keepdims=True)
        return self.Y

    def backward(self, dY):
        # General softmax Jacobian per sample:
        #   dS_i/dx_j = S_i (delta_ij - S_j)
        # For batched inputs, the per-sample formula is:
        #   dX = S * (dY - sum(dY * S, axis=-1, keepdims=True))
        S = self.Y
        return S * (dY - np.sum(dY * S, axis=-1, keepdims=True))
