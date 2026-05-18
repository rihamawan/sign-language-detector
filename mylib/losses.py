"""
Loss functions — implemented from scratch.

We implement CategoricalCrossEntropy with an *internal* softmax, because the
combined softmax + cross-entropy gradient simplifies elegantly:

    Forward:
        S = softmax(logits)              # row-wise
        L = -mean( sum_i  y_i * log(S_i) )

    Backward (this is the key simplification):
        dL/d(logits) = (S - Y) / batch_size

That single line is much more numerically stable than computing the gradients
of softmax and log separately, because near-zero S values are protected.
"""

import numpy as np


class CategoricalCrossEntropy:
    """
    Categorical cross-entropy loss with internal softmax.

    Usage:
        loss_fn = CategoricalCrossEntropy()
        loss   = loss_fn.forward(logits, y_onehot)
        dlogits = loss_fn.backward()
        model.backward(dlogits)

    Inputs to forward:
        logits  : (B, C) raw scores (NO softmax applied yet)
        y_true  : (B, C) one-hot labels
    """

    def __init__(self, eps=1e-12):
        self.eps = eps
        self.S = None       # cached softmax output (B, C)
        self.y = None       # cached one-hot labels  (B, C)
        self.B = None       # batch size

    def forward(self, logits, y_true):
        # Stable softmax: subtract per-row max before exp.
        z = logits - np.max(logits, axis=-1, keepdims=True)
        exp = np.exp(z)
        S = exp / np.sum(exp, axis=-1, keepdims=True)

        self.S = S
        self.y = y_true
        self.B = logits.shape[0]

        # Cross-entropy: -sum y * log(S), averaged over batch.
        # Clip S for log() safety.
        log_S = np.log(np.clip(S, self.eps, 1.0))
        loss = -np.sum(y_true * log_S) / self.B
        return float(loss)

    def backward(self):
        """
        Returns the gradient with respect to the logits:
            dL/dlogits = (S - y_true) / B
        Shape: same as logits.
        """
        return (self.S - self.y) / self.B

    @staticmethod
    def accuracy(logits, y_true):
        """Convenience: argmax-vs-argmax accuracy."""
        pred = np.argmax(logits, axis=-1)
        true = np.argmax(y_true, axis=-1)
        return float(np.mean(pred == true))
