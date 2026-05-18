"""
Dropout layer — implemented from scratch.

Dropout zeros out a random fraction `p` of activations at training time,
and scales the surviving activations by 1/(1-p) so the expected sum is
preserved. At inference time, dropout is a no-op.

Forward (training):
    mask = Bernoulli(1 - p) / (1 - p)   # inverted dropout
    Y    = X * mask

Forward (inference):
    Y = X

Backward:
    dX = dY * mask           (only kept units propagate gradient)

The "inverted dropout" trick (scaling by 1/(1-p) during training) means
we don't have to do anything at inference time. Without it we'd have to
multiply by (1-p) at inference, which is annoying to remember.
"""

import numpy as np


class Dropout:
    has_params = False

    def __init__(self, p=0.3, seed=None):
        assert 0.0 <= p < 1.0
        self.p = p
        self.rng = np.random.default_rng(seed)
        self.mask = None

    def params(self):     return []
    def grads(self):      return []
    def zero_grad(self):  pass

    def forward(self, X, training=True):
        if not training or self.p == 0.0:
            self.mask = None
            return X
        keep = 1.0 - self.p
        # Bernoulli(keep) sample, divided by keep — inverted dropout.
        self.mask = (self.rng.random(X.shape) < keep).astype(X.dtype) / keep
        return X * self.mask

    def backward(self, dY):
        if self.mask is None:
            return dY
        return dY * self.mask

    def __repr__(self):
        return f"Dropout(p={self.p})"
