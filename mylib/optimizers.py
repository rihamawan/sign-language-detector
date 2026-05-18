"""
Optimizers — implemented from scratch.

Both SGD and Adam are provided. Adam is recommended for the LSTM (faster,
more stable convergence).

An optimizer holds references to each layer in the model and updates the
parameters in-place every call to step().

Adam (Kingma & Ba, 2014):
    m_t = beta1 * m_{t-1} + (1 - beta1) * g_t              # 1st moment
    v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2            # 2nd moment
    m_hat = m_t / (1 - beta1^t)                             # bias correction
    v_hat = v_t / (1 - beta2^t)
    theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + eps)
"""

import numpy as np


class _OptimizerBase:
    """
    Shared logic. An optimizer is constructed with a list of layers (those
    that expose params(), grads(), assign_params()), and steps over them
    every iteration.
    """
    def __init__(self, layers, lr):
        # Keep only layers that have trainable parameters.
        self.layers = [L for L in layers if getattr(L, "has_params", False)]
        self.lr = lr

    def zero_grad(self):
        for L in self.layers:
            L.zero_grad()


class SGD(_OptimizerBase):
    """Vanilla stochastic gradient descent."""

    def step(self):
        for L in self.layers:
            new_params = [p - self.lr * g for p, g in zip(L.params(), L.grads())]
            L.assign_params(new_params)


class Adam(_OptimizerBase):
    """
    Adam optimizer with bias correction.

    Parameters
    ----------
    layers : list
        Layers that hold trainable parameters.
    lr : float
        Learning rate. 1e-3 is a sensible default.
    beta1, beta2 : float
        Exponential decay rates for the moment estimates.
    eps : float
        Small constant to avoid division by zero.
    """

    def __init__(self, layers, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(layers, lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.t = 0
        # m and v are lists of lists: m[i][k] is the 1st moment for the k-th
        # parameter array of the i-th trainable layer.
        self.m = [[np.zeros_like(p) for p in L.params()] for L in self.layers]
        self.v = [[np.zeros_like(p) for p in L.params()] for L in self.layers]

    def step(self):
        self.t += 1
        b1, b2, eps, lr = self.beta1, self.beta2, self.eps, self.lr
        bc1 = 1.0 - b1 ** self.t      # bias-correction denominator
        bc2 = 1.0 - b2 ** self.t

        for i, L in enumerate(self.layers):
            params = L.params()
            grads  = L.grads()
            new_params = []
            for k, (p, g) in enumerate(zip(params, grads)):
                self.m[i][k] = b1 * self.m[i][k] + (1.0 - b1) * g
                self.v[i][k] = b2 * self.v[i][k] + (1.0 - b2) * (g * g)
                m_hat = self.m[i][k] / bc1
                v_hat = self.v[i][k] / bc2
                new_params.append(p - lr * m_hat / (np.sqrt(v_hat) + eps))
            L.assign_params(new_params)
