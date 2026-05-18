"""
Weight initializers.

Proper initialization is critical for training deep networks. Random gaussian
weights with naive scaling cause activations to either blow up or shrink to
zero through the layers.

We provide:
    xavier(fan_in, fan_out)  — Glorot uniform, good for tanh/sigmoid
    he(fan_in, fan_out)      — He normal, good for ReLU

References:
    Glorot, Bengio. "Understanding the difficulty of training deep feedforward
    neural networks." AISTATS 2010.
    He, Zhang, Ren, Sun. "Delving deep into rectifiers." ICCV 2015.
"""

import numpy as np


def xavier(fan_in, fan_out, rng=None):
    """
    Xavier / Glorot uniform initialization.

    Samples from U(-limit, limit) with limit = sqrt(6 / (fan_in + fan_out)).
    Keeps the variance of activations roughly constant through layers when
    activations are tanh / sigmoid.

    Returns shape: (fan_in, fan_out)
    """
    rng = rng if rng is not None else np.random
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)


def he(fan_in, fan_out, rng=None):
    """
    He / Kaiming normal initialization.

    Samples from N(0, std^2) with std = sqrt(2 / fan_in). Designed for ReLU
    activations: accounts for the fact that ReLU zeros out half the inputs.

    Returns shape: (fan_in, fan_out)
    """
    rng = rng if rng is not None else np.random
    std = np.sqrt(2.0 / fan_in)
    return (rng.randn(fan_in, fan_out) * std).astype(np.float32)


def zeros(*shape):
    """Zero initialization, typically used for biases."""
    return np.zeros(shape, dtype=np.float32)
