"""
mylib — A from-scratch deep learning library built in pure NumPy.

This library is the centerpiece of the PSL sign-language project. Every layer,
the optimizer, and the loss function are implemented manually. No pre-built
deep learning layers (tf.keras.layers.*, torch.nn.*) are used.

Modules:
    layers       — Dense, LSTM, Dropout (each with manual forward/backward)
    activations  — ReLU, Sigmoid, Tanh, Softmax
    losses       — Categorical Cross-Entropy
    optimizers   — SGD, Adam
    initializers — Xavier (Glorot), He
    model        — Sequential container + training loop
"""

from mylib.model import Sequential
from mylib.layers.dense import Dense
from mylib.layers.dropout import Dropout
from mylib.layers.lstm import LSTM
from mylib.activations import ReLU, Sigmoid, Tanh, Softmax
from mylib.losses import CategoricalCrossEntropy
from mylib.optimizers import SGD, Adam

__all__ = [
    "Sequential",
    "Dense", "Dropout", "LSTM",
    "ReLU", "Sigmoid", "Tanh", "Softmax",
    "CategoricalCrossEntropy",
    "SGD", "Adam",
]
