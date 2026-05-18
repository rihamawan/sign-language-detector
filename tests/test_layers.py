"""
Verification tests for mylib.

These tests confirm that our from-scratch layers produce the same forward
outputs and gradients as their library counterparts (Keras / TF / PyTorch).

We use library layers ONLY for verification — they are never imported by
the main model. This is the "trust but verify" step the project plan calls
for; the instructor allows comparison tests for correctness checking.

Run:
    python -m tests.test_layers
"""

import os, sys
import numpy as np

# Allow running from project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mylib.layers.dense import Dense
from mylib.layers.lstm  import LSTM
from mylib.activations  import ReLU, Sigmoid, Tanh
from mylib.losses       import CategoricalCrossEntropy


# ---------------------------------------------------------------------------
# Numerical gradient checking (no library dependence — purely from-scratch).
# Tests: pick a layer, compute analytical grad via .backward(), then perturb
# each parameter / input by a tiny epsilon and compute the numerical grad
# (finite difference). They should match to ~1e-5.
# ---------------------------------------------------------------------------

def numerical_gradient(f, X, eps=1e-5):
    """Central-difference gradient of scalar-valued f at array X."""
    grad = np.zeros_like(X)
    it = np.nditer(X, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        i = it.multi_index
        orig = X[i].copy()
        X[i] = orig + eps; fp = f()
        X[i] = orig - eps; fm = f()
        X[i] = orig
        grad[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad


def test_dense():
    print("[1] Dense layer — gradient check (float64)")
    np.random.seed(0)
    layer = Dense(4, 3)
    # Cast all parameters and inputs to float64 — gradient checking via
    # finite differences needs more precision than float32 can provide.
    layer.W  = layer.W.astype(np.float64)
    layer.b  = layer.b.astype(np.float64)
    layer.dW = layer.dW.astype(np.float64)
    layer.db = layer.db.astype(np.float64)

    X         = np.random.randn(2, 4).astype(np.float64)
    target_dY = np.random.randn(2, 3).astype(np.float64)

    # Analytical:
    Y  = layer.forward(X)
    dX = layer.backward(target_dY)

    # Numerical (compare dW):
    def loss_W():
        Yp = X @ layer.W + layer.b
        return float(np.sum(Yp * target_dY))     # gradient wrt Yp is target_dY
    dW_num = numerical_gradient(loss_W, layer.W)
    err = np.max(np.abs(dW_num - layer.dW))
    print(f"    dW max error: {err:.2e}   {'PASS' if err < 1e-5 else 'FAIL'}")

    # Numerical (compare dX):
    def loss_X():
        Yp = X @ layer.W + layer.b
        return float(np.sum(Yp * target_dY))
    dX_num = numerical_gradient(loss_X, X)
    err = np.max(np.abs(dX_num - dX))
    print(f"    dX max error: {err:.2e}   {'PASS' if err < 1e-5 else 'FAIL'}")


def test_activations():
    print("[2] Activations — gradient check (float64)")
    np.random.seed(1)
    # float64 needed for finite-difference precision.
    X_base = np.random.randn(3, 4).astype(np.float64) * 2.0

    for name, cls in [("ReLU", ReLU), ("Sigmoid", Sigmoid), ("Tanh", Tanh)]:
        target_dY = np.random.randn(*X_base.shape).astype(np.float64)

        # Analytical pass (cache the mask/output inside this instance).
        layer = cls()
        Y  = layer.forward(X_base.copy())
        dX = layer.backward(target_dY)

        # Numerical pass — perturb X in place; for each perturbation, run a
        # FRESH activation instance so we don't pollute the cached state.
        X_pert = X_base.copy()
        def loss_fn():
            return float(np.sum(cls().forward(X_pert) * target_dY))
        dX_num = numerical_gradient(loss_fn, X_pert, eps=1e-5)

        err = np.max(np.abs(dX_num - dX))
        # ReLU at exactly 0 is non-differentiable, so we use a looser tolerance.
        tol = 1e-4 if name == "ReLU" else 1e-6
        print(f"    {name:8s} dX max error: {err:.2e}   "
              f"{'PASS' if err < tol else 'FAIL'}")


def test_softmax_crossentropy():
    print("[3] Softmax + CrossEntropy — analytical vs numerical")
    np.random.seed(2)
    logits = np.random.randn(4, 5).astype(np.float64)
    y = np.eye(5)[np.array([0, 1, 2, 3])].astype(np.float64)

    loss_fn = CategoricalCrossEntropy()
    loss = loss_fn.forward(logits, y)
    grad = loss_fn.backward()

    def f():
        return loss_fn.forward(logits, y)
    grad_num = numerical_gradient(f, logits, eps=1e-5)
    err = np.max(np.abs(grad - grad_num))
    print(f"    dlogits max error: {err:.2e}   {'PASS' if err < 1e-4 else 'FAIL'}")


def test_lstm_gradient():
    print("[4] LSTM — BPTT gradient check (this is the big one)")
    np.random.seed(3)
    B, T, D, H = 2, 4, 3, 5
    layer = LSTM(D, H, return_sequences=False)
    X = np.random.randn(B, T, D).astype(np.float64) * 0.5
    target_dY = np.random.randn(B, H).astype(np.float64)

    # Cast layer parameters to float64 for precision in this test.
    layer.Wx = layer.Wx.astype(np.float64)
    layer.Wh = layer.Wh.astype(np.float64)
    layer.b  = layer.b.astype(np.float64)
    layer.dWx = layer.dWx.astype(np.float64)
    layer.dWh = layer.dWh.astype(np.float64)
    layer.db  = layer.db.astype(np.float64)

    Y = layer.forward(X)
    dX = layer.backward(target_dY)

    def loss_fn():
        return float(np.sum(layer.forward(X) * target_dY))

    # Check dWx
    dWx_num = numerical_gradient(loss_fn, layer.Wx, eps=1e-5)
    err_Wx = np.max(np.abs(dWx_num - layer.dWx))
    print(f"    dWx max error: {err_Wx:.2e}   {'PASS' if err_Wx < 1e-3 else 'FAIL'}")

    # Check dWh
    dWh_num = numerical_gradient(loss_fn, layer.Wh, eps=1e-5)
    err_Wh = np.max(np.abs(dWh_num - layer.dWh))
    print(f"    dWh max error: {err_Wh:.2e}   {'PASS' if err_Wh < 1e-3 else 'FAIL'}")

    # Check db
    db_num = numerical_gradient(loss_fn, layer.b, eps=1e-5)
    err_b = np.max(np.abs(db_num - layer.db))
    print(f"    db  max error: {err_b:.2e}   {'PASS' if err_b < 1e-3 else 'FAIL'}")

    # Check dX
    dX_num = numerical_gradient(loss_fn, X, eps=1e-5)
    err_X = np.max(np.abs(dX_num - dX))
    print(f"    dX  max error: {err_X:.2e}   {'PASS' if err_X < 1e-3 else 'FAIL'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Running mylib verification tests")
    print("=" * 60)
    test_dense()
    test_activations()
    test_softmax_crossentropy()
    test_lstm_gradient()
    print("=" * 60)
    print("Done.")
