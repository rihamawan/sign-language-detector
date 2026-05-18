"""
LSTM (Long Short-Term Memory) layer — implemented from scratch with full
Backpropagation Through Time (BPTT).

Architecture (Hochreiter & Schmidhuber, 1997; simplified Graves-style):
-----------------------------------------------------------------------
At each time step t (input x_t, previous hidden h_{t-1}, previous cell c_{t-1}):

    i_t = sigmoid( x_t W_xi + h_{t-1} W_hi + b_i )    # input gate
    f_t = sigmoid( x_t W_xf + h_{t-1} W_hf + b_f )    # forget gate
    o_t = sigmoid( x_t W_xo + h_{t-1} W_ho + b_o )    # output gate
    g_t = tanh   ( x_t W_xg + h_{t-1} W_hg + b_g )    # candidate cell

    c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t                  # new cell state
    h_t = o_t ⊙ tanh(c_t)                            # new hidden state

For efficiency, the four gate weight matrices are stacked into single
big matrices Wx (input→all gates) and Wh (hidden→all gates).

    Wx  has shape (input_size,  4 * hidden_size)
    Wh  has shape (hidden_size, 4 * hidden_size)
    b   has shape (4 * hidden_size,)

We compute the combined pre-activation:
    z_t = x_t @ Wx + h_{t-1} @ Wh + b      shape (B, 4H)
then split into 4 chunks and apply the per-gate non-linearities.

Backward pass — BPTT
--------------------
We walk back from t = T-1 down to t = 0, propagating gradients into both
the hidden state and the cell state across time. Cached values at each
step: i, f, o, g, c_prev, c, h_prev, x.

Per-step gradient equations (let ds_x = dL/dx, etc.):

    dh_t       = dh_from_next + dh_from_above
    do_t       = dh_t ⊙ tanh(c_t)
    dc_t       = dc_from_next + dh_t ⊙ o_t ⊙ (1 - tanh(c_t)^2)
    df_t       = dc_t ⊙ c_{t-1}
    dc_{t-1}   = dc_t ⊙ f_t
    di_t       = dc_t ⊙ g_t
    dg_t       = dc_t ⊙ i_t

    # Backprop through non-linearities to get pre-activations dz:
    dz_i = di_t * i_t * (1 - i_t)        # sigmoid'
    dz_f = df_t * f_t * (1 - f_t)
    dz_o = do_t * o_t * (1 - o_t)
    dz_g = dg_t * (1 - g_t^2)             # tanh'

    dz   = concat([dz_i, dz_f, dz_o, dz_g])  shape (B, 4H)

    # Parameter gradients (accumulated across all time steps):
    dWx += x_t^T @ dz
    dWh += h_{t-1}^T @ dz
    db  += sum_over_batch(dz)

    # Gradients to previous time step and current input:
    dh_{t-1} = dz @ Wh^T
    dx_t     = dz @ Wx^T

Notes
-----
* If `return_sequences=False`, the caller only sees h at the last time step,
  but BPTT still happens for the full sequence.
* Bias for the forget gate is often initialized to +1.0 to encourage early
  remembering. We do that by default.
"""

import numpy as np
from mylib.initializers import xavier, zeros


def _sigmoid(x):
    # Numerically stable sigmoid.
    pos = x >= 0
    out = np.empty_like(x)
    out[pos]  = 1.0 / (1.0 + np.exp(-x[pos]))
    out[~pos] = np.exp(x[~pos]) / (1.0 + np.exp(x[~pos]))
    return out


class LSTM:
    """
    Many-to-one or many-to-many LSTM layer.

    Parameters
    ----------
    input_size : int
        Feature size of each time step's input vector.
    hidden_size : int
        Dimensionality of the hidden state h_t and cell state c_t.
    return_sequences : bool
        If True, forward returns the full (B, T, H) sequence. If False,
        returns only the last hidden state (B, H).
    forget_bias : float
        Initial value for the forget-gate bias. Default 1.0 (standard trick).
    """
    has_params = True

    def __init__(self, input_size, hidden_size,
                 return_sequences=False, forget_bias=1.0):
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences

        H = hidden_size

        # Stacked weight matrices: order along axis-1 is [i, f, o, g].
        self.Wx = xavier(input_size,  4 * H)
        self.Wh = xavier(hidden_size, 4 * H)
        self.b  = zeros(4 * H)

        # Set the forget gate's bias (gates 2nd slot [H:2H]) to forget_bias.
        self.b[H:2*H] = forget_bias

        # Gradient buffers.
        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.db  = np.zeros_like(self.b)

        self._cache = None

    # ---------- Sequential / optimizer interface ----------
    def params(self): return [self.Wx, self.Wh, self.b]
    def grads(self):  return [self.dWx, self.dWh, self.db]

    def zero_grad(self):
        self.dWx.fill(0.0); self.dWh.fill(0.0); self.db.fill(0.0)

    def assign_params(self, new_params):
        self.Wx[...] = new_params[0]
        self.Wh[...] = new_params[1]
        self.b[...]  = new_params[2]

    # ---------- Forward ----------
    def forward(self, X, training=True):
        """
        X : (B, T, D)   batch, time, feature
        Returns:
            (B, T, H) if return_sequences else (B, H)
        """
        B, T, D = X.shape
        H = self.hidden_size
        assert D == self.input_size, \
            f"LSTM input size mismatch: got {D}, expected {self.input_size}"

        h_prev = np.zeros((B, H), dtype=X.dtype)
        c_prev = np.zeros((B, H), dtype=X.dtype)

        # Caches needed for backward pass (one entry per time step).
        H_seq = np.zeros((B, T, H), dtype=X.dtype)
        C_seq = np.zeros((B, T, H), dtype=X.dtype)
        I_seq = np.zeros((B, T, H), dtype=X.dtype)
        F_seq = np.zeros((B, T, H), dtype=X.dtype)
        O_seq = np.zeros((B, T, H), dtype=X.dtype)
        G_seq = np.zeros((B, T, H), dtype=X.dtype)

        for t in range(T):
            xt = X[:, t, :]                              # (B, D)
            z  = xt @ self.Wx + h_prev @ self.Wh + self.b  # (B, 4H)

            zi, zf, zo, zg = (z[:, 0:H], z[:, H:2*H],
                              z[:, 2*H:3*H], z[:, 3*H:4*H])
            it = _sigmoid(zi)
            ft = _sigmoid(zf)
            ot = _sigmoid(zo)
            gt = np.tanh(zg)

            ct = ft * c_prev + it * gt
            ht = ot * np.tanh(ct)

            # Cache for backward.
            I_seq[:, t, :] = it
            F_seq[:, t, :] = ft
            O_seq[:, t, :] = ot
            G_seq[:, t, :] = gt
            C_seq[:, t, :] = ct
            H_seq[:, t, :] = ht

            h_prev, c_prev = ht, ct

        self._cache = dict(X=X, H=H_seq, C=C_seq,
                           I=I_seq, F=F_seq, O=O_seq, G=G_seq,
                           B=B, T=T, D=D, Hsz=H)

        if self.return_sequences:
            return H_seq
        else:
            return H_seq[:, -1, :]    # last time step

    # ---------- Backward (BPTT) ----------
    def backward(self, dY):
        """
        dY : either
            (B, T, H) if return_sequences=True
            (B, H)    if return_sequences=False  (gradient at last time step)
        Returns:
            dX : (B, T, D)   gradient flowing into the input sequence
        Also fills self.dWx, self.dWh, self.db (sums over all time steps).
        """
        c = self._cache
        X, Hs, Cs, Is, Fs, Os, Gs = (c["X"], c["H"], c["C"],
                                     c["I"], c["F"], c["O"], c["G"])
        B, T, D, H = c["B"], c["T"], c["D"], c["Hsz"]

        # If we returned only the last hidden state, expand dY to a full
        # zero sequence with dY placed at the final time step.
        if dY.ndim == 2:
            dH_full = np.zeros((B, T, H), dtype=X.dtype)
            dH_full[:, -1, :] = dY
            dY = dH_full

        dX = np.zeros_like(X)
        self.dWx.fill(0.0); self.dWh.fill(0.0); self.db.fill(0.0)

        dh_next = np.zeros((B, H), dtype=X.dtype)
        dc_next = np.zeros((B, H), dtype=X.dtype)

        for t in reversed(range(T)):
            xt = X[:, t, :]
            it, ft, ot, gt = Is[:, t, :], Fs[:, t, :], Os[:, t, :], Gs[:, t, :]
            ct = Cs[:, t, :]
            c_prev = Cs[:, t-1, :] if t > 0 else np.zeros_like(ct)
            h_prev = Hs[:, t-1, :] if t > 0 else np.zeros_like(ct)

            # Combine gradient flowing into this hidden state.
            dh = dY[:, t, :] + dh_next                              # (B, H)

            tanh_c = np.tanh(ct)
            do = dh * tanh_c
            # Gradient through the o⊙tanh(c) path back to c:
            dc = dc_next + dh * ot * (1.0 - tanh_c ** 2)            # (B, H)

            df = dc * c_prev
            di = dc * gt
            dg = dc * it
            dc_prev_local = dc * ft     # gradient that goes to c_{t-1}

            # Backprop through gate non-linearities (sigmoid' and tanh').
            dz_i = di * it * (1.0 - it)
            dz_f = df * ft * (1.0 - ft)
            dz_o = do * ot * (1.0 - ot)
            dz_g = dg * (1.0 - gt ** 2)

            # Concat in the same [i, f, o, g] order used in the forward pass.
            dz = np.concatenate([dz_i, dz_f, dz_o, dz_g], axis=1)    # (B, 4H)

            # Accumulate parameter gradients.
            self.dWx += xt.T @ dz
            self.dWh += h_prev.T @ dz
            self.db  += dz.sum(axis=0)

            # Gradient to previous time step's hidden state and to this input.
            dh_next = dz @ self.Wh.T
            dc_next = dc_prev_local
            dX[:, t, :] = dz @ self.Wx.T

        return dX

    def __repr__(self):
        return (f"LSTM(input={self.input_size}, hidden={self.hidden_size}, "
                f"return_sequences={self.return_sequences})")
