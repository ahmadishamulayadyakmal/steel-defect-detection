"""A compact U-Net-style encoder/decoder in pure NumPy.

Convolutions use an im2col view (no Python loops over pixels), so training a
few hundred 48x48 synthetic images on a CPU is fast. Backpropagation is
written by hand and is covered by a finite-difference gradient check in the
test suite. There is no torch / TensorFlow dependency.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .data import NUM_CLASSES


# ---------------------------------------------------------------------------
# Layer primitives: each (forward, backward) pair is the exact analytic
# gradient of its forward operation.
# ---------------------------------------------------------------------------

def _conv_forward(x, w, b):
    """x (C,H,W), w (F,C,kh,kw), b (F,) -> out (F,H,W), plus backward cache."""
    c, h, width = x.shape
    f, _, kh, kw = w.shape
    pad = kh // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = sliding_window_view(xp, (kh, kw), axis=(1, 2))  # (C,H,W,kh,kw)
    cols = win.transpose(1, 2, 0, 3, 4).reshape(h * width, c * kh * kw)
    wf = w.reshape(f, c * kh * kw)
    out = (cols @ wf.T + b).T.reshape(f, h, width)
    return out, (xp, cols, wf, h, width, kh, kw)


def _conv_backward(dout, cache):
    xp, cols, wf, h, width, kh, kw = cache
    f = dout.shape[0]
    dflat = dout.transpose(1, 2, 0).reshape(h * width, f)
    dw = (dflat.T @ cols).reshape(wf.shape[0], xp.shape[0], kh, kw)
    db = dflat.sum(axis=0)
    dwin_flat = dflat @ wf
    dwin = dwin_flat.reshape(h, width, xp.shape[0], kh, kw).transpose(2, 0, 1, 3, 4)
    dxp = np.zeros_like(xp)
    for u in range(kh):
        for v in range(kw):
            dxp[:, u:u + h, v:v + width] += dwin[:, :, :, u, v]
    pad = kh // 2
    dx = dxp[:, pad:pad + h, pad:pad + width]
    return dx, dw, db


def _maxpool_forward(x):
    """(C,H,W) -> (C,H/2,W/2); stores argmax index for exact backward."""
    c, h, width = x.shape
    hh, hw = h // 2, width // 2
    blocks = x.reshape(c, hh, 2, hw, 2).transpose(0, 1, 3, 2, 4).reshape(c, hh, hw, 4)
    idx = blocks.argmax(axis=3)
    out = blocks.max(axis=3)
    return out, (idx, c, h, width, hh, hw)


def _maxpool_backward(dout, cache):
    idx, c, h, width, hh, hw = cache
    dblocks = np.zeros((c, hh, hw, 4), dtype=dout.dtype)
    np.put_along_axis(dblocks, idx[..., None], dout[..., None], axis=3)
    # blocks[c,i,j,2*di+dj] corresponds to x[c,2*i+di,2*j+dj]; split the
    # last axis back into (di,dj) before undoing the forward transpose.
    return dblocks.reshape(c, hh, hw, 2, 2).transpose(0, 1, 3, 2, 4).reshape(c, h, width)


def _upsample_forward(x):
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


def _upsample_backward(dout):
    c, h, width = dout.shape
    return dout.reshape(c, h // 2, 2, width // 2, 2).sum(axis=(2, 4))


def softmax_cross_entropy(logits, labels):
    """Per-pixel multiclass CE. Returns (mean loss, dlogits)."""
    z = logits - logits.max(axis=0, keepdims=True)
    exp_z = np.exp(z)
    probs = exp_z / exp_z.sum(axis=0, keepdims=True)
    _, h, width = logits.shape
    yy, xx = np.indices((h, width))
    loss = float(-np.log(probs[labels, yy, xx] + 1e-12).mean())
    dlogits = probs
    dlogits[labels, yy, xx] -= 1.0
    dlogits /= h * width
    return loss, dlogits


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TinyUNet:
    """Two-level U-Net: 1 -> 8 -> 16 -> bottleneck -> 8 -> 8 -> classes."""

    def __init__(self, seed=0, num_classes=NUM_CLASSES, base=8):
        self.num_classes = num_classes
        self.rng = np.random.default_rng(seed)
        b = base
        # weight layout is (out_channels, in_channels, kh, kw)
        shapes = {
            "conv1": (b, 1, 3, 3),
            "conv2": (2 * b, b, 3, 3),
            "conv3": (2 * b, 2 * b, 3, 3),
            "conv4": (b, 4 * b, 3, 3),
            "conv5": (b, 2 * b, 3, 3),
            "conv6": (num_classes, b, 1, 1),
        }
        self.params = {}
        for name, shape in shapes.items():
            fan_in = np.prod(shape[1:])
            scale = np.sqrt(2.0 / fan_in) if name != "conv6" else 0.01
            self.params[f"{name}.w"] = self.rng.normal(0, scale, shape).astype(np.float32)
            self.params[f"{name}.b"] = np.zeros(shape[0], dtype=np.float32)
        self.velocities = {k: np.zeros_like(v) for k, v in self.params.items()}

    # -- forward / backward ---------------------------------------------------

    def forward(self, x):
        p = self.params
        c1, ca = _conv_forward(x, p["conv1.w"], p["conv1.b"])
        a1 = np.maximum(c1, 0)
        m1, ma = _maxpool_forward(a1)
        c2, ca2 = _conv_forward(m1, p["conv2.w"], p["conv2.b"])
        a2 = np.maximum(c2, 0)
        m2, ma2 = _maxpool_forward(a2)
        c3, ca3 = _conv_forward(m2, p["conv3.w"], p["conv3.b"])
        a3 = np.maximum(c3, 0)
        u2 = _upsample_forward(a3)
        cat2 = np.concatenate([u2, a2], axis=0)
        c4, ca4 = _conv_forward(cat2, p["conv4.w"], p["conv4.b"])
        a4 = np.maximum(c4, 0)
        u1 = _upsample_forward(a4)
        cat1 = np.concatenate([u1, a1], axis=0)
        c5, ca5 = _conv_forward(cat1, p["conv5.w"], p["conv5.b"])
        a5 = np.maximum(c5, 0)
        logits, ca6 = _conv_forward(a5, p["conv6.w"], p["conv6.b"])
        cache = (x, ca, a1, ma, ca2, a2, ma2, ca3, a3, ca4, a4, ca5, a5, ca6)
        return logits, cache

    def backward(self, dlogits, cache):
        x, ca, a1, ma, ca2, a2, ma2, ca3, a3, ca4, a4, ca5, a5, ca6 = cache
        p = self.params
        g = {}

        dx5, g["conv6.w"], g["conv6.b"] = _conv_backward(dlogits, ca6)
        da5 = dx5 * (a5 > 0)
        dx4, g["conv5.w"], g["conv5.b"] = _conv_backward(da5, ca5)
        du1, da1_skip = dx4[:a1.shape[0]], dx4[a1.shape[0]:]
        da4 = _upsample_backward(du1) * (a4 > 0)
        dx3, g["conv4.w"], g["conv4.b"] = _conv_backward(da4, ca4)
        du2, da2_skip = dx3[:a2.shape[0]], dx3[a2.shape[0]:]
        da3 = _upsample_backward(du2) * (a3 > 0)
        dx2, g["conv3.w"], g["conv3.b"] = _conv_backward(da3, ca3)
        dm2 = _maxpool_backward(dx2, ma2)
        da2 = dm2 * (a2 > 0) + da2_skip
        dx1, g["conv2.w"], g["conv2.b"] = _conv_backward(da2, ca2)
        dm1 = _maxpool_backward(dx1, ma)
        da1 = dm1 * (a1 > 0) + da1_skip
        _, g["conv1.w"], g["conv1.b"] = _conv_backward(da1, ca)
        return g

    # -- optimisation ---------------------------------------------------------

    def update(self, grads, lr=0.02, momentum=0.9):
        for key, value in self.params.items():
            self.velocities[key] = momentum * self.velocities[key] - lr * grads[key]
            value += self.velocities[key]


def new_grad_accumulator(model):
    return {k: np.zeros_like(v) for k, v in model.params.items()}


def add_gradients(accumulator, grads):
    for key in accumulator:
        accumulator[key] += grads[key]
    return accumulator
