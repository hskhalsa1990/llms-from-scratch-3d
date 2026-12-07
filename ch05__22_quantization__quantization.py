# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
#
# Bonus: weight quantization basics in plain NumPy
# (absmax int8, per-channel scales, group-wise int4, error metrics).

import numpy as np


def quantize_absmax(w, bits=8, axis=None):
    """Symmetric quantization. axis=None: one scale; axis=k: scale per slice along k."""
    w = np.asarray(w, dtype=np.float64)
    qmax = 2 ** (bits - 1) - 1
    amax = np.max(np.abs(w), axis=axis, keepdims=axis is not None)
    scale = np.where(amax == 0, 1.0, amax / qmax)
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
    return q, scale


def dequantize(q, scale):
    return q.astype(np.float64) * scale


def quantize_groupwise(w, group_size=32, bits=4):
    """Group-wise symmetric quantization along the last axis."""
    w = np.asarray(w, dtype=np.float64)
    if w.shape[-1] % group_size:
        raise ValueError("last dimension must be divisible by group_size")
    g = w.reshape(*w.shape[:-1], -1, group_size)
    q, scale = quantize_absmax(g, bits=bits, axis=-1)
    return q, scale


def dequantize_groupwise(q, scale):
    g = dequantize(q, scale)
    return g.reshape(*g.shape[:-2], -1)


def pack_int4(q):
    """Pack signed int4 values (-8..7) two per byte; length must be even."""
    u = (np.asarray(q).ravel().astype(np.int16) & 0xF).astype(np.uint8)
    if u.size % 2:
        raise ValueError("need an even number of values")
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8)


def unpack_int4(packed):
    lo = (packed & 0xF).astype(np.int16)
    hi = (packed >> 4).astype(np.int16)
    out = np.empty(packed.size * 2, dtype=np.int16)
    out[0::2], out[1::2] = lo, hi
    return np.where(out > 7, out - 16, out).astype(np.int8)


def quantization_error(w, w_hat):
    w, w_hat = np.asarray(w, dtype=np.float64), np.asarray(w_hat, dtype=np.float64)
    mse = float(np.mean((w - w_hat) ** 2))
    return {"mse": mse, "max_abs": float(np.max(np.abs(w - w_hat)))}
