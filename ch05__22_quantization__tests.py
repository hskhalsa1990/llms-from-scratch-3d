# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import numpy as np

from quantization import (dequantize, dequantize_groupwise, pack_int4,
                          quantization_error, quantize_absmax,
                          quantize_groupwise, unpack_int4)


def test_int8_error_bounded_by_half_step():
    w = np.random.default_rng(0).normal(size=(16, 16))
    q, s = quantize_absmax(w, 8)
    assert np.abs(w - dequantize(q, s)).max() <= s / 2 + 1e-12


def test_per_channel_beats_per_tensor_with_outlier_row():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(8, 64))
    w[0] *= 50
    e_tensor = quantization_error(w, dequantize(*quantize_absmax(w, 8)))["mse"]
    e_chan = quantization_error(w, dequantize(*quantize_absmax(w, 8, axis=1)))["mse"]
    assert e_chan < e_tensor


def test_zero_tensor_is_safe():
    q, s = quantize_absmax(np.zeros((4, 4)))
    assert (q == 0).all() and np.isfinite(s).all()


def test_groupwise_shapes_and_roundtrip():
    w = np.random.default_rng(2).normal(size=(4, 64))
    q, s = quantize_groupwise(w, 16, 4)
    assert q.shape == (4, 4, 16) and s.shape == (4, 4, 1)
    assert dequantize_groupwise(q, s).shape == w.shape
    assert q.min() >= -7 and q.max() <= 7


def test_int4_pack_unpack_roundtrip():
    q = np.array([-7, -1, 0, 3, 7, -8, 5, 2], dtype=np.int8)
    packed = pack_int4(q)
    assert packed.size == 4
    assert (unpack_int4(packed) == q).all()


def test_more_bits_less_error():
    w = np.random.default_rng(3).normal(size=(32, 32))
    e4 = quantization_error(w, dequantize(*quantize_absmax(w, 4)))["mse"]
    e8 = quantization_error(w, dequantize(*quantize_absmax(w, 8)))["mse"]
    assert e8 < e4
