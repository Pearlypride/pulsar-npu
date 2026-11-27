# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Self-checks of the PE golden model against independent NumPy arithmetic."""
import numpy as np
import pytest

from pulsar.golden.pe import PEInputs, PEModel, mac, signed_range, wrap_signed


@pytest.mark.parametrize("bits", [8, 16, 32])
def test_wrap_signed_matches_numpy(bits):
    dtype = {8: np.int8, 16: np.int16, 32: np.int32}[bits]
    rng = np.random.default_rng(0)
    xs = rng.integers(-(1 << 40), 1 << 40, size=2000, dtype=np.int64)
    expected = xs.astype(dtype).astype(np.int64)  # numpy casts wrap modulo 2**bits
    assert [wrap_signed(int(x), bits) for x in xs] == expected.tolist()


def test_mac_exhaustive_int8_products():
    a = np.arange(-128, 128, dtype=np.int64)
    prod = np.outer(a, a)  # every INT8 x INT8 product
    assert prod.min() == -16256 and prod.max() == 16384
    for psum in (0, 1, -1, 2**31 - 1, -(2**31), 123456789):
        expected = (psum + prod).astype(np.int32).astype(np.int64)  # INT32 wrap
        got = np.vectorize(lambda x, y: mac(psum, int(x), int(y), 32))(a[:, None], a[None, :])
        np.testing.assert_array_equal(got, expected)


def test_flip_uses_shadow_weight_in_same_cycle():
    m = PEModel()
    m.step(PEInputs(w_shift=True, w=-128))                         # shadow = -128
    m.step(PEInputs(a_valid=True, a_flip=True, a=-128, psum=5))    # uses -128 now
    assert m.outputs().psum == 5 + 16384
    assert m.w_active_q == -128 and m.outputs().a_flip
    m.step(PEInputs(w_shift=True, w=3, a_valid=True, a=2, psum=0))  # shift doesn't disturb active
    assert m.outputs().psum == -256 and m.w_shadow_q == 3


def test_flip_without_valid_is_ignored():
    m = PEModel()
    m.step(PEInputs(w_shift=True, w=7))
    m.step(PEInputs(a_flip=True))
    assert m.w_active_q is None and not m.outputs().a_flip


def test_invalid_activation_passes_psum_through():
    m = PEModel()
    m.step(PEInputs(a_valid=False, a=100, psum=-42))
    assert m.outputs().psum == -42


def test_unknown_weight_gives_unknown_psum():
    m = PEModel()
    m.step(PEInputs(a_valid=True, a=1, psum=0))
    assert m.outputs().psum is None


def test_accumulator_wraps():
    m = PEModel(in_w=8, acc_w=16)
    m.step(PEInputs(w_shift=True, w=127))
    m.step(PEInputs(a_valid=True, a_flip=True, a=127, psum=32767))
    assert m.outputs().psum == wrap_signed(32767 + 127 * 127, 16)


def test_reset_clears_control_but_not_datapath():
    m = PEModel()
    m.step(PEInputs(w_shift=True, w=9, a_valid=True, a=4, psum=1), rst=True)
    o = m.outputs()
    assert not o.a_valid and not o.a_flip
    assert o.a == 4 and o.w == 9


def test_rejects_out_of_range_inputs():
    m = PEModel(in_w=4, acc_w=8)
    assert list(signed_range(4)) == list(range(-8, 8))
    with pytest.raises(ValueError):
        m.step(PEInputs(a=8))
    with pytest.raises(ValueError):
        PEModel(in_w=8, acc_w=15)
