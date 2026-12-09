import numpy as np
import pytest

from llmbench.scratch.quant import dequantize, error_report, pack_int4, quantize, unpack_int4


@pytest.fixture
def w():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 64)).astype(np.float32)
    x[0, 0] = 20.0  # outlier
    return x


def test_int8_roundtrip_error_is_small(w):
    for sym in (True, False):
        # per-tensor with a 20.0 outlier stretches the scale, so ~27 dB is the honest expectation
        assert error_report(w, dequantize(quantize(w, 8, sym)))["sqnr_db"] > 25
        # per-group isolates the outlier and recovers most of the precision
        assert error_report(w, dequantize(quantize(w, 8, sym, "group", 32)))["sqnr_db"] > 38


def test_int8_beats_int4(w):
    e8 = error_report(w, dequantize(quantize(w, 8, True)))["mse"]
    e4 = error_report(w, dequantize(quantize(w, 4, True)))["mse"]
    assert e8 < e4


def test_group_quant_beats_per_tensor_with_outlier(w):
    e_t = error_report(w, dequantize(quantize(w, 4, True, "tensor")))["mse"]
    e_g = error_report(w, dequantize(quantize(w, 4, True, "group", 32)))["mse"]
    assert e_g < e_t


def test_asymmetric_is_better_on_skewed_data():
    x = np.random.default_rng(1).uniform(0, 6, size=(32, 32)).astype(np.float32)  # all positive
    e_sym = error_report(x, dequantize(quantize(x, 4, True)))["mse"]
    e_asym = error_report(x, dequantize(quantize(x, 4, False)))["mse"]
    assert e_asym < e_sym


def test_zero_is_exactly_representable_in_asymmetric():
    x = np.array([[0.0, 1.0, 2.5, 6.0]], dtype=np.float32)
    assert dequantize(quantize(x, 8, False))[0, 0] == 0.0


def test_int4_pack_roundtrip():
    codes = np.random.default_rng(2).integers(0, 16, size=101).astype(np.uint8)
    assert np.array_equal(unpack_int4(pack_int4(codes), 101), codes)
    assert pack_int4(codes).size == 51
