"""From-scratch integer quantizer: symmetric and asymmetric, INT8 / INT4,
per-tensor, per-channel (per row) or per-group granularity.

  symmetric : q = round(x / s),            s = max|x| / (2^(b-1) - 1),   range [-qmax, qmax]
  asymmetric: q = round(x / s) + z,        s = (max - min) / (2^b - 1),  range [0, 2^b - 1]
              x_hat = (q - z) * s          zero is always exactly representable
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QTensor:
    q: np.ndarray  # integer codes, shape (n_groups, group_len)
    scale: np.ndarray  # (n_groups, 1)
    zero_point: np.ndarray | None  # None for symmetric
    shape: tuple
    bits: int
    symmetric: bool


def _grouped(x: np.ndarray, granularity: str, group_size: int | None) -> np.ndarray:
    if granularity == "tensor":
        return x.reshape(1, -1)
    if granularity == "channel":
        return x.reshape(x.shape[0], -1)
    if granularity == "group":
        if not group_size or x.size % group_size:
            raise ValueError("group granularity needs a group_size that divides x.size")
        return x.reshape(-1, group_size)
    raise ValueError(f"unknown granularity {granularity!r}")


def quantize(
    x: np.ndarray, bits: int = 8, symmetric: bool = True, granularity: str = "tensor", group_size: int | None = None
) -> QTensor:
    x = np.asarray(x, dtype=np.float32)
    g = _grouped(x, granularity, group_size)
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = np.abs(g).max(axis=1, keepdims=True) / qmax
        scale = np.where(scale == 0, 1.0, scale)
        q = np.clip(np.round(g / scale), -qmax, qmax).astype(np.int8)
        return QTensor(q, scale, None, x.shape, bits, True)
    qmax = 2**bits - 1
    lo = np.minimum(g.min(axis=1, keepdims=True), 0.0)  # keep 0 representable
    hi = np.maximum(g.max(axis=1, keepdims=True), 0.0)
    scale = (hi - lo) / qmax
    scale = np.where(scale == 0, 1.0, scale)
    zp = np.clip(np.round(-lo / scale), 0, qmax)
    q = np.clip(np.round(g / scale) + zp, 0, qmax).astype(np.uint8)
    return QTensor(q, scale, zp, x.shape, bits, False)


def dequantize(t: QTensor) -> np.ndarray:
    if t.symmetric:
        return (t.q.astype(np.float32) * t.scale).reshape(t.shape)
    return ((t.q.astype(np.float32) - t.zero_point) * t.scale).reshape(t.shape)


def pack_int4(codes: np.ndarray) -> np.ndarray:
    """Pack unsigned 4-bit codes (0..15) two per byte. For symmetric codes add 8 first."""
    flat = codes.reshape(-1).astype(np.uint8)
    if flat.size % 2:
        flat = np.append(flat, 0)
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)


def unpack_int4(packed: np.ndarray, n: int) -> np.ndarray:
    out = np.empty(packed.size * 2, dtype=np.uint8)
    out[0::2] = packed & 0x0F
    out[1::2] = packed >> 4
    return out[:n]


def error_report(x: np.ndarray, x_hat: np.ndarray) -> dict:
    err = x - x_hat
    mse = float(np.mean(err**2))
    sig = float(np.mean(x**2))
    return dict(
        mse=mse,
        max_abs_err=float(np.abs(err).max()),
        sqnr_db=float(10 * np.log10(sig / mse)) if mse > 0 else float("inf"),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    w = rng.standard_normal((256, 256)).astype(np.float32)
    w[0, 0] = 25.0  # one outlier: the reason group-wise quantization exists
    print(f"{'config':34s} {'MSE':>10s} {'SQNR dB':>9s}")
    for bits in (8, 4):
        for sym in (True, False):
            for gran, gs in (("tensor", None), ("channel", None), ("group", 32)):
                r = error_report(w, dequantize(quantize(w, bits, sym, gran, gs)))
                name = f"int{bits} {'sym ' if sym else 'asym'} {gran}{'/' + str(gs) if gs else ''}"
                print(f"{name:34s} {r['mse']:10.5f} {r['sqnr_db']:9.2f}")
