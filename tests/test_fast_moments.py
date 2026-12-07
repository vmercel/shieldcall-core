"""The fast skew/kurtosis in shieldcall.acoustic.features (ADR-028).

It replaces scipy.stats.skew and kurtosis on the per-frame hot path,
so it must give the same numbers to rounding on the inputs the scorer
sees (float32 and float64, frame-sized and spectrum-sized), and the
same nan on constant input. Bit-for-bit equality holds on scipy 1.18
but not on 1.15, whose own result differs from 1.18's in the last few
float32 digits, so the bound is a few units in the last place: the
same size as scipy's own change between versions.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import kurtosis, skew

from shieldcall.acoustic.features import skew_kurtosis


# A few units in the last place of the input dtype, relative to the
# value, with an absolute floor for values near zero.
_TOL = {np.dtype(np.float32): (1e-5, 1e-6), np.dtype(np.float64): (1e-12, 1e-13)}


def _same(a: float, b: float, dtype=np.float64) -> bool:
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    rtol, atol = _TOL[np.dtype(dtype)]
    return abs(a - b) <= atol + rtol * abs(b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [4, 40, 80, 129, 256])
def test_matches_scipy_to_rounding(dtype, n):
    rng = np.random.default_rng(n)
    for trial in range(200):
        scale = 10.0 ** rng.uniform(-4, 2)
        x = (scale * rng.standard_t(3 + trial % 7, size=n) + rng.normal()).astype(dtype)
        sk, ku = skew_kurtosis(x)
        assert _same(sk, float(skew(x)), dtype), (dtype, n, trial)
        assert _same(ku, float(kurtosis(x)), dtype), (dtype, n, trial)


def test_constant_input_is_nan_like_scipy():
    for x in (np.full(40, 0.25, np.float32), np.zeros(40), np.full(10, -3.0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = (float(skew(x)), float(kurtosis(x)))
        got = skew_kurtosis(x)
        assert _same(got[0], ref[0]) and _same(got[1], ref[1])


def test_log_spectrum_shapes_match():
    rng = np.random.default_rng(7)
    for _ in range(100):
        frame = rng.standard_normal(80).astype(np.float32)
        log_mag = np.log(np.abs(np.fft.rfft(frame * np.hanning(80))) + 1e-8)
        sk, ku = skew_kurtosis(log_mag)
        assert _same(sk, float(skew(log_mag)), log_mag.dtype)
        assert _same(ku, float(kurtosis(log_mag)), log_mag.dtype)
