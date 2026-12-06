"""The fast skew/kurtosis in shieldcall.acoustic.features (ADR-028).

It replaces scipy.stats.skew and kurtosis on the per-frame hot path,
so it must give the same numbers bit for bit on the inputs the
scorer sees (float32 and float64, frame-sized and spectrum-sized),
and the same nan on constant input.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import kurtosis, skew

from shieldcall.acoustic.features import skew_kurtosis


def _same(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [4, 40, 80, 129, 256])
def test_matches_scipy_bit_for_bit(dtype, n):
    rng = np.random.default_rng(n)
    for trial in range(200):
        scale = 10.0 ** rng.uniform(-4, 2)
        x = (scale * rng.standard_t(3 + trial % 7, size=n) + rng.normal()).astype(dtype)
        sk, ku = skew_kurtosis(x)
        assert _same(sk, float(skew(x))), (dtype, n, trial)
        assert _same(ku, float(kurtosis(x))), (dtype, n, trial)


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
        assert _same(sk, float(skew(log_mag)))
        assert _same(ku, float(kurtosis(log_mag)))
