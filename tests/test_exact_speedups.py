"""Exact per-frame speedups (ADR-028 follow-up).

Each one must give the same numbers as the code it replaced: the
residual fingerprint computed once per frame and shared, cached Hann
windows, cached harmonic design matrices, and paired percentiles.
"""

from __future__ import annotations

import numpy as np

from shieldcall.acoustic import residual
from shieldcall.acoustic.features import extract_frame_features
from shieldcall.acoustic.residual import _harmonic_basis, extract_residual_fingerprint, hann
from shieldcall.acoustic.scorer import _strf_heuristic_synth_prob
from shieldcall.audio import vad


def _frames(n_frames: int = 60, n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 8000.0
    for i in range(n_frames):
        f0 = 90 + 5 * i
        x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 10))
        yield (0.2 * x + 0.02 * rng.standard_normal(n)).astype(np.float32)


def test_hann_matches_numpy_and_is_read_only():
    for n in (16, 200, 201, 256):
        assert np.array_equal(hann(n), np.hanning(n))
        assert np.array_equal(vad.hann(n), np.hanning(n))
        assert not hann(n).flags.writeable


def test_harmonic_basis_matches_the_inline_build():
    n, sr = 200, 8000
    t = np.arange(n) / sr
    for f0 in (sr / lag for lag in range(20, 134)):
        if not 60 <= f0 <= 400:
            continue
        cols = []
        for k in range(1, 9):
            freq = k * f0
            if freq >= sr / 2:
                break
            cols.append(np.cos(2 * np.pi * freq * t))
            cols.append(np.sin(2 * np.pi * freq * t))
        assert np.array_equal(_harmonic_basis(n, sr, float(f0), 8), np.column_stack(cols))


def test_shared_fingerprint_gives_identical_features_and_cue():
    for x in _frames():
        fp = extract_residual_fingerprint(x, 8000)
        assert np.array_equal(
            extract_frame_features(x, 8000, fingerprint=fp), extract_frame_features(x, 8000)
        )
        assert _strf_heuristic_synth_prob(x, 8000, fp=fp) == _strf_heuristic_synth_prob(x, 8000)


def test_paired_percentiles_equal_separate_calls():
    rng = np.random.default_rng(3)
    for _ in range(200):
        a = np.abs(rng.standard_normal(101)) + 1e-8
        p90, p10 = np.percentile(a, [90, 10])
        assert p90 == np.percentile(a, 90) and p10 == np.percentile(a, 10)
        q25, q75 = np.percentile(a, [25, 75])
        assert q25 == np.percentile(a, 25) and q75 == np.percentile(a, 75)


def test_fingerprint_unchanged_by_caching():
    # Run twice: the second pass hits every cache and must agree.
    first = [extract_residual_fingerprint(x, 8000).vector.copy() for x in _frames()]
    second = [extract_residual_fingerprint(x, 8000).vector for x in _frames()]
    for a, b in zip(first, second):
        assert np.array_equal(a, b)
    assert residual._harmonic_basis.cache_info().hits > 0
