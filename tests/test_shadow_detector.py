"""Candidate 3 shadow detector arithmetic, synthetic vectors."""
import numpy as np
import pytest

from shieldcall.fusion.shadow_detector import ShadowDetector

DET = ShadowDetector()
W = DET.w


def _ssl_for_expert_z(z):
    """ssl vector whose expert score standardises to z.

    Expert score is ((ssl-mu)/sd) dot coef + intercept, so moving
    ssl along sd*coef by alpha moves the score by alpha*|coef|^2.
    """
    target = float(W["expert_bona_mu"][0]) + z * float(
        W["expert_bona_sd"][0])
    alpha = (target - float(W["expert_intercept"][0])) / float(
        W["expert_coef"] @ W["expert_coef"])
    return W["expert_mu"] + alpha * W["expert_sd"] * W["expert_coef"]


def _zeros(n=1):
    return (np.zeros((n, 6144)), np.zeros((n, 28)),
            np.zeros((n, 330)))


def test_score_shape_batch_and_single():
    ssl, pros, feats = _zeros(3)
    out = DET.score(ssl, pros, feats)
    assert out.shape == (3,)
    assert np.all(np.isfinite(out))
    single = DET.score(ssl[0], pros[0], feats[0])
    assert single.shape == (1,)
    assert single[0] == pytest.approx(out[0])


def test_bad_shapes_raise():
    ssl, pros, feats = _zeros()
    with pytest.raises(ValueError):
        DET.score(ssl[:, :100], pros, feats)
    with pytest.raises(ValueError):
        DET.score(ssl, pros, np.zeros((2, 330)))


def test_expert_suppression_fires_at_high_z():
    ssl = _ssl_for_expert_z(6.0)[None, :]
    _, pros, feats = _zeros()
    c = DET.score_components(ssl, pros, feats)
    assert c["expert_z"][0] == pytest.approx(6.0, abs=1e-6)
    assert c["suppress_gate"][0] > 0.99
    # Score sits on the expert term 3*z-4, v2safe suppressed.
    assert c["score"][0] == pytest.approx(3.0 * 6.0 - 4.0, abs=0.05)


def test_expert_suppression_quiet_at_low_z():
    ssl = _ssl_for_expert_z(-2.0)[None, :]
    _, pros, feats = _zeros()
    c = DET.score_components(ssl, pros, feats)
    assert c["expert_z"][0] == pytest.approx(-2.0, abs=1e-6)
    assert c["suppress_gate"][0] < 0.001
    assert c["score"][0] == pytest.approx(c["v2safe"][0], abs=0.01)


def test_suppress_gate_midpoint_at_frozen_t():
    t = float(W["suppress_t"][0])
    assert t == pytest.approx(2.75)
    ssl = _ssl_for_expert_z(t)[None, :]
    _, pros, feats = _zeros()
    c = DET.score_components(ssl, pros, feats)
    assert c["suppress_gate"][0] == pytest.approx(0.5, abs=1e-6)
    expect = 0.5 * c["v2safe"][0] + 0.5 * (3.0 * t - 4.0)
    assert c["score"][0] == pytest.approx(expect, abs=1e-6)


def test_family_gate_closes_far_from_base_mean():
    # Zero vectors put b0p far from its dev mean, gate near closed.
    ssl, pros, feats = _zeros()
    c = DET.score_components(ssl, pros, feats)
    assert 0.0 <= c["family_gate"][0] <= 1.0
    za = abs((c["b0p"][0] - float(W["stacker_mu_b"][0]))
             / float(W["stacker_sd_b"][0]))
    expect = 1.0 / (1.0 + np.exp((za - float(W["gate_a"][0])) / 0.5))
    assert c["family_gate"][0] == pytest.approx(expect)
    assert float(W["gate_a"][0]) == pytest.approx(0.5)
