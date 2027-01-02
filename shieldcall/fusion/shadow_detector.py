"""Shadow detector, candidate 3. Numpy only, no pipeline wiring.

Ported 2027-01-02 from shieldcall-superior loop/detector2 model.py
and candidate3.npz. Gate G1 numbers and limits are in ADR-057.
Production default is unchanged. Nothing in the live decision path
imports this module. Adoption gate is matched field calls with
known ground truth, per ADR-057.

Inputs per clip, all from the same trimmed waveform:
  ssl    (6144,) wav2vec2-base layers 1 to 4, mean and std pooling
         per layer, concatenated layer order 1,2,3,4.
         Wave prep: silence trim -40 dB, cap 4 s, per-clip z-norm.
  pros   (28,) Dec 24 prosody vector. Index 9 is voiced_fraction.
  feats  (330,) hand feature vector. Only LFCC and spectral shape
         columns are used. Column indices sit in the weights file.

Score form, frozen:
  score = (1-g) * v2safe + g * (3 * z - 4)
  g = sigmoid((z - 2.75) / 0.5)
z is the modern expert score, standardised by bona fide dev mean
and sd. v2safe is the gated stacker: B0P base (B0 pooled logistic
fused with the prosody logistic) plus LFCC and spectral shape
family logistics, family term scaled by a gate that closes when
the base score sits far from its dev mean. Higher means spoof.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

DEFAULT_WEIGHTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "weights", "candidate3.npz")

SSL_DIM = 6144
PROS_DIM = 28
FEATS_DIM = 330


def _lr(mu, sd, coef, intercept, x):
    return ((x - mu) / sd) @ coef + intercept


def _as_batch(name, value, dim):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"{name} must have shape (n, {dim}) or ({dim},), "
                         f"got {arr.shape}")
    return arr


class ShadowDetector:
    """Candidate 3 scoring from precomputed feature vectors.

    Feature extraction (wav2vec2 forward, prosody, hand features)
    stays with the caller. This class is the frozen arithmetic.
    """

    name = "shadow_detector_candidate3"

    def __init__(self, weights_path: Optional[str] = None):
        self.weights_path = weights_path or DEFAULT_WEIGHTS
        self.w = dict(np.load(self.weights_path))

    def score_components(self, ssl, pros, feats) -> Dict[str, np.ndarray]:
        w = self.w
        ssl = _as_batch("ssl", ssl, SSL_DIM)
        pros = _as_batch("pros", pros, PROS_DIM)
        feats = _as_batch("feats", feats, FEATS_DIM)
        n = ssl.shape[0]
        if pros.shape[0] != n or feats.shape[0] != n:
            raise ValueError("ssl, pros and feats row counts differ")

        b0 = _lr(w["b0_mu"], w["b0_sd"], w["b0_coef"],
                 float(w["b0_intercept"][0]), ssl)
        zp = np.clip((pros - w["prosody_mu"]) / w["prosody_sd"], -8, 8)
        pros_score = zp @ w["prosody_coef"] + float(
            w["prosody_intercept"][0])
        rel = np.clip(pros[:, 9] / 0.5, 0.2, 1.0)
        d1 = (b0 - float(w["b0p_mu_s"][0])) / float(w["b0p_sd_s"][0])
        d2 = ((pros_score - float(w["b0p_mu_p"][0]))
              / float(w["b0p_sd_p"][0]) * rel)
        b0p = (w["b0p_coef"][0] * d1 + w["b0p_coef"][1] * d2
               + float(w["b0p_intercept"][0]))

        fam_scores = []
        for fam in ("lfcc", "spectral_shape"):
            cols = w[f"fam_{fam}_cols"]
            fam_scores.append(_lr(
                w[f"fam_{fam}_mu"], w[f"fam_{fam}_sd"],
                w[f"fam_{fam}_coef"],
                float(w[f"fam_{fam}_intercept"][0]), feats[:, cols]))

        a = np.column_stack([b0p] + fam_scores)
        zs = (a - w["stacker_scaler_mu"]) / w["stacker_scaler_sd"]
        coef = w["stacker_coef"]
        base_term = float(w["stacker_intercept"][0]) + zs[:, 0] * coef[0]
        fam_term = zs[:, 1:] @ coef[1:]
        za = np.abs((b0p - float(w["stacker_mu_b"][0]))
                    / float(w["stacker_sd_b"][0]))
        family_gate = 1.0 / (1.0 + np.exp(
            (za - float(w["gate_a"][0])) / 0.5))
        v2safe = base_term + family_gate * fam_term

        expert = _lr(w["expert_mu"], w["expert_sd"], w["expert_coef"],
                     float(w["expert_intercept"][0]), ssl)
        expert_z = ((expert - float(w["expert_bona_mu"][0]))
                    / float(w["expert_bona_sd"][0]))
        suppress_gate = 1.0 / (1.0 + np.exp(
            -(expert_z - float(w["suppress_t"][0])) / 0.5))
        expert_term = (float(w["suppress_a"][0]) * expert_z
                       + float(w["suppress_b"][0]))
        score = (1.0 - suppress_gate) * v2safe + suppress_gate * expert_term
        return {
            "score": score,
            "v2safe": v2safe,
            "b0p": b0p,
            "family_gate": family_gate,
            "expert_z": expert_z,
            "suppress_gate": suppress_gate,
            "expert_term": expert_term,
        }

    def score(self, ssl, pros, feats) -> np.ndarray:
        """Spoof score per clip, shape (n,). Higher means spoof."""
        return self.score_components(ssl, pros, feats)["score"]
