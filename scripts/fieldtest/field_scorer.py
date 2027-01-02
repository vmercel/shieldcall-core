"""Frozen v9 field scorer. Harness scorer interface.

Ported 2027-01-02 from shieldcall-superior loop/field
field_scorer_v3.py, cut down to the one frozen setting that
passed gate G3: v2safe_w2. A 2 s rolling window, one score per
0.5 s chunk. Base B0P (wav2vec2-base layers 1 to 4 pooled
logistic fused with the prosody logistic), LFCC and spectral
shape family logistics beside it, gated stacker gate 0.5, Platt
map a 0.5448 b -1.1329 fit on transfer calibration chunks.
Frozen values in weights/frozen_field_config.json. Numbers and
limits in ADR-057. Shadow only, no live path uses this.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

WEIGHTS = os.path.join(HERE, "weights")


def frozen_policy_spec():
    """Warn policy spec paired with this scorer, frozen v9."""
    cfg = json.load(open(os.path.join(WEIGHTS, "frozen_field_config.json")))
    return cfg["calibration_result"]["spec"]


class FrozenFieldScorer:
    name = "frozen_v9"

    def __init__(self, threads=4):
        cfg = json.load(open(os.path.join(
            WEIGHTS, "frozen_field_config.json")))
        cs = cfg["chunk_scorer"]
        assert cs["name"] == "v2safe_w2"
        self.window_sec = float(cs["window_sec"])
        self.platt = cs["platt"]
        self.stacker = json.load(open(os.path.join(
            WEIGHTS, "fusion2_stackers.json")))["v2safe_w2"]
        self.fam_w = np.load(os.path.join(
            WEIGHTS, "fusion2_weights.npz"))
        self.fusion = json.load(open(os.path.join(
            WEIGHTS, "prosody_fusion_params.json")))
        self.pros_model = json.load(open(os.path.join(
            WEIGHTS, "prosody_model.json")))
        from pooled_heads import PooledHeads
        self.heads = PooledHeads(threads=threads)
        self.buf = np.zeros(0, dtype=np.float32)

    def reset(self, call_id):
        self.buf = np.zeros(0, dtype=np.float32)

    def _b0p_raw(self, window, out):
        from prosody_features import prosody as prosody_vec
        from prosody_features import trim_silence
        xt = trim_silence(window.astype(np.float64))
        if len(xt) < 800:
            xt = window.astype(np.float64)
        vec = prosody_vec(xt, len(window))
        pm = self.pros_model
        z = np.clip((vec.astype(np.float64)
                     - np.array(pm["prosody_mu"]))
                    / np.array(pm["prosody_sd"]), -8, 8)
        pscore = float(z @ np.array(pm["prosody_lr_coef"])
                       + pm["prosody_lr_intercept"][0])
        prm = self.fusion["B0"]
        z1 = (float(out["score_b0"][0]) - prm["mu"]) / prm["sd"]
        rel = min(1.0, max(0.2, float(vec[9]) / 0.5))
        z2 = ((pscore - self.fusion["pros_mu"])
              / self.fusion["pros_sd"] * rel)
        return float(prm["coef"][0] * z1 + prm["coef"][1] * z2
                     + prm["intercept"])

    def _raw_score(self, window):
        from family_features import extract
        out = self.heads.scores([window])
        st = self.stacker
        feats, _names = extract(window.astype(np.float64), 16000)
        fam_scores = []
        for fam in st["families"]:
            cols = self.fam_w[fam + "_cols"]
            v = feats[cols].astype(np.float64)
            v = np.where(np.isfinite(v), v, 0.0)
            z = (v - self.fam_w[fam + "_scaler_mean"]) / \
                self.fam_w[fam + "_scaler_scale"]
            fam_scores.append(float(
                z @ self.fam_w[fam + "_coef"]
                + self.fam_w[fam + "_intercept"][0]))
        base_raw = self._b0p_raw(window, out)
        x = np.array([base_raw] + fam_scores)
        z = (x - np.array(st["scaler_mean"])) / \
            np.array(st["scaler_scale"])
        coef = np.array(st["coef"])
        base_term = st["intercept"] + z[0] * coef[0]
        fam_term = float(z[1:] @ coef[1:])
        za = abs((base_raw - st["mu_b"]) / st["sd_b"])
        g = 1.0 / (1.0 + np.exp((za - st["gate_a"]) / 0.5))
        return float(base_term + g * fam_term)

    def score_chunk(self, chunk):
        x = np.asarray(chunk.samples, dtype=np.float32)
        if chunk.sample_rate != 16000:
            from scipy.signal import resample_poly
            g = math.gcd(int(chunk.sample_rate), 16000)
            x = resample_poly(x, 16000 // g,
                              int(chunk.sample_rate) // g).astype(
                                  np.float32)
        keep = int(self.window_sec * 16000)
        self.buf = np.concatenate([self.buf, x])[-keep:]
        if len(self.buf) < 8000:
            return {"prob_spoof": None, "abstain_reason": "warming_up"}
        if float(np.sqrt(np.mean(self.buf[-16000:] ** 2))) < 1e-4:
            return {"prob_spoof": None, "abstain_reason": "low_energy"}
        raw = self._raw_score(self.buf)
        llr = float(np.clip(self.platt["a"] * raw + self.platt["b"],
                            -4, 4))
        prob = float(1.0 / (1.0 + np.exp(-llr)))
        return {"prob_spoof": prob}
