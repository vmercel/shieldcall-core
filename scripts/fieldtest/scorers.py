"""Pluggable scorers for the field test harness.

Scorer interface (what a new detector must implement):

    class MyScorer:
        name = "my_detector"
        def reset(self, call_id: str) -> None: ...
        def score_chunk(self, chunk) -> dict:
            # chunk.samples float32 mono, chunk.sample_rate,
            # chunk.t_start / t_end in call seconds,
            # chunk.segments is ground truth: a scorer must NOT read it.
            return {"prob_spoof": 0.83}          # 0 real, 1 fake
            # or abstain:
            return {"prob_spoof": None, "abstain_reason": "too_short"}

Load an external scorer with --scorer module.path:ClassName. The class
is built with no arguments. That is the drop-in point for the superior
detector and the liveness work running in parallel.

Scorers shipped here:
- BaselineLfccGmmScorer: clearly labelled baseline. LFCC frames from
  the actual chunk audio, diagonal GMM bona fide vs spoof trained on
  cached train frames, Platt calibration on dev audio put through the
  same 8 kHz mu-law wire path. Dec 24 family: utterance EER 22.2% on
  unseen attacks for the GMM alone. It is a floor, not the product.
- PipelineScorer: the existing ShieldCall pipeline acoustic score on
  the wire audio. Known near chance on ASVspoof (EER 41-47%).
"""
from __future__ import annotations

import importlib
import os
import time

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly

import harness

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "results", "baseline_lfcc_gmm.npz")


# --------------------------------------------------------------------------
# LFCC, same recipe as the Dec 24 cache extraction
# (ieee-sp-alignment-tta-real-audio/code/features.py): pre-emph 0.97,
# 25/10 ms Hamming, 20 linear filters to 8 kHz, DCT keeping 20, deltas.
# --------------------------------------------------------------------------
_FB = None


def lfcc16k(x: np.ndarray) -> np.ndarray:
    global _FB
    sr = 16000
    if len(x) < int(0.025 * sr):
        x = np.pad(x, (0, int(0.025 * sr) - len(x)))
    y = np.append(x[0], x[1:] - 0.97 * x[:-1]).astype(np.float64)
    win, hop = int(0.025 * sr), int(0.010 * sr)
    n = 1 + (len(y) - win) // hop
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    frames = y[idx] * np.hamming(win)
    power = (np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2) / 512.0
    if _FB is None:
        edges = np.linspace(0, sr / 2, 22)
        freqs = np.linspace(0, sr / 2, 257)
        _FB = np.zeros((20, len(freqs)))
        for i in range(20):
            lo, ce, hi = edges[i], edges[i + 1], edges[i + 2]
            _FB[i] = np.clip(np.minimum(
                (freqs - lo) / max(ce - lo, 1e-9),
                (hi - freqs) / max(hi - ce, 1e-9)), 0, None)
    cep = dct(np.log(np.maximum(power @ _FB.T, 1e-10)),
              type=2, axis=1, norm="ortho")[:, :20]

    def delta(f):
        pad = np.pad(f, ((2, 2), (0, 0)), mode="edge")
        return (1.0 * (pad[3:-1] - pad[1:-3])
                + 2.0 * (pad[4:] - pad[:-4])) / 10.0

    return np.hstack([cep, delta(cep), delta(delta(cep))]).astype(np.float32)


class DiagGMM:
    def __init__(self, mu=None, var=None, w=None):
        self.mu, self.var, self.w = mu, var, w

    def fit(self, X, K=96, iters=12, seed=3):
        rng = np.random.default_rng(seed)
        self.mu = X[rng.choice(len(X), K, replace=False)].copy()
        gvar = X.var(axis=0) + 1e-9
        self.var = np.tile(gvar, (K, 1))
        self.w = np.full(K, 1.0 / K)
        floor = 1e-3 * gvar
        for _ in range(iters):
            lp = self._log_prob(X)
            m = lp.max(axis=1, keepdims=True)
            resp = np.exp(lp - m)
            resp /= resp.sum(axis=1, keepdims=True)
            nk = resp.sum(axis=0) + 1e-6
            self.w = nk / nk.sum()
            self.mu = (resp.T @ X) / nk[:, None]
            self.var = np.maximum(
                (resp.T @ (X ** 2)) / nk[:, None] - self.mu ** 2,
                floor[None, :])
        return self

    def _log_prob(self, X):
        inv = 1.0 / self.var
        quad = (X ** 2) @ inv.T
        lin = X @ (self.mu * inv).T
        const = np.sum(self.mu ** 2 * inv + np.log(self.var), axis=1)
        return (-0.5 * (quad - 2 * lin + const[None, :]
                        + X.shape[1] * np.log(2 * np.pi))
                + np.log(self.w)[None, :])

    def score(self, X):
        lp = self._log_prob(np.asarray(X, dtype=np.float64))
        m = lp.max(axis=1)
        return m + np.log(np.exp(lp - m[:, None]).sum(axis=1))


def _wire_lfcc(x16: np.ndarray) -> np.ndarray:
    """LFCC after the harness wire path: 8 kHz mu-law, back to 16 kHz."""
    from shieldcall.ingest.g711 import mulaw_decode
    x8 = resample_poly(x16, 1, 2)
    xw = mulaw_decode(harness.mulaw_encode(x8)).astype(np.float64)
    return lfcc16k(resample_poly(xw, 2, 1))


def _train_frames_wire(label: int, n_utts: int = 700,
                       frames_per_utt: int = 90, log=print) -> np.ndarray:
    """Training frames from the train split, put through the wire.

    Clean-cache training fails on wire audio: measured dev utterance
    AUC 0.92 clean, 0.78 on the wire, with LLR shifted about +3.
    Domain-matched training is the fix. Train split only.
    """
    rows = harness.load_meta("train")
    pool = [r for r in rows if int(r["label"]) == label]
    rng = np.random.default_rng(7 + label)
    rng.shuffle(pool)
    parts = []
    for r in pool[:n_utts]:
        x = harness.trim_silence_16k(harness.load_utt_16k(r["path"]))
        F = _wire_lfcc(x)
        if len(F) > frames_per_utt:
            take = np.linspace(0, len(F) - 1, frames_per_utt).astype(int)
            F = F[take]
        parts.append(F.astype(np.float64))
    X = np.vstack(parts)
    log(f"  label {label}: {len(parts)} train utts, {len(X)} wire frames")
    return X


def _wire_chunk_llrs(gmm_b, gmm_s, split="dev", n_utts=240, seed=11):
    """Chunk LLRs and labels for calibration, through the wire path.

    Dev audio only. Each utterance goes 16k -> 8k mu-law -> 16k, the
    same damage the harness feed applies, then LFCC, then 0.5 s chunk
    mean LLR. Calibration therefore matches the feed, not clean audio.
    """
    from shieldcall.ingest.g711 import mulaw_decode
    rows = harness.load_meta(split)
    rng = np.random.default_rng(seed)
    bona = [r for r in rows if r["attack"] == "bonafide"]
    spoof = [r for r in rows if r["attack"] != "bonafide"]
    rng.shuffle(bona)
    rng.shuffle(spoof)
    picked = bona[:n_utts // 2] + spoof[:n_utts // 2]
    llrs, labels = [], []
    for r in picked:
        x = harness.trim_silence_16k(harness.load_utt_16k(r["path"]))
        x8 = resample_poly(x, 1, 2)
        xw = mulaw_decode(harness.mulaw_encode(x8)).astype(np.float64)
        x16 = resample_poly(xw, 2, 1)
        F = lfcc16k(x16)
        L = gmm_s.score(F) - gmm_b.score(F)
        for j in range(0, len(L) - 49, 50):
            seg = x16[j * 160:(j + 50) * 160]
            if float(np.sqrt(np.mean(seg ** 2))) < 0.003:
                continue  # scorer abstains on these; do not calibrate on them
            llrs.append(float(L[j:j + 50].mean()))
            labels.append(int(r["label"]))
    return np.array(llrs), np.array(labels)


def train_baseline(path: str = MODEL_PATH, log=print) -> dict:
    t0 = time.time()
    log("training baseline LFCC GMM on wire-domain train audio ...")
    gmm_b = DiagGMM().fit(_train_frames_wire(0, log=log))
    gmm_s = DiagGMM().fit(_train_frames_wire(1, log=log))
    log(f"  GMM fit done in {time.time() - t0:.1f}s, calibrating on dev wire audio ...")
    llr, y = _wire_chunk_llrs(gmm_b, gmm_s)
    # Platt scaling by plain logistic regression on the chunk LLR.
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0).fit(llr.reshape(-1, 1), y)
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    prob = 1.0 / (1.0 + np.exp(-(a * llr + b)))
    # Chunk AUC on the calibration set itself, reported as such.
    order = np.argsort(prob)
    ranks = np.empty(len(prob))
    ranks[order] = np.arange(len(prob))
    auc = float((ranks[y == 1].sum() - (y == 1).sum() * ((y == 1).sum() - 1) / 2)
                / ((y == 1).sum() * (y == 0).sum()))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, mu_b=gmm_b.mu, var_b=gmm_b.var, w_b=gmm_b.w,
             mu_s=gmm_s.mu, var_s=gmm_s.var, w_s=gmm_s.w,
             platt_a=a, platt_b=b, calib_chunk_auc=auc,
             calib_chunks=len(llr))
    info = {"platt_a": a, "platt_b": b, "calib_chunk_auc_dev_wire": auc,
            "calib_chunks": int(len(llr)),
            "train_wall_sec": round(time.time() - t0, 1)}
    log(f"  calibrated: chunk AUC on dev wire set {auc:.3f} "
        f"({len(llr)} chunks), total {info['train_wall_sec']}s")
    return info


class BaselineLfccGmmScorer:
    name = "baseline_lfcc_gmm"

    def __init__(self, model_path: str = MODEL_PATH, log=print):
        if not os.path.exists(model_path):
            self.train_info = train_baseline(model_path, log=log)
        else:
            self.train_info = {"loaded_from": model_path}
        d = np.load(model_path)
        self.gmm_b = DiagGMM(d["mu_b"], d["var_b"], d["w_b"])
        self.gmm_s = DiagGMM(d["mu_s"], d["var_s"], d["w_s"])
        self.a, self.b = float(d["platt_a"]), float(d["platt_b"])
        self.calib_chunk_auc = float(d["calib_chunk_auc"])

    def reset(self, call_id: str) -> None:
        self.call_id = call_id

    def score_chunk(self, chunk) -> dict:
        if chunk.t_end - chunk.t_start < 0.25:
            return {"prob_spoof": None, "abstain_reason": "chunk_too_short"}
        if chunk.rms < 0.003:
            return {"prob_spoof": None, "abstain_reason": "low_energy"}
        x = chunk.samples.astype(np.float64)
        if chunk.sample_rate != 16000:
            x = resample_poly(x, 16000, chunk.sample_rate)
        F = lfcc16k(x)
        llr = float(np.mean(self.gmm_s.score(F) - self.gmm_b.score(F)))
        prob = 1.0 / (1.0 + np.exp(-(self.a * llr + self.b)))
        return {"prob_spoof": float(prob), "llr": llr}


class PipelineScorer:
    """Existing ShieldCall pipeline acoustic score on the wire audio."""
    name = "shieldcall_pipeline_acoustic"

    def __init__(self):
        from shieldcall.pipeline import PipelineConfig, ShieldCallPipeline
        self._cls = ShieldCallPipeline
        self._cfg = PipelineConfig(shadow_enabled=False)
        self.pipe = self._cls(self._cfg)

    def reset(self, call_id: str) -> None:
        self.pipe.reset()

    def score_chunk(self, chunk) -> dict:
        events = self.pipe.push_audio(
            chunk.samples.astype(np.float32), chunk.sample_rate)
        probs = [e.acoustic.synthetic_prob for e in events
                 if e.acoustic is not None and e.acoustic.is_speech]
        if not probs:
            return {"prob_spoof": None, "abstain_reason": "no_speech_frames"}
        return {"prob_spoof": float(np.mean(probs))}


def load_scorer(spec: str):
    if spec == "frozen_v9":
        from field_scorer import FrozenFieldScorer
        return FrozenFieldScorer()
    if spec == "baseline":
        return BaselineLfccGmmScorer()
    if spec == "pipeline":
        return PipelineScorer()
    if ":" in spec:
        mod_name, cls_name = spec.rsplit(":", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        return cls()
    raise ValueError(f"unknown scorer {spec!r}; use baseline, pipeline, "
                     "or module.path:ClassName")
