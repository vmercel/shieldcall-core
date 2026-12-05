"""Channel Passport wired into the pipeline (ADR-026, TDD v2.0 section 5).

The passport runs beside CSCF on the raw input, before
the preprocessor bandlimits and normalises the audio.
Its cell labels shadow windows only when no cell is
configured, its support score and abstention flag are
recorded on the record, and it never touches a live
verdict. Ground truth is synthetic audio with known
properties. No licensed ASVspoof data is touched, no
model is downloaded, and no live call is scored.
"""

from __future__ import annotations

import numpy as np
import pytest

from shieldcall import ShieldCallPipeline, PipelineConfig
from shieldcall.runtime.shadow import ShadowConfig, ShadowObserver


def _burst_voiced(seconds: float, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Harmonic bursts over a low noise floor (passport test signal)."""
    t = np.arange(int(seconds * sr)) / sr
    burst = ((t % 0.3) < 0.2).astype(float)
    voiced = sum(np.sin(2.0 * np.pi * 120 * k * t) / (k ** 0.7) for k in range(1, 60))
    voiced = voiced / np.max(np.abs(voiced)) * 0.5
    rng = np.random.RandomState(seed)
    floor = rng.randn(len(t)) * 0.005
    return (voiced * burst + floor).astype(np.float32)


def _speech_audio(seconds: float, sr: int = 8000) -> np.ndarray:
    """Syllable-burst audio the VAD accepts as speech (shadow test signal)."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    gate = (np.sin(2 * np.pi * 4 * t) > -0.2).astype(np.float32)
    vowel = (
        0.25 * np.sin(2 * np.pi * 150 * t)
        + 0.15 * np.sin(2 * np.pi * 300 * t)
        + 0.08 * np.sin(2 * np.pi * 450 * t)
    )
    audio = vowel * gate + 0.02 * rng.standard_normal(len(t))
    return np.clip(audio, -0.9, 0.9).astype(np.float32)


def _feed_window(observer, n_hops=10, hop_samples=80, t0=0.0):
    record = None
    for i in range(n_hops):
        hop = np.full(hop_samples, 0.1, dtype=np.float32)
        record = observer.observe_frame(
            hop, True, t0 + i * 0.01, 1.0, False, None
        )
    return record


# ------------------------------------------------------------- observer


def test_observer_records_passport_evidence():
    observer = ShadowObserver(ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7))
    try:
        record = None
        for i in range(10):
            hop = np.full(80, 0.1, dtype=np.float32)
            record = observer.observe_frame(
                hop,
                True,
                i * 0.01,
                1.0,
                False,
                None,
                cell="clean_wideband",
                passport_rho=0.9,
                passport_out_of_support=False,
            )
        assert record.cell == "clean_wideband"
        assert record.passport_rho == pytest.approx(0.9)
        assert record.passport_out_of_support is False
    finally:
        observer.close()


def test_observer_without_passport_leaves_evidence_empty():
    observer = ShadowObserver(ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7))
    try:
        record = _feed_window(observer)
        assert record.passport_rho is None
        assert record.passport_out_of_support is None
        assert record.cell == "unknown"
    finally:
        observer.close()


def test_observer_refuses_out_of_range_passport_rho():
    observer = ShadowObserver(ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7))
    try:
        hop = np.full(80, 0.1, dtype=np.float32)
        with pytest.raises(ValueError):
            observer.observe_frame(
                hop, True, 0.0, 1.0, False, None, passport_rho=1.5
            )
        with pytest.raises(ValueError):
            observer.observe_frame(
                hop, True, 0.0, 1.0, False, None, passport_rho=float("nan")
            )
    finally:
        observer.close()


# ------------------------------------------------------------- pipeline


def test_pipeline_estimates_cell_from_wideband_audio():
    pipe = ShieldCallPipeline()
    try:
        events = list(pipe.stream(_burst_voiced(6.0), 16000))
        assert len(pipe.passport_history) >= 4
        assert all(p.cell == "clean_wideband" for p in pipe.passport_history)
        assert pipe.last_passport is not None
        assert pipe.last_passport.cell == "clean_wideband"
        assert pipe.last_passport.rho > 0.5
        assert pipe.last_passport.is_out_of_support() is False
        # The estimate labels shadow windows, with its evidence.
        assert pipe.shadow_windows
        for window in pipe.shadow_windows:
            assert window.cell == "clean_wideband"
            assert window.passport_rho is not None
            assert 0.0 <= window.passport_rho <= 1.0
            assert window.passport_out_of_support is False
        # Events carry the latest passport emitted up to the frame.
        assert any(ev.passport is not None for ev in events)
    finally:
        pipe.close()


def test_pipeline_declared_codec_labels_windows():
    pipe = ShieldCallPipeline(
        config=PipelineConfig(passport_declared_codec="opus")
    )
    try:
        list(pipe.stream(_speech_audio(6.0), 8000))
        assert pipe.passport_history
        assert all(p.cell == "opus_wideband" for p in pipe.passport_history)
        assert pipe.shadow_windows
        assert all(w.cell == "opus_wideband" for w in pipe.shadow_windows)
        # Rho is recorded even when the estimate is far from
        # its nominal reference point at 8 kHz.
        assert all(w.passport_rho is not None for w in pipe.shadow_windows)
    finally:
        pipe.close()


def test_configured_cell_wins_over_estimate_but_rho_is_recorded():
    pipe = ShieldCallPipeline(
        config=PipelineConfig(
            shadow_cell="pstn", passport_declared_codec="opus"
        )
    )
    try:
        list(pipe.stream(_speech_audio(6.0), 8000))
        assert pipe.last_passport is not None
        assert pipe.last_passport.cell == "opus_wideband"
        assert pipe.shadow_windows
        assert all(w.cell == "pstn" for w in pipe.shadow_windows)
        assert all(w.passport_rho is not None for w in pipe.shadow_windows)
    finally:
        pipe.close()


def test_runtime_envelope_note_reverts_on_reset():
    pipe = ShieldCallPipeline()
    try:
        pipe.note_channel_envelope(declared_codec="opus")
        list(pipe.stream(_speech_audio(3.0), 8000))
        assert pipe.last_passport is not None
        assert pipe.last_passport.declared_codec == "opus"
        assert pipe.last_passport.cell == "opus_wideband"
        pipe.reset()
        assert pipe.passport_history == []
        assert pipe.last_passport is None
        assert pipe.shadow_windows == []
        list(pipe.stream(_speech_audio(3.0), 8000))
        assert pipe.last_passport is not None
        # The runtime note belonged to the first call only.
        assert pipe.last_passport.declared_codec is None
        assert pipe.last_passport.cell != "opus_wideband"
    finally:
        pipe.close()


def test_packet_counts_label_first_passport_high_loss():
    pipe = ShieldCallPipeline()
    try:
        pipe.note_channel_packets(total=100, lost=12)
        list(pipe.stream(_burst_voiced(2.0), 16000))
        assert pipe.passport_history
        first = pipe.passport_history[0]
        assert first.cell == "high_loss"
        assert first.loss_observed is True
        assert first.loss_rate == pytest.approx(0.12)
        # Counts apply to one window only: later passports
        # carry no loss from the note.
        assert pipe.passport_history[-1].loss_rate == 0.0
    finally:
        pipe.close()


def test_passport_disabled_leaves_pipeline_as_before():
    pipe = ShieldCallPipeline(config=PipelineConfig(passport_enabled=False))
    try:
        pipe.note_channel_envelope(declared_codec="opus")
        pipe.note_channel_packets(total=100, lost=12)
        list(pipe.stream(_speech_audio(6.0), 8000))
        assert pipe.passport_history == []
        assert pipe.last_passport is None
        assert pipe.shadow_windows
        assert all(w.cell == "unknown" for w in pipe.shadow_windows)
        assert all(w.passport_rho is None for w in pipe.shadow_windows)
        assert all(
            w.passport_out_of_support is None for w in pipe.shadow_windows
        )
    finally:
        pipe.close()


def test_passport_does_not_change_cscf_verdicts():
    audio = _speech_audio(4.0)
    off = ShieldCallPipeline(config=PipelineConfig(passport_enabled=False))
    on = ShieldCallPipeline(config=PipelineConfig(passport_enabled=True))
    try:
        off_risks = [
            ev.risk.risk_score for ev in off.stream(audio, 8000) if ev.risk is not None
        ]
        on_risks = [
            ev.risk.risk_score for ev in on.stream(audio, 8000) if ev.risk is not None
        ]
    finally:
        off.close()
        on.close()
    assert off_risks == on_risks
    assert len(on_risks) > 5


def test_passport_history_survives_shadow_disabled():
    pipe = ShieldCallPipeline(
        config=PipelineConfig(shadow_enabled=False, passport_enabled=True)
    )
    try:
        list(pipe.stream(_burst_voiced(2.0), 16000))
        assert pipe.passport_history
        assert pipe.last_passport is not None
        assert pipe.shadow_windows == []
    finally:
        pipe.close()


def test_large_chunk_emits_every_passport_window():
    pipe = ShieldCallPipeline()
    try:
        # One 4 s push, not 100 ms chunks: every complete
        # 500 ms window must still be emitted, in order.
        pipe.push_audio(_burst_voiced(4.0), 16000)
        assert len(pipe.passport_history) == 8
        assert all(p.cell == "clean_wideband" for p in pipe.passport_history)
    finally:
        pipe.close()
