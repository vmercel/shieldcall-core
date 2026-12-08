"""Speaker-embedding source feeding VoiceContinuity (ADR-029).

Tests use synthetic hidden-state rows with known ground
truth through the real scorer's injected-embedding seam,
plus a fake scorer where the seam cannot express the
case (a dimension change, an outage). No model is
downloaded and no live call is scored.
"""

import hashlib
import json

import numpy as np
import pytest

from shieldcall.acoustic.bocpd import VoiceContinuity
from shieldcall.acoustic.cascade import (
    Phase8Tier1Scorer,
    Tier1UnavailableError,
)
from shieldcall.acoustic.speaker_embedding import (
    SpeakerContinuityFeed,
    SslSpeakerEmbeddingSource,
)


def _write_fake_model(path, kind="lr"):
    payload = {
        "m_kind": np.array(kind),
        "m_layers": np.array([1, 2, 3, 4]),
        "m_mu": np.zeros(6144, dtype=np.float32),
        "m_sd": np.ones(6144, dtype=np.float32),
        "m_w": np.full(6144, 0.001, dtype=np.float32),
        "m_b": np.array(0.5, dtype=np.float32),
        "meta": np.array(json.dumps({"backbone": "w2v2-base"})),
    }
    np.savez(path, **payload)
    return path


def _row_embed(value, std_value=999.0):
    """Rows (5, 1536): row i mean half = i * value, std half = std_value.

    The std half is deliberately absurd so a test that
    reads it by mistake fails loudly.
    """

    def embed(samples16k):
        rows = np.empty((5, 1536), dtype=np.float64)
        for i in range(5):
            rows[i, :768] = float(i) * value
            rows[i, 768:] = float(std_value)
        return rows

    return embed


def _scorer(tmp_path, value=1.0):
    model = _write_fake_model(tmp_path / "model8.npz")
    return Phase8Tier1Scorer(str(model), embed_fn=_row_embed(value))


# ---------------------------------------------------------------- hidden_statistics


def test_hidden_statistics_returns_the_rows_score_window_scores(tmp_path):
    scorer = _scorer(tmp_path, value=1.0)
    stats = scorer.hidden_statistics(np.zeros(16000, dtype=np.float32), 8000)
    assert stats.shape == (5, 1536)
    # Row 1 mean half is 1, row 4 mean half is 4; std halves are 999.
    assert stats[1, :768].tolist() == [1.0] * 768
    assert stats[4, :768].tolist() == [4.0] * 768
    assert stats[2, 768:].tolist() == [999.0] * 768
    # score_window still scores from the same rows. The head
    # reads both halves: mean halves 1..4 plus std halves
    # of 999, so the bona fide logit is
    # 768 * (1 + 2 + 3 + 4 + 4 * 999) * 0.001 + 0.5.
    result = scorer.score_window(np.zeros(16000, dtype=np.float32), 8000)
    assert result.score == pytest.approx(-3077.108)


def test_hidden_statistics_returns_a_copy(tmp_path):
    scorer = _scorer(tmp_path, value=1.0)
    stats = scorer.hidden_statistics(np.zeros(16000, dtype=np.float32), 8000)
    stats[:, :] = 0.0
    again = scorer.hidden_statistics(np.zeros(16000, dtype=np.float32), 8000)
    assert again[1, 0] == pytest.approx(1.0)
    assert scorer.score_window(
        np.zeros(16000, dtype=np.float32), 8000
    ).score == pytest.approx(-3077.108)


def test_hidden_statistics_rejects_bad_windows(tmp_path):
    scorer = _scorer(tmp_path)
    with pytest.raises(ValueError):
        scorer.hidden_statistics(np.zeros(16000, dtype=np.float32), 44100)
    with pytest.raises(ValueError):
        scorer.hidden_statistics(np.zeros(100, dtype=np.float32), 8000)


# ---------------------------------------------------------------- embedding definition


def test_embedding_uses_mean_halves_only_and_is_unit_norm(tmp_path):
    source = SslSpeakerEmbeddingSource(_scorer(tmp_path, value=1.0))
    emb = source.embed(np.zeros(16000, dtype=np.float32), 8000)
    assert emb.shape == (3072,)
    assert float(np.linalg.norm(emb)) == pytest.approx(1.0)
    # Layers 1..4 means 1, 2, 3, 4 over 768 each, normalised
    # by sqrt(768 * (1 + 4 + 9 + 16)).
    norm = float(np.sqrt(768 * 30.0))
    assert emb[0] == pytest.approx(1.0 / norm)
    assert emb[768] == pytest.approx(2.0 / norm)
    assert emb[1536] == pytest.approx(3.0 / norm)
    assert emb[2304] == pytest.approx(4.0 / norm)
    assert source.dimension == 3072
    assert source.layers == (1, 2, 3, 4)


def test_embedding_layer_subset(tmp_path):
    source = SslSpeakerEmbeddingSource(_scorer(tmp_path, value=1.0), layers=(3, 1))
    emb = source.embed(np.zeros(16000, dtype=np.float32), 8000)
    assert emb.shape == (1536,)
    # Layers are taken in ascending order: 1 then 3.
    norm = float(np.sqrt(768 * (1 + 9)))
    assert emb[0] == pytest.approx(1.0 / norm)
    assert emb[768] == pytest.approx(3.0 / norm)
    assert source.layers == (1, 3)


def test_embedding_refuses_bad_layer_sets(tmp_path):
    scorer = _scorer(tmp_path)
    audio = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ValueError):
        SslSpeakerEmbeddingSource(scorer, layers=(0, 1))
    with pytest.raises(ValueError):
        SslSpeakerEmbeddingSource(scorer, layers=(1, 5))
    with pytest.raises(ValueError):
        SslSpeakerEmbeddingSource(scorer, layers=(1, 1))
    with pytest.raises(ValueError):
        SslSpeakerEmbeddingSource(scorer, layers=())
    # A scorer with no layers attribute needs layers supplied.
    class BareScorer:
        def hidden_statistics(self, samples, sample_rate):
            return np.zeros((5, 1536), dtype=np.float64)

    with pytest.raises(ValueError):
        SslSpeakerEmbeddingSource(BareScorer())
    source = SslSpeakerEmbeddingSource(BareScorer(), layers=(2,))
    assert source.layers == (2,)
    assert source.backbone == "unknown"
    assert source.model_sha256 is None
    with pytest.raises(ValueError):
        source.embed(audio, 8000)


def test_embedding_refuses_bad_audio(tmp_path):
    source = SslSpeakerEmbeddingSource(_scorer(tmp_path))
    with pytest.raises(ValueError):
        source.embed(np.zeros(16000, dtype=np.float32), 44100)
    with pytest.raises(ValueError):
        source.embed(np.zeros(100, dtype=np.float32), 8000)
    with pytest.raises(ValueError):
        source.embed(np.zeros((2, 8000), dtype=np.float32), 8000)
    with pytest.raises(ValueError):
        source.embed(np.array([np.nan] * 16000, dtype=np.float32), 8000)
    with pytest.raises(ValueError):
        source.embed(np.zeros(0, dtype=np.float32), 8000)
    # 16 kHz needs 0.5 s at 16 kHz, not 8 kHz samples.
    with pytest.raises(ValueError):
        source.embed(np.zeros(4000, dtype=np.float32), 16000)
    emb = source.embed(np.zeros(8000, dtype=np.float32), 16000)
    assert emb.shape == (3072,)


def test_embedding_refuses_zero_norm_and_dimension_change():
    class FakeScorer:
        layers = (1, 2)
        backbone_id = "fake/backbone"
        model_sha256 = "abc"

        def __init__(self):
            self.calls = 0

        def hidden_statistics(self, samples, sample_rate):
            self.calls += 1
            if self.calls == 1:
                return np.zeros((3, 100), dtype=np.float64)
            return np.ones((3, 200), dtype=np.float64)

    fake = FakeScorer()
    source = SslSpeakerEmbeddingSource(fake, layers=(1, 2))
    audio = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ValueError):
        source.embed(audio, 8000)
    # A non-zero first embedding fixes the dimension; a
    # different width afterwards is refused.
    fake.calls = 1
    # Second call returns width 200: patch the counter so
    # the first embed succeeds on width 100 ones.
    fake2_calls = {"n": 0}

    class FakeScorer2:
        layers = (1, 2)

        def hidden_statistics(self, samples, sample_rate):
            fake2_calls["n"] += 1
            if fake2_calls["n"] == 1:
                rows = np.zeros((3, 100), dtype=np.float64)
                rows[1, :50] = 1.0
                rows[2, :50] = 1.0
                return rows
            return np.ones((3, 200), dtype=np.float64)

    source2 = SslSpeakerEmbeddingSource(FakeScorer2(), layers=(1, 2))
    assert source2.embed(audio, 8000).shape == (100,)
    with pytest.raises(ValueError):
        source2.embed(audio, 8000)


def test_embedding_propagates_backbone_outage(tmp_path):
    model = _write_fake_model(tmp_path / "model8.npz")
    scorer = Phase8Tier1Scorer(
        str(model),
        backbone_id="nonexistent/backbone-xyz",
        cache_dir=str(tmp_path / "empty-cache"),
    )
    source = SslSpeakerEmbeddingSource(scorer)
    with pytest.raises(Tier1UnavailableError):
        source.embed(np.zeros(16000, dtype=np.float32), 8000)


def test_from_model_path_fails_closed_on_missing_head(tmp_path):
    with pytest.raises(Tier1UnavailableError):
        SslSpeakerEmbeddingSource.from_model_path(str(tmp_path / "no-such-model.npz"))


def test_from_model_path_reports_backbone_and_sha(tmp_path):
    model = _write_fake_model(tmp_path / "model8.npz")
    source = SslSpeakerEmbeddingSource.from_model_path(str(model))
    assert source.backbone == "facebook/wav2vec2-base"
    assert source.model_sha256 == hashlib.sha256(model.read_bytes()).hexdigest()


# ---------------------------------------------------------------- streaming feed


def _pattern_scorer(values):
    """Fake scorer returning one constant mean pattern per call.

    ``values`` is a list of per-call layer-mean values; calls
    past the end repeat the last value. Std halves are zero.
    """

    class FakeScorer:
        layers = (1, 2, 3, 4)

        def __init__(self):
            self.calls = 0

        def hidden_statistics(self, samples, sample_rate):
            index = min(self.calls, len(values) - 1)
            self.calls += 1
            rows = np.zeros((5, 1536), dtype=np.float64)
            for layer in range(1, 5):
                rows[layer, :768] = float(values[index])
            return rows

    return FakeScorer()


def _feed_hops(feed, n_hops, is_speech=True, value=0.1):
    """Feed 100 ms hops at 8 kHz; return the last kappa seen."""
    last = None
    for i in range(n_hops):
        hop = np.full(800, value, dtype=np.float32)
        out = feed.observe(hop, is_speech, t_sec=i * 0.1)
        if out is not None:
            last = out
    return last


def test_feed_returns_kappa_after_reference_and_same_voice_scores_one():
    fake = _pattern_scorer([1.0])
    source = SslSpeakerEmbeddingSource(fake)
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    kappas = []
    for i in range(80):
        out = feed.observe(np.full(800, 0.1, dtype=np.float32), True, t_sec=i * 0.1)
        if out is not None:
            kappas.append(out)
    # Six 1 s steps form the reference (None), the next two
    # steps score the same voice: kappa 1.
    assert len(kappas) == 2
    assert kappas == pytest.approx([1.0, 1.0])
    assert feed.reference_complete is True
    assert feed.steps_completed == 8
    assert fake.calls == 8


def test_feed_opposite_voice_scores_minus_one():
    fake = _pattern_scorer([1.0] * 6 + [-1.0])
    source = SslSpeakerEmbeddingSource(fake)
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    last = _feed_hops(feed, 70)
    assert last == pytest.approx(-1.0)


def test_feed_non_speech_does_not_advance_a_step():
    fake = _pattern_scorer([1.0])
    source = SslSpeakerEmbeddingSource(fake)
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    _feed_hops(feed, 5, is_speech=True)
    _feed_hops(feed, 5, is_speech=False)
    assert fake.calls == 0
    assert feed.steps_completed == 0
    _feed_hops(feed, 5, is_speech=True)
    assert fake.calls == 1
    assert feed.steps_completed == 1


def test_feed_one_backbone_pass_per_completed_step():
    fake = _pattern_scorer([1.0])
    source = SslSpeakerEmbeddingSource(fake)
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    _feed_hops(feed, 25)
    assert fake.calls == 2
    assert feed.steps_completed == 2


def test_feed_outage_latches_after_one_call():
    class OutageScorer:
        layers = (1, 2, 3, 4)

        def __init__(self):
            self.calls = 0

        def hidden_statistics(self, samples, sample_rate):
            self.calls += 1
            raise Tier1UnavailableError("no backbone in cache")

    fake = OutageScorer()
    source = SslSpeakerEmbeddingSource(fake)
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    _feed_hops(feed, 30)
    assert fake.calls == 1
    assert feed.unavailable_reason == "no backbone in cache"
    assert feed.steps_completed == 0
    assert feed.reference_complete is False


def test_feed_skipped_step_does_not_latch_outage():
    class FlakyScorer:
        layers = (1, 2)

        def __init__(self):
            self.calls = 0

        def hidden_statistics(self, samples, sample_rate):
            self.calls += 1
            if self.calls == 1:
                return np.zeros((3, 100), dtype=np.float64)
            rows = np.zeros((3, 100), dtype=np.float64)
            rows[1, :50] = 1.0
            rows[2, :50] = 1.0
            return rows

    fake = FlakyScorer()
    source = SslSpeakerEmbeddingSource(fake, layers=(1, 2))
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    _feed_hops(feed, 20)
    assert feed.steps_skipped == 1
    assert feed.steps_completed == 1
    assert feed.unavailable_reason is None
    assert fake.calls == 2


def test_feed_reset_discards_partial_step_and_zeroizes_reference():
    fake = _pattern_scorer([1.0])
    source = SslSpeakerEmbeddingSource(fake)
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    _feed_hops(feed, 70)
    assert feed.reference_complete is True
    # Half a step, then reset: the half step must not carry over.
    _feed_hops(feed, 5)
    dropped = feed.reset()
    assert dropped == 4000
    assert feed.reference_complete is False
    assert feed.steps_seen == 0
    assert feed.steps_completed == 0
    _feed_hops(feed, 5)
    assert fake.calls == 7  # no new step from the two half steps
    _feed_hops(feed, 5)
    assert fake.calls == 8


def test_feed_reset_keeps_latched_outage():
    class OutageScorer:
        layers = (1,)

        def hidden_statistics(self, samples, sample_rate):
            raise Tier1UnavailableError("no backbone")

    source = SslSpeakerEmbeddingSource(OutageScorer(), layers=(1,))
    feed = SpeakerContinuityFeed(source, sample_rate=8000)
    _feed_hops(feed, 10)
    assert feed.unavailable_reason == "no backbone"
    feed.reset()
    assert feed.unavailable_reason == "no backbone"
    _feed_hops(feed, 10)
    assert feed.steps_completed == 0


def test_feed_validates_construction(tmp_path):
    source = SslSpeakerEmbeddingSource(_scorer(tmp_path))
    with pytest.raises(ValueError):
        SpeakerContinuityFeed(source, sample_rate=44100)
    with pytest.raises(ValueError):
        SpeakerContinuityFeed(source, step_sec=0.0)
    with pytest.raises(ValueError):
        SpeakerContinuityFeed(source, reference_steps=0)


def test_voice_continuity_still_zeroizes_on_reset():
    continuity = VoiceContinuity(reference_steps=2)
    assert continuity.observe([1.0, 0.0]) is None
    assert continuity.observe([1.0, 0.0]) is None
    assert continuity.reference_complete is True
    continuity.reset()
    assert continuity.reference_complete is False
    assert continuity.reference is None
