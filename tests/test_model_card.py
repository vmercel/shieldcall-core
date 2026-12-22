"""Model card (ADR-043, TDD 11.3).

The contract: every TDD 11.3 element is required by name,
per-population silence is incomplete rather than coverage,
malformed data raises, an incomplete card will not render,
and gate G8's model-card line is judged from the card and
the artifact hash, not a typed boolean. The checked-in card
must render to the checked-in Markdown.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from shieldcall.governance.model_card import (
    ModelCardError,
    model_card_updated,
    render_model_card,
    validate_model_card,
)

ROOT = Path(__file__).resolve().parents[1]
CARD_PATH = ROOT / "docs" / "model_card.json"
RENDERED_PATH = ROOT / "docs" / "MODEL_CARD.md"
SHA = "ec4b535916128ba7ea19fb59426b783b7297253715200bb188e3a126953cfcaa"


def _card():
    return json.loads(CARD_PATH.read_text())


def test_checked_in_card_is_complete():
    assert validate_model_card(_card()) == []


def test_checked_in_render_has_not_drifted():
    assert render_model_card(_card()) == RENDERED_PATH.read_text()


def test_render_carries_tdd_11_3_elements():
    text = render_model_card(_card())
    for needle in ("not proof of fraud", "identification",
                   "blocking", "11.78%", "148,176", "pstn",
                   "not measured", "out-of-distribution"):
        assert needle in text


def test_g8_line_matches_artifact():
    assert model_card_updated(_card(), SHA) is True
    assert model_card_updated(_card(), SHA.upper()) is True
    assert model_card_updated(_card(), "0" * 64) is False


def test_g8_line_rejects_malformed_hash():
    with pytest.raises(ModelCardError):
        model_card_updated(_card(), "ec4b5359")


def test_incomplete_card_does_not_satisfy_g8():
    card = _card()
    card["per_population"] = {}
    assert model_card_updated(card, SHA) is False


@pytest.mark.parametrize("mutate,problem", [
    (lambda c: c.update(intended_use=""), "intended_use"),
    (lambda c: c.update(out_of_scope=["blocking calls"]),
     "identification"),
    (lambda c: c.update(out_of_scope=["speaker identification"]),
     "blocking"),
    (lambda c: c.update(warning_statement="be careful"),
     "not proof of fraud"),
    (lambda c: c.update(per_channel_eer_percent={}),
     "per_channel_eer_percent"),
    (lambda c: c.update(per_attack_eer_percent={}),
     "per_attack_eer_percent"),
    (lambda c: c.update(per_population={}), "per_population"),
    (lambda c: c.update(known_out_of_distribution=[]),
     "known_out_of_distribution"),
    (lambda c: c.update(limitations=[]), "limitations"),
    (lambda c: c.update(sources=[]), "sources"),
    (lambda c: c["model"].update(status=""), "model.status"),
    (lambda c: c["evaluation"].pop("source"), "evaluation.source"),
    (lambda c: c["evaluation"].update(protocol_notes=[]),
     "protocol_notes"),
    (lambda c: c.update(updated="22 Dec 2026"), "updated"),
])
def test_missing_elements_are_named(mutate, problem):
    card = _card()
    mutate(card)
    problems = validate_model_card(card)
    assert any(problem in p for p in problems), problems
    with pytest.raises(ModelCardError):
        render_model_card(card)


def test_not_measured_needs_a_reason():
    card = _card()
    card["per_population"]["accent"] = {"status": "not_measured"}
    assert any("accent" in p for p in validate_model_card(card))


def test_measured_population_needs_rate_and_source():
    card = _card()
    card["per_population"]["accent"] = {"status": "measured"}
    problems = validate_model_card(card)
    assert any("without a rate" in p for p in problems)
    assert any("without a source" in p for p in problems)
    card["per_population"]["accent"] = {
        "status": "measured", "false_alert_rate": 0.01,
        "source": "docs/results/example.md"}
    assert validate_model_card(card) == []
    assert "0.0100" in render_model_card(card)


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(unknown_section={}),
    lambda c: c.update(schema_version=2),
    lambda c: c["model"].update(sha256="not-a-hash"),
    lambda c: c["evaluation"].update(pooled_eer_percent=117.8),
    lambda c: c["evaluation"].update(trials=0),
    lambda c: c["evaluation"].update(trials=True),
    lambda c: c["evaluation"].update(
        pooled_eer_ci95_percent=[12.02, 11.54]),
    lambda c: c["evaluation"].update(min_t_dcf=-0.1),
    lambda c: c.update(per_channel_eer_percent={"pstn": 163.5}),
    lambda c: c["per_population"].update(
        accent={"status": "assumed_fine"}),
    lambda c: c["per_population"].update(accent={
        "status": "measured", "false_alert_rate": 1.5,
        "source": "x"}),
    lambda c: c.update(out_of_scope="identification and blocking"),
])
def test_malformed_data_raises(mutate):
    card = _card()
    mutate(card)
    with pytest.raises(ModelCardError):
        validate_model_card(card)


def test_card_is_not_mutated_by_validation_or_render():
    card = _card()
    before = copy.deepcopy(card)
    validate_model_card(card)
    render_model_card(card)
    assert card == before


def _cli(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "model_card.py"), *args],
        capture_output=True, text=True)


def test_cli_validate_and_check_defaults():
    assert _cli("validate").returncode == 0
    assert _cli("check").returncode == 0


def test_cli_exit_codes(tmp_path):
    incomplete = _card()
    incomplete["per_population"] = {}
    path = tmp_path / "card.json"
    path.write_text(json.dumps(incomplete))
    assert _cli("validate", str(path)).returncode == 1
    assert _cli("render", str(path)).returncode == 2
    path.write_text("{not json")
    assert _cli("validate", str(path)).returncode == 2
    drifted = tmp_path / "MODEL_CARD.md"
    drifted.write_text("stale\n")
    assert _cli("check", str(CARD_PATH), str(drifted)).returncode == 1
