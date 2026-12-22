"""Model card (ADR-043, TDD 11.3).

The card is structured data first and prose second. This
module validates a card document against the elements TDD
11.3 names (intended use; not identification, not blocking;
evaluation data; per-channel and per-population results;
known out-of-distribution conditions; a warning is not proof
of fraud) and renders it to Markdown only when it is
complete.

Per-population results are either measured, with a source,
or explicitly ``not_measured`` with a reason. Omitting the
section makes the card incomplete: silence about a subgroup
must never read as coverage of it. Malformed data (wrong
types, out-of-range numbers, unknown keys) raises
:class:`ModelCardError` instead of producing a verdict,
matching the release gates in ADR-042.
"""

from __future__ import annotations

import math
import re

SCHEMA_VERSION = 1

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_TOP_LEVEL = {
    "schema_version",
    "card_version",
    "updated",
    "model",
    "intended_use",
    "out_of_scope",
    "warning_statement",
    "evaluation",
    "per_channel_eer_percent",
    "per_attack_eer_percent",
    "per_population",
    "known_out_of_distribution",
    "limitations",
    "sources",
}

_MODEL_FIELDS = ("name", "artifact", "sha256", "architecture",
                 "training_data", "status")
_EVALUATION_FIELDS = ("dataset", "trials", "pooled_eer_percent",
                      "pooled_eer_ci95_percent", "min_t_dcf",
                      "protocol_notes", "source")


class ModelCardError(ValueError):
    """Malformed card data: no verdict can be given."""


def _text(value, where: str) -> str:
    if not isinstance(value, str):
        raise ModelCardError(f"{where}: expected text, got {value!r}")
    return value.strip()


def _text_list(value, where: str) -> list:
    if not isinstance(value, list) or not all(
            isinstance(v, str) for v in value):
        raise ModelCardError(f"{where}: expected a list of strings")
    return [v.strip() for v in value]


def _num(value, where: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelCardError(f"{where}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < lo or value > hi:
        raise ModelCardError(f"{where}: {value} outside [{lo}, {hi}]")
    return value


def _eer_map(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise ModelCardError(f"{where}: expected an object of EERs")
    out = {}
    for key, eer in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ModelCardError(f"{where}: keys must name a condition")
        # Percentage points, as in ADR-042: a fraction such as
        # 0.1178 is in range numerically, so the unit is stated
        # in the field name and the rendered card, and values
        # above 100 are malformed rather than clipped.
        out[key] = _num(eer, f"{where}.{key}", 0.0, 100.0)
    return out


def _check_population(value, problems: list) -> None:
    if not isinstance(value, dict):
        raise ModelCardError("per_population: expected an object")
    if not value:
        problems.append(
            "per_population is empty: state each subgroup as "
            "measured or not_measured")
        return
    for group, entry in value.items():
        where = f"per_population.{group}"
        if not isinstance(entry, dict):
            raise ModelCardError(f"{where}: expected an object")
        status = entry.get("status")
        if status == "measured":
            if "false_alert_rate" not in entry:
                problems.append(f"{where}: measured without a rate")
            else:
                _num(entry["false_alert_rate"],
                     f"{where}.false_alert_rate", 0.0, 1.0)
            if not _text(entry.get("source", ""), f"{where}.source"):
                problems.append(f"{where}: measured without a source")
        elif status == "not_measured":
            if not _text(entry.get("reason", ""), f"{where}.reason"):
                problems.append(
                    f"{where}: not_measured without a reason")
        else:
            raise ModelCardError(
                f"{where}.status must be measured or not_measured, "
                f"got {status!r}")


def validate_model_card(card: dict) -> list:
    """Return completeness problems; raise on malformed data.

    An empty list means the card carries every element TDD
    11.3 names and may be rendered and cited for gate G8.
    """
    if not isinstance(card, dict):
        raise ModelCardError("card must be an object")
    unknown = sorted(set(card) - _TOP_LEVEL)
    if unknown:
        raise ModelCardError(f"unknown card keys: {unknown}")
    problems = []

    if card.get("schema_version") != SCHEMA_VERSION:
        raise ModelCardError(
            f"schema_version must be {SCHEMA_VERSION}, "
            f"got {card.get('schema_version')!r}")
    if not _text(card.get("card_version", ""), "card_version"):
        problems.append("card_version is missing")
    updated = card.get("updated", "")
    if not isinstance(updated, str) or not _DATE_RE.match(updated):
        problems.append("updated must be a YYYY-MM-DD date")

    model = card.get("model")
    if not isinstance(model, dict):
        raise ModelCardError("model: expected an object")
    for field in _MODEL_FIELDS:
        if not _text(model.get(field, ""), f"model.{field}"):
            problems.append(f"model.{field} is missing")
    sha = model.get("sha256", "")
    if sha and not _SHA256_RE.match(sha):
        raise ModelCardError("model.sha256 is not a SHA-256 hex digest")

    if not _text(card.get("intended_use", ""), "intended_use"):
        problems.append("intended_use is missing")
    out_of_scope = _text_list(card.get("out_of_scope", []),
                               "out_of_scope")
    joined = " ".join(out_of_scope).lower()
    if "identif" not in joined:
        problems.append("out_of_scope must name identification")
    if "block" not in joined:
        problems.append("out_of_scope must name blocking")
    warning = _text(card.get("warning_statement", ""),
                    "warning_statement")
    if "not proof of fraud" not in warning.lower():
        problems.append(
            "warning_statement must state a warning is not "
            "proof of fraud")

    evaluation = card.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ModelCardError("evaluation: expected an object")
    for field in _EVALUATION_FIELDS:
        if field not in evaluation:
            problems.append(f"evaluation.{field} is missing")
    if "dataset" in evaluation and not _text(
            evaluation["dataset"], "evaluation.dataset"):
        problems.append("evaluation.dataset is missing")
    if "source" in evaluation and not _text(
            evaluation["source"], "evaluation.source"):
        problems.append("evaluation.source is missing")
    trials = evaluation.get("trials")
    if trials is not None and (
            isinstance(trials, bool) or not isinstance(trials, int)
            or trials <= 0):
        raise ModelCardError("evaluation.trials must be a positive int")
    if "pooled_eer_percent" in evaluation:
        _num(evaluation["pooled_eer_percent"],
             "evaluation.pooled_eer_percent", 0.0, 100.0)
    ci = evaluation.get("pooled_eer_ci95_percent")
    if ci is not None:
        if not isinstance(ci, list) or len(ci) != 2:
            raise ModelCardError(
                "evaluation.pooled_eer_ci95_percent must be [lo, hi]")
        lo = _num(ci[0], "evaluation.pooled_eer_ci95_percent[0]",
                  0.0, 100.0)
        hi = _num(ci[1], "evaluation.pooled_eer_ci95_percent[1]",
                  0.0, 100.0)
        if lo > hi:
            raise ModelCardError("evaluation CI lower bound above upper")
    if "min_t_dcf" in evaluation:
        _num(evaluation["min_t_dcf"], "evaluation.min_t_dcf",
             0.0, math.inf)
    if "protocol_notes" in evaluation:
        notes = _text_list(evaluation["protocol_notes"],
                           "evaluation.protocol_notes")
        if not any(notes):
            problems.append("evaluation.protocol_notes is empty")

    for field in ("per_channel_eer_percent",
                  "per_attack_eer_percent"):
        if not _eer_map(card.get(field, {}), field):
            problems.append(f"{field} is empty")
    _check_population(card.get("per_population", {}), problems)

    for field in ("known_out_of_distribution", "limitations",
                  "sources"):
        entries = _text_list(card.get(field, []), field)
        if not any(entries):
            problems.append(f"{field} is empty")
    return problems


def model_card_updated(card: dict, artifact_sha256: str) -> bool:
    """Gate G8's model-card line, judged from the card itself.

    True only when the card is complete and pinned to the
    candidate artifact. A complete card for a different
    artifact does not satisfy G8 for this one.
    """
    if not isinstance(artifact_sha256, str) or not _SHA256_RE.match(
            artifact_sha256):
        raise ModelCardError(
            "artifact_sha256 is not a SHA-256 hex digest")
    if validate_model_card(card):
        return False
    return card["model"]["sha256"].lower() == artifact_sha256.lower()


def _bullets(entries) -> str:
    return "\n".join(f"- {entry}" for entry in entries)


def render_model_card(card: dict) -> str:
    """Render a complete card to Markdown; refuse an incomplete one."""
    problems = validate_model_card(card)
    if problems:
        raise ModelCardError(
            "incomplete model card: " + "; ".join(problems))
    model = card["model"]
    ev = card["evaluation"]
    ci = ev["pooled_eer_ci95_percent"]
    channel_rows = "\n".join(
        f"| {name} | {eer:.2f} |"
        for name, eer in card["per_channel_eer_percent"].items())
    attack_rows = "\n".join(
        f"| {name} | {eer:.1f} |"
        for name, eer in sorted(
            card["per_attack_eer_percent"].items(),
            key=lambda item: -item[1]))
    population_rows = []
    for group, entry in card["per_population"].items():
        if entry["status"] == "measured":
            population_rows.append(
                f"| {group} | {entry['false_alert_rate']:.4f} "
                f"false-alert rate | {entry['source']} |")
        else:
            population_rows.append(
                f"| {group} | not measured | {entry['reason']} |")
    return f"""# Model card: {model['name']}

Card version {card['card_version']}, updated {card['updated']}.
Generated from `docs/model_card.json` by
`scripts/model_card.py render`; edit the JSON, not this file.

## Model

- Artifact: `{model['artifact']}`
- SHA-256: `{model['sha256']}`
- Architecture: {model['architecture']}
- Training data: {model['training_data']}
- Status: {model['status']}

## Intended use

{card['intended_use']}

## Out of scope

{_bullets(card['out_of_scope'])}

## Warning statement

{card['warning_statement']}

## Evaluation data

- Dataset: {ev['dataset']}
- Trials: {ev['trials']:,}
- Pooled EER: {ev['pooled_eer_percent']:.2f}% (95% CI {ci[0]:.2f} to {ci[1]:.2f})
- Pooled min t-DCF: {ev['min_t_dcf']:.4f}
- Source: `{ev['source']}`

Protocol notes:

{_bullets(ev['protocol_notes'])}

## Per-channel results (EER %)

| Channel | EER % |
|---|---|
{channel_rows}

## Per-attack results (EER %, worst first)

| Attack | EER % |
|---|---|
{attack_rows}

## Per-population results

| Population | Result | Source or reason |
|---|---|---|
{chr(10).join(population_rows)}

## Known out-of-distribution conditions

{_bullets(card['known_out_of_distribution'])}

## Limitations

{_bullets(card['limitations'])}

## Sources

{_bullets('`' + s + '`' for s in card['sources'])}
"""
