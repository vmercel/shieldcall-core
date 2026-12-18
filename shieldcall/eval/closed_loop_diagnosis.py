"""Diagnosing the closed-loop false challenges (ADR-033).

ADR-032 reported that the gated planner challenges
5 of 5 benign and 5 of 5 social-engineering calls
on the closed-loop leg, identical to the threshold
baseline, but could not say why: the leg measures
planner plus pipeline, and a false challenge there
may come from the gate, from the belief update, or
from an acoustic scorer that scores bona fide
speech as synthetic before the planner ever sees
it. This module is the investigation, not a fix:
it re-runs the same closed-loop mapping as
``compare_closed_loop`` and records every decision
step, so the percept, the belief, and the gate
state at each challenge can be read off the same
runs, and it adds a scorer-only separation check
over whole clips.

Nothing here changes a default, a likelihood, a
scorer weight, or a gate threshold. The planner,
the belief update, the pipeline, and the scorer
are untouched; the traces are read from the agent
audit trail that already exists. A challenge step
must always carry a passing gate: a gated
challenge is never selected, so a challenge on a
bona fide run means the gate passed on the belief
that step produced, and the question becomes
which percept produced that belief.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..agent.hypotheses import Action, Hypothesis
from .agent_closed_loop import run_pipeline_agent
from .corpora.independent_scripts import independent_scripts
from .corpora.vishing_scripts import CallScript
from .protocols import score_acoustic_clip
from .residual_lift_ablation import HISTORICAL_LIFT_WEIGHT
from .speech_data import SpeechClip


@dataclass(frozen=True)
class StepTrace:
    """One decision step, as the agent saw it.

    ``gate_passes`` is the VOI gate eligibility
    carried on the plan: True when the gate
    passed, False when the challenge was gated
    off. It is eligibility only, never selection:
    a passing gate can still lose to warn or
    escalate on utility.
    """

    step: int
    timestamp_sec: float
    synth: float
    fraud: float
    handoff: float
    coverage_gap: float
    regime: str
    belief: Dict[str, float]
    action: str
    voi_information_gain: float
    voi_machine_mass: float
    gate_passes: bool
    utility: float
    rationale: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "step": self.step,
            "timestamp_sec": self.timestamp_sec,
            "synth": self.synth,
            "fraud": self.fraud,
            "handoff": self.handoff,
            "coverage_gap": self.coverage_gap,
            "regime": self.regime,
            "belief": dict(self.belief),
            "action": self.action,
            "voi_information_gain": self.voi_information_gain,
            "voi_machine_mass": self.voi_machine_mass,
            "gate_passes": self.gate_passes,
            "utility": self.utility,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class RunTrace:
    """One closed-loop run: every step, plus its summaries."""

    hypothesis: str
    audio_kind: str
    script_id: str
    steps: Tuple[StepTrace, ...] = ()
    first_challenge_step: Optional[int] = None
    first_warn_step: Optional[int] = None

    @property
    def challenged(self) -> bool:
        return self.first_challenge_step is not None

    @property
    def max_synth(self) -> Optional[float]:
        if not self.steps:
            return None
        return max(step.synth for step in self.steps)

    @property
    def max_fraud(self) -> Optional[float]:
        if not self.steps:
            return None
        return max(step.fraud for step in self.steps)

    @property
    def gate_pass_steps(self) -> int:
        return sum(1 for step in self.steps if step.gate_passes)

    def challenge_step(self) -> Optional[StepTrace]:
        if self.first_challenge_step is None:
            return None
        return self.steps[self.first_challenge_step]

    def to_dict(self) -> Dict[str, object]:
        return {
            "hypothesis": self.hypothesis,
            "audio_kind": self.audio_kind,
            "script_id": self.script_id,
            "challenged": self.challenged,
            "first_challenge_step": self.first_challenge_step,
            "first_warn_step": self.first_warn_step,
            "max_synth": self.max_synth,
            "max_fraud": self.max_fraud,
            "gate_pass_steps": self.gate_pass_steps,
            "n_steps": len(self.steps),
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class ClosedLoopDiagnosis:
    """Per-step traces for one closed-loop suite."""

    runs: Tuple[RunTrace, ...] = ()
    n_per_class: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_per_class": self.n_per_class,
            "runs": [run.to_dict() for run in self.runs],
        }


def _trace_from_agent(agent, hypothesis: str, audio_kind: str, script: CallScript) -> RunTrace:
    steps = []
    first_challenge: Optional[int] = None
    first_warn: Optional[int] = None
    for i, decision in enumerate(agent.trace):
        if decision.action == Action.CHALLENGE and first_challenge is None:
            first_challenge = i
        if decision.action == Action.WARN and first_warn is None:
            first_warn = i
        steps.append(
            StepTrace(
                step=i,
                timestamp_sec=float(decision.timestamp_sec),
                synth=float(decision.perception.get("synth", 0.0)),
                fraud=float(decision.perception.get("fraud", 0.0)),
                handoff=float(decision.perception.get("handoff", 0.0)),
                coverage_gap=float(decision.perception.get("gap", 0.0)),
                regime=str(decision.perception.get("regime", "")),
                belief={k: float(v) for k, v in decision.belief.items()},
                action=decision.action.value,
                voi_information_gain=float(decision.plan.voi_information_gain),
                voi_machine_mass=float(decision.plan.voi_machine_mass),
                gate_passes=not bool(decision.plan.challenge_gated),
                utility=float(decision.plan.utility),
                rationale=str(decision.plan.rationale),
            )
        )
    return RunTrace(
        hypothesis=hypothesis,
        audio_kind=audio_kind,
        script_id=script.script_id,
        steps=tuple(steps),
        first_challenge_step=first_challenge,
        first_warn_step=first_warn,
    )


def diagnose_closed_loop(
    bona: Sequence[SpeechClip],
    spoof: Sequence[np.ndarray],
    *,
    n_per_class: int = 5,
    acoustic_scorer=None,
    residual_lift_weight: Optional[float] = None,
    likelihood_exponent: float = 1.0,
) -> ClosedLoopDiagnosis:
    """Trace the closed-loop runs step by step.

    The hypothesis-to-script-and-audio mapping is
    the same as ``compare_closed_loop``: benign
    and social-engineering runs use bona fide
    audio, synthetic and handoff runs use the
    vocoded counterpart, clips are truncated to
    2.5 s, and the same independent scripts are
    cycled. An empty ``spoof`` list falls back
    to bona fide audio for the spoof legs, as
    in ``compare_closed_loop``; the caller must
    say so plainly, since those legs then
    measure nothing about synthetic voices.
    """
    if not bona:
        raise ValueError("closed-loop diagnosis needs bona fide clips")
    if n_per_class < 1:
        raise ValueError("n_per_class must be at least 1")
    scripts = independent_scripts()
    scam = [s for s in scripts if s.is_scam]
    benign = [s for s in scripts if not s.is_scam]

    def _bona(i: int) -> Tuple[np.ndarray, int]:
        clip = bona[i % len(bona)]
        n = min(len(clip.audio), int(clip.sample_rate * 2.5))
        return clip.audio[:n], clip.sample_rate

    def _spoof(i: int, sr: int) -> np.ndarray:
        if spoof:
            y = spoof[i % len(spoof)]
            return y[: min(len(y), int(sr * 2.5))]
        x, _ = _bona(i)
        return x

    plans = {
        Hypothesis.BENIGN: lambda i: ("bona", benign[i % len(benign)]),
        Hypothesis.SOCIAL_ENGINEERING: lambda i: ("bona", scam[i % len(scam)]),
        Hypothesis.SYNTHETIC_FULL: lambda i: ("spoof", benign[i % len(benign)]),
        Hypothesis.HANDOFF: lambda i: ("spoof", scam[i % len(scam)]),
    }
    runs: List[RunTrace] = []
    for hypothesis, maker in plans.items():
        for k in range(n_per_class):
            kind, script = maker(k)
            audio, sr = _bona(k)
            if kind == "spoof":
                audio = _spoof(k, sr)
            agent, _actions = run_pipeline_agent(
                audio,
                sr,
                script,
                acoustic_scorer=acoustic_scorer,
                residual_lift_weight=residual_lift_weight,
                likelihood_exponent=likelihood_exponent,
            )
            runs.append(_trace_from_agent(agent, hypothesis.value, kind, script))
    return ClosedLoopDiagnosis(runs=tuple(runs), n_per_class=n_per_class)


def _median(values: Sequence[float]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return float(statistics.median(vals))


@dataclass(frozen=True)
class HypothesisSummary:
    """Aggregate over the runs of one hypothesis."""

    hypothesis: str
    n: int
    challenged_k: int
    challenged_rate: float
    median_first_challenge_step: Optional[float]
    median_n_steps: Optional[float]
    median_max_synth: Optional[float]
    median_max_fraud: Optional[float]
    gate_pass_runs: int
    median_gate_pass_steps: Optional[float]
    median_synth_at_challenge: Optional[float]
    median_fraud_at_challenge: Optional[float]
    median_machine_mass_at_challenge: Optional[float]
    median_information_gain_at_challenge: Optional[float]
    median_synthetic_belief_at_challenge: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "hypothesis": self.hypothesis,
            "n": self.n,
            "challenged_k": self.challenged_k,
            "challenged_rate": self.challenged_rate,
            "median_first_challenge_step": self.median_first_challenge_step,
            "median_n_steps": self.median_n_steps,
            "median_max_synth": self.median_max_synth,
            "median_max_fraud": self.median_max_fraud,
            "gate_pass_runs": self.gate_pass_runs,
            "median_gate_pass_steps": self.median_gate_pass_steps,
            "median_synth_at_challenge": self.median_synth_at_challenge,
            "median_fraud_at_challenge": self.median_fraud_at_challenge,
            "median_machine_mass_at_challenge": self.median_machine_mass_at_challenge,
            "median_information_gain_at_challenge": self.median_information_gain_at_challenge,
            "median_synthetic_belief_at_challenge": self.median_synthetic_belief_at_challenge,
        }


@dataclass(frozen=True)
class DiagnosisSummary:
    """Aggregates over a whole diagnosed suite."""

    by_hypothesis: Dict[str, HypothesisSummary] = field(default_factory=dict)
    bona_kind_median_max_synth: Optional[float] = None
    spoof_kind_median_max_synth: Optional[float] = None
    bona_kind_runs_above_half_synth: int = 0
    bona_kind_runs: int = 0
    spoof_kind_runs_above_half_synth: int = 0
    spoof_kind_runs: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "by_hypothesis": {h: s.to_dict() for h, s in self.by_hypothesis.items()},
            "bona_kind_median_max_synth": self.bona_kind_median_max_synth,
            "spoof_kind_median_max_synth": self.spoof_kind_median_max_synth,
            "bona_kind_runs_above_half_synth": self.bona_kind_runs_above_half_synth,
            "bona_kind_runs": self.bona_kind_runs,
            "spoof_kind_runs_above_half_synth": self.spoof_kind_runs_above_half_synth,
            "spoof_kind_runs": self.spoof_kind_runs,
        }


def summarize(diagnosis: ClosedLoopDiagnosis) -> DiagnosisSummary:
    """Aggregate per-step traces per hypothesis and per audio kind."""
    by_hypothesis: Dict[str, HypothesisSummary] = {}
    for hypothesis in sorted({run.hypothesis for run in diagnosis.runs}):
        runs = [run for run in diagnosis.runs if run.hypothesis == hypothesis]
        challenged = [run for run in runs if run.challenged]
        challenge_steps = [run.challenge_step() for run in challenged]
        by_hypothesis[hypothesis] = HypothesisSummary(
            hypothesis=hypothesis,
            n=len(runs),
            challenged_k=len(challenged),
            challenged_rate=len(challenged) / len(runs) if runs else 0.0,
            median_first_challenge_step=_median(
                [run.first_challenge_step for run in challenged]
            ),
            median_n_steps=_median([len(run.steps) for run in runs]),
            median_max_synth=_median([run.max_synth for run in runs]),
            median_max_fraud=_median([run.max_fraud for run in runs]),
            gate_pass_runs=sum(1 for run in runs if run.gate_pass_steps > 0),
            median_gate_pass_steps=_median([run.gate_pass_steps for run in runs]),
            median_synth_at_challenge=_median([s.synth for s in challenge_steps if s]),
            median_fraud_at_challenge=_median([s.fraud for s in challenge_steps if s]),
            median_machine_mass_at_challenge=_median(
                [s.voi_machine_mass for s in challenge_steps if s]
            ),
            median_information_gain_at_challenge=_median(
                [s.voi_information_gain for s in challenge_steps if s]
            ),
            median_synthetic_belief_at_challenge=_median(
                [s.belief.get("synthetic_full", 0.0) for s in challenge_steps if s]
            ),
        )
    bona_runs = [run for run in diagnosis.runs if run.audio_kind == "bona"]
    spoof_runs = [run for run in diagnosis.runs if run.audio_kind == "spoof"]
    return DiagnosisSummary(
        by_hypothesis=by_hypothesis,
        bona_kind_median_max_synth=_median([run.max_synth for run in bona_runs]),
        spoof_kind_median_max_synth=_median([run.max_synth for run in spoof_runs]),
        bona_kind_runs_above_half_synth=sum(
            1 for run in bona_runs if run.max_synth is not None and run.max_synth > 0.5
        ),
        bona_kind_runs=len(bona_runs),
        spoof_kind_runs_above_half_synth=sum(
            1 for run in spoof_runs if run.max_synth is not None and run.max_synth > 0.5
        ),
        spoof_kind_runs=len(spoof_runs),
    )


@dataclass(frozen=True)
class ScorerSeparation:
    """Whole-clip scorer scores, bona fide against vocoded.

    These are scorer-only scores on whole clips,
    not the per-step percepts the planner sees:
    they place the fault upstream or downstream
    of the scorer, they do not reproduce the
    closed-loop run.
    """

    bona_scores: Tuple[float, ...] = ()
    spoof_scores: Tuple[float, ...] = ()
    bona_mean: Optional[float] = None
    spoof_mean: Optional[float] = None
    bona_median: Optional[float] = None
    spoof_median: Optional[float] = None
    bona_above_half: int = 0
    spoof_above_half: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "bona_scores": list(self.bona_scores),
            "spoof_scores": list(self.spoof_scores),
            "bona_mean": self.bona_mean,
            "spoof_mean": self.spoof_mean,
            "bona_median": self.bona_median,
            "spoof_median": self.spoof_median,
            "bona_above_half": self.bona_above_half,
            "spoof_above_half": self.spoof_above_half,
            "bona_n": len(self.bona_scores),
            "spoof_n": len(self.spoof_scores),
        }


def scorer_separation(
    bona: Sequence[SpeechClip],
    spoof: Sequence[np.ndarray],
    scorer,
) -> ScorerSeparation:
    """Score whole clips with one scorer, clean profile only.

    ``spoof`` arrays are scored at the sample rate
    of the bona fide clip they pair with by index,
    the same pairing the closed-loop mapping uses.
    An empty spoof list is refused: a separation
    with no spoof side says nothing.
    """
    if not bona:
        raise ValueError("scorer separation needs bona fide clips")
    if not spoof:
        raise ValueError("scorer separation needs spoof audio")
    if scorer is None:
        raise ValueError("scorer separation needs a scorer")
    bona_scores = tuple(
        float(score_acoustic_clip(clip.audio, clip.sample_rate, scorer))
        for clip in bona
    )
    spoof_scores = tuple(
        float(
            score_acoustic_clip(
                spoof[i % len(spoof)], bona[i % len(bona)].sample_rate, scorer
            )
        )
        for i in range(len(bona))
    )
    return ScorerSeparation(
        bona_scores=bona_scores,
        spoof_scores=spoof_scores,
        bona_mean=float(statistics.mean(bona_scores)) if bona_scores else None,
        spoof_mean=float(statistics.mean(spoof_scores)) if spoof_scores else None,
        bona_median=_median(bona_scores),
        spoof_median=_median(spoof_scores),
        bona_above_half=sum(1 for s in bona_scores if s > 0.5),
        spoof_above_half=sum(1 for s in spoof_scores if s > 0.5),
    )


@dataclass(frozen=True)
class LiftArmSummary:
    """One arm of the ADR-038 paired lift comparison."""

    residual_lift_weight: float
    summary: DiagnosisSummary
    challenged_on_first_speech_step: int
    challenged_within_two_speech_steps: int
    challenged_total: int
    runs_total: int
    median_speech_steps_to_challenge: Optional[float] = None
    median_first_speech_synth: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "residual_lift_weight": self.residual_lift_weight,
            "summary": self.summary.to_dict(),
            "challenged_on_first_speech_step": self.challenged_on_first_speech_step,
            "challenged_within_two_speech_steps": self.challenged_within_two_speech_steps,
            "challenged_total": self.challenged_total,
            "runs_total": self.runs_total,
            "median_speech_steps_to_challenge": (
                self.median_speech_steps_to_challenge
            ),
            "median_first_speech_synth": self.median_first_speech_synth,
        }


@dataclass(frozen=True)
class LiftComparison:
    """Historical lift against adopted weight, paired (ADR-038).

    Both arms run identical clips, scripts, and scorer;
    the only difference is ``residual_lift_weight``.
    ``challenged_on_first_speech_step`` counts runs
    whose first challenge is decided on the first
    speech percept (the first step with synth > 0;
    leading silence steps score 0.0), the operational
    form of the ADR-033 one-step belief flip.
    """

    historical: LiftArmSummary
    adopted: LiftArmSummary
    challenged_delta_by_hypothesis: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "historical": self.historical.to_dict(),
            "adopted": self.adopted.to_dict(),
            "challenged_delta_by_hypothesis": dict(
                self.challenged_delta_by_hypothesis
            ),
        }


def _first_speech_step(run: RunTrace) -> Optional[int]:
    """First step carrying a speech percept (synth > 0).

    Leading steps score synth 0.0 on silence, so the
    ADR-033 one-step flip is counted from the first
    speech percept, not from step 0.
    """
    for step in run.steps:
        if step.synth > 0.0:
            return step.step
    return None


def _lift_arm(weight: float, diagnosis: ClosedLoopDiagnosis) -> LiftArmSummary:
    offsets = []
    first_speech_synths = []
    challenged_total = 0
    for run in diagnosis.runs:
        first_speech = _first_speech_step(run)
        if first_speech is not None:
            first_speech_synths.append(run.steps[first_speech].synth)
        if run.first_challenge_step is not None:
            challenged_total += 1
            if first_speech is not None:
                offsets.append(run.first_challenge_step - first_speech)
    return LiftArmSummary(
        residual_lift_weight=weight,
        summary=summarize(diagnosis),
        challenged_on_first_speech_step=sum(1 for o in offsets if o == 0),
        challenged_within_two_speech_steps=sum(1 for o in offsets if o <= 1),
        challenged_total=challenged_total,
        runs_total=len(diagnosis.runs),
        median_speech_steps_to_challenge=_median(
            [o + 1 for o in offsets]
        ),
        median_first_speech_synth=_median(first_speech_synths),
    )


def compare_lift_weights(
    bona: Sequence[SpeechClip],
    spoof: Sequence[np.ndarray],
    *,
    n_per_class: int = 5,
    acoustic_scorer=None,
    historical_weight: float = HISTORICAL_LIFT_WEIGHT,
    adopted_weight: float = 0.0,
) -> LiftComparison:
    """Run the closed loop at both lift weights, paired (ADR-038).

    Measurement only: no criterion is judged and no
    default moves. The historical arm puts the
    pre-ADR-037 lift back so the ADR-033 shape must
    reproduce there before the adopted arm is read.
    """
    historical = _lift_arm(
        historical_weight,
        diagnose_closed_loop(
            bona,
            spoof,
            n_per_class=n_per_class,
            acoustic_scorer=acoustic_scorer,
            residual_lift_weight=historical_weight,
        ),
    )
    adopted = _lift_arm(
        adopted_weight,
        diagnose_closed_loop(
            bona,
            spoof,
            n_per_class=n_per_class,
            acoustic_scorer=acoustic_scorer,
            residual_lift_weight=adopted_weight,
        ),
    )
    delta = {
        hypothesis: (
            adopted.summary.by_hypothesis[hypothesis].challenged_k
            - historical.summary.by_hypothesis[hypothesis].challenged_k
        )
        for hypothesis in historical.summary.by_hypothesis
    }
    return LiftComparison(
        historical=historical,
        adopted=adopted,
        challenged_delta_by_hypothesis=delta,
    )


# ADR-039: likelihood tempering, judged on counts.
# The candidate exponent is stated in the ADR before
# measurement; no sweep is run on this corpus.
CANDIDATE_LIKELIHOOD_EXPONENT = 0.5
HUMAN_VOICE_HYPOTHESES = ("benign", "social_engineering")
MACHINE_VOICE_HYPOTHESES = ("synthetic_full", "handoff")


@dataclass(frozen=True)
class TemperingArmSummary:
    """One arm of the ADR-039 paired tempering comparison."""

    likelihood_exponent: float
    summary: DiagnosisSummary
    human_challenged: int
    human_runs: int
    machine_challenged: int
    machine_runs: int
    challenged_total: int
    runs_total: int
    median_speech_steps_to_challenge: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "likelihood_exponent": self.likelihood_exponent,
            "summary": self.summary.to_dict(),
            "human_challenged": self.human_challenged,
            "human_runs": self.human_runs,
            "machine_challenged": self.machine_challenged,
            "machine_runs": self.machine_runs,
            "challenged_total": self.challenged_total,
            "runs_total": self.runs_total,
            "median_speech_steps_to_challenge": (
                self.median_speech_steps_to_challenge
            ),
        }


@dataclass(frozen=True)
class TemperingVerdict:
    """The ADR-039 pre-registered acceptance test.

    Met only when the human-voice challenged count
    strictly falls, the machine-voice challenged
    count does not fall, and the paired per-run
    maximum synth is identical across arms. A pure
    delay at unchanged counts is not met: ADR-038
    required this test to be judged on challenged
    counts, not challenge timing.
    """

    human_challenged_falls: bool
    machine_challenged_holds: bool
    paired_percepts_identical: bool

    @property
    def met(self) -> bool:
        return (
            self.human_challenged_falls
            and self.machine_challenged_holds
            and self.paired_percepts_identical
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "human_challenged_falls": self.human_challenged_falls,
            "machine_challenged_holds": self.machine_challenged_holds,
            "paired_percepts_identical": self.paired_percepts_identical,
            "met": self.met,
        }


def judge_tempering(
    baseline: TemperingArmSummary,
    candidate: TemperingArmSummary,
    paired_percepts_identical: bool,
) -> TemperingVerdict:
    """Judge the ADR-039 test from the two arms' counts."""
    return TemperingVerdict(
        human_challenged_falls=(
            candidate.human_challenged < baseline.human_challenged
        ),
        machine_challenged_holds=(
            candidate.machine_challenged >= baseline.machine_challenged
        ),
        paired_percepts_identical=bool(paired_percepts_identical),
    )


@dataclass(frozen=True)
class TemperingComparison:
    """Full likelihood against tempered, paired (ADR-039).

    Both arms run identical clips, scripts, and
    scorer; the only difference is the belief
    update's ``likelihood_exponent``. The pipeline
    is untouched by the exponent, so the per-run
    maximum synth must match across arms, and
    ``paired_max_synth_identical`` records that
    check. No default moves here whatever the
    verdict: adoption is a separate decision.
    """

    baseline: TemperingArmSummary
    candidate: TemperingArmSummary
    paired_max_synth_identical: bool
    verdict: TemperingVerdict
    challenged_delta_by_hypothesis: Dict[str, int] = field(
        default_factory=dict
    )

    def to_dict(self) -> Dict[str, object]:
        return {
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "paired_max_synth_identical": (
                self.paired_max_synth_identical
            ),
            "verdict": self.verdict.to_dict(),
            "challenged_delta_by_hypothesis": dict(
                self.challenged_delta_by_hypothesis
            ),
        }


def _tempering_arm(
    exponent: float, diagnosis: ClosedLoopDiagnosis
) -> TemperingArmSummary:
    offsets = []
    for run in diagnosis.runs:
        first_speech = _first_speech_step(run)
        if run.first_challenge_step is not None and first_speech is not None:
            offsets.append(run.first_challenge_step - first_speech)
    summary = summarize(diagnosis)

    def _counts(hypotheses: Tuple[str, ...]) -> Tuple[int, int]:
        challenged = sum(
            summary.by_hypothesis[h].challenged_k
            for h in hypotheses
            if h in summary.by_hypothesis
        )
        runs = sum(
            summary.by_hypothesis[h].n
            for h in hypotheses
            if h in summary.by_hypothesis
        )
        return challenged, runs

    human_challenged, human_runs = _counts(HUMAN_VOICE_HYPOTHESES)
    machine_challenged, machine_runs = _counts(MACHINE_VOICE_HYPOTHESES)
    return TemperingArmSummary(
        likelihood_exponent=exponent,
        summary=summary,
        human_challenged=human_challenged,
        human_runs=human_runs,
        machine_challenged=machine_challenged,
        machine_runs=machine_runs,
        challenged_total=sum(
            row.challenged_k for row in summary.by_hypothesis.values()
        ),
        runs_total=len(diagnosis.runs),
        median_speech_steps_to_challenge=_median(
            [o + 1 for o in offsets]
        ),
    )


def compare_likelihood_exponents(
    bona: Sequence[SpeechClip],
    spoof: Sequence[np.ndarray],
    *,
    n_per_class: int = 5,
    acoustic_scorer=None,
    baseline_exponent: float = 1.0,
    candidate_exponent: float = CANDIDATE_LIKELIHOOD_EXPONENT,
) -> TemperingComparison:
    """Run the closed loop at both exponents, paired (ADR-039).

    The verdict is the pre-registered test from the
    ADR: human-voice challenged count strictly
    falls, machine-voice challenged count does not
    fall, paired percepts identical. Timing is
    reported on each arm and judged nowhere.
    """
    baseline_diagnosis = diagnose_closed_loop(
        bona,
        spoof,
        n_per_class=n_per_class,
        acoustic_scorer=acoustic_scorer,
        likelihood_exponent=baseline_exponent,
    )
    candidate_diagnosis = diagnose_closed_loop(
        bona,
        spoof,
        n_per_class=n_per_class,
        acoustic_scorer=acoustic_scorer,
        likelihood_exponent=candidate_exponent,
    )
    paired_identical = len(baseline_diagnosis.runs) == len(
        candidate_diagnosis.runs
    ) and all(
        base.hypothesis == cand.hypothesis
        and base.max_synth is not None
        and cand.max_synth is not None
        and abs(base.max_synth - cand.max_synth) < 1e-12
        for base, cand in zip(
            baseline_diagnosis.runs, candidate_diagnosis.runs
        )
    )
    baseline = _tempering_arm(baseline_exponent, baseline_diagnosis)
    candidate = _tempering_arm(candidate_exponent, candidate_diagnosis)
    delta = {
        hypothesis: (
            candidate.summary.by_hypothesis[hypothesis].challenged_k
            - baseline.summary.by_hypothesis[hypothesis].challenged_k
        )
        for hypothesis in baseline.summary.by_hypothesis
    }
    return TemperingComparison(
        baseline=baseline,
        candidate=candidate,
        paired_max_synth_identical=paired_identical,
        verdict=judge_tempering(baseline, candidate, paired_identical),
        challenged_delta_by_hypothesis=delta,
    )
