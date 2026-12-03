"""Bayesian online change-point detection with ephemeral voice continuity.

TDD v2.0 section 6.7, ADR-024. BOCPD maintains a posterior
over the run length since the last change in the joint
stream y_t = (l_ac_t, kappa_t), following Adams and MacKay.
The handoff evidence is h_t = P(r_t <= w | y_1:t).

Three things are stated plainly because TDD specifies the
recursion and not the numbers or the data source. The
observation model, the hazard, the window, and the prior
are ADR-024 parameters, provisional and unfitted: they
must be fitted on labelled splice sets before any live
use. The voice-continuity embedding is caller supplied:
no speaker-embedding encoder exists in the live path, so
none is built here and no embedding is invented. And the
reference is frozen once the first 6 s are in: a reference
that keeps absorbing the new voice would erase the change
the detector must report.

Labels follow the repo convention where they apply: in
the evaluator, 1 is a spliced call, 0 is a call with no
change. Nothing here touches a live decision path: CSCF
stays the production fusion, and the CUSUM alarm stays
the pipeline change detector until splice evidence says
otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# ADR-024 item 3: constant hazard, an expected run of 100 steps.
DEFAULT_HAZARD = 0.01
# ADR-024 item 3: change window w in steps.
DEFAULT_CHANGE_WINDOW = 2
# ADR-024 item 3: weak conjugate prior, per dimension, before
# any observation. Provisional and unfitted.
DEFAULT_PRIOR_KAPPA = 1.0
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 1.0
# ADR-024 item 3: run-length posterior cap, in steps.
DEFAULT_MAX_RUN_LENGTH = 200
# TDD section 6.5: the change-point trigger threshold.
CHANGEPOINT_POSTERIOR_THRESHOLD = 0.5

# TDD section 6.7: embeddings pooled over 1 s, reference from
# the first 6 s of far-end speech.
DEFAULT_STEP_SEC = 1.0
DEFAULT_REFERENCE_SEC = 6.0


@dataclass(frozen=True)
class BocpdConfig:
    """Configuration for the BOCPD detector (ADR-024).

    ``hazard`` is P(r_t = 0 | r_{t-1}), constant per step.
    ``change_window`` is w in h_t = P(r_t <= w). The prior
    is a Normal-Gamma per dimension: ``prior_means`` and
    ``prior_betas`` are per-dimension tuples, or empty to
    use 0.0 and 1.0 in every dimension. Empty is the
    default because the dimension is set by the first
    observation. All values are ADR-024 parameters,
    provisional and unfitted, not TDD quotations and not
    fitted on real calls.
    """

    hazard: float = DEFAULT_HAZARD
    change_window: int = DEFAULT_CHANGE_WINDOW
    prior_means: Tuple[float, ...] = ()
    prior_kappa: float = DEFAULT_PRIOR_KAPPA
    prior_alpha: float = DEFAULT_PRIOR_ALPHA
    prior_betas: Tuple[float, ...] = ()
    max_run_length: int = DEFAULT_MAX_RUN_LENGTH

    def __post_init__(self) -> None:
        if not math.isfinite(self.hazard) or not 0.0 < self.hazard < 1.0:
            raise ValueError("hazard must be in (0, 1)")
        if not isinstance(self.change_window, int) or self.change_window < 0:
            raise ValueError("change_window must be a non-negative int")
        if not math.isfinite(self.prior_kappa) or self.prior_kappa <= 0:
            raise ValueError("prior_kappa must be positive and finite")
        if not math.isfinite(self.prior_alpha) or self.prior_alpha <= 0:
            raise ValueError("prior_alpha must be positive and finite")
        for mean in self.prior_means:
            if not math.isfinite(mean):
                raise ValueError("prior_means must be finite")
        for beta in self.prior_betas:
            if not math.isfinite(beta) or beta <= 0:
                raise ValueError("prior_betas must be positive and finite")
        if len(self.prior_means) and len(self.prior_betas):
            if len(self.prior_means) != len(self.prior_betas):
                raise ValueError("prior_means and prior_betas must agree in length")
        if not isinstance(self.max_run_length, int) or self.max_run_length < 1:
            raise ValueError("max_run_length must be an int of at least 1")


@dataclass(frozen=True)
class BocpdStep:
    """BOCPD state after one observation.

    ``dropped_mass`` is the cumulative mass dropped by
    the run-length cap over all steps so far. It is a
    running total, not a probability, so it can exceed
    1 over a long call.
    """

    step_index: int
    change_probability: float
    posterior: Tuple[float, ...]
    most_likely_run_length: int
    dropped_mass: float


def _logsumexp(values: np.ndarray) -> float:
    peak = float(np.max(values))
    return float(peak + math.log(float(np.sum(np.exp(values - peak)))))


def _student_t_logpdf(
    y: np.ndarray,
    counts: np.ndarray,
    sums: np.ndarray,
    sumsq: np.ndarray,
    prior_means: np.ndarray,
    prior_kappa: float,
    prior_alpha: float,
    prior_betas: np.ndarray,
) -> np.ndarray:
    """Predictive log density per run length, summed over dimensions.

    Each dimension is an independent Normal-Gamma model, so
    the predictive for one run is Student-t per dimension
    and the joint log density is the sum over dimensions.
    ``counts``/``sums``/``sumsq`` describe the observations
    already in each run, before the new observation.
    """
    n = counts.astype(np.float64)
    kappa_n = prior_kappa + n
    mean_n = (prior_kappa * prior_means[None, :] + sums) / kappa_n[:, None]
    alpha_n = prior_alpha + n / 2.0
    # Within-run sum of squared deviations, clipped at zero
    # against float error; zero when the run is empty.
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(n[:, None] > 0, sums / np.where(n[:, None] > 0, n[:, None], 1.0), 0.0)
    ss = np.where(
        n[:, None] > 0,
        np.maximum(sumsq - n[:, None] * means**2, 0.0),
        0.0,
    )
    beta_n = (
        prior_betas[None, :]
        + 0.5 * ss
        + (prior_kappa * n[:, None] * (means - prior_means[None, :]) ** 2)
        / (2.0 * kappa_n[:, None])
    )
    df = 2.0 * alpha_n
    scale2 = beta_n * (kappa_n[:, None] + 1.0) / (alpha_n[:, None] * kappa_n[:, None])
    diff = y[None, :] - mean_n
    # lgamma is scalar-only in math; the run count is capped,
    # so a short loop over runs is exact and auditable.
    log_norm = np.empty_like(df)
    for i in range(df.shape[0]):
        log_norm[i] = math.lgamma((df[i] + 1.0) / 2.0) - math.lgamma(df[i] / 2.0)
    log_pdf = log_norm[:, None] - 0.5 * np.log(df[:, None] * math.pi * scale2)
    log_pdf = log_pdf - ((df[:, None] + 1.0) / 2.0) * np.log1p(
        diff**2 / (df[:, None] * scale2)
    )
    return np.sum(log_pdf, axis=1)


class BocpdDetector:
    """Online run-length posterior over a joint observation stream.

    One instance serves one call. Feed one observation per
    step with :meth:`update`; read the change probability
    from the returned step. The detector is deterministic
    for a fixed input sequence: no random draws.

    Convention, stated in ADR-024 item 3: a change before
    step t means y_t belongs to the new run, so the
    changepoint term uses the prior predictive. The first
    observation therefore splits its posterior exactly as
    [hazard, 1 - hazard], which the tests lock in.
    """

    def __init__(self, config: Optional[BocpdConfig] = None):
        self.config = config or BocpdConfig()
        self._dimension: Optional[int] = None
        self._prior_means: Optional[np.ndarray] = None
        self._prior_betas: Optional[np.ndarray] = None
        self._log_joint: np.ndarray = np.array([0.0])
        self._counts: np.ndarray = np.array([0], dtype=np.int64)
        self._sums: Optional[np.ndarray] = None
        self._sumsq: Optional[np.ndarray] = None
        self._n_obs = 0
        self.dropped_mass = 0.0

    @property
    def n_obs(self) -> int:
        return self._n_obs

    @property
    def posterior(self) -> Tuple[float, ...]:
        if self._n_obs == 0:
            return (1.0,)
        return tuple(float(v) for v in np.exp(self._log_joint))

    @property
    def change_probability(self) -> float:
        if self._n_obs == 0:
            return 0.0
        upto = self.config.change_window + 1
        # Clipped against float error in the exponentiation.
        return float(min(max(float(np.sum(np.exp(self._log_joint[:upto]))), 0.0), 1.0))

    def _check_dimension(self, y: np.ndarray) -> None:
        if self._dimension is None:
            self._dimension = int(y.size)
            if self.config.prior_means:
                if len(self.config.prior_means) != self._dimension:
                    raise ValueError("prior_means length does not match the observation dimension")
                self._prior_means = np.asarray(self.config.prior_means, dtype=np.float64)
            else:
                self._prior_means = np.zeros(self._dimension, dtype=np.float64)
            if self.config.prior_betas:
                if len(self.config.prior_betas) != self._dimension:
                    raise ValueError("prior_betas length does not match the observation dimension")
                self._prior_betas = np.asarray(self.config.prior_betas, dtype=np.float64)
            else:
                self._prior_betas = np.full(self._dimension, DEFAULT_PRIOR_BETA, dtype=np.float64)
            self._sums = np.zeros((1, self._dimension), dtype=np.float64)
            self._sumsq = np.zeros((1, self._dimension), dtype=np.float64)
        elif int(y.size) != self._dimension:
            raise ValueError("observation dimension changed mid-stream")

    def update(self, observation: Sequence[float]) -> BocpdStep:
        """Absorb one joint observation; return the new step state."""
        y = np.asarray(observation, dtype=np.float64)
        if y.ndim != 1 or y.size == 0:
            raise ValueError("observation must be a non-empty one-dimensional vector")
        if not bool(np.isfinite(y).all()):
            raise ValueError("observation must be finite")
        self._check_dimension(y)
        assert self._prior_means is not None and self._prior_betas is not None
        assert self._sums is not None and self._sumsq is not None
        log_pred = _student_t_logpdf(
            y,
            self._counts,
            self._sums,
            self._sumsq,
            self._prior_means,
            self.config.prior_kappa,
            self.config.prior_alpha,
            self._prior_betas,
        )
        log_prior_pred = float(log_pred[0])
        # Run 0 has no observations, so its predictive is the
        # prior predictive; every run's predictive above is
        # computed from that run's own statistics.
        hazard = self.config.hazard
        log_growth = self._log_joint + math.log1p(-hazard) + log_pred
        log_changepoint = _logsumexp(self._log_joint) + math.log(hazard) + log_prior_pred
        log_joint = np.concatenate([[log_changepoint], log_growth])
        counts = np.concatenate([[0], self._counts + 1])
        sums = np.vstack([np.zeros((1, self._dimension)), self._sums + y[None, :]])
        sumsq = np.vstack([np.zeros((1, self._dimension)), self._sumsq + (y * y)[None, :]])
        # Cap the posterior: drop the longest runs, count the
        # mass dropped, and renormalise what remains.
        cap = self.config.max_run_length + 1
        if log_joint.size > cap:
            total = _logsumexp(log_joint)
            dropped = float(np.sum(np.exp(log_joint[cap:] - total)))
            self.dropped_mass += dropped
            log_joint = log_joint[:cap]
            counts = counts[:cap]
            sums = sums[:cap]
            sumsq = sumsq[:cap]
        log_joint = log_joint - _logsumexp(log_joint)
        self._log_joint = log_joint
        self._counts = counts
        self._sums = sums
        self._sumsq = sumsq
        self._n_obs += 1
        posterior = np.exp(self._log_joint)
        upto = self.config.change_window + 1
        change_probability = float(min(max(float(np.sum(posterior[:upto])), 0.0), 1.0))
        return BocpdStep(
            step_index=self._n_obs,
            change_probability=change_probability,
            posterior=tuple(float(v) for v in posterior),
            most_likely_run_length=int(np.argmax(posterior)),
            dropped_mass=float(self.dropped_mass),
        )

    def reset(self) -> None:
        """Start a new call: no posterior, no statistics, no dropped mass."""
        self._dimension = None
        self._prior_means = None
        self._prior_betas = None
        self._log_joint = np.array([0.0])
        self._counts = np.array([0], dtype=np.int64)
        self._sums = None
        self._sumsq = None
        self._n_obs = 0
        self.dropped_mass = 0.0


class VoiceContinuity:
    """Ephemeral within-call voice continuity (TDD section 6.7).

    The caller supplies one pooled speaker embedding per
    1 s step of far-end speech. The reference is the mean
    of the first ``reference_steps`` embeddings and is
    frozen for the rest of the call. No kappa is reported
    until the reference is complete. ``reset`` zeroizes
    the reference and drops every embedding: the reference
    is P1 data, session memory only, never compared
    across calls. No encoder is built here; this class is
    the interface an embedding source must feed.
    """

    def __init__(
        self,
        reference_steps: int = 6,
        step_sec: float = DEFAULT_STEP_SEC,
    ):
        if not isinstance(reference_steps, int) or reference_steps < 1:
            raise ValueError("reference_steps must be an int of at least 1")
        if not math.isfinite(step_sec) or step_sec <= 0:
            raise ValueError("step_sec must be positive and finite")
        self.reference_steps = reference_steps
        self.step_sec = float(step_sec)
        self._steps: List[np.ndarray] = []
        self._reference: Optional[np.ndarray] = None
        self._dimension: Optional[int] = None
        self._total_steps = 0

    @property
    def reference_complete(self) -> bool:
        return self._reference is not None

    @property
    def steps_seen(self) -> int:
        return self._total_steps

    @property
    def reference(self) -> Optional[np.ndarray]:
        """A copy of the frozen reference, or None before it is complete."""
        return None if self._reference is None else np.array(self._reference, copy=True)

    def observe(self, embedding: Sequence[float]) -> Optional[float]:
        """Feed one pooled embedding; return kappa, or None while referencing.

        The embedding that completes the reference returns
        None: judging it against a reference it helped form
        would report a trivial similarity of 1.
        """
        vec = np.asarray(embedding, dtype=np.float64)
        if vec.ndim != 1 or vec.size == 0:
            raise ValueError("embedding must be a non-empty one-dimensional vector")
        if not bool(np.isfinite(vec).all()):
            raise ValueError("embedding must be finite")
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            raise ValueError("embedding must not be the zero vector")
        if self._dimension is None:
            self._dimension = int(vec.size)
        elif int(vec.size) != self._dimension:
            raise ValueError("embedding dimension changed mid-call")
        self._total_steps += 1
        if self._reference is not None:
            ref_norm = float(np.linalg.norm(self._reference))
            kappa = float(np.dot(vec, self._reference) / (norm * ref_norm))
            return float(min(max(kappa, -1.0), 1.0))
        self._steps.append(np.array(vec, copy=True))
        if len(self._steps) >= self.reference_steps:
            self._reference = np.mean(np.vstack(self._steps), axis=0)
            self._steps = []
        return None

    def reset(self) -> None:
        """Zeroize the reference and drop every embedding (hang-up)."""
        if self._reference is not None:
            self._reference.fill(0.0)
            self._reference = None
        for step in self._steps:
            step.fill(0.0)
        self._steps = []
        self._dimension = None
        self._total_steps = 0


__all__ = [
    "BocpdConfig",
    "BocpdDetector",
    "BocpdStep",
    "CHANGEPOINT_POSTERIOR_THRESHOLD",
    "DEFAULT_CHANGE_WINDOW",
    "DEFAULT_HAZARD",
    "DEFAULT_MAX_RUN_LENGTH",
    "DEFAULT_PRIOR_ALPHA",
    "DEFAULT_PRIOR_BETA",
    "DEFAULT_PRIOR_KAPPA",
    "DEFAULT_REFERENCE_SEC",
    "DEFAULT_STEP_SEC",
    "VoiceContinuity",
]
