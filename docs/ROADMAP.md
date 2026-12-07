# ShieldCall Roadmap

Ranked backlog. Each item says what is missing, why it matters, and
what "done" means. Ranks are by what most strengthens the project for
a technical reviewer (grant panel, accelerator, cloud-credit program,
pilot partner) per unit of work. Updated 2026-12-06. The daily
development run takes the top open item it can finish in one sitting
and records the result in `docs/INNOVATION_LOG.md`.

Ground truth for every claim below is in `docs/results/`,
`docs/NOVELTY.md` and the ADRs. Nothing here is a result.

## A. Gaps a technical reviewer will find first

1. **The live path does not run the best measured detector.**
   The wav2vec2-based heads reach 11.78% pooled EER on the full
   ASVspoof 2021 LA eval (Phase 8) and 16.7% on In-the-Wild through
   G.711 (Phase 11), but they run offline or in shadow. The live
   CSCF path still scores with the repository scorer, which is near
   chance on the Phase 2 subset (EER 41 to 47%). Done means: a Tier 1
   SSL scorer behind the risk-triggered cascade (ADR-016) is promoted
   from shadow by the seven-day gate (ADR-022), with its live
   per-call CPU measured by `scripts/load_test_telnyx.py`.
2. **No real phone-call audio.** Every acoustic number is on corpora
   (ASVspoof, In-the-Wild), and the language numbers are on
   LLM-generated dialogues that a TF-IDF model separates perfectly.
   Done means: a consented lab corpus recorded over real carrier
   paths (Telnyx test numbers through `/v1/ingest/telnyx`), bona fide
   and cloned voices, with a data card and locked splits.
3. **Language scoring without real ASR.** Linguistic experiments
   inject text. Done means: Deepgram (already wired,
   `SHIELDCALL_ASR_PROVIDER`) or Whisper in the loop on the lab
   corpus, with word error rate and the scam-script score's drop
   under that error rate.
4. **Telnyx stream signatures are not verified.** Telnyx signs each
   media-stream connection (Ed25519); the route checks only the
   per-integration token (ADR-011 follow-up). Done means: signature
   and timestamp check with the account public key, replay window,
   and tests with Telnyx's published vectors.
5. **Time to warning on real calls.** The harness exists (ADR-019)
   but has only synthetic inputs. Done means: median and p90 seconds
   from first scam cue to a WARN on the lab corpus.
6. **Cost per protected call-minute.** Now measurable: 0.29 cores per
   call and 4 calls per 4 vCPU host at p99 13 ms (ADR-028). Done
   means: the same harness on one or two named cloud instance types,
   turned into dollars per 1,000 call-minutes, with ASR priced
   separately.

## B. Candidate inventions (check `docs/PRIOR_ART.md` before filing)

None is filed. `docs/PATENT_PATHWAY.md` has the filing route. A
candidate is worth a provisional only once it has a measured result
in `docs/results/` that beats a stated baseline.

1. **Channel Passport conditioning** (ADR-007, ADR-026, ADR-027): a
   per-call vector of the channel actually observed (declared codec
   and rate from the ingest envelope plus measured bandwidth, loss
   and level) that selects a per-cell calibration (ADR-005, ADR-023)
   for the spoof score. Needs: a held-out result showing per-cell
   calibration lowers actDCF versus pooled calibration on real codec
   paths.
2. **Mid-call voice handoff detection without voiceprints**
   (ADR-024): BOCPD over the joint Tier 0 and continuity stream, with
   the reference embedding built from the call's own first seconds
   and zeroized at hang-up. Needs: splice traffic with labels and an
   AUC of 0.75 or better (the ADR's own bar).
3. **Belief-state warning agent** (ADR-002): choose monitor, warn,
   challenge or escalate by information gain minus interruption cost,
   never by a raw score threshold. Needs: the closed-loop result to
   survive real sensor scores (NOVELTY.md lists it as open).
4. **Risk-triggered cascade on a phone line** (ADR-016): cheap Tier 0
   on every frame, expensive Tier 1 only in triggered windows. This
   is also the scalability lever (C.1). Needs: detection parity with
   always-on Tier 1 at a measured fraction of its CPU.
5. Kept only if a powered test passes: stage-aligned coupling of
   scam-script stage and acoustic anomaly timing (SAPC). Audio AUC is
   0.47 at n = 6 today, so it is not a claim.

## C. Scalability

Measured with `scripts/load_test_telnyx.py` (ADR-028). Today, on 4
vCPU: 4 calls keep pace at p99 13 ms; 6 to 8 calls hold a 7 ms median
with 1.5% of decisions past 20 ms; 12 calls fall behind.

1. **Keep Tier 1 off the per-frame path.** An SSL model on every
   frame would cost far more than the 0.29 cores per call today. The
   cascade (B.4) must gate it, and the harness must be rerun with
   Tier 1 live before any cap is raised.
2. **Move G.711 decode, framing and envelope handling into the
   shard.** Send raw payload bytes; the front process should only
   route. Rerun at 8 and 12 calls.
3. **Cut remaining per-frame CPU.** After the moment fix, the
   residual fingerprint, Hilbert envelope and percentiles dominate.
   Batch a push's frames into one vectorized call; no new
   dependencies.
4. **Band-pass filter restarts every push.** `_bandlimit_telephone`
   runs `lfilter` with no carried state, so every 20 ms packet starts
   with a filter transient. Carry state (`sosfilt` with `zi`). This
   changes scores, so it needs a re-baseline, not a silent fix.
5. **Admission from measured load.** Readiness should come from shard
   queue depth and the p99 of the last minute, not only the frame
   EWMA, and `SHIELDCALL_MAX_CALLS` should default from a stored
   harness run for the host.
6. **Restart a dead shard.** Today its calls fail open and new calls
   avoid it; the pool should replace it.
7. **UDP listeners off the event loop.** Asterisk and SIPREC still
   push from datagram callbacks; give them the same offload as the
   websocket routes.
8. **More than one host.** Route by call id (consistent hash) at the
   load balancer so `POST /v1/calls` and the media stream land on the
   same sidecar; sidecars share nothing.
9. **Load harness in CI** at 1 and 2 calls as a latency regression
   gate.
