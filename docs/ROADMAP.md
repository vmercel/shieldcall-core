# ShieldCall Roadmap

Ranked backlog. Each item says what is missing, why it matters, and
what "done" means. Ranks are by what most strengthens the project for
a technical reviewer (grant panel, accelerator, cloud-credit program,
pilot partner) per unit of work. Updated 2026-12-07 (section D added). The daily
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
3. **Cut remaining per-frame CPU.** Partly done 2026-12-07 (exact
   speedups, 6.0 to 4.2 ms per packet; INNOVATION_LOG). After the moment fix, the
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

## D. Next-generation detection (added 2026-12-07)

Ideas Mercel proposed on 2026-12-07, adapted to a phone-audio
product and ranked in build order. They are ideas, not results; each
"done" line is what would make one a result. Sources were checked
before being cited here (table at the end of this section).

1. **Confidence-gated cascade, server and on-device.** A tiny
   always-on audio screener runs on every frame; the heavy detectors
   sleep until it fires. Wake triggers: a Tier 0 anomaly or a
   change point (ADR-016, ADR-024); the scam-script tracker reaching
   a money or credential stage (a request to pay, wire, buy gift
   cards or read a code); or a user tap. This merges A.1, B.4 and
   C.1: it is how the wav2vec2 heads (Phase 8 and Phase 11) can go
   live without multiplying the 0.29 cores per call measured in
   ADR-028, and it is the route past the 8 to 12 call ceiling on a
   4 vCPU host. On the phone (Live Protect), the screener and the
   heavy model run on the device's NPU, so audio never leaves the
   handset. Quantization costs accuracy: DeFakeQ cut video
   detectors to 10 to 20 percent of their size while keeping about
   90 percent of baseline accuracy, so the quantized screener needs
   its own measured miss rate. Video checks (facial blood flow,
   lip-sync) apply only if ShieldCall adds video calls. Done means:
   the share of frames that reach Tier 1, detection within one point
   of always-on Tier 1 on ASVspoof 2021 LA and In-the-Wild through
   G.711, server CPU per call from `scripts/load_test_telnyx.py` at 8
   and 16 calls, and on-device latency and battery drain on one
   mid-range Android phone.
2. **Codec-level scoring before decode.** Score what the compressed
   call stream already exposes: packet sizes and their spread,
   arrival jitter, RTP sequence and timestamp regularity,
   silence-suppression and comfort-noise patterns (DTX, SID frames),
   Opus TOC and frame-size patterns, AMR frame types. A cloned voice
   injected through a virtual microphone or a streaming TTS pipeline
   may pace packets and silences differently from a person on a
   handset. The ingest adapters already count gaps and packets, and
   the Channel Passport (ADR-026, ADR-027) already carries codec and
   rate, so this extends existing code. Video precedent: DeepSFU
   (SIGCOMM 2026) screens conferencing streams in the compressed
   domain, and CU Boulder reports 143 times less compute for the same
   result. Limits to test, not assume: G.711 is fixed-rate, so its
   only codec signal is timing and silence; most of these features
   describe the caller's network, not the voice; carrier
   transcoding can erase them. Whether anyone does this for voice is
   unknown until a search is logged in `docs/PRIOR_ART.md`. Done
   means: a labelled set of real calls over Telnyx (people on
   handsets versus TTS and voice-conversion pipelines on softphones),
   a packet-only classifier's AUC against a shuffled-label control,
   and the same AUC per carrier and codec.
3. **In-band challenge-response.** Ultrasonic chirps cannot work: a
   phone line passes about 300 to 3400 Hz. The challenge has to live
   in the band and in the conversation. Candidates, cheapest first:
   - **Barge-in response.** When the protected user (or a prompt from
     the app) cuts in, a person stops or yields within a few hundred
     milliseconds; many streaming voice pipelines keep talking or
     yield after a fixed buffer delay.
   - **Unpredictable question timing.** Response onset and
     turn-taking after an unscripted question, compared with the
     caller's own earlier turns, not a global threshold.
   - **Probe echo path.** A faint, imperceptible in-band probe on the
     user's outbound leg, then a check on the inbound leg for the
     acoustic echo a real handset leaks. A hypothesis only: echo
     cancellers may remove it.
   This uses the DefenseAgent's CHALLENGE action (ADR-002) and its
   one-challenge-per-call budget (`runtime/slo.py`). It stays
   recommend-only and consented, and a positive means "likely an AI
   voice", not "scam", since banks and clinics also use AI voices.
   Done means: response-latency distributions for people versus at
   least two real-time voice-clone pipelines over a real phone path,
   a ROC curve, and a consent protocol.
4. **Parked: optical (diffractive) neural networks.** A UCLA group
   screened 15 videos per optical pass at 97.79 percent average
   accuracy, and 18 at 96.13 percent, on Celeb-DF and VEO-3 videos
   (eLight, 2026). It needs photonic hardware and works on video, so
   it does not fit a phone-audio product today. Revisit if ShieldCall
   adds video calls or a carrier partner offers photonic inference.

**Sources** (checked 2026-12-07; only verified ones are cited above):

| Claim | Status | Source |
|---|---|---|
| DeepSFU, compressed-domain deepfake screening for video conferencing | Verified: SIGCOMM 2026, pp. 1315 to 1329, DOI 10.1145/3789240.3829184; 143 times less compute per CU Boulder. Not confirmed from what was read: VP9, packet sizes and motion vectors as the exact features | colorado.edu/today, 2026-10-12; experts.colorado.edu pubid 521639 |
| Optical diffractive network screening 18 video streams | Verified, with a correction: 97.79 percent at 15 videos, 96.13 percent at 18 (not "nearly 98 percent" at 18) | eLight 2026, DOI 10.1186/s43593-026-00143-y (ScienceDaily, 2026-10-01) |
| DeFakeQ forgery-aware quantization | Verified: 10 to 20 percent of original size, up to about 90 percent of baseline accuracy, video detectors | arXiv 2604.08847 |
| Honor Magic 7 Pro on-device deepfake detection | Verified: video, on-device | TIME Best Inventions 2025 |
| Compressed-domain video detection with H.264 motion vectors (prior art for D.2) | Verified | arXiv 2311.10788 |
| A deepfake cannot simulate physical light and sound responses in under 50 ms | Not verified; not cited | adaptivesecurity.com blog, arXiv 2607.06872 (not read) |
| 50 to 300 ms latency window, ensemble battery cost, rPPG and lip-sync cascade details | Not verified; not cited | ijcrt.org, jsrtjournal.com, mdpi.com, fast.io, incode.com |
| techxplore DeepSFU story | Page did not load; the CU Boulder release covers the same work | techxplore.com |
