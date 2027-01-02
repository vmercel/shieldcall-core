# Call-centre field test harness and Malik demo

Built 2027-01-01 for the ShieldCall superior detection sprint.
Prof Hafiz Malik asked for a call-centre field test emulation with known
ground truth and a real-time demo at the next meeting.

One command demo:

```bash
cd scripts/fieldtest && ./run_demo.sh
```

Default since 2027-01-02 is the frozen v9 scorer and warn policy
(ADR-057): V2-safe stacker on a 2 s rolling window, OR policy with
scaled accumulator warn 3.25 or EMA 0.80 confirm 2. Measured
5 of 6 spoof scenarios warned, 0 false warns, median time to warn
1.0 s, mean chunk score time about 440 ms against the 500 ms
cadence. It needs torch and transformers. run_demo.sh takes
SHIELDCALL_FIELD_PYTHON, else the Dec 24 ssl venv on this VM,
else the core venv. Old baseline stays reachable with
`./run_demo.sh --scorer baseline`, fixed EMA warn rule.

Full field test set, results saved to `results/`:

```bash
./run_fieldtest.sh
```

Tests:

```bash
~/workspace/shieldcall/shieldcall-core/.venv/bin/python test_harness.py
```

## Honest limits, first

- These are constructed calls. Real ASVspoof 2019 LA utterances are
  stitched together with silence gaps. They are not real calls, not
  real scam speech, and not a real call centre.
- No live carrier. No Twilio account, no websocket serving layer, no
  phone network, no agent desktop. What runs is the Twilio adapter
  class in loopback: wire-format JSON messages in, canonical 10 ms
  frames out. That class is pure and holds no credential, which is
  why loopback needs none.
- ASVspoof has no transcripts, so intent is not measured. The intent
  script label is a field for the real field test. In these scenarios
  it names the script the call stands for, nothing more.
- The baseline scorer is a floor. LFCC plus GMM was 22.2% utterance
  EER on unseen attacks in the Dec 24 work. Expect missed warns,
  mainly on voice conversion. The harness is built so a better
  detector drops in without changing scenarios or metrics.
- False warnings per hour from a few minutes of bona fide speech is a
  small-sample rate. One false warn in two minutes reads as 30 per
  hour. Treat the count and the bona fide seconds as the real result.

## What is loopback proven, and what is not

Proven by a run here:

- Twilio Media Streams wire format (connected, start, 20 ms mu-law
  media messages, stop) through the shipped `TwilioMediaStream`
  adapter, into canonical frames, assembled into 0.5 s chunks.
- Chunk by chunk scoring with per-chunk timing recorded.
- Warn rule, abstention, and the four field metrics on known labels.
- G.711 mu-law damage on every chunk, because the wire is 8 kHz
  mu-law. The codec scenario adds a real ffmpeg G.711 round trip
  before the wire, so that audio takes codec damage twice.

Not proven:

- The serving layer (`shieldcall/serve/http_app.py`) under a real
  websocket, provider auth, consent ledger checks on a live stream.
- Telnyx, Vonage, Asterisk, SIPREC, FreeSWITCH, Amazon Connect
  adapters in loopback. Only Twilio is wired into this harness today.
  The others have the same pure-adapter shape and unit tests in the
  repo, but this harness has not run audio through them.
- Any carrier path, call-centre platform, agent alerting, latency
  under concurrent calls, or behaviour on real scam calls.
- Intent or scam-script detection. No transcripts in this data.

## Ground truth scenario format

`results/scenarios.json` holds the full record. One scenario:

```json
{
  "scenario_id": "switch_real_to_fake",
  "kind": "mid_call_switch",
  "intent_script": "caller_asks_for_one_time_code",
  "constructed": true,
  "gap_sec": 0.4,
  "segments": [
    {
      "utt": "LA_E_...",
      "speaker": "LA_....",
      "attack": "bonafide",
      "attack_family": "bonafide",
      "caller_type": "bona_fide",
      "codec_path": "twilio_mulaw_8k",
      "intent_label": "not_measured",
      "source_path": ".../LA_E_....flac",
      "cache_split": "test",
      "cache_index": 1234,
      "t_start": 0.0,
      "t_end": 3.21
    }
  ],
  "duration_sec": 18.4,
  "fake_start_sec": 7.1
}
```

Field notes:

- `caller_type`: `bona_fide` or `spoof`. A mid-call switch is a
  scenario whose segments change caller type part way through.
- `attack`: `bonafide` or A01 to A19. `attack_family`: TTS, VC, or
  TTS_VC, per the ASVspoof README mapping recorded in the repo
  benchmark doc.
- `codec_path`: every codec step in order, for example
  `ffmpeg_g711_mulaw_roundtrip+twilio_mulaw_8k`.
- `intent_label`: per segment. `not_measured` here. In a real field
  test this is where the script stage label goes, for example
  `asks_for_one_time_code`, filled by the test script or an annotator.
- `t_start` and `t_end`: seconds in the constructed call. Silence
  gaps sit between segments and belong to no segment.

## Scenario set

All utterances come from the ASVspoof test split: held-out speakers,
attacks A07 to A19 unseen in training. Train and dev stay out of the
scenarios. Picks are seeded and never reuse an utterance.

| Scenario | What it tests |
|---|---|
| bona_fide_only | Real caller, 4 turns. False warn check. |
| spoof_tts_only | TTS A08 and A09 only. |
| spoof_vc_only | VC A17 and A18 only. Hard case for the baseline. |
| switch_real_to_fake | Real turns, then TTS A10 mid-call. |
| switch_real_to_fake_vc | Real turns, then VC A19 mid-call. |
| codec_degraded | Real then TTS A12, ffmpeg G.711 round trip plus wire. |
| short_caller_speech | About 1 s of TTS A08, then hangup. |
| short_bona_fide | About 1 s of real speech, then hangup. |
| long_bona_fide | 8 real turns. Feeds the false warn rate. |

## How audio is fed

1. Segment audio is read at 16 kHz. Codec scenario segments go
   through ffmpeg `pcm_mulaw` encode at 8 kHz and decode back.
2. Segments are joined with 0.4 s silence gaps. Segment times are set
   from the real joined lengths.
3. Default feed `twilio_loopback`: resample to 8 kHz, mu-law encode,
   send 20 ms media messages to `TwilioMediaStream`, collect 10 ms
   canonical frames, assemble 0.5 s scorer chunks.
4. Feed `direct_16k` skips the adapter and codec. It exists for
   comparison, not as the headline path.
5. Pace: default is faster than real time, with scorer wall time
   recorded per chunk in `results/chunks.csv`. `--pace 1.0` sleeps so
   chunks arrive at real-time pace, for the meeting demo.

## Scorer interface

A scorer is any class with `reset(call_id)` and `score_chunk(chunk)`
returning `{"prob_spoof": float}` or
`{"prob_spoof": None, "abstain_reason": str}`. The chunk carries
float32 mono samples, sample rate, call times, and the feed name.
Ground truth segments ride on the chunk for the harness only. A
scorer must not read them.

Drop in a new detector with no harness change:

```bash
./run_demo.sh --scorer my_module:MyDetector
./run_fieldtest.sh --scorer my_module:MyDetector
```

Shipped scorers:

- `frozen_v9` (default): field_scorer.py FrozenFieldScorer, frozen
  config and weights in `weights/`, warn policy from policy.py.
  See ADR-057 for gates and limits, including the calibration
  false warn rate of about 36 per bona hour.
- `baseline`: LFCC frames from the actual chunk audio, diagonal GMM
  bona fide vs spoof trained on train-split audio put through the
  same wire path, Platt calibration on dev wire audio. Clean-cache
  training was measured first and failed on the wire: dev utterance
  AUC 0.92 clean, 0.78 wire. Domain-matched training fixed it to
  0.80 chunk AUC on dev wire audio. First run
  trains and caches `results/baseline_lfcc_gmm.npz`. Abstains on
  low-energy chunks and chunks under 0.25 s.
- `pipeline`: the existing ShieldCall pipeline acoustic score on the
  wire audio. Near chance on ASVspoof. Slow: about 0.6 s of compute
  per second of audio on this VM with shadow off.

## Warn rule and metrics

Warn rule, fixed for every scorer so numbers compare: exponential
smoothing alpha 0.5 over chunk probabilities, warn when the smoothed
score is at or over 0.80 for 2 consecutive scored chunks. The 0.80
point was picked on dev wire audio: bona fide chunk rate over
threshold was 12.9% at 0.65 and 1.6% at 0.80. A call centre cannot
run at the lower point.. The warn
stays active until the smoothed score drops under 0.40 for 2 chunks,
then it can fire again as a new event.

Metrics per scenario and in aggregate, saved to
`results/metrics.json`, `results/metrics.csv`, and per-chunk detail
in `results/chunks.csv`:

- False warnings per hour of bona fide speech. A warn starting in a
  bona fide or gap chunk is false. A warn starting in a spoof or
  mixed chunk is true. Mixed means both caller types overlap the
  chunk by more than 50 ms.
- Time to warn: seconds from the first fake segment start to the end
  of the chunk where the first true warn fired. Null if no warn.
- Abstention rate: abstained speech chunks over speech chunks.
- Warn precision: true warns over all warn events.

## Measured run, 2027-01-01, this VM

Full set: 9 scenarios, 90.4 s audio, 39.6 s bona fide, 40.0 s spoof.
Baseline scorer, Twilio loopback feed.

| Warn threshold | False warns | True warns | Precision | Spoof scenarios warned | Median time to warn |
|---|---|---|---|---|---|
| 0.80 (default) | 0 | 3 | 1.0 | 3/6 | 3.5 s |
| 0.65 | 4 | 6 | 0.6 | 6/6 | 2.4 s |

Abstention 9.2% of speech chunks at both points. The 0.65 point
catches every fake scenario and false-warns 4 times in 40 seconds of
real speech. That rate is not usable in a call centre. The 0.80 point
misses both mid-call switches (A10, A19) and the codec case (A12).

Existing pipeline scorer, same harness, threshold 0.80: 4/6 spoof
scenarios warned, 3 false warns, precision 0.57, median time to warn
3.6 s, abstention 12.5%. Wall time 85 s for 90 s of audio on this
shared VM. Results in `results_pipeline/`.

Baseline speed: 3.4 s wall for 90.4 s of audio, real-time factor
0.038, mean chunk score time under 2 ms. First run trains the
baseline in about 54 s and caches `results/baseline_lfcc_gmm.npz`.

## For the Malik meeting

Run `./run_demo.sh --pace 1.0` for real-time pace. The demo set is
89 seconds of audio after silence trimming, so about a minute and a
half at real-time pace. Faster than real time it finishes in about
5 seconds on this VM, model already cached. First run on a fresh
machine trains the baseline first, about one minute. The dial prints per chunk with ground truth
beside it, so he can see the score move at the switch point and see
where it fails. Say the limits out loud: constructed calls, loopback
adapter, baseline scorer, no carrier. The ask that follows from this
harness is labelled real call-centre audio with known ground truth,
which is the one input that turns this emulation into a field test.
