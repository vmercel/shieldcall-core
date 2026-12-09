# Phase 13: fine-tuned front end

Phase 8 and Phase 12 freeze wav2vec2 and fit a linear head. Phase 13 fine-tunes Phase 8's own front end (wav2vec2-base, first 4 layers)
on the same 2019 clips and channel views, and scores 2021 LA only if it beats Phase 8 and the Phase 12 winner on 2019 dev.
Rules: `PROTOCOL.md`.

On the Mac, after Phase 12 has run in the same mode:

    bash phases/phase13/run_phase13.sh smoke     # pipeline check, numbers mean nothing
    bash phases/phase13/run_phase13.sh full      # several hours; resumable

Then upload `phases/phase13/phase13_report_<mode>.zip`.

Offline wiring check (no downloads, random small model): `python3 phases/phase13/smoke_offline.py`.
