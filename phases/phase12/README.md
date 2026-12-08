# Phase 12: stronger frozen SSL front ends and fusion with Phase 8

Selects on ASVspoof 2019 LA only, then scores one model on ASVspoof 2021 LA. Design and rules: `PROTOCOL.md`.
Uses Apple Silicon GPU (MPS) or CUDA when present, CPU otherwise. Needs about 15 GB of free disk and 16 GB of RAM.

    git pull && bash phases/phase12/run.sh smoke     # pipeline check, 15-30 min, numbers mean nothing
    bash phases/phase12/run.sh full                  # several hours; resumable, run the same command again if it stops

Steps: (1) reproduce Phase 8 on 2021 LA with the unchanged Phase 8 code (reuses an earlier run if `phases/phase8/out` is on disk),
(2) 2019 features for three front ends, (3) selection on 2019 dev, (4) final fit, (5) one scoring of 2021 LA, (6) summary and `phase12_report_<mode>.zip`.

Optional, after `run.sh` (same mode): a one-class bona fide head on the same features, scored on 2021 only if it beats the Phase 12 winner on 2019 dev
(`PROTOCOL_ONECLASS.md`). No new extraction.

    bash phases/phase12/run_oneclass.sh smoke     # minutes
    bash phases/phase12/run_oneclass.sh full      # selection is minutes; a 2021 scoring, if any, takes as long as Phase 12's
