#!/usr/bin/env bash
# Phase 13 runner: fine-tune the Phase 8 front end (wav2vec2-base, first 4 layers) end to end.
# Usage: bash phases/phase13/run_phase13.sh smoke|full    (resumable: if it stops, run the same command again)
#   smoke: a short pipeline check on a few hundred clips (numbers mean nothing)
#   full : 3 epochs on the Phase 8 training clips, judged on 2019 dev against Phase 8 and the Phase 12 winner,
#          then one scoring of ASVspoof 2021 LA only if it wins on dev (several hours; plug the Mac in)
# Run Phase 12 first in the same mode (bash phases/phase12/run.sh <mode>): its 2019 dev selection is the bar to beat.
set -euo pipefail
MODE="${1:-smoke}"
case "$MODE" in smoke|full) ;; *) echo "usage: bash phases/phase13/run_phase13.sh smoke|full"; exit 1;; esac
cd "$(dirname "$0")"
[ -f "../phase12/out/$MODE/selection.json" ] || { echo "run 'bash phases/phase12/run.sh $MODE' first (Phase 13 is judged against its selection)"; exit 1; }
source ../phase8/.venv8/bin/activate
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -i"
TAR=""; [ "$MODE" = full ] && TAR="$PWD/../phase7/work/ASVspoof2021_LA_eval.tar.gz"
echo "== 1/6 2019 LA channel views as audio (same clips, codecs and pseudo-spoofs as Phase 8)"
$CAF python3 phase13.py views --mode "$MODE"
echo "== 2/6 fine-tune on all training attacks"
$CAF python3 phase13.py train --mode "$MODE" --run full
echo "== 3/6 fine-tune without A05/A06 (for the leave-attacks-out score)"
$CAF python3 phase13.py train --mode "$MODE" --run loao
echo "== 4/6 selection on 2019 dev only"
python3 phase13.py select --mode "$MODE"
echo "== 5/6 scoring ASVspoof 2021 LA (full mode: only if it beat Phase 8 and Phase 12 on dev)"
$CAF python3 phase13.py eval --mode "$MODE" --tar "$TAR"
echo "== 6/6 summary"
python3 phase13.py summary --mode "$MODE"
