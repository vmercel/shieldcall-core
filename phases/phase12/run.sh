#!/usr/bin/env bash
# Phase 12 runner. Usage: bash phases/phase12/run.sh smoke|full    (resumable: if it stops, run the same command again)
#   smoke: a 15-30 minute pipeline check on a few hundred clips (numbers mean nothing)
#   full : baseline reproduction + selection on 2019 dev + one scoring of ASVspoof 2021 LA (several hours; plug the Mac in)
set -euo pipefail
MODE="${1:-smoke}"
case "$MODE" in smoke|full) ;; *) echo "usage: bash phases/phase12/run.sh smoke|full"; exit 1;; esac
cd "$(dirname "$0")"
echo "== 1/6 baseline: Phase 8 on ASVspoof 2021 LA ($MODE); reuses an earlier Phase 8 run if one is on disk"
bash ../phase8/run.sh "$MODE"
source ../phase8/.venv8/bin/activate
python -m pip install -q -r requirements.txt
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -i"
TAR=""; [ "$MODE" = full ] && TAR="$PWD/../phase7/work/ASVspoof2021_LA_eval.tar.gz"
echo "== 2/6 ASVspoof 2019 LA features for three front ends (wav2vec2-base L4, WavLM-base-plus, XLS-R-300M L12)"
$CAF python3 phase12.py extract --mode "$MODE"
echo "== 3/6 selection on 2019 dev only"
$CAF python3 phase12.py select --mode "$MODE"
echo "== 4/6 final fit on 2019 train+dev"
python3 phase12.py final --mode "$MODE"
echo "== 5/6 scoring ASVspoof 2021 LA with the winner"
$CAF python3 phase12.py eval --mode "$MODE" --tar "$TAR"
echo "== 6/6 summary"
python3 phase12.py summary --mode "$MODE"
