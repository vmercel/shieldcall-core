#!/usr/bin/env bash
# Phase 12b runner: one-class bona fide head on the Phase 12 features. Run after run.sh (same mode).
# Usage: bash phases/phase12/run_oneclass.sh smoke|full    (no new extraction; scores 2021 only if it wins on 2019 dev)
set -euo pipefail
MODE="${1:-smoke}"
case "$MODE" in smoke|full) ;; *) echo "usage: bash phases/phase12/run_oneclass.sh smoke|full"; exit 1;; esac
cd "$(dirname "$0")"
source ../phase8/.venv8/bin/activate
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -i"
TAR=""; [ "$MODE" = full ] && TAR="$PWD/../phase7/work/ASVspoof2021_LA_eval.tar.gz"
[ -f "out/$MODE/selection.json" ] || { echo "run 'bash phases/phase12/run.sh $MODE' first"; exit 1; }
echo "== 1/4 one-class candidates on 2019 dev"
$CAF python3 phase12_oneclass.py select --mode "$MODE"
echo "== 2/4 final fit (only if it beats the Phase 12 winner on dev)"
python3 phase12_oneclass.py final --mode "$MODE"
if [ ! -f "out/${MODE}_oc/model12.npz.none" ]; then
  echo "== 3/4 scoring ASVspoof 2021 LA"
  $CAF python3 phase12_oneclass.py eval --mode "$MODE" --tar "$TAR"
fi
echo "== 4/4 summary"
python3 phase12_oneclass.py summary --mode "$MODE"
