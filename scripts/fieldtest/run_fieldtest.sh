#!/bin/sh
# See run_demo.sh for python selection. SHIELDCALL_FIELD_PYTHON overrides.
cd "$(dirname "$0")"
PY="${SHIELDCALL_FIELD_PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$HOME/workspace/ieee-sp-alignment-tta-real-audio/.venv-ssl/bin/python" ]; then
    PY="$HOME/workspace/ieee-sp-alignment-tta-real-audio/.venv-ssl/bin/python"
  else
    PY="../../.venv/bin/python"
  fi
fi
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 exec "$PY" run_fieldtest.py "$@"
