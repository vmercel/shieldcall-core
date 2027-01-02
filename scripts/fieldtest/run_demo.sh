#!/bin/sh
# Default scorer frozen_v9 needs torch and transformers, which the
# core .venv does not carry. SHIELDCALL_FIELD_PYTHON overrides.
# Fallback order: that env var, the Dec 24 ssl venv on this VM,
# then the core .venv (baseline scorer only there).
cd "$(dirname "$0")"
PY="${SHIELDCALL_FIELD_PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$HOME/workspace/ieee-sp-alignment-tta-real-audio/.venv-ssl/bin/python" ]; then
    PY="$HOME/workspace/ieee-sp-alignment-tta-real-audio/.venv-ssl/bin/python"
  else
    PY="../../.venv/bin/python"
  fi
fi
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 exec "$PY" demo.py "$@"
