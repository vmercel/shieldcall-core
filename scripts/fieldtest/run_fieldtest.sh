#!/bin/sh
cd "$(dirname "$0")"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 exec ../../.venv/bin/python run_fieldtest.py "$@"
