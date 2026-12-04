#!/bin/bash
set -e
cd "$(dirname "$0")"
# Do not time against running lab evaluations.
while ps -eo args | grep -q '^python fresh_eval.py'; do sleep 1; done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python paired_timing_v02.py
