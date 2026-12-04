#!/bin/sh
# Run from a fresh extraction. No network downloads are performed by this script.
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=${PYTHON:-python}
./build_v04.sh
"$PYTHON" -m pytest -q tests/test_v04.py
case "${1:-verify}" in
 verify) exit 0 ;;
 bench)
   "$PYTHON" -m benchmarks.store_bench
   "$PYTHON" -m benchmarks.text_bench_v04
   "$PYTHON" -m benchmarks.paired_text_speed
   ;;
 retrain)
   for s in 11 22; do
     "$PYTHON" -m svyaz4.train_router --seed "$s" --n 10000 --epochs 6 --output "weights_v04/router_initial_${s}.pt"
     "$PYTHON" -m svyaz4.train_router --seed "$s" --n 16000 --epochs 6 --expanded --resume "weights_v04/router_initial_${s}.pt" --output "weights_v04/router_${s}.pt"
     "$PYTHON" -m benchmarks.qa_bench --seed "$s" --steps 240
   done
   ;;
 *) echo 'Usage: ./reproduce_v04.sh [verify|bench|retrain]' >&2; exit 2;;
esac
