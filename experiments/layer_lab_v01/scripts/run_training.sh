#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
printf '%s\n' 'local 11' 'external 11' 'external_matched 11' 'inside_early 11' 'inside_late 11' 'local 22' 'external 22' 'external_matched 22' 'inside_early 22' 'inside_late 22' | xargs -P 4 -n 2 sh -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/layer_trial.py --mode "$0" --seed "$1" --steps 200 > "logs/${0}_${1}.log" 2>&1'
touch training_done
