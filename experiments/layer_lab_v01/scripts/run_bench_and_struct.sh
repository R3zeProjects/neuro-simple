#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [ ! -f training_done ]; do sleep 2; done
for s in 11 22; do python src/layer_trial.py --bench --seed "$s" > "logs/paired_${s}.log" 2>&1; done
touch text_bench_done
printf '%s\n' 'local 11' 'external 11' 'external_matched 11' 'inside_early 11' 'inside_late 11' 'local 22' 'external 22' 'external_matched 22' 'inside_early 22' 'inside_late 22' | xargs -P 4 -n 2 sh -c 'python src/structured_trial.py --mode "$0" --seed "$1" --steps 120 > "logs/struct_${0}_${1}.log" 2>&1'
touch struct_training_done
for s in 11 22; do python src/structured_trial.py --bench --seed "$s" > "logs/struct_paired_${s}.log" 2>&1; done
touch all_done
