# SVYAZ Layer Placement Lab v0.1

Separate research branch. See REPORT.md and summary.json for verified results. The SVYAZ_v04 directory is the original source dependency, with CPU shared libraries compiled for this run. No original project files or checkpoints modified. New checkpoints in root: 10 text models and 10 structured models; these are separate models, not the original v0.4 weights.

## Reproduction (Linux x86-64 AVX2/FMA, CPU)

Install compatible PyTorch, numpy, scikit-learn, numba and dependencies of SVYAZ_v04/requirements.txt. Set CORPUS_DIR to gensim test data containing lee.cor and lee_background.cor; hashes in extra_checks.json. Raw Lee text is not redistributed.

```sh
(cd SVYAZ_v04 && ./build_v04.sh)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rm -f training_done text_bench_done struct_training_done all_done
sh run_training.sh
sh run_bench_and_struct.sh
python extra_checks.py
python make_report.py
```

Scripts run up to four CPU training processes; reduce xargs -P 4 if available memory is limited. Timing depends on hardware. Training overwrites new lab checkpoints/results only; preserve a copy if necessary. Test_data contains exact structured datasets and text sampling offsets (including training draws). Original source hashes available in SVYAZ_v04/SHA256SUMS.txt. No CUDA, no 100M benchmark, no complete production migration. Raw JSON logs distinguish host-only, legacy and disabled readouts.
