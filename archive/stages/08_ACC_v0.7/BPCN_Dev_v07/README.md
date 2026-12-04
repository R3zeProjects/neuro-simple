# BPCN-ACC v0.7

Experimental optimization of BPCN-ACC v0.6.

- `compute.py`: unchanged previous reference implementation.
- `optimize.py`: reference, fast, operator and optional event variants.
- `event_bench.py`: paired event compaction equivalence and timing.
- `results.json`, `event_results.json`, `run.log`, `event.log`: measured results.
- `REPORT.md`: methodology, results and limitations (Russian).

Run in this folder:

```sh
python -m pip install torch numpy scikit-learn
python optimize.py --out results_new.json
python event_bench.py
```

CPU/PyTorch research prototype; fixed topology, synthetic tasks, no biological simulation. No trained checkpoint is included. Event mode was verified on shared random weights, not independently trained.
