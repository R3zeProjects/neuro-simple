# Round 2 — resource optimization and verification

Original revision: `503059e5d7f4c16eb4c04d5972de495ac74a0a56`. Previous revision: `411d4add3bd1cfd8d9902f36d48a192efff8ed38`. Candidate adds packed BM25, an opt-in lossless SQLite codec and compact BPCN inference. Default public behavior is retained; new storage and compact-core modes are opt-in.

## Measured three-way comparison

Linux x86_64, AMD EPYC 9V74, 4-core cgroup quota, 4 GiB cgroup memory limit, Python 3.13.5, NumPy 2.3.5; single BLAS/OMP thread. Three seeds (42,43,44), independent processes, median. Final BM25 candidate was remeasured on the same seeds after reducing index-construction temporaries; this final set was not interleaved with the earlier baseline runs. All nine matched workload/seed comparisons preserved SHA-256 output digests.

| Workload / metric | Original | Previous | Round 2 | Original / round 2 |
|---|---:|---:|---:|---:|
| BM25 / CPU ms, 50k docs, 28 queries | 2024.59 | 1491.74 | 62.90 | 32.19x |
| BM25 / peak process RSS MiB | 168.77 | 165.21 | 81.83 | 2.06x |
| Hash embedder / CPU ms, 20k texts | 2310.42 | 2365.17 | 1508.85 | 1.53x |
| SQLite sparse fixture / peak RSS MiB | 254.44 | 80.66 | 80.97 | 3.14x |
| SQLite sparse fixture / file bytes | 24637440 | 24637440 | 2129920 | 11.57x |
| SQLite sparse fixture / first query wall ms | 121.55 | 20.76 | 23.74 | 5.12x |
| SQLite sparse fixture / 30 queries CPU ms | 60.90 | 43.95 | 39.70 | 1.53x |
| SQLite sparse fixture / reopen CPU ms | 157.01 | 24.48 | 49.37 | 3.18x |
| SQLite sparse fixture / ingest CPU ms | 1332.72 | 817.34 | 856.01 | 1.56x |

SQLite test uses 12,000 FP32 vectors of dimension 384 with 16 nonzero values each; zero first component avoids the old legacy BLOB discriminator defect. The storage mode is lossless but changes the on-disk format for newly compressed rows. Dense semantic embeddings may compress far less. Reopen CPU is about 2x worse than V1 due to decompression, and first query is 14% slower than V1. Compressed rows cannot be read by older versions. The opt-in codec does not automatically migrate existing data. The hash benchmark uses repeated vocabulary. Results are workload-specific.

## BPCN compact CPU inference (actual bundled RNC archive, seed 11)

PyTorch 2.10.0+cpu, three independent 500-step sequences with seeds 42–44 and 100 budget probes per sequence. Comparison against dense inference of the same archive, not training or a language-model accuracy benchmark.

| Metric | Dense | Compact | Ratio |
|---|---:|---:|---:|
| Parameter + buffer logical tensor bytes | 2412440 | 377556 | 6.39x |
| Recurrent matrix nonzero entries | 7527 | 7527 | unchanged |
| 500 steps / CPU ms | 636.92 | 489.58 | 1.30x |
| Load CPU ms | 148.81 | 113.20 | 1.31x |
| p95 per-step wall ms | 1.77 | 1.41 | 1.25x |
| Peak process RSS MiB (includes PyTorch and benchmark) | 348.84 | 345.31 | 1.01x |

All 1,500 states passed `rtol=1e-5, atol=2e-6`; maximum absolute state error 6.556510925292969e-7. All 300 budget decisions and rounded drive ratios agreed. The effective recurrent matrix has 7,527 nonzero values out of 262,144 (2.87%). CSR eliminates masked zeros and unused topology buffers, not active weights. The float summation order differs, and exact bitwise state equivalence is not asserted. Model loading still builds and decodes the dense checkpoint before conversion. Training/export is explicitly rejected in compact mode. Peak RSS is dominated by PyTorch; do not advertise a 6.39x RSS reduction.

## Verification

- 29 Python tests: 28 passed, one FAISS test skipped locally; 18 stdlib-only tests passed. Native CTest (unchanged C++ code): 4/4 passed. Earlier published CI revision 411d4add passed all 24 jobs (run 47388982506).
- A/B/C benchmark and BPCN numerical gates are included in the revised CI. Hosted status for this candidate must be checked separately.
- Real GPU time, GPU operations, VRAM and full LLM quality are not measured here (no CUDA device). Direct literal replies and context budget improvements from V1 remain; no new claim of GPU speed or memory reduction. A self-hosted NVIDIA workflow remains manual-only.
- Native retained checkpoint size and logical read results from V1 are unchanged by this patch; no new physical SSD I/O claim.

## Reproduction

See [PERFORMANCE.md](PERFORMANCE.md) and run the new `benchmarks/round2_ab.py` and `benchmarks/bpcn_ab.py`. The `round2_ab` fixture gates exact hashes, sparse file size ratio >=5x and no coarse RSS regression >15%. BPCN gates state error, budget agreement and tensor payload >=5x. Timing is descriptive, not a shared-runner acceptance threshold.

## Independent final rerun

The full final candidate A/B/C rerun passed every gate (9 workload/seed groups). It overlapped briefly with the old A/B smoke test, so timing variation is expected. Median BM25 CPU: 2305.25 / 1717.26 / 67.24 ms (original / previous / final), 34.29x; SQLite size remained 24,637,440 / 24,637,440 / 2,129,920 bytes. The exact raw JSON for both runs and the BPCN checks is included in the delivery archive.
