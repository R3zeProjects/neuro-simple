# Local optimization measurements

Baseline: `503059e5d7f4c16eb4c04d5972de495ac74a0a56`. Candidate: resource-optimization branch. Linux x86_64, Python 3.13.5, NumPy 2.3.5, one BLAS/OMP thread, same isolated environment for both revisions; C++ Release builds with the same compiler. Three seeds (42,43,44), sequential independent processes. Results below are medians, not universal hardware guarantees.

| Workload / metric | Baseline | Candidate | Ratio (baseline/candidate) |
|---|---:|---:|---:|
| 12,000 x 384 memory vectors / peak RSS MiB | 235.113 | 76.547 | 3.07x |
| Memory vectors / cold query ms | 135.994 | 23.599 | 5.76x |
| Memory vectors / 100 warm queries CPU ms | 130.401 | 61.617 | 2.12x |
| 12,000 x 384 SQLite vectors / peak RSS MiB | 254.418 | 97.859 | 2.60x |
| SQLite vectors / cold query ms | 131.124 | 20.644 | 6.35x |
| SQLite file bytes | 24,637,440 | 24,637,440 | 1.00x |
| 12,000 BM25 documents / 28 queries CPU ms | 353.832 | 232.409 | 1.52x |
| IDF prefilter (~578k chars) / CPU ms | 105.660 | 112.850 | 0.94x |
| Native synthetic GGUF / logical KV read bytes | 7,532,544 | 3,403,776 | 2.21x |
| Native synthetic GGUF / CPU ms | 170.470 | 179.532 | 0.95x |
| Latest-only checkpoint / retained bytes after 20 calls | 667,360 | 31,448 | 21.22x |
| Latest-only checkpoint / logical KV write bytes | 31,104 | 31,104 | 1.00x |

All 18 matched baseline/candidate pairs preserved exact output SHA-256 digests, including native FP32 traces and checkpoint contents. The regression gates passed. IDF and native CPU timings did **not** show an improvement in this run; the small regressions need more controlled repetitions. Reduced logical read volume is not proof of reduced physical SSD I/O. The latest-only policy is explicitly opt-in and invalidates older snapshot paths.

Local unit tests: 20 passed, 1 skipped (FAISS not installed); stdlib-only: 12 passed; native Release CTest: 4 passed. Real GPU/VRAM, production LLM quality, historical training and the full hosted CI matrix are not established by these local tests. See [PERFORMANCE.md](PERFORMANCE.md) for reproduction and limitations.
