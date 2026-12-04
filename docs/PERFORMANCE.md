# Resource engineering and verification

The package keeps its public import paths. Research history remains under `archive/`, `core/`, and `experiments/`; new reproducible resource checks live in `benchmarks/` and active regressions in `tests/`. `PROJECT_KNOWLEDGE_BASE/` remains a historical inventory, not an automatically refreshed index of this branch.

## Runtime changes

- Vector search: stream SQLite loading, use compact typed arrays, share NumPy matrix rows, and select top-k without full sorting when the original ordering is unambiguous. Fall back to the original ordering for ties/NaN. The no-NumPy path keeps double precision for newly ingested vectors.
- BM25: retain postings instead of duplicate counters, track total token count, use bounded top-k selection. IDF prefilter retains only matching terms.
- ACSOE: reuse RoPE coefficients across heads and retain immutable prefix KV pages inside the same explicit cache-page budget.
- `NexusMemory(literal_fact_reply=True)` enables exact-value responses only for canonical exact-key lookups; the normal LLM path remains the default. This is not equivalent to arbitrary generated prose and does not free resident weights.
- `NexusEngine(acsoe_retain_latest=True, ...)` / `ACSOEClient(..., retain_latest=True)` retain only the latest successful checkpoint, removing previous checkpoint/work files from the current client. Old checkpoint paths become invalid; default retention is unchanged. Not crash-proof or a concurrent-client contract.
- `chunk_text` rejects invalid size/overlap and bounds all chunks. Map-Reduce rejects oversized user prompts and non-convergent callbacks rather than looping indefinitely. These fixes change behavior for invalid/previously unbounded cases. Character budgets are not token budgets; system prompts and server limits must be accounted for separately. The prefilter route does not enforce the same strict user-prompt bound.

## Reproducible checks

Use one Python environment for both source trees, and build both native backends with the same compiler/configuration. The reference baseline for this optimization is `503059e5d7f4c16eb4c04d5972de495ac74a0a56`.

```sh
python -m pip install -e '.[research]'
python -m unittest discover -s tests -v
git worktree add --detach ../nexus-baseline 503059e5d7f4c16eb4c04d5972de495ac74a0a56
cmake -S nexus_simple/native/acsoe -B build/acsoe -DCMAKE_BUILD_TYPE=Release
cmake --build build/acsoe --parallel 2
ctest --test-dir build/acsoe --output-on-failure
cmake -S ../nexus-baseline/nexus_simple/native/acsoe -B ../nexus-baseline/build/acsoe -DCMAKE_BUILD_TYPE=Release
cmake --build ../nexus-baseline/build/acsoe --parallel 2
python benchmarks/resource_ab.py --baseline ../nexus-baseline --candidate .
python benchmarks/native_ab.py --baseline ../nexus-baseline --candidate .
```

Linux A/B gates compare exact output digests, peak RSS (coarse regression tolerance 15%), SQLite file size (5% tolerance), native logits, logical KV read/write bytes and retained checkpoint sizes. Timing is recorded, not made a flaky shared-runner gate. Native fixtures are synthetic, not a language-quality benchmark. Logical bytes are not device IOPS or SSD wear; process RSS excludes separate inference servers.

GPU/VRAM checks require a locally running OpenAI-compatible inference server and NVIDIA hardware. Install the package first, then run:

```sh
python benchmarks/gpu.py --model qwen3-8b --ctx 4096 --out gpu_ab.json
```

`--ctx` controls the client budget, not the actual server allocation. Record the model hash, server build, context, KV data type and offload configuration for each run. The harness samples whole-board VRAM, GPU utilization and power via `nvidia-smi`; it is not a GPU kernel profiler. `--no-gpu` runs API checks only. The optional GitHub workflow is manual-only and requires a separately provisioned trusted `nexus-gpu` runner, with an already running local inference server. Never attach a privileged persistent runner to untrusted PR workloads.

## Limits and open items

The prior measured vector RAM, first-search and retained-file improvements are workload-specific. There is no evidence for a 5–10x improvement of all resources simultaneously. RNC BPCN archives still initially restore dense FP32 tensors; the opt-in compact CPU runtime then converts the recurrent matrix to CSR. Direct RNC-native execution and actual GPU/VRAM savings remain unverified. The legacy SQLite BLOB/JSON discriminator now falls back to raw FP32 for invalid JSON; fully ambiguous legacy payloads and duplicate-turn-ID semantics remain limitations. No training benchmark or all historical experiments are included in active CI.

See [MEASUREMENTS.md](MEASUREMENTS.md) for the latest local A/B summary, including regressions and unmeasured resources.


## Round 2 opt-in profiles and verification

- `NexusMemory(vector_sqlite_compression=True, ...)` or `VectorDBConfig(sqlite_compression=True)` writes versioned lossless zlib BLOBs only when smaller than raw FP32. Old and new rows may coexist and the new reader works regardless of the write flag. Previous software cannot read compressed rows; back up first and use an explicit export/rebuild to downgrade. Existing rows are not retroactively compressed. Sparse vectors benefit most; decompression increases reopen CPU time.
- `NexusMemory(bpcn_compact_recurrence=True, ...)` or `BPCNEngine(compact_recurrence=True)` enables inference-only CPU FP32 CSR recurrence with int32 indices, discards the dense recurrent matrix and training topology masks after loading, and rejects training/checkpoint export. It does not reduce dense load-time peak and does not implement GPU inference. Reload the original archive for training. Floating-point reduction order changes; tests compare state with `atol=2e-6, rtol=1e-5` and budget gates.
- BM25 stores flat uint32 postings when configured limits permit (uint64 otherwise), builds incrementally with rollback on tokenization exceptions, and uses optional NumPy FP64 scoring and deterministic top-k on dense queries. Standard-library fallback remains. Offline hash token cache is bounded; speed depends on vocabulary reuse.

```sh
git worktree add --detach ../nexus-previous 411d4add3bd1cfd8d9902f36d48a192efff8ed38
python benchmarks/round2_ab.py --original ../nexus-baseline --previous ../nexus-previous --candidate .
python benchmarks/bpcn_ab.py
python -S -m unittest discover -s tests -p test_round2.py -v
```

Round 2 benchmark gates compare exact retrieval hashes, sparse fixture file size, peak RSS (coarse), BPCN state tolerances and budget-gate agreement. Timing is descriptive. See [ROUND2.md](ROUND2.md) for measurements and trade-offs.
