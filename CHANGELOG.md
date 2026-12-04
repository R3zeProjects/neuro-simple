# Changelog

## [0.1.0] - 2026-12-02

### Added
- Standalone `nexus_simple` package (`pyproject.toml`, `LICENSE`, English `README.md`).
- `NexusMemory` unified facade with automatic sentence-aware chunking (`chunk_text`, `ingest_document`), `blake2b` turn deduplication, and `save_dir` + `namespace` disk persistence.
- `VectorMemoryIndex` supporting `sqlite` (binary `float32` BLOBs + WAL mode), `memory`, and `faiss` backends, NumPy-accelerated cosine search, and LRU query embedding cache.
- Pluggable embedder providers: `openai_http`, `sentence_transformers`, `callable`, and `hash_offline`.
- Reciprocal Rank Fusion (RRF) combining Vector DB + BM25 `EvidenceIndex` with chronological turn resolution (`hybrid_fact+vec`).
- Dynamic token & fact budget adaptation (`ask_context_dynamic`, `run_dynamic`).
- Giant-query handling: hierarchical IDF pre-filter (`>50K` chars, tested up to `2.52M` chars) and Recursive Tree Map-Reduce (`map_reduce_query` with optional `max_workers` parallelism).

### Fixed
- **Lazy `torch` import (`neural.py`):** Allowed `Session` and `SVYAZ` to run in pure Python without PyTorch when `router=False`.
- **Optional `nltk` fallback (`language.py`):** Added built-in lightweight EN/RU stemmer fallback and removed duplicate module-level imports.
- **Russian grammar & declensions (`patterns.py`):**
  - Added frequency retuning forms (`перенастроена на частоту`, `переключена на частоту`).
  - Added Russian case designators (`узла`, `шлюза`, `сервера`, `роутера`, `контура`).
  - Fixed greedy `status` pattern ordering so `состояние/режим работы {E}` matches before `{E} {V_STATUS_RU}`.
- **Persistence & retrieval bugs (`memory.py`, `controller.py`, `vector_store.py`):**
  - Restored `EvidenceIndex` and `turn_count` from SQLite on `save_dir` reopen.
  - Focused giant-query retrieval on the trailing question (`question[-350:]`) so large diagnostic payloads do not dilute embeddings.
  - Guarded `/v1/embeddings` inputs against embedder token limits (`[:2000]`).
