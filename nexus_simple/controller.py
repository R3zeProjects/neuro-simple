"""Unified SVYAZ Memory & Logic Controller for external LLMs.

Combines:
- SVYAZ Core (FactStore SQLite WAL + Session policy + controlled grammar + BM25 EvidenceIndex)
- Configurable VectorMemoryIndex (sqlite / memory / faiss + user-selectable embedding model)
- Chronological hybrid resolution (prevents stale FactStore entries from shadowing newer updates)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from .system import SVYAZ
from .vector_store import EmbedderConfig, VectorDBConfig, VectorMemoryIndex


@dataclass(frozen=True, slots=True)
class SVYAZControllerConfig:
    fact_db_path: str = ":memory:"
    namespace: str = "default"
    use_vector_db: bool = True
    use_bpcn: bool = True
    bpcn_seed: int = 11
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    bpcn_compressed_path: str | None = None
    bpcn_compact_recurrence: bool = False


@dataclass(frozen=True, slots=True)
class ControllerContext:
    prompt_context: str
    mode: str  # 'exact_fact' | 'hybrid_fact+vec' | 'vector' | 'evidence' | 'miss'
    retrieved_value: str | None = None
    revision: int | None = None


class SVYAZContextController:
    """Unified O(1)-VRAM memory & logic controller with pluggable Vector DB and Embedder."""

    def __init__(
        self,
        config: SVYAZControllerConfig | None = None,
        *,
        db_path: str = ":memory:",
        namespace: str = "default",
    ):
        if config is None:
            config = SVYAZControllerConfig(fact_db_path=db_path, namespace=namespace)
        if config.bpcn_compact_recurrence and not config.use_bpcn:
            raise ValueError("compact BPCN requires use_bpcn=True")
        self.config = config
        self.svyaz = SVYAZ(path=config.fact_db_path, namespace=config.namespace, router=False)
        self.vec_db = VectorMemoryIndex(config.vector_db, config.embedder) if config.use_vector_db else None
        self.bpcn = None
        if config.use_bpcn:
            try:
                from .bpcn.bridge import BPCNEngine
                self.bpcn = BPCNEngine(seed=config.bpcn_seed, compressed_path=config.bpcn_compressed_path, compact_recurrence=config.bpcn_compact_recurrence)
            except Exception:
                if config.bpcn_compressed_path is not None or config.bpcn_compact_recurrence:
                    raise
                self.bpcn = None
        self.fact_turns: dict[tuple[str, str], int] = {}
        self.turn_count = 0
        self._pending_vec: list[tuple[int, str, str]] = []

    def reset(self):
        self.close()
        self.svyaz = SVYAZ(path=self.config.fact_db_path, namespace=self.config.namespace, router=False)
        self.vec_db = VectorMemoryIndex(self.config.vector_db, self.config.embedder) if self.config.use_vector_db else None
        if self.bpcn is not None:
            self.bpcn.reset()
        self.fact_turns.clear()
        self._pending_vec.clear()
        self.turn_count = 0

    def ingest_turn(self, text: str, trusted: bool = True, allow_update: bool = True, flush_vectors: bool = True) -> str:
        self.turn_count += 1
        src = f"turn_{self.turn_count}"
        self.svyaz.add_document(src, text)
        res = self.svyaz.process(text, mode="controlled", trusted=trusted, allow_update=allow_update)
        if res.status == "written" and res.fact is not None:
            self.fact_turns[(res.fact.entity.casefold(), res.fact.relation.casefold())] = self.turn_count
        if self.bpcn is not None:
            self.bpcn.step(text, write=(res.status == "written"))
        if self.vec_db is not None:
            self._pending_vec.append((self.turn_count, src, text))
            if flush_vectors:
                self.flush_vectors()
        return res.status

    def ingest_many(self, texts: list[str], trusted: bool = True, allow_update: bool = True) -> list[str]:
        statuses = [self.ingest_turn(t, trusted=trusted, allow_update=allow_update, flush_vectors=False) for t in texts]
        self.flush_vectors()
        return statuses

    def flush_vectors(self):
        if self.vec_db is not None and self._pending_vec:
            self.vec_db.add_many(self._pending_vec)
            self._pending_vec.clear()

    def build_context(self, question: str) -> ControllerContext:
        self.flush_vectors()
        if self.bpcn is not None:
            self.bpcn.step(question, write=False)
        res = self.svyaz.ask(question)

        vec_hits = []
        if self.vec_db is not None:
            min_s = self.config.vector_db.min_score
            vec_hits = [h for h in self.vec_db.search(question) if h.score >= min_s]

        # Fuse Vector hits with BM25 Evidence hits using Reciprocal Rank Fusion (RRF)
        ev_hits = self.svyaz.search_evidence(question, top_k=3)
        rrf_scores: dict[int, float] = {}
        hit_payload: dict[int, tuple[str, str]] = {}
        for rank, h in enumerate(vec_hits):
            rrf_scores[h.turn_id] = rrf_scores.get(h.turn_id, 0.0) + 1.0 / (60.0 + rank)
            hit_payload[h.turn_id] = (h.source, h.text)
        for rank, item in enumerate(ev_hits):
            tid = int(item.source.split("_")[-1]) if "_" in item.source and item.source.split("_")[-1].isdigit() else 0
            if tid:
                rrf_scores[tid] = rrf_scores.get(tid, 0.0) + 1.0 / (60.0 + rank)
                if tid not in hit_payload:
                    hit_payload[tid] = (item.source, item.text)

        # Keep top-4 by RRF score, then order chronologically by turn_id
        top_tids = sorted(rrf_scores.keys(), key=lambda tid: rrf_scores[tid], reverse=True)[:4]
        fused_sorted = [(tid, hit_payload[tid]) for tid in sorted(top_tids)]

        if res.status == "read" and res.fact is not None:
            fturn = self.fact_turns.get((res.fact.entity.casefold(), res.fact.relation.casefold()), 0)
            newer = [(tid, src, txt) for tid, (src, txt) in fused_sorted if tid > fturn]
            if newer:
                lines = [
                    "[MEMORY RECORDS (chronological — ALWAYS prefer the HIGHEST turn_N if it updates the same entity)]",
                    f"- [turn_{fturn}] {res.fact.entity} — {res.fact.relation}: {res.fact.value}",
                ]
                lines.extend(f"- [{src}] {txt}" for _, src, txt in newer)
                return ControllerContext("\n".join(lines), "hybrid_fact+vec", res.fact.value, res.fact.revision)
            lines = [f"[FACTSTORE | turn_{fturn} | rev={res.fact.revision}] {res.fact.entity} | {res.fact.relation} = {res.fact.value}"]
            return ControllerContext("\n".join(lines), "exact_fact", res.fact.value, res.fact.revision)

        if fused_sorted:
            lines = ["[VECTOR+BM25 MEMORY (chronological)]"] + [f"- [{src}] {txt}" for _, (src, txt) in fused_sorted]
            return ControllerContext("\n".join(lines), "vector", None, None)

        return ControllerContext("[NO VERIFIED RECORD IN MEMORY]", "miss", None, None)

    def close(self):
        self.svyaz.close()
        if self.vec_db is not None:
            self.vec_db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
