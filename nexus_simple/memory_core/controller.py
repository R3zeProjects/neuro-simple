"""Unified SVYAZ Memory & Logic Controller for external LLMs.

Combines:
- SVYAZ Core (FactStore SQLite WAL + Session policy + controlled grammar + BM25 EvidenceIndex)
- Configurable VectorMemoryIndex (sqlite / memory / faiss + user-selectable embedding model)
- Chronological hybrid resolution (prevents stale FactStore entries from shadowing newer updates)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from contextlib import ExitStack
from ..components import ComponentFactories
from nexus_simple.memory_core.system import SVYAZ
from nexus_simple.retrieval.vector_store import EmbedderConfig, VectorDBConfig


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
    fact_capacity: int = 4096
    fact_payload_bytes: int = 16 * 1024 * 1024
    fact_audit_limit: int = 4096
    evidence_max_bytes: int = 32 * 1024 * 1024
    evidence_max_sentences: int = 100000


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
        components: ComponentFactories | None = None,
    ):
        if config is None:
            config = SVYAZControllerConfig(fact_db_path=db_path, namespace=namespace)
        if config.bpcn_compact_recurrence and not config.use_bpcn:
            raise ValueError("compact BPCN requires use_bpcn=True")
        self.config = config
        self.components = components or ComponentFactories()
        self.fact_turns: dict[tuple[str, str], int] = {}
        self.turn_count = 0
        self._pending_vec: list[tuple[int, str, str]] = []
        self.svyaz = None
        self.vec_db = None
        self.bpcn = None
        self._embedder = None
        self._closed = True
        self._open()

    def _open(self):
        cfg = self.config
        with ExitStack() as rollback:
            svyaz = SVYAZ(path=cfg.fact_db_path, namespace=cfg.namespace, router=False,
                          capacity=cfg.fact_capacity, payload_budget=cfg.fact_payload_bytes,
                          audit_limit=cfg.fact_audit_limit, fact_factory=self.components.fact_store,
                          evidence_factory=self.components.evidence,
                          evidence_max_bytes=cfg.evidence_max_bytes,
                          evidence_max_sentences=cfg.evidence_max_sentences)
            rollback.callback(svyaz.close)
            embedder = vec_db = bpcn = None
            if cfg.use_vector_db:
                embedder = self.components.embedder(cfg.embedder)
                close = getattr(embedder, 'close', None)
                if close is not None:
                    rollback.callback(close)
                vec_db = self.components.vector_index(cfg.vector_db, cfg.embedder, embedder)
                rollback.callback(vec_db.close)
            if cfg.use_bpcn:
                try:
                    bpcn = self.components.budget(cfg)
                except Exception:
                    # Preserve legacy optional-dependency fallback for the default BPCN only.
                    from ..components import make_budget
                    if (cfg.bpcn_compressed_path is not None or cfg.bpcn_compact_recurrence
                            or self.components.budget is not make_budget):
                        raise
                close = getattr(bpcn, 'close', None)
                if close is not None:
                    rollback.callback(close)
            self.svyaz, self.vec_db, self.bpcn, self._embedder = svyaz, vec_db, bpcn, embedder
            self._closed = False
            rollback.pop_all()

    def restore_records(self):
        """Rehydrate evidence and turn IDs using only the public index contract."""
        if self.vec_db is not None:
            for record in self.vec_db.records():
                self.turn_count = max(self.turn_count, record.turn_id)
                self.svyaz.add_document(record.source, record.text)
                yield record

    def reset(self):
        self.close()
        self._open()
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

    def build_context(self, question: str, *, top_k: int | None = None,
                      min_score: float | None = None) -> ControllerContext:
        self.flush_vectors()
        if self.bpcn is not None:
            self.bpcn.step(question, write=False)
        res = self.svyaz.ask(question)

        vec_hits = []
        if self.vec_db is not None:
            min_s = self.config.vector_db.min_score if min_score is None else min_score
            k = self.config.vector_db.top_k if top_k is None else top_k
            vec_hits = [h for h in self.vec_db.search(question, top_k=k) if h.score >= min_s]

        ev_hits = self.svyaz.search_evidence(question, top_k=3)
        fused_sorted = self.components.fusion(vec_hits, ev_hits)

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
        if self._closed:
            return
        self._closed = True
        with ExitStack() as stack:
            stack.callback(self.svyaz.close)
            close = getattr(self._embedder, 'close', None)
            if close is not None:
                stack.callback(close)
            if self.vec_db is not None:
                stack.callback(self.vec_db.close)
            close = getattr(self.bpcn, 'close', None)
            if close is not None:
                stack.callback(close)
            self.bpcn = None
            self._embedder = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
