"""nexus_simple: Local-LLM-first O(1)-VRAM dynamic memory, hybrid retrieval & Tree Map-Reduce."""
from __future__ import annotations
import hashlib
import re
import time
from contextlib import ExitStack
from .components import ComponentFactories
from pathlib import Path
from typing import Callable
from .memory_core.controller import ControllerContext, SVYAZContextController, SVYAZControllerConfig
from .runtimes.local_llm import LOCAL_LLM_PRESETS, LocalLLMConfig
from .retrieval.vector_store import EmbedderConfig, VectorDBConfig
from .lexical_data import LEXICAL_RULES

from .context.chunking import chunk_text


class NexusMemory:
    """Unified, persistent, giant-query-capable SVYAZ + Vector DB facade."""

    def __init__(
        self,
        *,
        save_dir: str | Path | None = None,
        namespace: str = "default",
        fact_db_path: str | None = None,
        vector_backend: str = "sqlite",
        vector_db_path: str | None = None,
        local_backend: str = "lmstudio",  # 'lmstudio' | 'llama_server' | 'ollama' | 'vllm'
        embed_provider: str = "local_http",
        embed_model: str = "text-embedding-nomic-embed-text-v1.5",
        embed_url: str | None = None,
        llm_url: str | None = None,
        llm_model: str = "local-model",
        llm_ctx_tokens: int = 4096,
        llm_max_tokens: int = 512,
        disable_thinking: bool = True,
        use_bpcn: bool = True,
        bpcn_seed: int = 11,
        bpcn_compressed_path: str | Path | None = None,
        min_score: float = 0.35,
        top_k: int = 3,
        dedup: bool = True,
        chunk_chars: int = 600,
        chunk_overlap: int = 100,
        max_context_chars: int = 2400,
        literal_fact_reply: bool = False,
        vector_sqlite_compression: bool = False,
        bpcn_compact_recurrence: bool = False,
        components: ComponentFactories | None = None,
        use_vector_db: bool = True,
        embed_dim: int = 384,
        embed_api_key: str | None = None,
        embed_callable: Callable | None = None,
        llm_temperature: float = 0.0,
        llm_timeout_s: float = 120.0,
        fact_capacity: int = 4096,
        fact_payload_bytes: int = 16 * 1024 * 1024,
        fact_audit_limit: int = 4096,
        evidence_max_bytes: int = 32 * 1024 * 1024,
        evidence_max_sentences: int = 100000,
    ):
        self.components = components or ComponentFactories()
        if chunk_chars < 1 or not 0 <= chunk_overlap < chunk_chars or max_context_chars < 1:
            raise ValueError('invalid chunk or context budget')
        preset = LOCAL_LLM_PRESETS.get(local_backend, LOCAL_LLM_PRESETS["lmstudio"])
        resolved_embed_url = embed_url or preset["embed_url"]
        resolved_llm_url = llm_url or preset["llm_url"]
        llm_config = LocalLLMConfig(
            endpoint_url=resolved_llm_url,
            model=llm_model,
            ctx_tokens=llm_ctx_tokens,
            max_tokens=llm_max_tokens,
            disable_thinking=disable_thinking,
            temperature=llm_temperature,
            timeout_s=llm_timeout_s,
        )

        if save_dir is not None:
            sdir = Path(save_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            fact_db_path = fact_db_path or str(sdir / f"facts_{namespace}.db")
            vector_db_path = vector_db_path or str(sdir / f"vectors_{namespace}.db")
        else:
            fact_db_path = fact_db_path or ":memory:"
            vector_db_path = vector_db_path or ":memory:"

        cfg = SVYAZControllerConfig(
            fact_db_path=fact_db_path,
            namespace=namespace,
            use_vector_db=use_vector_db,
            use_bpcn=use_bpcn,
            bpcn_seed=bpcn_seed,
            bpcn_compact_recurrence=bpcn_compact_recurrence,
            bpcn_compressed_path=str(bpcn_compressed_path) if bpcn_compressed_path is not None else None,
            vector_db=VectorDBConfig(backend=vector_backend, db_path=vector_db_path, top_k=top_k, min_score=min_score, sqlite_compression=vector_sqlite_compression),
            embedder=EmbedderConfig(provider=embed_provider, model_name=embed_model, endpoint_url=resolved_embed_url,
                                    dim=embed_dim, api_key=embed_api_key, custom_fn=embed_callable),
            fact_capacity=fact_capacity, fact_payload_bytes=fact_payload_bytes, fact_audit_limit=fact_audit_limit,
            evidence_max_bytes=evidence_max_bytes, evidence_max_sentences=evidence_max_sentences,
        )
        self.dedup = dedup
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.max_context_chars = max_context_chars
        self.literal_fact_reply = literal_fact_reply
        self._seen_hashes: set[str] = set()
        self.dedup_skipped = 0
        self._closed = False
        with ExitStack() as rollback:
            self.llm = self.components.text_client(llm_config)
            close = getattr(self.llm, 'close', None)
            if close is not None:
                rollback.callback(close)
            self.ctrl = SVYAZContextController(cfg, components=self.components)
            rollback.callback(self.ctrl.close)
            self._restore_records()
            self.long_query = self.components.long_query(self, self.components.chunker)
            close = getattr(self.long_query, 'close', None)
            if close is not None:
                rollback.callback(close)
            rollback.pop_all()

    @classmethod
    def from_config(cls, config, *, components=None):
        """Construct from the typed NexusConfig without initializing unused runtimes."""
        return cls(**config.memory_options(), components=components)

    def _restore_records(self):
        for record in self.ctrl.restore_records():
            self._seen_hashes.add(hashlib.blake2b(record.text.strip().encode('utf-8'), digest_size=16).hexdigest())

    def _is_dup(self, text: str) -> bool:
        if not self.dedup:
            return False
        h = hashlib.blake2b(text.strip().encode("utf-8"), digest_size=16).hexdigest()
        if h in self._seen_hashes:
            self.dedup_skipped += 1
            return True
        self._seen_hashes.add(h)
        return False

    def ingest(self, text: str, trusted: bool = True) -> str:
        """Ingest a turn or automatically chunk & batch-index a giant text."""
        parts = self.components.chunker(text, max_chars=self.chunk_chars, overlap=self.chunk_overlap)
        if not parts:
            return "empty"
        if len(parts) == 1:
            if self._is_dup(parts[0]):
                return "dedup_skipped"
            return self.ctrl.ingest_turn(parts[0], trusted=trusted, allow_update=True, flush_vectors=True)
        statuses = self.ingest_many(parts, trusted=trusted)
        return f"chunked:{len(parts)}:{statuses[-1] if statuses else 'empty'}"

    def ingest_document(self, doc_id: str, text: str, trusted: bool = True) -> dict:
        """Chunk, deduplicate, and batch-ingest a large document."""
        parts = self.components.chunker(text, max_chars=self.chunk_chars, overlap=self.chunk_overlap)
        tagged = [f"[{doc_id}#{i+1}] {p}" for i, p in enumerate(parts)]
        statuses = self.ingest_many(tagged, trusted=trusted)
        return {"doc_id": doc_id, "chunks": len(parts), "statuses": len(statuses)}

    def ingest_many(self, texts: list[str], trusted: bool = True) -> list[str]:
        filtered = []
        statuses = []
        for raw in texts:
            for part in self.components.chunker(raw, max_chars=self.chunk_chars, overlap=self.chunk_overlap):
                if self._is_dup(part):
                    statuses.append("dedup_skipped")
                    continue
                filtered.append(part)
        if filtered:
            statuses.extend(self.ctrl.ingest_many(filtered, trusted=trusted, allow_update=True))
        return statuses

    def ask_context(self, question: str, *, top_k: int | None = None,
                    min_score: float | None = None, max_chars: int | None = None) -> ControllerContext:
        """Retrieve memory context safely even for giant queries (>1500 chars)."""
        # For giant queries, focus on the trailing question/instruction so diagnostic noise doesn't dilute retrieval
        search_q = question if len(question) <= 600 else question[-350:]
        ctx = self.ctrl.build_context(search_q, top_k=top_k, min_score=min_score)
        limit = self.max_context_chars if max_chars is None else max_chars
        if len(ctx.prompt_context) > limit:
            trimmed = ctx.prompt_context[:limit] + "\n...[context trimmed to budget]"
            return ControllerContext(trimmed, ctx.mode, ctx.retrieved_value, ctx.revision)
        return ctx

    def map_reduce_query(self, giant_text: str, llm_call: Callable[[str, str], str], *,
                         task_instruction: str = "Summarize and synthesize all key facts from the entire input.",
                         max_prompt_chars: int = 10000, overlap: int = 200, max_workers: int = 1) -> dict:
        return self.long_query.map_reduce_query(giant_text, llm_call, task_instruction=task_instruction,
                                                max_prompt_chars=max_prompt_chars, overlap=overlap,
                                                max_workers=max_workers)

    def process_giant_query(self, giant_query: str, llm_call: Callable[[str, str], str], *,
                            task_instruction: str = "Analyze the text below using the retrieved memory context and answer the final question.",
                            max_prompt_chars: int = 12000, pre_filter_top_k: int = 5, mode: str = "auto") -> dict:
        return self.long_query.process_giant_query(giant_query, llm_call, task_instruction=task_instruction,
                                                   max_prompt_chars=max_prompt_chars,
                                                   pre_filter_top_k=pre_filter_top_k, mode=mode)

    def ask_context_dynamic(
        self,
        question: str,
        *,
        model_ctx_tokens: int = 8192,
        reserve_reply_tokens: int = 512,
        min_mem_tokens: int = 128,
        max_mem_tokens: int = 1200,
    ) -> dict:
        """Dynamically adapt fact retrieval depth (top_k/min_score) and token budget
        based on query complexity, FactStore size, and remaining model context window.
        """
        count = self.ctrl.vec_db.record_count() if self.ctrl.vec_db is not None else 0
        budget = self.components.context_budget(
            question, count, self.ctrl.bpcn, model_ctx_tokens=model_ctx_tokens,
            reserve_reply_tokens=reserve_reply_tokens, min_mem_tokens=min_mem_tokens,
            max_mem_tokens=max_mem_tokens,
        )
        if budget.top_k < 1 or not 0 <= budget.min_score <= 1 or budget.mem_token_budget < 1:
            raise ValueError('invalid retrieval budget from policy')
        ctx = self.ask_context(question, top_k=budget.top_k, min_score=budget.min_score,
                               max_chars=int(budget.mem_token_budget * 3.5))
        return {
            'context': ctx,
            'dynamic_top_k': budget.top_k,
            'dynamic_min_score': budget.min_score,
            'mem_token_budget': budget.mem_token_budget,
            'est_context_tokens': max(1, int(len(ctx.prompt_context) / 3.5)),
            'bpcn_gate': budget.gate,
        }

    def run_dynamic(
        self,
        user_input: str,
        llm_call: Callable[[str, str], str],
        *,
        model_ctx_tokens: int = 8192,
        reserve_reply_tokens: int = 512,
    ) -> dict:
        """Unified dynamic execution: chooses direct adaptive context, prefilter, or map-reduce."""
        est_tokens = int(len(user_input) / 3.5)
        max_prompt_chars = int((model_ctx_tokens - reserve_reply_tokens) * 3.5)
        if est_tokens <= int(model_ctx_tokens * 0.45):
            dyn = self.ask_context_dynamic(user_input, model_ctx_tokens=model_ctx_tokens, reserve_reply_tokens=reserve_reply_tokens)
            ctx = dyn["context"]
            sys_p = (
                "Answer concisely using ONLY the memory records below. "
                "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
                "If absent, reply UNKNOWN."
            )
            ans = llm_call(sys_p, f"{ctx.prompt_context}\n\nQuestion: {user_input}")
            return {"strategy": f"dynamic_{ctx.mode}", "answer": ans, **{k: v for k, v in dyn.items() if k != "context"}}
        return self.process_giant_query(user_input, llm_call, max_prompt_chars=max_prompt_chars, mode="auto")

    def ask_weightopt(self, question: str, client, *, max_new_bytes: int | None = None) -> dict:
        """Retrieve memory and generate with a 64-byte WeightOpt model."""
        question_bytes = question.encode("utf-8")
        if not question_bytes or len(question_bytes) > 62:
            raise ValueError("question must contain 1 to 62 UTF-8 bytes")
        ctx = self.ask_context(question)
        suffix = b"\n" + question_bytes + b"\n"
        available = 64 - len(suffix)
        context_bytes = ctx.prompt_context.encode("utf-8")[:available]
        # Avoid passing partial UTF-8 code points when the byte budget cuts text.
        context = context_bytes.decode("utf-8", errors="ignore")
        prompt = context + suffix.decode("utf-8")
        return {
            "answer": client.generate(prompt, max_new_bytes=max_new_bytes),
            "mode": ctx.mode,
            "prompt_bytes": len(prompt.encode("utf-8")),
            "context_truncated": len(ctx.prompt_context.encode("utf-8")) > available,
        }

    def ask(
        self,
        question: str,
        *,
        model_ctx_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> dict:
        """Retrieve dynamic memory context and query the configured local LLM directly."""
        ctx_limit = model_ctx_tokens or self.llm.cfg.ctx_tokens
        t0 = time.perf_counter()
        dyn = self.ask_context_dynamic(
            question,
            model_ctx_tokens=ctx_limit,
            reserve_reply_tokens=self.llm.cfg.max_tokens,
        )
        retrieve_ms = (time.perf_counter() - t0) * 1000.0
        ctx = dyn["context"]
        # Opt-in: only the explicit exact-key grammar has a literal-value
        # answer contract. Hybrid/newer evidence and custom prompts still use LLM.
        if (self.literal_fact_reply and system_prompt is None
                and len(question) <= 600 and ctx.mode == "exact_fact"
                and ctx.retrieved_value is not None
                and re.fullmatch(LEXICAL_RULES['retrieval']['exact_lookup'], question.strip(), re.I)):
            from .memory_core.language import canonical
            proposal = canonical(question)
            if proposal is not None and proposal.intent == "read" and proposal.route == "canonical":
                return {"answer": ctx.retrieved_value, "mode": ctx.mode,
                        "prompt_tokens": 0, "completion_tokens": 0,
                        "retrieve_ms": round(retrieve_ms, 2), "wall_ms": 0.0}
        sys_p = system_prompt or (
            "Answer concisely using ONLY the [MEMORY] records below. "
            "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
            "If the answer is not in [MEMORY], reply UNKNOWN."
        )
        reply = self.llm.chat(sys_p, f"{ctx.prompt_context}\n\nQuestion: {question}")
        return {
            "answer": reply.text,
            "mode": ctx.mode,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "retrieve_ms": round(retrieve_ms, 2),
            "wall_ms": reply.wall_ms,
        }

    def chat(
        self,
        user_message: str,
        *,
        remember_turn: bool = True,
        remember_reply: bool = False,
        model_ctx_tokens: int | None = None,
    ) -> dict:
        """Stateful local-LLM chat turn: retrieve memory, answer, and optionally persist the turn."""
        res = self.ask(user_message, model_ctx_tokens=model_ctx_tokens)
        if remember_turn:
            self.ingest(user_message)
        if remember_reply and res["answer"] and res["answer"] != "UNKNOWN":
            self.ingest(res["answer"])
        return res

    def run_local(self, user_input: str, *, model_ctx_tokens: int | None = None) -> dict:
        """Run unified dynamic routing (direct / IDF prefilter / Tree Map-Reduce) on the configured local LLM."""
        return self.run_dynamic(
            user_input,
            self.llm,
            model_ctx_tokens=model_ctx_tokens or self.llm.cfg.ctx_tokens,
            reserve_reply_tokens=self.llm.cfg.max_tokens,
        )

    def list_facts(self, limit: int = 100) -> list[dict]:
        facts = self.ctrl.svyaz.store.list(namespace=self.ctrl.config.namespace, limit=limit)
        return [{"entity": f.entity, "relation": f.relation, "value": f.value, "revision": f.revision} for f in facts]

    def forget_entity(self, entity: str) -> int:
        deleted = 0
        for f in self.ctrl.svyaz.store.list(namespace=self.ctrl.config.namespace, limit=10000):
            if f.entity.casefold() == entity.casefold():
                if self.ctrl.svyaz.store.delete(f.entity, f.relation, namespace=self.ctrl.config.namespace):
                    deleted += 1
        return deleted

    def inspect_query(self, question: str) -> dict:
        ctx = self.ask_context(question)
        search_q = question if len(question) <= 600 else question[-350:]
        vec_hits = self.ctrl.vec_db.search(search_q) if self.ctrl.vec_db else []
        return {
            "mode": ctx.mode,
            "context_chars": len(ctx.prompt_context),
            "vector_top": [{"turn_id": h.turn_id, "score": round(h.score, 4), "text": h.text[:80]} for h in vec_hits],
        }

    def reset(self):
        self._seen_hashes.clear()
        self.dedup_skipped = 0
        self.ctrl.reset()
        self._restore_records()

    def bpcn_status(self) -> dict:
        if self.ctrl.bpcn is None:
            return {"enabled": False}
        return self.ctrl.bpcn.telemetry()

    def stats(self) -> dict:
        return {
            "namespace": self.ctrl.config.namespace,
            "turns_indexed": self.ctrl.turn_count,
            "dedup_skipped": self.dedup_skipped,
            "fact_store": self.ctrl.svyaz.store.stats(),
            "vector_items": self.ctrl.vec_db.record_count() if self.ctrl.vec_db is not None else 0,
            "query_cache_entries": self.ctrl.vec_db.query_cache_size() if self.ctrl.vec_db is not None else 0,
            "bpcn": self.bpcn_status(),
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        with ExitStack() as stack:
            stack.callback(self.ctrl.close)
            close = getattr(self.llm, 'close', None)
            if close is not None:
                stack.callback(close)
            close = getattr(self.long_query, 'close', None)
            if close is not None:
                stack.callback(close)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
