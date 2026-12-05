"""nexus_simple: Local-LLM-first O(1)-VRAM dynamic memory, hybrid retrieval & Tree Map-Reduce."""
from __future__ import annotations
import hashlib
import re
import time
from pathlib import Path
from typing import Callable
from .controller import ControllerContext, SVYAZContextController, SVYAZControllerConfig
from .local_llm import LOCAL_LLM_PRESETS, LocalLLMClient, LocalLLMConfig
from .vector_store import EmbedderConfig, VectorDBConfig
from .lexical_data import LEXICAL_RULES


def chunk_text(text: str, max_chars: int = 600, overlap: int = 100) -> list[str]:
    """Split large texts/documents into overlapping chunks without breaking sentences when possible."""
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("max_chars must be positive and 0 <= overlap < max_chars")
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    chunks: list[str] = []
    cur = ""
    for s in sentences:
        if not s:
            continue
        if len(cur) + len(s) + 1 <= max_chars:
            cur = f"{cur} {s}".strip() if cur else s
        else:
            if cur:
                chunks.append(cur)
                tail = cur[-overlap:] if overlap > 0 and len(cur) > overlap else ""
                cur = f"{tail} {s}".strip() if tail else s
                # Long sentences following a nonempty chunk must also be bounded.
                if len(cur) > max_chars:
                    step = max_chars - overlap
                    for i in range(0, len(cur), step):
                        part = cur[i : i + max_chars].strip()
                        if part:
                            chunks.append(part)
                    cur = ""
            else:
                # Single sentence longer than max_chars: hard slice with overlap
                step = max(1, max_chars - overlap)
                for i in range(0, len(s), step):
                    part = s[i : i + max_chars].strip()
                    if part:
                        chunks.append(part)
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks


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
    ):
        preset = LOCAL_LLM_PRESETS.get(local_backend, LOCAL_LLM_PRESETS["lmstudio"])
        resolved_embed_url = embed_url or preset["embed_url"]
        resolved_llm_url = llm_url or preset["llm_url"]
        self.llm = LocalLLMClient(
            LocalLLMConfig(
                endpoint_url=resolved_llm_url,
                model=llm_model,
                ctx_tokens=llm_ctx_tokens,
                max_tokens=llm_max_tokens,
                disable_thinking=disable_thinking,
            )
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
            use_vector_db=True,
            use_bpcn=use_bpcn,
            bpcn_seed=bpcn_seed,
            bpcn_compact_recurrence=bpcn_compact_recurrence,
            bpcn_compressed_path=str(bpcn_compressed_path) if bpcn_compressed_path is not None else None,
            vector_db=VectorDBConfig(backend=vector_backend, db_path=vector_db_path, top_k=top_k, min_score=min_score, sqlite_compression=vector_sqlite_compression),
            embedder=EmbedderConfig(provider=embed_provider, model_name=embed_model, endpoint_url=resolved_embed_url),
        )
        self.ctrl = SVYAZContextController(cfg)
        # Restore turn_count if reopening a persistent vector DB
        if self.ctrl.vec_db is not None and self.ctrl.vec_db._items:
            self.ctrl.turn_count = max(x[0] for x in self.ctrl.vec_db._items)
            for _, src, txt, _ in self.ctrl.vec_db._items:
                self.ctrl.svyaz.add_document(src, txt)
        self.dedup = dedup
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.max_context_chars = max_context_chars
        self.literal_fact_reply = literal_fact_reply
        self._seen_hashes: set[str] = set()
        if self.ctrl.vec_db is not None:
            for _, _, txt, _ in self.ctrl.vec_db._items:
                self._seen_hashes.add(hashlib.blake2b(txt.strip().encode("utf-8"), digest_size=16).hexdigest())
        self.dedup_skipped = 0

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
        parts = chunk_text(text, max_chars=self.chunk_chars, overlap=self.chunk_overlap)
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
        parts = chunk_text(text, max_chars=self.chunk_chars, overlap=self.chunk_overlap)
        tagged = [f"[{doc_id}#{i+1}] {p}" for i, p in enumerate(parts)]
        statuses = self.ingest_many(tagged, trusted=trusted)
        return {"doc_id": doc_id, "chunks": len(parts), "statuses": len(statuses)}

    def ingest_many(self, texts: list[str], trusted: bool = True) -> list[str]:
        filtered = []
        statuses = []
        for raw in texts:
            for part in chunk_text(raw, max_chars=self.chunk_chars, overlap=self.chunk_overlap):
                if self._is_dup(part):
                    statuses.append("dedup_skipped")
                    continue
                filtered.append(part)
        if filtered:
            statuses.extend(self.ctrl.ingest_many(filtered, trusted=trusted, allow_update=True))
        return statuses

    def ask_context(self, question: str) -> ControllerContext:
        """Retrieve memory context safely even for giant queries (>1500 chars)."""
        # For giant queries, focus on the trailing question/instruction so diagnostic noise doesn't dilute retrieval
        search_q = question if len(question) <= 600 else question[-350:]
        ctx = self.ctrl.build_context(search_q)
        if len(ctx.prompt_context) > self.max_context_chars:
            trimmed = ctx.prompt_context[: self.max_context_chars] + "\n...[context trimmed to budget]"
            return ControllerContext(trimmed, ctx.mode, ctx.retrieved_value, ctx.revision)
        return ctx

    def map_reduce_query(
        self,
        giant_text: str,
        llm_call: Callable[[str, str], str],
        *,
        task_instruction: str = "Summarize and synthesize all key facts from the entire input.",
        max_prompt_chars: int = 10000,
        overlap: int = 200,
        max_workers: int = 1,
    ) -> dict:
        """Full Recursive Tree Map-Reduce over arbitrarily large text with optional parallel Map."""
        ctx = self.ask_context(giant_text)
        chunk_budget = max_prompt_chars - len(ctx.prompt_context) - 700
        if chunk_budget <= overlap or max_workers < 1:
            raise ValueError("insufficient map-reduce prompt budget or invalid worker count")

        def bounded_call(system: str, user: str) -> str:
            if len(user) > max_prompt_chars:
                raise ValueError("map-reduce input exceeds max_prompt_chars")
            return llm_call(system, user)

        q_chunks = chunk_text(giant_text, max_chars=chunk_budget, overlap=overlap)

        # Map phase (sequential by default, or parallel via ThreadPoolExecutor when max_workers > 1)
        map_sys = "Extract all key facts, entities, numbers, and events from this chunk concisely. Do not omit important details."
        if max_workers > 1 and len(q_chunks) > 1:
            from concurrent.futures import ThreadPoolExecutor
            def _run_map(item):
                idx, ch = item
                return f"[Part {idx}] " + bounded_call(map_sys, f"{ctx.prompt_context}\n\n[CHUNK {idx}/{len(q_chunks)}]\n{ch}")
            with ThreadPoolExecutor(max_workers=min(max_workers, len(q_chunks))) as pool:
                partials = list(pool.map(_run_map, enumerate(q_chunks, 1)))
        else:
            partials = [
                f"[Part {idx}] " + bounded_call(map_sys, f"{ctx.prompt_context}\n\n[CHUNK {idx}/{len(q_chunks)}]\n{ch}")
                for idx, ch in enumerate(q_chunks, 1)
            ]

        # Recursive Tree Reduce phase (handles arbitrarily many partials without overflowing context)
        reduce_levels = 0
        current = partials
        reduce_sys = (
            f"{task_instruction}\n"
            "Merge the partial summaries below coherently using [MEMORY] facts. "
            "If a higher turn_N updates a fact, use the latest value."
        )
        while sum(len(p) for p in current) + len(ctx.prompt_context) + 500 > max_prompt_chars and len(current) > 1:
            reduce_levels += 1
            if reduce_levels > 64:
                raise RuntimeError("map-reduce exceeded its reduction limit")
            next_level: list[str] = []
            group: list[str] = []
            group_len = 0
            for p in current:
                if group and group_len + len(p) + len(ctx.prompt_context) + 500 > max_prompt_chars:
                    grp_text = "\n".join(group)
                    next_level.append(bounded_call(reduce_sys, f"{ctx.prompt_context}\n\n[PARTIALS TO MERGE]\n{grp_text}"))
                    group = [p]
                    group_len = len(p)
                else:
                    group.append(p)
                    group_len += len(p) + 1
            if group:
                grp_text = "\n".join(group)
                next_level.append(bounded_call(reduce_sys, f"{ctx.prompt_context}\n\n[PARTIALS TO MERGE]\n{grp_text}"))
            if (len(next_level) >= len(current)
                    and sum(map(len, next_level)) >= sum(map(len, current))):
                raise RuntimeError("map-reduce callback did not reduce the input")
            current = next_level

        final_body = "\n".join(current)
        final_ans = bounded_call(reduce_sys, f"{ctx.prompt_context}\n\n[FINAL MERGE]\n{final_body}")
        return {
            "strategy": "recursive_tree_map_reduce",
            "chunks": len(q_chunks),
            "reduce_levels": reduce_levels + 1,
            "memory_mode": ctx.mode,
            "answer": final_ans,
        }

    def process_giant_query(
        self,
        giant_query: str,
        llm_call: Callable[[str, str], str],
        *,
        task_instruction: str = "Analyze the text below using the retrieved memory context and answer the final question.",
        max_prompt_chars: int = 12000,
        pre_filter_top_k: int = 5,
        mode: str = "auto",  # 'auto' | 'prefilter' | 'map_reduce'
    ) -> dict:
        """Handle giant & multi-million-char prompts:
        - Single-shot if <= max_prompt_chars
        - 'prefilter' (or 'auto' for >50K chars): fast IDF pre-filter + single-shot LLM
        - 'map_reduce' (or 'auto' for <=50K chars): full Recursive Tree Map-Reduce
        """
        ctx = self.ask_context(giant_query)
        sys_p = (
            f"{task_instruction}\n"
            "Use ONLY facts from [MEMORY] and the user input. If a higher turn_N updates a fact, use the latest one."
        )
        if len(giant_query) + len(ctx.prompt_context) <= max_prompt_chars:
            user_p = f"{ctx.prompt_context}\n\n[USER REQUEST]\n{giant_query}"
            ans = llm_call(sys_p, user_p)
            return {"strategy": "single_shot_with_memory", "chunks": 1, "memory_mode": ctx.mode, "answer": ans}

        if mode == "map_reduce":
            return self.map_reduce_query(giant_query, llm_call, task_instruction=task_instruction, max_prompt_chars=max_prompt_chars)

        if mode == "prefilter" or (mode == "auto" and len(giant_query) > 50000):
            import math
            from .language import terms
            tail_q = giant_query[-500:]
            q_terms = set(terms(tail_q))
            q_chunks = chunk_text(giant_query, max_chars=1500, overlap=150)
            from collections import Counter
            # Only query terms can contribute to document frequencies or scores.
            chunk_sets = [q_terms & set(terms(ch)) for ch in q_chunks]
            n_ch = len(q_chunks)
            frequency = Counter(t for cs in chunk_sets for t in cs)
            idf = {t: math.log(1.0 + n_ch / (1.0 + frequency[t])) for t in q_terms}
            scored = []
            for idx, (ch, cs) in enumerate(zip(q_chunks, chunk_sets)):
                hit_terms = cs
                if hit_terms:
                    score = sum(idf[t] for t in hit_terms)
                    scored.append((score, idx, ch))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            selected = sorted(scored[:pre_filter_top_k], key=lambda x: x[1])
            body = "\n".join(f"[Filtered Chunk {idx+1}/{len(q_chunks)}]\n{ch}" for _, idx, ch in selected)
            user_p = f"{ctx.prompt_context}\n\n[FILTERED EXCERPTS FROM {len(giant_query):,}-CHAR INPUT]\n{body}\n\n[FINAL QUESTION]\n{tail_q}"
            ans = llm_call(sys_p, user_p)
            return {
                "strategy": "hierarchical_prefilter_with_memory",
                "total_chunks": len(q_chunks),
                "selected_chunks": len(selected),
                "memory_mode": ctx.mode,
                "answer": ans,
            }

        return self.map_reduce_query(giant_query, llm_call, task_instruction=task_instruction, max_prompt_chars=max_prompt_chars)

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
        est_q_tokens = max(16, int(len(question) / 3.5))
        free_tokens = max(min_mem_tokens, model_ctx_tokens - reserve_reply_tokens - est_q_tokens)
        mem_token_budget = min(max_mem_tokens, free_tokens)

        # Dynamic fact adaptation: scale top_k & min_score by query length, memory size, and BPCN gate
        n_items = len(self.ctrl.vec_db._items) if self.ctrl.vec_db else 0
        lowered = question.lower()
        is_complex = len(question) > 120 or any(marker in lowered for marker in LEXICAL_RULES['retrieval']['complexity_markers'])
        dyn_top_k = 2 if (not is_complex and n_items < 30) else (6 if is_complex or n_items > 150 else 4)
        dyn_min_score = 0.30 if is_complex else 0.35

        bpcn_rec = None
        if self.ctrl.bpcn is not None and not is_complex:
            bpcn_rec = self.ctrl.bpcn.recommend_budget(question)
            dyn_top_k = max(2, dyn_top_k + bpcn_rec["top_k_delta"])
            dyn_min_score = round(min(0.55, dyn_min_score + bpcn_rec["min_score_delta"]), 3)
            mem_token_budget = max(min_mem_tokens, int(mem_token_budget * bpcn_rec["budget_scale"]))

        if self.ctrl.vec_db is not None:
            from .vector_store import VectorDBConfig
            self.ctrl.vec_db.db_cfg = VectorDBConfig(
                backend=self.ctrl.vec_db.db_cfg.backend,
                db_path=self.ctrl.vec_db.db_cfg.db_path,
                top_k=dyn_top_k,
                min_score=dyn_min_score,
            )
            self.ctrl.config = SVYAZControllerConfig(
                fact_db_path=self.ctrl.config.fact_db_path,
                namespace=self.ctrl.config.namespace,
                use_vector_db=self.ctrl.config.use_vector_db,
                use_bpcn=self.ctrl.config.use_bpcn,
                bpcn_seed=self.ctrl.config.bpcn_seed,
                bpcn_compressed_path=self.ctrl.config.bpcn_compressed_path,
                vector_db=self.ctrl.vec_db.db_cfg,
                embedder=self.ctrl.config.embedder,
            )

        old_budget = self.max_context_chars
        self.max_context_chars = int(mem_token_budget * 3.5)
        try:
            ctx = self.ask_context(question)
        finally:
            self.max_context_chars = old_budget

        return {
            "context": ctx,
            "dynamic_top_k": dyn_top_k,
            "dynamic_min_score": dyn_min_score,
            "mem_token_budget": mem_token_budget,
            "est_context_tokens": max(1, int(len(ctx.prompt_context) / 3.5)),
            "bpcn_gate": bpcn_rec,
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
            from .language import canonical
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
            "vector_items": len(self.ctrl.vec_db._items) if self.ctrl.vec_db else 0,
            "query_cache_entries": len(self.ctrl.vec_db._qcache) if self.ctrl.vec_db else 0,
            "bpcn": self.bpcn_status(),
        }

    def close(self):
        self.ctrl.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
