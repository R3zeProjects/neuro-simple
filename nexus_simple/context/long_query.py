"""Bounded long-context Map-Reduce and IDF prefilter; replaceable as a unit."""
from __future__ import annotations
from typing import Callable
from weakref import proxy


class LongQueryProcessor:
    def __init__(self, context, chunker):
        self.context, self.chunker = proxy(context), chunker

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
        ctx = self.context.ask_context(giant_text)
        chunk_budget = max_prompt_chars - len(ctx.prompt_context) - 700
        if chunk_budget <= overlap or max_workers < 1:
            raise ValueError("insufficient map-reduce prompt budget or invalid worker count")

        def bounded_call(system: str, user: str) -> str:
            if len(user) > max_prompt_chars:
                raise ValueError("map-reduce input exceeds max_prompt_chars")
            return llm_call(system, user)

        q_chunks = self.chunker(giant_text, max_chars=chunk_budget, overlap=overlap)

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
        ctx = self.context.ask_context(giant_query)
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
            from ..memory_core.language import terms
            tail_q = giant_query[-500:]
            q_terms = set(terms(tail_q))
            q_chunks = self.chunker(giant_query, max_chars=1500, overlap=150)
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

