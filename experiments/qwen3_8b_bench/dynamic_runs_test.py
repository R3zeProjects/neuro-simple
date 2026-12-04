"""3-Run Dynamic Test: tests dynamic fact & token adaptation across 3 different question counts (7, 14, 21)."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.nexus_simplification import NexusMemory
from ab_15q_vector_benchmark import INITIAL_TURNS, UPDATE_TURNS, QUESTIONS_15, DISTRACTOR_BLOCK, call_qwen, check_answer
from ab_25q_benchmark import EXTRA_INITIAL_10, EXTRA_UPDATES_10, EXTRA_QUESTIONS_10


def run_single_dynamic_trial(run_id: int, num_questions: int, model_ctx_tokens: int, distractors: int, seed: int) -> dict:
    rng = random.Random(seed)
    all_q = list(QUESTIONS_15) + list(EXTRA_QUESTIONS_10)
    selected_q = rng.sample(all_q, num_questions)

    turns = list(INITIAL_TURNS) + list(EXTRA_INITIAL_10)
    for i in range(distractors):
        turns.append(f"[DynLog r{run_id}#{i+1}] " + DISTRACTOR_BLOCK)
    turns.extend(UPDATE_TURNS)
    turns.extend(EXTRA_UPDATES_10)

    with NexusMemory(embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
        t_ing0 = time.perf_counter()
        mem.ingest_many(turns)
        ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 2)

        rows = []
        for item in selected_q:
            t_r0 = time.perf_counter()
            dyn = mem.ask_context_dynamic(item["q"], model_ctx_tokens=model_ctx_tokens)
            ret_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)
            ctx = dyn["context"]
            sys_p = (
                "Answer concisely using ONLY the memory records below. "
                "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
                "If it says [NO VERIFIED RECORD IN MEMORY] or the entity is absent, reply exactly: UNKNOWN."
            )
            res = call_qwen(sys_p, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
            ok = check_answer(res["answer"], item["expected"], item["stale"])
            rows.append({
                "id": item["id"],
                "correct": ok,
                "mode": ctx.mode,
                "dyn_top_k": dyn["dynamic_top_k"],
                "mem_token_budget": dyn["mem_token_budget"],
                "prompt_tokens": res["prompt_tokens"],
                "ret_ms": ret_ms,
                "wall_ms": res["wall_ms"],
            })

    return {
        "run_id": run_id,
        "seed": seed,
        "num_questions": num_questions,
        "model_ctx_tokens": model_ctx_tokens,
        "session_turns": len(turns),
        "accuracy": f"{sum(r['correct'] for r in rows)}/{num_questions}",
        "correct": sum(r["correct"] for r in rows),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / num_questions, 1),
        "avg_mem_budget": round(sum(r["mem_token_budget"] for r in rows) / num_questions, 1),
        "avg_retrieve_ms": round(sum(r["ret_ms"] for r in rows) / num_questions, 2),
        "avg_wall_ms": round(sum(r["wall_ms"] for r in rows) / num_questions, 1),
        "ingest_ms": ingest_ms,
    }


def main():
    configs = [
        {"run_id": 1, "num_questions": 7, "model_ctx_tokens": 2048, "distractors": 15, "seed": 101},
        {"run_id": 2, "num_questions": 14, "model_ctx_tokens": 4096, "distractors": 35, "seed": 202},
        {"run_id": 3, "num_questions": 21, "model_ctx_tokens": 8192, "distractors": 60, "seed": 303},
    ]
    results = []
    for cfg in configs:
        r = run_single_dynamic_trial(**cfg)
        results.append(r)
        print(f"[Run {r['run_id']}] N={r['num_questions']} | ctx={r['model_ctx_tokens']} | acc={r['accuracy']} | avg_tok={r['avg_prompt_tokens']} | ret={r['avg_retrieve_ms']} ms | wall={r['avg_wall_ms']} ms")

    (Path(__file__).parent / "results_dynamic_3runs.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
