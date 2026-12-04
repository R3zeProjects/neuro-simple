"""Test upgraded standalone nexus_simplification (WAL + RRF) on 25 questions."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nexus_simple import NexusMemory
from ab_15q_vector_benchmark import call_qwen, check_answer
from ab_25q_benchmark import QUESTIONS_15, EXTRA_QUESTIONS_10, build_turns_25


def main():
    questions = QUESTIONS_15 + EXTRA_QUESTIONS_10
    turns = build_turns_25()
    sys_nexus = (
        "Answer the question concisely using ONLY the memory records below. "
        "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
        "If it says [NO VERIFIED RECORD IN MEMORY] or the entity is absent, reply exactly: UNKNOWN."
    )

    with NexusMemory(embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
        t0 = time.perf_counter()
        mem.ingest_many(turns)
        ingest_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rows = []
        for item in questions:
            tr0 = time.perf_counter()
            ctx = mem.ask_context(item["q"])
            ret_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
            res = call_qwen(sys_nexus, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
            ok = check_answer(res["answer"], item["expected"], item["stale"])
            rows.append({**item, **res, "mode": ctx.mode, "ret_ms": ret_ms, "correct": ok})
            if not ok:
                print(f"  [FAIL] {item['id']} ({ctx.mode}): expected={item['expected']!r} got={res['answer']!r}")

    out = {
        "accuracy": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
        "avg_retrieve_ms": round(sum(r["ret_ms"] for r in rows) / len(rows), 2),
        "avg_wall_ms": round(sum(r["wall_ms"] for r in rows) / len(rows), 1),
        "ingest_ms": ingest_ms,
    }
    (Path(__file__).parent / "results_nexus_rrf_25q.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("UPGRADED NEXUS 25Q:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
