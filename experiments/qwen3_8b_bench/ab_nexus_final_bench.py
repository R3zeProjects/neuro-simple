"""Final isolated benchmark: Default Qwen3-8B vs Qwen3-8B + SVYAZ (nexus_simplification).
Measures token consumption, VRAM usage, ingest/retrieval speed, cold & avg latency, and accuracy across 15 questions.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.nexus_simplification import NexusMemory
from ab_15q_vector_benchmark import (
    QUESTIONS_15, build_turns, call_qwen, check_answer, reset_models, LMS, MODEL_ID
)


def get_vram_mb() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        encoding="utf-8",
    )
    return int(out.strip().splitlines()[0])


def reset_default_only():
    subprocess.run([LMS, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([LMS, "load", MODEL_ID, "--gpu", "max", "-c", "8192", "-y"], check=True)


def main():
    turns = build_turns(repeat_distractors=32)
    full_history = "\n".join(turns)

    sys_base = (
        "Answer the question concisely using ONLY the provided session log. "
        "If multiple updates exist, use the LATEST value. "
        "If the information is not in the log, reply exactly: UNKNOWN."
    )
    sys_nexus = (
        "Answer the question concisely using ONLY the memory records below. "
        "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
        "If it says [NO VERIFIED RECORD IN MEMORY] or the entity is absent, reply exactly: UNKNOWN."
    )

    # ---------------- MODE A: Default Qwen3-8B ----------------
    print("=== MODE A: Default Qwen3-8B (no SVYAZ) ===")
    reset_default_only()
    vram_a = get_vram_mb()
    rows_a = []
    t_a0 = time.perf_counter()
    for item in QUESTIONS_15:
        res = call_qwen(sys_base, f"Session log:\n{full_history}\n\nQuestion: {item['q']}")
        ok = check_answer(res["answer"], item["expected"], item["stale"])
        rows_a.append({**item, **res, "correct": ok})
    total_a_ms = (time.perf_counter() - t_a0) * 1000.0

    # ---------------- MODE B: Qwen3-8B + SVYAZ (nexus_simplification) ----------------
    print("=== MODE B: Qwen3-8B + SVYAZ (nexus_simplification) ===")
    reset_models()
    vram_b = get_vram_mb()
    rows_b = []
    with NexusMemory(embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
        t_ing0 = time.perf_counter()
        mem.ingest_many(turns)
        ingest_ms = (time.perf_counter() - t_ing0) * 1000.0

        t_b0 = time.perf_counter()
        for item in QUESTIONS_15:
            t_r0 = time.perf_counter()
            ctx = mem.ask_context(item["q"])
            ret_ms = (time.perf_counter() - t_r0) * 1000.0
            res = call_qwen(sys_nexus, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
            ok = check_answer(res["answer"], item["expected"], item["stale"])
            rows_b.append({**item, **res, "mode": ctx.mode, "retrieve_ms": round(ret_ms, 2), "correct": ok})
        total_b_ms = (time.perf_counter() - t_b0) * 1000.0
        stats_b = mem.stats()

    def agg(rows, total_ms, vram_mb, ingest_ms=0.0):
        tot_pt = sum(r["prompt_tokens"] for r in rows)
        return {
            "accuracy": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
            "correct": sum(r["correct"] for r in rows),
            "total_prompt_tokens": tot_pt,
            "avg_prompt_tokens": round(tot_pt / len(rows), 1),
            "vram_used_mb": vram_mb,
            "ingest_ms": round(ingest_ms, 2),
            "cold_q1_ms": rows[0]["wall_ms"],
            "avg_wall_ms": round(sum(r["wall_ms"] for r in rows) / len(rows), 1),
            "total_qa_ms": round(total_ms, 1),
        }

    sum_a = agg(rows_a, total_a_ms, vram_a)
    sum_b = agg(rows_b, total_b_ms, vram_b, ingest_ms)
    sum_b["avg_retrieve_ms"] = round(sum(r["retrieve_ms"] for r in rows_b) / len(rows_b), 2)
    sum_b["nexus_stats"] = stats_b

    report = {
        "default_qwen3_8b": sum_a,
        "svyaz_nexus_qwen3_8b": sum_b,
        "token_savings_factor": round(sum_a["total_prompt_tokens"] / max(sum_b["total_prompt_tokens"], 1), 2),
        "cold_speedup": round(sum_a["cold_q1_ms"] / max(sum_b["cold_q1_ms"], 1), 2),
        "avg_speedup": round(sum_a["avg_wall_ms"] / max(sum_b["avg_wall_ms"], 1), 2),
    }
    (Path(__file__).parent / "results_nexus_final.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
