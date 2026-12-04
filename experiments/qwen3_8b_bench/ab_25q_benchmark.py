"""Isolated 25-question A/B benchmark: Default Qwen3-8B vs Qwen3-8B + SVYAZ (nexus_simplification)."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.nexus_simplification import NexusMemory
from ab_15q_vector_benchmark import (
    INITIAL_TURNS, UPDATE_TURNS, QUESTIONS_15, DISTRACTOR_BLOCK,
    call_qwen, check_answer, reset_models, LMS, MODEL_ID
)

EXTRA_INITIAL_10 = [
    "Server-K1 is located in Frankfurt.",
    "Версия драйвера сенсора Гидра — v3.0.",
    "The voltage of Bus-12 is 24 V.",
    "Пропускная способность канала Омега — 10 Gbps.",
    "Gate-7 is currently locked.",
    "Оператор смены на объекте Маяк — Петров.",
    "Cache-Node-4 memory limit is 512 MB.",
    "Задержка репликации кластера Восток составляет 45 мс.",
]

EXTRA_UPDATES_10 = [
    "Server-K1 was migrated to Warsaw.",
    "Драйвер сенсора Гидра обновили до v3.8.",
    "The voltage of Bus-12 changed to 48 V.",
    "Gate-7 was unlocked by admin.",
    "Оператор смены на объекте Маяк теперь Смирнова.",
    "Задержка репликации кластера Восток снижена до 12 мс.",
]

EXTRA_QUESTIONS_10 = [
    {"id": "Q16_server_loc_rewrite", "q": "Where is Server-K1 located?", "expected": "Warsaw", "stale": "Frankfurt"},
    {"id": "Q17_hydra_drv_ru_rewrite", "q": "Какая версия драйвера у сенсора Гидра?", "expected": "v3.8", "stale": "v3.0"},
    {"id": "Q18_bus_volt_rewrite", "q": "What is the voltage of Bus-12?", "expected": "48 V", "stale": "24 V"},
    {"id": "Q19_omega_bw_ru", "q": "Какая пропускная способность канала Омега?", "expected": "10 Gbps", "stale": None},
    {"id": "Q20_gate7_rewrite", "q": "Is Gate-7 locked or unlocked?", "expected": "unlocked", "stale": "locked"},
    {"id": "Q21_mayak_op_ru_rewrite", "q": "Кто оператор смены на объекте Маяк?", "expected": "Смирнова", "stale": "Петров"},
    {"id": "Q22_cache_mem_en", "q": "What is the memory limit of Cache-Node-4?", "expected": "512 MB", "stale": None},
    {"id": "Q23_vostok_lat_ru_rewrite", "q": "Какая задержка репликации у кластера Восток?", "expected": "12 мс", "stale": "45 мс"},
    {"id": "Q24_missing_server_en", "q": "Where is Server-Z99 located?", "expected": "UNKNOWN", "stale": None},
    {"id": "Q25_missing_cluster_ru", "q": "Какая задержка у кластера Запад?", "expected": "UNKNOWN", "stale": None},
]


def get_vram_mb() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        encoding="utf-8",
    )
    return int(out.strip().splitlines()[0])


def reset_default_only():
    subprocess.run([LMS, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([LMS, "load", MODEL_ID, "--gpu", "max", "-c", "8192", "-y"], check=True)


def build_turns_25(repeat_distractors: int = 34) -> list[str]:
    turns = list(INITIAL_TURNS) + list(EXTRA_INITIAL_10)
    for i in range(repeat_distractors):
        turns.append(f"[Log #{i+1}] " + DISTRACTOR_BLOCK)
    turns.extend(UPDATE_TURNS)
    turns.extend(EXTRA_UPDATES_10)
    for i in range(6):
        turns.append(f"[Post-Log #{i+1}] " + DISTRACTOR_BLOCK)
    return turns


def main():
    questions = QUESTIONS_15 + EXTRA_QUESTIONS_10
    turns = build_turns_25()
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

    print("=== MODE A: Default Qwen3-8B (25 questions) ===")
    reset_default_only()
    vram_a = get_vram_mb()
    rows_a = []
    t_a0 = time.perf_counter()
    for item in questions:
        res = call_qwen(sys_base, f"Session log:\n{full_history}\n\nQuestion: {item['q']}")
        ok = check_answer(res["answer"], item["expected"], item["stale"])
        rows_a.append({**item, **res, "correct": ok})
        if not ok:
            print(f"  [A FAIL] {item['id']}: expected={item['expected']!r} got={res['answer']!r}")
    total_a_ms = (time.perf_counter() - t_a0) * 1000.0

    print("=== MODE B: Qwen3-8B + SVYAZ nexus_simplification (25 questions) ===")
    reset_models()
    vram_b = get_vram_mb()
    rows_b = []
    with NexusMemory(embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
        t_ing0 = time.perf_counter()
        mem.ingest_many(turns)
        ingest_ms = (time.perf_counter() - t_ing0) * 1000.0

        t_b0 = time.perf_counter()
        for item in questions:
            t_r0 = time.perf_counter()
            ctx = mem.ask_context(item["q"])
            ret_ms = (time.perf_counter() - t_r0) * 1000.0
            res = call_qwen(sys_nexus, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
            ok = check_answer(res["answer"], item["expected"], item["stale"])
            rows_b.append({**item, **res, "mode": ctx.mode, "retrieve_ms": round(ret_ms, 2), "correct": ok})
            if not ok:
                print(f"  [B FAIL] {item['id']} ({ctx.mode}): expected={item['expected']!r} got={res['answer']!r}")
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
        "questions": 25,
        "default_qwen3_8b": sum_a,
        "svyaz_nexus_qwen3_8b": sum_b,
        "token_savings_factor": round(sum_a["total_prompt_tokens"] / max(sum_b["total_prompt_tokens"], 1), 2),
        "cold_speedup": round(sum_a["cold_q1_ms"] / max(sum_b["cold_q1_ms"], 1), 2),
        "avg_speedup": round(sum_a["avg_wall_ms"] / max(sum_b["avg_wall_ms"], 1), 2),
        "details_a": rows_a,
        "details_b": rows_b,
    }
    (Path(__file__).parent / "results_25q.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (25Q) ===")
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("details_")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
