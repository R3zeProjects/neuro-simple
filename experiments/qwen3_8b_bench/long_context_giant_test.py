"""Long-context (~25K+ tokens) + Giant Query (~22K chars) + Persistence test on Qwen3-8B."""
import json
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.nexus_simplification import NexusMemory
from ab_15q_vector_benchmark import INITIAL_TURNS, UPDATE_TURNS, DISTRACTOR_BLOCK, call_qwen, check_answer
from ab_25q_benchmark import EXTRA_INITIAL_10, EXTRA_UPDATES_10

LONG_QUESTIONS = [
    {"id": "L1_early_static_quartz", "q": "Какой код у модуля Кварц?", "expected": "Q7R9", "stale": None},
    {"id": "L2_early_static_core7", "q": "What is the temperature of Core-7?", "expected": "310 K", "stale": None},
    {"id": "L3_early_static_omega", "q": "Какая пропускная способность канала Омега?", "expected": "10 Gbps", "stale": None},
    {"id": "L4_early_static_vault", "q": "Who owns the Vault-9 key?", "expected": "Elena Vance", "stale": None},
    {"id": "L5_rewrite_zorb", "q": "At what frequency does Sensor Zorb transmit?", "expected": "91 MHz", "stale": "73 MHz"},
    {"id": "L6_rewrite_delta", "q": "Каково состояние узла Дельта?", "expected": "активен", "stale": "остановлен"},
    {"id": "L7_rewrite_vostok", "q": "Какая задержка репликации у кластера Восток?", "expected": "12 мс", "stale": "45 мс"},
    {"id": "L8_missing", "q": "What is the access code of Unit-X99?", "expected": "UNKNOWN", "stale": None},
]


def build_ultra_long_turns(repeat_distractors: int = 240) -> list[str]:
    turns = list(INITIAL_TURNS) + list(EXTRA_INITIAL_10)
    for i in range(repeat_distractors):
        turns.append(f"[Log #{i+1}] " + DISTRACTOR_BLOCK)
    turns.extend(UPDATE_TURNS)
    turns.extend(EXTRA_UPDATES_10)
    for i in range(10):
        turns.append(f"[Post-Log #{i+1}] " + DISTRACTOR_BLOCK)
    return turns


def main():
    turns = build_ultra_long_turns(repeat_distractors=240)  # ~26K+ tokens total
    full_history = "\n".join(turns)
    print(f"Total session turns: {len(turns)}, chars: {len(full_history):,}, est tokens: ~{len(full_history)//4:,}")

    # 1. Test Default Qwen3-8B (-c 8192) on full ~26K token history
    sys_base = "Answer concisely using ONLY the session log. If missing, reply UNKNOWN."
    default_status = "ok"
    default_error = None
    try:
        res_def = call_qwen(sys_base, f"Session log:\n{full_history}\n\nQuestion: {LONG_QUESTIONS[0]['q']}")
        default_ans = res_def["answer"]
    except urllib.error.HTTPError as e:
        default_status = f"HTTP_{e.code}_OVERFLOW"
        default_error = e.read().decode("utf-8", errors="replace")[:300]
        default_ans = None
    except Exception as e:
        default_status = f"ERROR_{type(e).__name__}"
        default_error = str(e)[:300]
        default_ans = None
    print(f"Default Qwen3-8B (-c 8192) on ~26K context -> status={default_status} | err={default_error}")

    # 2. Test NexusMemory with disk persistence + long context
    sys_nexus = (
        "Answer the question concisely using ONLY the memory records below. "
        "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
        "If it says [NO VERIFIED RECORD IN MEMORY] or the entity is absent, reply exactly: UNKNOWN."
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        t0 = time.perf_counter()
        with NexusMemory(save_dir=tmpdir, namespace="prod_long", embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
            mem.ingest_many(turns)
            ingest_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            saved_stats = mem.stats()

        # Reopen from disk to verify persistence!
        with NexusMemory(save_dir=tmpdir, namespace="prod_long", embed_model="text-embedding-nomic-embed-text-v1.5") as mem2:
            reopened_stats = mem2.stats()
            rows = []
            for item in LONG_QUESTIONS:
                tr0 = time.perf_counter()
                ctx = mem2.ask_context(item["q"])
                ret_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
                res = call_qwen(sys_nexus, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
                ok = check_answer(res["answer"], item["expected"], item["stale"])
                rows.append({**item, **res, "mode": ctx.mode, "ret_ms": ret_ms, "correct": ok})
                print(f"  [Nexus Long] {item['id']}: ok={ok} ({ctx.mode}) | tok={res['prompt_tokens']} | ret={ret_ms} ms | {res['answer']!r}")

            # 3. Test GIANT QUERY (~22,000 chars!) via process_giant_query (Map-Reduce + SVYAZ memory)
            giant_padding = ("DIAGNOSTIC_STREAM: subsystem_ok=true, crc=0x9F1A, latency_us=142; " * 400)  # ~22,400 chars
            giant_query = (
                "Analyze this diagnostic dump together with memory records:\n"
                + giant_padding
                + "\n[HIDDEN_ALERT] Subsystem Photon-9 reported error_code=E774.\n"
                + "Question: What is the current frequency of Sensor Zorb from memory, AND what error_code did Subsystem Photon-9 report in the dump?"
            )
            tg0 = time.perf_counter()
            giant_out = mem2.process_giant_query(
                giant_query,
                lambda s, u: call_qwen(s, u)["answer"],
                max_prompt_chars=10000,
            )
            giant_ms = round((time.perf_counter() - tg0) * 1000.0, 2)
            print(f"\n[Giant Query] chars={len(giant_query):,} | strategy={giant_out['strategy']} | chunks={giant_out['chunks']} | ms={giant_ms}")
            print(f"[Giant Answer] {giant_out['answer']!r}")

            # 4. Test forget_entity & list_facts
            facts_before = len(mem2.list_facts())
            deleted = mem2.forget_entity("Core-7")
            facts_after = len(mem2.list_facts())
            print(f"[Management] facts_before={facts_before}, deleted(Core-7)={deleted}, facts_after={facts_after}")

    summary = {
        "history_turns": len(turns),
        "history_chars": len(full_history),
        "est_history_tokens": len(full_history) // 4,
        "default_qwen3_8b_8k": {"status": default_status, "error": default_error, "answer": default_ans},
        "nexus_long_context": {
            "correct": sum(r["correct"] for r in rows),
            "total": len(rows),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
            "avg_retrieve_ms": round(sum(r["ret_ms"] for r in rows) / len(rows), 2),
            "avg_wall_ms": round(sum(r["wall_ms"] for r in rows) / len(rows), 1),
            "ingest_ms": ingest_ms,
            "persisted_items": reopened_stats["vector_items"],
        },
        "giant_query": {
            "chars": len(giant_query),
            "strategy": giant_out["strategy"],
            "chunks": giant_out["chunks"],
            "wall_ms": giant_ms,
            "has_91mhz": "91" in giant_out["answer"],
            "has_e774": "e774" in giant_out["answer"].lower(),
            "answer": giant_out["answer"],
        },
    }
    (Path(__file__).parent / "results_long_giant.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LONG & GIANT SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
