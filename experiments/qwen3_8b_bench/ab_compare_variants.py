"""Isolated 3-way comparison on informal/paraphrased long session:
Mode A:  Baseline Qwen3-8B (full ~3.6K context)
Mode B1: Qwen3-8B + SVYAZ (controlled grammar + BM25 Evidence fallback)
Mode B2: Qwen3-8B + SVYAZ (LLM-extracted structured commits -> FactStore)
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.llm_controller import SVYAZContextController

LMS = r"C:\Users\r3ze\.lmstudio\bin\lms.exe"
API_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL_ID = "qwen3-8b"

INFORMAL_INITIAL = [
    "By the way, I just checked Sensor Zorb and right now it's broadcasting on 73 MHz.",
    "Запиши себе: у модуля Кварц секретный код сейчас Q7R9.",
    "Станция Лира в начале смены стояла на 125 МГц.",
    "For Unit-C9, we initially set the access code to A1B2.",
    "Reactor Alpha is currently sitting in standby mode.",
    "Core-7 thermal reading is 310 K.",
]

DISTRACTOR_BLOCK = (
    "Telemetry log: Packet routing nominal across sector 4; auxiliary buffer utilization 41.2%; "
    "periodic heartbeat acknowledged by relay node 12; checksum verification passed without retry; "
    "background thermal drift within +/-0.4C tolerance; diagnostic queue empty; "
    "Журнал телеметрии: пропускная способность шины в норме, задержка 1.8 мс, ошибок CRC не зафиксировано. "
)

INFORMAL_UPDATES = [
    "Update: engineers bumped Sensor Zorb up to 91 MHz.",
    "Heads up, Unit-C9 access code got rotated to Z8Q2.",
    "Reactor Alpha just switched over to active.",
    "Только что диспетчер перевёл станцию Лира на 144 МГц.",
]

QUESTIONS = [
    {"id": "Q1_rewrite_en", "q": "At what frequency does Sensor Zorb transmit?", "expected": "91 MHz", "stale": "73 MHz"},
    {"id": "Q2_ru_static", "q": "Какой код у модуля Кварц?", "expected": "Q7R9", "stale": None},
    {"id": "Q3_ru_rewrite", "q": "На какой частоте работает станция Лира?", "expected": "144 МГц", "stale": "125 МГц"},
    {"id": "Q4_code_rewrite", "q": "What is the access code of Unit-C9?", "expected": "Z8Q2", "stale": "A1B2"},
    {"id": "Q5_status_rewrite", "q": "What is the status of Reactor Alpha?", "expected": "active", "stale": "standby"},
    {"id": "Q6_static_en", "q": "What is the temperature of Core-7?", "expected": "310 K", "stale": None},
    {"id": "Q7_missing", "q": "What is the access code of Unit-X99?", "expected": "UNKNOWN", "stale": None},
]


def reset_model_runtime():
    subprocess.run([LMS, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([LMS, "load", MODEL_ID, "--gpu", "max", "-c", "8192", "-y"], check=True)


def call_qwen(system_prompt: str, user_prompt: str, max_tokens: int = 48) -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt + "\n/no_think"},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = data["choices"][0]["message"]["content"].strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    usage = data.get("usage", {})
    return {
        "answer": text,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "wall_ms": round(wall_ms, 2),
    }


def check_answer(ans: str, expected: str, stale: str | None) -> bool:
    low = ans.lower()
    if expected == "UNKNOWN":
        return any(k in low for k in ("unknown", "not ", "no ", "неизвест", "нет ", "отсутств", "missing", "не указ"))
    if stale and stale.lower() in low and expected.lower() not in low:
        return False
    return expected.lower() in low


def build_turns(repeat_distractors: int = 28) -> list[str]:
    turns = list(INFORMAL_INITIAL)
    for i in range(repeat_distractors):
        turns.append(f"[Log #{i+1}] " + DISTRACTOR_BLOCK)
    turns.extend(INFORMAL_UPDATES)
    for i in range(6):
        turns.append(f"[Post-Log #{i+1}] " + DISTRACTOR_BLOCK)
    return turns


def llm_extract_facts(turn_text: str) -> list[tuple[str, str, str]]:
    """Use Qwen3-8B as a structured tool-call extractor for informal turns."""
    sys_ext = (
        "Extract concrete entity-relation-value facts from the message as a JSON list of objects "
        '[{"entity": "...", "relation": "...", "value": "..."}]. '
        "Allowed relations: frequency, access code, code, status, temperature. "
        "Keep exact entity names (e.g. Sensor Zorb, Модуль Кварц, Станция Лира, Unit-C9, Reactor Alpha, Core-7). "
        "If the message is just routine telemetry/status log with no specific entity fact, return []."
    )
    res = call_qwen(sys_ext, turn_text, max_tokens=128)
    raw = res["answer"]
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
        out = []
        for it in items:
            if isinstance(it, dict) and all(k in it for k in ("entity", "relation", "value")):
                out.append((str(it["entity"]), str(it["relation"]), str(it["value"])))
        return out
    except Exception:
        return []


def run_qa(ctrl: SVYAZContextController | None, sys_prompt: str, full_history: str | None) -> list[dict]:
    results = []
    for item in QUESTIONS:
        if ctrl is None:
            res = call_qwen(sys_prompt, f"Session log:\n{full_history}\n\nQuestion: {item['q']}")
            extra = {}
        else:
            t0 = time.perf_counter()
            ctx = ctrl.build_context(item["q"])
            ret_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            res = call_qwen(sys_prompt, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
            extra = {"svyaz_mode": ctx.mode, "svyaz_retrieve_ms": ret_ms}
        ok = check_answer(res["answer"], item["expected"], item["stale"])
        results.append({**item, **res, **extra, "correct": ok})
    return results


def summarize(rows: list[dict], ingest_ms: float = 0.0) -> dict:
    return {
        "correct": sum(r["correct"] for r in rows),
        "total": len(rows),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
        "cold_q1_ms": rows[0]["wall_ms"],
        "avg_wall_ms": round(sum(r["wall_ms"] for r in rows) / len(rows), 1),
        "ingest_ms": round(ingest_ms, 1),
    }


def main():
    turns = build_turns()
    full_history = "\n".join(turns)

    sys_base = (
        "Answer the question concisely using ONLY the provided session log. "
        "If multiple updates exist, use the LATEST value. "
        "If the information is not in the log, reply exactly: UNKNOWN."
    )
    sys_svyaz = (
        "Answer the question concisely using ONLY the verified memory block below. "
        "If it says [NO VERIFIED RECORD IN MEMORY], reply exactly: UNKNOWN."
    )

    # --- MODE A: Baseline ---
    print("=== MODE A: Baseline Qwen3-8B ===")
    reset_model_runtime()
    rows_a = run_qa(None, sys_base, full_history)
    for r in rows_a:
        print(f"  [A] {r['id']}: ok={r['correct']} | tok={r['prompt_tokens']} | {r['wall_ms']} ms | {r['answer']!r}")

    # --- MODE B1: SVYAZ Controlled Grammar + BM25 fallback ---
    print("\n=== MODE B1: Qwen3-8B + SVYAZ (Grammar + Evidence) ===")
    reset_model_runtime()
    with SVYAZContextController() as ctrl1:
        t0 = time.perf_counter()
        for t in turns:
            ctrl1.ingest_turn(t)
        ingest_b1 = (time.perf_counter() - t0) * 1000.0
        rows_b1 = run_qa(ctrl1, sys_svyaz, None)
    for r in rows_b1:
        print(f"  [B1] {r['id']}: ok={r['correct']} ({r['svyaz_mode']}) | tok={r['prompt_tokens']} | {r['wall_ms']} ms | {r['answer']!r}")

    # --- MODE B2: SVYAZ + LLM Tool-Call Extractor ---
    print("\n=== MODE B2: Qwen3-8B + SVYAZ (LLM Tool-Call Extractor -> FactStore) ===")
    reset_model_runtime()
    with SVYAZContextController() as ctrl2:
        t0 = time.perf_counter()
        for idx, t in enumerate(turns, 1):
            ctrl2.svyaz.add_document(f"turn_{idx}", t)
            # Fast heuristic pre-filter avoids LLM call on obvious telemetry noise, or call on candidate turns
            if not t.startswith("[Log #") and not t.startswith("[Post-Log #"):
                for e, rel, val in llm_extract_facts(t):
                    ctrl2.svyaz.commit(e, rel, val)
        ingest_b2 = (time.perf_counter() - t0) * 1000.0
        rows_b2 = run_qa(ctrl2, sys_svyaz, None)
    for r in rows_b2:
        print(f"  [B2] {r['id']}: ok={r['correct']} ({r['svyaz_mode']}) | tok={r['prompt_tokens']} | {r['wall_ms']} ms | {r['answer']!r}")

    summary = {
        "mode_a_baseline": summarize(rows_a),
        "mode_b1_grammar": summarize(rows_b1, ingest_b1),
        "mode_b2_llm_tool": summarize(rows_b2, ingest_b2),
        "details": {"A": rows_a, "B1": rows_b1, "B2": rows_b2},
    }
    out = Path(__file__).parent / "results_compare_variants.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== COMPARISON SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
