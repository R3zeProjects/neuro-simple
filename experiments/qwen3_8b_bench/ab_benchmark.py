"""Isolated A/B benchmark: Qwen3-8B Baseline (full context) vs Qwen3-8B + SVYAZ Controller."""
import json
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

# Long session log with initial facts, realistic noisy telemetry/distractors, and fact updates (rewrites).
SESSION_TURNS = [
    "Sensor Zorb transmits at 73 MHz.",
    "Код модуля Кварц — Q7R9.",
    "Станция Лира работает на частоте 125 МГц.",
    "The access code of Unit-C9 is A1B2.",
    "The status of Reactor Alpha is standby.",
    "The temperature of Core-7 is 310 K.",
]

DISTRACTOR_BLOCK = (
    "Telemetry log: Packet routing nominal across sector 4; auxiliary buffer utilization 41.2%; "
    "periodic heartbeat acknowledged by relay node 12; checksum verification passed without retry; "
    "background thermal drift within +/-0.4C tolerance; diagnostic queue empty; "
    "Журнал телеметрии: пропускная способность шины в норме, задержка 1.8 мс, ошибок CRC не зафиксировано. "
)

UPDATES = [
    "Sensor Zorb was retuned to 91 MHz.",
    "The access code of Unit-C9 is Z8Q2.",
    "The status of Reactor Alpha is active.",
    "Станция Лира была перенастроена на частоту 144 МГц.",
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
    """Hard reset of loaded model and KV cache between Mode A and Mode B."""
    subprocess.run([LMS, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([LMS, "load", MODEL_ID, "--gpu", "max", "-c", "8192", "-y"], check=True)


def call_qwen(system_prompt: str, user_prompt: str) -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt + "\n/no_think"},
        ],
        "temperature": 0.0,
        "max_tokens": 48,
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
    # Strip any <think>...</think> block if emitted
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


def build_long_session_text(repeat_distractors: int = 28) -> list[str]:
    turns = list(SESSION_TURNS)
    for i in range(repeat_distractors):
        turns.append(f"[Log #{i+1}] " + DISTRACTOR_BLOCK)
    turns.extend(UPDATES)
    for i in range(6):
        turns.append(f"[Post-Log #{i+1}] " + DISTRACTOR_BLOCK)
    return turns


def main():
    turns = build_long_session_text()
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

    # ---------------- MODE A: Baseline Qwen3-8B (Full Context) ----------------
    print("=== Resetting model for MODE A (Baseline Qwen3-8B) ===")
    reset_model_runtime()
    mode_a = []
    for item in QUESTIONS:
        res = call_qwen(sys_base, f"Session log:\n{full_history}\n\nQuestion: {item['q']}")
        ok = check_answer(res["answer"], item["expected"], item["stale"])
        mode_a.append({**item, **res, "correct": ok})
        print(f"[A] {item['id']}: ok={ok} | tokens={res['prompt_tokens']} | {res['wall_ms']} ms | ans={res['answer']!r}")

    # ---------------- MODE B: Qwen3-8B + SVYAZ Controller ----------------
    print("\n=== Resetting model & SVYAZ for MODE B (Qwen3-8B + SVYAZ) ===")
    reset_model_runtime()
    mode_b = []
    with SVYAZContextController() as ctrl:
        t_ingest0 = time.perf_counter()
        for t in turns:
            ctrl.ingest_turn(t)
        ingest_ms = (time.perf_counter() - t_ingest0) * 1000.0

        for item in QUESTIONS:
            t_ret0 = time.perf_counter()
            ctx = ctrl.build_context(item["q"])
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0
            res = call_qwen(sys_svyaz, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
            ok = check_answer(res["answer"], item["expected"], item["stale"])
            mode_b.append({
                **item, **res,
                "svyaz_mode": ctx.mode,
                "svyaz_retrieve_ms": round(ret_ms, 3),
                "correct": ok,
            })
            print(f"[B] {item['id']}: ok={ok} | tokens={res['prompt_tokens']} | {res['wall_ms']} ms (ret {ret_ms:.2f} ms) | ans={res['answer']!r}")

    # Summary
    acc_a = sum(x["correct"] for x in mode_a)
    acc_b = sum(x["correct"] for x in mode_b)
    tok_a = sum(x["prompt_tokens"] for x in mode_a) / len(mode_a)
    tok_b = sum(x["prompt_tokens"] for x in mode_b) / len(mode_b)
    ms_a = sum(x["wall_ms"] for x in mode_a) / len(mode_a)
    ms_b = sum(x["wall_ms"] for x in mode_b) / len(mode_b)

    summary = {
        "model": MODEL_ID,
        "questions_count": len(QUESTIONS),
        "mode_a_baseline": {"correct": acc_a, "avg_prompt_tokens": round(tok_a, 1), "avg_wall_ms": round(ms_a, 1)},
        "mode_b_svyaz": {"correct": acc_b, "avg_prompt_tokens": round(tok_b, 1), "avg_wall_ms": round(ms_b, 1), "ingest_ms": round(ingest_ms, 2)},
        "token_reduction_factor": round(tok_a / max(tok_b, 1), 2),
        "speedup_factor": round(ms_a / max(ms_b, 1), 2),
        "details_a": mode_a,
        "details_b": mode_b,
    }
    out_path = Path(__file__).parent / "results_ab.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("details_")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
