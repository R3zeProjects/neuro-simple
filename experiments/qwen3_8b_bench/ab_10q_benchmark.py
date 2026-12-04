"""Isolated A/B benchmark on 10 new diverse questions: Baseline Qwen3-8B vs Qwen3-8B + SVYAZ (B1)."""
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

INITIAL_TURNS = [
    "Router-X7 is running firmware v1.2.",
    "Порт шлюза Орион — 8443.",
    "Train-42 is bound for Berlin.",
    "Руководитель проекта Атлас — Соколов.",
    "AudioNode-3 samples at 48 kHz.",
    "Давление в контуре Бета составляет 14.5 бар.",
    "Elena Vance owns the Vault-9 key.",
    "Состояние узла Дельта — остановлен.",
]

DISTRACTOR_BLOCK = (
    "Telemetry log: Packet routing nominal across sector 4; auxiliary buffer utilization 41.2%; "
    "periodic heartbeat acknowledged by relay node 12; checksum verification passed without retry; "
    "background thermal drift within +/-0.4C tolerance; diagnostic queue empty; "
    "Журнал телеметрии: пропускная способность шины в норме, задержка 1.8 мс, ошибок CRC не зафиксировано. "
)

UPDATE_TURNS = [
    "The firmware of Router-X7 was updated to v2.4.",
    "Train-42 was diverted to Prague.",
    "Руководитель проекта Атлас теперь Волкова.",
    "Давление в контуре Бета повысили до 18.2 бар.",
    "Режим работы узла Дельта изменился на активен.",
]

QUESTIONS_10 = [
    {"id": "Q01_fw_rewrite", "q": "What firmware is installed on Router-X7?", "expected": "v2.4", "stale": "v1.2"},
    {"id": "Q02_port_ru", "q": "Какой порт у шлюза Орион?", "expected": "8443", "stale": None},
    {"id": "Q03_dest_rewrite", "q": "Where is Train-42 headed?", "expected": "Prague", "stale": "Berlin"},
    {"id": "Q04_mgr_ru_rewrite", "q": "Кто руководитель проекта Атлас?", "expected": "Волкова", "stale": "Соколов"},
    {"id": "Q05_rate_en", "q": "At what rate does AudioNode-3 sample?", "expected": "48 kHz", "stale": None},
    {"id": "Q06_press_ru_rewrite", "q": "Какое давление в контуре Бета?", "expected": "18.2", "stale": "14.5"},
    {"id": "Q07_owner_en", "q": "Who owns the Vault-9 key?", "expected": "Elena Vance", "stale": None},
    {"id": "Q08_status_ru_rewrite", "q": "Каково состояние узла Дельта?", "expected": "активен", "stale": "остановлен"},
    {"id": "Q09_missing_en", "q": "What is the firmware version of Switch-Z99?", "expected": "UNKNOWN", "stale": None},
    {"id": "Q10_missing_ru", "q": "Какой порт у шлюза Вега?", "expected": "UNKNOWN", "stale": None},
]


def reset_model_runtime():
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
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    usage = data.get("usage", {})
    return {
        "answer": text,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "wall_ms": round(wall_ms, 2),
    }


def check_answer(ans: str, expected: str, stale: str | None) -> bool:
    low = ans.lower()
    if expected == "UNKNOWN":
        return any(k in low for k in ("unknown", "not ", "no ", "неизвест", "нет ", "отсутств", "missing", "не указ"))
    if stale and stale.lower() in low and expected.lower() not in low:
        return False
    return expected.lower() in low


def build_turns(repeat_distractors: int = 30) -> list[str]:
    turns = list(INITIAL_TURNS)
    for i in range(repeat_distractors):
        turns.append(f"[Log #{i+1}] " + DISTRACTOR_BLOCK)
    turns.extend(UPDATE_TURNS)
    for i in range(6):
        turns.append(f"[Post-Log #{i+1}] " + DISTRACTOR_BLOCK)
    return turns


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

    print("=== MODE A: Baseline Qwen3-8B (10 questions) ===")
    reset_model_runtime()
    rows_a = []
    for item in QUESTIONS_10:
        res = call_qwen(sys_base, f"Session log:\n{full_history}\n\nQuestion: {item['q']}")
        ok = check_answer(res["answer"], item["expected"], item["stale"])
        rows_a.append({**item, **res, "correct": ok})
        print(f"  [A] {item['id']}: ok={ok} | tok={res['prompt_tokens']} | {res['wall_ms']} ms | {res['answer']!r}")

    print("\n=== MODE B1: Qwen3-8B + SVYAZ (10 questions) ===")
    reset_model_runtime()
    rows_b = []
    with SVYAZContextController() as ctrl:
        t0 = time.perf_counter()
        for t in turns:
            ctrl.ingest_turn(t)
        ingest_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        for item in QUESTIONS_10:
            t_r = time.perf_counter()
            ctx = ctrl.build_context(item["q"])
            ret_ms = round((time.perf_counter() - t_r) * 1000.0, 3)
            res = call_qwen(sys_svyaz, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
            ok = check_answer(res["answer"], item["expected"], item["stale"])
            rows_b.append({**item, **res, "svyaz_mode": ctx.mode, "svyaz_retrieve_ms": ret_ms, "correct": ok})
            print(f"  [B1] {item['id']}: ok={ok} ({ctx.mode}) | tok={res['prompt_tokens']} | {res['wall_ms']} ms | {res['answer']!r}")

    acc_a = sum(r["correct"] for r in rows_a)
    acc_b = sum(r["correct"] for r in rows_b)
    tok_a = round(sum(r["prompt_tokens"] for r in rows_a) / len(rows_a), 1)
    tok_b = round(sum(r["prompt_tokens"] for r in rows_b) / len(rows_b), 1)
    ms_a = round(sum(r["wall_ms"] for r in rows_a) / len(rows_a), 1)
    ms_b = round(sum(r["wall_ms"] for r in rows_b) / len(rows_b), 1)

    summary = {
        "questions": 10,
        "mode_a_baseline": {"correct": acc_a, "avg_prompt_tokens": tok_a, "cold_q1_ms": rows_a[0]["wall_ms"], "avg_wall_ms": ms_a},
        "mode_b1_svyaz": {"correct": acc_b, "avg_prompt_tokens": tok_b, "cold_q1_ms": rows_b[0]["wall_ms"], "avg_wall_ms": ms_b, "ingest_ms": ingest_ms},
        "token_reduction_factor": round(tok_a / max(tok_b, 1), 2),
        "details_a": rows_a,
        "details_b": rows_b,
    }
    (Path(__file__).parent / "results_10q.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (10Q) ===")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("details_")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
