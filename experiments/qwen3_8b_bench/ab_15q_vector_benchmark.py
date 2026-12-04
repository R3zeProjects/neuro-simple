"""Isolated 15-question A/B benchmark:
Mode A:  Baseline Qwen3-8B (full noisy session ~4.5K tokens)
Mode B3: Qwen3-8B + SVYAZ Hybrid (SQLite FactStore + Nomic Vector DB + Chronology)
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.system import SVYAZ
from svyaz4.vector_store import VectorMemoryIndex

LMS = r"C:\Users\r3ze\.lmstudio\bin\lms.exe"
API_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL_ID = "qwen3-8b"
EMBED_MODEL = "text-embedding-nomic-embed-text-v1.5"

INITIAL_TURNS = [
    "By the way, Sensor Zorb is broadcasting on 73 MHz.",
    "Запиши себе: у модуля Кварц секретный код сейчас Q7R9.",
    "Станция Лира в начале смены стояла на 125 МГц.",
    "For Unit-C9, the access code is A1B2.",
    "Reactor Alpha is currently in standby mode.",
    "Core-7 thermal reading is 310 K.",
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
    "Update: engineers bumped Sensor Zorb up to 91 MHz.",
    "Только что диспетчер перевёл станцию Лира на 144 МГц.",
    "Heads up, Unit-C9 access code got rotated to Z8Q2.",
    "Reactor Alpha just switched over to active.",
    "The firmware of Router-X7 was updated to v2.4.",
    "Train-42 was diverted to Prague.",
    "Руководитель проекта Атлас теперь Волкова.",
    "Давление в контуре Бета повысили до 18.2 бар.",
    "Режим работы узла Дельта изменился на активен.",
]

QUESTIONS_15 = [
    {"id": "Q01_zorb_rewrite", "q": "At what frequency does Sensor Zorb transmit?", "expected": "91 MHz", "stale": "73 MHz"},
    {"id": "Q02_quartz_ru", "q": "Какой код у модуля Кварц?", "expected": "Q7R9", "stale": None},
    {"id": "Q03_lira_ru_rewrite", "q": "На какой частоте работает станция Лира?", "expected": "144 МГц", "stale": "125 МГц"},
    {"id": "Q04_unitc9_rewrite", "q": "What is the access code of Unit-C9?", "expected": "Z8Q2", "stale": "A1B2"},
    {"id": "Q05_reactor_rewrite", "q": "What is the status of Reactor Alpha?", "expected": "active", "stale": "standby"},
    {"id": "Q06_core7_temp", "q": "What is the temperature of Core-7?", "expected": "310 K", "stale": None},
    {"id": "Q07_router_fw_rewrite", "q": "What firmware is installed on Router-X7?", "expected": "v2.4", "stale": "v1.2"},
    {"id": "Q08_orion_port_ru", "q": "Какой порт у шлюза Орион?", "expected": "8443", "stale": None},
    {"id": "Q09_train_dest_rewrite", "q": "Where is Train-42 headed?", "expected": "Prague", "stale": "Berlin"},
    {"id": "Q10_atlas_mgr_ru_rewrite", "q": "Кто руководитель проекта Атлас?", "expected": "Волкова", "stale": "Соколов"},
    {"id": "Q11_audio_rate", "q": "At what rate does AudioNode-3 sample?", "expected": "48 kHz", "stale": None},
    {"id": "Q12_beta_press_rewrite", "q": "Какое давление в контуре Бета?", "expected": "18.2", "stale": "14.5"},
    {"id": "Q13_vault_owner", "q": "Who owns the Vault-9 key?", "expected": "Elena Vance", "stale": None},
    {"id": "Q14_delta_status_ru_rewrite", "q": "Каково состояние узла Дельта?", "expected": "активен", "stale": "остановлен"},
    {"id": "Q15_missing_unit", "q": "What is the access code of Unit-X99?", "expected": "UNKNOWN", "stale": None},
]


def reset_models():
    subprocess.run([LMS, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([LMS, "load", EMBED_MODEL, "--gpu", "max", "-y"], check=True)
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
    return {"answer": text, "prompt_tokens": usage.get("prompt_tokens", 0), "wall_ms": round(wall_ms, 2)}


def check_answer(ans: str, expected: str, stale: str | None) -> bool:
    low = ans.lower()
    if expected == "UNKNOWN":
        return any(k in low for k in ("unknown", "not ", "no ", "неизвест", "нет ", "отсутств", "missing", "не указ"))
    if stale and stale.lower() in low and expected.lower() not in low:
        return False
    return expected.lower() in low


def build_turns(repeat_distractors: int = 32) -> list[str]:
    turns = list(INITIAL_TURNS)
    for i in range(repeat_distractors):
        turns.append(f"[Log #{i+1}] " + DISTRACTOR_BLOCK)
    turns.extend(UPDATE_TURNS)
    for i in range(6):
        turns.append(f"[Post-Log #{i+1}] " + DISTRACTOR_BLOCK)
    return turns


def build_hybrid_context(svyaz: SVYAZ, vec_db: VectorMemoryIndex, fact_turns: dict[tuple[str, str], int], question: str) -> tuple[str, str]:
    res = svyaz.ask(question)
    hits = [h for h in vec_db.search(question, top_k=3) if h.score >= 0.45]
    hits_sorted = sorted(hits, key=lambda h: h.turn_id)

    blocks = []
    mode = "miss"
    if res.status == "read" and res.fact is not None:
        fturn = fact_turns.get((res.fact.entity.casefold(), res.fact.relation.casefold()), 0)
        blocks.append(f"[FACTSTORE | turn_{fturn}] {res.fact.entity} | {res.fact.relation} = {res.fact.value}")
        # Also attach any vector hits that are newer than fturn so rewrites in informal text never get shadowed
        newer_hits = [h for h in hits_sorted if h.turn_id > fturn]
        if newer_hits:
            blocks.append("[NEWER VECTOR MEMORY]")
            for h in newer_hits:
                blocks.append(f"- [turn_{h.turn_id}] {h.text}")
        mode = "hybrid_fact+vec" if newer_hits else "exact_fact"
    elif hits_sorted:
        blocks.append("[VECTOR MEMORY (chronological)]")
        for h in hits_sorted:
            blocks.append(f"- [turn_{h.turn_id}] {h.text}")
        mode = "vector"
    else:
        blocks.append("[NO VERIFIED RECORD IN MEMORY]")
    return "\n".join(blocks), mode


def main():
    turns = build_turns()
    full_history = "\n".join(turns)

    sys_base = (
        "Answer the question concisely using ONLY the provided session log. "
        "If multiple updates exist, use the LATEST value. "
        "If the information is not in the log, reply exactly: UNKNOWN."
    )
    sys_svyaz = (
        "Answer the question concisely using ONLY the memory records below. "
        "If multiple turns appear, the HIGHER turn_N is ALWAYS the latest update. "
        "If it says [NO VERIFIED RECORD IN MEMORY] or the entity is absent, reply exactly: UNKNOWN."
    )

    print("=== MODE A: Baseline Qwen3-8B (15 questions) ===")
    reset_models()
    rows_a = []
    for item in QUESTIONS_15:
        res = call_qwen(sys_base, f"Session log:\n{full_history}\n\nQuestion: {item['q']}")
        ok = check_answer(res["answer"], item["expected"], item["stale"])
        rows_a.append({**item, **res, "correct": ok})
        print(f"  [A] {item['id']}: ok={ok} | tok={res['prompt_tokens']} | {res['wall_ms']} ms | {res['answer']!r}")

    print("\n=== MODE B3: Qwen3-8B + SVYAZ Hybrid (Vector DB + FactStore, 15 questions) ===")
    reset_models()
    rows_b = []
    svyaz = SVYAZ(path=":memory:", router=False)
    vec_db = VectorMemoryIndex()
    fact_turns: dict[tuple[str, str], int] = {}

    t_ing0 = time.perf_counter()
    vec_items = []
    for idx, t in enumerate(turns, 1):
        r = svyaz.process(t, mode="controlled", trusted=True, allow_update=True)
        if r.status == "written" and r.fact is not None:
            fact_turns[(r.fact.entity.casefold(), r.fact.relation.casefold())] = idx
        vec_items.append((idx, f"turn_{idx}", t))
    vec_db.add_many(vec_items)
    ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 2)

    for item in QUESTIONS_15:
        t_r = time.perf_counter()
        ctx_text, mode = build_hybrid_context(svyaz, vec_db, fact_turns, item["q"])
        ret_ms = round((time.perf_counter() - t_r) * 1000.0, 2)
        res = call_qwen(sys_svyaz, f"{ctx_text}\n\nQuestion: {item['q']}")
        ok = check_answer(res["answer"], item["expected"], item["stale"])
        rows_b.append({**item, **res, "svyaz_mode": mode, "svyaz_retrieve_ms": ret_ms, "correct": ok})
        print(f"  [B3] {item['id']}: ok={ok} ({mode}) | tok={res['prompt_tokens']} | {res['wall_ms']} ms (ret {ret_ms} ms) | {res['answer']!r}")

    svyaz.close()
    vec_db.close()

    acc_a = sum(r["correct"] for r in rows_a)
    acc_b = sum(r["correct"] for r in rows_b)
    tok_a = round(sum(r["prompt_tokens"] for r in rows_a) / len(rows_a), 1)
    tok_b = round(sum(r["prompt_tokens"] for r in rows_b) / len(rows_b), 1)
    ms_a = round(sum(r["wall_ms"] for r in rows_a) / len(rows_a), 1)
    ms_b = round(sum(r["wall_ms"] for r in rows_b) / len(rows_b), 1)

    summary = {
        "questions": 15,
        "mode_a_baseline": {"correct": acc_a, "avg_prompt_tokens": tok_a, "cold_q1_ms": rows_a[0]["wall_ms"], "avg_wall_ms": ms_a},
        "mode_b3_vector_hybrid": {"correct": acc_b, "avg_prompt_tokens": tok_b, "cold_q1_ms": rows_b[0]["wall_ms"], "avg_wall_ms": ms_b, "ingest_ms": ingest_ms},
        "token_reduction_factor": round(tok_a / max(tok_b, 1), 2),
        "details_a": rows_a,
        "details_b": rows_b,
    }
    (Path(__file__).parent / "results_15q_vector.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (15Q VECTOR HYBRID) ===")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("details_")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
