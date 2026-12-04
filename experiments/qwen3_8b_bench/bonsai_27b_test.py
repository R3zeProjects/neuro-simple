"""Isolated A/B benchmark on Ternary Bonsai 2 27B (PQ2_0) using its custom llama-server.exe:
Mode A: Default Bonsai 27B (-c 8192) with full session log
Mode B: Bonsai 27B (-c 2048) + nexus_simple + Nomic Embed
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nexus_simple import NexusMemory
from ab_15q_vector_benchmark import QUESTIONS_15, build_turns, check_answer

BONSAI_DIR = Path(r"C:\Users\r3ze\.lmstudio\models\OS-Software\Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF")
LLAMA_SERVER = BONSAI_DIR / "llama" / "llama-server.exe"
BONSAI_GGUF = BONSAI_DIR / "Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0.gguf"
BONSAI_URL = "http://127.0.0.1:8091/v1/chat/completions"
LMS = r"C:\Users\r3ze\.lmstudio\bin\lms.exe"
EMBED_ID = "text-embedding-nomic-embed-text-v1.5"


def get_vram_mb() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        encoding="utf-8",
    )
    return int(out.strip().splitlines()[0])


import os

def start_bonsai_server(ctx_size: int) -> subprocess.Popen:
    env = os.environ.copy()
    cuda_lib = r"C:\Users\r3ze\.venvs\svyaz_cuda\Lib\site-packages\torch\lib"
    env["PATH"] = cuda_lib + os.pathsep + str(LLAMA_SERVER.parent) + os.pathsep + env.get("PATH", "")
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(BONSAI_GGUF),
        "--host", "127.0.0.1",
        "--port", "8091",
        "-ngl", "99",
        "-c", str(ctx_size),
    ]
    proc = subprocess.Popen(cmd, cwd=str(LLAMA_SERVER.parent), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(90):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.terminate()
    raise RuntimeError("Bonsai llama-server failed to become healthy")


def call_bonsai(system_prompt: str, user_prompt: str) -> dict:
    payload = {
        "model": "bonsai-27b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        BONSAI_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    text = data["choices"][0]["message"]["content"].strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    usage = data.get("usage", {})
    return {"answer": text, "prompt_tokens": usage.get("prompt_tokens", 0), "wall_ms": wall_ms}


def main():
    questions = QUESTIONS_15[:10]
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

    # --- MODE A: Default Bonsai 27B (-c 8192) ---
    print("=== MODE A: Default Bonsai 27B (-c 8192) ===")
    subprocess.run([LMS, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc_a = start_bonsai_server(8192)
    try:
        vram_a = get_vram_mb()
        rows_a = []
        for item in questions:
            res = call_bonsai(sys_base, f"Session log:\n{full_history}\n\nQuestion: {item['q']}")
            ok = check_answer(res["answer"], item["expected"], item["stale"])
            rows_a.append({**item, **res, "correct": ok})
            print(f"  [A] {item['id']}: ok={ok} | tok={res['prompt_tokens']} | {res['wall_ms']} ms | {res['answer']!r}")
    finally:
        proc_a.terminate()
        proc_a.wait(timeout=15)

    # --- MODE B: Bonsai 27B (-c 2048) + nexus_simple + Nomic ---
    print("\n=== MODE B: Bonsai 27B (-c 2048) + nexus_simple ===")
    subprocess.run([LMS, "load", EMBED_ID, "--gpu", "max", "-y"], check=True)
    proc_b = start_bonsai_server(2048)
    try:
        vram_b = get_vram_mb()
        rows_b = []
        with NexusMemory(embed_model=EMBED_ID) as mem:
            t_ing0 = time.perf_counter()
            mem.ingest_many(turns)
            ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 2)

            for item in questions:
                tr0 = time.perf_counter()
                ctx = mem.ask_context(item["q"])
                ret_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
                res = call_bonsai(sys_nexus, f"{ctx.prompt_context}\n\nQuestion: {item['q']}")
                ok = check_answer(res["answer"], item["expected"], item["stale"])
                rows_b.append({**item, **res, "mode": ctx.mode, "ret_ms": ret_ms, "correct": ok})
                print(f"  [B] {item['id']}: ok={ok} ({ctx.mode}) | tok={res['prompt_tokens']} | {res['wall_ms']} ms | {res['answer']!r}")
    finally:
        proc_b.terminate()
        proc_b.wait(timeout=15)

    summary = {
        "model": "Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0",
        "questions": len(questions),
        "default_bonsai_8k": {
            "accuracy": f"{sum(r['correct'] for r in rows_a)}/{len(rows_a)}",
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows_a),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows_a) / len(rows_a), 1),
            "vram_used_mb": vram_a,
            "cold_q1_ms": rows_a[0]["wall_ms"],
            "avg_wall_ms": round(sum(r["wall_ms"] for r in rows_a) / len(rows_a), 1),
        },
        "nexus_bonsai_2k": {
            "accuracy": f"{sum(r['correct'] for r in rows_b)}/{len(rows_b)}",
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows_b),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows_b) / len(rows_b), 1),
            "vram_used_mb": vram_b,
            "ingest_ms": ingest_ms,
            "avg_retrieve_ms": round(sum(r["ret_ms"] for r in rows_b) / len(rows_b), 2),
            "cold_q1_ms": rows_b[0]["wall_ms"],
            "avg_wall_ms": round(sum(r["wall_ms"] for r in rows_b) / len(rows_b), 1),
        },
    }
    (Path(__file__).parent / "results_bonsai_27b.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== BONSAI 27B SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
