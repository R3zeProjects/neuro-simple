"""Real end-to-end test of updated nexus_simple (LocalLLMClient + BPCN 512-neuron/10-bank + FactStore + VectorDB)
against Ternary-Bonsai-2-27B (llama-server -c 2048) and Nomic Embed (LM Studio :1234).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus_simple import NexusMemory

LLAMA_EXE = Path(r"C:\Users\r3ze\.lmstudio\models\OS-Software\Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF\llama\llama-server.exe")
MODEL_GGUF = Path(r"C:\Users\r3ze\.lmstudio\models\OS-Software\Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF\Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0.gguf")
CUDA_BIN = r"C:\Users\r3ze\.venvs\svyaz_cuda\Lib\site-packages\torch\lib"
PORT = 8092


def wait_server(url: str, timeout: float = 90.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError("llama-server did not start")


def get_vram_mb() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def main():
    env = os.environ.copy()
    env["PATH"] = f"{CUDA_BIN};{LLAMA_EXE.parent};{env.get('PATH', '')}"
    proc = subprocess.Popen(
        [
            str(LLAMA_EXE),
            "-m", str(MODEL_GGUF),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-c", "2048",
            "-ngl", "99",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_server(f"http://127.0.0.1:{PORT}/health")
        vram_mb = get_vram_mb()

        turns = [
            "Sensor Zorb transmits at 73 MHz.",
            "The access code of Unit-C9 is A1B2.",
            "Dr. Elena Vance is stationed at Sector 4.",
            "Noise log: routine coolant pressure check nominal at 08:00.",
            "Sensor Zorb was retuned to 91 MHz.",
            "The access code of Unit-C9 was changed to Z8Q2.",
            "Dr. Elena Vance moved her office to Sector 9.",
            "Noise log: exterior hull temperature stable at -170 C.",
        ]
        qa = [
            ("Q1_freq_updated", "At what frequency does Sensor Zorb transmit?", "91"),
            ("Q2_code_updated", "What is the access code of Unit-C9?", "Z8Q2"),
            ("Q3_office_updated", "Where is Dr. Elena Vance office located?", "Sector 9"),
            ("Q4_temp_noise", "What was the exterior hull temperature?", "-170"),
            ("Q5_missing_trap", "What is the captain's secret pet name?", "UNKNOWN"),
        ]

        t_init = time.perf_counter()
        with NexusMemory(
            local_backend="llama_server",
            llm_url=f"http://127.0.0.1:{PORT}/v1/chat/completions",
            llm_model="bonsai-27b",
            llm_ctx_tokens=2048,
            llm_max_tokens=128,
            disable_thinking=True,
            embed_provider="local_http",
            embed_model="text-embedding-nomic-embed-text-v1.5",
            embed_url="http://127.0.0.1:1234/v1/embeddings",
            use_bpcn=True,
        ) as mem:
            init_ms = (time.perf_counter() - t_init) * 1000.0
            t_ing = time.perf_counter()
            statuses = mem.ingest_many(turns)
            ingest_ms = (time.perf_counter() - t_ing) * 1000.0

            results = []
            for qid, question, expected in qa:
                res = mem.ask(question)
                ok = expected.casefold() in res["answer"].casefold()
                results.append({"id": qid, "ok": ok, **res})
                print(f"[{qid}] ok={ok} | mode={res['mode']} | tok={res['prompt_tokens']} | ret={res['retrieve_ms']} ms | wall={res['wall_ms']} ms | ans={res['answer']!r}")

            bpcn = mem.bpcn_status()
            summary = {
                "model": "Ternary-Bonsai-2-27B-PQ2_0 (-c 2048)",
                "vram_mb": vram_mb,
                "init_ms": round(init_ms, 2),
                "ingest_ms": round(ingest_ms, 2),
                "ingest_statuses": statuses,
                "accuracy": f"{sum(1 for r in results if r['ok'])}/{len(results)}",
                "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in results) / len(results), 1),
                "avg_retrieve_ms": round(sum(r["retrieve_ms"] for r in results) / len(results), 2),
                "avg_wall_ms": round(sum(r["wall_ms"] for r in results) / len(results), 1),
                "bpcn": bpcn,
                "results": results,
            }
            out_path = Path(__file__).with_name("results_nexus_bpcn_real.json")
            out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print("\n=== REAL TEST SUMMARY ===")
            print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2, ensure_ascii=False))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
