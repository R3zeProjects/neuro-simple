"""Real A/B test on the 34.9K-token story with Ternary-Bonsai-2-27B (-c 2048):
Mode A: nexus_simple (use_bpcn=False)
Mode B: nexus_simple + BPCN-guided context compression (use_bpcn=True)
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
from experiments.qwen3_8b_bench.bonsai_32k_story_test import build_32k_story

LLAMA_EXE = Path(r"C:\Users\r3ze\.lmstudio\models\OS-Software\Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF\llama\llama-server.exe")
MODEL_GGUF = Path(r"C:\Users\r3ze\.lmstudio\models\OS-Software\Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF\Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0.gguf")
CUDA_BIN = r"C:\Users\r3ze\.venvs\svyaz_cuda\Lib\site-packages\torch\lib"
PORT = 8093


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


def run_mode(story: str, qa: list[tuple[str, str, str]], *, use_bpcn: bool) -> dict:
    label = "WITH_BPCN" if use_bpcn else "NO_BPCN"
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
        use_bpcn=use_bpcn,
    ) as mem:
        t_ing = time.perf_counter()
        ing = mem.ingest_document("helios9_story", story)
        ingest_ms = (time.perf_counter() - t_ing) * 1000.0

        rows = []
        for qid, question, expected in qa:
            res = mem.ask(question)
            ok = expected.casefold() in res["answer"].casefold()
            rows.append({"id": qid, "ok": ok, **res})
            print(f"[{label}] {qid}: ok={ok} | tok={res['prompt_tokens']} | ret={res['retrieve_ms']} ms | wall={res['wall_ms']} ms | ans={res['answer']!r}")

        return {
            "use_bpcn": use_bpcn,
            "chunks": ing["chunks"],
            "ingest_ms": round(ingest_ms, 2),
            "accuracy": f"{sum(1 for r in rows if r['ok'])}/{len(rows)}",
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
            "avg_retrieve_ms": round(sum(r["retrieve_ms"] for r in rows) / len(rows), 2),
            "avg_wall_ms": round(sum(r["wall_ms"] for r in rows) / len(rows), 1),
            "bpcn": mem.bpcn_status(),
            "rows": rows,
        }


def main():
    story, qa = build_32k_story()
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
        mode_a = run_mode(story, qa, use_bpcn=False)
        mode_b = run_mode(story, qa, use_bpcn=True)
        summary = {
            "story_chars": len(story),
            "no_bpcn": {k: v for k, v in mode_a.items() if k != "rows"},
            "with_bpcn": {k: v for k, v in mode_b.items() if k != "rows"},
            "token_diff": mode_a["total_prompt_tokens"] - mode_b["total_prompt_tokens"],
            "token_reduction_pct": round(
                (1.0 - mode_b["total_prompt_tokens"] / max(1, mode_a["total_prompt_tokens"])) * 100.0, 2
            ),
        }
        out_path = Path(__file__).with_name("results_bpcn_compression_ab.json")
        out_path.write_text(json.dumps({"summary": summary, "mode_a": mode_a, "mode_b": mode_b}, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== BPCN COMPRESSION A/B SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
