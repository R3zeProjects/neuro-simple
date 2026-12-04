"""Test multi-million-character query (~2.5M chars / ~625K tokens) with Qwen3-8B + NexusMemory."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.nexus_simplification import NexusMemory
from ab_15q_vector_benchmark import INITIAL_TURNS, UPDATE_TURNS, call_qwen


def main():
    # Populate SVYAZ memory with session facts + updates
    with NexusMemory(embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
        mem.ingest_many(INITIAL_TURNS + UPDATE_TURNS)

        # Build a ~2.5 MILLION character query (~625K tokens!) with 2 hidden needles at 1.2M and 2.1M chars
        filler = "STREAM_TELEMETRY_OK node=relay-4 crc=0xA1F2 jitter_ms=0.12 temp_c=38.4 status=nominal.\n"
        part1 = filler * 14000   # ~1.22M chars
        needle1 = "\n[CRITICAL_EVENT_1] Subsystem Photon-9 reported error_code=E774 at sector 7.\n"
        part2 = filler * 11000   # ~0.96M chars
        needle2 = "\n[CRITICAL_EVENT_2] Backup generator Reactor-B output stabilized at 420 kW.\n"
        part3 = filler * 4000    # ~0.35M chars
        question = (
            "\nQuestion: What is the current frequency of Sensor Zorb from memory, "
            "what error_code did Subsystem Photon-9 report, and what is Reactor-B output?"
        )
        giant_2_5m = part1 + needle1 + part2 + needle2 + part3 + question
        print(f"Giant query size: {len(giant_2_5m):,} chars (~{len(giant_2_5m)//4:,} est tokens)")

        llm_tokens = {"prompt": 0}
        def tracked_llm(sys_p: str, usr_p: str) -> str:
            import json as _json, urllib.request as _req
            payload = {
                "model": "qwen3-8b",
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p + "\n/no_think"}],
                "temperature": 0.0,
                "max_tokens": 192,
            }
            req = _req.Request("http://127.0.0.1:1234/v1/chat/completions", data=_json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            with _req.urlopen(req, timeout=120) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
            llm_tokens["prompt"] += data.get("usage", {}).get("prompt_tokens", 0)
            txt = data["choices"][0]["message"]["content"].strip()
            return txt.split("</think>", 1)[-1].strip() if "</think>" in txt else txt

        t0 = time.perf_counter()
        out = mem.process_giant_query(giant_2_5m, tracked_llm)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ans = out["answer"]
        report = {
            "query_chars": len(giant_2_5m),
            "est_query_tokens": len(giant_2_5m) // 4,
            "strategy": out["strategy"],
            "total_chunks": out["total_chunks"],
            "selected_chunks": out["selected_chunks"],
            "llm_prompt_tokens_used": llm_tokens["prompt"],
            "compression_factor": round((len(giant_2_5m) // 4) / max(llm_tokens["prompt"], 1), 1),
            "wall_ms": wall_ms,
            "has_91mhz": "91" in ans,
            "has_e774": "e774" in ans.lower(),
            "has_420kw": "420" in ans,
            "answer": ans,
        }
        (Path(__file__).parent / "results_2_5m_query.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
