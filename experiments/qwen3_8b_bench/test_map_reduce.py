"""Live test of Recursive Tree Map-Reduce in NexusMemory with Qwen3-8B."""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "svyaz_v04"))

from svyaz4.nexus_simplification import NexusMemory


def qwen_call(sys_p: str, usr_p: str) -> str:
    payload = {
        "model": "qwen3-8b",
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p + "\n/no_think"}],
        "temperature": 0.0,
        "max_tokens": 220,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:1234/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    txt = d["choices"][0]["message"]["content"].strip()
    return txt.split("</think>", 1)[-1].strip() if "</think>" in txt else txt


def main():
    filler = "Routine telemetry check passed: voltage nominal, bus stable, checksum valid. " * 90  # ~6,750 chars
    doc = (
        "Section 1: " + filler + " [EVENT A] Turbine-1 RPM reached 3600.\n"
        + "Section 2: " + filler + " [EVENT B] Coolant valve V4 switched to bypass.\n"
        + "Section 3: " + filler + " [EVENT C] Node-88 packet loss spiked to 4.5%.\n"
        + "Section 4: " + filler + " [EVENT D] Backup battery Bank-2 charged to 98%.\n"
        + "Global task: List all 4 events (A, B, C, D) and also state Sensor Zorb frequency from memory."
    )
    with NexusMemory(embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
        mem.ingest_many(["Sensor Zorb broadcasts at 73 MHz.", "Sensor Zorb was retuned to 91 MHz."])
        t0 = time.perf_counter()
        res = mem.process_giant_query(
            doc,
            qwen_call,
            task_instruction="Synthesize all events across every section and include Sensor Zorb frequency from memory.",
            max_prompt_chars=5500,
            mode="map_reduce",
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        print(f"Chars: {len(doc):,} | Strategy: {res['strategy']} | Chunks: {res['chunks']} | Reduce levels: {res['reduce_levels']} | Time: {ms} ms")
        print("Answer:\n", res["answer"])


if __name__ == "__main__":
    main()
