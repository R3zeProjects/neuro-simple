"""Codex CLI (gpt-6-luna) >50K tokens (~230K chars) test: Clean prompt vs MCP nexus_simplification."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nexus_simplification import NexusMemory

CODEX = r"C:\Users\r3ze\AppData\Local\OpenAI\Codex\bin\05cc0fd428644ef6\codex.exe"
BENCH_DB = Path.home() / ".nexus_memory_codex_50k"


def build_50k_turns() -> list[str]:
    turns = [
        "Sensor Zorb transmits at 73 MHz.",
        "The access code of Unit-C9 is A1B2.",
        "Reactor Alpha is currently in standby mode.",
    ]
    filler = (
        "Telemetry log: Packet routing nominal across sector 4; auxiliary buffer utilization 41.2%; "
        "periodic heartbeat acknowledged by relay node 12; checksum verification passed without retry; "
        "background thermal drift within +/-0.4C tolerance; diagnostic queue empty. "
    )
    for i in range(880):
        turns.append(f"[Log #{i+1}] " + filler)
    turns.extend([
        "Sensor Zorb was retuned to 91 MHz.",
        "The access code of Unit-C9 is Z8Q2.",
        "Reactor Alpha switched to active.",
    ])
    for i in range(20):
        turns.append(f"[Post-Log #{i+1}] " + filler)
    return turns


def run_codex(prompt: str, use_mcp: bool) -> dict:
    cmd = [
        CODEX, "exec",
        "-m", "gpt-6-luna",
        "--ephemeral",
        "--json",
        "--skip-git-repo-check",
        "-s", "read-only",
        "-C", str(ROOT),
    ]
    if use_mcp:
        mcp_toml = (
            '{command="python",'
            'args=["-m","nexus_simplification.mcp_server","--save-dir","' + str(BENCH_DB).replace("\\", "/") + '","--embed-provider","openai_http","--embed-model","text-embedding-nomic-embed-text-v1.5"],'
            'env={PYTHONPATH="' + str(ROOT).replace("\\", "/") + '"}}'
        )
        cmd.extend(["--dangerously-bypass-approvals-and-sandbox", "-c", f"mcp_servers.nexus_simplification={mcp_toml}"])

    t0 = time.perf_counter()
    p = subprocess.run(cmd, input=prompt, text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=240)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    usage = {}
    last_msg = ""
    tool_calls = []
    errors = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type", "")
        if etype == "turn.completed":
            usage = ev.get("usage", {})
        elif etype == "item.completed":
            item = ev.get("item", {})
            if item.get("type") == "agent_message":
                last_msg = item.get("text", "")
            elif item.get("type") == "mcp_tool_call":
                tool_calls.append(item.get("tool"))
        elif etype == "error":
            errors.append(ev.get("message"))

    return {
        "exit_code": p.returncode,
        "wall_ms": wall_ms,
        "usage": usage,
        "tool_calls": tool_calls,
        "answer": last_msg,
        "errors": errors,
    }


def main():
    if BENCH_DB.exists():
        shutil.rmtree(BENCH_DB)
    turns = build_50k_turns()
    full_history = "\n".join(turns)
    print(f"Prepared >50K session: {len(turns)} turns, {len(full_history):,} chars (~{len(full_history)//4:,} est tokens)")

    t_ing0 = time.perf_counter()
    with NexusMemory(save_dir=BENCH_DB, embed_provider="openai_http", embed_model="text-embedding-nomic-embed-text-v1.5") as mem:
        mem.ingest_many(turns)
    ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 1)
    print(f"Indexed {len(turns)} turns into NexusMemory in {ingest_ms} ms")

    question = (
        "Answer concisely using ONLY the session data: "
        "1) What is the latest frequency of Sensor Zorb? "
        "2) What is the latest access code of Unit-C9? "
        "3) What is the latest status of Reactor Alpha?"
    )

    print("\n=== RUN A: Codex CLI (gpt-6-luna) CLEAN (>50K tokens in prompt) ===")
    res_a = run_codex(f"Session log:\n{full_history}\n\n{question}", use_mcp=False)
    print("Usage A:", res_a["usage"], "| wall_ms:", res_a["wall_ms"], "| exit:", res_a["exit_code"])
    print("Answer A:", repr(res_a["answer"]))

    print("\n=== RUN B: Codex CLI (gpt-6-luna) + MCP nexus_simplification ===")
    mcp_prompt = (
        "Call `nexus_query` ONCE with question='Sensor Zorb frequency, Unit-C9 access code, Reactor Alpha status' "
        "and answer concisely:\n"
        "1) What is the latest frequency of Sensor Zorb?\n"
        "2) What is the latest access code of Unit-C9?\n"
        "3) What is the latest status of Reactor Alpha?"
    )
    res_b = run_codex(mcp_prompt, use_mcp=True)
    print("Usage B:", res_b["usage"], "| tools:", res_b["tool_calls"], "| wall_ms:", res_b["wall_ms"], "| exit:", res_b["exit_code"])
    print("Answer B:", repr(res_b["answer"]))

    out = {"session_chars": len(full_history), "ingest_ms": ingest_ms, "clean_gpt6_luna": res_a, "mcp_gpt6_luna": res_b}
    (Path(__file__).parent / "results_codex_50k.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
