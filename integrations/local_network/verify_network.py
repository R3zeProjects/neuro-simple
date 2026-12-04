"""Isolated end-to-end smoke check: Bonsai proxy, Nexus retrieval, and Hermes MCP tools."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = Path(os.environ["LOCALAPPDATA"])
MODEL = "bonsai-27b"
PHRASE = "HERON-681"
PORT = "8093"


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Gateway returned HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}") from error


def stream_text(url: str, payload: dict[str, Any]) -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                continue
            event = json.loads(data)
            for choice in event.get("choices", []):
                text = (choice.get("delta") or {}).get("content")
                if isinstance(text, str):
                    parts.append(text)
    return "".join(parts).strip()


def mcp_check(env: dict[str, str]) -> None:
    proc = subprocess.Popen(
        [sys.executable, str(HERE / "memory_mcp.py")],
        cwd=str(HERE), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
    )
    try:
        assert proc.stdin and proc.stdout
        def exchange(value: dict[str, Any]) -> dict[str, Any]:
            proc.stdin.write(json.dumps(value) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Hermes MCP process closed stdout unexpectedly")
            return json.loads(line)

        initialized = exchange({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "verify", "version": "1"}
        }})
        assert initialized.get("result", {}).get("serverInfo", {}).get("name") == "nexus-shared-memory"
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()
        listed = exchange({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {tool["name"] for tool in listed.get("result", {}).get("tools", [])}
        assert {"query_memory", "remember", "memory_status"}.issubset(names), names
        found = exchange({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "query_memory", "arguments": {"question": "What was the test network phrase?"}
        }})
        result_text = " ".join(block.get("text", "") for block in found.get("result", {}).get("content", []))
        if PHRASE not in result_text:
            raise AssertionError(f"Hermes MCP did not retrieve the shared test fact: {result_text[:500]}")
        print("Hermes MCP: initialize, tools/list, and shared-memory query passed")
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=20)


def main() -> None:
    state = LOCAL / "NexusNetwork"
    state.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verify_", dir=state) as scratch:
        env = os.environ.copy()
        env.update({
            "NEXUS_DATA_DIR": scratch,
            "NEXUS_EMBED_URL": "http://127.0.0.1:1234/v1/embeddings",
            "NEXUS_EMBED_MODEL": "text-embedding-nomic-embed-text-v1.5",
            "BONSAI_BACKEND": "http://127.0.0.1:8091",
            "BONSAI_MODEL_ID": MODEL,
            "NEXUS_GATEWAY_PORT": PORT,
        })
        os.environ.update(env)
        sys.path.insert(0, str(HERE))
        import gateway

        server = gateway.HTTPServer(("127.0.0.1", int(PORT)), gateway.Handler)
        failures: list[BaseException] = []

        def exercise() -> None:
            base = f"http://127.0.0.1:{PORT}"
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    try:
                        with urllib.request.urlopen(base + "/health", timeout=3) as response:
                            health = json.loads(response.read().decode("utf-8"))
                        if health.get("status") == "ok":
                            break
                    except Exception:
                        time.sleep(0.25)
                else:
                    raise TimeoutError("Isolated Nexus gateway failed health check")
                model_list = urllib.request.urlopen(base + "/v1/models", timeout=5)
                assert json.loads(model_list.read().decode("utf-8"))["data"][0]["id"] == MODEL

                first = post_json(base + "/v1/chat/completions", {
                    "model": MODEL, "stream": False, "temperature": 0,
                    "max_tokens": 96,
                    "messages": [{"role": "user", "content": f"Remember this temporary test code: {PHRASE}. Reply briefly."}],
                })
                answer = ((first.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                if not answer:
                    raise AssertionError(f"Bonsai returned an empty answer: {first}")
                print(f"Bonsai non-streaming response passed ({len(answer)} chars)")

                answer2 = stream_text(base + "/v1/chat/completions", {
                    "model": MODEL, "stream": True, "temperature": 0,
                    "max_tokens": 96,
                    "messages": [{"role": "user", "content": "What exact temporary test code did I ask you to remember? Reply with the code only."}],
                })
                if PHRASE not in answer2:
                    raise AssertionError(f"Nexus retrieval/Bonsai answer missed {PHRASE}: {answer2!r}")
                print(f"Nexus retrieval + Bonsai streaming recall passed: {answer2!r}")
            except BaseException as error:
                failures.append(error)
            finally:
                server.shutdown()

        worker = threading.Thread(target=exercise, daemon=True)
        worker.start()
        server.serve_forever()
        worker.join(timeout=10)
        server.server_close()
        gateway.memory.close()
        if failures:
            raise failures[0]
        mcp_check(env)
    print("Temporary verification database removed; the production memory was not modified.")


if __name__ == "__main__":
    main()
