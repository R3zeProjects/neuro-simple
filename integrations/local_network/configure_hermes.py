"""Idempotently point the active Hermes profile at local_bonsai and Nexus MCP."""
from __future__ import annotations

import datetime as dt
import os
import re
import tempfile
from pathlib import Path

PROFILE = Path(os.environ["LOCALAPPDATA"]) / "hermes" / "profiles" / "kaprp"
CONFIG = PROFILE / "config.yaml"
REPO = Path(__file__).resolve().parents[2]
INTEGRATION = REPO / "integrations" / "local_network"
PYTHON = Path.home() / ".venvs" / "svyaz_cuda" / "Scripts" / "python.exe"
DATA_DIR = Path(os.environ["LOCALAPPDATA"]) / "NexusNetwork"


def block(text: str, key: str) -> tuple[str, int, int]:
    match = re.search(rf"(?m)^{re.escape(key)}:\s*(?:\r?\n|$)", text)
    if not match:
        raise RuntimeError(f"Expected top-level {key}: block in {CONFIG}")
    end_match = re.search(r"(?m)^[^ \t#][^\r\n]*:\s*(?:\r?\n|$)", text[match.end():])
    end = match.end() + end_match.start() if end_match else len(text)
    return text[match.start():end], match.start(), end


def apply(text: str, newline: str) -> str:
    _, start, end = block(text, "model")
    replacement = newline.join([
        "model:",
        "  default: bonsai-27b",
        "  api_mode: chat_completions",
        "  provider: custom:local_bonsai",
        "  base_url: http://127.0.0.1:8092/v1",
        "  context_length: 65536",
        "  supports_vision: false",
        "  supports_reasoning: false",
        "",
    ])
    text = text[:start] + replacement + text[end:]

    if "  local_bonsai:" not in text:
        provider, pstart, pend = block(text, "providers")
        provider_text = newline.join([
            "  local_bonsai:",
            "    name: Local Bonsai",
            "    api: http://127.0.0.1:8092/v1",
            "    transport: chat_completions",
            "    default_model: bonsai-27b",
            "    models:",
            "      bonsai-27b:",
            "        context_length: 65536",
            "        supports_vision: false",
            "        supports_reasoning: false",
            "",
        ])
        text = text[:pend] + provider_text + text[pend:]
    else:
        text = text.replace("        context_length: 8192", "        context_length: 65536", 1)

    mcp_entry = newline.join([
        "  nexus_memory:",
        f"    command: '{PYTHON}'",
        f"    args: ['{INTEGRATION / 'memory_mcp.py'}']",
        f"    cwd: '{INTEGRATION}'",
        "    env:",
        f"      NEXUS_DATA_DIR: '{DATA_DIR}'",
        "      NEXUS_EMBED_URL: 'http://127.0.0.1:1234/v1/embeddings'",
        "      NEXUS_EMBED_MODEL: text-embedding-nomic-embed-text-v1.5",
        "      BONSAI_BACKEND: 'http://127.0.0.1:8091'",
        "      BONSAI_MODEL_ID: bonsai-27b",
        "    timeout: 120",
        "",
    ])
    try:
        mcp, mstart, mend = block(text, "mcp_servers")
        if "  nexus_memory:" not in mcp:
            insert_at = mstart + len("mcp_servers:")
            if text[insert_at:insert_at + 2] == "\r\n":
                insert_at += 2
            elif text[insert_at:insert_at + 1] == "\n":
                insert_at += 1
            text = text[:insert_at] + mcp_entry + text[insert_at:]
    except RuntimeError as error:
        if "Expected top-level mcp_servers" not in str(error):
            raise
        _, telemetry_start, _ = block(text, "telemetry")
        text = text[:telemetry_start] + newline.join(["mcp_servers:", mcp_entry]) + text[telemetry_start:]
    return text


def main() -> None:
    original = CONFIG.read_bytes()
    newline = "\r\n" if b"\r\n" in original else "\n"
    edited = apply(original.decode("utf-8"), newline).encode("utf-8")
    if edited == original:
        print("Hermes is already configured for local_bonsai and shared Nexus memory.")
        return
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = CONFIG.with_name(f"config.yaml.bak-local-bonsai-{stamp}")
    backup.write_bytes(original)
    with tempfile.NamedTemporaryFile(dir=CONFIG.parent, prefix=".local-bonsai-", delete=False) as handle:
        handle.write(edited)
        temp = Path(handle.name)
    try:
        os.replace(temp, CONFIG)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Hermes configured: provider=custom:local_bonsai, model=bonsai-27b, backup={backup.name}")


if __name__ == "__main__":
    main()
