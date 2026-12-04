# Bonsai + Hermes shared Nexus network

This local-only integration puts one Nexus memory between Ternary Bonsai and Hermes:

```text
Hermes ── custom provider local_bonsai ─┐
                                       ├─ Nexus gateway :8092 ── Bonsai llama-server :8091
Direct OpenAI-compatible clients ──────┘          │
                                                  └─ shared SQLite memory + Nomic embeddings :1234
Hermes ── MCP stdio tools ─────────────────────────┘
```

`gateway.py` adds retrieved memory to each chat request and stores completed turns. `memory_mcp.py` exposes `query_memory`, `remember`, and `memory_status` to Hermes over stdio. Both processes use the same SQLite databases under `%LOCALAPPDATA%\NexusNetwork`; the actual chat and embedding endpoints bind to loopback only.

## Start

Run `launch.ps1` in PowerShell. It starts the LM Studio embeddings API, loads the already-installed Nomic model, starts Bonsai 2 27B with the PQ2_0 quantization at a 64K context window, and starts the shared Nexus gateway. Then run `configure_hermes.py` once to select `custom:local_bonsai` and register the Nexus MCP tools. Hermes automatically watches `config.yaml`; a new Hermes chat uses Bonsai. Existing chats retain their original model until switched or reopened.

## Endpoints

- Hermes and OpenAI-compatible clients: `http://127.0.0.1:8092/v1`
- Nexus health: `http://127.0.0.1:8092/health`
- Bonsai backend: `http://127.0.0.1:8091`
- Nomic embeddings: `http://127.0.0.1:1234/v1/embeddings`

Logs and shared databases are outside the source tree in `%LOCALAPPDATA%\NexusNetwork`.
