"""Zero-dependency local LLM client for llama.cpp (llama-server), LM Studio, Ollama, and vLLM."""
from __future__ import annotations
from dataclasses import dataclass
import json
import time
import urllib.request


LOCAL_LLM_PRESETS: dict[str, dict[str, str]] = {
    "llama_server": {
        "llm_url": "http://127.0.0.1:8080/v1/chat/completions",
        "embed_url": "http://127.0.0.1:8080/v1/embeddings",
    },
    "lmstudio": {
        "llm_url": "http://127.0.0.1:1234/v1/chat/completions",
        "embed_url": "http://127.0.0.1:1234/v1/embeddings",
    },
    "ollama": {
        "llm_url": "http://127.0.0.1:11434/v1/chat/completions",
        "embed_url": "http://127.0.0.1:11434/v1/embeddings",
    },
    "vllm": {
        "llm_url": "http://127.0.0.1:8000/v1/chat/completions",
        "embed_url": "http://127.0.0.1:8000/v1/embeddings",
    },
}


@dataclass(frozen=True, slots=True)
class LocalLLMConfig:
    """Configuration for a local OpenAI-compatible inference server."""

    endpoint_url: str = "http://127.0.0.1:1234/v1/chat/completions"
    model: str = "local-model"
    ctx_tokens: int = 4096
    max_tokens: int = 512
    temperature: float = 0.0
    timeout_s: float = 120.0
    disable_thinking: bool = True


@dataclass(frozen=True, slots=True)
class LocalLLMReply:
    """Structured response from a local LLM call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    wall_ms: float


class LocalLLMClient:
    """Minimal stdlib HTTP client for local LLM servers (llama-server, LM Studio, Ollama, vLLM)."""

    def __init__(self, cfg: LocalLLMConfig | None = None):
        self.cfg = cfg or LocalLLMConfig()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LocalLLMReply:
        payload: dict = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        if self.cfg.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        req = urllib.request.Request(
            self.cfg.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = (msg.get("content") or "").strip()
        usage = data.get("usage") or {}
        return LocalLLMReply(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            wall_ms=round(wall_ms, 2),
        )

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        return self.chat(system_prompt, user_prompt).text
