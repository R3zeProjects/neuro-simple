"""One facade for Nexus memory, BPCN context control, and model runtimes."""
from __future__ import annotations

from pathlib import Path

from .memory import NexusMemory
from .weight_compression import WeightOptClient
from .acsoe import ACSOEClient


class NexusEngine:
    """Coordinate persistent Nexus memory with local HTTP or WeightOpt generation."""

    def __init__(self, *, weightopt_archive=None, weightopt_mode="packed",
                 acsoe_model_path=None, acsoe_work_dir=None, acsoe_executable=None,
                 acsoe_retain_latest=False,
                 **memory_options):
        if (acsoe_model_path is None) != (acsoe_work_dir is None):
            raise ValueError("acsoe_model_path and acsoe_work_dir must be provided together")
        self.memory = NexusMemory(**memory_options)
        self.acsoe = (
            ACSOEClient(acsoe_model_path, work_dir=acsoe_work_dir, executable=acsoe_executable,
                        retain_latest=acsoe_retain_latest)
            if acsoe_model_path is not None and acsoe_work_dir is not None else None
        )
        self.weightopt = (
            WeightOptClient(weightopt_archive, mode=weightopt_mode)
            if weightopt_archive is not None else None
        )

    def ask(self, question, *, model="local", max_new_bytes=None, max_new_tokens=64):
        if model == "weightopt":
            if self.weightopt is None:
                raise RuntimeError("configure weightopt_archive to use the WeightOpt runtime")
            return self.memory.ask_weightopt(
                question, self.weightopt, max_new_bytes=max_new_bytes
            )
        if model == "acsoe":
            if self.acsoe is None:
                raise RuntimeError("configure acsoe_model_path and acsoe_work_dir to use ACSOE")
            retrieved = self.memory.ask_context_dynamic(question)["context"]
            prompt = f"[NEXUS MEMORY]\n{retrieved.prompt_context}\n\n[QUESTION]\n{question}"
            result = self.acsoe.generate(prompt, max_new_tokens=max_new_tokens)
            return {"answer": result["text"], "runtime": "acsoe",
                    "memory_mode": retrieved.mode, **result}
        if model == "local":
            return self.memory.ask(question)
        raise ValueError("model must be 'local', 'weightopt' or 'acsoe'")

    def chat(self, message, *, model="local", max_new_bytes=None,
             max_new_tokens=64, **options):
        if model == "local":
            return self.memory.chat(message, **options)
        result = self.ask(message, model=model, max_new_bytes=max_new_bytes,
                          max_new_tokens=max_new_tokens)
        self.memory.ingest(message)
        if result.get("answer") and result["answer"] != "UNKNOWN":
            self.memory.ingest(result["answer"])
        return result

    def close(self):
        self.memory.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    @staticmethod
    def compress_core(output_path, *, seed=11, bits=8):
        from .bpcn.compressed import compress_core
        return compress_core(Path(output_path), seed=seed, bits=bits)
