"""One facade for Nexus memory, BPCN context control, and model runtimes."""
from __future__ import annotations

from pathlib import Path

from .memory import NexusMemory
from .weight_compression import WeightOptClient


class NexusEngine:
    """Coordinate persistent Nexus memory with local HTTP or WeightOpt generation."""

    def __init__(self, *, weightopt_archive=None, weightopt_mode="packed", **memory_options):
        self.memory = NexusMemory(**memory_options)
        self.weightopt = (
            WeightOptClient(weightopt_archive, mode=weightopt_mode)
            if weightopt_archive is not None else None
        )

    def ask(self, question, *, model="local", max_new_bytes=None):
        if model == "weightopt":
            if self.weightopt is None:
                raise RuntimeError("configure weightopt_archive to use the WeightOpt runtime")
            return self.memory.ask_weightopt(
                question, self.weightopt, max_new_bytes=max_new_bytes
            )
        if model == "local":
            return self.memory.ask(question)
        raise ValueError("model must be 'local' or 'weightopt'")

    def chat(self, message, *, model="local", max_new_bytes=None, **options):
        if model == "local":
            return self.memory.chat(message, **options)
        result = self.ask(message, model=model, max_new_bytes=max_new_bytes)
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
