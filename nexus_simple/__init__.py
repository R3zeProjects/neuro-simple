"""nexus_simple: Local-LLM-first O(1)-VRAM dynamic memory, hybrid retrieval & Map-Reduce library."""
from .memory import NexusMemory, chunk_text
from .engine import NexusEngine
from .acsoe import ACSOEClient
from .controller import ControllerContext, SVYAZContextController, SVYAZControllerConfig
from .local_llm import LOCAL_LLM_PRESETS, LocalLLMClient, LocalLLMConfig, LocalLLMReply
from .vector_store import (
    EmbedderConfig,
    VectorDBConfig,
    VectorHit,
    VectorMemoryIndex,
    create_embedder,
)
from .store import FactStore, Fact, CapacityError, ConflictError
from .session import Session, Result
from .evidence import EvidenceIndex
from .weight_compression import WeightOptClient, compress_weights, restore_weights, inspect_weights
from .system import SVYAZ

__version__ = "0.0.1-alpha"

__all__ = [
    "NexusMemory",
    "NexusEngine",
    "ACSOEClient",
    "WeightOptClient",
    "compress_weights",
    "restore_weights",
    "inspect_weights",
    "chunk_text",
    "LocalLLMClient",
    "LocalLLMConfig",
    "LocalLLMReply",
    "LOCAL_LLM_PRESETS",
    "SVYAZContextController",
    "SVYAZControllerConfig",
    "ControllerContext",
    "VectorMemoryIndex",
    "VectorDBConfig",
    "EmbedderConfig",
    "VectorHit",
    "create_embedder",
    "FactStore",
    "Fact",
    "CapacityError",
    "ConflictError",
    "Session",
    "Result",
    "EvidenceIndex",
    "SVYAZ",
]
