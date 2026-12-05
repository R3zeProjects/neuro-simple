"""nexus_simple: Local-LLM-first O(1)-VRAM dynamic memory, hybrid retrieval & Map-Reduce library."""
from .memory import NexusMemory, chunk_text
from .engine import NexusEngine
from .runtimes.acsoe import ACSOEClient
from .memory_core.controller import ControllerContext, SVYAZContextController, SVYAZControllerConfig
from .runtimes.local_llm import LOCAL_LLM_PRESETS, LocalLLMClient, LocalLLMConfig, LocalLLMReply
from .retrieval.vector_store import (
    EmbedderConfig,
    VectorDBConfig,
    VectorHit,
    VectorMemoryIndex,
    create_embedder,
)
from .memory_core.store import FactStore, Fact, CapacityError, ConflictError
from .memory_core.session import Session, Result
from .retrieval.evidence import EvidenceIndex
from .runtimes.weight_compression import WeightOptClient, compress_weights, restore_weights, inspect_weights
from .memory_core.system import SVYAZ

from .components import ComponentFactories
from .config import (NexusConfig, StorageSettings, RetrievalSettings, ContextSettings,
                     LLMSettings, BPCNSettings, WeightOptSettings, ACSOESettings)
from .distributed.config import DistributedConfig, NetworkSettings, NodeConfig
from .contracts import (FactBackend, EvidenceBackend, EmbeddingBackend, VectorBackend,
                        BudgetBackend, TextClient, GenerationBackend, ExpertPredictor,
                        VectorRecord, RetrievalBudget, Chunker, FusionPolicy, ContextBudgetPolicy, LongQueryBackend)

__version__ = "0.0.1-alpha"

__all__ = [
    "ComponentFactories", "NexusConfig", "StorageSettings", "RetrievalSettings",
    "ContextSettings", "LLMSettings", "BPCNSettings", "WeightOptSettings", "ACSOESettings",
    "DistributedConfig", "NetworkSettings", "NodeConfig", "FactBackend", "EvidenceBackend",
    "EmbeddingBackend", "VectorBackend", "BudgetBackend", "TextClient", "GenerationBackend",
    "ExpertPredictor", "VectorRecord", "RetrievalBudget", "Chunker", "FusionPolicy", "ContextBudgetPolicy", "LongQueryBackend",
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
