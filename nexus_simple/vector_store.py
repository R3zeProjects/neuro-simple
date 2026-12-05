"""Configurable Vector Memory & Pluggable Embedder Layer for SVYAZ."""
from __future__ import annotations
from array import array
from collections import OrderedDict
import hashlib
import json
import math
import re
import sqlite3
import struct
import zlib
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Protocol

try:
    import numpy as _np
except ImportError:
    _np = None


@dataclass(frozen=True, slots=True)
class VectorHit:
    turn_id: int
    source: str
    text: str
    score: float


@dataclass(frozen=True, slots=True)
class EmbedderConfig:
    provider: str = "openai_http"  # 'openai_http' | 'sentence_transformers' | 'hash_offline' | 'callable'
    model_name: str = "text-embedding-nomic-embed-text-v1.5"
    endpoint_url: str = "http://127.0.0.1:1234/v1/embeddings"
    api_key: str | None = None
    dim: int = 384  # used by hash_offline
    custom_fn: Callable[[list[str]], list[list[float]]] | None = None


@dataclass(frozen=True, slots=True)
class VectorDBConfig:
    backend: str = "sqlite"  # 'sqlite' | 'memory' | 'faiss'
    db_path: str = ":memory:"
    top_k: int = 5
    min_score: float = 0.35
    sqlite_compression: bool = False  # opt-in, lossless versioned BLOBs


class BaseEmbedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalize_vec(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class OpenAIHTTPEmbedder:
    """Calls any OpenAI-compatible /v1/embeddings endpoint (LM Studio, Ollama, vLLM, OpenAI)."""

    def __init__(self, cfg: EmbedderConfig):
        self.cfg = cfg

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        payload = {"model": self.cfg.model_name, "input": texts}
        req = urllib.request.Request(self.cfg.endpoint_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [_normalize_vec(item["embedding"]) for item in sorted(data["data"], key=lambda x: x["index"])]


class SentenceTransformersEmbedder:
    """Local HuggingFace SentenceTransformer embedder (optional dependency)."""

    def __init__(self, cfg: EmbedderConfig):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(cfg.model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]


@lru_cache(maxsize=8192)
def _token_hashes(tok: str) -> tuple[int, ...]:
    feats = [f"w:{tok}"] + [f"g:{tok[i:i+3]}" for i in range(max(1, len(tok) - 2))]
    return tuple(int.from_bytes(hashlib.blake2s(f.encode("utf-8"), digest_size=4).digest(), "little") for f in feats)


class HashOfflineEmbedder:
    """Zero-dependency deterministic char/word n-gram hash embedder fallback."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            tokens = re.findall(r"[^\W_]+", t.casefold(), re.UNICODE)
            for tok in tokens:
                # Do not retain very long user-controlled tokens in the shared cache.
                hashes = _token_hashes(tok) if len(tok) <= 64 else _token_hashes.__wrapped__(tok)
                for h in hashes:
                    v[h % self.dim] += 1.0
            out.append(_normalize_vec(v))
        return out


class CallableEmbedder:
    def __init__(self, fn: Callable[[list[str]], list[list[float]]]):
        self.fn = fn

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_normalize_vec(v) for v in self.fn(texts)] if texts else []


def create_embedder(cfg: EmbedderConfig) -> BaseEmbedder:
    if cfg.provider in ("local_http", "openai_http"):
        return OpenAIHTTPEmbedder(cfg)
    if cfg.provider == "sentence_transformers":
        return SentenceTransformersEmbedder(cfg)
    if cfg.provider == "hash_offline":
        return HashOfflineEmbedder(cfg.dim)
    if cfg.provider == "callable":
        if cfg.custom_fn is None:
            raise ValueError("custom_fn is required when provider='callable'")
        return CallableEmbedder(cfg.custom_fn)
    raise ValueError(f"Unknown embedder provider: {cfg.provider}")


def _top_indices(scores, k):
    n = len(scores)
    if n >= 1024 and 0 < k <= n // 4 and not _np.isnan(scores).any():
        candidate = _np.argpartition(scores, -k)[-k:]
        vals = scores[candidate]
        # Preserve the original unstable argsort tie ordering, including ties at the cutoff.
        if len(_np.unique(vals)) == k and _np.count_nonzero(scores == vals.min()) == 1:
            return candidate[_np.argsort(vals)[::-1]]
    return _np.argsort(scores)[::-1][:k]


_BLOB_MAGIC = b"NSZ1"
_MAX_PACKED_RAW = 64 * 1024 * 1024


def _encode_sqlite_blob(raw: bytes, compress: bool) -> bytes:
    if not compress or not raw or len(raw) > _MAX_PACKED_RAW:
        return raw
    packed = _BLOB_MAGIC + struct.pack("<I", len(raw)) + zlib.compress(raw, 1)
    # All raw float32 BLOBs are divisible by four; new BLOBs never are.
    # Old readers fail explicitly rather than treating compressed bytes as floats.
    packed += b"\0" * ((1 - len(packed)) % 4)
    return packed if len(packed) < len(raw) else raw


def _decode_sqlite_blob(blob: bytes):
    if len(blob) % 4 == 1 and blob.startswith(_BLOB_MAGIC):
        if len(blob) < 9:
            raise ValueError("invalid compressed vector header")
        size = struct.unpack_from("<I", blob, 4)[0]
        if not 0 < size <= _MAX_PACKED_RAW or size % 4:
            raise ValueError("invalid compressed vector size")
        reader = zlib.decompressobj()
        raw = reader.decompress(blob[8:], size + 1)
        if len(raw) != size or not reader.eof or reader.unconsumed_tail or len(reader.unused_data) > 3 or any(reader.unused_data):
            raise ValueError("invalid compressed vector payload")
        blob = raw
    elif blob[:1] == b"[":
        # Legacy JSON vs arbitrary binary first byte. Invalid JSON is raw FP32.
        try:
            value = json.loads(blob.decode("utf-8"))
            if isinstance(value, list) and all(isinstance(x, (int, float)) for x in value):
                return value
        except (UnicodeDecodeError, ValueError):
            pass
    result = array("f")
    result.frombytes(blob)
    return result


class VectorMemoryIndex:
    """Unified vector index supporting 'sqlite', 'memory', and optional 'faiss' backends."""

    def __init__(
        self,
        db_cfg: VectorDBConfig | None = None,
        embed_cfg: EmbedderConfig | None = None,
        *,
        db_path: str | None = None,
        embed_url: str | None = None,
        embed_model: str | None = None,
    ):
        self.db_cfg = db_cfg or VectorDBConfig(db_path=db_path or ":memory:")
        if embed_cfg is None:
            embed_cfg = EmbedderConfig(
                model_name=embed_model or "text-embedding-nomic-embed-text-v1.5",
                endpoint_url=embed_url or "http://127.0.0.1:1234/v1/embeddings",
            )
        self.embed_cfg = embed_cfg
        self.embedder = create_embedder(embed_cfg)
        self._items: list[tuple[int, str, str, list[float] | array]] = []
        self._mat = None  # lazy numpy matrix for fast vectorized cosine search
        self._qcache: OrderedDict[str, list[float]] = OrderedDict()
        self._qcache_max = 256
        self.conn = None
        self._faiss_index = None

        if self.db_cfg.backend == "sqlite":
            self.conn = sqlite3.connect(self.db_cfg.db_path)
            try:
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.execute("PRAGMA synchronous=NORMAL")
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS vec_turns ("
                    "turn_id INTEGER PRIMARY KEY, source TEXT NOT NULL, text TEXT NOT NULL, vec BLOB NOT NULL)"
                )
                self._load_sqlite()
            except BaseException:
                # A partially initialized index must not retain an open database.
                self.close()
                raise
        elif self.db_cfg.backend == "faiss":
            import faiss  # noqa: F401
        elif self.db_cfg.backend != "memory":
            raise ValueError(f"Unsupported vector DB backend: {self.db_cfg.backend}")

    def _load_sqlite(self):
        rows = self.conn.execute("SELECT turn_id, source, text, vec FROM vec_turns ORDER BY turn_id")
        for tid, src, txt, blob in rows:
            v = _decode_sqlite_blob(blob)
            self._items.append((tid, src, txt, v))
        self._mat = None

    def _embed_query(self, query: str) -> list[float]:
        # Guard against giant queries exceeding embedder token limit
        q_key = query if len(query) <= 1500 else (query[:700] + "\n...\n" + query[-700:])
        if q_key in self._qcache:
            self._qcache.move_to_end(q_key)
            return self._qcache[q_key]
        qv = self.embedder.embed([q_key])[0]
        self._qcache[q_key] = qv
        if len(self._qcache) > self._qcache_max:
            self._qcache.popitem(last=False)
        return qv

    def add_many(self, items: list[tuple[int, str, str]], batch_size: int = 32):
        if not items:
            return
        vecs: list[list[float] | array] = []
        for i in range(0, len(items), batch_size):
            batch_texts = [t[:2000] for _, _, t in items[i : i + batch_size]]
            batch = self.embedder.embed(batch_texts)
            if self.db_cfg.backend == "faiss":
                vecs.extend(batch)
            else:
                # NumPy scores in FP32; the Python fallback uses binary64.
                kind = "f" if _np is not None else "d"
                vecs.extend(array(kind, v) for v in batch)
        rows = []
        for (tid, src, txt), v in zip(items, vecs):
            self._items.append((tid, src, txt, v))
            if self.conn is not None:
                blob = v.tobytes() if isinstance(v, array) and v.typecode == "f" else array("f", v).tobytes()
                rows.append((tid, src, txt, _encode_sqlite_blob(blob, self.db_cfg.sqlite_compression)))
        self._mat = None
        if self.conn is not None:
            self.conn.executemany("INSERT OR REPLACE INTO vec_turns VALUES (?,?,?,?)", rows)
            self.conn.commit()
        elif self.db_cfg.backend == "faiss":
            import faiss
            mat = _np.array(vecs, dtype="float32")
            if self._faiss_index is None:
                self._faiss_index = faiss.IndexFlatIP(mat.shape[1])
            self._faiss_index.add(mat)

    def search(self, query: str, top_k: int | None = None) -> list[VectorHit]:
        k = top_k or self.db_cfg.top_k
        if not self._items:
            return []
        qv = self._embed_query(query)
        if self.db_cfg.backend == "faiss" and self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(_np.array([qv], dtype="float32"), min(k, len(self._items)))
            return [
                VectorHit(self._items[i][0], self._items[i][1], self._items[i][2], float(s))
                for s, i in zip(scores[0], idxs[0]) if i >= 0
            ]
        if _np is not None:
            if self._mat is None:
                self._mat = _np.array([x[3] for x in self._items], dtype=_np.float32)
                # Keep one matrix, rather than duplicate packed rows and matrix.
                self._items = [(tid, src, txt, row) for (tid, src, txt, _), row in zip(self._items, self._mat)]
            scores = self._mat @ _np.array(qv, dtype=_np.float32)
            top_idx = _top_indices(scores, k)
            return [VectorHit(self._items[i][0], self._items[i][1], self._items[i][2], float(scores[i])) for i in top_idx]
        scored = [VectorHit(tid, src, txt, sum(a * b for a, b in zip(qv, v))) for tid, src, txt, v in self._items]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
