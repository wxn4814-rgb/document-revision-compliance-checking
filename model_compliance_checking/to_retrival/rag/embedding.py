from __future__ import annotations

import atexit
import json
import math
import os
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Protocol

from ..text import normalize_text


class EmbeddingModel(Protocol):
    def embed(self, text: str) -> list[float]:
        ...


@dataclass
class RagEmbeddingConfig:
    """Embedding configuration used by the formal layered RAG retriever."""

    backend: Literal["qwen"] = "qwen"
    qwen_model: str = field(default_factory=lambda: os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4"))
    qwen_api_key_env_var: str = field(default_factory=lambda: os.getenv("RAG_QWEN_API_KEY_ENV", "RAG_DASHSCOPE_API_KEY"))
    qwen_base_url: str = field(
        default_factory=lambda: os.getenv(
            "RAG_QWEN_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    )
    qwen_cache_path: str = field(
        default_factory=lambda: os.getenv("RAG_QWEN_EMBEDDING_CACHE", "report/rag_embedding_cache/qwen_embeddings.json")
    )


@dataclass
class JsonEmbeddingCache:
    """Small JSON cache keyed by provider/model/text hash."""

    path: Path = Path("report/rag_embedding_cache/embeddings.json")
    save_interval: int = field(default_factory=lambda: max(1, int(os.getenv("RAG_EMBEDDING_CACHE_SAVE_INTERVAL", "64"))))
    _data: dict[str, list[float]] = field(init=False, default_factory=dict)
    _loaded: bool = field(init=False, default=False)
    _dirty: bool = field(init=False, default=False)
    _pending_writes: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        atexit.register(self.flush)

    def get(self, *, provider: str, model: str, text: str) -> list[float] | None:
        self._load()
        return self._data.get(self._cache_key(provider=provider, model=model, text=text))

    def set(self, *, provider: str, model: str, text: str, vector: Iterable[float]) -> None:
        self._load()
        self._data[self._cache_key(provider=provider, model=model, text=text)] = [float(item) for item in vector]
        self._dirty = True
        self._pending_writes += 1
        if self._pending_writes >= self.save_interval:
            self.flush()

    def flush(self) -> None:
        if not self._dirty:
            return
        self._save()
        self._dirty = False
        self._pending_writes = 0

    def _cache_key(self, *, provider: str, model: str, text: str) -> str:
        normalized = normalize_text(text)
        raw_key = "\n".join([provider, model, normalized])
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.exists():
            self._data = {}
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._data = {}
            return
        if isinstance(payload, dict) and isinstance(payload.get("embeddings"), dict):
            self._data = {
                str(key): [float(item) for item in value]
                for key, value in payload["embeddings"].items()
                if isinstance(value, list)
            }
            return
        self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"embeddings": self._data}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


@dataclass
class QwenEmbeddingModel:
    """Qwen/DashScope embedding model with local JSON cache."""

    model: str = "text-embedding-v4"
    api_key_env_var: str = "DASHSCOPE_API_KEY"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cache: JsonEmbeddingCache = field(default_factory=JsonEmbeddingCache)
    client: Any | None = None

    provider: str = "qwen"

    def embed(self, text: str) -> list[float]:
        normalized = normalize_text(text)
        if not normalized:
            return []

        cached = self.cache.get(provider=self.provider, model=self.model, text=normalized)
        if cached is not None:
            return cached

        vector = self._request_embedding(normalized)
        self.cache.set(provider=self.provider, model=self.model, text=normalized, vector=vector)
        return vector

    def _request_embedding(self, text: str) -> list[float]:
        response = self._client().embeddings.create(model=self.model, input=[text])
        data = getattr(response, "data", None) or []
        if not data:
            raise RuntimeError("Qwen embedding response contains no embedding data.")
        embedding = getattr(data[0], "embedding", None)
        if embedding is None and isinstance(data[0], dict):
            embedding = data[0].get("embedding")
        if not embedding:
            raise RuntimeError("Qwen embedding response item does not contain an embedding vector.")
        return _normalize_vector(float(item) for item in embedding)

    def _client(self) -> Any:
        if self.client is not None:
            return self.client

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("The openai package is required to use Qwen embeddings.") from exc

        api_key = os.getenv(self.api_key_env_var)
        if not api_key:
            raise RuntimeError(f"Missing API key in environment variable: {self.api_key_env_var}")

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=_openai_timeout_seconds("RAG_QWEN_TIMEOUT_SECONDS", default=180.0),
            max_retries=_openai_max_retries("RAG_QWEN_MAX_RETRIES", default=3),
        )
        return self.client


def build_embedding_model(config: RagEmbeddingConfig | None = None) -> EmbeddingModel:
    cfg = config or RagEmbeddingConfig()
    if cfg.backend == "qwen":
        return QwenEmbeddingModel(
            model=cfg.qwen_model,
            api_key_env_var=cfg.qwen_api_key_env_var,
            base_url=cfg.qwen_base_url,
            cache=JsonEmbeddingCache(Path(cfg.qwen_cache_path)),
        )
    raise ValueError(f"Unsupported embedding backend for RAG retrieval: {cfg.backend!r}")


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    denom = math.sqrt(left_norm) * math.sqrt(right_norm)
    if denom <= 0:
        return 0.0
    return dot / denom


def _normalize_vector(vector: Iterable[float]) -> list[float]:
    items = [float(item) for item in vector]
    norm = math.sqrt(sum(item * item for item in items))
    if norm <= 0:
        return items
    return [item / norm for item in items]


def _openai_timeout_seconds(component_env_var: str, *, default: float) -> float:
    raw = os.getenv(component_env_var) or os.getenv("DOC_COMPARE_OPENAI_TIMEOUT_SECONDS") or str(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _openai_max_retries(component_env_var: str, *, default: int) -> int:
    raw = os.getenv(component_env_var) or os.getenv("DOC_COMPARE_OPENAI_MAX_RETRIES") or str(default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default
