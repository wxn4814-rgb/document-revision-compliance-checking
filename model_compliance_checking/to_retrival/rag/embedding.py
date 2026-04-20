from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol

from ..text import normalize_text, tokenize


class EmbeddingModel(Protocol):
    def embed(self, text: str) -> list[float]:
        ...


@dataclass
class HashingEmbeddingModel:
    """
    Offline deterministic embedding fallback.

    It keeps retrieval executable without network access. Production retrieval should
    use QwenEmbeddingModel or another real embedding model through the same interface.
    """

    dimensions: int = 384

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimensions
            sign = 1.0 if (value >> 1) & 1 else -1.0
            vector[index] += sign
        return _normalize_vector(vector)


@dataclass
class JsonEmbeddingCache:
    """Small JSON cache keyed by provider/model/text hash."""

    path: Path = Path("report/rag_embedding_cache/embeddings.json")
    _data: dict[str, list[float]] = field(init=False, default_factory=dict)
    _loaded: bool = field(init=False, default=False)

    def get(self, *, provider: str, model: str, text: str) -> list[float] | None:
        self._load()
        return self._data.get(self._cache_key(provider=provider, model=model, text=text))

    def set(self, *, provider: str, model: str, text: str, vector: Iterable[float]) -> None:
        self._load()
        self._data[self._cache_key(provider=provider, model=model, text=text)] = [float(item) for item in vector]
        self._save()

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

        self.client = OpenAI(api_key=api_key, base_url=self.base_url)
        return self.client


@dataclass
class FallbackEmbeddingModel:
    """Use primary embedding model, fall back to local hashing when primary fails."""

    primary: EmbeddingModel
    fallback: EmbeddingModel = field(default_factory=HashingEmbeddingModel)

    def embed(self, text: str) -> list[float]:
        try:
            return self.primary.embed(text)
        except Exception:
            return self.fallback.embed(text)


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
