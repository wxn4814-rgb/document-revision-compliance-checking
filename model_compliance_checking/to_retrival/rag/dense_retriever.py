from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..index import EvidenceIndex
from .embedding import (
    EmbeddingModel,
    FallbackEmbeddingModel,
    HashingEmbeddingModel,
    JsonEmbeddingCache,
    QwenEmbeddingModel,
    cosine_similarity,
)
from .request_utils import fields_for_slot, query_text, requested_slots, slot_terms
from ..schemas import EvidenceRetrievalHit, EvidenceUnit
from ..text import normalize_text


@dataclass
class DenseEvidenceRetrieverConfig:
    embedding_backend: Literal["hashing", "qwen", "auto"] = "qwen"
    max_candidates: int = 120
    min_score: float = 0.08
    slot_match_threshold: float = 0.16
    include_match_evidence: bool = True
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
    fallback_to_hashing: bool = False


class DenseEvidenceRetriever:
    """
    Threshold-based embedding retriever over EvidenceUnit text/path fields.

    min_score is the primary inclusion threshold. max_candidates is only a
    safety cap to prevent returning an unbounded candidate list.
    """

    channel = "dense"

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        config: DenseEvidenceRetrieverConfig | None = None,
    ) -> None:
        self.config = config or DenseEvidenceRetrieverConfig()
        self.embedding_model = embedding_model or self._build_embedding_model()

    def retrieve(self, request_unit: CoreRequestUnit, evidence_index: EvidenceIndex) -> list[EvidenceRetrievalHit]:
        hits: list[EvidenceRetrievalHit] = []
        for evidence_unit in self._candidate_pool(evidence_index):
            hit = self._score(request_unit, evidence_unit)
            if hit.score >= self.config.min_score:
                hits.append(hit)
        hits.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        return hits[: self.config.max_candidates]

    def _candidate_pool(self, evidence_index: EvidenceIndex) -> list[EvidenceUnit]:
        units = list(evidence_index.evidence_units)
        if not self.config.include_match_evidence:
            non_match = [unit for unit in units if unit.edit_type.lower() not in {"match", "matched"}]
            if non_match:
                units = non_match
        return units

    def _score(self, request_unit: CoreRequestUnit, evidence_unit: EvidenceUnit) -> EvidenceRetrievalHit:
        terms_by_slot = slot_terms(request_unit)
        request_slots = requested_slots(request_unit)
        slot_scores: dict[str, float] = {}
        for slot, terms in terms_by_slot.items():
            slot_scores[slot] = self._slot_score(" ".join(terms), evidence_unit.text_for_fields(fields_for_slot(slot, request_unit.action.operations)))
        slot_scores["full_request"] = max(
            slot_scores.get("full_request", 0.0),
            self._slot_score(query_text(request_unit), evidence_unit.text_for_fields(["new_text", "old_text", "new_path", "old_path"])),
        )

        soft_covered_slots = [
            slot
            for slot in request_slots
            if slot != "operation" and slot_scores.get(slot, 0.0) >= self.config.slot_match_threshold
        ]
        covered_slots: list[str] = []
        semantic_slots = [slot for slot in request_slots if slot != "operation"]
        semantic_score = sum(slot_scores.get(slot, 0.0) for slot in semantic_slots) / max(1, len(semantic_slots))
        coverage_score = len(set(soft_covered_slots)) / max(1, len(semantic_slots))
        full_request_score = slot_scores.get("full_request", 0.0)
        score = min(1.0, 0.48 * semantic_score + 0.34 * full_request_score + 0.18 * coverage_score)
        return EvidenceRetrievalHit(
            evidence_unit=evidence_unit,
            score=round(score, 6),
            channel=self.channel,
            covered_slots=covered_slots,
            slot_scores={slot: round(value, 6) for slot, value in slot_scores.items()},
            channel_scores={self.channel: round(score, 6)},
            notes=["embedding_similarity", "dense_recall_only"],
        )

    def _slot_score(self, query_text: str, document_text: str) -> float:
        query = normalize_text(query_text)
        document = normalize_text(document_text)
        if not query or not document:
            return 0.0
        return max(0.0, cosine_similarity(self.embedding_model.embed(query), self.embedding_model.embed(document)))

    def _build_embedding_model(self) -> EmbeddingModel:
        backend = self.config.embedding_backend
        if backend == "auto":
            backend = "qwen"
        if backend == "qwen":
            qwen_model = QwenEmbeddingModel(
                model=self.config.qwen_model,
                api_key_env_var=self.config.qwen_api_key_env_var,
                base_url=self.config.qwen_base_url,
                cache=JsonEmbeddingCache(Path(self.config.qwen_cache_path)),
            )
            if self.config.fallback_to_hashing:
                return FallbackEmbeddingModel(primary=qwen_model)
            return qwen_model
        return HashingEmbeddingModel()
