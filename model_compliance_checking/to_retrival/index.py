from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from .evidence_unit_generate import EvidenceUnitGenerate, coerce_revision_payload
from .schemas import EvidenceUnit
from .text import BM25Scorer, normalize_text, term_coverage, token_overlap_tokens, tokenize, unique_keep_order


class EmbeddingLike(Protocol):
    def embed(self, text: str) -> list[float]:
        ...


def evidence_unit_from_payload(payload: dict[str, Any]) -> EvidenceUnit:
    return EvidenceUnit(
        evidence_id=payload["evidence_id"],
        alignment_type=payload.get("alignment_type") or payload.get("alignment_level", ""),
        modality_type=payload.get("modality_type") or payload.get("modality", ""),
        edit_type=payload.get("edit_type") or payload.get("edit_op", ""),
        score=float(payload.get("score", 0.0) or 0.0),
        old_id=payload.get("old_id"),
        new_id=payload.get("new_id"),
        old_text=payload.get("old_text", ""),
        new_text=payload.get("new_text", ""),
        old_path=list(payload.get("old_path") or payload.get("heading_path_old", []) or []),
        new_path=list(payload.get("new_path") or payload.get("heading_path_new", []) or []),
        raw_details=dict(payload.get("raw_details", {}) or {}),
    )


@dataclass
class EvidenceIndex:
    """In-memory searchable index over normalized revision evidence units."""

    evidence_units: list[EvidenceUnit] = field(default_factory=list)
    _documents: list[str] = field(init=False, default_factory=list)
    _positions: dict[str, int] = field(init=False, default_factory=dict)
    _field_text_cache: dict[tuple[str, tuple[str, ...]], str] = field(init=False, default_factory=dict)
    _field_tokens_cache: dict[tuple[str, tuple[str, ...]], list[str]] = field(init=False, default_factory=dict)
    _query_tokens_cache: dict[str, list[str]] = field(init=False, default_factory=dict)
    _document_embedding_cache: dict[tuple[str, tuple[str, ...]], list[float]] = field(init=False, default_factory=dict)
    _bm25: BM25Scorer = field(init=False)

    def __post_init__(self) -> None:
        self.rebuild()

    @classmethod
    def from_revision_payload(cls, revision_payload: object) -> "EvidenceIndex":
        return cls(EvidenceUnitGenerate().normalize(revision_payload))

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "EvidenceIndex":
        if "evidence_units" in payload:
            return cls([evidence_unit_from_payload(item) for item in payload["evidence_units"]])
        if "evidences" in payload:
            return cls([evidence_unit_from_payload(item) for item in payload["evidences"]])
        return cls.from_revision_payload(coerce_revision_payload(payload))

    @classmethod
    def from_json_file(cls, path: str | Path) -> "EvidenceIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_payload(payload)

    def rebuild(self) -> None:
        self._documents = [evidence_unit.text_for_fields() for evidence_unit in self.evidence_units]
        self._positions = {evidence_unit.evidence_id: index for index, evidence_unit in enumerate(self.evidence_units)}
        self._field_text_cache = {}
        self._field_tokens_cache = {}
        self._query_tokens_cache = {}
        self._document_embedding_cache = {}
        self._bm25 = BM25Scorer(self._documents)

    @property
    def evidences(self) -> list[EvidenceUnit]:
        return self.evidence_units

    def add(self, evidence_unit: EvidenceUnit) -> None:
        self.evidence_units.append(evidence_unit)
        self.rebuild()

    def extend(self, evidence_units: Iterable[EvidenceUnit]) -> None:
        self.evidence_units.extend(evidence_units)
        self.rebuild()

    def filter(
        self,
        *,
        alignment_types: Sequence[str] | None = None,
        modality_types: Sequence[str] | None = None,
        edit_types: Sequence[str] | None = None,
        alignment_levels: Sequence[str] | None = None,
        modalities: Sequence[str] | None = None,
        edit_ops: Sequence[str] | None = None,
    ) -> list[EvidenceUnit]:
        out = list(self.evidence_units)
        alignment_types = alignment_types or alignment_levels
        modality_types = modality_types or modalities
        edit_types = edit_types or edit_ops
        if alignment_types:
            allowed = {normalize_text(item).lower() for item in alignment_types if normalize_text(item)}
            out = [item for item in out if item.alignment_type.lower() in allowed]
        if modality_types:
            allowed = {normalize_text(item).lower() for item in modality_types if normalize_text(item)}
            out = [item for item in out if item.modality_type.lower() in allowed]
        if edit_types:
            allowed = {normalize_text(item).lower() for item in edit_types if normalize_text(item)}
            out = [item for item in out if item.edit_type.lower() in allowed]
        return out

    def score_text(self, query_text: str, evidence: EvidenceUnit, fields: Sequence[str] | None = None) -> float:
        if not query_text:
            return 0.0
        idx = self._positions.get(evidence.evidence_id)
        if idx is None:
            return 0.0
        query_tokens = self._query_tokens(query_text)
        bm25 = self._bm25.normalized_score_tokens(query_tokens, idx)
        field_text = self.text_for_fields(evidence, fields)
        coverage = term_coverage(field_text, [query_text])
        overlap = token_overlap_tokens(query_tokens, self.tokens_for_fields(evidence, fields))
        return max(bm25, 0.75 * coverage + 0.25 * overlap)

    def coverage(self, terms: Sequence[str], evidence: EvidenceUnit, fields: Sequence[str] | None = None) -> float:
        return term_coverage(self.text_for_fields(evidence, fields), unique_keep_order(terms))

    def text_for_fields(self, evidence: EvidenceUnit, fields: Sequence[str] | None = None) -> str:
        key = self._field_key(evidence.evidence_id, fields)
        cached = self._field_text_cache.get(key)
        if cached is not None:
            return cached
        text = evidence.text_for_fields(fields)
        self._field_text_cache[key] = text
        return text

    def tokens_for_fields(self, evidence: EvidenceUnit, fields: Sequence[str] | None = None) -> list[str]:
        key = self._field_key(evidence.evidence_id, fields)
        cached = self._field_tokens_cache.get(key)
        if cached is not None:
            return cached
        tokens = tokenize(self.text_for_fields(evidence, fields))
        self._field_tokens_cache[key] = tokens
        return tokens

    def get_document_embedding(self, evidence: EvidenceUnit, fields: Sequence[str] | None = None) -> list[float] | None:
        return self._document_embedding_cache.get(self._field_key(evidence.evidence_id, fields))

    def set_document_embedding(self, evidence: EvidenceUnit, vector: Iterable[float], fields: Sequence[str] | None = None) -> None:
        self._document_embedding_cache[self._field_key(evidence.evidence_id, fields)] = [float(item) for item in vector]

    def ensure_document_embeddings(
        self,
        embedding_model: EmbeddingLike,
        *,
        evidence_units: Sequence[EvidenceUnit] | None = None,
        fields: Sequence[str] | None = None,
    ) -> None:
        target_units = evidence_units or self.evidence_units
        for evidence in target_units:
            key = self._field_key(evidence.evidence_id, fields)
            if key in self._document_embedding_cache:
                continue
            text = normalize_text(self.text_for_fields(evidence, fields))
            if not text:
                self._document_embedding_cache[key] = []
                continue
            self._document_embedding_cache[key] = embedding_model.embed(text)

    def to_dict(self) -> dict:
        return {"evidence_units": [evidence_unit.to_dict() for evidence_unit in self.evidence_units]}

    @staticmethod
    def _field_key(evidence_id: str, fields: Sequence[str] | None = None) -> tuple[str, tuple[str, ...]]:
        normalized_fields = tuple(fields or ["new_text", "old_text", "path"])
        return evidence_id, normalized_fields

    def _query_tokens(self, query_text: str) -> list[str]:
        key = normalize_text(query_text).lower()
        cached = self._query_tokens_cache.get(key)
        if cached is not None:
            return cached
        tokens = tokenize(key)
        self._query_tokens_cache[key] = tokens
        return tokens
