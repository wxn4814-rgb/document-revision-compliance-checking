from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .normalizer import RevisionEvidenceNormalizer
from .schemas import EvidenceRecord
from .text import BM25Scorer, normalize_text, term_coverage, token_overlap, unique_keep_order


@dataclass
class EvidenceIndex:
    """In-memory searchable index over normalized revision evidences."""

    evidences: list[EvidenceRecord] = field(default_factory=list)
    _documents: list[str] = field(init=False, default_factory=list)
    _positions: dict[str, int] = field(init=False, default_factory=dict)
    _bm25: BM25Scorer = field(init=False)

    def __post_init__(self) -> None:
        self.rebuild()

    @classmethod
    def from_revision_bundle(cls, revision_bundle: object) -> "EvidenceIndex":
        return cls(RevisionEvidenceNormalizer().normalize(revision_bundle))

    def rebuild(self) -> None:
        self._documents = [evidence.text_for_fields() for evidence in self.evidences]
        self._positions = {evidence.evidence_id: index for index, evidence in enumerate(self.evidences)}
        self._bm25 = BM25Scorer(self._documents)

    def add(self, evidence: EvidenceRecord) -> None:
        self.evidences.append(evidence)
        self.rebuild()

    def extend(self, evidences: Iterable[EvidenceRecord]) -> None:
        self.evidences.extend(evidences)
        self.rebuild()

    def filter(
        self,
        *,
        alignment_levels: Sequence[str] | None = None,
        modalities: Sequence[str] | None = None,
        edit_ops: Sequence[str] | None = None,
    ) -> list[EvidenceRecord]:
        out = list(self.evidences)
        if alignment_levels:
            allowed = {normalize_text(item).lower() for item in alignment_levels if normalize_text(item)}
            out = [item for item in out if item.alignment_level.lower() in allowed]
        if modalities:
            allowed = {normalize_text(item).lower() for item in modalities if normalize_text(item)}
            out = [item for item in out if item.modality.lower() in allowed]
        if edit_ops:
            allowed = {normalize_text(item).lower() for item in edit_ops if normalize_text(item)}
            out = [item for item in out if item.edit_op.lower() in allowed]
        return out

    def score_text(self, query_text: str, evidence: EvidenceRecord, fields: Sequence[str] | None = None) -> float:
        if not query_text:
            return 0.0
        idx = self._positions.get(evidence.evidence_id)
        if idx is None:
            return 0.0
        bm25 = self._bm25.normalized_score(query_text, idx)
        field_text = evidence.text_for_fields(fields)
        coverage = term_coverage(field_text, [query_text])
        overlap = token_overlap(query_text, field_text)
        return max(bm25, 0.75 * coverage + 0.25 * overlap)

    def coverage(self, terms: Sequence[str], evidence: EvidenceRecord, fields: Sequence[str] | None = None) -> float:
        return term_coverage(evidence.text_for_fields(fields), unique_keep_order(terms))

    def to_dict(self) -> dict:
        return {"evidences": [evidence.to_dict() for evidence in self.evidences]}
