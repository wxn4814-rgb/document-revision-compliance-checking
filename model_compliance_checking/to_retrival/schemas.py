from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence


def compact_text(value: Any) -> str:
    return " ".join(str(value or "").replace("\u3000", " ").split()).strip()


def unique_texts(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = compact_text(value)
        if not text or text in seen:
            continue
        out.append(text)
        seen.add(text)
    return out


@dataclass
class RevisionDiffBundle:
    """Container for raw model_revision_align outputs."""

    section_alignments: Sequence[object] = field(default_factory=list)
    block_matches: Sequence[object] = field(default_factory=list)
    span_matches: Sequence[object] = field(default_factory=list)
    multimodal_matches: Sequence[object] = field(default_factory=list)


@dataclass
class EvidenceRecord:
    """
    Normalized, searchable evidence unit derived from revision alignment output.

    The schema intentionally keeps raw alignment metadata but exposes stable retrieval fields:
    alignment type, modality type, edit type, old/new text, paths, refs, and keywords.
    """

    evidence_id: str
    alignment_type: str
    modality_type: str
    edit_type: str

    score: float = 0.0
    confidence: float = 1.0
    strength: str = "weak"

    old_id: str | None = None
    new_id: str | None = None
    old_text: str = ""
    new_text: str = ""

    old_path: list[str] = field(default_factory=list)
    new_path: list[str] = field(default_factory=list)

    explicit_refs: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    raw_details: dict[str, Any] = field(default_factory=dict)

    @property
    def alignment_level(self) -> str:
        return self.alignment_type

    @property
    def modality(self) -> str:
        return self.modality_type

    @property
    def edit_op(self) -> str:
        return self.edit_type

    def text_for_fields(self, fields: Sequence[str] | None = None) -> str:
        fields = list(fields or ["new_text", "old_text", "path", "refs", "keywords", "notes"])
        chunks: list[str] = []
        if "new_text" in fields:
            chunks.append(self.new_text)
        if "old_text" in fields:
            chunks.append(self.old_text)
        if "path" in fields or "headings" in fields:
            chunks.extend(self.old_path)
            chunks.extend(self.new_path)
        if "refs" in fields:
            chunks.extend(self.explicit_refs)
        if "keywords" in fields:
            chunks.extend(self.keywords)
        if "notes" in fields:
            chunks.extend(self.notes)
        return " ".join(chunk for chunk in chunks if compact_text(chunk)).strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalCandidate:
    evidence: EvidenceRecord
    score: float
    component_scores: dict[str, float] = field(default_factory=dict)
    matched_queries: list[str] = field(default_factory=list)
    matched_criteria: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "component_scores": dict(self.component_scores),
            "matched_queries": list(self.matched_queries),
            "matched_criteria": list(self.matched_criteria),
            "notes": list(self.notes),
            "evidence": self.evidence.to_dict(),
        }


@dataclass
class RetrievalResult:
    plan_id: str
    candidates: list[RetrievalCandidate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }
