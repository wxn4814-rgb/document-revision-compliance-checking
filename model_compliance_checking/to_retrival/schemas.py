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
class RevisionAlignmentPayload:
    """Container for raw model_revision_align outputs."""

    section_alignments: Sequence[object] = field(default_factory=list)
    block_matches: Sequence[object] = field(default_factory=list)
    span_matches: Sequence[object] = field(default_factory=list)
    multimodal_matches: Sequence[object] = field(default_factory=list)


@dataclass
class EvidenceUnit:
    """Normalized evidence unit used for retrieval and traceability."""

    evidence_id: str
    alignment_type: str
    modality_type: str
    edit_type: str

    score: float = 0.0

    old_id: str | None = None
    new_id: str | None = None
    old_text: str = ""
    new_text: str = ""

    old_path: list[str] = field(default_factory=list)
    new_path: list[str] = field(default_factory=list)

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
        fields = list(fields or ["new_text", "old_text", "path"])
        chunks: list[str] = []
        if "new_text" in fields:
            chunks.append(self.new_text)
        if "old_text" in fields:
            chunks.append(self.old_text)
        if "new_path" in fields:
            chunks.extend(self.new_path)
        if "old_path" in fields:
            chunks.extend(self.old_path)
        if "path" in fields or "headings" in fields:
            chunks.extend(self.old_path)
            chunks.extend(self.new_path)
        return " ".join(chunk for chunk in chunks if compact_text(chunk)).strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceRetrievalHit:
    evidence_unit: EvidenceUnit
    score: float
    channel: str
    covered_slots: list[str] = field(default_factory=list)
    slot_scores: dict[str, float] = field(default_factory=dict)
    channel_scores: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    relation: str = "unverified"
    verifier_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "channel": self.channel,
            "covered_slots": list(self.covered_slots),
            "slot_scores": dict(self.slot_scores),
            "channel_scores": dict(self.channel_scores),
            "notes": list(self.notes),
            "relation": self.relation,
            "verifier_scores": dict(self.verifier_scores),
            "evidence_unit": self.evidence_unit.to_dict(),
        }


@dataclass
class RelevantEvidenceCandidate:
    evidence_unit: EvidenceUnit
    score: float
    covered_slots: list[str] = field(default_factory=list)
    missing_slots: list[str] = field(default_factory=list)
    slot_scores: dict[str, float] = field(default_factory=dict)
    channel_scores: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    relation: str = "unverified"
    verifier_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "covered_slots": list(self.covered_slots),
            "missing_slots": list(self.missing_slots),
            "slot_scores": dict(self.slot_scores),
            "channel_scores": dict(self.channel_scores),
            "notes": list(self.notes),
            "relation": self.relation,
            "verifier_scores": dict(self.verifier_scores),
            "evidence_unit": self.evidence_unit.to_dict(),
        }


@dataclass
class EvidenceBinding:
    evidence_id: str
    role: str = "support"
    covered_ru_fields: list[str] = field(default_factory=list)
    relation_to_ru: str = ""
    selection_reason: str = ""
    sufficiency: str = "weak"
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "evidence_id": self.evidence_id,
            "covered_ru_fields": list(self.covered_ru_fields),
            "relation_to_ru": self.relation_to_ru,
            "selection_reason": self.selection_reason,
            "sufficiency": self.sufficiency,
            "confidence": self.confidence,
        }
        if self.role:
            payload["role"] = self.role
        return payload


@dataclass
class RelevantEvidenceSet:
    request_id: str
    request_text: str
    relevant_evidence: list[RelevantEvidenceCandidate] = field(default_factory=list)
    evidence_bindings: list[EvidenceBinding] = field(default_factory=list)
    support_evidence_ids: list[str] = field(default_factory=list)
    contradict_evidence_ids: list[str] = field(default_factory=list)
    missing_ru_fields: list[str] = field(default_factory=list)
    coverage: dict[str, bool] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "request_text": self.request_text,
            "coverage": dict(self.coverage),
            "missing_slots": list(self.missing_slots),
            "missing_ru_fields": list(self.missing_ru_fields),
            "notes": list(self.notes),
            "support_evidence_ids": list(self.support_evidence_ids),
            "contradict_evidence_ids": list(self.contradict_evidence_ids),
            "evidence_bindings": [binding.to_dict() for binding in self.evidence_bindings],
            "relevant_evidence": [candidate.to_dict() for candidate in self.relevant_evidence],
        }
