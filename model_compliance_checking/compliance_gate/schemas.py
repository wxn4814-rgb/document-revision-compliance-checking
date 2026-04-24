from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


ComplianceVerdict = Literal[
    "complied",
    "partially_complied",
    "not_complied",
    "insufficient_evidence",
]

ComplianceEvidenceRole = Literal["supporting", "contradicting", "context"]


@dataclass
class ComplianceCitation:
    evidence_id: str
    role: ComplianceEvidenceRole = "context"
    reason: str = ""
    covered_points: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComplianceDecision:
    request_id: str
    request_text: str
    verdict: ComplianceVerdict
    confidence: float = 0.0
    satisfied_points: list[str] = field(default_factory=list)
    unsatisfied_points: list[str] = field(default_factory=list)
    missing_evidence_reason: str | None = None
    explanation: str = ""
    citations: list[ComplianceCitation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["citations"] = [citation.to_dict() for citation in self.citations]
        return payload

    @property
    def verdict_label(self) -> str:
        if self.verdict == "complied":
            return "已满足"
        if self.verdict == "partially_complied":
            return "部分满足"
        if self.verdict == "not_complied":
            return "未满足"
        return "证据不足"

    def to_review_dict(self) -> dict[str, Any]:
        supporting = [citation for citation in self.citations if citation.role == "supporting"]
        contradicting = [citation for citation in self.citations if citation.role == "contradicting"]
        context = [citation for citation in self.citations if citation.role == "context"]
        return {
            "request_id": self.request_id,
            "request_text": self.request_text,
            "verdict": self.verdict,
            "verdict_label": self.verdict_label,
            "confidence": self.confidence,
            "key_evidence_ids": [citation.evidence_id for citation in self.citations],
            "supporting_evidence_ids": [citation.evidence_id for citation in supporting],
            "contradicting_evidence_ids": [citation.evidence_id for citation in contradicting],
            "context_evidence_ids": [citation.evidence_id for citation in context],
            "satisfied_points": list(self.satisfied_points),
            "unsatisfied_points": list(self.unsatisfied_points),
            "missing_evidence_reason": self.missing_evidence_reason,
            "explanation": self.explanation,
            "evidence_briefs": [
                {
                    "evidence_id": citation.evidence_id,
                    "role": citation.role,
                    "reason": citation.reason,
                }
                for citation in self.citations
            ],
        }


@dataclass
class RuComplianceSummary:
    request_id: str
    request_text: str
    verdict: ComplianceVerdict
    confidence: float = 0.0
    satisfied_points: list[str] = field(default_factory=list)
    unsatisfied_points: list[str] = field(default_factory=list)
    missing_evidence_reason: str | None = None
    explanation: str = ""
    key_evidence_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommentComplianceDecision:
    comment_id: str
    comment_text: str
    verdict: ComplianceVerdict
    confidence: float = 0.0
    satisfied_ru_ids: list[str] = field(default_factory=list)
    partially_complied_ru_ids: list[str] = field(default_factory=list)
    not_complied_ru_ids: list[str] = field(default_factory=list)
    insufficient_ru_ids: list[str] = field(default_factory=list)
    blocking_ru_ids: list[str] = field(default_factory=list)
    key_evidence_ids: list[str] = field(default_factory=list)
    explanation: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def verdict_label(self) -> str:
        if self.verdict == "complied":
            return "已满足"
        if self.verdict == "partially_complied":
            return "部分满足"
        if self.verdict == "not_complied":
            return "未满足"
        return "证据不足"

    def to_review_dict(self) -> dict[str, Any]:
        return {
            "comment_id": self.comment_id,
            "comment_text": self.comment_text,
            "verdict": self.verdict,
            "verdict_label": self.verdict_label,
            "confidence": self.confidence,
            "satisfied_ru_ids": list(self.satisfied_ru_ids),
            "partially_complied_ru_ids": list(self.partially_complied_ru_ids),
            "not_complied_ru_ids": list(self.not_complied_ru_ids),
            "insufficient_ru_ids": list(self.insufficient_ru_ids),
            "blocking_ru_ids": list(self.blocking_ru_ids),
            "key_evidence_ids": list(self.key_evidence_ids),
            "explanation": self.explanation,
            "notes": list(self.notes),
        }
