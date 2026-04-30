from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


ComplianceVerdict = Literal[
    "complied",
    "partially_complied",
    "not_complied",
]

ComplianceEvidenceRole = Literal["support", "contradict"]


def _compact_reason(text: object, *, max_chars: int = 120) -> str:
    value = re.sub(r"\s+", " ", str(text or "").strip())
    for sep in ["。", "；", ";", "！", "？"]:
        head, matched, tail = value.partition(sep)
        if matched and tail.strip() and head.strip():
            return head + sep
    line_head = value.split("\n", 1)[0].strip()
    if line_head and line_head != value:
        return line_head[: max_chars - 1].rstrip() + "..." if len(line_head) > max_chars else line_head
    if len(value) <= max_chars:
        return value
    for sep in ["。", "；", ";", "！", "？"]:
        head = value.split(sep, 1)[0].strip()
        if 12 <= len(head) <= max_chars:
            return head + sep
    return value[: max_chars - 1].rstrip() + "..."


@dataclass
class ComplianceCitation:
    evidence_id: str
    role: ComplianceEvidenceRole = "support"
    reason: str = ""
    covered_points: list[str] = field(default_factory=list)
    old_text: str = ""
    new_text: str = ""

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
        return "未满足"

    def to_review_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "request_text": self.request_text,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "evidence": [
                {
                    "evidence_id": citation.evidence_id,
                    "role": citation.role,
                    "reason": _compact_reason(citation.reason, max_chars=80),
                    "old_text": citation.old_text,
                    "new_text": citation.new_text,
                }
                for citation in self.citations
            ],
            "reason": _compact_reason(self.missing_evidence_reason or self.explanation, max_chars=120),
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
    blocking_ru_ids: list[str] = field(default_factory=list)
    key_evidence_ids: list[str] = field(default_factory=list)
    satisfied_ru_texts: list[str] = field(default_factory=list)
    partially_complied_ru_texts: list[str] = field(default_factory=list)
    not_complied_ru_texts: list[str] = field(default_factory=list)
    blocking_ru_texts: list[str] = field(default_factory=list)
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
        return "未满足"

    def to_review_dict(self) -> dict[str, Any]:
        ru_status = {
            "satisfied": self.satisfied_ru_texts or list(self.satisfied_ru_ids),
            "partial": self.partially_complied_ru_texts or list(self.partially_complied_ru_ids),
            "not_complied": self.not_complied_ru_texts or list(self.not_complied_ru_ids),
        }
        ru_status = {key: value for key, value in ru_status.items() if value}
        return {
            "comment_id": self.comment_id,
            "comment_text": self.comment_text,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "ru_status": ru_status,
            "reason": _compact_reason(self.explanation, max_chars=120),
        }
