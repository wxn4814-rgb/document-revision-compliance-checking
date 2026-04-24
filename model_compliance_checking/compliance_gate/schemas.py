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
