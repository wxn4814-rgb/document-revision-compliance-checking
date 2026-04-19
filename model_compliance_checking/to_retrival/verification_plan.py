from __future__ import annotations

"""Build retrieval-oriented verification plans from extracted RequestUnits."""

from dataclasses import asdict, dataclass, field
from typing import Iterable, Literal

from model_request_extract_llm.request_unit.models import (
    CoreRequestUnit,
    RequestAction,
    RequestLocation,
    RequestTarget,
)


VerificationCriterionType = Literal[
    "target_anchor",
    "aspect_content",
    "edit_operation",
    "location_anchor",
    "reason_resolution",
]
QueryRole = Literal["target", "aspect", "action", "location", "reason", "suggestion"]


def _norm_text(value: str | None) -> str:
    return " ".join(str(value or "").replace("\u3000", " ").split()).strip()


def _uniq_keep_order(values: Iterable[str | None]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _norm_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _join_query_terms(values: Iterable[str | None]) -> str:
    return " ".join(_uniq_keep_order(values))


def _contains_any(text: str, needles: Iterable[str]) -> bool:
    hay = _norm_text(text).lower()
    return any(needle.lower() in hay for needle in _uniq_keep_order(needles))


def _extract_anchor_text(unit: CoreRequestUnit) -> str:
    return _join_query_terms(
        [
            unit.target.text_source,
            unit.target.target_explicit,
            unit.target.target_resolved,
            unit.target.aspect_text,
            unit.location.text_source,
            *(unit.location.location_explicit or []),
            *(unit.location.location_resolved or []),
        ]
    )


def _candidate_diff_ops(operations: Iterable[str]) -> list[str]:
    aliases = {
        "add": ["add"],
        "rewrite": ["rewrite", "modified", "rename", "renamed", "split", "merge"],
        "delete": ["delete"],
        "move": ["move", "moved", "regroup"],
        "other": ["add", "rewrite", "modified", "delete", "move", "moved"],
    }
    out: list[str] = []
    for operation in operations:
        out.extend(aliases.get(operation, ["rewrite", "add"]))
    return _uniq_keep_order(out)


def _infer_alignment_levels(unit: CoreRequestUnit) -> list[str]:
    text = _extract_anchor_text(unit)
    if _contains_any(text, ["图", "figure", "fig."]):
        return ["multimodal", "block", "span"]
    if _contains_any(text, ["表", "table"]):
        return ["multimodal", "block", "span"]
    if _contains_any(text, ["公式", "方程", "equation", "变量", "符号", "symbol", "variable"]):
        return ["multimodal", "span", "block"]
    if _contains_any(text, ["句子", "表述", "措辞", "sentence", "wording", "line"]):
        return ["span", "block"]
    if _contains_any(text, ["章节", "小节", "标题", "section title", "heading"]):
        return ["section", "block", "span"]
    return ["block", "span", "section"]


def _infer_modalities(unit: CoreRequestUnit) -> list[str]:
    text = _extract_anchor_text(unit)
    if _contains_any(text, ["图", "figure", "fig."]):
        return ["image", "text"]
    if _contains_any(text, ["表", "table"]):
        return ["table", "text"]
    if _contains_any(text, ["公式", "方程", "equation", "变量", "符号", "symbol", "variable"]):
        return ["formula", "text"]
    return ["text"]


@dataclass
class RetrievalQuery:
    query_id: str
    roles: list[QueryRole]
    query_text: str
    required_terms: list[str] = field(default_factory=list)
    optional_terms: list[str] = field(default_factory=list)
    search_fields: list[str] = field(default_factory=lambda: ["new_text", "old_text", "headings", "refs"])
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvidenceRequirement:
    candidate_edit_ops: list[str] = field(default_factory=list)
    preferred_alignment_levels: list[str] = field(default_factory=list)
    candidate_modalities: list[str] = field(default_factory=list)
    target_terms: list[str] = field(default_factory=list)
    aspect_terms: list[str] = field(default_factory=list)
    location_terms: list[str] = field(default_factory=list)
    reason_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VerificationCriterion:
    criterion_id: str
    criterion_type: VerificationCriterionType
    description: str
    required: bool
    expected_terms: list[str] = field(default_factory=list)
    accepted_edit_ops: list[str] = field(default_factory=list)
    weight: float = 1.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VerificationPlan:
    plan_id: str
    request_text: str
    target_label: str = ""
    aspect_text: str = ""
    operations: list[str] = field(default_factory=list)
    suggestion_text: str | None = None
    location_terms: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    evidence_requirement: EvidenceRequirement = field(default_factory=EvidenceRequirement)
    retrieval_queries: list[RetrievalQuery] = field(default_factory=list)
    verification_criteria: list[VerificationCriterion] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "plan_id": self.plan_id,
            "request_text": self.request_text,
            "target_label": self.target_label,
            "aspect_text": self.aspect_text,
            "operations": list(self.operations),
            "suggestion_text": self.suggestion_text,
            "location_terms": list(self.location_terms),
            "reasons": list(self.reasons),
            "evidence_requirement": self.evidence_requirement.to_dict(),
            "retrieval_queries": [query.to_dict() for query in self.retrieval_queries],
            "verification_criteria": [criterion.to_dict() for criterion in self.verification_criteria],
            "notes": list(self.notes),
        }


class VerificationPlanBuilder:
    """
    Convert a normalized RequestUnit into an executable retrieval/checking plan.

    The builder does not decide compliance. It only makes the verification intent explicit:
    what evidence should be searched, which diff operations are acceptable, and which
    coverage criteria should be checked later.
    """

    def build(self, request_unit: CoreRequestUnit, plan_id: str | None = None) -> VerificationPlan:
        unit = request_unit.normalize()
        target_label = unit.target.target_explicit or unit.target.target_resolved or ""
        aspect_text = unit.target.aspect_text or ""
        operations = list(unit.action.operations)
        location_terms = _uniq_keep_order(
            [
                unit.location.text_source,
                *(unit.location.location_explicit or []),
                *(unit.location.location_resolved or []),
            ]
        )
        reasons = _uniq_keep_order(unit.reasons or [])
        candidate_ops = _candidate_diff_ops(operations)

        requirement = EvidenceRequirement(
            candidate_edit_ops=candidate_ops,
            preferred_alignment_levels=_infer_alignment_levels(unit),
            candidate_modalities=_infer_modalities(unit),
            target_terms=_uniq_keep_order([target_label, unit.target.text_source]),
            aspect_terms=_uniq_keep_order([aspect_text]),
            location_terms=location_terms,
            reason_terms=reasons,
        )

        return VerificationPlan(
            plan_id=plan_id or "VP-1",
            request_text=unit.request_text,
            target_label=target_label,
            aspect_text=aspect_text,
            operations=operations,
            suggestion_text=unit.action.suggestion_text,
            location_terms=location_terms,
            reasons=reasons,
            evidence_requirement=requirement,
            retrieval_queries=self._build_queries(unit, requirement),
            verification_criteria=self._build_criteria(unit, requirement),
            notes=self._build_notes(unit, requirement),
        )

    def build_batch(self, request_units: Iterable[CoreRequestUnit]) -> list[VerificationPlan]:
        return [self.build(unit, plan_id=f"VP-{idx}") for idx, unit in enumerate(request_units, start=1)]

    def _build_queries(self, unit: CoreRequestUnit, requirement: EvidenceRequirement) -> list[RetrievalQuery]:
        queries: list[RetrievalQuery] = []
        target_terms = requirement.target_terms
        aspect_terms = requirement.aspect_terms

        target_query = _join_query_terms([target_terms[0] if target_terms else None, *aspect_terms, *target_terms[1:]])
        if target_query:
            queries.append(
                RetrievalQuery(
                    query_id="target_aspect",
                    roles=["target", "aspect"],
                    query_text=target_query,
                    required_terms=target_terms[:1],
                    optional_terms=_uniq_keep_order([*target_terms[1:], *aspect_terms]),
                    notes=["primary content query"],
                )
            )

        if requirement.location_terms:
            queries.append(
                RetrievalQuery(
                    query_id="location",
                    roles=["location"],
                    query_text=_join_query_terms(requirement.location_terms),
                    required_terms=list(unit.location.location_explicit or []),
                    optional_terms=list(unit.location.location_resolved or []),
                    search_fields=["headings", "refs", "new_text", "old_text"],
                    notes=["explicit locations are hard anchors; resolved locations are soft anchors"],
                )
            )

        action_query = _join_query_terms([unit.action.suggestion_text, unit.action.text_source, *aspect_terms])
        if action_query:
            queries.append(
                RetrievalQuery(
                    query_id="action",
                    roles=["action", "suggestion", "aspect"],
                    query_text=action_query,
                    required_terms=[],
                    optional_terms=_uniq_keep_order([unit.action.suggestion_text, unit.action.text_source, *aspect_terms]),
                    notes=["used to match how the requested change was implemented"],
                )
            )

        if requirement.reason_terms:
            queries.append(
                RetrievalQuery(
                    query_id="reason",
                    roles=["reason"],
                    query_text=_join_query_terms(requirement.reason_terms),
                    required_terms=[],
                    optional_terms=requirement.reason_terms,
                    notes=["reason terms help judge whether the evidence addresses the reviewer's concern"],
                )
            )

        return queries

    def _build_criteria(self, unit: CoreRequestUnit, requirement: EvidenceRequirement) -> list[VerificationCriterion]:
        criteria: list[VerificationCriterion] = []

        if requirement.target_terms:
            criteria.append(
                VerificationCriterion(
                    criterion_id="target_anchor",
                    criterion_type="target_anchor",
                    description="Evidence should hit the RequestUnit target.",
                    required=True,
                    expected_terms=requirement.target_terms,
                    weight=1.0,
                )
            )

        if requirement.aspect_terms:
            criteria.append(
                VerificationCriterion(
                    criterion_id="aspect_content",
                    criterion_type="aspect_content",
                    description="Evidence should cover the requested target aspect.",
                    required=True,
                    expected_terms=requirement.aspect_terms,
                    weight=0.9,
                )
            )

        if requirement.candidate_edit_ops:
            criteria.append(
                VerificationCriterion(
                    criterion_id="edit_operation",
                    criterion_type="edit_operation",
                    description="Evidence diff operation should match the requested action.",
                    required=unit.action.operations != ["other"],
                    accepted_edit_ops=requirement.candidate_edit_ops,
                    weight=0.85,
                )
            )

        explicit_locations = list(unit.location.location_explicit or [])
        if explicit_locations:
            criteria.append(
                VerificationCriterion(
                    criterion_id="location_anchor",
                    criterion_type="location_anchor",
                    description="Evidence should hit the explicit location anchor.",
                    required=True,
                    expected_terms=explicit_locations,
                    weight=0.8,
                    notes=["explicit location"],
                )
            )
        elif requirement.location_terms:
            criteria.append(
                VerificationCriterion(
                    criterion_id="location_anchor",
                    criterion_type="location_anchor",
                    description="Evidence should preferably hit the resolved soft location.",
                    required=False,
                    expected_terms=requirement.location_terms,
                    weight=0.55,
                    notes=["soft location"],
                )
            )

        if requirement.reason_terms:
            criteria.append(
                VerificationCriterion(
                    criterion_id="reason_resolution",
                    criterion_type="reason_resolution",
                    description="Evidence should help resolve the reviewer's stated concern.",
                    required=False,
                    expected_terms=requirement.reason_terms,
                    weight=0.45,
                )
            )

        return criteria

    def _build_notes(self, unit: CoreRequestUnit, requirement: EvidenceRequirement) -> list[str]:
        return [
            f"canonical_operations={','.join(unit.action.operations)}",
            f"candidate_diff_ops={','.join(requirement.candidate_edit_ops)}",
            f"alignment_levels={','.join(requirement.preferred_alignment_levels)}",
            f"modalities={','.join(requirement.candidate_modalities)}",
        ]


def core_request_unit_from_payload(payload: dict) -> CoreRequestUnit:
    target = payload.get("target") or {}
    action = payload.get("action") or {}
    location = payload.get("location") or {}
    return CoreRequestUnit(
        request_text=payload.get("request_text") or "",
        target=RequestTarget(
            text_source=target.get("text_source"),
            target_explicit=target.get("target_explicit"),
            target_resolved=target.get("target_resolved"),
            aspect_text=target.get("aspect_text"),
        ),
        action=RequestAction(
            text_source=action.get("text_source"),
            suggestion_text=action.get("suggestion_text"),
            operations=list(action.get("operations") or ["other"]),
        ),
        location=RequestLocation(
            text_source=location.get("text_source"),
            location_explicit=location.get("location_explicit"),
            location_resolved=location.get("location_resolved"),
        ),
        reasons=payload.get("reasons"),
    ).normalize()


def verification_plans_to_payload(plans: Iterable[VerificationPlan]) -> dict:
    return {"verification_plans": [plan.to_dict() for plan in plans]}
