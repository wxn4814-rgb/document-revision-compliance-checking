from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .index import EvidenceIndex
from .schemas import EvidenceRecord, RetrievalCandidate, RetrievalResult
from .text import normalize_text, term_coverage, unique_keep_order


_EDIT_FAMILIES = [
    {"rewrite", "modified", "renamed", "split", "merge", "regroup"},
    {"move", "moved"},
    {"add"},
    {"delete"},
    {"match", "matched"},
]


def _field_list(value: object, name: str, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _edit_similarity(actual: str, expected_ops: Sequence[str]) -> float:
    actual_norm = normalize_text(actual).lower()
    expected = {normalize_text(item).lower() for item in expected_ops if normalize_text(item)}
    if not actual_norm or not expected:
        return 0.0
    if actual_norm in expected:
        return 1.0
    for family in _EDIT_FAMILIES:
        if actual_norm in family and family & expected:
            return 0.72
    return 0.0


def _quality_score(evidence: EvidenceRecord) -> float:
    strength = evidence.strength.lower()
    strength_score = 1.0 if strength == "strong" else (0.72 if strength == "medium" else 0.45)
    return max(0.0, min(1.0, 0.55 * evidence.score + 0.25 * evidence.confidence + 0.20 * strength_score))


@dataclass
class PlanEvidenceRetrieverConfig:
    max_candidates_before_rank: int = 96
    query_match_threshold: float = 0.36
    criterion_match_threshold: float = 0.45
    required_miss_penalty: float = 0.22


class PlanEvidenceRetriever:
    """Retrieve normalized evidences for a VerificationPlan."""

    def __init__(self, config: PlanEvidenceRetrieverConfig | None = None) -> None:
        self.config = config or PlanEvidenceRetrieverConfig()

    def retrieve(self, plan: object, evidence_index: EvidenceIndex, limit: int = 8) -> RetrievalResult:
        pool = self._candidate_pool(plan, evidence_index)
        candidates = [self._score_candidate(plan, evidence_index, evidence) for evidence in pool]
        candidates.sort(key=lambda item: (item.score, item.evidence.score, item.evidence.confidence), reverse=True)
        return RetrievalResult(plan_id=str(_field_list(plan, "plan_id", "")), candidates=candidates[:limit])

    def retrieve_batch(self, plans: Iterable[object], evidence_index: EvidenceIndex, limit: int = 8) -> list[RetrievalResult]:
        return [self.retrieve(plan, evidence_index, limit=limit) for plan in plans]

    def _candidate_pool(self, plan: object, evidence_index: EvidenceIndex) -> list[EvidenceRecord]:
        requirement = _field_list(plan, "evidence_requirement")
        levels = _field_list(requirement, "preferred_alignment_levels", [])
        modalities = _field_list(requirement, "candidate_modalities", [])
        pool = evidence_index.filter(alignment_levels=levels, modalities=modalities)
        if not pool:
            pool = list(evidence_index.evidences)
        return pool[: self.config.max_candidates_before_rank]

    def _score_candidate(self, plan: object, evidence_index: EvidenceIndex, evidence: EvidenceRecord) -> RetrievalCandidate:
        query_score, matched_queries = self._query_score(plan, evidence_index, evidence)
        criterion_score, matched_criteria, required_misses = self._criterion_score(plan, evidence_index, evidence)
        structure_score = self._structure_score(plan, evidence)
        quality = _quality_score(evidence)

        score = 0.38 * query_score + 0.42 * criterion_score + 0.12 * structure_score + 0.08 * quality
        if required_misses:
            score = max(0.0, score - self.config.required_miss_penalty * min(2, required_misses))

        return RetrievalCandidate(
            evidence=evidence,
            score=round(max(0.0, min(1.0, score)), 6),
            component_scores={
                "query": round(query_score, 6),
                "criteria": round(criterion_score, 6),
                "structure": round(structure_score, 6),
                "quality": round(quality, 6),
            },
            matched_queries=matched_queries,
            matched_criteria=matched_criteria,
            notes=[f"required_misses={required_misses}"] if required_misses else [],
        )

    def _query_score(self, plan: object, evidence_index: EvidenceIndex, evidence: EvidenceRecord) -> tuple[float, list[str]]:
        queries = list(_field_list(plan, "retrieval_queries", []) or [])
        if not queries:
            return 0.0, []
        weighted_sum = 0.0
        total_weight = 0.0
        matched: list[str] = []
        for query in queries:
            query_id = str(_field_list(query, "query_id", "query"))
            fields = _field_list(query, "search_fields", None)
            query_text = normalize_text(_field_list(query, "query_text", ""))
            required_terms = list(_field_list(query, "required_terms", []) or [])
            optional_terms = list(_field_list(query, "optional_terms", []) or [])
            text_score = evidence_index.score_text(query_text, evidence, fields)
            required_score = 1.0 if not required_terms else evidence_index.coverage(required_terms, evidence, fields)
            optional_score = evidence_index.coverage(optional_terms, evidence, fields)
            score = 0.55 * text_score + 0.30 * required_score + 0.15 * optional_score
            weight = 1.15 if required_terms else 1.0
            weighted_sum += weight * score
            total_weight += weight
            if score >= self.config.query_match_threshold:
                matched.append(query_id)
        return weighted_sum / max(1e-9, total_weight), matched

    def _criterion_score(
        self,
        plan: object,
        evidence_index: EvidenceIndex,
        evidence: EvidenceRecord,
    ) -> tuple[float, list[str], int]:
        criteria = list(_field_list(plan, "verification_criteria", []) or [])
        if not criteria:
            return 0.0, [], 0
        weighted_sum = 0.0
        total_weight = 0.0
        matched: list[str] = []
        required_misses = 0
        for criterion in criteria:
            criterion_id = str(_field_list(criterion, "criterion_id", "criterion"))
            criterion_type = str(_field_list(criterion, "criterion_type", ""))
            weight = float(_field_list(criterion, "weight", 1.0) or 1.0)
            required = bool(_field_list(criterion, "required", False))
            score = self._criterion_match_score(criterion_type, criterion, evidence_index, evidence)
            weighted_sum += weight * score
            total_weight += weight
            if score >= self.config.criterion_match_threshold:
                matched.append(criterion_id)
            elif required:
                required_misses += 1
        return weighted_sum / max(1e-9, total_weight), matched, required_misses

    def _criterion_match_score(
        self,
        criterion_type: str,
        criterion: object,
        evidence_index: EvidenceIndex,
        evidence: EvidenceRecord,
    ) -> float:
        expected_terms = unique_keep_order(_field_list(criterion, "expected_terms", []) or [])
        accepted_edit_ops = unique_keep_order(_field_list(criterion, "accepted_edit_ops", []) or [])
        if criterion_type == "edit_operation":
            return _edit_similarity(evidence.edit_op, accepted_edit_ops)
        if criterion_type == "location_anchor":
            return max(
                evidence_index.coverage(expected_terms, evidence, ["headings", "refs"]),
                0.65 * evidence_index.coverage(expected_terms, evidence, ["new_text", "old_text"]),
            )
        if criterion_type == "reason_resolution":
            text = evidence.text_for_fields(["new_text", "old_text", "keywords", "notes"])
            return max(term_coverage(text, expected_terms), evidence_index.coverage(expected_terms, evidence))
        return evidence_index.coverage(expected_terms, evidence)

    def _structure_score(self, plan: object, evidence: EvidenceRecord) -> float:
        requirement = _field_list(plan, "evidence_requirement")
        levels = {normalize_text(item).lower() for item in (_field_list(requirement, "preferred_alignment_levels", []) or [])}
        modalities = {normalize_text(item).lower() for item in (_field_list(requirement, "candidate_modalities", []) or [])}
        edit_ops = _field_list(requirement, "candidate_edit_ops", []) or []
        level_score = 1.0 if not levels or evidence.alignment_level.lower() in levels else 0.0
        modality_score = 1.0 if not modalities or evidence.modality.lower() in modalities else 0.0
        edit_score = _edit_similarity(evidence.edit_op, edit_ops)
        return 0.35 * level_score + 0.25 * modality_score + 0.40 * edit_score


class RevisionRetrievalSystem:
    """End-to-end facade: revision diff outputs -> EvidenceIndex -> plan retrieval."""

    def __init__(self, evidence_index: EvidenceIndex, retriever: PlanEvidenceRetriever | None = None) -> None:
        self.evidence_index = evidence_index
        self.retriever = retriever or PlanEvidenceRetriever()

    @classmethod
    def from_revision_bundle(cls, revision_bundle: object) -> "RevisionRetrievalSystem":
        return cls(EvidenceIndex.from_revision_bundle(revision_bundle))

    def retrieve(self, plan: object, limit: int = 8) -> RetrievalResult:
        return self.retriever.retrieve(plan, self.evidence_index, limit=limit)

    def retrieve_batch(self, plans: Iterable[object], limit: int = 8) -> list[RetrievalResult]:
        return self.retriever.retrieve_batch(plans, self.evidence_index, limit=limit)
