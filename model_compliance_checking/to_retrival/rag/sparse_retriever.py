from __future__ import annotations

from dataclasses import dataclass

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..index import EvidenceIndex
from .request_utils import (
    edit_similarity,
    evidence_anchor_fields,
    expanded_slot_terms,
    fields_for_slot,
    operation_edit_terms,
    query_text,
    requested_slots,
    section_title_aliases_from_index,
)
from ..schemas import EvidenceRetrievalHit, EvidenceUnit
from ..text import unique_keep_order


@dataclass
class SparseEvidenceRetrieverConfig:
    max_candidates: int = 120
    min_score: float = 0.04
    slot_match_threshold: float = 0.55
    aspect_match_threshold: float = 0.30
    operation_match_threshold: float = 0.70
    include_match_evidence: bool = True


class SparseEvidenceRetriever:
    """BM25 and exact coverage retriever over EvidenceUnit text/path fields."""

    channel = "sparse"

    def __init__(self, config: SparseEvidenceRetrieverConfig | None = None) -> None:
        self.config = config or SparseEvidenceRetrieverConfig()

    def retrieve(self, request_unit: CoreRequestUnit, evidence_index: EvidenceIndex) -> list[EvidenceRetrievalHit]:
        terms_by_slot = expanded_slot_terms(request_unit)
        terms_by_slot["location"] = unique_keep_order(
            [
                *terms_by_slot.get("location", []),
                *section_title_aliases_from_index(terms_by_slot.get("location", []), evidence_index.evidence_units),
            ]
        )
        request_slots = requested_slots(request_unit)
        edit_terms = operation_edit_terms(request_unit.action.operations)
        hits: list[EvidenceRetrievalHit] = []
        for evidence_unit in self._candidate_pool(evidence_index):
            hit = self._score(
                request_unit,
                evidence_index,
                evidence_unit,
                terms_by_slot=terms_by_slot,
                request_slots=request_slots,
                edit_terms=edit_terms,
            )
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

    def _score(
        self,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        evidence_unit: EvidenceUnit,
        *,
        terms_by_slot: dict[str, list[str]] | None = None,
        request_slots: list[str] | None = None,
        edit_terms: list[str] | None = None,
    ) -> EvidenceRetrievalHit:
        terms_by_slot = terms_by_slot or expanded_slot_terms(request_unit)
        request_slots = request_slots or requested_slots(request_unit)
        edit_terms = edit_terms if edit_terms is not None else operation_edit_terms(request_unit.action.operations)
        slot_scores: dict[str, float] = {}
        for slot, terms in terms_by_slot.items():
            slot_scores[slot] = self._slot_score(
                slot,
                evidence_index,
                evidence_unit,
                terms,
                fields_for_slot(slot, request_unit.action.operations),
            )
        slot_scores["full_request"] = max(
            slot_scores.get("full_request", 0.0),
            evidence_index.score_text(query_text(request_unit), evidence_unit, fields_for_slot("full_request", request_unit.action.operations)),
        )
        slot_scores["operation"] = edit_similarity(evidence_unit.edit_type, edit_terms) if edit_terms else 0.0
        target_terms = terms_by_slot.get("target", [])
        if (
            (_is_section_title_request(target_terms) or _is_section_overview_request(target_terms))
            and slot_scores.get("target", 0.0) >= self.config.slot_match_threshold
            and slot_scores.get("location", 0.0) < self.config.slot_match_threshold
        ):
            slot_scores["target"] = 0.0

        covered_slots = []
        for slot in request_slots:
            threshold = self._threshold_for_slot(slot)
            if slot_scores.get(slot, 0.0) >= threshold:
                covered_slots.append(slot)

        score = self._aggregate(request_unit, evidence_unit, slot_scores, covered_slots)
        return EvidenceRetrievalHit(
            evidence_unit=evidence_unit,
            score=round(score, 6),
            channel=self.channel,
            covered_slots=covered_slots,
            slot_scores={slot: round(value, 6) for slot, value in slot_scores.items()},
            channel_scores={self.channel: round(score, 6)},
            notes=["bm25_exact_coverage"],
        )

    def _threshold_for_slot(self, slot: str) -> float:
        if slot == "operation":
            return self.config.operation_match_threshold
        if slot == "aspect":
            return self.config.aspect_match_threshold
        return self.config.slot_match_threshold

    def _slot_score(
        self,
        slot: str,
        evidence_index: EvidenceIndex,
        evidence_unit: EvidenceUnit,
        terms: list[str],
        fields: list[str],
    ) -> float:
        if slot == "target":
            text_score = self._anchor_score(evidence_index, evidence_unit, terms, ["new_text", "old_text"])
            if _is_section_title_request(terms) and _is_top_section_evidence(evidence_unit):
                text_score = max(text_score, 1.0)
            if _is_section_overview_request(terms) and _is_shallow_section_body(evidence_unit):
                text_score = max(text_score, 1.0)
            return text_score
        if slot == "location":
            return self._anchor_score(evidence_index, evidence_unit, terms, evidence_anchor_fields(slot))
        if slot == "aspect":
            return self._anchor_score(evidence_index, evidence_unit, terms, fields)
        return self._term_score(evidence_index, evidence_unit, terms, fields)

    def _anchor_score(self, evidence_index: EvidenceIndex, evidence_unit: EvidenceUnit, terms: list[str], fields: list[str]) -> float:
        clean_terms = unique_keep_order(terms)
        if not clean_terms:
            return 0.0
        return max(evidence_index.coverage([term], evidence_unit, fields) for term in clean_terms)

    def _term_score(self, evidence_index: EvidenceIndex, evidence_unit: EvidenceUnit, terms: list[str], fields: list[str]) -> float:
        clean_terms = unique_keep_order(terms)
        if not clean_terms:
            return 0.0
        query = " ".join(clean_terms)
        return max(
            evidence_index.coverage(clean_terms, evidence_unit, fields),
            evidence_index.score_text(query, evidence_unit, fields),
        )

    def _aggregate(
        self,
        request_unit: CoreRequestUnit,
        evidence_unit: EvidenceUnit,
        slot_scores: dict[str, float],
        covered_slots: list[str],
    ) -> float:
        requested = requested_slots(request_unit)
        coverage_score = len(set(covered_slots)) / max(1, len(requested))
        semantic_slots = [slot for slot in ["target", "aspect", "location"] if slot in requested]
        semantic_score = sum(slot_scores.get(slot, 0.0) for slot in semantic_slots) / max(1, len(semantic_slots))
        full_request_score = slot_scores.get("full_request", 0.0)
        operation_score = slot_scores.get("operation", 0.0) if "operation" in requested else 0.0
        source_score = max(0.0, min(1.0, evidence_unit.score))
        return min(
            1.0,
            0.48 * coverage_score
            + 0.28 * semantic_score
            + 0.08 * full_request_score
            + 0.12 * operation_score
            + 0.04 * source_score,
        )


def _is_section_title_request(terms: list[str]) -> bool:
    return any("标题" in term or "章节标题" in term for term in terms)


def _is_section_overview_request(terms: list[str]) -> bool:
    return any("总述" in term or "概述" in term for term in terms)


def _is_top_section_evidence(evidence_unit: EvidenceUnit) -> bool:
    if evidence_unit.alignment_type.lower() != "section":
        return False
    path = evidence_unit.new_path or evidence_unit.old_path
    return len(path) <= 1


def _is_shallow_section_body(evidence_unit: EvidenceUnit) -> bool:
    path = evidence_unit.new_path or evidence_unit.old_path
    if evidence_unit.alignment_type.lower() == "section":
        return False
    text = (evidence_unit.new_text or evidence_unit.old_text).lstrip()
    if text.startswith(("Figure", "Fig.", "Table", "Tab.", "图", "表")):
        return False
    return 1 <= len(path) <= 2
