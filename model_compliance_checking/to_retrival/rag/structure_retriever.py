from __future__ import annotations

from dataclasses import dataclass

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..index import EvidenceIndex
from .request_utils import (
    edit_similarity,
    evidence_anchor_fields,
    expanded_slot_terms,
    operation_edit_terms,
    section_title_aliases_from_index,
)
from ..text import unique_keep_order
from ..schemas import EvidenceRetrievalHit, EvidenceUnit


@dataclass
class StructureEvidenceRetrieverConfig:
    max_candidates: int = 80
    min_score: float = 0.05
    location_match_threshold: float = 0.12
    operation_match_threshold: float = 0.70
    include_match_evidence: bool = True


class StructureEvidenceRetriever:
    """Retriever that prioritizes edit type, path anchors, and evidence granularity."""

    channel = "structure"

    def __init__(self, config: StructureEvidenceRetrieverConfig | None = None) -> None:
        self.config = config or StructureEvidenceRetrieverConfig()

    def retrieve(self, request_unit: CoreRequestUnit, evidence_index: EvidenceIndex) -> list[EvidenceRetrievalHit]:
        terms_by_slot = expanded_slot_terms(request_unit)
        terms_by_slot["location"] = unique_keep_order(
            [
                *terms_by_slot.get("location", []),
                *section_title_aliases_from_index(terms_by_slot.get("location", []), evidence_index.evidence_units),
            ]
        )
        edit_terms = operation_edit_terms(request_unit.action.operations)
        hits: list[EvidenceRetrievalHit] = []
        for evidence_unit in self._candidate_pool(evidence_index):
            hit = self._score(
                request_unit,
                evidence_index,
                evidence_unit,
                terms_by_slot=terms_by_slot,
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
        edit_terms: list[str] | None = None,
    ) -> EvidenceRetrievalHit:
        terms_by_slot = terms_by_slot or expanded_slot_terms(request_unit)
        edit_terms = edit_terms if edit_terms is not None else operation_edit_terms(request_unit.action.operations)
        location_terms = terms_by_slot.get("location", [])
        section_title_request = _is_section_title_request(
            [
                *terms_by_slot.get("target", []),
                *terms_by_slot.get("aspect", []),
                *terms_by_slot.get("location", []),
            ]
        )
        location_score = max(
            (evidence_index.coverage([term], evidence_unit, evidence_anchor_fields("location")) for term in location_terms),
            default=0.0,
        )
        operation_score = edit_similarity(evidence_unit.edit_type, edit_terms) if edit_terms else 0.0
        granularity_score = _granularity_score(evidence_unit)
        source_score = max(0.0, min(1.0, evidence_unit.score))

        if section_title_request:
            if evidence_unit.alignment_type.lower() == "section":
                granularity_score = 1.0
            else:
                granularity_score *= 0.25
                operation_score *= 0.25

        # Structure recall should be driven by structural scope. Edit type alone
        # is too common (e.g. many rewrites) and creates unstable candidates.
        if location_terms and location_score >= self.config.location_match_threshold:
            score = min(1.0, 0.52 * location_score + 0.24 * operation_score + 0.14 * granularity_score + 0.10 * source_score)
        else:
            score = 0.0

        covered_slots = []
        if location_score >= self.config.location_match_threshold:
            covered_slots.append("location")
        if covered_slots and operation_score >= self.config.operation_match_threshold:
            covered_slots.append("operation")

        return EvidenceRetrievalHit(
            evidence_unit=evidence_unit,
            score=round(score, 6),
            channel=self.channel,
            covered_slots=covered_slots,
            slot_scores={
                "location": round(location_score, 6),
                "operation": round(operation_score, 6),
                "granularity": round(granularity_score, 6),
                "source_score": round(source_score, 6),
            },
            channel_scores={self.channel: round(score, 6)},
            notes=["structure_edit_path"],
        )


def _granularity_score(evidence_unit: EvidenceUnit) -> float:
    scores = {
        "span": 1.0,
        "block": 0.82,
        "multimodal": 0.78,
        "section": 0.58,
    }
    return scores.get(evidence_unit.alignment_type.lower(), 0.5)


def _is_section_title_request(terms: list[str]) -> bool:
    return any("标题" in term or "章节标题" in term for term in terms)
