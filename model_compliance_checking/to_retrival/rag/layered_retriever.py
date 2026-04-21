from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..index import EvidenceIndex
from ..schemas import EvidenceRetrievalHit, EvidenceUnit
from ..text import normalize_text, unique_keep_order
from .dense_retriever import EmbeddingModel
from .embedding import cosine_similarity
from .request_utils import (
    edit_similarity,
    evidence_anchor_fields,
    expanded_slot_terms,
    fields_for_slot,
    operation_edit_terms,
    query_text,
    section_title_aliases_from_index,
)


@dataclass
class LayeredEvidenceRetrieverConfig:
    """Generic location-first retriever for RU-conditioned EvidenceUnit recall."""

    max_candidates: int = 120
    max_stage_candidates: int = 120
    scope_match_threshold: float = 0.12
    target_match_threshold: float = 0.45
    aspect_match_threshold: float = 0.30
    operation_match_threshold: float = 0.70
    semantic_match_threshold: float = 0.18
    min_score: float = 0.10
    include_match_evidence: bool = True
    use_embedding_semantic: bool = True


@dataclass
class LayeredRetrievalResult:
    scope_hits: list[EvidenceRetrievalHit]
    lexical_hits: list[EvidenceRetrievalHit]
    semantic_hits: list[EvidenceRetrievalHit]
    ranked_hits: list[EvidenceRetrievalHit]


class LayeredEvidenceRetriever:
    """
    Location-first candidate generator.

    The retriever does not create a new semantic object from RequestUnit. It
    treats RequestUnit as the query context and scores each EvidenceUnit through
    four generic signals: structural scope, target anchor, edit operation, and
    semantic similarity. Explicit location narrows the candidate pool when it is
    observable; otherwise retrieval falls back to full-document scoring.
    """

    def __init__(
        self,
        config: LayeredEvidenceRetrieverConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.config = config or LayeredEvidenceRetrieverConfig()
        self.embedding_model = embedding_model

    def retrieve(self, request_unit: CoreRequestUnit, evidence_index: EvidenceIndex) -> LayeredRetrievalResult:
        terms_by_slot = self._terms_by_slot(request_unit, evidence_index)
        edit_terms = operation_edit_terms(request_unit.action.operations)
        all_units = self._candidate_pool(evidence_index)

        scope_hits = self._scope_hits(request_unit, evidence_index, all_units, terms_by_slot, edit_terms)
        scoped_units = [hit.evidence_unit for hit in scope_hits if hit.slot_scores.get("location", 0.0) >= self.config.scope_match_threshold]
        has_explicit_scope = bool(request_unit.location.location_explicit)
        candidate_units = scoped_units if has_explicit_scope and scoped_units else all_units
        scoped_ids = {unit.evidence_id for unit in scoped_units}

        lexical_hits: list[EvidenceRetrievalHit] = []
        semantic_hits: list[EvidenceRetrievalHit] = []
        ranked_hits: list[EvidenceRetrievalHit] = []
        semantic_queries = self._semantic_queries(request_unit, terms_by_slot)

        for evidence_unit in candidate_units:
            hit = self._score_candidate(
                request_unit=request_unit,
                evidence_index=evidence_index,
                evidence_unit=evidence_unit,
                terms_by_slot=terms_by_slot,
                edit_terms=edit_terms,
                semantic_queries=semantic_queries,
                within_scope=evidence_unit.evidence_id in scoped_ids,
                scope_is_explicit=has_explicit_scope,
            )
            if hit.slot_scores.get("target", 0.0) >= self.config.target_match_threshold or hit.slot_scores.get(
                "operation", 0.0
            ) >= self.config.operation_match_threshold:
                lexical_hits.append(hit)
            if hit.slot_scores.get("semantic", 0.0) >= self.config.semantic_match_threshold:
                semantic_hits.append(hit)
            if hit.score >= self.config.min_score and self._has_enough_evidence_signal(hit, has_explicit_scope):
                ranked_hits.append(hit)

        scope_hits.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        lexical_hits.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        semantic_hits.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        ranked_hits.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        return LayeredRetrievalResult(
            scope_hits=scope_hits[: self.config.max_stage_candidates],
            lexical_hits=lexical_hits[: self.config.max_stage_candidates],
            semantic_hits=semantic_hits[: self.config.max_stage_candidates],
            ranked_hits=ranked_hits[: self.config.max_candidates],
        )

    def _candidate_pool(self, evidence_index: EvidenceIndex) -> list[EvidenceUnit]:
        units = list(evidence_index.evidence_units)
        if not self.config.include_match_evidence:
            non_match = [unit for unit in units if unit.edit_type.lower() not in {"match", "matched"}]
            if non_match:
                return non_match
        return units

    def _terms_by_slot(self, request_unit: CoreRequestUnit, evidence_index: EvidenceIndex) -> dict[str, list[str]]:
        terms_by_slot = expanded_slot_terms(request_unit)
        terms_by_slot["location"] = unique_keep_order(
            [
                *terms_by_slot.get("location", []),
                *section_title_aliases_from_index(terms_by_slot.get("location", []), evidence_index.evidence_units),
            ]
        )
        return terms_by_slot

    def _scope_hits(
        self,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        evidence_units: Iterable[EvidenceUnit],
        terms_by_slot: dict[str, list[str]],
        edit_terms: list[str],
    ) -> list[EvidenceRetrievalHit]:
        if not terms_by_slot.get("location"):
            return []
        hits: list[EvidenceRetrievalHit] = []
        for evidence_unit in evidence_units:
            location_score = self._anchor_score(
                evidence_index,
                evidence_unit,
                terms_by_slot.get("location", []),
                evidence_anchor_fields("location"),
            )
            if location_score < self.config.scope_match_threshold:
                continue
            operation_score = edit_similarity(evidence_unit.edit_type, edit_terms) if edit_terms else 0.0
            source_score = max(0.0, min(1.0, evidence_unit.score))
            score = min(1.0, 0.72 * location_score + 0.18 * operation_score + 0.10 * source_score)
            covered_slots = ["location"]
            if operation_score >= self.config.operation_match_threshold:
                covered_slots.append("operation")
            hits.append(
                EvidenceRetrievalHit(
                    evidence_unit=evidence_unit,
                    score=round(score, 6),
                    channel="layered_scope",
                    covered_slots=covered_slots,
                    slot_scores={
                        "location": round(location_score, 6),
                        "operation": round(operation_score, 6),
                        "source_score": round(source_score, 6),
                    },
                    channel_scores={"layered_scope": round(score, 6)},
                    notes=["layered_scope_recall"],
                )
            )
        return hits

    def _score_candidate(
        self,
        *,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        evidence_unit: EvidenceUnit,
        terms_by_slot: dict[str, list[str]],
        edit_terms: list[str],
        semantic_queries: list[str],
        within_scope: bool,
        scope_is_explicit: bool,
    ) -> EvidenceRetrievalHit:
        target_score = self._anchor_score(
            evidence_index,
            evidence_unit,
            terms_by_slot.get("target", []),
            evidence_anchor_fields("target"),
        )
        aspect_score = self._anchor_score(
            evidence_index,
            evidence_unit,
            terms_by_slot.get("aspect", []),
            fields_for_slot("aspect", request_unit.action.operations),
        )
        location_score = self._anchor_score(
            evidence_index,
            evidence_unit,
            terms_by_slot.get("location", []),
            evidence_anchor_fields("location"),
        )
        operation_score = edit_similarity(evidence_unit.edit_type, edit_terms) if edit_terms else 0.0
        semantic_score = self._semantic_score(
            evidence_index,
            evidence_unit,
            semantic_queries,
            request_unit.action.operations,
            grounding_score=max(target_score, aspect_score),
        )
        source_score = max(0.0, min(1.0, evidence_unit.score))
        notes = [
            "layered_location_target_operation_semantic",
            "within_explicit_scope" if within_scope and scope_is_explicit else "full_document_or_soft_scope",
        ]

        if scope_is_explicit:
            score = min(
                1.0,
                0.30 * location_score
                + 0.30 * target_score
                + 0.18 * semantic_score
                + 0.14 * operation_score
                + 0.05 * aspect_score
                + 0.03 * source_score,
            )
        else:
            score = min(
                1.0,
                0.36 * target_score
                + 0.30 * semantic_score
                + 0.16 * operation_score
                + 0.10 * location_score
                + 0.05 * aspect_score
                + 0.03 * source_score,
            )
        if within_scope:
            score = min(1.0, score + 0.08)

        if edit_terms and evidence_unit.edit_type.lower() in {"match", "matched"}:
            # A matched EU can be relevant as counter-evidence ("this requested
            # part still did not change"), but it should not outrank observable
            # add/rewrite/delete/move evidence for a change request.
            score *= 0.78
            notes.append("match_evidence_counter_candidate")

        covered_slots: list[str] = []
        if target_score >= self.config.target_match_threshold:
            covered_slots.append("target")
        if aspect_score >= self.config.aspect_match_threshold:
            covered_slots.append("aspect")
        if location_score >= self.config.scope_match_threshold:
            covered_slots.append("location")
        if operation_score >= self.config.operation_match_threshold:
            covered_slots.append("operation")

        return EvidenceRetrievalHit(
            evidence_unit=evidence_unit,
            score=round(score, 6),
            channel="layered_rank",
            covered_slots=covered_slots,
            slot_scores={
                "target": round(target_score, 6),
                "aspect": round(aspect_score, 6),
                "location": round(location_score, 6),
                "operation": round(operation_score, 6),
                "semantic": round(semantic_score, 6),
                "source_score": round(source_score, 6),
            },
            channel_scores={"layered_rank": round(score, 6)},
            notes=notes,
        )

    def _has_enough_evidence_signal(self, hit: EvidenceRetrievalHit, scope_is_explicit: bool) -> bool:
        slots = set(hit.covered_slots)
        semantic_score = hit.slot_scores.get("semantic", 0.0)
        if hit.evidence_unit.edit_type.lower() in {"match", "matched"}:
            return "target" in slots
        if slots == {"operation"}:
            return semantic_score >= 0.70
        if scope_is_explicit and "location" in slots:
            return bool(slots & {"target", "aspect"}) or semantic_score >= self.config.semantic_match_threshold
        if "target" in slots:
            return True
        if semantic_score >= self.config.semantic_match_threshold and slots & {"operation", "aspect", "location"}:
            return True
        return len(slots & {"aspect", "location", "operation"}) >= 2

    def _semantic_queries(self, request_unit: CoreRequestUnit, terms_by_slot: dict[str, list[str]]) -> list[str]:
        queries: list[str] = [
            request_unit.request_text,
            " ".join([*terms_by_slot.get("target", []), *terms_by_slot.get("aspect", [])]),
            request_unit.action.suggestion_text,
            request_unit.action.text_source,
            *(request_unit.reasons or []),
            query_text(request_unit),
        ]
        return [query for query in unique_keep_order(queries) if normalize_text(query)]

    def _semantic_score(
        self,
        evidence_index: EvidenceIndex,
        evidence_unit: EvidenceUnit,
        queries: list[str],
        operations: list[str],
        grounding_score: float = 0.0,
    ) -> float:
        if not queries:
            return 0.0
        fields = ["new_text", "old_text"]
        doc_text = evidence_unit.text_for_fields(fields)
        lexical_score = max((evidence_index.score_text(query, evidence_unit, fields) for query in queries), default=0.0)
        if self.embedding_model is None or not self.config.use_embedding_semantic:
            return lexical_score

        embedding_score = max((self._embedding_similarity(query, doc_text) for query in queries), default=0.0)
        if embedding_score <= 0.0:
            return lexical_score

        # Embedding similarity is useful for paraphrase recall, but raw vector
        # scores are not calibrated across requests. Ground it with observable
        # lexical or slot evidence so dense recall cannot dominate by itself.
        grounding = max(0.0, min(1.0, max(lexical_score, grounding_score)))
        if grounding <= 0.0:
            return min(0.35, lexical_score)
        grounded_embedding_score = embedding_score * min(1.0, 0.20 + 0.80 * grounding)
        return max(lexical_score, grounded_embedding_score)

    def _embedding_similarity(self, query: str, document: str) -> float:
        if self.embedding_model is None:
            return 0.0
        query_text_value = normalize_text(query)
        document_text_value = normalize_text(document)
        if not query_text_value or not document_text_value:
            return 0.0
        return max(
            0.0,
            cosine_similarity(
                self.embedding_model.embed(query_text_value),
                self.embedding_model.embed(document_text_value),
            ),
        )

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
