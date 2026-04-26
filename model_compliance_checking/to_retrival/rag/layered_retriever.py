from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..index import EvidenceIndex
from ..schemas import EvidenceRetrievalHit, EvidenceUnit
from ..text import normalize_text, unique_keep_order
from .embedding import EmbeddingModel
from .embedding import cosine_similarity
from .request_utils import (
    edit_similarity,
    evidence_anchor_fields,
    expand_retrieval_terms,
    expanded_slot_terms,
    fields_for_slot,
    explicit_location_terms,
    location_descriptor_terms,
    operation_edit_terms,
    precise_location_terms,
    query_text,
    resolved_location_terms,
    scope_location_terms,
    section_title_aliases_from_index,
)


@dataclass
class LayeredEvidenceRetrieverConfig:
    """Generic location-first retriever for RU-conditioned EvidenceUnit recall."""

    max_candidates: int = 24
    max_stage_candidates: int = 24
    max_scope_hits: int = 18
    max_lexical_hits: int = 18
    max_semantic_hits: int = 12
    max_global_fallback_hits: int = 6
    max_match_backfill_hits: int = 4
    min_primary_ranked_hits: int = 6
    scope_match_threshold: float = 0.12
    target_match_threshold: float = 0.45
    aspect_match_threshold: float = 0.30
    operation_match_threshold: float = 0.70
    semantic_match_threshold: float = 0.18
    semantic_recall_threshold: float = 0.26
    strong_semantic_recall_threshold: float = 0.50
    precise_location_operation_threshold: float = 0.45
    global_fallback_semantic_threshold: float = 0.44
    min_score: float = 0.10
    include_match_evidence: bool = False
    use_embedding_semantic: bool = True


@dataclass
class LayeredRetrievalResult:
    scope_hits: list[EvidenceRetrievalHit]
    lexical_hits: list[EvidenceRetrievalHit]
    semantic_hits: list[EvidenceRetrievalHit]
    ranked_hits: list[EvidenceRetrievalHit]


@dataclass
class _LocationScopeState:
    broad_scores: dict[str, float]
    precise_anchor_scores: dict[str, float]
    boundary_scores: dict[str, float]
    precise_active: bool
    has_precise_request: bool
    explicit_anchor_present: bool


class LayeredEvidenceRetriever:
    """
    High-recall candidate generator.

    The retriever does not create a new semantic object from RequestUnit. It
    treats RequestUnit as the query context and scores each EvidenceUnit through
    four generic signals: structural scope, target anchor, edit operation, and
    semantic similarity. Explicit location is treated as the primary candidate
    space; global fallback is added only when scoped evidence remains thin.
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
        all_units = list(evidence_index.evidence_units)
        changed_units = self._candidate_pool(evidence_index)
        match_units = self._match_candidate_pool(all_units)
        location_scope = self._location_scope_state(request_unit, evidence_index, all_units, terms_by_slot)
        scope_hits = self._scope_hits(
            request_unit,
            evidence_index,
            changed_units,
            terms_by_slot,
            edit_terms,
            location_scope,
        )
        scoped_ids = {
            hit.evidence_unit.evidence_id
            for hit in scope_hits
            if hit.slot_scores.get("location", 0.0) >= self.config.scope_match_threshold
        }
        has_explicit_scope = bool(terms_by_slot.get("location_scope"))
        strict_scope_active = has_explicit_scope and bool(scoped_ids)

        semantic_queries = self._semantic_queries(request_unit, terms_by_slot)
        query_vector_cache: dict[str, list[float]] = {}
        if self.embedding_model is not None and self.config.use_embedding_semantic:
            evidence_index.ensure_document_embeddings(
                self.embedding_model,
                evidence_units=changed_units,
                fields=("new_text", "old_text"),
            )
        changed_hits: list[EvidenceRetrievalHit] = []

        for evidence_unit in changed_units:
            hit = self._score_candidate(
                request_unit=request_unit,
                evidence_index=evidence_index,
                evidence_unit=evidence_unit,
                terms_by_slot=terms_by_slot,
                edit_terms=edit_terms,
                semantic_queries=semantic_queries,
                query_vector_cache=query_vector_cache,
                location_scope=location_scope,
                within_scope=evidence_unit.evidence_id in scoped_ids,
                scope_is_explicit=has_explicit_scope,
            )
            changed_hits.append(hit)

        primary_hits = [
            hit
            for hit in changed_hits
            if not strict_scope_active or hit.evidence_unit.evidence_id in scoped_ids
        ]
        global_fallback_pool = [
            hit
            for hit in changed_hits
            if strict_scope_active and hit.evidence_unit.evidence_id not in scoped_ids
        ]

        scope_hits = self._budget_scope_hits(scope_hits)
        lexical_hits = self._select_route_hits(
            primary_hits,
            route="lexical",
            scope_is_explicit=has_explicit_scope,
            scope_is_precise=location_scope.precise_active,
            limit=self.config.max_lexical_hits,
        )
        semantic_hits = self._select_route_hits(
            primary_hits,
            route="semantic",
            scope_is_explicit=has_explicit_scope,
            scope_is_precise=location_scope.precise_active,
            limit=self.config.max_semantic_hits,
        )
        ranked_hits = self._select_route_hits(
            primary_hits,
            route="ranked",
            scope_is_explicit=has_explicit_scope,
            scope_is_precise=location_scope.precise_active,
            limit=self.config.max_candidates,
        )

        if strict_scope_active and len(ranked_hits) < self.config.min_primary_ranked_hits:
            fallback_hits = self._global_fallback_hits(global_fallback_pool)
            ranked_hits = self._merge_hits(ranked_hits, fallback_hits, limit=self.config.max_candidates)

        if self._should_backfill_match_evidence(request_unit, ranked_hits):
            match_backfill_hits = self._match_backfill_hits(
                request_unit=request_unit,
                evidence_index=evidence_index,
                evidence_units=match_units,
                terms_by_slot=terms_by_slot,
                edit_terms=edit_terms,
                semantic_queries=semantic_queries,
                query_vector_cache=query_vector_cache,
                location_scope=location_scope,
                scoped_ids=scoped_ids,
                scope_is_explicit=has_explicit_scope,
                scope_is_precise=location_scope.precise_active,
            )
            ranked_hits = self._merge_hits(ranked_hits, match_backfill_hits, limit=self.config.max_candidates)

        return LayeredRetrievalResult(
            scope_hits=scope_hits[: self.config.max_scope_hits],
            lexical_hits=lexical_hits[: self.config.max_lexical_hits],
            semantic_hits=semantic_hits[: self.config.max_semantic_hits],
            ranked_hits=ranked_hits[: self.config.max_candidates],
        )

    def _candidate_pool(self, evidence_index: EvidenceIndex) -> list[EvidenceUnit]:
        units = list(evidence_index.evidence_units)
        if not self.config.include_match_evidence:
            non_match = [unit for unit in units if self._observable_edit_type(unit) not in {"match", "matched"}]
            if non_match:
                return non_match
        return units

    def _match_candidate_pool(self, evidence_units: Iterable[EvidenceUnit]) -> list[EvidenceUnit]:
        return [unit for unit in evidence_units if self._observable_edit_type(unit) in {"match", "matched"}]

    def _terms_by_slot(self, request_unit: CoreRequestUnit, evidence_index: EvidenceIndex) -> dict[str, list[str]]:
        terms_by_slot = expanded_slot_terms(request_unit)
        scope_terms = unique_keep_order(expand_retrieval_terms(scope_location_terms(request_unit)))
        resolved_terms = unique_keep_order(expand_retrieval_terms(resolved_location_terms(request_unit)))
        full_location_terms = unique_keep_order(
            [
                *scope_terms,
                *resolved_terms,
            ]
        )
        terms_by_slot["location_scope"] = unique_keep_order(
            [
                *scope_terms,
                *section_title_aliases_from_index(scope_terms, evidence_index.evidence_units),
            ]
        )
        terms_by_slot["location"] = unique_keep_order(
            [
                *full_location_terms,
                *section_title_aliases_from_index(full_location_terms, evidence_index.evidence_units),
            ]
        )
        terms_by_slot["location_explicit"] = unique_keep_order(expand_retrieval_terms(explicit_location_terms(request_unit)))
        terms_by_slot["location_resolved"] = resolved_terms
        terms_by_slot["location_precise"] = unique_keep_order(precise_location_terms(request_unit))
        terms_by_slot["location_descriptor"] = unique_keep_order(location_descriptor_terms(request_unit))
        return terms_by_slot

    def _location_scope_state(
        self,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        evidence_units: Iterable[EvidenceUnit],
        terms_by_slot: dict[str, list[str]],
    ) -> _LocationScopeState:
        broad_scores = {
            evidence_unit.evidence_id: self._anchor_score(
                evidence_index,
                evidence_unit,
                terms_by_slot.get("location_scope", []),
                evidence_anchor_fields("location"),
            )
            for evidence_unit in evidence_units
        }
        precise_anchor_scores = {
            evidence_unit.evidence_id: self._anchor_score(
                evidence_index,
                evidence_unit,
                terms_by_slot.get("location_precise", []),
                evidence_anchor_fields("location"),
            )
            for evidence_unit in evidence_units
        }
        boundary_scores = self._location_boundary_scores(request_unit, evidence_index, evidence_units, terms_by_slot)
        has_precise_request = bool(terms_by_slot.get("location_precise") or terms_by_slot.get("location_descriptor"))
        precise_active = has_precise_request and any(
            max(precise_anchor_scores.get(evidence_unit.evidence_id, 0.0), boundary_scores.get(evidence_unit.evidence_id, 0.0))
            >= self.config.scope_match_threshold
            for evidence_unit in evidence_units
        )
        return _LocationScopeState(
            broad_scores=broad_scores,
            precise_anchor_scores=precise_anchor_scores,
            boundary_scores=boundary_scores,
            precise_active=precise_active,
            has_precise_request=has_precise_request,
            explicit_anchor_present=bool(terms_by_slot.get("location_explicit")),
        )

    def _scope_hits(
        self,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        evidence_units: Iterable[EvidenceUnit],
        terms_by_slot: dict[str, list[str]],
        edit_terms: list[str],
        location_scope: _LocationScopeState,
    ) -> list[EvidenceRetrievalHit]:
        if not terms_by_slot.get("location_scope"):
            return []
        hits: list[EvidenceRetrievalHit] = []
        for evidence_unit in evidence_units:
            observable_edit_type = self._observable_edit_type(evidence_unit)
            raw_location_score = location_scope.broad_scores.get(evidence_unit.evidence_id, 0.0)
            structure_score = self._location_structure_score(
                evidence_unit,
                terms_by_slot.get("location_descriptor", []),
                raw_location_score,
            )
            precise_location_score = max(
                location_scope.precise_anchor_scores.get(evidence_unit.evidence_id, 0.0),
                location_scope.boundary_scores.get(evidence_unit.evidence_id, 0.0),
                structure_score,
            )
            location_score = self._effective_location_score(
                raw_location_score,
                precise_location_score,
                location_scope.precise_active,
                require_scope_anchor=location_scope.explicit_anchor_present,
            )
            if location_score < self.config.scope_match_threshold:
                continue
            operation_score = edit_similarity(observable_edit_type, edit_terms) if edit_terms else 0.0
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
                        "location_raw": round(raw_location_score, 6),
                        "location_precise": round(precise_location_score, 6),
                        "location_boundary": round(location_scope.boundary_scores.get(evidence_unit.evidence_id, 0.0), 6),
                        "location_structure": round(structure_score, 6),
                        "operation": round(operation_score, 6),
                        "source_score": round(source_score, 6),
                    },
                    channel_scores={"layered_scope": round(score, 6)},
                    notes=[
                        "layered_scope_recall",
                        "precise_location_scope_active" if location_scope.precise_active else "broad_location_scope_active",
                        "broad_only_location_match"
                        if location_scope.precise_active and precise_location_score < self.config.scope_match_threshold
                        else "precise_location_match",
                    ],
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
        query_vector_cache: dict[str, list[float]],
        location_scope: _LocationScopeState,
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
        raw_location_score = self._anchor_score(
            evidence_index,
            evidence_unit,
            terms_by_slot.get("location_scope", []),
            evidence_anchor_fields("location"),
        )
        structure_score = self._location_structure_score(
            evidence_unit,
            terms_by_slot.get("location_descriptor", []),
            raw_location_score,
        )
        boundary_score = location_scope.boundary_scores.get(evidence_unit.evidence_id, 0.0)
        precise_location_score = max(
            location_scope.precise_anchor_scores.get(evidence_unit.evidence_id, 0.0),
            boundary_score,
            structure_score,
        )
        location_score = self._effective_location_score(
            raw_location_score,
            precise_location_score,
            location_scope.precise_active,
            require_scope_anchor=location_scope.explicit_anchor_present,
        )
        observable_edit_type = self._observable_edit_type(evidence_unit)
        operation_score = edit_similarity(observable_edit_type, edit_terms) if edit_terms else 0.0
        semantic_recall_score, semantic_rank_score = self._semantic_scores(
            evidence_index,
            evidence_unit,
            semantic_queries,
            query_vector_cache,
            request_unit.action.operations,
            target_score=target_score,
            aspect_score=aspect_score,
            location_score=location_score,
        )
        source_score = max(0.0, min(1.0, evidence_unit.score))
        notes = [
            "layered_location_target_operation_semantic",
            "within_explicit_scope" if within_scope and scope_is_explicit else "full_document_or_soft_scope",
            "location_is_soft_scope",
            "precise_location_scope_active" if location_scope.precise_active else "broad_location_scope_active",
        ]
        if boundary_score > 0.0:
            notes.append("section_boundary_scope")
        if location_scope.precise_active and precise_location_score < self.config.scope_match_threshold and raw_location_score >= self.config.scope_match_threshold:
            notes.append("broad_only_location_match")

        if scope_is_explicit and within_scope:
            score = min(
                1.0,
                0.30 * location_score
                + 0.30 * target_score
                + 0.18 * semantic_rank_score
                + 0.14 * operation_score
                + 0.05 * aspect_score
                + 0.03 * source_score,
            )
        else:
            score = min(
                1.0,
                0.36 * target_score
                + 0.30 * semantic_rank_score
                + 0.16 * operation_score
                + 0.10 * location_score
                + 0.05 * aspect_score
                + 0.03 * source_score,
            )
        if within_scope:
            score = min(1.0, score + 0.08)

        if edit_terms and observable_edit_type in {"match", "matched"}:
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
                "location_raw": round(raw_location_score, 6),
                "location_precise": round(precise_location_score, 6),
                "location_boundary": round(boundary_score, 6),
                "location_structure": round(structure_score, 6),
                "operation": round(operation_score, 6),
                "semantic": round(semantic_rank_score, 6),
                "semantic_recall": round(semantic_recall_score, 6),
                "semantic_rank": round(semantic_rank_score, 6),
                "source_score": round(source_score, 6),
            },
            channel_scores={
                "layered_rank": round(score, 6),
                "semantic_recall": round(semantic_recall_score, 6),
                "semantic_rank": round(semantic_rank_score, 6),
            },
            notes=notes,
        )

    def _has_enough_evidence_signal(
        self,
        hit: EvidenceRetrievalHit,
        scope_is_explicit: bool,
        scope_is_precise: bool = False,
    ) -> bool:
        slots = set(hit.covered_slots)
        semantic_recall_score = hit.slot_scores.get("semantic_recall", hit.slot_scores.get("semantic", 0.0))
        if self._observable_edit_type(hit.evidence_unit) in {"match", "matched"}:
            return "target" in slots
        if slots == {"operation"}:
            return semantic_recall_score >= 0.62
        if scope_is_explicit and "location" in slots:
            if slots & {"target", "aspect"}:
                return True
            if scope_is_precise:
                precise_support = max(
                    hit.slot_scores.get("location_precise", 0.0),
                    hit.slot_scores.get("location_boundary", 0.0),
                    hit.slot_scores.get("location_structure", 0.0),
                )
                if (
                    precise_support >= 0.45
                    and hit.slot_scores.get("operation", 0.0) >= self.config.operation_match_threshold
                    and self._observable_edit_type(hit.evidence_unit) not in {"match", "matched"}
                ):
                    return True
            return semantic_recall_score >= self.config.semantic_recall_threshold
        if "target" in slots:
            return True
        if semantic_recall_score >= self.config.semantic_recall_threshold and slots & {"operation", "aspect", "location"}:
            return True
        if semantic_recall_score >= self.config.strong_semantic_recall_threshold:
            return True
        return len(slots & {"aspect", "location", "operation"}) >= 2

    def _budget_scope_hits(self, hits: Iterable[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        kept = [
            hit
            for hit in hits
            if self._keep_scope_hit(hit)
        ]
        kept.sort(
            key=lambda item: (
                self._precise_location_support(item),
                item.slot_scores.get("operation", 0.0),
                item.slot_scores.get("location", 0.0),
                item.score,
                item.evidence_unit.score,
            ),
            reverse=True,
        )
        return kept[: self.config.max_scope_hits]

    def _keep_scope_hit(self, hit: EvidenceRetrievalHit) -> bool:
        if hit.slot_scores.get("location", 0.0) < self.config.scope_match_threshold:
            return False
        if hit.slot_scores.get("operation", 0.0) >= self.config.operation_match_threshold:
            return True
        return self._precise_location_support(hit) >= self.config.precise_location_operation_threshold

    def _select_route_hits(
        self,
        hits: Iterable[EvidenceRetrievalHit],
        *,
        route: str,
        scope_is_explicit: bool,
        scope_is_precise: bool,
        limit: int,
    ) -> list[EvidenceRetrievalHit]:
        selected: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if route == "lexical":
                if not self._is_lexical_route_candidate(hit):
                    continue
            elif route == "semantic":
                if not self._is_semantic_route_candidate(hit):
                    continue
            elif route == "ranked":
                if hit.score < self.config.min_score:
                    continue
                if not self._has_enough_evidence_signal(hit, scope_is_explicit, scope_is_precise):
                    continue
            else:
                raise ValueError(f"Unsupported route: {route!r}")
            if not self._passes_slot_coverage_gate(hit, allow_semantic_rescue=route == "semantic"):
                continue
            selected.append(hit)
        selected.sort(key=lambda item: self._route_rank_key(route, item), reverse=True)
        return selected[:limit]

    def _is_lexical_route_candidate(self, hit: EvidenceRetrievalHit) -> bool:
        return bool(
            hit.slot_scores.get("target", 0.0) >= self.config.target_match_threshold
            or hit.slot_scores.get("aspect", 0.0) >= self.config.aspect_match_threshold
            or hit.slot_scores.get("operation", 0.0) >= self.config.operation_match_threshold
        )

    def _is_semantic_route_candidate(self, hit: EvidenceRetrievalHit) -> bool:
        return hit.slot_scores.get("semantic_recall", hit.slot_scores.get("semantic", 0.0)) >= self.config.semantic_recall_threshold

    def _passes_slot_coverage_gate(self, hit: EvidenceRetrievalHit, *, allow_semantic_rescue: bool = False) -> bool:
        slots = set(hit.covered_slots)
        semantic_score = hit.slot_scores.get("semantic_recall", hit.slot_scores.get("semantic", 0.0))
        precise_support = self._precise_location_support(hit)
        observable_edit_type = self._observable_edit_type(hit.evidence_unit)

        if observable_edit_type in {"match", "matched"}:
            return "target" in slots
        if {"target", "location"} <= slots:
            return True
        if {"target", "aspect"} <= slots:
            return True
        if {"target", "operation"} <= slots:
            return True
        if {"aspect", "operation"} <= slots:
            return True
        if {"aspect", "location"} <= slots and semantic_score >= self.config.semantic_recall_threshold:
            return True
        if {"location", "operation"} <= slots:
            return (
                precise_support >= self.config.precise_location_operation_threshold
                or semantic_score >= self.config.strong_semantic_recall_threshold
            )
        if "target" in slots and semantic_score >= self.config.strong_semantic_recall_threshold:
            return True
        return bool(
            allow_semantic_rescue
            and semantic_score >= self.config.global_fallback_semantic_threshold
            and slots & {"target", "aspect", "location"}
            and slots & {"aspect", "operation"}
        )

    def _route_rank_key(self, route: str, hit: EvidenceRetrievalHit) -> tuple[float, ...]:
        target_score = hit.slot_scores.get("target", 0.0)
        aspect_score = hit.slot_scores.get("aspect", 0.0)
        location_score = hit.slot_scores.get("location", 0.0)
        operation_score = hit.slot_scores.get("operation", 0.0)
        semantic_score = hit.slot_scores.get("semantic_recall", hit.slot_scores.get("semantic", 0.0))
        precise_support = self._precise_location_support(hit)
        if route == "lexical":
            return (
                min(target_score, location_score),
                max(target_score, aspect_score),
                operation_score,
                precise_support,
                semantic_score,
                hit.score,
                hit.evidence_unit.score,
            )
        if route == "semantic":
            return (
                semantic_score,
                max(target_score, aspect_score),
                location_score,
                operation_score,
                hit.score,
                hit.evidence_unit.score,
            )
        return (
            hit.score,
            max(target_score, aspect_score),
            location_score,
            operation_score,
            semantic_score,
            hit.evidence_unit.score,
        )

    def _global_fallback_hits(self, hits: Iterable[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        selected = [
            self._with_note(hit, "global_fallback_candidate")
            for hit in hits
            if self._passes_global_fallback_gate(hit)
        ]
        selected.sort(
            key=lambda item: (
                max(item.slot_scores.get("target", 0.0), item.slot_scores.get("aspect", 0.0)),
                item.slot_scores.get("semantic_recall", item.slot_scores.get("semantic", 0.0)),
                item.slot_scores.get("operation", 0.0),
                item.score,
                item.evidence_unit.score,
            ),
            reverse=True,
        )
        return selected[: self.config.max_global_fallback_hits]

    def _passes_global_fallback_gate(self, hit: EvidenceRetrievalHit) -> bool:
        slots = set(hit.covered_slots)
        semantic_score = hit.slot_scores.get("semantic_recall", hit.slot_scores.get("semantic", 0.0))
        if {"target", "aspect"} <= slots or {"target", "operation"} <= slots:
            return True
        if {"target", "location"} <= slots and semantic_score >= self.config.semantic_recall_threshold:
            return True
        return bool(
            semantic_score >= self.config.global_fallback_semantic_threshold
            and slots & {"target", "aspect"}
            and slots & {"aspect", "operation"}
        )

    def _should_backfill_match_evidence(
        self,
        request_unit: CoreRequestUnit,
        ranked_hits: Iterable[EvidenceRetrievalHit],
    ) -> bool:
        operations = {normalize_text(item).lower() for item in request_unit.action.operations}
        if "delete" in operations:
            return True
        return not any(True for _ in ranked_hits)

    def _match_backfill_hits(
        self,
        *,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        evidence_units: Iterable[EvidenceUnit],
        terms_by_slot: dict[str, list[str]],
        edit_terms: list[str],
        semantic_queries: list[str],
        query_vector_cache: dict[str, list[float]],
        location_scope: _LocationScopeState,
        scoped_ids: set[str],
        scope_is_explicit: bool,
        scope_is_precise: bool,
    ) -> list[EvidenceRetrievalHit]:
        selected: list[EvidenceRetrievalHit] = []
        for evidence_unit in evidence_units:
            within_scope = not scope_is_explicit or evidence_unit.evidence_id in scoped_ids
            hit = self._score_candidate(
                request_unit=request_unit,
                evidence_index=evidence_index,
                evidence_unit=evidence_unit,
                terms_by_slot=terms_by_slot,
                edit_terms=edit_terms,
                semantic_queries=semantic_queries,
                query_vector_cache=query_vector_cache,
                location_scope=location_scope,
                within_scope=within_scope,
                scope_is_explicit=scope_is_explicit,
            )
            if not self._passes_match_backfill_gate(hit, scope_is_explicit=scope_is_explicit, scope_is_precise=scope_is_precise):
                continue
            selected.append(self._with_note(hit, "match_backfill_candidate"))
        selected.sort(
            key=lambda item: (
                item.slot_scores.get("target", 0.0),
                self._precise_location_support(item),
                item.slot_scores.get("location", 0.0),
                item.score,
                item.evidence_unit.score,
            ),
            reverse=True,
        )
        return selected[: self.config.max_match_backfill_hits]

    def _passes_match_backfill_gate(
        self,
        hit: EvidenceRetrievalHit,
        *,
        scope_is_explicit: bool,
        scope_is_precise: bool,
    ) -> bool:
        if self._observable_edit_type(hit.evidence_unit) not in {"match", "matched"}:
            return False
        if hit.slot_scores.get("target", 0.0) < self.config.target_match_threshold:
            return False
        if scope_is_explicit and hit.slot_scores.get("location", 0.0) < self.config.scope_match_threshold:
            return False
        if scope_is_precise and self._precise_location_support(hit) < self.config.precise_location_operation_threshold:
            return False
        return self._has_enough_evidence_signal(hit, scope_is_explicit, scope_is_precise)

    def _merge_hits(
        self,
        primary_hits: Iterable[EvidenceRetrievalHit],
        extra_hits: Iterable[EvidenceRetrievalHit],
        *,
        limit: int,
    ) -> list[EvidenceRetrievalHit]:
        merged: list[EvidenceRetrievalHit] = []
        seen: set[str] = set()
        for hit in [*primary_hits, *extra_hits]:
            evidence_id = hit.evidence_unit.evidence_id
            if evidence_id in seen:
                continue
            merged.append(hit)
            seen.add(evidence_id)
            if len(merged) >= limit:
                break
        merged.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        return merged[:limit]

    @staticmethod
    def _with_note(hit: EvidenceRetrievalHit, note: str) -> EvidenceRetrievalHit:
        return EvidenceRetrievalHit(
            evidence_unit=hit.evidence_unit,
            score=hit.score,
            channel=hit.channel,
            covered_slots=list(hit.covered_slots),
            slot_scores=dict(hit.slot_scores),
            channel_scores=dict(hit.channel_scores),
            notes=sorted(set([*hit.notes, note])),
            relation=hit.relation,
            verifier_scores=dict(hit.verifier_scores),
        )

    @staticmethod
    def _precise_location_support(hit: EvidenceRetrievalHit) -> float:
        return max(
            hit.slot_scores.get("location_precise", 0.0),
            hit.slot_scores.get("location_boundary", 0.0),
            hit.slot_scores.get("location_structure", 0.0),
        )

    def _semantic_queries(self, request_unit: CoreRequestUnit, terms_by_slot: dict[str, list[str]]) -> list[str]:
        target = " ".join(terms_by_slot.get("target", []))
        aspect = " ".join(terms_by_slot.get("aspect", []))
        location = " ".join(terms_by_slot.get("location", []))
        suggestion = normalize_text(request_unit.action.suggestion_text)
        source = normalize_text(request_unit.action.text_source)
        queries: list[str] = [
            request_unit.request_text,
            query_text(request_unit),
            suggestion,
            source,
            *(request_unit.reasons or []),
        ]
        if target and aspect:
            queries.append(f"{target} {aspect}")
        if target and suggestion:
            queries.append(f"{target} {suggestion}")
        if target and source:
            queries.append(f"{target} {source}")
        if target and location:
            queries.append(f"{location} {target}")
        if aspect and suggestion:
            queries.append(f"{aspect} {suggestion}")
        return [query for query in unique_keep_order(queries) if normalize_text(query)]

    def _location_boundary_scores(
        self,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        evidence_units: Iterable[EvidenceUnit],
        terms_by_slot: dict[str, list[str]],
    ) -> dict[str, float]:
        boundary = self._location_boundary(request_unit)
        if boundary is None or not terms_by_slot.get("location"):
            return {}

        scope_terms = terms_by_slot.get("location_scope", [])
        if not scope_terms:
            return {}

        scoped: list[tuple[float, int, EvidenceUnit]] = []
        section_scoped: list[EvidenceUnit] = []
        for index, evidence_unit in enumerate(evidence_units):
            location_score = self._anchor_score(
                evidence_index,
                evidence_unit,
                scope_terms,
                evidence_anchor_fields("location"),
            )
            if location_score < self.config.scope_match_threshold:
                continue
            if normalize_text(evidence_unit.alignment_type).lower() == "section":
                section_scoped.append(evidence_unit)
                continue
            scoped.append((self._document_position(evidence_unit, fallback=index), index, evidence_unit))
        if not scoped:
            scoped = [
                (self._document_position(evidence_unit, fallback=index), index, evidence_unit)
                for index, evidence_unit in enumerate(section_scoped)
            ]
        if not scoped:
            return {}

        reverse = boundary == "end"
        scoped.sort(key=lambda item: (item[0], item[1]), reverse=reverse)
        size = max(1, len(scoped))
        scores: dict[str, float] = {}
        for rank, (_, _, evidence_unit) in enumerate(scoped):
            # Use a smooth rank prior instead of a hard first-N filter. The
            # first units remain strongly in scope; deeper descendants still
            # can survive through target/semantic evidence, but no longer get
            # the same location credit as the section opening.
            score = 1.0 / (1.0 + rank)
            if rank >= max(4, size // 6):
                score *= 0.35
            scores[evidence_unit.evidence_id] = score
        for evidence_unit in section_scoped:
            scores.setdefault(evidence_unit.evidence_id, 0.12)
        return scores

    @staticmethod
    def _location_boundary(request_unit: CoreRequestUnit) -> str | None:
        text = normalize_text(
            " ".join(
                [
                    request_unit.location.text_source or "",
                    *(request_unit.location.location_explicit or []),
                    *(request_unit.location.location_resolved or []),
                    request_unit.request_text or "",
                ]
            )
        ).lower()
        if not text:
            return None
        start_markers = (
            "\u9996\u53e5",
            "\u9996\u6bb5",
            "\u7b2c\u4e00\u6bb5",
            "\u5f00\u5934",
            "\u5f00\u7bc7",
            "\u8d77\u59cb",
            "一开始",
            "开头",
            "开篇",
            "起始",
            "开始部分",
            "首次出现",
            "first appearance",
            "first occurrence",
            "beginning",
            "opening",
            "at the start",
        )
        end_markers = (
            "\u672b\u5c3e",
            "\u7ed3\u5c3e",
            "\u6700\u540e\u4e00\u6bb5",
            "结尾",
            "末尾",
            "最后",
            "尾部",
            "结束处",
            "conclusion",
            "ending",
            "at the end",
        )
        if any(marker in text for marker in start_markers):
            return "start"
        if any(marker in text for marker in end_markers):
            return "end"
        return None

    @staticmethod
    def _document_position(evidence_unit: EvidenceUnit, fallback: int) -> float:
        block_values: list[float] = []
        plain_values: list[float] = []
        for item in [*evidence_unit.new_path, *evidence_unit.old_path]:
            text = normalize_text(item)
            if not text:
                continue
            block_match = re.search(r"(?:blk_|block_)([0-9]+)$", text, flags=re.IGNORECASE)
            if block_match:
                block_values.append(float(block_match.group(1)))
                continue
            if text.isdigit():
                plain_values.append(float(text))
                continue
            match = re.search(r"(?:段落|第)([0-9]+)$", text, flags=re.IGNORECASE)
            if match:
                plain_values.append(float(match.group(1)))
        if block_values:
            return min(block_values)
        return min(plain_values) if plain_values else float(fallback)

    def _semantic_scores(
        self,
        evidence_index: EvidenceIndex,
        evidence_unit: EvidenceUnit,
        queries: list[str],
        query_vector_cache: dict[str, list[float]],
        operations: list[str],
        target_score: float = 0.0,
        aspect_score: float = 0.0,
        location_score: float = 0.0,
    ) -> tuple[float, float]:
        if not queries:
            return 0.0, 0.0
        lexical_fields = ["new_text", "old_text", "path"]
        embedding_fields = ("new_text", "old_text")
        doc_text = evidence_index.text_for_fields(evidence_unit, embedding_fields)
        lexical_score = max((evidence_index.score_text(query, evidence_unit, lexical_fields) for query in queries), default=0.0)
        if self.embedding_model is None or not self.config.use_embedding_semantic:
            return lexical_score, lexical_score

        document_vector = evidence_index.get_document_embedding(evidence_unit, embedding_fields)
        if document_vector is None:
            document_text = normalize_text(doc_text)
            document_vector = self.embedding_model.embed(document_text) if document_text else []
            evidence_index.set_document_embedding(evidence_unit, document_vector, embedding_fields)

        embedding_score = max(
            (self._embedding_similarity(query, document_vector, query_vector_cache) for query in queries),
            default=0.0,
        )
        if embedding_score <= 0.0:
            return lexical_score, lexical_score

        # Recall is intentionally looser than ranking. It can keep paraphrase
        # candidates, while ranking still grounds dense similarity with
        # observable RU-EU anchors.
        recall_score = max(lexical_score, 0.35 * lexical_score + 0.65 * embedding_score)
        grounding = max(
            lexical_score,
            0.70 * target_score + 0.30 * aspect_score,
            0.50 * location_score,
        )
        rank_factor = max(0.45, min(1.0, 0.20 + 0.80 * grounding))
        rank_score = max(lexical_score, embedding_score * rank_factor)
        return recall_score, rank_score

    def _embedding_similarity(
        self,
        query: str,
        document_vector: list[float],
        query_vector_cache: dict[str, list[float]],
    ) -> float:
        if self.embedding_model is None or not document_vector:
            return 0.0
        query_text_value = normalize_text(query)
        if not query_text_value:
            return 0.0
        query_vector = query_vector_cache.get(query_text_value)
        if query_vector is None:
            query_vector = self.embedding_model.embed(query_text_value)
            query_vector_cache[query_text_value] = query_vector
        return max(
            0.0,
            cosine_similarity(query_vector, document_vector),
        )

    def _anchor_score(self, evidence_index: EvidenceIndex, evidence_unit: EvidenceUnit, terms: list[str], fields: list[str]) -> float:
        clean_terms = unique_keep_order(terms)
        if not clean_terms:
            return 0.0
        return max(evidence_index.coverage([term], evidence_unit, fields) for term in clean_terms)

    @staticmethod
    def _effective_location_score(
        raw_score: float,
        precise_score: float,
        precise_active: bool,
        *,
        require_scope_anchor: bool,
    ) -> float:
        if not precise_active:
            return raw_score
        if require_scope_anchor and raw_score <= 0.0:
            return 0.0
        if precise_score > 0.0:
            return max(precise_score, 0.25 * raw_score)
        return 0.08 * raw_score

    @staticmethod
    def _location_structure_score(
        evidence_unit: EvidenceUnit,
        descriptors: list[str],
        broad_location_score: float,
    ) -> float:
        if broad_location_score <= 0.0 or not descriptors:
            return 0.0
        alignment = normalize_text(evidence_unit.alignment_type).lower()
        if "title" in descriptors and alignment == "section":
            return 1.0
        if "sentence" in descriptors:
            if alignment == "span":
                return 1.0
            if alignment == "block":
                return 0.42
        return 0.0

    @staticmethod
    def _observable_edit_type(evidence_unit: EvidenceUnit) -> str:
        edit_type = normalize_text(evidence_unit.edit_type).lower()
        if edit_type in {"match", "matched"} and normalize_text(evidence_unit.old_text) != normalize_text(evidence_unit.new_text):
            return "rewrite"
        return edit_type

    def _term_score(self, evidence_index: EvidenceIndex, evidence_unit: EvidenceUnit, terms: list[str], fields: list[str]) -> float:
        clean_terms = unique_keep_order(terms)
        if not clean_terms:
            return 0.0
        query = " ".join(clean_terms)
        return max(
            evidence_index.coverage(clean_terms, evidence_unit, fields),
            evidence_index.score_text(query, evidence_unit, fields),
        )
