from __future__ import annotations

import re
from dataclasses import dataclass, replace

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..index import EvidenceIndex
from ..schemas import EvidenceRetrievalHit, EvidenceUnit
from ..text import normalize_text, unique_keep_order
from .embedding import EmbeddingModel, cosine_similarity
from .evidence_vector_index import EvidenceUnitVectorIndex, EvidenceUnitVectorIndexConfig
from .evidence_vectorizer import evidence_family_key
from .multi_view_query import MultiViewQuery, build_multi_view_query

_PROOF_SLOTS = {"target", "aspect", "location", "operation"}


@dataclass
class EvidenceCandidateRetrieverConfig:
    enable_proposition_retrieval: bool = True
    enable_anchor_adaptive_recall: bool = True
    top_k_per_query_view: int = 24
    lexical_top_k_per_slot: int = 32
    lexical_top_k_full_request: int = 32
    structural_top_k: int = 24
    structural_candidates_per_group: int = 3
    max_internal_hits: int = 120
    max_compressed_hits: int = 16
    min_query_view_score: float = 0.045
    family_expansion_top_hits: int = 40
    family_expansion_max_per_seed: int = 5
    compression_mmr_lambda: float = 0.72
    compression_coverage_bonus: float = 0.16
    compression_similarity_penalty: float = 0.22
    compression_protected_top_overall: int = 6
    compression_protected_top_structural: int = 8
    compression_protected_top_per_slot: int = 4
    compression_protected_top_per_alignment: int = 2
    compression_protected_top_target_families: int = 8
    compression_family_companions_per_seed: int = 2
    balanced_anchor_top_k_multiplier: float = 1.5
    balanced_anchor_internal_multiplier: float = 1.5
    balanced_anchor_compressed_multiplier: float = 1.5
    weak_anchor_top_k_multiplier: float = 2.0
    weak_anchor_internal_multiplier: float = 2.0
    weak_anchor_compressed_multiplier: float = 2.0
    weak_anchor_min_score_multiplier: float = 0.75


@dataclass
class EvidenceCandidateRetrievalResult:
    query: MultiViewQuery
    evidence_index: EvidenceUnitVectorIndex
    internal_hits: list[EvidenceRetrievalHit]
    compressed_hits: list[EvidenceRetrievalHit]

    @property
    def ranked_hits(self) -> list[EvidenceRetrievalHit]:
        return self.compressed_hits


@dataclass(frozen=True)
class _LocationScope:
    allowed_ids: frozenset[str]
    seed_ids: frozenset[str]
    anchors: tuple[str, ...]
    reason: str

    @property
    def active(self) -> bool:
        return bool(self.allowed_ids)


@dataclass(frozen=True)
class _AdaptiveRecallBudget:
    top_k_per_query_view: int
    max_internal_hits: int
    max_compressed_hits: int
    min_query_view_score: float


def _adaptive_recall_budget(
    query: MultiViewQuery,
    config: EvidenceCandidateRetrieverConfig,
) -> _AdaptiveRecallBudget:
    top_k = max(1, int(config.top_k_per_query_view))
    internal = max(1, int(config.max_internal_hits))
    compressed = max(1, int(config.max_compressed_hits))
    min_score = float(config.min_query_view_score)
    if not config.enable_anchor_adaptive_recall:
        return _AdaptiveRecallBudget(
            top_k_per_query_view=top_k,
            max_internal_hits=internal,
            max_compressed_hits=compressed,
            min_query_view_score=min_score,
        )

    mode = query.anchor_profile.retrieval_mode
    if mode == "broad_semantic":
        return _AdaptiveRecallBudget(
            top_k_per_query_view=_scaled_int(top_k, config.weak_anchor_top_k_multiplier),
            max_internal_hits=_scaled_int(internal, config.weak_anchor_internal_multiplier),
            max_compressed_hits=_scaled_int(compressed, config.weak_anchor_compressed_multiplier),
            min_query_view_score=max(0.0, min_score * float(config.weak_anchor_min_score_multiplier)),
        )
    if mode == "balanced_semantic":
        return _AdaptiveRecallBudget(
            top_k_per_query_view=_scaled_int(top_k, config.balanced_anchor_top_k_multiplier),
            max_internal_hits=_scaled_int(internal, config.balanced_anchor_internal_multiplier),
            max_compressed_hits=_scaled_int(compressed, config.balanced_anchor_compressed_multiplier),
            min_query_view_score=min_score,
        )
    return _AdaptiveRecallBudget(
        top_k_per_query_view=top_k,
        max_internal_hits=internal,
        max_compressed_hits=compressed,
        min_query_view_score=min_score,
    )


def _scaled_int(value: int, multiplier: float) -> int:
    return max(1, int(round(float(value) * max(1.0, float(multiplier)))))


class EvidenceCandidateRetriever:
    def __init__(
        self,
        config: EvidenceCandidateRetrieverConfig | None = None,
        *,
        embedding_model: EmbeddingModel | None = None,
        evidence_index_config: EvidenceUnitVectorIndexConfig | None = None,
    ) -> None:
        self.config = config or EvidenceCandidateRetrieverConfig()
        self.embedding_model = embedding_model
        self.evidence_index_config = evidence_index_config or EvidenceUnitVectorIndexConfig()

    def retrieve(self, request_unit: CoreRequestUnit, evidence_index: EvidenceIndex) -> EvidenceCandidateRetrievalResult:
        evidence_units = list(evidence_index.evidence_units)
        query = build_multi_view_query(
            request_unit,
            evidence_units,
            include_evidence_need_views=self.config.enable_proposition_retrieval,
        )
        budget = _adaptive_recall_budget(query, self.config)
        vector_index_config = replace(
            self.evidence_index_config,
            enable_proposition_views=self.config.enable_proposition_retrieval,
        )
        vector_index = EvidenceUnitVectorIndex(evidence_units, vector_index_config)
        location_scope = self._resolve_location_scope(query, evidence_index)
        if location_scope.active and query.anchor_profile.location_strength != "strong":
            location_scope = _LocationScope(
                frozenset(),
                frozenset(),
                tuple(location_scope.anchors),
                "location_scope_disabled_by_non_strong_location_anchor",
            )
        exact_target_ids: set[str] = set()

        by_evidence_id: dict[str, dict] = {}
        for query_view in query.views:
            scored = vector_index.score_query_view(query_view, embedding_model=self.embedding_model)
            for view_match in scored[: max(1, budget.top_k_per_query_view)]:
                if view_match.score < budget.min_query_view_score:
                    continue
                state = self._state_for_unit(by_evidence_id, view_match.evidence_unit)
                self._add_state_score(
                    state,
                    query_view_name=view_match.query_view_name,
                    evidence_view_name=view_match.evidence_view_name,
                    score=float(view_match.score),
                    dense=float(view_match.dense_score),
                    sparse=float(view_match.sparse_score),
                )

        self._add_lexical_safety_net(query, evidence_index, by_evidence_id)
        self._add_structural_location_candidates(query, evidence_index, by_evidence_id)
        self._add_location_scope_candidates(query, evidence_index, by_evidence_id, location_scope)
        exact_target_ids = self._add_exact_target_candidates(query, evidence_index, by_evidence_id)
        if location_scope.active:
            by_evidence_id = {
                evidence_id: state
                for evidence_id, state in by_evidence_id.items()
                if evidence_id in location_scope.allowed_ids or evidence_id in exact_target_ids
            }

        internal_hits = [self._to_hit(query, state, evidence_index, budget) for state in by_evidence_id.values()]
        internal_hits.sort(key=self._rank_key, reverse=True)
        internal_hits = self._expand_same_family(query, evidence_index, internal_hits)
        if location_scope.active:
            internal_hits = [
                hit
                for hit in internal_hits
                if hit.evidence_unit.evidence_id in location_scope.allowed_ids
                or hit.evidence_unit.evidence_id in exact_target_ids
            ]
        internal_hits.sort(key=self._rank_key, reverse=True)
        internal_hits = internal_hits[: max(1, budget.max_internal_hits)]
        compressed_hits = self._compress_hits(query, vector_index, internal_hits, limit=budget.max_compressed_hits)
        return EvidenceCandidateRetrievalResult(
            query=query,
            evidence_index=vector_index,
            internal_hits=internal_hits,
            compressed_hits=compressed_hits,
        )

    def _add_lexical_safety_net(
        self,
        query: MultiViewQuery,
        evidence_index: EvidenceIndex,
        by_evidence_id: dict[str, dict],
    ) -> None:
        lexical_jobs: list[tuple[str, str, list[str], int]] = [
            (
                "lexical_full_request",
                query.request_text,
                ["new_text", "old_text", "new_path", "old_path"],
                max(0, self.config.lexical_top_k_full_request),
            )
        ]
        for slot in query.requested_slots:
            if slot not in _PROOF_SLOTS:
                continue
            terms = query.slot_terms.get(slot, []) or []
            if not terms:
                continue
            fields = ["new_text", "old_text"]
            if slot == "location":
                fields = ["new_path", "old_path", "new_text", "old_text"]
            lexical_jobs.append(
                (
                    f"lexical_{slot}",
                    " ".join(unique_keep_order(terms)),
                    fields,
                    max(0, self.config.lexical_top_k_per_slot),
                )
            )

        for view_name, query_text, fields, limit in lexical_jobs:
            clean_query = normalize_text(query_text)
            if not clean_query or limit <= 0:
                continue
            scored = [
                (unit, evidence_index.score_text(clean_query, unit, fields))
                for unit in evidence_index.evidence_units
            ]
            scored.sort(key=lambda item: (item[1], float(item[0].score or 0.0)), reverse=True)
            for unit, score in scored[:limit]:
                if score < self.config.min_query_view_score:
                    continue
                state = self._state_for_unit(by_evidence_id, unit)
                self._add_state_score(
                    state,
                    query_view_name=view_name,
                    evidence_view_name="lexical",
                    score=float(score),
                    dense=0.0,
                    sparse=float(score),
                )

    def _add_structural_location_candidates(
        self,
        query: MultiViewQuery,
        evidence_index: EvidenceIndex,
        by_evidence_id: dict[str, dict],
    ) -> None:
        if self.config.structural_top_k <= 0:
            return
        descriptors = set(query.location_descriptor_terms or ())
        if not (query.boundary_hint or descriptors & {"paragraph", "sentence", "title"}):
            return
        anchors = _locator_anchor_terms(query)
        if not anchors:
            return

        candidates: list[tuple[EvidenceUnit, float, str]] = []
        if "title" in descriptors:
            for unit in evidence_index.evidence_units:
                if normalize_text(unit.alignment_type).lower() != "section":
                    continue
                if _section_key_matches(_section_group_key(unit), anchors) or _text_matches_any_anchor(
                    normalize_text(" ".join([unit.old_text, unit.new_text, *unit.old_path, *unit.new_path])),
                    anchors,
                ):
                    candidates.append((unit, 0.98, "structural_title"))

        target_alignment = "span" if "sentence" in descriptors and "paragraph" not in descriptors else "block"
        groups = _group_units_by_section(evidence_index.evidence_units, alignment_type=target_alignment)
        matched_groups = [
            (group_key, units)
            for group_key, units in groups.items()
            if _section_key_matches(group_key, anchors)
        ]
        if matched_groups:
            min_depth = min(len(group_key) for group_key, _ in matched_groups)
            matched_groups = [
                (group_key, units)
                for group_key, units in matched_groups
                if len(group_key) == min_depth
            ]
        for group_key, units in matched_groups:
            ranked_units = sorted(units, key=_unit_position)
            if query.boundary_hint == "end":
                selected_units = list(reversed(ranked_units))[: max(1, self.config.structural_candidates_per_group)]
                reason = "structural_section_end"
            elif query.boundary_hint == "start":
                selected_units = ranked_units[: max(1, self.config.structural_candidates_per_group)]
                reason = "structural_section_start"
            else:
                selected_units = ranked_units[: max(1, self.config.structural_candidates_per_group)]
                reason = "structural_section_scope"
            for unit in selected_units:
                candidates.append((unit, 1.0, reason))

        added = 0
        seen: set[str] = set()
        for unit, score, reason in candidates:
            if unit.evidence_id in seen:
                continue
            seen.add(unit.evidence_id)
            state = self._state_for_unit(by_evidence_id, unit)
            self._add_state_score(
                state,
                query_view_name="structural_location",
                evidence_view_name=reason,
                score=float(score),
                dense=0.0,
                sparse=float(score),
            )
            state["notes"].append(f"structure_group={'/'.join(_section_group_key(unit))}")
            state["notes"].append(f"structure_position={_unit_position(unit)}")
            added += 1
            if added >= self.config.structural_top_k:
                break

    def _resolve_location_scope(
        self,
        query: MultiViewQuery,
        evidence_index: EvidenceIndex,
    ) -> _LocationScope:
        anchors = _locator_anchor_terms(query)
        descriptors = set(query.location_descriptor_terms or ())
        if not anchors:
            return _LocationScope(frozenset(), frozenset(), tuple(), "location_scope_no_anchor")
        if not _location_scope_is_hard(query, evidence_index.evidence_units, anchors):
            return _LocationScope(frozenset(), frozenset(), tuple(anchors), "location_scope_soft_anchor")

        group_matches = _matched_section_groups(evidence_index.evidence_units, anchors)
        if not group_matches:
            return _LocationScope(frozenset(), frozenset(), tuple(anchors), "location_scope_unresolved")

        selected_groups = [group_key for group_key, _ in group_matches]
        if query.boundary_hint or set(query.location_descriptor_terms or ()) & {"paragraph", "sentence"}:
            selected_groups = _with_parent_boundary_groups(query, selected_groups)
        if query.boundary_hint or descriptors & {"paragraph", "sentence"}:
            seed_units = self._boundary_location_seed_units(query, evidence_index.evidence_units, selected_groups)
            reason = "location_scope_boundary"
        elif "title" in descriptors:
            seed_units = [
                unit
                for unit in evidence_index.evidence_units
                if normalize_text(unit.alignment_type).lower() == "section"
                and any(_group_key_in_scope(_section_group_key(unit), group_key) for group_key in selected_groups)
            ]
            reason = "location_scope_title"
        else:
            seed_units = [
                unit
                for unit in evidence_index.evidence_units
                if any(_group_key_in_scope(_section_group_key(unit), group_key) for group_key in selected_groups)
            ]
            reason = "location_scope_section"

        allowed_ids = {unit.evidence_id for unit in seed_units}
        allowed_ids.update(_same_family_ids(evidence_index.evidence_units, allowed_ids))
        if not allowed_ids:
            return _LocationScope(frozenset(), frozenset(), tuple(anchors), "location_scope_empty")
        return _LocationScope(
            allowed_ids=frozenset(allowed_ids),
            seed_ids=frozenset(unit.evidence_id for unit in seed_units),
            anchors=tuple(anchors),
            reason=reason,
        )

    def _boundary_location_seed_units(
        self,
        query: MultiViewQuery,
        evidence_units: list[EvidenceUnit],
        selected_groups: list[tuple[str, ...]],
    ) -> list[EvidenceUnit]:
        descriptors = set(query.location_descriptor_terms or ())
        alignments = ["span"] if "sentence" in descriptors and "paragraph" not in descriptors else ["block"]
        if "sentence" in descriptors and "paragraph" in descriptors:
            alignments = ["block", "span"]

        out: list[EvidenceUnit] = []
        parent_to_child_resolution = _has_parent_to_child_resolution(query)
        for alignment in alignments:
            if query.boundary_hint == "end":
                boundary_limit = 1
            elif query.boundary_hint == "start" and parent_to_child_resolution:
                boundary_limit = 2
            elif query.boundary_hint == "start":
                boundary_limit = max(1, self.config.structural_candidates_per_group)
            else:
                boundary_limit = max(1, self.config.structural_candidates_per_group)
            groups: dict[tuple[str, ...], list[EvidenceUnit]] = {}
            for unit in evidence_units:
                if normalize_text(unit.alignment_type).lower() != alignment:
                    continue
                unit_group = _section_group_key(unit)
                if not any(unit_group == group_key for group_key in selected_groups):
                    continue
                groups.setdefault(unit_group, []).append(unit)
            if not groups:
                for unit in evidence_units:
                    if normalize_text(unit.alignment_type).lower() != alignment:
                        continue
                    unit_group = _section_group_key(unit)
                    if not any(_group_key_in_scope(unit_group, group_key) for group_key in selected_groups):
                        continue
                    groups.setdefault(unit_group, []).append(unit)
            for units in groups.values():
                ranked_units = sorted(units, key=_unit_position)
                if query.boundary_hint == "end":
                    ranked_units = list(reversed(ranked_units))
                out.extend(ranked_units[:boundary_limit])
        return _dedupe_units(out)

    def _add_location_scope_candidates(
        self,
        query: MultiViewQuery,
        evidence_index: EvidenceIndex,
        by_evidence_id: dict[str, dict],
        location_scope: _LocationScope,
    ) -> None:
        if not location_scope.active:
            return
        by_id = {unit.evidence_id: unit for unit in evidence_index.evidence_units}
        for evidence_id in location_scope.allowed_ids:
            unit = by_id.get(evidence_id)
            if unit is None:
                continue
            state = self._state_for_unit(by_evidence_id, unit)
            score = 1.0 if evidence_id in location_scope.seed_ids else 0.86
            self._add_state_score(
                state,
                query_view_name="location_scope_filter",
                evidence_view_name=location_scope.reason,
                score=score,
                dense=0.0,
                sparse=score,
            )
            state["notes"].append("location_hard_filter_pass")
            state["notes"].append(f"location_scope={location_scope.reason}")
            state["notes"].append(f"location_anchors={'|'.join(location_scope.anchors)}")

    def _add_exact_target_candidates(
        self,
        query: MultiViewQuery,
        evidence_index: EvidenceIndex,
        by_evidence_id: dict[str, dict],
    ) -> set[str]:
        terms = _exact_target_terms(query)
        if not terms:
            return set()

        protected_ids: set[str] = set()
        for unit in evidence_index.evidence_units:
            score = _exact_target_score(unit, terms)
            if score <= 0.0:
                continue
            protected_ids.add(unit.evidence_id)
            state = self._state_for_unit(by_evidence_id, unit)
            self._add_state_score(
                state,
                query_view_name="exact_target",
                evidence_view_name="old_new_exact_target",
                score=score,
                dense=0.0,
                sparse=score,
            )
            state["notes"].append("exact_target_protected")
        return protected_ids

    @staticmethod
    def _state_for_unit(by_evidence_id: dict[str, dict], unit: EvidenceUnit) -> dict:
        return by_evidence_id.setdefault(
            unit.evidence_id,
            {
                "evidence_unit": unit,
                "query_view_scores": {},
                "dense": 0.0,
                "sparse": 0.0,
                "notes": [],
                "evidence_view_names": [],
            },
        )

    @staticmethod
    def _add_state_score(
        state: dict,
        *,
        query_view_name: str,
        evidence_view_name: str,
        score: float,
        dense: float,
        sparse: float,
    ) -> None:
        state["query_view_scores"][query_view_name] = max(
            float(state["query_view_scores"].get(query_view_name, 0.0) or 0.0),
            float(score),
        )
        state["dense"] = max(float(state["dense"]), float(dense))
        state["sparse"] = max(float(state["sparse"]), float(sparse))
        state["evidence_view_names"].append(evidence_view_name)
        state["notes"].append(f"query_view={query_view_name}")
        state["notes"].append(f"evidence_view={evidence_view_name}")

    def _expand_same_family(
        self,
        query: MultiViewQuery,
        evidence_index: EvidenceIndex,
        hits: list[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        by_family: dict[str, list[EvidenceUnit]] = {}
        for unit in evidence_index.evidence_units:
            family = evidence_family_key(unit)
            if family:
                by_family.setdefault(family, []).append(unit)

        out = list(hits)
        seen = {hit.evidence_unit.evidence_id for hit in out}
        for seed in hits[: max(0, self.config.family_expansion_top_hits)]:
            family = evidence_family_key(seed.evidence_unit)
            if not family:
                continue
            companions = sorted(
                by_family.get(family, []),
                key=lambda unit: (
                    _alignment_weight(unit),
                    float(unit.score or 0.0),
                ),
                reverse=True,
            )
            added = 0
            for unit in companions:
                if unit.evidence_id in seen:
                    continue
                out.append(self._family_expanded_hit(query, seed, unit, evidence_index))
                seen.add(unit.evidence_id)
                added += 1
                if added >= max(0, self.config.family_expansion_max_per_seed):
                    break
        return out

    def _family_expanded_hit(
        self,
        query: MultiViewQuery,
        seed: EvidenceRetrievalHit,
        unit: EvidenceUnit,
        evidence_index: EvidenceIndex,
    ) -> EvidenceRetrievalHit:
        slot_scores = self._slot_scores(query, unit, evidence_index)
        if "query_view=structural_location" in set(seed.notes) or "query_view=location_scope_filter" in set(seed.notes):
            slot_scores["location"] = max(float(slot_scores.get("location", 0.0) or 0.0), 1.0)
        inherited = 0.78 * float(seed.score)
        alignment_bonus = min(0.08, 0.02 * _alignment_weight(unit))
        score = min(1.0, inherited + alignment_bonus + 0.10 * max(slot_scores.values(), default=0.0))
        covered_slots = [
            slot
            for slot, value in slot_scores.items()
            if slot in _PROOF_SLOTS and value >= self.config.min_query_view_score
        ]
        return EvidenceRetrievalHit(
            evidence_unit=unit,
            score=round(score, 6),
            channel="eu_family_expansion",
            covered_slots=covered_slots,
            slot_scores={slot: round(value, 6) for slot, value in slot_scores.items()},
            channel_scores={
                "family_seed": round(float(seed.score), 6),
                "eu_family_expansion": round(score, 6),
            },
            notes=sorted(
                set(
                    [
                        "same_family_context_expansion",
                        f"family_key={evidence_family_key(unit)}",
                        f"seed_evidence_id={seed.evidence_unit.evidence_id}",
                        *seed.notes,
                    ]
                )
            ),
        )

    def _compress_hits(
        self,
        query: MultiViewQuery,
        evidence_index: EvidenceUnitVectorIndex,
        hits: list[EvidenceRetrievalHit],
        *,
        limit: int | None = None,
    ) -> list[EvidenceRetrievalHit]:
        limit = max(1, int(limit or self.config.max_compressed_hits))
        if len(hits) <= limit:
            return hits
        if self.config.enable_anchor_adaptive_recall and query.anchor_profile.retrieval_mode != "anchored":
            return hits[:limit]

        selected = self._compression_seed_hits(query, hits, limit)
        selected_ids = {hit.evidence_unit.evidence_id for hit in selected}
        covered_query_views: set[str] = set()
        for hit in selected:
            covered_query_views.update(_query_view_names_for_hit(hit))

        query_view_names = {view.name for view in query.views}
        vectors = {
            hit.evidence_unit.evidence_id: evidence_index.representative_vector(hit.evidence_unit, self.embedding_model)
            for hit in hits
        }
        while len(selected) < limit:
            best_hit: EvidenceRetrievalHit | None = None
            best_score: float | None = None
            for hit in hits:
                evidence_id = hit.evidence_unit.evidence_id
                if evidence_id in selected_ids:
                    continue
                view_names = _query_view_names_for_hit(hit)
                coverage_gain = len(view_names - covered_query_views) / max(1, len(query_view_names))
                redundancy = 0.0
                if selected:
                    left = vectors.get(evidence_id) or []
                    redundancy = max(
                        (
                            max(0.0, cosine_similarity(left, vectors.get(existing.evidence_unit.evidence_id) or []))
                            for existing in selected
                        ),
                        default=0.0,
                    )
                family_bonus = 0.04 if _has_selected_family_peer(hit, selected) else 0.0
                objective = (
                    self.config.compression_mmr_lambda * float(hit.score)
                    + self.config.compression_coverage_bonus * coverage_gain
                    + family_bonus
                    - self.config.compression_similarity_penalty * redundancy
                )
                if best_score is None or objective > best_score:
                    best_hit = hit
                    best_score = objective
            if best_hit is None:
                break
            selected.append(best_hit)
            selected_ids.add(best_hit.evidence_unit.evidence_id)
            covered_query_views.update(_query_view_names_for_hit(best_hit))
        return selected

    def _compression_seed_hits(
        self,
        query: MultiViewQuery,
        hits: list[EvidenceRetrievalHit],
        limit: int,
    ) -> list[EvidenceRetrievalHit]:
        selected: list[EvidenceRetrievalHit] = []
        selected_ids: set[str] = set()
        hits_by_family: dict[str, list[EvidenceRetrievalHit]] = {}
        for hit in hits:
            family = evidence_family_key(hit.evidence_unit)
            if family:
                hits_by_family.setdefault(family, []).append(hit)

        def add(hit: EvidenceRetrievalHit, *, include_family: bool = False) -> None:
            if len(selected) >= limit:
                return
            evidence_id = hit.evidence_unit.evidence_id
            if evidence_id in selected_ids:
                return
            selected.append(hit)
            selected_ids.add(evidence_id)
            if include_family:
                add_family_companions(hit)

        def add_family_companions(seed: EvidenceRetrievalHit) -> None:
            family = evidence_family_key(seed.evidence_unit)
            if not family:
                return
            added = 0
            family_hits = sorted(
                hits_by_family.get(family, []),
                key=self._rank_key,
                reverse=True,
            )
            for companion in family_hits:
                if companion.evidence_unit.evidence_id == seed.evidence_unit.evidence_id:
                    continue
                before = len(selected_ids)
                add(companion)
                if len(selected_ids) > before:
                    added += 1
                if added >= max(0, self.config.compression_family_companions_per_seed):
                    break

        def slot_rank(slot: str, hit: EvidenceRetrievalHit) -> tuple[float, ...]:
            return (
                float(hit.slot_scores.get(slot, 0.0) or 0.0),
                float(hit.score),
                _alignment_weight(hit.evidence_unit),
                hit.channel_scores.get("semantic", 0.0),
                hit.channel_scores.get("lexical", 0.0),
            )

        protected_top_overall = max(
            max(0, self.config.compression_protected_top_overall),
            min(limit, max(1, self.config.max_compressed_hits)),
        )
        for hit in hits[:protected_top_overall]:
            add(hit)

        structural_hits = [
            hit for hit in hits
            if "query_view=structural_location" in set(hit.notes)
        ]
        for hit in structural_hits[: max(0, self.config.compression_protected_top_structural)]:
            add(hit, include_family=True)

        if "target" in query.requested_slots:
            best_by_family: dict[str, EvidenceRetrievalHit] = {}
            for hit in hits:
                if float(hit.slot_scores.get("target", 0.0) or 0.0) < self.config.min_query_view_score:
                    continue
                family = evidence_family_key(hit.evidence_unit) or f"id:{hit.evidence_unit.evidence_id}"
                current = best_by_family.get(family)
                if current is None or slot_rank("target", hit) > slot_rank("target", current):
                    best_by_family[family] = hit
            target_family_heads = sorted(
                best_by_family.values(),
                key=lambda hit: slot_rank("target", hit),
                reverse=True,
            )
            for hit in target_family_heads[: max(0, self.config.compression_protected_top_target_families)]:
                add(hit, include_family=True)

        for slot in query.requested_slots:
            if slot not in _PROOF_SLOTS:
                continue
            ranked = sorted(
                hits,
                key=lambda hit: slot_rank(slot, hit),
                reverse=True,
            )
            added = 0
            for hit in ranked:
                if float(hit.slot_scores.get(slot, 0.0) or 0.0) < self.config.min_query_view_score:
                    break
                before = len(selected_ids)
                add(hit, include_family=(slot == "target"))
                if len(selected_ids) > before:
                    added += 1
                if added >= max(0, self.config.compression_protected_top_per_slot):
                    break

        for alignment in ["block", "span", "section", "multimodal"]:
            ranked = [
                hit for hit in hits
                if normalize_text(hit.evidence_unit.alignment_type).lower() == alignment
            ]
            added = 0
            for hit in ranked:
                before = len(selected_ids)
                add(hit)
                if len(selected_ids) > before:
                    added += 1
                if added >= max(0, self.config.compression_protected_top_per_alignment):
                    break
        return selected

    def _to_hit(
        self,
        query: MultiViewQuery,
        state: dict,
        evidence_index: EvidenceIndex,
        budget: _AdaptiveRecallBudget | None = None,
    ) -> EvidenceRetrievalHit:
        unit = state["evidence_unit"]
        query_view_scores = dict(state["query_view_scores"])
        weighted_scores = [
            (float(score), _query_view_weight(view_name, query))
            for view_name, score in query_view_scores.items()
        ]
        weight_sum = sum(weight for _, weight in weighted_scores) or 1.0
        base_score = sum(score * weight for score, weight in weighted_scores) / weight_sum
        coverage_ratio = len(query_view_scores) / max(1, len(query.views))
        slot_scores = self._slot_scores(query, unit, evidence_index)
        if "query_view=structural_location" in set(state["notes"]) or "query_view=location_scope_filter" in set(state["notes"]):
            slot_scores["location"] = max(float(slot_scores.get("location", 0.0) or 0.0), 1.0)
        if "exact_target_protected" in set(state["notes"]):
            slot_scores["target"] = max(float(slot_scores.get("target", 0.0) or 0.0), 1.0)
        requested_values = [
            float(slot_scores.get(slot, 0.0) or 0.0)
            for slot in query.requested_slots
            if slot in _PROOF_SLOTS
        ]
        slot_alignment = sum(requested_values) / len(requested_values) if requested_values else 0.0
        source_score = max(0.0, min(1.0, float(unit.score or 0.0)))
        final_score = min(1.0, 0.58 * base_score + 0.27 * slot_alignment + 0.10 * coverage_ratio + 0.05 * source_score)
        covered_slots = [
            slot
            for slot, value in slot_scores.items()
            if slot in _PROOF_SLOTS and value >= self.config.min_query_view_score
        ]
        notes = sorted(
            set(
                [
                    "retrieval=eu_multi_vector_index",
                    *state["notes"],
                    f"query_view_coverage={len(query_view_scores)}",
                    f"evidence_view_coverage={len(set(state['evidence_view_names']))}",
                    f"family_key={evidence_family_key(unit)}" if evidence_family_key(unit) else "",
                    f"retrieval_mode={query.anchor_profile.retrieval_mode}",
                    f"target_anchor_strength={query.anchor_profile.target_strength}",
                    f"location_anchor_strength={query.anchor_profile.location_strength}",
                    f"target_anchor_score={query.anchor_profile.target_score}",
                    f"location_anchor_score={query.anchor_profile.location_score}",
                    f"adaptive_top_k_per_query_view={budget.top_k_per_query_view}" if budget else "",
                    f"adaptive_max_internal_hits={budget.max_internal_hits}" if budget else "",
                    f"adaptive_max_compressed_hits={budget.max_compressed_hits}" if budget else "",
                ]
            )
            - {""}
        )
        return EvidenceRetrievalHit(
            evidence_unit=unit,
            score=round(final_score, 6),
            channel="eu_hybrid_recall",
            covered_slots=covered_slots,
            slot_scores={slot: round(value, 6) for slot, value in slot_scores.items()},
            channel_scores={
                "semantic": round(float(state["dense"]), 6),
                "lexical": round(float(state["sparse"]), 6),
                "multi_vector": round(base_score, 6),
                "slot_alignment": round(slot_alignment, 6),
                "source_score": round(source_score, 6),
                "eu_hybrid_recall": round(final_score, 6),
            },
            notes=notes,
        )

    def _slot_scores(
        self,
        query: MultiViewQuery,
        unit: EvidenceUnit,
        evidence_index: EvidenceIndex,
    ) -> dict[str, float]:
        slot_scores: dict[str, float] = {}
        for slot in _PROOF_SLOTS:
            terms = list(query.slot_terms.get(slot, []) or [])
            fields = ["new_text", "old_text"]
            if slot == "location":
                fields = ["new_path", "old_path", "new_text", "old_text"]
            lexical = self._slot_lexical_score(unit, terms, evidence_index, fields=fields)
            if slot == "operation":
                lexical = max(lexical, self._operation_support(query, unit))
            slot_scores[slot] = round(lexical, 6)
        return slot_scores

    def _slot_lexical_score(
        self,
        unit: EvidenceUnit,
        terms: list[str],
        evidence_index: EvidenceIndex,
        *,
        fields: list[str],
    ) -> float:
        clean_terms = unique_keep_order(terms)
        if not clean_terms:
            return 0.0
        field_text = normalize_text(evidence_index.text_for_fields(unit, fields)).replace(" ", "")
        best = 0.0
        for term in clean_terms:
            compact = normalize_text(term).replace(" ", "")
            if len(compact) < 2:
                continue
            if compact in field_text:
                return 1.0
            best = max(best, evidence_index.coverage([term], unit, fields))
            best = max(best, _char_ngram_overlap(compact, field_text))
        return round(best, 6)

    @staticmethod
    def _operation_support(query: MultiViewQuery, unit: EvidenceUnit) -> float:
        if not query.operation_terms:
            return 0.0
        actual = normalize_text(unit.edit_type).lower()
        if not actual:
            return 0.0
        expected = {normalize_text(term).lower() for term in query.operation_terms}
        if actual in expected:
            return 1.0
        rewrite_family = {"rewrite", "modified", "renamed", "split", "merge", "regroup"}
        if actual in rewrite_family and expected & rewrite_family:
            return 0.72
        if actual in {"match", "matched"} and normalize_text(unit.old_text) != normalize_text(unit.new_text):
            if expected & (rewrite_family | {"add", "added", "delete", "deleted"}):
                return 0.78
        return 0.0

    @staticmethod
    def _rank_key(hit: EvidenceRetrievalHit) -> tuple[float, ...]:
        return (
            hit.score,
            len(set(hit.covered_slots)),
            _alignment_weight(hit.evidence_unit),
            hit.channel_scores.get("semantic", 0.0),
            hit.channel_scores.get("lexical", 0.0),
            hit.slot_scores.get("target", 0.0),
            hit.slot_scores.get("location", 0.0),
        )


def _query_view_weight(view_name: str, query: MultiViewQuery) -> float:
    for view in query.views:
        if view.name == view_name:
            return float(view.weight)
    return 1.0


def _query_view_names_for_hit(hit: EvidenceRetrievalHit) -> set[str]:
    return {
        note.split("=", 1)[1]
        for note in hit.notes
        if note.startswith("query_view=") and "=" in note
    }


def _has_selected_family_peer(hit: EvidenceRetrievalHit, selected: list[EvidenceRetrievalHit]) -> bool:
    family = evidence_family_key(hit.evidence_unit)
    if not family:
        return False
    return any(evidence_family_key(item.evidence_unit) == family for item in selected)


def _alignment_weight(unit: EvidenceUnit) -> float:
    return {
        "span": 3.0,
        "block": 2.4,
        "multimodal": 1.8,
        "section": 1.2,
    }.get(normalize_text(unit.alignment_type).lower(), 0.0)


def _char_ngram_overlap(term: str, text: str) -> float:
    if len(term) < 2 or len(text) < 2:
        return 0.0
    term_ngrams = {term[index : index + 2] for index in range(len(term) - 1)}
    if not term_ngrams:
        return 0.0
    text_ngrams = {text[index : index + 2] for index in range(len(text) - 1)}
    return len(term_ngrams & text_ngrams) / max(1, len(term_ngrams))


def _exact_target_terms(query: MultiViewQuery) -> list[str]:
    allow_short_delete_target = bool({"delete", "deleted"} & {normalize_text(term).lower() for term in query.operation_terms})
    terms = [
        *query.target_terms,
        *query.slot_terms.get("target", []),
        *query.quoted_terms,
    ]
    out: list[str] = []
    for term in unique_keep_order(terms):
        compact = normalize_text(term).replace(" ", "")
        if not _is_exact_target_term(compact, allow_short_delete_target=allow_short_delete_target):
            continue
        out.append(term)
    return unique_keep_order(out)


def _is_exact_target_term(compact: str, *, allow_short_delete_target: bool = False) -> bool:
    if allow_short_delete_target and _is_short_delete_target_term(compact):
        return True
    if len(compact) < 4:
        return False
    if re.search(r"[：:；;，,。.!！？?（）()\[\]{}<>《》\"'“”‘’]", compact):
        return True
    if re.search(r"[A-Za-z0-9_/\-]{3,}", compact):
        return True
    return len(compact) >= 6


def _is_short_delete_target_term(compact: str) -> bool:
    if not compact or len(compact) > 3:
        return False
    if re.fullmatch(r"[A-Za-z0-9]", compact):
        return True
    if re.fullmatch(r"[\u0370-\u03FF\U0001D400-\U0001D7FF][\u2080-\u2089]?", compact):
        return True
    if len(compact) >= 2 and not re.fullmatch(r"\d+(?:\.\d+)*", compact):
        return True
    return False


def _exact_target_score(unit: EvidenceUnit, terms: list[str]) -> float:
    old_raw = normalize_text(unit.old_text)
    new_raw = normalize_text(unit.new_text)
    old_text = old_raw.replace(" ", "")
    new_text = new_raw.replace(" ", "")
    best = 0.0
    for term in terms:
        compact = normalize_text(term).replace(" ", "")
        if not compact:
            continue
        if _is_short_delete_target_term(compact):
            in_old = _contains_short_exact_target(old_raw, compact)
            in_new = _contains_short_exact_target(new_raw, compact)
        else:
            in_old = compact in old_text
            in_new = compact in new_text
        if in_old and not in_new:
            best = max(best, 1.0)
        elif in_old or in_new:
            best = max(best, 0.94)
    return best


def _contains_short_exact_target(text: str, compact: str) -> bool:
    if not text or not compact:
        return False
    if re.fullmatch(r"[A-Za-z0-9]", compact):
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(compact)}(?![A-Za-z0-9])", text))
    return compact in normalize_text(text).replace(" ", "")


def _location_scope_is_hard(
    query: MultiViewQuery,
    evidence_units: list[EvidenceUnit],
    anchors: list[str],
) -> bool:
    if query.boundary_hint:
        return True
    if set(query.location_descriptor_terms or ()) & {"title"}:
        return True

    precise_numbers = _section_numbers_from_terms(list(query.precise_location_terms))
    if precise_numbers:
        return True

    matched_groups = _all_matched_section_groups(evidence_units, anchors)
    if len(matched_groups) != 1:
        return False

    group_key, score = matched_groups[0]
    if score >= 5.0:
        return True
    if score >= 4.4 and len(group_key) >= 2:
        return True
    return False


def _locator_anchor_terms(query: MultiViewQuery) -> list[str]:
    marker_terms = {
        "title",
        "heading",
        "paragraph",
        "sentence",
        "start",
        "end",
        "\u6807\u9898",
        "\u9898\u540d",
        "\u9996\u6bb5",
        "\u9996\u53e5",
        "\u5f00\u5934",
        "\u5f00\u7bc7",
        "\u8d77\u59cb",
        "\u672b\u5c3e",
        "\u7ed3\u5c3e",
        "\u6700\u540e\u4e00\u6bb5",
        "\u6bb5",
        "\u53e5",
    }
    raw_terms = [
        *query.slot_terms.get("location", []),
        *query.precise_location_terms,
    ]
    out: list[str] = []
    for term in unique_keep_order(raw_terms):
        compact = normalize_text(term).replace(" ", "").lower()
        if not compact or compact in marker_terms:
            continue
        if len(compact) == 1 and not compact.isdigit():
            continue
        out.append(term)
    out = unique_keep_order(out)
    preferred_numbers = _most_specific_section_numbers(
        _section_numbers_from_terms(list(query.precise_location_terms))
        or _section_numbers_from_terms(raw_terms)
    )
    if preferred_numbers:
        out = [
            term
            for term in out
            if not _is_irrelevant_numbered_section_anchor(term, preferred_numbers)
        ]
    return unique_keep_order(out)


def _section_numbers_from_terms(terms: list[str]) -> list[str]:
    numbers: list[str] = []
    for term in terms:
        numbers.extend(_section_numbers_from_text(normalize_text(term)))
    return unique_keep_order(numbers)


def _section_numbers_from_text(text: str) -> list[str]:
    return unique_keep_order(match.group(0) for match in re.finditer(r"\d+(?:\.\d+)*", text))


def _most_specific_section_numbers(numbers: list[str]) -> list[str]:
    out: list[str] = []
    for number in numbers:
        if any(other != number and other.startswith(f"{number}.") for other in numbers):
            continue
        out.append(number)
    return unique_keep_order(out)


def _is_irrelevant_numbered_section_anchor(term: str, preferred_numbers: list[str]) -> bool:
    numbers = _section_numbers_from_text(normalize_text(term))
    if not numbers:
        return False
    return not any(number in preferred_numbers for number in numbers)


def _group_units_by_section(evidence_units: list[EvidenceUnit], *, alignment_type: str) -> dict[tuple[str, ...], list[EvidenceUnit]]:
    groups: dict[tuple[str, ...], list[EvidenceUnit]] = {}
    for unit in evidence_units:
        if normalize_text(unit.alignment_type).lower() != alignment_type:
            continue
        key = _section_group_key(unit)
        if not key:
            continue
        groups.setdefault(key, []).append(unit)
    return groups


def _section_group_key(unit: EvidenceUnit) -> tuple[str, ...]:
    paths = [list(unit.new_path or []), list(unit.old_path or [])]
    best: list[str] = []
    for path in paths:
        items = [normalize_text(item) for item in path if normalize_text(item)]
        while items and _looks_like_position_item(items[-1]):
            items.pop()
        if len(items) > len(best):
            best = items
    if best:
        return tuple(best)
    fallback = normalize_text(unit.new_text or unit.old_text)
    return (fallback,) if fallback else ()


def _looks_like_position_item(value: str) -> bool:
    text = normalize_text(value).lower()
    if not text:
        return False
    return bool(re.fullmatch(r"\d+(?:\.\d+)*", text) or re.fullmatch(r"(?:blk|block|spn|span)[_-]?\d+", text))


def _section_key_matches(group_key: tuple[str, ...], anchors: list[str]) -> bool:
    section_text = normalize_text(" ".join(group_key))
    return _text_matches_any_anchor(section_text, anchors)


def _matched_section_groups(evidence_units: list[EvidenceUnit], anchors: list[str]) -> list[tuple[tuple[str, ...], float]]:
    scored = dict(_all_matched_section_groups(evidence_units, anchors))
    if not scored:
        return []

    best_score = max(scored.values())
    best_groups = [
        group_key
        for group_key, score in scored.items()
        if score >= best_score - 1e-9
    ]
    min_depth = min(len(group_key) for group_key in best_groups)
    return [
        (group_key, scored[group_key])
        for group_key in best_groups
        if len(group_key) == min_depth
    ]


def _all_matched_section_groups(evidence_units: list[EvidenceUnit], anchors: list[str]) -> list[tuple[tuple[str, ...], float]]:
    scored: dict[tuple[str, ...], float] = {}
    for unit in evidence_units:
        group_key = _section_group_key(unit)
        if not group_key:
            continue
        score = _section_group_match_score(group_key, anchors)
        if score <= 0.0:
            continue
        scored[group_key] = max(score, scored.get(group_key, 0.0))
    return sorted(scored.items(), key=lambda item: (item[1], len(item[0])), reverse=True)


def _section_group_match_score(group_key: tuple[str, ...], anchors: list[str]) -> float:
    best = 0.0
    normalized_items = [normalize_text(item).replace(" ", "").lower() for item in group_key]
    joined = normalize_text(" ".join(group_key)).replace(" ", "").lower()
    leaf = normalized_items[-1] if normalized_items else ""
    for anchor in anchors:
        for compact_anchor in _anchor_match_variants(anchor):
            if not compact_anchor:
                continue
            if compact_anchor in normalized_items:
                item_depth = normalized_items.index(compact_anchor) + 1
                exact_leaf = item_depth == len(normalized_items)
                score = 5.6 if exact_leaf and _contains_section_number(compact_anchor) else 5.0 if exact_leaf else 4.4
                best = max(best, score)
                continue
            if _is_dotted_section_number(compact_anchor) and leaf.startswith(compact_anchor):
                prefix_score = 4.8 if _is_pure_dotted_section_number(compact_anchor) else 5.4
                best = max(best, prefix_score)
                continue
            if leaf and (compact_anchor in leaf or leaf in compact_anchor):
                best = max(best, 3.4)
                continue
            if compact_anchor in joined or joined in compact_anchor:
                best = max(best, 2.4)
                continue
            if re.fullmatch(r"\d+(?:\.\d+)*", compact_anchor) and re.search(
                rf"(^|[^0-9.]){re.escape(compact_anchor)}(?:[^0-9.]|$)",
                joined,
            ):
                best = max(best, 2.0 + 0.1 * compact_anchor.count("."))
    return best


def _contains_section_number(text: str) -> bool:
    return bool(re.search(r"\d+(?:\.\d+)*", text))


def _is_dotted_section_number(text: str) -> bool:
    return bool(re.search(r"\d+(?:\.\d+)+", text))


def _is_pure_dotted_section_number(text: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:\.\d+)+", text))


def _anchor_match_variants(anchor: str) -> list[str]:
    text = normalize_text(anchor).strip(" \"'“”‘’.,，。;；:：[]【】")
    if not text:
        return []
    variants = [text]
    stripped = re.sub(
        r"(?:一节|本节|该节|这一节|此节)?(?:首句|首段|第一句|第一段|最后一段|末段|末尾|结尾|开头|开篇|起始)$",
        "",
        text,
    ).strip(" \"'“”‘’.,，。;；:：[]【】")
    if stripped and stripped != text:
        variants.append(stripped)
    variants.extend(match.group(1) for match in re.finditer(r"(?:第\s*)?(\d+(?:\.\d+)*)\s*(?:节|章|小节)", text))
    return unique_keep_order([normalize_text(item).replace(" ", "").lower() for item in variants if normalize_text(item)])


def _group_key_in_scope(unit_group: tuple[str, ...], scope_group: tuple[str, ...]) -> bool:
    if not unit_group or not scope_group or len(unit_group) < len(scope_group):
        return False
    return unit_group[: len(scope_group)] == scope_group


def _with_parent_boundary_groups(
    query: MultiViewQuery,
    selected_groups: list[tuple[str, ...]],
) -> list[tuple[str, ...]]:
    if not _has_parent_to_child_resolution(query):
        return selected_groups
    out = list(selected_groups)
    for group_key in selected_groups:
        if len(group_key) > 1:
            out.append(group_key[:-1])
    deduped: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for group_key in out:
        if group_key in seen:
            continue
        deduped.append(group_key)
        seen.add(group_key)
    return deduped


def _has_parent_to_child_resolution(query: MultiViewQuery) -> bool:
    raw_numbers = _section_numbers_from_terms(list(query.precise_location_terms))
    preferred_numbers = _most_specific_section_numbers(raw_numbers)
    return any(
        parent != child and child.startswith(f"{parent}.")
        for parent in raw_numbers
        for child in preferred_numbers
    )


def _same_family_ids(evidence_units: list[EvidenceUnit], seed_ids: set[str]) -> set[str]:
    seed_families = {
        evidence_family_key(unit)
        for unit in evidence_units
        if unit.evidence_id in seed_ids and evidence_family_key(unit)
    }
    if not seed_families:
        return set()
    return {
        unit.evidence_id
        for unit in evidence_units
        if evidence_family_key(unit) in seed_families
    }


def _dedupe_units(units: list[EvidenceUnit]) -> list[EvidenceUnit]:
    out: list[EvidenceUnit] = []
    seen: set[str] = set()
    for unit in units:
        if unit.evidence_id in seen:
            continue
        out.append(unit)
        seen.add(unit.evidence_id)
    return out


def _text_matches_any_anchor(text: str, anchors: list[str]) -> bool:
    compact_text = normalize_text(text).replace(" ", "").lower()
    if not compact_text:
        return False
    for anchor in anchors:
        compact_anchor = normalize_text(anchor).replace(" ", "").lower()
        if not compact_anchor:
            continue
        if compact_anchor in compact_text or compact_text in compact_anchor:
            return True
        if re.fullmatch(r"\d+(?:\.\d+)*", compact_anchor) and re.search(
            rf"(^|[^0-9.]){re.escape(compact_anchor)}(?:[^0-9.]|$)",
            compact_text,
        ):
            return True
    return False


def _unit_position(unit: EvidenceUnit) -> int:
    values = [*unit.new_path, *unit.old_path, unit.new_id, unit.old_id]
    for value in reversed(values):
        text = normalize_text(value).lower()
        if not text:
            continue
        exact_number = re.fullmatch(r"(\d+)", text)
        if exact_number:
            return int(exact_number.group(1))
        block_number = re.fullmatch(r"(?:blk|block|spn|span)[_-]?(\d+)", text)
        if block_number:
            return int(block_number.group(1))
    return 10**9
