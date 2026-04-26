from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .link_verifier import CONTEXT_ONLY, COUNTER_EVIDENCE, DIRECT_POSITIVE, IRRELEVANT, PARTIAL_POSITIVE
from .request_utils import has_precise_location, query_text, requested_slots
from ..schemas import EvidenceRetrievalHit, RelevantEvidenceCandidate, RelevantEvidenceSet
from ..text import normalize_text, token_overlap


@dataclass
class RelevantEvidenceSelectorConfig:
    """Select final relevant EvidenceUnits for the downstream ComplianceGate."""

    min_candidate_score: float = 0.06
    max_relevant_evidence: int = 12
    min_direct_confidence: float = 0.46
    min_partial_confidence: float = 0.34
    min_context_confidence: float = 0.58
    min_context_group_support: float = 0.58
    min_contextual_change_confidence: float = 0.60
    min_precise_location_support: float = 0.35


class RelevantEvidenceSelector:
    """
    Convert pairwise-verified RU-EU links into a compact relevant evidence set.

    Relation labels from Qwen remain internal ranking signals. The public output
    is only the selected EvidenceUnits, because compliance judgement belongs to
    the ComplianceGate rather than the retrieval layer.
    """

    def __init__(self, config: RelevantEvidenceSelectorConfig | None = None) -> None:
        self.config = config or RelevantEvidenceSelectorConfig()

    def build(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
        request_id: str | None = None,
        limit: int | None = None,
    ) -> RelevantEvidenceSet:
        requested = requested_slots(request_unit)
        candidates = [
            hit
            for hit in hits
            if hit.score >= self.config.min_candidate_score and hit.relation != IRRELEVANT
        ]

        decisive_hits = [hit for hit in candidates if self._is_decisive_relevant(request_unit, hit)]
        context_hits = self._select_context(request_unit, candidates, decisive_hits)
        selected_hits = self._dedupe_keep_order([*decisive_hits, *context_hits])
        selected_hits = self._drop_low_value_unchanged_hits(request_unit, selected_hits)
        selected_hits = self._drop_broad_scope_noise(request_unit, selected_hits)
        selected_hits = self._limit_weak_context_hits(request_unit, selected_hits)
        selected_hits = self._compact_to_sufficient_evidence(request_unit, selected_hits)
        selected_hits = self._compact_same_group_hits(request_unit, selected_hits)
        selected_hits.sort(key=self._rank_key, reverse=True)

        max_total = max(1, limit) if limit is not None else self.config.max_relevant_evidence
        selected_hits = selected_hits[:max_total]
        relevant_evidence = [self._to_candidate(hit, requested) for hit in selected_hits]

        covered = {slot for candidate in relevant_evidence for slot in candidate.covered_slots}
        coverage = {slot: slot in covered for slot in requested}
        missing_slots = [slot for slot in requested if slot not in covered]

        return RelevantEvidenceSet(
            request_id=request_id or request_unit.request_text[:48] or "request_unit",
            request_text=request_unit.request_text,
            relevant_evidence=relevant_evidence,
            coverage=coverage,
            missing_slots=missing_slots,
            notes=[
                f"requested_slots={','.join(requested)}",
                "retrieval_boundary=evidence_relevance_only",
                "selection=compact_relevant_evidence",
                "compliance_judgement=not_performed",
            ],
        )

    def _is_decisive_relevant(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> bool:
        confidence = self._pairwise_score(hit)
        if hit.relation == DIRECT_POSITIVE and confidence < self.config.min_direct_confidence:
            return False
        if hit.relation in {PARTIAL_POSITIVE, COUNTER_EVIDENCE} and confidence < self.config.min_partial_confidence:
            return False
        if hit.relation not in {DIRECT_POSITIVE, PARTIAL_POSITIVE, COUNTER_EVIDENCE}:
            return False
        if not self._has_core_content_match(hit):
            if not self._is_precise_scope_change_candidate(request_unit, hit):
                return False
        if hit.relation == DIRECT_POSITIVE:
            return self._has_observed_change(hit)
        if hit.relation == COUNTER_EVIDENCE:
            # Counter-evidence often only covers the target: it proves that the
            # requested content still survives or did not change. Do not require
            # operation/location slots here; the ComplianceGate decides whether
            # the counter-evidence means non-compliance.
            if self._request_has_explicit_location(request_unit) and not self._has_location_match(hit):
                return False
            return self._has_supporting_match(hit) or self._contains_request_content_term(request_unit, hit)
        return self._has_supporting_match(hit)

    def _select_context(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
        decisive_hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        selected_ids = {hit.evidence_unit.evidence_id for hit in decisive_hits}
        contexts: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.evidence_unit.evidence_id in selected_ids:
                continue
            if hit.relation == PARTIAL_POSITIVE and not decisive_hits and self._is_precise_standalone_support(request_unit, hit):
                contexts.append(hit)
                continue
            if hit.relation != CONTEXT_ONLY:
                continue
            if self._pairwise_score(hit) < self.config.min_context_confidence:
                continue
            if self._is_contextual_change_evidence(request_unit, hit, decisive_hits):
                contexts.append(hit)
                continue
            if not decisive_hits:
                if self._is_standalone_context(request_unit, hit):
                    contexts.append(hit)
                continue
            if self._group_support_score(hit, decisive_hits) < self.config.min_context_group_support:
                continue
            if not (self._has_core_content_match(hit) or self._evidence_role(hit) in {"parent_context", "child_detail", "same_group_context"}):
                continue
            contexts.append(hit)
        contexts.sort(key=self._rank_key, reverse=True)
        return contexts

    def _is_standalone_context(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> bool:
        pairwise_score = self._pairwise_score(hit)
        if pairwise_score < 0.78:
            return False
        if has_precise_location(request_unit) and self._precise_location_support(hit) >= self.config.min_precise_location_support:
            if pairwise_score >= 0.84:
                return True
        if not self._has_observed_change(hit):
            return False
        slots = set(hit.covered_slots)
        return bool(
            {"target", "operation"} <= slots
            or {"location", "operation"} <= slots
            or {"target", "location"} <= slots
            or (self._contains_request_content_term(request_unit, hit) and slots & {"location", "operation"})
        )

    def _is_contextual_change_evidence(
        self,
        request_unit: CoreRequestUnit,
        hit: EvidenceRetrievalHit,
        decisive_hits: Sequence[EvidenceRetrievalHit],
    ) -> bool:
        """Keep high-confidence changed context that Qwen did not mark direct.

        This covers generic cases like "add an explanation/motivation at this
        location": the exact target phrase may not be repeated, but a changed EU
        with matching location and operation is still useful evidence for the
        downstream ComplianceGate.
        """

        if self._request_is_title_scoped(request_unit):
            if normalize_text(hit.evidence_unit.alignment_type).lower() != "section":
                return False
            if not self._contains_request_content_term(request_unit, hit, include_path=False):
                return False
            return False
        if self._pairwise_score(hit) < self.config.min_contextual_change_confidence:
            return False
        if not self._has_observed_change(hit):
            return False
        slots = set(hit.covered_slots)
        if {"location", "operation"} <= slots:
            return True
        return bool(decisive_hits and self._group_support_score(hit, decisive_hits) >= self.config.min_context_group_support)

    def _drop_low_value_unchanged_hits(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        out: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if self._is_low_value_unchanged_hit(request_unit, hit):
                continue
            out.append(hit)
        return out

    def _drop_broad_scope_noise(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        if not has_precise_location(request_unit):
            return list(hits)
        precise_hits = [
            hit
            for hit in hits
            if self._precise_location_support(hit) >= self.config.min_precise_location_support
        ]
        if not precise_hits:
            return list(hits)
        precise_groups = {
            self._block_group_key(hit)
            for hit in precise_hits
            if self._block_group_key(hit)
        }
        out: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if self._is_broad_scope_noise(request_unit, hit, precise_groups):
                continue
            out.append(hit)
        return out

    def _is_low_value_unchanged_hit(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> bool:
        """Drop unchanged location-only noise while preserving true counters.

        Unchanged evidence is valuable when it contains the requested content
        that still survives. It is usually noise when it only shares a structural
        scope, lacks operation/aspect coverage, and contains none of the request's
        concrete content terms.
        """

        if self._has_observed_change(hit):
            return False
        if self._is_precise_standalone_support(request_unit, hit):
            return False
        if hit.relation not in {COUNTER_EVIDENCE, CONTEXT_ONLY}:
            return False
        slots = set(hit.covered_slots)
        if slots & {"aspect", "operation"}:
            return False
        if self._contains_request_content_term(request_unit, hit, include_path=False):
            return False
        return bool(slots & {"location", "target"})

    def _limit_weak_context_hits(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        strong: list[EvidenceRetrievalHit] = []
        weak_contexts: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if self._is_weak_context_hit(request_unit, hit):
                weak_contexts.append(hit)
            else:
                strong.append(hit)
        if not weak_contexts:
            return list(hits)
        has_changed_positive = any(
            hit.relation in {DIRECT_POSITIVE, PARTIAL_POSITIVE}
            and self._has_observed_change(hit)
            and bool(set(hit.covered_slots) & {"aspect", "operation"})
            for hit in strong
        )
        if has_changed_positive:
            return strong
        weak_contexts.sort(key=self._rank_key, reverse=True)
        return [*strong, *weak_contexts[:1]]

    def _compact_to_sufficient_evidence(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        """Prefer the smallest strong evidence group over broad same-scope noise."""

        primary_group = self._primary_changed_group(hits)
        out: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.relation == DIRECT_POSITIVE:
                out.append(hit)
                continue
            if hit.relation == COUNTER_EVIDENCE:
                if primary_group and self._block_group_key(hit) != primary_group:
                    continue
                out.append(hit)
                continue
            if self._contains_request_content_term(request_unit, hit, include_path=False):
                if primary_group and self._block_group_key(hit) != primary_group and self._pairwise_score(hit) < 0.90:
                    continue
                out.append(hit)
                continue
            if primary_group and self._block_group_key(hit) == primary_group:
                out.append(hit)
                continue
            if not primary_group and hit.relation == PARTIAL_POSITIVE:
                out.append(hit)
        if not out:
            out.extend(self._standalone_precise_support_group(request_unit, hits))
        return out

    def _compact_same_group_hits(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        grouped: dict[str, list[EvidenceRetrievalHit]] = {}
        order: list[str] = []
        for hit in hits:
            key = self._block_group_key(hit)
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(hit)

        out: list[EvidenceRetrievalHit] = []
        for key in order:
            group = grouped[key]
            if len(group) <= 2:
                out.extend(group)
                continue
            priority_hits = [
                hit
                for hit in group
                if self._contains_request_content_term(request_unit, hit, include_path=False)
                or self._has_core_content_match(hit)
            ]
            if not priority_hits:
                out.extend(group[:2])
                continue

            keep: list[EvidenceRetrievalHit] = []
            block_hits = [
                hit
                for hit in group
                if normalize_text(hit.evidence_unit.alignment_type).lower() in {"block", "section"}
            ]
            block_hits.sort(key=self._rank_key, reverse=True)
            if block_hits:
                keep.append(block_hits[0])

            detail_hits = [
                hit
                for hit in priority_hits
                if normalize_text(hit.evidence_unit.alignment_type).lower() not in {"block", "section"}
            ]
            detail_hits.sort(key=self._rank_key, reverse=True)
            detail_limit = 2 if len(detail_hits) > 1 else 1
            for hit in detail_hits[:detail_limit]:
                if hit.evidence_unit.evidence_id not in {item.evidence_unit.evidence_id for item in keep}:
                    keep.append(hit)

            if not detail_hits:
                extra_priority = [
                    hit
                    for hit in priority_hits
                    if hit.evidence_unit.evidence_id not in {item.evidence_unit.evidence_id for item in keep}
                ]
                extra_priority.sort(key=self._rank_key, reverse=True)
                if extra_priority:
                    keep.append(extra_priority[0])

            out.extend(self._dedupe_keep_order(keep))
        return out

    def _primary_changed_group(self, hits: Sequence[EvidenceRetrievalHit]) -> str:
        grouped: dict[str, list[EvidenceRetrievalHit]] = {}
        for hit in hits:
            if hit.relation not in {DIRECT_POSITIVE, PARTIAL_POSITIVE}:
                continue
            if not self._has_observed_change(hit):
                continue
            if not (set(hit.covered_slots) & {"aspect", "operation"}):
                continue
            key = self._block_group_key(hit)
            if not key:
                continue
            grouped.setdefault(key, []).append(hit)
        if not grouped:
            return ""
        return max(
            grouped,
            key=lambda key: (
                len(grouped[key]),
                max(self._pairwise_score(hit) for hit in grouped[key]),
                max(hit.score for hit in grouped[key]),
            ),
        )

    def _standalone_precise_support_group(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        candidates = [
            hit
            for hit in hits
            if self._is_precise_standalone_support(request_unit, hit)
        ]
        if not candidates:
            return []
        candidates.sort(key=self._rank_key, reverse=True)
        seed = candidates[0]
        seed_group = self._block_group_key(seed)
        group_hits = [hit for hit in hits if self._block_group_key(hit) == seed_group]
        group_hits.sort(key=self._rank_key, reverse=True)
        return self._dedupe_keep_order(group_hits[:3])

    def _is_weak_context_hit(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> bool:
        if hit.relation != CONTEXT_ONLY:
            return False
        role = self._evidence_role(hit)
        if role in {"parent_context", "child_detail", "same_group_context"}:
            return False
        if self._has_core_content_match(hit) or self._contains_request_content_term(request_unit, hit, include_path=False):
            return False
        return True

    def _to_candidate(self, hit: EvidenceRetrievalHit, requested_slots: Sequence[str]) -> RelevantEvidenceCandidate:
        missing_slots = [slot for slot in requested_slots if slot not in set(hit.covered_slots)]
        notes = list(hit.notes)
        role = self._evidence_role(hit)
        if role:
            notes.append(f"qwen_evidence_role={role}")
        if hit.evidence_unit.old_text and hit.evidence_unit.new_text and hit.evidence_unit.old_text != hit.evidence_unit.new_text:
            notes.append("old_new_contrast_available")
        if missing_slots:
            notes.append(f"missing={','.join(missing_slots)}")
        return RelevantEvidenceCandidate(
            evidence_unit=hit.evidence_unit,
            score=hit.score,
            covered_slots=list(hit.covered_slots),
            missing_slots=missing_slots,
            slot_scores=dict(hit.slot_scores),
            channel_scores=dict(hit.channel_scores),
            notes=sorted(set(notes)),
            relation=hit.relation,
            verifier_scores=dict(hit.verifier_scores),
        )

    def _rank_key(self, hit: EvidenceRetrievalHit) -> tuple:
        return (
            self._relation_weight(hit.relation),
            self._pairwise_score(hit),
            len(set(hit.covered_slots) & {"target", "aspect", "location", "operation"}),
            self._granularity_weight(hit),
            hit.score,
        )

    def _has_core_content_match(self, hit: EvidenceRetrievalHit) -> bool:
        slots = set(hit.covered_slots)
        return (
            "target" in slots
            or "aspect" in slots
            or hit.verifier_scores.get("qwen_target_match", 0.0) >= 1.0
            or hit.verifier_scores.get("qwen_aspect_match", 0.0) >= 1.0
        )

    def _has_supporting_match(self, hit: EvidenceRetrievalHit) -> bool:
        slots = set(hit.covered_slots)
        return (
            bool(slots & {"aspect", "location", "operation"})
            or hit.verifier_scores.get("qwen_aspect_match", 0.0) >= 1.0
            or hit.verifier_scores.get("qwen_location_match", 0.0) >= 1.0
            or hit.verifier_scores.get("qwen_operation_match", 0.0) >= 1.0
        )

    @staticmethod
    def _has_location_match(hit: EvidenceRetrievalHit) -> bool:
        return "location" in set(hit.covered_slots) or hit.verifier_scores.get("qwen_location_match", 0.0) >= 1.0

    @staticmethod
    def _request_has_explicit_location(request_unit: CoreRequestUnit) -> bool:
        return bool(
            normalize_text(request_unit.location.text_source)
            or request_unit.location.location_explicit
            or request_unit.location.location_resolved
        )

    def _is_precise_scope_change_candidate(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> bool:
        if hit.relation not in {DIRECT_POSITIVE, PARTIAL_POSITIVE}:
            return False
        if not has_precise_location(request_unit):
            return False
        if self._precise_location_support(hit) < self.config.min_precise_location_support:
            return False
        if not self._has_observed_change(hit):
            return False
        slots = set(hit.covered_slots)
        if slots & {"operation", "aspect"}:
            return True
        if hit.verifier_scores.get("qwen_operation_match", 0.0) >= 1.0:
            return True
        if hit.verifier_scores.get("qwen_aspect_match", 0.0) >= 1.0:
            return True
        return self._pairwise_score(hit) >= 0.82

    def _is_precise_standalone_support(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> bool:
        if not has_precise_location(request_unit):
            return False
        if hit.relation == COUNTER_EVIDENCE:
            return False
        if self._precise_location_support(hit) < self.config.min_precise_location_support:
            return False
        if self._pairwise_score(hit) < 0.84:
            return False
        return "location" in set(hit.covered_slots)

    def _is_broad_scope_noise(
        self,
        request_unit: CoreRequestUnit,
        hit: EvidenceRetrievalHit,
        precise_groups: set[str],
    ) -> bool:
        if self._precise_location_support(hit) >= self.config.min_precise_location_support:
            return False
        if self._contains_request_content_term(request_unit, hit, include_path=False):
            return False
        if self._block_group_key(hit) in precise_groups:
            return False
        if hit.relation == DIRECT_POSITIVE and self._pairwise_score(hit) >= 0.82 and self._has_observed_change(hit):
            return False
        return "location" in set(hit.covered_slots)

    @staticmethod
    def _precise_location_support(hit: EvidenceRetrievalHit) -> float:
        return max(
            float(hit.slot_scores.get("location_precise", 0.0) or 0.0),
            float(hit.slot_scores.get("location_boundary", 0.0) or 0.0),
            float(hit.slot_scores.get("location_structure", 0.0) or 0.0),
        )

    @staticmethod
    def _request_is_title_scoped(request_unit: CoreRequestUnit) -> bool:
        text = normalize_text(
            " ".join(
                [
                    request_unit.request_text,
                    request_unit.target.text_source or "",
                    request_unit.target.target_explicit or "",
                    request_unit.target.aspect_text or "",
                    request_unit.location.text_source or "",
                    *(request_unit.location.location_explicit or []),
                    *(request_unit.location.location_resolved or []),
                ]
            )
        ).lower()
        return any(marker in text for marker in ["标题", "题名", "heading", "title"])

    def _has_observed_change(self, hit: EvidenceRetrievalHit) -> bool:
        if hit.verifier_scores.get("qwen_observed_change", 0.0) >= 1.0:
            return True
        edit_type = normalize_text(hit.evidence_unit.edit_type).lower()
        return edit_type not in {"match", "matched"} and normalize_text(hit.evidence_unit.old_text) != normalize_text(hit.evidence_unit.new_text)

    @staticmethod
    def _contains_request_content_term(
        request_unit: CoreRequestUnit,
        hit: EvidenceRetrievalHit,
        *,
        include_path: bool = True,
    ) -> bool:
        request_text = query_text(request_unit)
        chunks = [hit.evidence_unit.old_text, hit.evidence_unit.new_text]
        if include_path:
            chunks.extend([*hit.evidence_unit.old_path, *hit.evidence_unit.new_path])
        evidence_text = normalize_text(" ".join(chunks)).lower()
        if not evidence_text:
            return False
        quoted_terms = re.findall(r"[“\"'‘]([^”\"'’]{2,120})[”\"'’]", request_text)
        latin_terms = re.findall(r"[A-Za-z][A-Za-z0-9_./\\-]{2,}", request_text)
        concrete_terms = [*quoted_terms, *latin_terms]
        for phrase in [
            request_unit.target.target_explicit,
            request_unit.target.target_resolved,
            request_unit.target.text_source,
            request_unit.target.aspect_text,
            request_unit.action.suggestion_text,
            *(request_unit.reasons or []),
        ]:
            text = normalize_text(phrase).strip(" “”\"'‘’")
            if 2 <= len(text.replace(" ", "")) <= 80:
                concrete_terms.append(text)
        for term in concrete_terms:
            term = normalize_text(term).strip(" “”\"'‘’").lower()
            compact = term.replace(" ", "")
            if len(compact) < 2:
                continue
            if term in evidence_text or compact in evidence_text.replace(" ", ""):
                return True
        return False

    def _group_support_score(self, hit: EvidenceRetrievalHit, anchors: Sequence[EvidenceRetrievalHit]) -> float:
        if not anchors:
            return 0.0
        scores: list[float] = []
        candidate_text = " ".join([hit.evidence_unit.old_text, hit.evidence_unit.new_text])
        for anchor in anchors:
            if anchor.evidence_unit.evidence_id == hit.evidence_unit.evidence_id:
                continue
            anchor_text = " ".join([anchor.evidence_unit.old_text, anchor.evidence_unit.new_text])
            scores.append(max(token_overlap(candidate_text, anchor_text), self._block_group_overlap(hit, anchor)))
        return max(scores, default=0.0)

    @staticmethod
    def _relation_weight(relation: str) -> float:
        return {
            DIRECT_POSITIVE: 4.0,
            PARTIAL_POSITIVE: 3.0,
            COUNTER_EVIDENCE: 2.6,
            CONTEXT_ONLY: 1.0,
        }.get(relation, 0.0)

    @staticmethod
    def _granularity_weight(hit: EvidenceRetrievalHit) -> float:
        return {
            "span": 3.0,
            "block": 2.0,
            "section": 1.0,
            "multimodal": 1.5,
        }.get(normalize_text(hit.evidence_unit.alignment_type).lower(), 0.0)

    @staticmethod
    def _pairwise_score(hit: EvidenceRetrievalHit) -> float:
        return max(0.0, min(1.0, float(hit.verifier_scores.get("qwen_pairwise_score", hit.score) or 0.0)))

    @staticmethod
    def _evidence_role(hit: EvidenceRetrievalHit) -> str:
        for note in hit.notes:
            text = normalize_text(note)
            if text.startswith("qwen_evidence_role="):
                return text.split("=", 1)[1]
        if hit.relation == DIRECT_POSITIVE:
            return "direct"
        if hit.relation == COUNTER_EVIDENCE:
            return "counter"
        if hit.relation == CONTEXT_ONLY:
            return "background"
        return "background"

    @staticmethod
    def _block_group_overlap(left: EvidenceRetrievalHit, right: EvidenceRetrievalHit) -> float:
        left_blocks = RelevantEvidenceSelector._block_ids(left.evidence_unit.old_id, left.evidence_unit.new_id)
        right_blocks = RelevantEvidenceSelector._block_ids(right.evidence_unit.old_id, right.evidence_unit.new_id)
        if not left_blocks or not right_blocks:
            return 0.0
        return 1.0 if left_blocks & right_blocks else 0.0

    @staticmethod
    def _block_group_key(hit: EvidenceRetrievalHit) -> str:
        blocks = RelevantEvidenceSelector._block_ids(hit.evidence_unit.old_id, hit.evidence_unit.new_id)
        return sorted(blocks)[0] if blocks else hit.evidence_unit.evidence_id

    @staticmethod
    def _block_ids(*values: object) -> set[str]:
        out: set[str] = set()
        for value in values:
            text = str(value or "")
            out.update(match.group(0).lower() for match in re.finditer(r"blk_[0-9]+", text, flags=re.IGNORECASE))
        return out

    @staticmethod
    def _dedupe_keep_order(hits: Sequence[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        out: list[EvidenceRetrievalHit] = []
        seen: set[str] = set()
        for hit in hits:
            evidence_id = hit.evidence_unit.evidence_id
            if evidence_id in seen:
                continue
            out.append(hit)
            seen.add(evidence_id)
        return out
