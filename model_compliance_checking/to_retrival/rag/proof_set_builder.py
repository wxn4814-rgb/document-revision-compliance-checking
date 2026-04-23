from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .link_verifier import CONTEXT_ONLY, COUNTER_EVIDENCE, DIRECT_POSITIVE, IRRELEVANT, PARTIAL_POSITIVE
from .request_utils import requested_slots
from ..schemas import EvidenceProofCandidate, EvidenceProofSet, EvidenceRetrievalHit
from ..text import normalize_text, token_overlap


@dataclass
class EvidenceProofSetBuilderConfig:
    """Select a compact sufficient evidence set from Qwen-verified RU-EU links."""

    min_candidate_score: float = 0.06
    max_candidates: int = 12
    max_positive_evidence: int = 8
    max_counter_evidence: int = 8
    max_context_evidence: int = 6
    min_direct_confidence: float = 0.46
    min_partial_confidence: float = 0.34
    min_context_confidence: float = 0.30
    min_group_support: float = 0.58


class EvidenceProofSetBuilder:
    """
    Build a compact proof set after pairwise verification.

    The builder assumes Qwen has already decided RU-EU relevance. Its job is to
    organize verified evidence into three evidence roles and keep only a small
    sufficient set for downstream compliance checking.
    """

    def __init__(self, config: EvidenceProofSetBuilderConfig | None = None) -> None:
        self.config = config or EvidenceProofSetBuilderConfig()

    def build(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
        request_id: str | None = None,
        limit: int | None = None,
    ) -> EvidenceProofSet:
        requested = requested_slots(request_unit)
        candidates = [
            hit
            for hit in hits
            if hit.score >= self.config.min_candidate_score and hit.relation != IRRELEVANT
        ]

        positive_hits = self._select_positive(candidates, limit=limit)
        counter_hits = self._select_counter(candidates, positive_hits)
        context_hits = self._select_context(candidates, positive_hits, counter_hits)

        selected = self._dedupe_keep_order([*positive_hits, *counter_hits, *context_hits])
        max_total = max(1, limit) if limit is not None else self.config.max_candidates
        selected = selected[:max_total]

        positive_candidates = [self._to_proof_candidate(hit, requested) for hit in positive_hits if hit in selected]
        counter_candidates = [self._to_proof_candidate(hit, requested) for hit in counter_hits if hit in selected]
        context_candidates = [self._to_proof_candidate(hit, requested) for hit in context_hits if hit in selected]
        all_candidates = [*positive_candidates, *counter_candidates, *context_candidates]

        covered = {slot for candidate in all_candidates for slot in candidate.covered_slots}
        coverage = {slot: slot in covered for slot in requested}
        missing_slots = [slot for slot in requested if slot not in covered]
        groups = self._build_groups(positive_hits, counter_hits, context_hits)

        return EvidenceProofSet(
            request_id=request_id or request_unit.request_text[:48] or "request_unit",
            request_text=request_unit.request_text,
            candidates=all_candidates,
            positive_evidence=positive_candidates,
            counter_evidence=counter_candidates,
            context_evidence=context_candidates,
            evidence_groups=groups,
            coverage=coverage,
            missing_slots=missing_slots,
            notes=[
                f"requested_slots={','.join(requested)}",
                "retrieval_boundary=evidence_preparation_only",
                "selection=compact_sufficient_evidence_set",
                "evidence_buckets=positive,counter,context",
            ],
        )

    def _select_positive(self, hits: Sequence[EvidenceRetrievalHit], limit: int | None) -> list[EvidenceRetrievalHit]:
        cap = max(1, limit or self.config.max_positive_evidence)
        positives = [
            hit
            for hit in hits
            if self._is_decisive_positive(hit)
        ]
        positives.sort(key=self._rank_key, reverse=True)

        selected: list[EvidenceRetrievalHit] = []
        for hit in positives:
            if len(selected) >= cap:
                break
            selected.append(hit)
        if not selected and positives:
            selected.append(positives[0])
        return selected

    def _select_counter(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        positive_hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        counters = [
            hit
            for hit in hits
            if self._is_decisive_counter(hit)
        ]
        counters.sort(key=lambda hit: (self._group_support_score(hit, positive_hits), *self._rank_key(hit)), reverse=True)
        return counters[: self.config.max_counter_evidence]

    def _select_context(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        positive_hits: Sequence[EvidenceRetrievalHit],
        counter_hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        anchors = [*positive_hits, *counter_hits]
        selected_ids = {hit.evidence_unit.evidence_id for hit in anchors}
        contexts: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.evidence_unit.evidence_id in selected_ids or hit.relation != CONTEXT_ONLY:
                continue
            confidence = self._pairwise_score(hit)
            role = self._evidence_role(hit)
            group_support = self._group_support_score(hit, anchors)
            useful_role = role in {"parent_context", "child_detail", "same_group_context"}
            adds_core_slot = bool(set(hit.covered_slots) & {"target", "aspect"})
            if confidence < self.config.min_context_confidence:
                continue
            if not anchors:
                if self._is_standalone_context(hit):
                    contexts.append(hit)
                continue
            if not group_support >= self.config.min_group_support:
                continue
            if not (useful_role or adds_core_slot):
                continue
            contexts.append(hit)
        contexts.sort(
            key=lambda hit: (
                1.0 if self._evidence_role(hit) in {"parent_context", "child_detail", "same_group_context"} else 0.0,
                self._group_support_score(hit, anchors),
                self._pairwise_score(hit),
                hit.score,
            ),
            reverse=True,
        )
        return contexts[: self.config.max_context_evidence]

    def _is_decisive_positive(self, hit: EvidenceRetrievalHit) -> bool:
        if hit.relation == DIRECT_POSITIVE and self._pairwise_score(hit) < self.config.min_direct_confidence:
            return False
        if hit.relation == PARTIAL_POSITIVE and self._pairwise_score(hit) < self.config.min_partial_confidence:
            return False
        if hit.relation not in {DIRECT_POSITIVE, PARTIAL_POSITIVE}:
            return False
        if not self._has_observed_change(hit):
            return False
        if not self._has_core_content_match(hit):
            return False
        if hit.relation == PARTIAL_POSITIVE and not self._has_supporting_match(hit):
            return False
        return True

    def _is_decisive_counter(self, hit: EvidenceRetrievalHit) -> bool:
        if hit.relation != COUNTER_EVIDENCE or self._pairwise_score(hit) < self.config.min_partial_confidence:
            return False
        if not self._has_core_content_match(hit):
            return False
        # A target-only unchanged hit is usually too broad. Counter-evidence
        # must also be grounded by the requested scope/aspect/action.
        return self._has_supporting_match(hit)

    def _is_standalone_context(self, hit: EvidenceRetrievalHit) -> bool:
        if self._pairwise_score(hit) < 0.78 or not self._has_observed_change(hit):
            return False
        slots = set(hit.covered_slots)
        has_location_operation = {"location", "operation"} <= slots
        has_target_operation = {"target", "operation"} <= slots
        has_target_location = {"target", "location"} <= slots
        return has_location_operation or has_target_operation or has_target_location

    def _build_groups(
        self,
        positive_hits: Sequence[EvidenceRetrievalHit],
        counter_hits: Sequence[EvidenceRetrievalHit],
        context_hits: Sequence[EvidenceRetrievalHit],
    ) -> list[dict]:
        groups: list[dict] = []
        anchors = list(positive_hits) or list(counter_hits)
        for index, anchor in enumerate(anchors, start=1):
            members = [anchor]
            for hit in [*positive_hits, *counter_hits, *context_hits]:
                if hit.evidence_unit.evidence_id == anchor.evidence_unit.evidence_id:
                    continue
                if self._group_support_score(hit, [anchor]) >= self.config.min_group_support:
                    members.append(hit)
            member_ids = self._dedupe_ids([hit.evidence_unit.evidence_id for hit in members])
            groups.append(
                {
                    "group_id": f"EG-{index}",
                    "anchor_evidence_id": anchor.evidence_unit.evidence_id,
                    "relation": anchor.relation,
                    "evidence_ids": member_ids,
                    "roles": {
                        hit.evidence_unit.evidence_id: self._evidence_role(hit)
                        for hit in members
                    },
                    "covered_slots": self._dedupe_ids(
                        slot
                        for hit in members
                        for slot in hit.covered_slots
                    ),
                }
            )
        return groups

    def _to_proof_candidate(self, hit: EvidenceRetrievalHit, requested_slots: Sequence[str]) -> EvidenceProofCandidate:
        missing_slots = [slot for slot in requested_slots if slot not in set(hit.covered_slots)]
        notes = list(hit.notes)
        role = self._evidence_role(hit)
        if role:
            notes.append(f"evidence_role={role}")
        if hit.evidence_unit.old_text and hit.evidence_unit.new_text and hit.evidence_unit.old_text != hit.evidence_unit.new_text:
            notes.append("old_new_contrast_available")
        if missing_slots:
            notes.append(f"missing={','.join(missing_slots)}")
        return EvidenceProofCandidate(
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

    def _is_redundant_direct(self, hit: EvidenceRetrievalHit, selected: Sequence[EvidenceRetrievalHit]) -> bool:
        for existing in selected:
            if self._same_evidence_group(hit, existing) and set(hit.covered_slots) <= set(existing.covered_slots):
                return self._granularity_weight(hit) <= self._granularity_weight(existing)
        return False

    def _same_evidence_group(self, left: EvidenceRetrievalHit, right: EvidenceRetrievalHit) -> bool:
        if self._block_group_overlap(left, right) >= 1.0:
            return True
        left_text = " ".join([left.evidence_unit.old_text, left.evidence_unit.new_text])
        right_text = " ".join([right.evidence_unit.old_text, right.evidence_unit.new_text])
        return token_overlap(left_text, right_text) >= self.config.min_group_support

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

    def _has_observed_change(self, hit: EvidenceRetrievalHit) -> bool:
        if hit.verifier_scores.get("qwen_observed_change", 0.0) >= 1.0:
            return True
        edit_type = normalize_text(hit.evidence_unit.edit_type).lower()
        return edit_type not in {"match", "matched"} and normalize_text(hit.evidence_unit.old_text) != normalize_text(hit.evidence_unit.new_text)

    @staticmethod
    def _relation_weight(relation: str) -> float:
        return {
            DIRECT_POSITIVE: 4.0,
            PARTIAL_POSITIVE: 3.0,
            COUNTER_EVIDENCE: 2.5,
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
        left_blocks = EvidenceProofSetBuilder._block_ids(left.evidence_unit.old_id, left.evidence_unit.new_id)
        right_blocks = EvidenceProofSetBuilder._block_ids(right.evidence_unit.old_id, right.evidence_unit.new_id)
        if not left_blocks or not right_blocks:
            return 0.0
        return 1.0 if left_blocks & right_blocks else 0.0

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

    @staticmethod
    def _dedupe_ids(values) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for value in values:
            text = str(value or "").strip()
            if not text or text in seen:
                continue
            out.append(text)
            seen.add(text)
        return out
