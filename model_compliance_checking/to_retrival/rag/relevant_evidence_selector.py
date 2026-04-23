from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .link_verifier import CONTEXT_ONLY, COUNTER_EVIDENCE, DIRECT_POSITIVE, IRRELEVANT, PARTIAL_POSITIVE
from .request_utils import requested_slots
from ..schemas import EvidenceRetrievalHit, RelevantEvidenceCandidate, RelevantEvidenceSet
from ..text import normalize_text, token_overlap


@dataclass
class RelevantEvidenceSelectorConfig:
    """Select final relevant EvidenceUnits for the downstream ComplianceGate."""

    min_candidate_score: float = 0.06
    max_relevant_evidence: int = 12
    min_direct_confidence: float = 0.46
    min_partial_confidence: float = 0.34
    min_context_confidence: float = 0.52
    min_context_group_support: float = 0.58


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

        decisive_hits = [hit for hit in candidates if self._is_decisive_relevant(hit)]
        context_hits = self._select_context(candidates, decisive_hits)
        selected_hits = self._dedupe_keep_order([*decisive_hits, *context_hits])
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

    def _is_decisive_relevant(self, hit: EvidenceRetrievalHit) -> bool:
        confidence = self._pairwise_score(hit)
        if hit.relation == DIRECT_POSITIVE and confidence < self.config.min_direct_confidence:
            return False
        if hit.relation in {PARTIAL_POSITIVE, COUNTER_EVIDENCE} and confidence < self.config.min_partial_confidence:
            return False
        if hit.relation not in {DIRECT_POSITIVE, PARTIAL_POSITIVE, COUNTER_EVIDENCE}:
            return False
        if not self._has_core_content_match(hit):
            return False
        if hit.relation == DIRECT_POSITIVE:
            return self._has_observed_change(hit)
        return self._has_supporting_match(hit)

    def _select_context(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        decisive_hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        selected_ids = {hit.evidence_unit.evidence_id for hit in decisive_hits}
        contexts: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.evidence_unit.evidence_id in selected_ids or hit.relation != CONTEXT_ONLY:
                continue
            if self._pairwise_score(hit) < self.config.min_context_confidence:
                continue
            if not decisive_hits:
                if self._is_standalone_context(hit):
                    contexts.append(hit)
                continue
            if self._group_support_score(hit, decisive_hits) < self.config.min_context_group_support:
                continue
            if not (self._has_core_content_match(hit) or self._evidence_role(hit) in {"parent_context", "child_detail", "same_group_context"}):
                continue
            contexts.append(hit)
        contexts.sort(key=self._rank_key, reverse=True)
        return contexts

    def _is_standalone_context(self, hit: EvidenceRetrievalHit) -> bool:
        if self._pairwise_score(hit) < 0.78 or not self._has_observed_change(hit):
            return False
        slots = set(hit.covered_slots)
        return bool(
            {"target", "operation"} <= slots
            or {"location", "operation"} <= slots
            or {"target", "location"} <= slots
        )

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

    def _has_observed_change(self, hit: EvidenceRetrievalHit) -> bool:
        if hit.verifier_scores.get("qwen_observed_change", 0.0) >= 1.0:
            return True
        edit_type = normalize_text(hit.evidence_unit.edit_type).lower()
        return edit_type not in {"match", "matched"} and normalize_text(hit.evidence_unit.old_text) != normalize_text(hit.evidence_unit.new_text)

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
