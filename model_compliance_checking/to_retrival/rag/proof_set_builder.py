from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .link_verifier import CONTEXT_ONLY, COUNTER_EVIDENCE, IRRELEVANT, POSITIVE_CHANGE
from .request_utils import requested_slots
from ..schemas import EvidenceProofCandidate, EvidenceProofSet, EvidenceRetrievalHit
from ..text import token_overlap


@dataclass
class EvidenceProofSetBuilderConfig:
    min_candidate_score: float = 0.06
    max_candidates: int = 4
    anchor_slots: tuple[str, ...] = ("target", "location")
    max_tail_candidates: int = 4
    strong_semantic_fallback_threshold: float = 0.65
    min_tail_pairwise_score: float = 0.42
    min_group_pairwise_score: float = 0.30
    min_group_support: float = 0.58
    slot_weights: dict[str, float] | None = None


class EvidenceProofSetBuilder:
    """Select a compact evidence proof set from fused retrieval hits."""

    def __init__(self, config: EvidenceProofSetBuilderConfig | None = None) -> None:
        self.config = config or EvidenceProofSetBuilderConfig()
        self.slot_weights = self.config.slot_weights or {
            "target": 3.0,
            "location": 2.5,
            "aspect": 1.2,
            "operation": 1.0,
        }

    def build(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
        request_id: str | None = None,
        limit: int | None = None,
    ) -> EvidenceProofSet:
        limit = limit or self.config.max_candidates
        request_slots = requested_slots(request_unit)
        candidates = [
            hit
            for hit in hits
            if hit.score >= self.config.min_candidate_score and hit.relation != IRRELEVANT
        ]
        selected = self._select_minimal_cover(candidates, request_slots, limit)
        covered = {
            slot
            for candidate in selected
            for slot in candidate.covered_slots
        }
        coverage = {slot: slot in covered for slot in request_slots}
        missing_slots = [slot for slot in request_slots if slot not in covered]
        return EvidenceProofSet(
            request_id=request_id or request_unit.request_text[:48] or "request_unit",
            request_text=request_unit.request_text,
            candidates=[
                self._to_proof_candidate(hit, request_slots)
                for hit in selected
            ],
            coverage=coverage,
            missing_slots=missing_slots,
            notes=[
                f"requested_slots={','.join(request_slots)}",
                "retrieval_boundary=evidence_preparation_only",
                "selection=compact_slot_cover_plus_ranked_support",
            ],
        )

    def _select_minimal_cover(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        requested_slots: Sequence[str],
        limit: int,
    ) -> list[EvidenceRetrievalHit]:
        selected: list[EvidenceRetrievalHit] = []
        selected_ids: set[str] = set()
        covered: set[str] = set()
        requested = set(requested_slots)
        target_available = "target" not in requested or any("target" in set(hit.covered_slots) for hit in hits)

        while len(selected) < limit and requested - covered:
            # Aspect is a weak semantic qualifier. Do not add extra evidence only
            # to satisfy aspect if the hard retrieval anchors are already covered.
            if selected and (requested - covered) <= {"aspect"}:
                break

            best = None
            best_new_slots: set[str] = set()
            for hit in hits:
                if hit.evidence_unit.evidence_id in selected_ids:
                    continue
                if "target" in requested and not target_available:
                    fallback_slots = set(hit.covered_slots) & {"aspect", "location", "operation"}
                    has_content_signal = "aspect" in fallback_slots or hit.slot_scores.get(
                        "semantic", 0.0
                    ) >= self.config.strong_semantic_fallback_threshold
                    if not fallback_slots and not has_content_signal:
                        continue
                new_slots = set(hit.covered_slots) - covered
                if not new_slots:
                    continue
                if new_slots <= {"operation"} and not (set(hit.covered_slots) & {"target", "aspect"}):
                    continue
                new_weight = self._slot_weight(new_slots)
                best_weight = self._slot_weight(best_new_slots)
                if best is None or (
                    self._relation_weight(hit.relation),
                    new_weight,
                    len(new_slots),
                    self._pairwise_score(hit),
                    self._granularity_weight(hit),
                    hit.score,
                ) > (
                    self._relation_weight(best.relation),
                    best_weight,
                    len(best_new_slots),
                    self._pairwise_score(best),
                    self._granularity_weight(best),
                    best.score,
                ):
                    best = hit
                    best_new_slots = new_slots
            if best is None:
                break
            selected.append(best)
            selected_ids.add(best.evidence_unit.evidence_id)
            covered.update(best.covered_slots)

        tail_hits = self._tail_candidates(hits, selected, selected_ids, requested, covered)
        tail_target = min(limit, max(1, len(selected)) + self.config.max_tail_candidates)
        for hit in tail_hits:
            if len(selected) >= tail_target:
                break
            selected.append(hit)
            selected_ids.add(hit.evidence_unit.evidence_id)
        return selected

    def _slot_weight(self, slots: set[str]) -> float:
        return sum(self.slot_weights.get(slot, 1.0) for slot in slots)

    def _relation_weight(self, relation: str) -> float:
        return {
            POSITIVE_CHANGE: 3.0,
            COUNTER_EVIDENCE: 2.5,
            "unverified": 1.0,
            "context_only": 0.8,
        }.get(relation, 0.0)

    @staticmethod
    def _granularity_weight(hit: EvidenceRetrievalHit) -> float:
        return {
            "span": 3.0,
            "block": 2.0,
            "section": 1.0,
            "multimodal": 1.5,
        }.get(hit.evidence_unit.alignment_type.lower(), 0.0)

    def _tail_candidates(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        selected_hits: Sequence[EvidenceRetrievalHit],
        selected_ids: set[str],
        requested_slots: set[str],
        covered_slots: set[str],
    ) -> list[EvidenceRetrievalHit]:
        out: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.evidence_unit.evidence_id in selected_ids:
                continue
            if hit.relation not in {POSITIVE_CHANGE, COUNTER_EVIDENCE, "context_only", "unverified"}:
                continue
            hit_slots = set(hit.covered_slots)
            if hit.relation == "context_only" and not (hit_slots & {"target", "aspect"}):
                continue
            new_slots = hit_slots - covered_slots
            group_support = self._group_support_score(hit, selected_hits)
            semantic_signal = max(
                float(hit.slot_scores.get("semantic", 0.0) or 0.0),
                float(hit.slot_scores.get("semantic_recall", 0.0) or 0.0),
            )
            pairwise_score = self._pairwise_score(hit)
            adds_missing_content = bool(new_slots & {"target", "aspect"}) and pairwise_score >= self.config.min_tail_pairwise_score
            is_same_edit_group = (
                group_support >= self.config.min_group_support
                and pairwise_score >= self.config.min_group_pairwise_score
                and (
                    hit.relation != CONTEXT_ONLY
                    or hit.evidence_unit.alignment_type.lower() == "block"
                    or bool(new_slots & {"target", "aspect", "location"})
                )
            )
            is_direct_target_support = (
                "target" in hit_slots
                and hit.relation != CONTEXT_ONLY
                and pairwise_score >= self.config.min_tail_pairwise_score
                and not ("aspect" in requested_slots and "aspect" in covered_slots)
            )
            if not (is_same_edit_group or adds_missing_content or is_direct_target_support):
                continue
            if (
                not (hit_slots & {"target", "aspect", "location"})
                and new_slots <= {"operation"}
                and semantic_signal < self.config.strong_semantic_fallback_threshold
            ):
                continue
            out.append(hit)
        out.sort(
            key=lambda hit: (
                1.0 if self._group_support_score(hit, selected_hits) >= self.config.min_group_support else 0.0,
                self._pairwise_score(hit),
                1.0 if set(hit.covered_slots) & {"target", "aspect"} else 0.0,
                self._relation_weight(hit.relation),
                hit.score,
            ),
            reverse=True,
        )
        return out

    @staticmethod
    def _group_support_score(hit: EvidenceRetrievalHit, selected_hits: Sequence[EvidenceRetrievalHit]) -> float:
        if not selected_hits:
            return 0.0
        selected_positive_hits = [
            selected
            for selected in selected_hits
            if selected.relation in {POSITIVE_CHANGE, CONTEXT_ONLY}
            and selected.evidence_unit.evidence_id != hit.evidence_unit.evidence_id
        ]
        if not selected_positive_hits:
            return 0.0
        candidate_text = " ".join([hit.evidence_unit.old_text, hit.evidence_unit.new_text])
        if not candidate_text.strip():
            return 0.0
        scores: list[float] = []
        for selected in selected_positive_hits:
            selected_text = " ".join([selected.evidence_unit.old_text, selected.evidence_unit.new_text])
            scores.append(max(token_overlap(candidate_text, selected_text), EvidenceProofSetBuilder._block_group_overlap(hit, selected)))
        return max(scores, default=0.0)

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
    def _pairwise_score(hit: EvidenceRetrievalHit) -> float:
        return max(
            0.0,
            min(
                1.0,
                float(
                    hit.verifier_scores.get(
                        "qwen_pairwise_score",
                        hit.score,
                    )
                    or 0.0
                ),
            ),
        )

    def _to_proof_candidate(self, hit: EvidenceRetrievalHit, requested_slots: Sequence[str]) -> EvidenceProofCandidate:
        missing_slots = [slot for slot in requested_slots if slot not in set(hit.covered_slots)]
        notes = list(hit.notes)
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
