from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .link_verifier import COUNTER_EVIDENCE, IRRELEVANT, POSITIVE_CHANGE
from .request_utils import requested_slots
from ..schemas import EvidenceProofCandidate, EvidenceProofSet, EvidenceRetrievalHit


@dataclass
class EvidenceProofSetBuilderConfig:
    min_candidate_score: float = 0.06
    max_candidates: int = 8
    anchor_slots: tuple[str, ...] = ("target", "location")
    max_tail_candidates: int = 3
    strong_semantic_fallback_threshold: float = 0.75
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
                "selection=ranked_minimal_slot_cover",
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
                    hit.score,
                ) > (
                    self._relation_weight(best.relation),
                    best_weight,
                    len(best_new_slots),
                    best.score,
                ):
                    best = hit
                    best_new_slots = new_slots
            if best is None:
                break
            selected.append(best)
            selected_ids.add(best.evidence_unit.evidence_id)
            covered.update(best.covered_slots)

        tail_hits = self._tail_candidates(hits, selected_ids, requested, covered)
        for hit in tail_hits:
            tail_target = min(limit, max(1, len(selected)) + self.config.max_tail_candidates)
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

    def _tail_candidates(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        selected_ids: set[str],
        requested_slots: set[str],
        covered_slots: set[str],
    ) -> list[EvidenceRetrievalHit]:
        hard_slots = requested_slots & {"target", "location"}
        if hard_slots and hard_slots <= covered_slots:
            return []

        out: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.evidence_unit.evidence_id in selected_ids:
                continue
            if hit.relation not in {POSITIVE_CHANGE, COUNTER_EVIDENCE, "context_only", "unverified"}:
                continue
            hit_slots = set(hit.covered_slots)
            new_slots = hit_slots - covered_slots
            if not (hit_slots & {"target", "aspect"}) and new_slots <= {"operation"}:
                continue
            out.append(hit)
            if len(out) >= self.config.max_tail_candidates:
                break
        return out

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
