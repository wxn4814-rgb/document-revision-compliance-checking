from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .request_utils import requested_slots
from ..schemas import EvidenceProofCandidate, EvidenceProofSet, EvidenceRetrievalHit


@dataclass
class EvidenceProofSetBuilderConfig:
    min_candidate_score: float = 0.06
    max_candidates: int = 8
    anchor_slots: tuple[str, ...] = ("target", "location")
    max_tail_candidates: int = 2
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
        candidates = [hit for hit in hits if hit.score >= self.config.min_candidate_score]
        candidates = self._prefer_anchor_candidates(candidates, request_slots)
        selected = self._select_minimal_cover(candidates, request_slots, limit)
        covered = {slot for candidate in selected for slot in candidate.covered_slots}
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
                "selection=anchor_first_minimal_slot_cover_then_score",
            ],
        )

    def _prefer_anchor_candidates(
        self,
        candidates: Sequence[EvidenceRetrievalHit],
        requested_slots: Sequence[str],
    ) -> list[EvidenceRetrievalHit]:
        requested = set(requested_slots)
        if "target" in requested:
            target_hits = [hit for hit in candidates if "target" in set(hit.covered_slots)]
            if target_hits:
                return target_hits
        if "location" in requested:
            location_hits = [hit for hit in candidates if "location" in set(hit.covered_slots)]
            if location_hits:
                return location_hits
        return list(candidates)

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
                if "target" in requested and not target_available and "target" not in set(hit.covered_slots):
                    continue
                new_slots = set(hit.covered_slots) - covered
                if not new_slots:
                    continue
                new_weight = self._slot_weight(new_slots)
                best_weight = self._slot_weight(best_new_slots)
                if best is None or (new_weight, len(new_slots), hit.score) > (best_weight, len(best_new_slots), best.score):
                    best = hit
                    best_new_slots = new_slots
            if best is None:
                break
            selected.append(best)
            selected_ids.add(best.evidence_unit.evidence_id)
            covered.update(best.covered_slots)

        tail_hits = self._tail_candidates(hits, requested, covered)
        for hit in tail_hits:
            if len(selected) >= limit:
                break
            if hit.evidence_unit.evidence_id in selected_ids:
                continue
            selected.append(hit)
            selected_ids.add(hit.evidence_unit.evidence_id)
        return selected

    def _slot_weight(self, slots: set[str]) -> float:
        return sum(self.slot_weights.get(slot, 1.0) for slot in slots)

    def _tail_candidates(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        requested_slots: set[str],
        covered_slots: set[str],
    ) -> list[EvidenceRetrievalHit]:
        missing_slots = requested_slots - covered_slots
        if requested_slots and (not missing_slots or missing_slots <= {"aspect"}):
            return []

        if "target" in requested_slots and not any("target" in set(hit.covered_slots) for hit in hits):
            return []

        anchor_slots = set(self.config.anchor_slots) & requested_slots
        if anchor_slots:
            anchor_hits = [hit for hit in hits if set(hit.covered_slots) & anchor_slots]
            if anchor_hits:
                return anchor_hits

        if missing_slots:
            missing_hits = [hit for hit in hits if set(hit.covered_slots) & missing_slots]
            return missing_hits[: self.config.max_tail_candidates]

        return []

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
        )
