from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..schemas import EvidenceRetrievalHit


@dataclass
class ReciprocalRankFusionConfig:
    k: int = 60
    max_candidates: int = 96
    channel_weights: dict[str, float] | None = None


class ReciprocalRankFusion:
    """Fuse sparse, dense, and structure retrieval hits with RRF."""

    def __init__(self, config: ReciprocalRankFusionConfig | None = None) -> None:
        self.config = config or ReciprocalRankFusionConfig()
        self.channel_weights = self.config.channel_weights or {
            "sparse": 1.00,
            "dense": 0.35,
            "structure": 0.90,
        }

    def fuse(self, hit_groups: Iterable[list[EvidenceRetrievalHit]]) -> list[EvidenceRetrievalHit]:
        grouped: dict[str, dict] = {}
        for hits in hit_groups:
            for rank, hit in enumerate(sorted(hits, key=lambda item: item.score, reverse=True), start=1):
                evidence_id = hit.evidence_unit.evidence_id
                state = grouped.setdefault(
                    evidence_id,
                    {
                        "evidence_unit": hit.evidence_unit,
                        "rrf": 0.0,
                        "max_score": 0.0,
                        "covered_slots": set(),
                        "slot_scores": {},
                        "channel_scores": {},
                        "notes": [],
                    },
                )
                channel_weight = self.channel_weights.get(hit.channel, 1.0)
                state["rrf"] += channel_weight / (self.config.k + rank)
                state["max_score"] = max(state["max_score"], hit.score)
                state["covered_slots"].update(hit.covered_slots)
                state["channel_scores"][hit.channel] = max(state["channel_scores"].get(hit.channel, 0.0), hit.score)
                state["notes"].extend(hit.notes)
                for slot, score in hit.slot_scores.items():
                    state["slot_scores"][slot] = max(state["slot_scores"].get(slot, 0.0), score)

        fused: list[EvidenceRetrievalHit] = []
        max_rrf = max((state["rrf"] for state in grouped.values()), default=1.0)
        for state in grouped.values():
            rrf_score = state["rrf"] / max(1e-9, max_rrf)
            score = min(1.0, 0.72 * rrf_score + 0.28 * state["max_score"])
            fused.append(
                EvidenceRetrievalHit(
                    evidence_unit=state["evidence_unit"],
                    score=round(score, 6),
                    channel="hybrid_rrf",
                    covered_slots=sorted(state["covered_slots"]),
                    slot_scores={slot: round(value, 6) for slot, value in state["slot_scores"].items()},
                    channel_scores={channel: round(value, 6) for channel, value in state["channel_scores"].items()},
                    notes=sorted(set(state["notes"])),
                )
            )
        fused.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        return fused[: self.config.max_candidates]
