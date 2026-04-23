from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..schemas import EvidenceRetrievalHit
from ..text import normalize_text


DIRECT_POSITIVE = "direct_positive"
PARTIAL_POSITIVE = "partial_positive"
POSITIVE_CHANGE = DIRECT_POSITIVE
COUNTER_EVIDENCE = "counter_evidence"
CONTEXT_ONLY = "context_only"
IRRELEVANT = "irrelevant"
UNVERIFIED = "unverified"


@dataclass
class EvidenceLinkVerifierConfig:
    """Coarse RU-EU filter before the Qwen pairwise verifier."""

    min_keep_score: float = 0.08
    min_semantic_keep_score: float = 0.22
    min_any_slot_score: float = 0.12
    keep_match_evidence: bool = True


class EvidenceLinkVerifier:
    """
    Keep broad, plausible RU-EU trace links and drop only clearly irrelevant hits.

    This class deliberately avoids final relation judgement. The semantic
    decision is owned by PairwiseEvidenceVerifier. Here we only remove candidates
    that have neither slot evidence nor semantic evidence.
    """

    def __init__(self, config: EvidenceLinkVerifierConfig | None = None) -> None:
        self.config = config or EvidenceLinkVerifierConfig()

    def verify_hits(self, request_unit: CoreRequestUnit, hits: Sequence[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        verified = [self.verify(request_unit, hit) for hit in hits]
        return [hit for hit in verified if hit.relation != IRRELEVANT]

    def verify(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> EvidenceRetrievalHit:
        slot_scores = dict(hit.slot_scores)
        semantic_score = max(
            self._score(slot_scores, "semantic"),
            self._score(slot_scores, "semantic_recall"),
            self._score(slot_scores, "semantic_rank"),
        )
        slot_signal = max(
            self._score(slot_scores, "target"),
            self._score(slot_scores, "aspect"),
            self._score(slot_scores, "location"),
            self._score(slot_scores, "operation"),
        )
        has_slot = bool(set(hit.covered_slots) & {"target", "aspect", "location", "operation"})
        has_observable_change = self._observable_edit_type(hit) not in {"match", "matched"} or (
            normalize_text(hit.evidence_unit.old_text) != normalize_text(hit.evidence_unit.new_text)
        )

        keep = (
            hit.score >= self.config.min_keep_score
            and (
                has_slot
                or slot_signal >= self.config.min_any_slot_score
                or semantic_score >= self.config.min_semantic_keep_score
            )
            and (self.config.keep_match_evidence or has_observable_change)
        )
        relation = UNVERIFIED if keep else IRRELEVANT
        notes = [
            *hit.notes,
            "link_verifier=coarse_filter",
            f"link_relation={relation}",
        ]
        return replace(
            hit,
            relation=relation,
            verifier_scores={
                **dict(hit.verifier_scores),
                "link_slot_signal": round(slot_signal, 6),
                "link_semantic_signal": round(semantic_score, 6),
                "link_has_observable_change": 1.0 if has_observable_change else 0.0,
                "link_keep": 1.0 if keep else 0.0,
            },
            notes=sorted(set(notes)),
        )

    @staticmethod
    def _score(scores: dict[str, float], key: str) -> float:
        try:
            return max(0.0, min(1.0, float(scores.get(key, 0.0) or 0.0)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _observable_edit_type(hit: EvidenceRetrievalHit) -> str:
        edit_type = normalize_text(hit.evidence_unit.edit_type).lower()
        if edit_type in {"match", "matched"} and normalize_text(hit.evidence_unit.old_text) != normalize_text(hit.evidence_unit.new_text):
            return "rewrite"
        return edit_type
