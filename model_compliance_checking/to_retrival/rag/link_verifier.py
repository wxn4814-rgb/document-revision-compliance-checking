from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..schemas import EvidenceRetrievalHit
from ..text import normalize_for_match, normalize_text, unique_keep_order
from .request_utils import expanded_slot_terms, operation_edit_terms, requested_slots


POSITIVE_CHANGE = "positive_change"
COUNTER_EVIDENCE = "counter_evidence"
CONTEXT_ONLY = "context_only"
IRRELEVANT = "irrelevant"
UNVERIFIED = "unverified"


@dataclass
class EvidenceLinkVerifierConfig:
    """Thresholds for RU-EU link validity, not final compliance judgement."""

    min_positive_score: float = 0.50
    min_counter_score: float = 0.50
    min_context_score: float = 0.30
    strong_semantic_threshold: float = 0.68
    weak_semantic_threshold: float = 0.42


class EvidenceLinkVerifier:
    """
    Classify whether a retrieved EU is a valid trace link for a RU.

    Retrieval answers "could this EU be relevant?". This verifier answers the
    narrower evidence-preparation question: whether the RU-EU pair is a
    positive change, counter-evidence, context-only, or irrelevant. It uses only
    observable RU slots and EU metadata, so it is generic and does not encode
    case-specific document rules.
    """

    def __init__(self, config: EvidenceLinkVerifierConfig | None = None) -> None:
        self.config = config or EvidenceLinkVerifierConfig()

    def verify_hits(self, request_unit: CoreRequestUnit, hits: Sequence[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        verified = [self.verify(request_unit, hit) for hit in hits]
        return [hit for hit in verified if hit.relation != IRRELEVANT]

    def verify(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> EvidenceRetrievalHit:
        requested = set(requested_slots(request_unit))
        slots = set(hit.covered_slots)
        scores = hit.slot_scores
        edit_type = self._observable_edit_type(hit)
        operations = {normalize_text(item).lower() for item in request_unit.action.operations}
        delete_requested = "delete" in operations
        operation_expected = bool(operation_edit_terms(request_unit.action.operations))
        target_terms = expanded_slot_terms(request_unit).get("target", [])
        carrier_target = self._is_carrier_target(target_terms)
        target_in_old = self._contains_any(hit.evidence_unit.old_text, target_terms)
        target_in_new = self._contains_any(hit.evidence_unit.new_text, target_terms)

        scope_score = self._slot_score(scores, "location")
        target_score = self._slot_score(scores, "target")
        aspect_score = self._slot_score(scores, "aspect")
        operation_score = self._slot_score(scores, "operation")
        semantic_score = max(
            self._slot_score(scores, "semantic"),
            0.85 * self._slot_score(scores, "semantic_recall"),
        )

        scope_required = "location" in requested
        target_required = "target" in requested
        content_signal = max(target_score, aspect_score)
        scope_compatible = (not scope_required) or ("location" in slots) or scope_score >= 0.30
        target_compatible = (not target_required) or ("target" in slots) or target_score >= 0.40
        operation_compatible = (not operation_expected) or ("operation" in slots) or operation_score >= 0.70
        grounded_semantic = semantic_score if max(content_signal, scope_score, operation_score) > 0.0 else min(semantic_score, 0.35)

        positive_score = self._positive_score(
            scope_compatible=scope_compatible,
            target_compatible=target_compatible,
            operation_compatible=operation_compatible,
            scope_score=scope_score,
            content_signal=content_signal,
            operation_score=operation_score,
            semantic_score=grounded_semantic,
            delete_requested=delete_requested,
            carrier_target=carrier_target,
        )
        counter_score = self._counter_score(
            edit_type=edit_type,
            operation_expected=operation_expected,
            delete_requested=delete_requested,
            target_in_new=target_in_new,
            scope_required=scope_required,
            scope_compatible=scope_compatible,
            target_compatible=target_compatible,
            scope_score=scope_score,
            content_signal=content_signal,
            semantic_score=grounded_semantic,
        )
        if self._is_section_heading_only(hit) and not carrier_target and content_signal <= 0.0:
            # A section title alignment can locate a requested section, but it
            # should not be treated as the positive content change for requests
            # asking to add/rewrite explanatory content.
            positive_score = min(positive_score, self.config.min_positive_score - 0.01)
        context_score = self._context_score(
            scope_score=scope_score,
            content_signal=content_signal,
            semantic_score=grounded_semantic,
            slots=slots,
        )

        relation = self._relation(
            edit_type=edit_type,
            positive_score=positive_score,
            counter_score=counter_score,
            context_score=context_score,
        )
        new_score = self._adjust_score(hit.score, relation, positive_score, counter_score, context_score)
        notes = list(hit.notes)
        notes.append(f"link_relation={relation}")

        return replace(
            hit,
            score=round(new_score, 6),
            relation=relation,
            verifier_scores={
                "scope_compatible": 1.0 if scope_compatible else 0.0,
                "target_compatible": 1.0 if target_compatible else 0.0,
                "operation_compatible": 1.0 if operation_compatible else 0.0,
                "target_in_old": 1.0 if target_in_old else 0.0,
                "target_in_new": 1.0 if target_in_new else 0.0,
                "carrier_target": 1.0 if carrier_target else 0.0,
                "content_signal": round(content_signal, 6),
                "grounded_semantic": round(grounded_semantic, 6),
                "positive_score": round(positive_score, 6),
                "counter_score": round(counter_score, 6),
                "context_score": round(context_score, 6),
            },
            notes=sorted(set(notes)),
        )

    def _relation(
        self,
        *,
        edit_type: str,
        positive_score: float,
        counter_score: float,
        context_score: float,
    ) -> str:
        if counter_score >= self.config.min_counter_score:
            return COUNTER_EVIDENCE
        if positive_score >= self.config.min_positive_score:
            return POSITIVE_CHANGE
        if context_score >= self.config.min_context_score:
            return CONTEXT_ONLY
        return IRRELEVANT

    def _positive_score(
        self,
        *,
        scope_compatible: bool,
        target_compatible: bool,
        operation_compatible: bool,
        scope_score: float,
        content_signal: float,
        operation_score: float,
        semantic_score: float,
        delete_requested: bool,
        carrier_target: bool,
    ) -> float:
        if not operation_compatible:
            return 0.0
        if (delete_requested or carrier_target) and not target_compatible:
            return 0.0
        base = 0.26 * scope_score + 0.30 * content_signal + 0.20 * operation_score + 0.24 * semantic_score
        if scope_compatible and target_compatible and semantic_score >= self.config.weak_semantic_threshold:
            base = max(base, 0.52)
        if scope_compatible and operation_compatible and semantic_score >= self.config.strong_semantic_threshold:
            base = max(base, 0.58)
        if target_compatible and operation_compatible and semantic_score >= self.config.weak_semantic_threshold:
            base = max(base, 0.52)
        if operation_compatible and semantic_score >= self.config.strong_semantic_threshold:
            base = max(base, 0.52)
        return min(1.0, base)

    def _counter_score(
        self,
        *,
        edit_type: str,
        operation_expected: bool,
        delete_requested: bool,
        target_in_new: bool,
        scope_required: bool,
        scope_compatible: bool,
        target_compatible: bool,
        scope_score: float,
        content_signal: float,
        semantic_score: float,
    ) -> float:
        if not operation_expected:
            return 0.0
        if delete_requested and target_in_new:
            return 1.0
        if edit_type not in {"match", "matched"}:
            return 0.0
        base = 0.38 * scope_score + 0.42 * content_signal + 0.20 * semantic_score
        if scope_compatible and target_compatible:
            base = max(base, 0.62)
        if scope_required and not scope_compatible:
            base = min(base, self.config.min_counter_score - 0.01)
        return min(1.0, base)

    def _context_score(self, *, scope_score: float, content_signal: float, semantic_score: float, slots: set[str]) -> float:
        base = 0.34 * scope_score + 0.34 * content_signal + 0.32 * semantic_score
        if slots & {"target", "location", "aspect"}:
            base = max(base, 0.40)
        if semantic_score >= self.config.strong_semantic_threshold and slots & {"operation", "location", "aspect", "target"}:
            base = max(base, 0.42)
        return min(1.0, base)

    def _adjust_score(
        self,
        original_score: float,
        relation: str,
        positive_score: float,
        counter_score: float,
        context_score: float,
    ) -> float:
        relation_score = {
            POSITIVE_CHANGE: positive_score,
            COUNTER_EVIDENCE: counter_score,
            CONTEXT_ONLY: context_score,
        }.get(relation, 0.0)
        relation_boost = {
            POSITIVE_CHANGE: 1.00,
            COUNTER_EVIDENCE: 0.92,
            CONTEXT_ONLY: 0.72,
            IRRELEVANT: 0.0,
        }.get(relation, 0.0)
        return min(1.0, (0.62 * original_score + 0.38 * relation_score) * relation_boost)

    @staticmethod
    def _slot_score(scores: dict[str, float], slot: str) -> float:
        return max(0.0, min(1.0, float(scores.get(slot, 0.0) or 0.0)))

    @staticmethod
    def _contains_any(text: str, terms: Sequence[str]) -> bool:
        hay = normalize_for_match(text)
        if not hay:
            return False
        for term in unique_keep_order(terms):
            needle = normalize_for_match(term)
            if needle and needle in hay:
                return True
        return False

    @staticmethod
    def _observable_edit_type(hit: EvidenceRetrievalHit) -> str:
        edit_type = normalize_text(hit.evidence_unit.edit_type).lower()
        if edit_type in {"match", "matched"} and normalize_text(hit.evidence_unit.old_text) != normalize_text(hit.evidence_unit.new_text):
            return "rewrite"
        return edit_type

    @staticmethod
    def _is_carrier_target(terms: Sequence[str]) -> bool:
        carrier_markers = (
            "图",
            "figure",
            "fig.",
            "caption",
            "图注",
            "表",
            "table",
            "tab.",
            "标题",
            "heading",
        )
        return any(any(marker in normalize_text(term).lower() for marker in carrier_markers) for term in terms)

    @staticmethod
    def _is_section_heading_only(hit: EvidenceRetrievalHit) -> bool:
        unit = hit.evidence_unit
        if normalize_text(unit.alignment_type).lower() != "section":
            return False
        text = normalize_text(unit.new_text or unit.old_text)
        return len(text) <= 80
