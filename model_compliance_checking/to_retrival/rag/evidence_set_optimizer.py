from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..index import EvidenceIndex
from ..schemas import EvidenceRetrievalHit, EvidenceUnit, RelevantEvidenceCandidate, RelevantEvidenceSet
from ..text import normalize_text
from .multi_view_query import build_multi_view_query
from .relations import CONTEXT_ONLY, COUNTER_EVIDENCE, DIRECT_POSITIVE, PARTIAL_POSITIVE
from .teacher_labeler import EuSelectionTeacherLabel, EuSelectionTeacherLabeler, EuSelectionTeacherLabelerConfig


@dataclass
class EvidenceSetOptimizerConfig:
    max_selected_evidence: int = 6
    min_evidence_score: float = 0.12
    llm_qwen_model: str = "qwen-plus"
    llm_qwen_api_key_env_var: str = "RAG_DASHSCOPE_API_KEY"
    llm_qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_qwen_cache_path: str = "report/rag_llm_cache/qwen_eu_selector_teacher_labels.json"
    llm_qwen_prompt_version: str = "qwen_eu_selector_teacher_v4_eu_first_location_strict"
    llm_max_candidates: int = 16
    llm_candidate_text_chars: int = 360
    llm_min_confidence: float = 0.45
    llm_require_sufficient: bool = False


class EvidenceSetOptimizer:
    def __init__(
        self,
        config: EvidenceSetOptimizerConfig | None = None,
        *,
        eu_selector_llm: EuSelectionTeacherLabeler | None = None,
    ) -> None:
        self.config = config or EvidenceSetOptimizerConfig()
        self.eu_selector_llm = eu_selector_llm or EuSelectionTeacherLabeler(
            EuSelectionTeacherLabelerConfig(
                qwen_model=self.config.llm_qwen_model,
                qwen_api_key_env_var=self.config.llm_qwen_api_key_env_var,
                qwen_base_url=self.config.llm_qwen_base_url,
                qwen_cache_path=self.config.llm_qwen_cache_path,
                qwen_prompt_version=self.config.llm_qwen_prompt_version,
                qwen_max_candidates=self.config.llm_max_candidates,
                qwen_candidate_text_chars=self.config.llm_candidate_text_chars,
            )
        )
        self._eu_selector_llm_injected = eu_selector_llm is not None

    def build(
        self,
        request_unit: CoreRequestUnit,
        candidate_hits: Sequence[EvidenceRetrievalHit],
        evidence_index: EvidenceIndex,
        *,
        request_id: str | None = None,
        limit: int | None = None,
    ) -> RelevantEvidenceSet:
        query = build_multi_view_query(request_unit, list(evidence_index.evidence_units))
        requested = list(query.requested_slots)
        selected_hits = [
            hit for hit in candidate_hits if hit.score >= self.config.min_evidence_score
        ]
        self._ensure_llm_selector_available()
        return self._build_with_llm_selector(
            request_unit,
            evidence_index,
            candidate_hits=selected_hits,
            request_id=request_id,
            requested_slots=requested,
            limit=limit,
        )

    def _build_with_llm_selector(
        self,
        request_unit: CoreRequestUnit,
        evidence_index: EvidenceIndex,
        *,
        candidate_hits: Sequence[EvidenceRetrievalHit],
        request_id: str | None,
        requested_slots: list[str],
        limit: int | None,
    ) -> RelevantEvidenceSet:
        candidate_hits = self._family_preserving_projection(
            sorted(candidate_hits, key=self._evidence_rank_key, reverse=True),
            max(1, self.config.llm_max_candidates),
        )
        if not candidate_hits:
            return self._empty_relevant_set(
                request_unit=request_unit,
                request_id=request_id,
                requested_slots=requested_slots,
                extra_notes=["llm_selector_empty_candidates"],
            )
        label = self.eu_selector_llm.label_request(
            request_id or request_unit.request_text[:48] or "request_unit",
            request_unit,
            candidate_hits,
        )
        if self.config.llm_require_sufficient and not label.sufficient:
            return self._empty_relevant_set(
                request_unit=request_unit,
                request_id=request_id,
                requested_slots=requested_slots,
                extra_notes=[
                    "llm_selector_declined_insufficient",
                    f"llm_selector_confidence={round(float(label.confidence), 6)}",
                ],
            )
        selected_hits = self._selected_hits_from_llm_label(candidate_hits, label)
        notes = [
            f"requested_slots={','.join(requested_slots)}",
            "retrieval_boundary=evidence_relevance_only",
            "selection=llm_minimal_evidence_set",
            "compliance_judgement=not_performed",
            f"llm_selector_confidence={round(float(label.confidence), 6)}",
            f"llm_selector_sufficient={label.sufficient}",
        ]
        if float(label.confidence) < self.config.llm_min_confidence:
            notes.append("llm_selector_below_confidence")
        if not selected_hits:
            if label.reason:
                notes.append(f"llm_selector_reason={label.reason}")
            notes.append("llm_selector_empty_selection")
            return self._empty_relevant_set(
                request_unit=request_unit,
                request_id=request_id,
                requested_slots=requested_slots,
                extra_notes=notes,
            )
        if limit is not None:
            selected_hits = selected_hits[: max(1, limit)]
        relevant = [self._to_candidate(hit, requested_slots) for hit in selected_hits]
        covered = {slot for candidate in relevant for slot in candidate.covered_slots}
        covered.update(label.covered_slots)
        coverage = {slot: slot in covered for slot in requested_slots}
        missing = [slot for slot in requested_slots if slot not in covered]
        notes.append(f"llm_selected_count={len(selected_hits)}")
        if label.reason:
            notes.append(f"llm_selector_reason={label.reason}")
        return RelevantEvidenceSet(
            request_id=request_id or request_unit.request_text[:48] or "request_unit",
            request_text=request_unit.request_text,
            relevant_evidence=relevant,
            coverage=coverage,
            missing_slots=missing,
            notes=notes,
        )

    def _family_preserving_projection(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        limit: int,
    ) -> list[EvidenceRetrievalHit]:
        selected = list(hits[: max(1, limit)])
        selected_ids = {hit.evidence_unit.evidence_id for hit in selected}
        by_family_key: dict[str, list[EvidenceRetrievalHit]] = {}
        for hit in hits:
            family_key = self._family_key_for_unit(hit.evidence_unit)
            if family_key:
                by_family_key.setdefault(family_key, []).append(hit)

        for hit in list(selected):
            alignment = normalize_text(hit.evidence_unit.alignment_type).lower()
            if alignment not in {"block", "span"}:
                continue
            family_key = self._family_key_for_unit(hit.evidence_unit)
            if not family_key:
                continue
            counterpart_alignment = "span" if alignment == "block" else "block"
            counterpart = self._best_alignment_hit(
                by_family_key.get(family_key, []),
                counterpart_alignment,
                exclude_ids=selected_ids,
            )
            if counterpart is None:
                continue
            selected.append(counterpart)
            selected_ids.add(counterpart.evidence_unit.evidence_id)
        return self._dedupe_hits(selected)

    def _selected_hits_from_llm_label(
        self,
        candidate_hits: Sequence[EvidenceRetrievalHit],
        label: EuSelectionTeacherLabel,
    ) -> list[EvidenceRetrievalHit]:
        by_id = {hit.evidence_unit.evidence_id: hit for hit in candidate_hits}
        ordered_ids: list[str] = []
        for evidence_id in [*label.primary_evidence_ids, *label.selected_evidence_ids]:
            if evidence_id in by_id and evidence_id not in ordered_ids:
                ordered_ids.append(evidence_id)
        selected: list[EvidenceRetrievalHit] = []
        for evidence_id in ordered_ids:
            hit = by_id[evidence_id]
            notes = sorted(set([*hit.notes, "eu_selector_llm", f"eu_selector_role={label.evidence_roles.get(evidence_id, '')}"]))
            selected.append(
                EvidenceRetrievalHit(
                    evidence_unit=hit.evidence_unit,
                    score=hit.score,
                    channel=hit.channel,
                    covered_slots=list(hit.covered_slots),
                    slot_scores=dict(hit.slot_scores),
                    channel_scores=dict(hit.channel_scores),
                    notes=notes,
                    relation=hit.relation,
                    verifier_scores={**dict(hit.verifier_scores), "eu_selector_llm_confidence": round(float(label.confidence), 6)},
                )
            )
        return selected

    def _best_alignment_hit(
        self,
        hits: Sequence[EvidenceRetrievalHit],
        alignment_type: str,
        *,
        exclude_ids: set[str],
    ) -> EvidenceRetrievalHit | None:
        matched = [
            hit
            for hit in hits
            if hit.evidence_unit.evidence_id not in exclude_ids
            and normalize_text(hit.evidence_unit.alignment_type).lower() == alignment_type
        ]
        if not matched:
            return None
        return max(matched, key=self._evidence_rank_key)

    def _to_candidate(self, hit: EvidenceRetrievalHit, requested_slots: list[str]) -> RelevantEvidenceCandidate:
        missing_slots = [slot for slot in requested_slots if slot not in set(hit.covered_slots)]
        notes = list(hit.notes)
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

    @staticmethod
    def _family_key_for_unit(unit: EvidenceUnit) -> str:
        values = [unit.old_id, unit.new_id, *unit.old_path, *unit.new_path]
        block_ids: list[str] = []
        for value in values:
            text = normalize_text(value).lower()
            if not text:
                continue
            for match in re.finditer(r"(?:blk|block)[_-]?([0-9]+)", text, flags=re.IGNORECASE):
                block_ids.append(f"blk_{match.group(1)}")
        return sorted(set(block_ids))[0] if block_ids else ""

    @staticmethod
    def _relation_weight(relation: str) -> float:
        return {
            DIRECT_POSITIVE: 4.0,
            PARTIAL_POSITIVE: 3.0,
            COUNTER_EVIDENCE: 2.5,
            CONTEXT_ONLY: 1.0,
        }.get(relation, 0.0)

    def _evidence_rank_key(self, hit: EvidenceRetrievalHit) -> tuple[float, ...]:
        granularity = {
            "span": 3.0,
            "block": 2.0,
            "multimodal": 1.5,
            "section": 1.0,
        }.get(normalize_text(hit.evidence_unit.alignment_type).lower(), 0.0)
        return (
            self._relation_weight(hit.relation),
            len(set(hit.covered_slots)),
            granularity,
            hit.score,
            float(hit.evidence_unit.score or 0.0),
        )

    @staticmethod
    def _dedupe_hits(hits: Sequence[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        out: list[EvidenceRetrievalHit] = []
        seen: set[str] = set()
        for hit in hits:
            evidence_id = hit.evidence_unit.evidence_id
            if evidence_id in seen:
                continue
            out.append(hit)
            seen.add(evidence_id)
        return out

    def _ensure_llm_selector_available(self) -> None:
        if self._eu_selector_llm_injected:
            return
        env_name = self.eu_selector_llm.config.qwen_api_key_env_var
        if env_name and os.getenv(env_name, "").strip():
            return
        raise RuntimeError(
            f"EvidenceSetOptimizer now requires a Qwen LLM selector. Set env var '{env_name}' or inject eu_selector_llm."
        )

    @staticmethod
    def _empty_relevant_set(
        *,
        request_unit: CoreRequestUnit,
        request_id: str | None,
        requested_slots: list[str],
        extra_notes: Sequence[str] = (),
    ) -> RelevantEvidenceSet:
        return RelevantEvidenceSet(
            request_id=request_id or request_unit.request_text[:48] or "request_unit",
            request_text=request_unit.request_text,
            relevant_evidence=[],
            coverage={slot: False for slot in requested_slots},
            missing_slots=list(requested_slots),
            notes=[
                f"requested_slots={','.join(requested_slots)}",
                "retrieval_boundary=evidence_relevance_only",
                "selection=llm_minimal_evidence_set",
                "compliance_judgement=not_performed",
                *list(extra_notes),
            ],
        )
