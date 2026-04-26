from __future__ import annotations

import re
from typing import List, Tuple

from .llm import BaseRequestExtractLLM, NullRequestExtractLLM, RequestExtractLLMConfig
from .models import CoreRequestUnit


class RequestExtractLLMPipeline:
    """
    Thin orchestration layer for direct LLM extraction.

    This pipeline intentionally avoids semantic rule parsing. It only:
    1. calls the configured LLM extractor,
    2. normalizes the returned RequestUnits,
    3. optionally returns a segmentation trace when the LLM returns nothing.
    """

    def __init__(
        self,
        llm_client: BaseRequestExtractLLM | None = None,
        config: RequestExtractLLMConfig | None = None,
    ) -> None:
        self.llm_client = llm_client or NullRequestExtractLLM()
        self.config = config or RequestExtractLLMConfig()

    def run(self, raw_text: str) -> List[CoreRequestUnit]:
        _, request_units = self.run_with_trace(raw_text)
        return request_units

    def run_with_trace(self, raw_text: str) -> Tuple[List[str], List[CoreRequestUnit]]:
        # Semantic extraction belongs to the LLM; the pipeline only orchestrates and normalizes.
        llm_request_units = self._guard(lambda: self.llm_client.extract_request_units(raw_text), [])
        normalized = self._finalize_request_units(llm_request_units)
        if normalized:
            return [], normalized

        if not self.config.use_parser_fallback:
            return [], []

        return self._segment_comment(raw_text), []

    def _finalize_request_units(self, request_units: List[CoreRequestUnit]) -> List[CoreRequestUnit]:
        finalized: List[CoreRequestUnit] = []
        for item in request_units:
            normalized = item.normalize()
            if normalized.has_meaningful_content():
                finalized.append(normalized)
        return self._merge_dependent_units(finalized)

    def _merge_dependent_units(self, request_units: List[CoreRequestUnit]) -> List[CoreRequestUnit]:
        merged: List[CoreRequestUnit] = []
        for unit in request_units:
            if merged and self._should_merge_into_previous(merged[-1], unit):
                self._merge_into_previous(merged[-1], unit)
                continue
            merged.append(unit)
        return merged

    def _should_merge_into_previous(self, previous: CoreRequestUnit, current: CoreRequestUnit) -> bool:
        if not self._locations_overlap(previous, current):
            return False
        return self._is_sequence_constraint(current) or self._is_same_rewrite_constraint(previous, current)

    def _locations_overlap(self, previous: CoreRequestUnit, current: CoreRequestUnit) -> bool:
        previous_locs = {
            value.strip()
            for value in list(previous.location.location_explicit or []) + list(previous.location.location_resolved or [])
            if value and value.strip()
        }
        current_locs = {
            value.strip()
            for value in list(current.location.location_explicit or []) + list(current.location.location_resolved or [])
            if value and value.strip()
        }
        if previous_locs and current_locs and previous_locs & current_locs:
            return True
        prev_text = (previous.location.text_source or "").strip()
        curr_text = (current.location.text_source or "").strip()
        return bool(prev_text and curr_text and prev_text == curr_text)

    def _is_sequence_constraint(self, unit: CoreRequestUnit) -> bool:
        text = " ".join(
            part
            for part in [
                unit.request_text,
                unit.action.text_source,
                unit.action.suggestion_text,
                unit.target.target_explicit,
                unit.target.target_resolved,
                unit.target.aspect_text,
            ]
            if part
        )
        sequencing_cues = ("再进入", "进入后文", "进入 2.", "进入2.", "再讨论", "再展开后文", "再展开后续", "转入后文")
        generic_target_cues = ("具体内容", "后文", "后续内容", "后续部分", "2.2.1", "2.2.2")
        return any(cue in text for cue in sequencing_cues) and any(cue in text for cue in generic_target_cues)

    def _is_same_rewrite_constraint(self, previous: CoreRequestUnit, current: CoreRequestUnit) -> bool:
        current_action = " ".join(part for part in [current.action.text_source, current.action.suggestion_text] if part)
        constraint_cues = ("明确保留", "保留", "明确写出", "写出", "包含", "带上")
        if not any(cue in current_action for cue in constraint_cues):
            return False

        previous_text = " ".join(
            part
            for part in [
                previous.request_text,
                previous.action.text_source,
                previous.action.suggestion_text,
                previous.target.text_source,
                previous.target.target_explicit,
                previous.target.target_resolved,
                previous.target.aspect_text,
            ]
            if part
        )
        current_target = current.primary_target or current.target.text_source or ""
        if not current_target.strip():
            return False
        return current_target in previous_text

    def _merge_into_previous(self, previous: CoreRequestUnit, current: CoreRequestUnit) -> None:
        previous.request_text = self._concat_unique(previous.request_text, current.request_text)
        previous.action.suggestion_text = self._concat_unique(previous.action.suggestion_text, current.action.suggestion_text)
        previous.action.text_source = previous.action.text_source or current.action.text_source
        previous.action.operations = self._merge_operations(previous.action.operations, current.action.operations)
        previous.reasons = self._merge_text_lists(previous.reasons, current.reasons)

    def _merge_operations(self, previous: list[str], current: list[str]) -> list[str]:
        merged: List[str] = []
        for value in list(previous or []) + list(current or []):
            if value and value not in merged:
                merged.append(value)
        return merged

    def _merge_text_lists(self, previous: list[str] | None, current: list[str] | None) -> list[str] | None:
        merged: List[str] = []
        for value in list(previous or []) + list(current or []):
            text = (value or "").strip()
            if text and text not in merged:
                merged.append(text)
        return merged or None

    def _concat_unique(self, previous: str | None, current: str | None) -> str | None:
        prev = (previous or "").strip()
        curr = (current or "").strip()
        if not prev:
            return curr or None
        if not curr or curr in prev:
            return prev
        if prev in curr:
            return curr
        return f"{prev}；{curr}"

    def _segment_comment(self, raw_text: str) -> List[str]:
        text = (raw_text or "").strip()
        if not text:
            return []

        spans: List[str] = []
        for block in re.split(r"[\r\n]+", text):
            cleaned_block = self._strip_leading_bullets(block.strip())
            if not cleaned_block:
                continue
            # The fallback trace only preserves coarse segmentation; it does not infer semantics.
            parts = re.split(r"[；;]+", cleaned_block)
            for part in parts:
                span = part.strip().strip("。！？!?")
                if span:
                    spans.append(span)
        return spans or [text]

    def _strip_leading_bullets(self, text: str) -> str:
        return re.sub(r"^\s*(?:[-*•]+|\d+[.)、]|[（(]\d+[）)])\s*", "", text).strip()

    def _guard(self, fn, fallback):
        try:
            return fn()
        except Exception:
            if self.config.fail_open:
                return fallback
            raise


