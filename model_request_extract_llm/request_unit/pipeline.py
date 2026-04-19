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
        return finalized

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



