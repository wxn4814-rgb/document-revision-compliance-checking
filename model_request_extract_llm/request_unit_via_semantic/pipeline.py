from __future__ import annotations

from dataclasses import dataclass

from ..request_semantic import BaseRequestSemanticBlockLLM, NullRequestSemanticBlockLLM, RequestSemanticBlock
from ..request_unit.models import CoreRequestUnit
from .llm import BaseRequestUnitViaSemanticLLM, NullRequestUnitViaSemanticLLM
from .models import RequestUnitViaSemanticResult


@dataclass
class RequestUnitViaSemanticPipelineConfig:
    fail_open: bool = True


class RequestUnitViaSemanticPipeline:
    """
    Two-stage orchestration:
    1. extract a coarse requestSsemanticBlock,
    2. compose fine-grained RequestUnits from that block.
    """

    def __init__(
        self,
        semantic_llm: BaseRequestSemanticBlockLLM | None = None,
        request_unit_llm: BaseRequestUnitViaSemanticLLM | None = None,
        config: RequestUnitViaSemanticPipelineConfig | None = None,
    ) -> None:
        self.semantic_llm = semantic_llm or NullRequestSemanticBlockLLM()
        self.request_unit_llm = request_unit_llm or NullRequestUnitViaSemanticLLM()
        self.config = config or RequestUnitViaSemanticPipelineConfig()

    def run(self, raw_text: str) -> list[CoreRequestUnit]:
        return self.run_with_intermediate(raw_text).request_units

    def run_with_intermediate(self, raw_text: str) -> RequestUnitViaSemanticResult:
        semantic_block = self._guard(
            lambda: self.semantic_llm.extract_request_semantic_block(raw_text),
            RequestSemanticBlock(),
        ).normalize()
        if not semantic_block.has_meaningful_content():
            return RequestUnitViaSemanticResult(request_semantic_block=semantic_block, request_units=[]).normalize()

        request_units = self._guard(
            lambda: self.request_unit_llm.compose_request_units(raw_text, semantic_block),
            [],
        )
        return RequestUnitViaSemanticResult(
            request_semantic_block=semantic_block,
            request_units=request_units,
        ).normalize()

    def _guard(self, fn, fallback):
        try:
            return fn()
        except Exception:
            if self.config.fail_open:
                return fallback
            raise
