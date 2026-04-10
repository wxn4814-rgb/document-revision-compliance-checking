from __future__ import annotations

from typing import List, Tuple

from .canonicalizer import Canonicalizer
from .discourse_parser import DiscourseParser
from .graph_builder import RequestGraphBuilder
from .llm import BaseRequestUnitLLM, LLMStageConfig, NullRequestUnitLLM
from .models import DiscourseUnit, RequestGraphEdge, RequestUnit
from .object_resolver import ObjectResolver


class RequestUnitPipelineFinal:
    def __init__(
        self,
        parser: DiscourseParser | None = None,
        resolver: ObjectResolver | None = None,
        graph_builder: RequestGraphBuilder | None = None,
        canonicalizer: Canonicalizer | None = None,
        llm_client: BaseRequestUnitLLM | None = None,
        llm_config: LLMStageConfig | None = None,
    ):
        self.parser = parser or DiscourseParser()
        self.resolver = resolver or ObjectResolver()
        self.graph_builder = graph_builder or RequestGraphBuilder()
        self.canonicalizer = canonicalizer or Canonicalizer()
        self.llm_client = llm_client or NullRequestUnitLLM()
        self.llm_config = llm_config or LLMStageConfig()

    def run(self, raw_text: str) -> Tuple[List[DiscourseUnit], List[RequestGraphEdge], List[RequestUnit]]:
        units = self.parser.parse(raw_text)
        units = self._maybe_enhance_discourse(raw_text, units)

        units = self.resolver.resolve(units)
        units = self._maybe_refine_objects(raw_text, units)

        edges = self.graph_builder.build(units)
        edges = self._maybe_rerank_edges(raw_text, units, edges)

        request_units = self.canonicalizer.build_request_units(units, edges)
        request_units = self._maybe_normalize_request_units(raw_text, units, edges, request_units)
        return units, edges, request_units

    def _maybe_enhance_discourse(self, raw_text: str, units: List[DiscourseUnit]) -> List[DiscourseUnit]:
        if not self.llm_config.enable_discourse_enhancement:
            return units
        return self._guard(lambda: self.llm_client.enhance_discourse_units(raw_text, units), units)

    def _maybe_refine_objects(self, raw_text: str, units: List[DiscourseUnit]) -> List[DiscourseUnit]:
        if not self.llm_config.enable_object_refinement:
            return units
        return self._guard(lambda: self.llm_client.refine_object_candidates(raw_text, units), units)

    def _maybe_rerank_edges(
        self,
        raw_text: str,
        units: List[DiscourseUnit],
        edges: List[RequestGraphEdge],
    ) -> List[RequestGraphEdge]:
        if not self.llm_config.enable_edge_reranking:
            return edges
        return self._guard(lambda: self.llm_client.rerank_edges(raw_text, units, edges), edges)

    def _maybe_normalize_request_units(
        self,
        raw_text: str,
        units: List[DiscourseUnit],
        edges: List[RequestGraphEdge],
        request_units: List[RequestUnit],
    ) -> List[RequestUnit]:
        if not self.llm_config.enable_request_normalization:
            return request_units
        return self._guard(lambda: self.llm_client.normalize_request_units(raw_text, units, edges, request_units), request_units)

    def _guard(self, fn, fallback):
        try:
            return fn()
        except Exception:
            if self.llm_config.fail_open:
                return fallback
            raise
