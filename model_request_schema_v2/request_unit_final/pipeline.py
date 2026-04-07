from __future__ import annotations

from typing import List, Tuple

from .canonicalizer import Canonicalizer
from .discourse_parser import DiscourseParser
from .graph_builder import RequestGraphBuilder
from .models import DiscourseUnit, RequestGraphEdge, RequestUnit
from .object_resolver import ObjectResolver


class RequestUnitPipelineFinal:
    def __init__(
        self,
        parser: DiscourseParser | None = None,
        resolver: ObjectResolver | None = None,
        graph_builder: RequestGraphBuilder | None = None,
        canonicalizer: Canonicalizer | None = None,
    ):
        self.parser = parser or DiscourseParser()
        self.resolver = resolver or ObjectResolver()
        self.graph_builder = graph_builder or RequestGraphBuilder()
        self.canonicalizer = canonicalizer or Canonicalizer()

    def run(self, raw_text: str) -> Tuple[List[DiscourseUnit], List[RequestGraphEdge], List[RequestUnit]]:
        units = self.parser.parse(raw_text)
        units = self.resolver.resolve(units)
        edges = self.graph_builder.build(units)
        request_units = self.canonicalizer.build_request_units(units, edges)
        return units, edges, request_units
