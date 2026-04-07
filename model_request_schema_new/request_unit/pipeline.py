from __future__ import annotations

from typing import List, Tuple

from .llm_layer import BaseLLMClient, MockSemanticLLMClient
from .models import CandidateSpan, RequestUnit, SpanExtraction
from .rule_layer import RuleLayer
from .validation_layer import ValidationLayer


class RequestUnitPipeline:
    def __init__(
        self,
        rule_layer: RuleLayer | None = None,
        llm_layer: BaseLLMClient | None = None,
        validation_layer: ValidationLayer | None = None,
    ):
        self.rule_layer = rule_layer or RuleLayer()
        self.llm_layer = llm_layer or MockSemanticLLMClient()
        self.validation_layer = validation_layer or ValidationLayer()

    def run(self, raw_text: str) -> Tuple[List[CandidateSpan], List[SpanExtraction], List[RequestUnit]]:
        spans = self.rule_layer.split(raw_text)
        extractions = [self.llm_layer.extract_fields(span) for span in spans]
        units = self.validation_layer.deduplicate_and_merge(extractions)
        return spans, extractions, units
