from __future__ import annotations

from typing import List, Optional

from llm_client import BaseLLMClient, MockLLMClient
from models import RequestUnit
from segmenter import RuleSegmenter
from validator import RequestUnitValidator


class RequestUnitExtractorZHLLM:
    """
    中文审稿意见 -> RequestUnit
    方案：规则切分 + LLM 抽字段 + 规则校验
    """

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        segmenter: Optional[RuleSegmenter] = None,
        validator: Optional[RequestUnitValidator] = None,
    ):
        self.llm_client = llm_client or MockLLMClient()
        self.segmenter = segmenter or RuleSegmenter()
        self.validator = validator or RequestUnitValidator()

    def extract(self, review_text: str) -> List[RequestUnit]:
        spans = self.segmenter.segment(review_text)

        units: List[RequestUnit] = []
        for idx, span in enumerate(spans, start=1):
            if self.segmenter.is_non_request(span):
                continue

            llm_result = self.llm_client.extract_fields(span)
            fixed = self.validator.validate_and_repair(span, llm_result)

            units.append(
                RequestUnit(
                    id=f"RU-{idx}",
                    raw_text=span,
                    explicitness=fixed["explicitness"],
                    action_demand=fixed["action_demand"],
                    target_type=fixed["target_type"],
                    target_location=fixed["target_location"],
                    anchor_text=fixed["anchor_text"],
                    evidence_hint=fixed["evidence_hint"],
                    confidence=fixed["confidence"],
                )
            )
        return units
