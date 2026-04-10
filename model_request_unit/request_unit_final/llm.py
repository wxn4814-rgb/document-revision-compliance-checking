from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import List

from .models import DiscourseUnit, RequestGraphEdge, RequestUnit


@dataclass
class LLMStageConfig:
    """
    控制 LLM 在各阶段是否介入。
    默认全部关闭，因此当前行为与纯规则版保持一致。
    后续接真实 LLM 时，只需要打开对应阶段开关。
    """
    enable_discourse_enhancement: bool = False
    enable_object_refinement: bool = False
    enable_edge_reranking: bool = False
    enable_request_normalization: bool = False
    fail_open: bool = True


class BaseRequestUnitLLM(ABC):
    """
    可插拔 LLM 接口。

    设计原则：
    1. 不替代现有规则/图主干，只做语义增强。
    2. 每个阶段都支持独立开启，便于逐步替换。
    3. 默认返回原对象，确保不接 LLM 时行为不变。
    """

    def enhance_discourse_units(self, raw_text: str, units: List[DiscourseUnit]) -> List[DiscourseUnit]:
        return units

    def refine_object_candidates(self, raw_text: str, units: List[DiscourseUnit]) -> List[DiscourseUnit]:
        return units

    def rerank_edges(self, raw_text: str, units: List[DiscourseUnit], edges: List[RequestGraphEdge]) -> List[RequestGraphEdge]:
        return edges

    def normalize_request_units(
        self,
        raw_text: str,
        units: List[DiscourseUnit],
        edges: List[RequestGraphEdge],
        request_units: List[RequestUnit],
    ) -> List[RequestUnit]:
        return request_units


class NullRequestUnitLLM(BaseRequestUnitLLM):
    """
    占位实现：什么都不做。
    当前默认使用它，从而把 LLM 嵌入框架但不真正调用模型。
    """
    pass


class PromptReadyLLMStub(BaseRequestUnitLLM):
    """
    面向后续真实接入的占位类。

    用法建议：
    - enhance_discourse_units: 让 LLM 重判 complaint/request/reason/context
    - refine_object_candidates: 让 LLM 做 target normalization
    - rerank_edges: 让 LLM 判断两条评论是否属于同一 request chain
    - normalize_request_units: 让 LLM 对最终 target/action 做轻量校正

    当前不发起任何外部调用，只保留接口位置。
    """

    def __init__(self, model_name: str = 'stub-llm') -> None:
        self.model_name = model_name
