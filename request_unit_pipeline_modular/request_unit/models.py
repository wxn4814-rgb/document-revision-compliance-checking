from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class CandidateSpan:
    span_id: str
    text: str
    paragraph_index: int
    order_index: int
    explicit_anchors: List[str] = field(default_factory=list)


@dataclass
class SpanExtraction:
    span_id: str
    raw_text: str
    paragraph_index: int
    order_index: int
    role: str                    # request / issue / reason / background
    explicitness: str            # 显式 / 隐式
    action_demand: str           # 补充 / 澄清 / 修改 / 删除 / 重组 / 修正
    target_type: str             # 清晰性 / 证据 / 论断 / 结构 / 图表 / 语言 / 方法 / 范围
    target_location: str         # 显式 / 弱定位 / 全局
    anchor_text: str
    evidence_hint: str
    confidence: float
    explicit_anchors: List[str] = field(default_factory=list)


@dataclass
class RequestUnit:
    id: str
    raw_text: str
    explicitness: str
    action_demand: str
    target_type: str
    target_location: str
    anchor_text: str
    evidence_hint: str
    confidence: float
    source_span_ids: List[str] = field(default_factory=list)
