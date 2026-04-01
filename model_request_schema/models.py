from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RequestUnit:
    id: str
    raw_text: str
    explicitness: str        # 显式 / 隐式
    action_demand: str       # 补充 / 澄清 / 修改 / 删除 / 重组 / 修正
    target_type: str         # 清晰性 / 证据 / 论断 / 结构 / 图表 / 语言 / 方法 / 范围
    target_location: str     # 显式 / 弱定位 / 全局
    anchor_text: str         # 如“第3节” / “图2” / “引言”
    evidence_hint: str       # 审稿人提出该请求的原因线索
    confidence: float        # 便于调试的启发式置信度
