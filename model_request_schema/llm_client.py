from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Dict

from config import EXPLICITNESS_CUES


class BaseLLMClient(ABC):
    @abstractmethod
    def extract_fields(self, span: str) -> Dict[str, Any]:
        raise NotImplementedError


class MockLLMClient(BaseLLMClient):
    """
    离线假客户端：为了先跑通流程。
    真实接入时，替换成 OpenAI / 本地模型客户端即可。
    """

    def extract_fields(self, span: str) -> Dict[str, Any]:
        if "图2" in span and "图注" in span:
            return {
                "explicitness": self._infer_explicitness(span),
                "action_demand": "修改",
                "target_type": "图表",
                "target_location": "显式",
                "anchor_text": "图2",
                "evidence_hint": "图注过于简单",
            }
        if "表3" in span and "有误" in span:
            return {
                "explicitness": self._infer_explicitness(span),
                "action_demand": "修正",
                "target_type": "图表",
                "target_location": "显式",
                "anchor_text": "表3",
                "evidence_hint": "有误",
            }
        if "实验设置" in span and ("不清楚" in span or "不明确" in span):
            return {
                "explicitness": self._infer_explicitness(span),
                "action_demand": "补充" if ("建议" in span or "补充" in span) else "澄清",
                "target_type": "方法",
                "target_location": "显式" if re.search(r"第\s*\d+(?:\.\d+)*\s*节", span) else "弱定位",
                "anchor_text": self._first_anchor(span),
                "evidence_hint": "不清楚",
            }
        if "引言" in span and ("过长" in span or "重新组织" in span):
            return {
                "explicitness": self._infer_explicitness(span),
                "action_demand": "重组",
                "target_type": "结构",
                "target_location": "弱定位",
                "anchor_text": "引言部分" if "引言部分" in span else "引言",
                "evidence_hint": "过长",
            }
        if "基线" in span and ("增加" in span or "补充" in span):
            return {
                "explicitness": self._infer_explicitness(span),
                "action_demand": "补充",
                "target_type": "证据",
                "target_location": "全局",
                "anchor_text": "",
                "evidence_hint": "缺少更强基线",
            }
        if "表现较差" in span or "为什么" in span:
            return {
                "explicitness": self._infer_explicitness(span),
                "action_demand": "澄清",
                "target_type": "方法",
                "target_location": "全局",
                "anchor_text": "",
                "evidence_hint": "表现较差",
            }
        if "语法" in span or "语言表达" in span:
            return {
                "explicitness": self._infer_explicitness(span),
                "action_demand": "修改",
                "target_type": "语言",
                "target_location": "全局",
                "anchor_text": "",
                "evidence_hint": "存在语言和语法问题",
            }

        return {
            "explicitness": self._infer_explicitness(span),
            "action_demand": "修改",
            "target_type": "清晰性",
            "target_location": "全局",
            "anchor_text": "",
            "evidence_hint": span[:20],
        }

    def _infer_explicitness(self, span: str) -> str:
        if any(cue in span for cue in EXPLICITNESS_CUES["显式"]):
            return "显式"
        return "隐式"

    def _first_anchor(self, span: str) -> str:
        patterns = [r"第\s*\d+(?:\.\d+)*\s*节", r"图\s*\d+", r"表\s*\d+"]
        for p in patterns:
            m = re.search(p, span)
            if m:
                return m.group(0)
        return ""


class OpenAIStyleLLMClient(BaseLLMClient):
    """
    一个可扩展的 API stub。
    这里不直接发网络请求，只提供接口形状。
    你后续接入真实 API 时，实现 extract_fields 即可。
    """

    def __init__(self, client: Any, model_name: str):
        self.client = client
        self.model_name = model_name

    def build_prompt(self, span: str) -> str:
        return f"""你是一个审稿意见结构化抽取器。
请把下面的中文审稿意见片段转换为 RequestUnit 字段。

字段枚举限制：
action_demand: [\"补充\", \"澄清\", \"修改\", \"删除\", \"重组\", \"修正\"]
target_type: [\"清晰性\", \"证据\", \"论断\", \"结构\", \"图表\", \"语言\", \"方法\", \"范围\"]
target_location: [\"显式\", \"弱定位\", \"全局\"]
explicitness: [\"显式\", \"隐式\"]

输出要求：
1. 只输出 JSON 对象
2. 必须包含键：explicitness, action_demand, target_type, target_location, anchor_text, evidence_hint
3. 不要输出解释

审稿意见片段：
{span}
"""

    def extract_fields(self, span: str) -> Dict[str, Any]:
        raise NotImplementedError("请在此处接入真实 API，并返回 dict 结果。")
