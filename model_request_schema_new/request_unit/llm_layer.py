from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import List

from .config import EXPLICIT_REQUEST_CUES, RATIONALE_CUES, REASON_LEADING_CUES, WEAK_ANCHORS
from .models import CandidateSpan, SpanExtraction


class BaseLLMClient(ABC):
    @abstractmethod
    def extract_fields(self, span: CandidateSpan) -> SpanExtraction:
        raise NotImplementedError


class MockSemanticLLMClient(BaseLLMClient):
    """
    离线可测的语义层 mock。
    后续接真实模型时，只需替换本类。
    """

    def extract_fields(self, span: CandidateSpan) -> SpanExtraction:
        text = span.text
        anchor = self._infer_anchor(text, span.explicit_anchors)
        role = self._infer_role(text, span)
        explicitness = self._infer_explicitness(text)
        action = self._infer_action(text, role)
        target = self._infer_target_type(text, anchor)
        location = self._infer_location(anchor, text, span.weak_anchors)
        evidence_hint = self._infer_evidence_hint(text)
        weak_anchors = self._infer_weak_anchors(text, anchor, span.weak_anchors)
        target_entity = self._infer_target_entity(text, anchor, target)

        return SpanExtraction(
            span_id=span.span_id,
            raw_text=text,
            paragraph_index=span.paragraph_index,
            order_index=span.order_index,
            role=role,
            explicitness=explicitness,
            action_demand=action,
            target_type=target,
            target_location=location,
            anchor_text=anchor,
            weak_anchors=weak_anchors,
            target_entity=target_entity,
            evidence_hint=evidence_hint,
            confidence=self._infer_confidence(text, span, anchor, target_entity),
            explicit_anchors=span.explicit_anchors,
        )

    def _infer_role(self, text: str, span: CandidateSpan) -> str:
        if span.is_reason_candidate and not span.is_request_candidate:
            if "缺少" in text or "未明确定义" in text or "存在矛盾" in text or "不一致" in text:
                return "issue"
            return "reason"

        if re.search(r"(作者们需要|作者需要|建议|请|需要更详细|需要进一步|应当|应该)", text):
            return "request"

        if re.search(r"(缺少|未明确定义|缺乏深入讨论|存在矛盾|不清晰|不清楚|表现不一致)", text):
            return "issue"

        if any(text.startswith(cue) for cue in REASON_LEADING_CUES):
            return "reason"

        return "background"

    def _infer_explicitness(self, text: str) -> str:
        if any(cue in text for cue in EXPLICIT_REQUEST_CUES):
            return "显式"
        return "隐式"

    def _infer_action(self, text: str, role: str) -> str:
        if re.search(r"(缺少图例|缺少|没有图例|应补充|建议补充)", text):
            return "补充"

        if re.search(r"(未明确定义|定义.*什么|代表什么|解释|讨论|说明|需要更详细|建议说明|建议讨论)", text):
            return "澄清"

        if re.search(r"(存在矛盾|不一致)", text) and "需要更详细" not in text:
            return "修正"

        if re.search(r"(重新组织|重组|调整顺序|合并|拆分)", text):
            return "重组"

        if role == "reason":
            return "澄清"

        return "修改"

    def _infer_target_type(self, text: str, anchor: str) -> str:
        if re.search(r"(图例|图注|曲线颜色|缺少图例|图表说明)", text):
            return "图表"

        if re.search(r"(结论|矛盾|说服力|归因|讨论|表现不一致)", text):
            return "论断"

        if anchor.startswith("图") and re.search(r"(实验结果)", text):
            return "论断"

        if re.search(r"(基线方法|定义|方程|变量|方法|baseline)", text):
            return "方法"

        if re.search(r"(结构|顺序|组织|合并|拆分)", text):
            return "结构"

        if re.search(r"(结果|证据)", text):
            return "论断"

        return "清晰性"

    def _infer_location(self, anchor: str, text: str, weak_anchors: List[str]) -> str:
        if anchor and re.match(r"^(图|表|第)", anchor):
            return "显式"
        if anchor or weak_anchors or any(w in text for w in WEAK_ANCHORS):
            return "弱定位"
        return "全局"

    def _infer_anchor(self, text: str, explicit_anchors: List[str]) -> str:
        if explicit_anchors:
            return explicit_anchors[0]
        if "基线方法" in text:
            return "基线方法"
        if "图例" in text:
            return "图例"
        if "讨论" in text or "结果" in text:
            return "结果讨论"
        return ""

    def _infer_weak_anchors(self, text: str, anchor: str, span_weak_anchors: List[str]) -> List[str]:
        weak = list(span_weak_anchors)

        if anchor and not anchor.startswith(("图", "表", "第")) and anchor not in weak:
            weak.append(anchor)

        for w in WEAK_ANCHORS:
            if w in text and w not in weak:
                weak.append(w)

        return weak

    def _infer_target_entity(self, text: str, anchor: str, target_type: str) -> str:
        if anchor.startswith("图") and re.search(r"(图例|图注|曲线颜色|图表说明)", text):
            return f"{anchor}图例"

        if "基线方法" in text or "baseline" in text:
            return "基线方法定义"

        if re.search(r"(数据集配对|GSM8K.*PIQA|PIQA.*GSM8K)", text):
            return "数据集配对结论"

        if re.search(r"(归因|作者将此归因于|原因)", text):
            return "归因解释"

        if re.search(r"(讨论|更详细的讨论|深入讨论)", text):
            return "结果讨论"

        if re.search(r"(定义|变量|方程|公式)", text):
            return "方法定义"

        if anchor:
            return anchor

        if target_type == "图表":
            return "图表元素"

        return ""

    def _infer_evidence_hint(self, text: str) -> str:
        for cue in RATIONALE_CUES:
            if cue in text:
                return cue

        if "导致" in text:
            idx = text.index("导致")
            return text[idx: idx + 25]

        if "归因于" in text:
            idx = text.index("归因于")
            return text[idx: idx + 25]

        return text[:30]

    def _infer_confidence(self, text: str, span: CandidateSpan, anchor: str, target_entity: str) -> float:
        score = 0.55

        if span.explicit_anchors:
            score += 0.15
        if span.is_request_candidate:
            score += 0.10
        if re.search(r"(作者们需要|作者需要|建议|请|需要更详细|应当|应该)", text):
            score += 0.10
        if anchor:
            score += 0.05
        if target_entity:
            score += 0.05

        return round(min(score, 0.95), 3)