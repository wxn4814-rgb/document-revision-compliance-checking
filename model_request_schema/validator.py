from __future__ import annotations

import re
from typing import Any, Dict

from config import (
    ACTION_PATTERNS,
    ALLOWED_ACTIONS,
    ALLOWED_EXPLICITNESS,
    ALLOWED_LOCATIONS,
    ALLOWED_TARGETS,
    ALLOWED_WEAK_ANCHORS,
    EXPLICITNESS_CUES,
    EXPLICIT_PATTERNS,
    GENERIC_CONTEXT_WORDS,
    RATIONALE_CUES,
)


class RequestUnitValidator:
    def find_first_explicit(self, text: str) -> str:
        for p in EXPLICIT_PATTERNS:
            matches = re.findall(p, text, flags=re.IGNORECASE)
            if matches:
                return matches[0]
        return ""

    def validate_and_repair(self, span: str, data: Dict[str, Any]) -> Dict[str, Any]:
        action = data.get("action_demand", "")
        target = data.get("target_type", "")
        location = data.get("target_location", "")
        anchor = data.get("anchor_text", "") or ""
        evidence = data.get("evidence_hint", "") or ""
        explicitness = data.get("explicitness", "")

        if explicitness not in ALLOWED_EXPLICITNESS:
            explicitness = self._fallback_explicitness(span)

        if action not in ALLOWED_ACTIONS:
            action = self._fallback_action(span)

        if target not in ALLOWED_TARGETS:
            target = self._fallback_target(span)

        explicit_anchor = self.find_first_explicit(span)
        if explicit_anchor:
            location = "显式"
            if not anchor:
                anchor = explicit_anchor

        if location not in ALLOWED_LOCATIONS:
            if explicit_anchor:
                location = "显式"
            elif any(w in span for w in ALLOWED_WEAK_ANCHORS):
                location = "弱定位"
            else:
                location = "全局"

        if location == "显式" and not anchor:
            location = "全局"

        if not anchor and location == "弱定位":
            weak = [w for w in ALLOWED_WEAK_ANCHORS if w in span]
            if weak:
                weak.sort(key=len, reverse=True)
                anchor = weak[0]
            else:
                location = "全局"

        if anchor in GENERIC_CONTEXT_WORDS:
            anchor = ""
            if location == "弱定位":
                location = "全局"

        if not evidence:
            evidence = self._fallback_evidence_hint(span, anchor)

        confidence = 0.84 if data else 0.58

        return {
            "explicitness": explicitness,
            "action_demand": action,
            "target_type": target,
            "target_location": location,
            "anchor_text": anchor,
            "evidence_hint": evidence,
            "confidence": confidence,
        }

    def _fallback_explicitness(self, text: str) -> str:
        if any(cue in text for cue in EXPLICITNESS_CUES["显式"]):
            return "显式"
        return "隐式"

    def _fallback_action(self, text: str) -> str:
        for label, patterns in ACTION_PATTERNS.items():
            for p in patterns:
                if re.search(p, text):
                    return label
        if re.search(r"(为什么|如何|不清楚|不明确)", text):
            return "澄清"
        return "修改"

    def _fallback_target(self, text: str) -> str:
        if re.search(r"(图\s*\d+|表\s*\d+|图注|表注|图例|坐标轴)", text):
            return "图表"
        if re.search(r"(语法|表述|措辞|文字|语言|病句|错别字)", text):
            return "语言"
        if re.search(r"(结构|组织|顺序|逻辑|引言|结论|过长)", text):
            return "结构"
        if re.search(r"(实验设置|训练设置|参数|符号|定义|流程|方法细节)", text):
            return "方法"
        if re.search(r"(基线|消融|对比|引用|参考文献|统计显著|数据集)", text):
            return "证据"
        if re.search(r"(结论|论断|贡献|创新|夸大|支撑不足)", text):
            return "论断"
        if re.search(r"(局限|限制|适用范围|边界|泛化)", text):
            return "范围"
        return "清晰性"

    def _fallback_evidence_hint(self, text: str, anchor: str) -> str:
        for cue in RATIONALE_CUES:
            if cue in text:
                return cue
        tmp = text
        if anchor:
            tmp = re.sub(re.escape(anchor), "", tmp)
        tmp = re.sub(r"(请|建议|应该|需要|补充|增加|添加|提供|给出|讨论|解释|说明|修改|修正|重新组织|重组)", "", tmp)
        tmp = re.sub(r"\s+", " ", tmp).strip(" ，,;；。")
        return tmp or text
