from __future__ import annotations

import re
from typing import List, Optional

from .models import DiscourseUnit, ObjectRef


class ObjectResolver:
    """
    原则：先识别 carrier + facet，再做同块前文继承。
    继承不是临时补丁，而是处理 reviewer 省略表达的通用机制。
    """

    def resolve(self, units: List[DiscourseUnit]) -> List[DiscourseUnit]:
        resolved: List[DiscourseUnit] = []
        history_by_block: dict[int, List[DiscourseUnit]] = {}
        for unit in units:
            prev_units = history_by_block.get(unit.block_index, [])
            unit.object_candidates = self._resolve_unit_objects(unit, prev_units)
            history_by_block.setdefault(unit.block_index, []).append(unit)
            resolved.append(unit)
        return resolved

    def _resolve_unit_objects(self, unit: DiscourseUnit, prev_units: List[DiscourseUnit]) -> List[ObjectRef]:
        text = unit.text
        explicit = unit.explicit_refs
        topics = unit.topic_refs
        candidates: List[ObjectRef] = []

        for ref in explicit:
            if ref.startswith("图"):
                candidates.extend(self._resolve_figure(ref, text, topics))
            elif ref.startswith("表"):
                candidates.extend(self._resolve_table(ref, text, topics))
            elif ref.startswith("第") and ref.endswith("行"):
                candidates.append(self._make_ref("line", [ref], topics, ref, "行文修正", f"{ref}表述修正", 0.88))
            elif ref.startswith("第"):
                candidates.append(self._make_ref("section", [ref], topics, ref, "节", ref, 0.72))
            elif "方程" in ref or "公式" in ref:
                candidates.append(self._make_ref("equation", [ref], topics, ref, "变量定义", f"{ref}变量定义", 0.88))
            elif ref.startswith("DualFocus"):
                candidates.append(self._make_ref("related_work", [ref], ["DualFocus"], ref, "相关方法比较", "DualFocus比较", 0.90))

        candidates.extend(self._resolve_conceptual(text, explicit, topics))

        # 如果当前只解析到 section/line 或抽象对象，且文本本身有可继承 facet，则补一个继承对象
        facet_hint = self._infer_facet_from_text(text, topics)
        concrete_discussed = self._has_discussed_target(candidates)
        only_positional = bool(candidates) and all(c.kind in {"section", "line"} for c in candidates)
        should_inherit = (not concrete_discussed or only_positional) and (bool(facet_hint) or self._is_pronominal(text) or unit.best_role() in {"complaint", "reason"})
        if should_inherit:
            inherited = self._inherit_from_context(unit, prev_units, facet_hint)
            if inherited is not None:
                candidates.append(inherited)
                unit.inherited_target_from = inherited.resolved_target
                unit.notes.append(f"inherited:{inherited.resolved_target}")

        if not candidates:
            name = explicit[0] if explicit else (topics[0] if topics else "未解析对象")
            candidates.append(self._make_ref("other", explicit, topics, name if explicit else "", topics[0] if topics else "", name, 0.40))

        seen = set()
        deduped: List[ObjectRef] = []
        for c in candidates:
            key = (c.kind, tuple(c.explicit_refs), tuple(c.topic_refs), c.carrier, c.facet, c.resolved_target)
            if key not in seen:
                deduped.append(c)
                seen.add(key)
        return deduped

    def _resolve_figure(self, ref: str, text: str, topics: List[str]) -> List[ObjectRef]:
        cands: List[ObjectRef] = []
        if re.search(r"(图例|曲线颜色|蓝色和红色|其他曲线并未被提及)", text):
            cands.append(self._make_ref("figure", [ref], ["图例"], ref, "图例", f"{ref}图例", 0.94))
        if re.search(r"(排序|H值|H1值|高到低|难到易|H越高|H越低)", text):
            cands.append(self._make_ref("figure", [ref], ["排序"], ref, "排序说明", f"{ref}排序说明", 0.92))
        if re.search(r"(表现不一致|关键实验结果)", text):
            cands.append(self._make_ref("result", [ref], ["实验结果"], ref, "结果解释", f"{ref}结果解释", 0.80))
            cands.append(self._make_ref("result", [ref], ["讨论"], "结果", "讨论", "结果讨论", 0.66))
        if not cands:
            cands.append(self._make_ref("figure", [ref], topics, ref, "", ref, 0.72))
        return cands

    def _resolve_table(self, ref: str, text: str, topics: List[str]) -> List[ObjectRef]:
        cands: List[ObjectRef] = []
        if re.search(r"(H值|H1值|高低值|意味着什么|含义)", text):
            cands.append(self._make_ref("table", [ref], ["H值"], ref, "H值含义", f"{ref}-H值含义说明", 0.94))
        if re.search(r"(列的顺序|互换|转换成|大小 m x n|大小 x m|列顺序)", text):
            cands.append(self._make_ref("table", [ref], ["列顺序"], ref, "列顺序", f"{ref}列顺序", 0.92))
        if not cands:
            cands.append(self._make_ref("table", [ref], topics, ref, "", ref, 0.72))
        return cands

    def _resolve_conceptual(self, text: str, explicit: List[str], topics: List[str]) -> List[ObjectRef]:
        cands: List[ObjectRef] = []
        if re.search(r"(基线方法|baseline)", text):
            cands.append(self._make_ref("method", explicit, ["基线方法"], "基线方法", "定义", "基线方法定义", 0.92))
        if re.search(r"(方程中.*代表什么|公式.*代表什么|\ba代表什么\b|变量)", text):
            carrier = explicit[0] if explicit else "方程/公式"
            cands.append(self._make_ref("equation", explicit, ["变量"], carrier, "变量定义", f"{carrier}变量定义", 0.90))
        if re.search(r"(表格或映射|概念及其含义)", text):
            cands.append(self._make_ref("concept", explicit, ["概念"], "概念", "映射", "概念映射", 0.86))
        if re.search(r"(校样|拼写错误|修复拼写错误|通过自适应选择——>)", text):
            carrier = explicit[0] if explicit else "文本表述"
            cands.append(self._make_ref("language", explicit, ["拼写错误"], carrier, "校对", "拼写/排版修正", 0.90))
        if re.search(r"(理性值得验证|合理性值得验证)", text):
            cands.append(self._make_ref("framework", explicit, ["三个层级"], "三层级认知过程模式", "理论合理性", "三层级认知过程模式-理论合理性", 0.90))
        if re.search(r"(必要又充分)", text):
            cands.append(self._make_ref("framework", explicit, ["三个层级"], "三层级认知过程模式", "必要充分性", "三层级认知过程模式-必要充分性", 0.92))
        if re.search(r"(能否解决.*MLLM认知过程)", text):
            cands.append(self._make_ref("framework", explicit, ["三个层级"], "三层级认知过程模式", "问题覆盖性", "三层级认知过程模式-问题覆盖性", 0.92))
        if re.search(r"(评估基准.*相符|能力.*相符)", text):
            cands.append(self._make_ref("framework", explicit, ["评估基准"], "三层级认知过程模式", "基准一致性", "三层级认知过程模式-基准一致性", 0.92))
        if re.search(r"(自我反思|自反思)", text):
            cands.append(self._make_ref("method", explicit, ["自我反思"], "提出的方法", "自反思替代性", "提出的方法-自反思替代性", 0.88))
        if re.search(r"(DualFocus|类似的是DualFocus)", text):
            cands.append(self._make_ref("related_work", explicit or ["DualFocus [1]"], ["DualFocus"], "相关工作", "相关方法比较", "DualFocus比较", 0.90))
        if re.search(r"(评估数据集相对较小|说服力较弱)", text):
            cands.append(self._make_ref("dataset", explicit, ["评估数据集"], "评估数据集", "规模充分性", "评估数据集规模充分性", 0.90))
        if re.search(r"(归因于|归因)", text):
            cands.append(self._make_ref("claim", explicit, ["归因"], "结论/解释", "归因解释", "归因解释", 0.84))
        if re.search(r"(数据集配对|GSM8K.*PIQA|PIQA.*GSM8K)", text):
            cands.append(self._make_ref("claim", explicit, ["数据集配对"], "结论", "数据集配对", "数据集配对结论", 0.88))
        if re.search(r"(结论存在矛盾|结论.*矛盾)", text):
            cands.append(self._make_ref("claim", explicit, ["结论"], "结论", "一致性", "结论一致性", 0.82))
        if re.search(r"(深入讨论|解释和讨论|结果讨论)", text):
            cands.append(self._make_ref("result", explicit, ["讨论"], "结果", "讨论", "结果讨论", 0.80))
        return cands

    def _has_discussed_target(self, candidates: List[ObjectRef]) -> bool:
        # section/line 的显式位置对象不算“讨论目标”，因为它们常只是证据位置
        return any(c.is_concrete() and c.kind not in {"section", "line"} for c in candidates)

    def _inherit_from_context(self, unit: DiscourseUnit, prev_units: List[DiscourseUnit], facet_hint: str) -> Optional[ObjectRef]:
        if not prev_units:
            return None
        role = unit.best_role()
        needs_inherit = self._is_pronominal(unit.text) or role in {"complaint", "reason", "request"} or bool(facet_hint)
        if not needs_inherit:
            return None
        recent_objects: List[ObjectRef] = []
        for prev in reversed(prev_units[-4:]):
            recent_objects.extend([o for o in prev.object_candidates if o.is_concrete() and o.kind not in {"section", "line"}])
        if not recent_objects:
            return None
        for obj in recent_objects:
            if facet_hint and self._facet_compatible(facet_hint, obj):
                return self._clone_inherited(obj, facet_hint)
        if self._is_pronominal(unit.text) or role in {"complaint", "reason"}:
            return self._clone_inherited(recent_objects[0], facet_hint or recent_objects[0].facet)
        return None

    def _is_pronominal(self, text: str) -> bool:
        return bool(re.search(r"^(它|它们|这|这些|该)", text))

    def _infer_facet_from_text(self, text: str, topics: List[str]) -> str:
        if re.search(r"(图例|曲线颜色|蓝色和红色|其他曲线并未被提及)", text):
            return "图例"
        if re.search(r"(排序|H值|H1值|高低值|高到低|难到易|H越高|H越低)", text):
            return "排序说明" if "排序" in text or "难到易" in text or "高到低" in text else "H值含义"
        if re.search(r"(意味着什么|含义|解释|说明)", text):
            return "H值含义" if any(t in topics for t in ["H值", "H1值"]) or "高低值" in text else "说明"
        if re.search(r"(互换|转换成|列顺序|大小 m x n|m 代表.*n 代表)", text):
            return "列顺序"
        if re.search(r"(归因)", text):
            return "归因解释"
        if re.search(r"(讨论|表现不一致)", text):
            return "讨论"
        return ""

    def _facet_compatible(self, facet: str, obj: ObjectRef) -> bool:
        if facet == obj.facet:
            return True
        family = {
            "H值含义": {"H值含义", "说明"},
            "排序说明": {"排序说明", "排序"},
            "图例": {"图例"},
            "列顺序": {"列顺序", "方法"},
            "讨论": {"讨论", "结果解释", "归因解释"},
            "归因解释": {"归因解释", "讨论"},
        }
        return obj.facet in family.get(facet, {facet})

    def _clone_inherited(self, obj: ObjectRef, facet: str) -> ObjectRef:
        resolved_target = obj.resolved_target
        if facet and obj.carrier:
            if facet == "H值含义":
                resolved_target = f"{obj.carrier}-H值含义说明"
            elif facet == "排序说明":
                resolved_target = f"{obj.carrier}排序说明"
            elif facet == "图例":
                resolved_target = f"{obj.carrier}图例"
            elif facet == "列顺序":
                resolved_target = f"{obj.carrier}列顺序"
            elif facet == "讨论":
                resolved_target = "结果讨论"
            elif facet == "归因解释":
                resolved_target = "归因解释"
        return ObjectRef(
            ref_id=f"OBJ::{resolved_target}",
            kind=obj.kind,
            explicit_refs=list(obj.explicit_refs),
            topic_refs=list(dict.fromkeys(obj.topic_refs + ([facet] if facet else []))),
            carrier=obj.carrier,
            facet=facet or obj.facet,
            resolved_target=resolved_target,
            confidence=max(0.56, obj.confidence - 0.08),
            inherited=True,
        )

    def _make_ref(self, kind: str, explicit_refs: List[str], topic_refs: List[str], carrier: str, facet: str, resolved_target: str, confidence: float) -> ObjectRef:
        return ObjectRef(
            ref_id=f"OBJ::{resolved_target}",
            kind=kind,  # type: ignore[arg-type]
            explicit_refs=list(dict.fromkeys(explicit_refs)),
            topic_refs=list(dict.fromkeys(topic_refs)),
            carrier=carrier,
            facet=facet,
            resolved_target=resolved_target,
            confidence=confidence,
            inherited=False,
        )
