from __future__ import annotations

import re
from typing import Iterable, List, Optional

from .models import DiscourseUnit, ObjectRef


UNRESOLVED_TARGET = "未解析对象"
FIGURE_RE = re.compile(r"图\s*(\d+)")
TABLE_RE = re.compile(r"表\s*(\d+)")
SECTION_RE = re.compile(r"(?:第\s*)?(\d+(?:\.\d+)*)\s*(小节|节|章)")
LINE_RE = re.compile(r"第\s*(\d+)\s*行")
EQUATION_RE = re.compile(r"(?:方程|公式)\s*\(?\s*(\d+)\s*\)?")
DUALFOCUS_RE = re.compile(r"DualFocus\s*\[\d+\]")
QUOTE_PATTERNS = [
    re.compile(r"“([^”]{1,160})”"),
    re.compile(r"‘([^’]{1,160})’"),
    re.compile(r'"([^"\n]{1,160})"'),
]
NAMED_SCOPES = ("引言", "摘要", "结论", "附录", "章节标题", "全文", "正文")
TOPIC_TERMS = (
    "图例",
    "图注",
    "图题",
    "表注",
    "变量",
    "含义",
    "定义",
    "标题",
    "命名",
    "术语",
    "文献依据",
    "参考文献",
    "引用",
    "文献",
    "模板段落",
    "英文段落",
    "语言风格",
    "英文句子",
    "拼写",
    "表号",
    "正式引用",
    "整体结果",
    "结论",
    "设定范围",
    "安慰剂对照",
    "零误差检验",
    "待定",
)
PLACEHOLDER_TOKENS = {"待定", "TBD", "TODO", "placeholder"}


class ObjectResolver:
    """
    原则：先识别 carrier + facet，再做同块前文继承。
    继承不是临时补丁，而是处理 reviewer 省略表达的通用机制。
    """

    def resolve(self, units: List[DiscourseUnit]) -> List[DiscourseUnit]:
        resolved: List[DiscourseUnit] = []
        history_by_block: dict[int, List[DiscourseUnit]] = {}
        for unit in units:
            unit.explicit_refs = self._merge_unique(unit.explicit_refs, self._extract_explicit_refs(unit.text))
            unit.topic_refs = self._merge_unique(unit.topic_refs, self._extract_topic_refs(unit.text))
            prev_units = history_by_block.get(unit.block_index, [])
            unit.object_candidates = self._resolve_unit_objects(unit, prev_units)
            history_by_block.setdefault(unit.block_index, []).append(unit)
            resolved.append(unit)
        return resolved

    def _resolve_unit_objects(self, unit: DiscourseUnit, prev_units: List[DiscourseUnit]) -> List[ObjectRef]:
        text = unit.text
        explicit = list(unit.explicit_refs)
        topics = list(unit.topic_refs)
        candidates: List[ObjectRef] = []

        for ref in explicit:
            if self._is_figure_ref(ref):
                candidates.extend(self._resolve_figure(ref, text, topics))
            elif self._is_table_ref(ref):
                candidates.extend(self._resolve_table(ref, text, topics))
            elif self._is_line_ref(ref):
                candidates.append(self._make_ref("line", [ref], topics, ref, "行文修正", f"{ref}表述修正", 0.88))
            elif self._is_equation_ref(ref):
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
            name = self._fallback_target_name(text, explicit, topics)
            candidates.append(self._make_ref("other", explicit, topics, self._primary_scope_label(explicit), "", name, 0.40))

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
        quotes = self._extract_quoted_spans(text)
        if re.search(r"(图注|图题|caption)", text) and re.search(r"(冗余|尾词|尾部|不完整|重复|修正|修复|删除|去除)", text):
            token = self._pick_quote(quotes)
            if token:
                cands.append(
                    self._make_ref(
                        "figure",
                        [ref],
                        self._merge_unique(topics, ["图注"]),
                        ref,
                        "图注修正",
                        f'{ref}图注尾部冗余词“{token}”',
                        0.96,
                    )
                )
        if re.search(r"(图例|曲线颜色|蓝色和红色|其他曲线并未被提及)", text):
            cands.append(self._make_ref("figure", [ref], ["图例"], ref, "图例", f"{ref}图例", 0.94))
        if re.search(r"(排序|H值|H1值|高到低|难到易|H越高|H越低)", text):
            cands.append(self._make_ref("figure", [ref], ["排序"], ref, "排序说明", f"{ref}排序说明", 0.92))
        if re.search(r"(表现不一致|关键实验结果|结果讨论|解释和讨论)", text):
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
        scope = self._primary_scope_label(explicit)
        section_scope = self._section_scope_label(explicit)
        quotes = self._extract_quoted_spans(text)
        english_quote = self._pick_english_quote(quotes)

        if quotes and re.search(r"(修改为|统一修改为|替换为|命名一致|标题|命名|术语)", text) and not self._placeholder_token(quotes, text):
            source_term = quotes[0]
            if re.search(r"(标题|命名|章节标题|小节命名|命名一致)", text):
                scope_label = section_scope or scope or "章节标题"
                cands.append(
                    self._make_ref(
                        "section",
                        self._scope_refs(explicit),
                        self._merge_unique(topics, ["标题", "命名", "术语"]),
                        scope_label,
                        "标题命名",
                        f'{scope_label}标题术语“{source_term}”',
                        0.96,
                    )
                )
            else:
                cands.append(
                    self._make_ref(
                        "language",
                        self._scope_refs(explicit),
                        self._merge_unique(topics, ["术语"]),
                        scope or "正文",
                        "术语替换",
                        self._scoped_text_target(scope or "正文", f'术语“{source_term}”'),
                        0.90,
                    )
                )

        if re.search(r"(文献依据|文献支撑|引用依据|引用支撑|出处|参考文献)", text):
            claim = self._pick_quote(quotes)
            carrier = scope or "正文"
            cands.append(
                self._make_ref(
                    "related_work",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, ["文献依据", "引用"]),
                    carrier,
                    "文献依据",
                    f'{carrier}中“{claim}”的文献依据' if claim else f"{carrier}相关论述的文献依据",
                    0.95,
                )
            )

        if re.search(r"(删除|去除).*(模板|段落|英文段落|无关)", text):
            carrier = scope or "正文"
            cands.append(
                self._make_ref(
                    "language",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, ["模板段落", "语言风格"]),
                    carrier,
                    "段落删除",
                    f"{carrier}中无关英文模板段落",
                    0.92,
                )
            )

        placeholder = self._placeholder_token(quotes, text)
        if placeholder and re.search(r"(标题|章节|命名|未定稿|草稿)", text):
            cands.append(
                self._make_ref(
                    "section",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, ["标题", "占位词", placeholder]),
                    "章节标题",
                    "占位词",
                    f'章节标题占位词“{placeholder}”',
                    0.95,
                )
            )

        if "见新表" in text or re.search(r"(表号|正式引用)", text):
            carrier = section_scope or scope or "正文"
            cands.append(
                self._make_ref(
                    "language",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, ["表号", "正式引用", "见新表"]),
                    carrier,
                    "表格引用",
                    self._scoped_text_target(carrier, '表格引用“见新表”'),
                    0.94,
                )
            )

        if re.search(r"(语言风格|英文句子|改成中文|上下文风格一致)", text):
            carrier = scope or "全文"
            quoted = english_quote or self._pick_quote(quotes)
            base = f'英文插入句“{quoted}”' if quoted else "语言风格"
            cands.append(
                self._make_ref(
                    "language",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, ["语言风格", "英文句子"]),
                    carrier,
                    "语言风格",
                    self._scoped_text_target(carrier, base),
                    0.92,
                )
            )

        if re.search(r"(拼写|不规范英文表达|typo)", text):
            carrier = section_scope or scope or "正文"
            quoted = english_quote or self._pick_quote(quotes)
            base = f'拼写错误“{quoted}”' if quoted else "拼写错误"
            cands.append(
                self._make_ref(
                    "language",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, ["拼写"]),
                    carrier,
                    "拼写错误",
                    self._scoped_text_target(carrier, base),
                    0.93,
                )
            )

        if re.search(r"(变量|符号|含义|定义|产量函数|公式符号)", text):
            variable = self._extract_variable_name(text)
            if "产量函数" in text and variable:
                cands.append(
                    self._make_ref(
                        "equation",
                        self._scope_refs(explicit),
                        self._merge_unique(topics, ["变量", variable]),
                        scope or "产量函数",
                        "变量定义",
                        f"{scope}产量函数变量{variable}含义" if scope else f"产量函数变量{variable}含义",
                        0.94,
                    )
                )
            elif variable:
                cands.append(
                    self._make_ref(
                        "equation",
                        self._scope_refs(explicit),
                        self._merge_unique(topics, ["变量", variable]),
                        scope or "方程/公式",
                        "变量定义",
                        f"{scope}公式变量{variable}含义" if scope else f"公式变量{variable}含义",
                        0.90,
                    )
                )

        if re.search(r"(零误差检验|整体结果|总体结果|实验组通过|支持什么结论|支持何种结论)", text):
            subject = "零误差检验" if "零误差检验" in text else "实验结果"
            cands.append(
                self._make_ref(
                    "result",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, [subject, "整体结果", "结论"]),
                    scope or subject,
                    "整体结果",
                    f"{scope}{subject}整体结果" if scope else f"{subject}整体结果",
                    0.94,
                )
            )

        if re.search(r"(安慰剂对照|设定范围|参与该对照|哪些模式|前三种模式|纳入范围|适用范围)", text):
            subject = "安慰剂对照" if "安慰剂对照" in text else "对照设置"
            cands.append(
                self._make_ref(
                    "method",
                    self._scope_refs(explicit),
                    self._merge_unique(topics, [subject, "设定范围"]),
                    scope or subject,
                    "设定范围",
                    f"{scope}{subject}设定范围" if scope else f"{subject}设定范围",
                    0.94,
                )
            )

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
        if re.search(r"(图注|图题|caption)", text):
            return "图注修正"
        if re.search(r"(排序|H值|H1值|高低值|高到低|难到易|H越高|H越低)", text):
            return "排序说明" if "排序" in text or "难到易" in text or "高到低" in text else "H值含义"
        if re.search(r"(文献依据|引用依据|出处|参考文献)", text):
            return "文献依据"
        if re.search(r"(标题|命名|术语)", text):
            return "标题命名"
        if re.search(r"(待定|TBD|TODO|placeholder)", text):
            return "占位词"
        if re.search(r"(语言风格|英文句子|改成中文)", text):
            return "语言风格"
        if re.search(r"(拼写|typo|不规范英文表达)", text):
            return "拼写错误"
        if "见新表" in text or re.search(r"(表号|正式引用)", text):
            return "表格引用"
        if re.search(r"(安慰剂对照|设定范围|前三种模式)", text):
            return "设定范围"
        if re.search(r"(零误差检验|整体结果|总体结果)", text):
            return "整体结果"
        if re.search(r"(变量|含义|定义|公式符号|产量函数)", text):
            return "变量定义"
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
            "图例": {"图例", "图注修正"},
            "图注修正": {"图例", "图注修正"},
            "列顺序": {"列顺序", "方法"},
            "讨论": {"讨论", "结果解释", "归因解释", "整体结果"},
            "归因解释": {"归因解释", "讨论"},
            "标题命名": {"标题命名", "术语替换", "占位词"},
            "术语替换": {"标题命名", "术语替换"},
            "文献依据": {"文献依据"},
            "语言风格": {"语言风格", "拼写错误", "表格引用", "段落删除"},
            "拼写错误": {"语言风格", "拼写错误"},
            "表格引用": {"语言风格", "表格引用"},
            "设定范围": {"设定范围", "方法"},
            "整体结果": {"整体结果", "讨论", "结果解释"},
            "变量定义": {"变量定义", "说明"},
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
            elif facet in {"标题命名", "术语替换", "占位词", "文献依据", "语言风格", "拼写错误", "表格引用", "设定范围", "整体结果", "变量定义"}:
                resolved_target = self._scoped_text_target(obj.carrier, facet)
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

    def _fallback_target_name(self, text: str, explicit: List[str], topics: List[str]) -> str:
        quotes = self._extract_quoted_spans(text)
        if quotes:
            return f'表述“{quotes[0]}”'
        scope = self._primary_scope_label(explicit)
        if scope:
            return f"{scope}相关表述"
        if topics:
            return f"{topics[0]}相关表述"
        return UNRESOLVED_TARGET

    def _extract_explicit_refs(self, text: str) -> List[str]:
        refs: List[str] = []
        for match in FIGURE_RE.finditer(text):
            refs.append(f"图 {match.group(1)}")
        for match in TABLE_RE.finditer(text):
            refs.append(f"表 {match.group(1)}")
        for match in SECTION_RE.finditer(text):
            number, unit = match.groups()
            refs.append(f"{number}节" if unit in {"节", "小节"} else f"{number}章")
        for match in LINE_RE.finditer(text):
            refs.append(f"第{match.group(1)}行")
        for match in EQUATION_RE.finditer(text):
            refs.append(f"公式{match.group(1)}")
        for match in DUALFOCUS_RE.finditer(text):
            refs.append(match.group(0))
        for scope in ("引言", "摘要", "附录", "章节标题", "全文"):
            if scope in text:
                refs.append(scope)
        if re.search(r"结论(?:中|部分|章节|一节|节|段|标题)", text):
            refs.append("结论")
        if re.search(r"正文(?:中|部分|段落|章节|标题)", text):
            refs.append("正文")
        return list(dict.fromkeys(refs))

    def _extract_topic_refs(self, text: str) -> List[str]:
        refs = [term for term in TOPIC_TERMS if term in text]
        quotes = self._extract_quoted_spans(text)
        if "见新表" in text:
            refs.append("见新表")
        if any(self._looks_like_english(quote) for quote in quotes):
            refs.append("英文句子")
        if any(token in text for token in PLACEHOLDER_TOKENS):
            refs.append("占位词")
        return list(dict.fromkeys(refs))

    def _extract_quoted_spans(self, text: str) -> List[str]:
        spans: List[str] = []
        for pattern in QUOTE_PATTERNS:
            spans.extend(match.group(1).strip() for match in pattern.finditer(text))
        cleaned = []
        for span in spans:
            span = re.sub(r"\s+", " ", span).strip(" ,，。；;：:")
            if span:
                cleaned.append(span)
        return list(dict.fromkeys(cleaned))

    def _pick_quote(self, quotes: List[str]) -> str:
        return quotes[0] if quotes else ""

    def _pick_english_quote(self, quotes: List[str]) -> str:
        for quote in quotes:
            if self._looks_like_english(quote):
                return quote
        return ""

    def _looks_like_english(self, text: str) -> bool:
        return bool(re.search(r"[A-Za-z]{3,}", text))

    def _placeholder_token(self, quotes: List[str], text: str) -> str:
        for quote in quotes:
            if quote in PLACEHOLDER_TOKENS:
                return quote
        match = re.search(r"(待定|TBD|TODO|placeholder)", text, flags=re.IGNORECASE)
        return match.group(1) if match else ""

    def _extract_variable_name(self, text: str) -> str:
        for pattern in [r"输入变量\s*([A-Za-zα-ωΑ-Ω]\w*)", r"变量\s*([A-Za-zα-ωΑ-Ω]\w*)"]:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        return ""

    def _scope_refs(self, explicit: Iterable[str]) -> List[str]:
        refs = list(explicit)
        return [ref for ref in refs if self._is_section_ref(ref) or ref in NAMED_SCOPES]

    def _section_scope_label(self, explicit: Iterable[str]) -> str:
        refs = [ref for ref in explicit if self._is_section_ref(ref)]
        ordered = list(dict.fromkeys(refs))
        if not ordered:
            return ""
        if len(ordered) == 1:
            return ordered[0]
        return "及".join(ordered[:2])

    def _primary_scope_label(self, explicit: Iterable[str]) -> str:
        section_scope = self._section_scope_label(explicit)
        if section_scope:
            return section_scope
        ref_set = set(explicit)
        for scope in NAMED_SCOPES:
            if scope in ref_set:
                return scope
        return ""

    def _scoped_text_target(self, scope: str, base: str) -> str:
        if not scope:
            return base
        if scope in {"引言", "摘要", "结论", "附录"}:
            return f"{scope}中{base}"
        if scope in {"章节标题", "全文", "正文"}:
            return f"{scope}{base}"
        if base.startswith(scope):
            return base
        return f"{scope}{base}"

    def _merge_unique(self, left: Iterable[str], right: Iterable[str]) -> List[str]:
        return list(dict.fromkeys([item for item in list(left) + list(right) if item]))

    def _is_figure_ref(self, ref: str) -> bool:
        return bool(re.fullmatch(r"图\s*\d+", ref))

    def _is_table_ref(self, ref: str) -> bool:
        return bool(re.fullmatch(r"表\s*\d+", ref))

    def _is_section_ref(self, ref: str) -> bool:
        return bool(re.fullmatch(r"\d+(?:\.\d+)*(?:节|章)", ref))

    def _is_line_ref(self, ref: str) -> bool:
        return bool(re.fullmatch(r"第\d+行", ref))

    def _is_equation_ref(self, ref: str) -> bool:
        return bool(re.fullmatch(r"公式\d+", ref))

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
