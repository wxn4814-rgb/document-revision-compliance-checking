from __future__ import annotations

import re
from typing import Dict, List

from .models import DiscourseUnit


EXPLICIT_PATTERNS = [
    r"图\s*\d+",
    r"表\s*\d+",
    r"第\s*\d+(?:\.\d+)*\s*节",
    r"第\s*\d+(?:\.\d+)*\s*章",
    r"第\s*\d+\s*行",
    r"(?:方程|公式)\s*\(?\d+\)?",
    r"DualFocus\s*\[\d+\]",
]

TOPIC_TERMS = [
    "图例", "图注", "表注", "曲线颜色", "H值", "H1值", "高低值", "列顺序", "排序", "难到易",
    "基线方法", "基线", "方法", "定义", "变量", "概念", "含义", "说明", "解释", "讨论",
    "归因", "结论", "自我反思", "自反思", "DualFocus", "评估数据集", "数据集", "三个层级",
    "三个层次", "评估基准", "能力", "拼写错误", "校样", "表格", "映射",
]

DISCOURSE_PREFIXES = ["例如", "此外", "然而", "但", "但是", "因此", "另外", "同时", "首先", "其次", "最后"]


class DiscourseParser:
    def normalize(self, text: str) -> str:
        text = text.replace("\u3000", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def parse(self, raw_text: str) -> List[DiscourseUnit]:
        text = self.normalize(raw_text)
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

        units: List[DiscourseUnit] = []
        order = 0
        para_idx = 0

        for b_idx, block in enumerate(blocks):
            paragraphs = [p.strip() for p in block.split("\n") if p.strip()]
            for paragraph in paragraphs:
                chunks = self._segment_paragraph(paragraph)
                for chunk in chunks:
                    chunk = chunk.strip(" ，,;；。")
                    if not chunk:
                        continue
                    explicit_refs = self._extract_explicit_refs(chunk)
                    topic_refs = self._extract_topic_refs(chunk)
                    discourse_marker = self._extract_discourse_marker(chunk)
                    role_probs = self._infer_role_probs(chunk)
                    action_probs = self._infer_action_probs(chunk)
                    confidence = round(max(role_probs.values()) * 0.6 + max(action_probs.values()) * 0.4, 3)
                    units.append(
                        DiscourseUnit(
                            unit_id=f"DU-{order + 1}",
                            text=chunk,
                            block_index=b_idx,
                            paragraph_index=para_idx,
                            order_index=order,
                            discourse_marker=discourse_marker,
                            explicit_refs=explicit_refs,
                            topic_refs=topic_refs,
                            role_probs=role_probs,
                            action_probs=action_probs,
                            confidence=confidence,
                        )
                    )
                    order += 1
                para_idx += 1

        return units

    def _segment_paragraph(self, paragraph: str) -> List[str]:
        paragraph = paragraph.strip()
        if not paragraph:
            return []
        # 保留行号勘误 / 冒号类句子
        parts = re.split(r"(?<=[。！？!?；;])\s*", paragraph)
        results = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            results.append(part)
        return results

    def _extract_explicit_refs(self, text: str) -> List[str]:
        refs: List[str] = []
        for pattern in EXPLICIT_PATTERNS:
            refs.extend(re.findall(pattern, text))
        return list(dict.fromkeys(refs))

    def _extract_topic_refs(self, text: str) -> List[str]:
        refs = [term for term in TOPIC_TERMS if term in text]
        return list(dict.fromkeys(refs))

    def _extract_discourse_marker(self, text: str) -> str:
        for p in DISCOURSE_PREFIXES:
            if text.startswith(p):
                return p
        return ""

    def _infer_role_probs(self, text: str) -> Dict[str, float]:
        complaint = 0.12
        request = 0.12
        reason = 0.12
        context = 0.12

        if re.search(r"(建议|请|需要|应当|应该|我建议|我会把|能否|是否)", text):
            request += 0.9
        if text.endswith("？") or re.search(r"(代表什么|是否|能否|值得验证|必要又充分|相符|无需额外培训)", text):
            request += 0.55
            complaint += 0.25
        if re.search(r"(缺少|没有解释|没有说明|未提到|并未被提及|未明确定义|存在矛盾|缺乏深入讨论|不清晰|说服力较弱|相似|值得验证|必要又充分|表现不一致)", text):
            complaint += 0.8
        if re.search(r"(类似的是|DualFocus)", text):
            complaint += 0.95
            request += 0.30
        if re.search(r"(导致|因此|我不得不|重新阅读|后来在|可以从整篇文本中推断出来|作者将此归因于|这使得)", text):
            reason += 0.8
        if re.search(r"(列出了|列的顺序是|图\d+显示|图\d+展示|说明中提到)", text):
            context += 0.55
        if re.search(r"(第\d+行|校样阅读|拼写错误)", text):
            request += 0.35
            complaint += 0.35
        total = complaint + request + reason + context
        return {
            "complaint": round(complaint / total, 3),
            "request": round(request / total, 3),
            "reason": round(reason / total, 3),
            "context": round(context / total, 3),
        }

    def _infer_action_probs(self, text: str) -> Dict[str, float]:
        scores = {
            "add": 0.08,
            "clarify": 0.08,
            "revise": 0.08,
            "delete": 0.08,
            "reorganize": 0.08,
            "proofread": 0.08,
            "justify": 0.08,
            "compare": 0.08,
            "unknown": 0.08,
        }

        if re.search(r"(缺少|没有图例|补充|增加|并未被提及|未提到|文献依据|参考文献|引用依据|出处)", text):
            scores["add"] += 0.55
        if re.search(r"(解释|说明|定义|代表什么|含义|讨论|更详细|澄清|方程中)", text):
            scores["clarify"] += 1.05
        if re.search(r"(矛盾|不一致|修正|改写|修改|替换|统一修改|改成|改为|命名一致|语言风格|冗余|正式引用|表号|口语化|草稿式表述)", text):
            scores["revise"] += 0.8
        if re.search(r"(删除|去掉|去除|移除|删去)", text):
            scores["delete"] += 1.0
        if re.search(r"(互换|转换成|调整顺序|重组|表格或映射)", text):
            scores["reorganize"] += 0.8
        if re.search(r"(校样|拼写错误|不规范英文表达|typo|语病|第\d+行|通过自适应选择——>)", text) and not re.search(r"(方程中|公式|代表什么)", text):
            scores["proofread"] += 0.85
        if re.search(r"(值得验证|必要又充分|能否解决|是否相符|相符|说服力较弱)", text):
            scores["justify"] += 0.95
        if re.search(r"(类似的是|相似|DualFocus|自我反思)", text):
            scores["compare"] += 0.75

        total = sum(scores.values())
        return {k: round(v / total, 3) for k, v in scores.items()}
