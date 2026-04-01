from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class RequestUnit:
    id: str
    raw_text: str
    action_demand: str       # 补充 / 澄清 / 修改 / 删除 / 重组 / 修正
    target_type: str         # 清晰性 / 证据 / 论断 / 结构 / 图表 / 语言 / 方法 / 范围
    target_location: str     # 显式 / 弱定位 / 全局
    anchor_text: str         # 如“第3节” / “图2” / “引言”
    evidence_hint: str       # 审稿人提出该请求的原因线索
    confidence: float        # 便于调试的启发式置信度


class RequestUnitExtractorZHLLM:
    """
    中文审稿意见 -> RequestUnit
    方案：规则切分 + LLM 抽字段 + 规则校验

    说明：
    1. 当前默认使用 mock_llm_client，便于离线测试。
    2. 你后续只需要把 llm_client 替换成真实模型调用即可。
    """

    ALLOWED_ACTIONS = {"补充", "澄清", "修改", "删除", "重组", "修正"}
    ALLOWED_TARGETS = {"清晰性", "证据", "论断", "结构", "图表", "语言", "方法", "范围"}
    ALLOWED_LOCATIONS = {"显式", "弱定位", "全局"}

    EXPLICIT_PATTERNS = [
        r"第\s*\d+(?:\.\d+)*\s*节",
        r"第\s*\d+(?:\.\d+)*\s*章",
        r"第\s*\d+\s*部分",
        r"图\s*\d+",
        r"表\s*\d+",
        r"公式\s*\(?\d+\)?",
        r"算法\s*\d+",
        r"附录\s*[A-Za-z0-9一二三四五六七八九十]",
        r"第\s*\d+\s*行",
    ]

    ALLOWED_WEAK_ANCHORS = [
        "摘要", "引言", "相关工作", "背景", "实验设置", "训练设置",
        "实验结果", "结论", "局限性", "限制", "图注", "表注",
        "坐标轴", "图例", "标题", "证明", "符号", "定义", "记号",
        "摘要部分", "引言部分", "结论部分"
    ]

    PARALLEL_CONNECTORS = [r"并且", r"而且", r"同时", r"此外", r"另外", r"以及"]

    STOP_FRAGMENTS = {
        "写得很好", "很有意思", "文章整体不错", "工作很有价值", "感谢作者", "我很喜欢这篇文章"
    }

    def __init__(self, llm_client: Optional[Callable[[str], Dict]] = None):
        self.llm_client = llm_client or self._mock_llm_client

    def extract(self, review_text: str) -> List[RequestUnit]:
        review_text = self._normalize(review_text)
        spans = self._segment(review_text)

        units: List[RequestUnit] = []
        for idx, span in enumerate(spans, start=1):
            if self._is_non_request(span):
                continue

            llm_result = self._extract_fields_by_llm(span)
            fixed = self._validate_and_repair(span, llm_result)

            units.append(
                RequestUnit(
                    id=f"RU-{idx}",
                    raw_text=span,
                    action_demand=fixed["action_demand"],
                    target_type=fixed["target_type"],
                    target_location=fixed["target_location"],
                    anchor_text=fixed["anchor_text"],
                    evidence_hint=fixed["evidence_hint"],
                    confidence=fixed["confidence"],
                )
            )
        return units

    # =========================
    # 规则切分
    # =========================
    def _normalize(self, text: str) -> str:
        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _segment(self, text: str) -> List[str]:
        coarse = re.split(r"(?<=[。；！？!?;])\s*", text)
        spans: List[str] = []
        for chunk in coarse:
            chunk = chunk.strip(" ，,;；。")
            if not chunk:
                continue
            spans.extend(self._split_on_connectors(chunk))
        return [s for s in (self._clean_span(x) for x in spans) if s]

    def _split_on_connectors(self, text: str) -> List[str]:
        spans = [text]
        for conn in self.PARALLEL_CONNECTORS:
            new_spans: List[str] = []
            for span in spans:
                parts = re.split(conn, span)
                if len(parts) <= 1:
                    new_spans.append(span)
                    continue

                tentative = [p.strip(" ，,") for p in parts if p.strip(" ，,")]
                if len(tentative) != 2:
                    new_spans.append(span)
                    continue

                left, right = tentative
                if self._should_split_pair(left, right):
                    new_spans.extend([left, right])
                else:
                    new_spans.append(span)
            spans = new_spans
        return spans

    def _should_split_pair(self, left: str, right: str) -> bool:
        left_req = self._looks_request_like(left)
        right_req = self._looks_request_like(right)

        if left_req and right_req:
            return True

        left_anchor = self._find_first_explicit(left)
        right_anchor = self._find_first_explicit(right)
        if left_anchor and right_anchor and left_anchor != right_anchor:
            return True

        if left_req and re.match(r"^(讨论|解释|说明|分析|补充|增加|添加|给出|修正|更正|澄清)", right):
            return True

        return False

    def _find_first_explicit(self, text: str) -> str:
        for p in self.EXPLICIT_PATTERNS:
            matches = re.findall(p, text, flags=re.IGNORECASE)
            if matches:
                return matches[0]
        return ""

    def _looks_request_like(self, text: str) -> bool:
        cue_words = ["应该", "建议", "需要", "请", "不清楚", "不明确", "为什么", "如何", "补充", "修改", "讨论"]
        return any(w in text for w in cue_words) and len(text) >= 4

    def _is_non_request(self, text: str) -> bool:
        low = text.strip()
        if len(low) < 2:
            return True
        return any(phrase in low for phrase in self.STOP_FRAGMENTS) and not self._looks_request_like(low)

    def _clean_span(self, text: str) -> str:
        text = text.strip(" ，,;；。")
        text = re.sub(r"^(请|建议)\s*", "", text)
        return text.strip()

    # =========================
    # LLM 抽字段
    # =========================
    def _build_prompt(self, span: str) -> str:
        return f'''你是一个审稿意见结构化抽取器。\n
请把下面的中文审稿意见片段转换为 RequestUnit 字段。\n
字段枚举限制：\naction_demand: ["补充", "澄清", "修改", "删除", "重组", "修正"]\ntarget_type: ["清晰性", "证据", "论断", "结构", "图表", "语言", "方法", "范围"]\ntarget_location: ["显式", "弱定位", "全局"]\n\n输出要求：\n1. 只输出 JSON 对象\n2. 必须包含键：action_demand, target_type, target_location, anchor_text, evidence_hint\n3. 不要输出解释\n\n审稿意见片段：\n{span}\n'''

    def _extract_fields_by_llm(self, span: str) -> Dict:
        prompt = self._build_prompt(span)
        result = self.llm_client(prompt)
        if not isinstance(result, dict):
            return {}
        return result

    # =========================
    # 规则校验与修复
    # =========================
    def _validate_and_repair(self, span: str, data: Dict) -> Dict:
        action = data.get("action_demand", "")
        target = data.get("target_type", "")
        location = data.get("target_location", "")
        anchor = data.get("anchor_text", "") or ""
        evidence = data.get("evidence_hint", "") or ""

        if action not in self.ALLOWED_ACTIONS:
            action = self._fallback_action(span)

        if target not in self.ALLOWED_TARGETS:
            target = self._fallback_target(span)

        explicit_anchor = self._find_first_explicit(span)
        if explicit_anchor:
            location = "显式"
            if not anchor:
                anchor = explicit_anchor

        if location not in self.ALLOWED_LOCATIONS:
            if explicit_anchor:
                location = "显式"
            elif any(w in span for w in self.ALLOWED_WEAK_ANCHORS):
                location = "弱定位"
            else:
                location = "全局"

        if location == "显式" and not anchor:
            location = "全局"

        if not anchor and location == "弱定位":
            weak = [w for w in self.ALLOWED_WEAK_ANCHORS if w in span]
            if weak:
                weak.sort(key=len, reverse=True)
                anchor = weak[0]
            else:
                location = "全局"

        if not evidence:
            evidence = self._fallback_evidence_hint(span, anchor)

        confidence = 0.82 if data else 0.58

        return {
            "action_demand": action,
            "target_type": target,
            "target_location": location,
            "anchor_text": anchor,
            "evidence_hint": evidence,
            "confidence": confidence,
        }

    def _fallback_action(self, text: str) -> str:
        if re.search(r"(有误|错误|不一致|修正|更正|纠正)", text):
            return "修正"
        if re.search(r"(删除|删去|去掉|移除)", text):
            return "删除"
        if re.search(r"(重组|重构|重排|重新组织)", text):
            return "重组"
        if re.search(r"(补充|增加|添加|提供|给出)", text):
            return "补充"
        if re.search(r"(不清楚|不明确|解释|说明|为什么|如何)", text):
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
        cues = ["不清楚", "不明确", "有误", "过于简单", "过长", "表现较差", "夸大", "支撑不足"]
        for cue in cues:
            if cue in text:
                return cue
        tmp = text
        if anchor:
            tmp = re.sub(re.escape(anchor), "", tmp)
        tmp = re.sub(r"(请|建议|应该|需要|补充|增加|添加|提供|给出|讨论|解释|说明|修改|修正|重新组织|重组)", "", tmp)
        tmp = re.sub(r"\s+", " ", tmp).strip(" ，,;；。")
        return tmp or text

    # =========================
    # mock LLM
    # =========================
    def _mock_llm_client(self, prompt: str) -> Dict:
        """
        离线假客户端：为了先跑通流程。
        真实接入时，把整个 __init__ 里的 llm_client 替换掉即可。
        """
        m = re.search(r"审稿意见片段：\n(.+)$", prompt, flags=re.S)
        span = m.group(1).strip() if m else prompt

        # 简单模拟一些常见情况
        if "图2" in span and "图注" in span:
            return {
                "action_demand": "修改",
                "target_type": "图表",
                "target_location": "显式",
                "anchor_text": "图2",
                "evidence_hint": "图注过于简单",
            }
        if "表3" in span and "有误" in span:
            return {
                "action_demand": "修正",
                "target_type": "图表",
                "target_location": "显式",
                "anchor_text": "表3",
                "evidence_hint": "有误",
            }
        if "实验设置" in span and ("不清楚" in span or "不明确" in span):
            return {
                "action_demand": "补充",
                "target_type": "方法",
                "target_location": "显式" if self._find_first_explicit(span) else "弱定位",
                "anchor_text": self._find_first_explicit(span),
                "evidence_hint": "不清楚",
            }
        if "引言" in span and ("过长" in span or "重新组织" in span):
            return {
                "action_demand": "重组",
                "target_type": "结构",
                "target_location": "弱定位",
                "anchor_text": "引言部分" if "引言部分" in span else "引言",
                "evidence_hint": "过长",
            }
        if "基线" in span:
            return {
                "action_demand": "补充",
                "target_type": "证据",
                "target_location": "全局",
                "anchor_text": "",
                "evidence_hint": "缺少更强基线",
            }
        if "表现较差" in span or "为什么" in span:
            return {
                "action_demand": "澄清",
                "target_type": "方法",
                "target_location": "全局",
                "anchor_text": "",
                "evidence_hint": "表现较差",
            }
        if "语法" in span or "语言表达" in span:
            return {
                "action_demand": "修改",
                "target_type": "语言",
                "target_location": "全局",
                "anchor_text": "",
                "evidence_hint": "存在语言和语法问题",
            }

        return {
            "action_demand": "修改",
            "target_type": "清晰性",
            "target_location": "全局",
            "anchor_text": "",
            "evidence_hint": span[:20],
        }


EXAMPLE_COMMENTS = [
    "第4节的实验设置不清楚，建议补充更详细的说明。",
    "图2的图注过于简单，并且表3中的结果似乎有误。",
    "引言部分过长，建议重新组织结构。",
    "建议增加更强的基线模型，并讨论为什么该方法在小数据集上表现较差。",
    "全文存在一些语言表达和语法问题。",
]


def run_demo() -> None:
    extractor = RequestUnitExtractorZHLLM()
    for i, comment in enumerate(EXAMPLE_COMMENTS, start=1):
        print(f"\n{'=' * 24} COMMENT {i} {'=' * 24}")
        print(comment)
        units = extractor.extract(comment)
        print(json.dumps([asdict(u) for u in units], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_demo()
