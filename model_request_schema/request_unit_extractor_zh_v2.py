from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import List, Tuple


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


class RequestUnitExtractorZH:
    """
    中文审稿意见 -> RequestUnit 的规则基线版本（v2）

    相比 v1 的主要改进：
    1. 更积极地拆分并列请求，尤其是“并且/同时/此外/另外”等连接结构
    2. 收紧 anchor_text 的抽取，避免把“方法/结果”这类泛词误当锚点
    3. 细化 target_type 判定，降低“实验/结果 => 证据”的过拟合
    """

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

    # 只有这些弱锚点才允许作为 anchor_text 输出
    ALLOWED_WEAK_ANCHORS = [
        "摘要", "引言", "相关工作", "背景", "实验设置", "训练设置",
        "实验结果", "讨论", "结论", "局限性", "限制",
        "图注", "表注", "坐标轴", "图例", "标题",
        "证明", "符号", "定义", "记号", "摘要部分", "引言部分", "结论部分"
    ]

    # 这些只作为 target_type 的线索，不应轻易被抽成 anchor_text
    GENERIC_CONTEXT_WORDS = [
        "方法", "模型", "实验", "结果", "数据集", "基线", "消融", "贡献", "创新点"
    ]

    ACTION_PATTERNS = {
        "修正": [
            r"有误", r"错误", r"不一致", r"标错", r"写错", r"修正", r"更正", r"纠正", r"改正"
        ],
        "删除": [
            r"删除", r"删去", r"去掉", r"移除", r"省略"
        ],
        "重组": [
            r"重组", r"重构", r"重排", r"调整顺序", r"重新组织", r"重写结构", r"合并", r"拆分"
        ],
        "补充": [
            r"补充", r"增加", r"添加", r"加入", r"提供", r"给出", r"展开", r"进一步讨论", r"补上",
            r"更多的?", r"更详细"
        ],
        "澄清": [
            r"不清楚", r"不明确", r"澄清", r"说明", r"解释", r"详细描述", r"展开说明",
            r"难以理解", r"令人困惑", r"为什么", r"如何"
        ],
        "修改": [
            r"修改", r"改进", r"改写", r"优化", r"太强", r"夸大", r"弱化", r"改得更好", r"提升可读性",
            r"过于简单", r"过长"
        ],
    }

    STOP_FRAGMENTS = {
        "写得很好", "很有意思", "文章整体不错", "工作很有价值", "感谢作者", "我很喜欢这篇文章"
    }

    PARALLEL_CONNECTORS = [r"并且", r"而且", r"同时", r"此外", r"另外", r"以及"]

    def extract(self, review_text: str) -> List[RequestUnit]:
        review_text = self._normalize(review_text)
        spans = self._segment(review_text)

        units: List[RequestUnit] = []
        for idx, span in enumerate(spans, start=1):
            if self._is_non_request(span):
                continue

            action, a_score = self._classify_action(span)
            target, t_score = self._classify_target(span)
            location, anchor, l_score = self._extract_location(span)
            evidence_hint = self._extract_evidence_hint(span, action, anchor)
            confidence = round((a_score + t_score + l_score) / 3, 3)

            units.append(
                RequestUnit(
                    id=f"RU-{idx}",
                    raw_text=span,
                    action_demand=action,
                    target_type=target,
                    target_location=location,
                    anchor_text=anchor,
                    evidence_hint=evidence_hint,
                    confidence=confidence,
                )
            )

        return units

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
        """
        拆分并列请求的原则：
        - 左右两边都得像“可独立成 unit 的请求”
        - 或者左右两边都带有不同锚点（例如 图2 / 表3）
        - 对“建议A，并讨论B”这种结构做特殊支持
        """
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
                    right = self._recover_missing_subject(left, right)
                    new_spans.extend([left, right])
                else:
                    new_spans.append(span)

            spans = new_spans
        return spans

    def _should_split_pair(self, left: str, right: str) -> bool:
        if not left or not right:
            return False

        left_req = self._looks_request_like(left)
        right_req = self._looks_request_like(right)

        # 两边都是请求
        if left_req and right_req:
            return True

        # 两边有不同显式锚点时强制拆
        left_anchor = self._find_first_explicit(left)
        right_anchor = self._find_first_explicit(right)
        if left_anchor and right_anchor and left_anchor != right_anchor:
            return True

        # 右边若以“讨论/解释/说明/分析/补充/增加/给出/修正”等动作开头，也倾向拆
        if left_req and re.match(r"^(讨论|解释|说明|分析|补充|增加|添加|给出|修正|更正|澄清)", right):
            return True

        return False

    def _recover_missing_subject(self, left: str, right: str) -> str:
        """
        处理“建议增加更强的基线模型，并讨论为什么该方法在小数据集上表现较差”
        右半句已经像独立请求，不需要补；这里保留接口用于后续扩展。
        """
        return right

    def _find_first_explicit(self, text: str) -> str:
        for p in self.EXPLICIT_PATTERNS:
            matches = re.findall(p, text, flags=re.IGNORECASE)
            if matches:
                return matches[0]
        return ""

    def _looks_request_like(self, text: str) -> bool:
        if self._contains_any_patterns(text, self.ACTION_PATTERNS):
            return True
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

    def _classify_action(self, text: str) -> Tuple[str, float]:
        scores = {k: 0 for k in self.ACTION_PATTERNS}
        for label, patterns in self.ACTION_PATTERNS.items():
            for p in patterns:
                if re.search(p, text, flags=re.IGNORECASE):
                    scores[label] += 1

        priority = ["修正", "删除", "重组", "补充", "澄清", "修改"]
        best = max(priority, key=lambda x: (scores[x], -priority.index(x)))
        if scores[best] == 0:
            if "？" in text or "为什么" in text or "如何" in text:
                return "澄清", 0.45
            return "修改", 0.35
        conf = min(0.95, 0.55 + 0.12 * scores[best])
        return best, conf

    def _classify_target(self, text: str) -> Tuple[str, float]:
        """
        改成优先级规则，避免“只要出现实验/结果就全判成证据”。
        """
        score_map = {
            "图表": 0,
            "证据": 0,
            "论断": 0,
            "结构": 0,
            "语言": 0,
            "方法": 0,
            "范围": 0,
            "清晰性": 0,
        }

        # 1) 图表优先
        if re.search(r"(图\s*\d*|表\s*\d*|图注|表注|图例|坐标轴|可视化|曲线图|柱状图)", text):
            score_map["图表"] += 3

        # 2) 语言问题
        if re.search(r"(语法|表述|措辞|文字|语言|可读性|病句|错别字)", text):
            score_map["语言"] += 3

        # 3) 结构问题
        if re.search(r"(结构|组织|顺序|逻辑|引言|讨论|结论|层次|过长|重新组织)", text):
            score_map["结构"] += 3

        # 4) 方法问题：实验设置/训练设置/符号/定义/超参数/流程
        if re.search(r"(实验设置|训练设置|超参数|符号|定义|记号|流程|模块|参数设置|方法细节)", text):
            score_map["方法"] += 3
        if re.search(r"(方法|模型)", text) and re.search(r"(解释|说明|为什么|如何|不清楚|不明确|表现较差)", text):
            score_map["方法"] += 2

        # 5) 证据问题：基线/消融/对比/引用/统计显著性/缺实验
        if re.search(r"(基线|消融|对比|引用|参考文献|统计显著|证明|数据集)", text):
            score_map["证据"] += 3
        if re.search(r"(实验|结果)", text) and re.search(r"(增加|补充|提供|给出|更多)", text):
            score_map["证据"] += 2

        # 6) 论断问题
        if re.search(r"(结论|论断|贡献|创新|夸大|支撑不足|说服力|claim)", text):
            score_map["论断"] += 3

        # 7) 范围问题
        if re.search(r"(局限|限制|适用范围|边界|泛化)", text):
            score_map["范围"] += 3

        # 8) 清晰性：当“不清楚/不明确/难以理解”等出现时加分
        if re.search(r"(不清楚|不明确|难以理解|令人困惑|解释|澄清|说明)", text):
            score_map["清晰性"] += 2

        # 回退：若方法与证据同时高分，按照关键词微调
        if score_map["方法"] and score_map["证据"]:
            if re.search(r"(实验设置|训练设置|参数|方法细节|为什么该方法)", text):
                score_map["方法"] += 1
            if re.search(r"(基线|消融|对比|更多实验)", text):
                score_map["证据"] += 1

        best = max(score_map, key=lambda x: score_map[x])
        if score_map[best] == 0:
            return "清晰性", 0.35

        conf = min(0.95, 0.55 + 0.08 * score_map[best])
        return best, conf

    def _extract_location(self, text: str) -> Tuple[str, str, float]:
        explicit_matches = []
        for p in self.EXPLICIT_PATTERNS:
            explicit_matches.extend(re.findall(p, text, flags=re.IGNORECASE))
        if explicit_matches:
            return "显式", explicit_matches[0], 0.95

        weak_matches = [w for w in self.ALLOWED_WEAK_ANCHORS if w in text]
        if weak_matches:
            # 长词优先，如“实验设置”优先于“实验”
            weak_matches.sort(key=len, reverse=True)
            return "弱定位", weak_matches[0], 0.78

        # 出现泛词时，不输出 anchor_text，只保持全局
        if any(w in text for w in self.GENERIC_CONTEXT_WORDS):
            return "全局", "", 0.52

        return "全局", "", 0.50

    def _extract_evidence_hint(self, text: str, action: str, anchor: str) -> str:
        # 先抓常见原因线索
        rationale_cues = [
            "不清楚", "不明确", "令人困惑", "证据不足", "过强", "夸大",
            "难以理解", "不一致", "有误", "过于简单", "过长", "支撑不足", "表现较差"
        ]
        for cue in rationale_cues:
            if cue in text:
                return cue

        tmp = text
        if anchor:
            tmp = re.sub(re.escape(anchor), "", tmp, flags=re.IGNORECASE)

        # 去动作词与礼貌前缀，尽量只保留“原因”
        tmp = re.sub(r"(请|建议|应该|需要|有必要|作者应当)", "", tmp)
        tmp = re.sub(r"(补充|增加|添加|加入|提供|给出|展开|讨论|解释|说明|修改|改进|修正|更正|重新组织|重组)", "", tmp)
        tmp = re.sub(r"\s+", " ", tmp).strip(" ，,;；。")

        # 去掉常见结构碎片
        tmp = re.sub(r"^(对|将|把|使得)", "", tmp).strip(" ，,;；。")
        if len(tmp) > 24:
            tmp = tmp[:24].rstrip("，,;；。")

        return tmp or text

    def _contains_any_patterns(self, text: str, pattern_map: dict) -> bool:
        for patterns in pattern_map.values():
            for p in patterns:
                if re.search(p, text, flags=re.IGNORECASE):
                    return True
        return False


EXAMPLE_COMMENTS = [
    "第4节的实验设置不清楚，建议补充更详细的说明。",
    "图2的图注过于简单，并且表3中的结果似乎有误。",
    "引言部分过长，建议重新组织结构。",
    "建议增加更强的基线模型，并讨论为什么该方法在小数据集上表现较差。",
    "全文存在一些语言表达和语法问题。",
]


def run_demo() -> None:
    extractor = RequestUnitExtractorZH()
    for i, comment in enumerate(EXAMPLE_COMMENTS, start=1):
        print(f"\n{'=' * 24} COMMENT {i} {'=' * 24}")
        print(comment)
        units = extractor.extract(comment)
        print(json.dumps([asdict(u) for u in units], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_demo()
