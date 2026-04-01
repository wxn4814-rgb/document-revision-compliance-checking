from __future__ import annotations

import re
from typing import List

from config import EXPLICIT_PATTERNS, PARALLEL_CONNECTORS, STOP_FRAGMENTS


class RuleSegmenter:
    def normalize(self, text: str) -> str:
        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def segment(self, text: str) -> List[str]:
        text = self.normalize(text)
        coarse = re.split(r"(?<=[。；！？!?;])\s*", text)
        spans: List[str] = []
        for chunk in coarse:
            chunk = chunk.strip(" ，,;；。")
            if not chunk:
                continue
            spans.extend(self._split_on_connectors(chunk))
        return [s for s in (self._clean_span(x) for x in spans) if s]

    def is_non_request(self, text: str) -> bool:
        low = text.strip()
        if len(low) < 2:
            return True
        return any(phrase in low for phrase in STOP_FRAGMENTS) and not self.looks_request_like(low)

    def looks_request_like(self, text: str) -> bool:
        cue_words = ["应该", "建议", "需要", "请", "不清楚", "不明确", "为什么", "如何", "补充", "修改", "讨论"]
        return any(w in text for w in cue_words) and len(text) >= 4

    def find_first_explicit(self, text: str) -> str:
        for p in EXPLICIT_PATTERNS:
            matches = re.findall(p, text, flags=re.IGNORECASE)
            if matches:
                return matches[0]
        return ""

    def _split_on_connectors(self, text: str) -> List[str]:
        spans = [text]
        for conn in PARALLEL_CONNECTORS:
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
        left_req = self.looks_request_like(left)
        right_req = self.looks_request_like(right)

        if left_req and right_req:
            return True

        left_anchor = self.find_first_explicit(left)
        right_anchor = self.find_first_explicit(right)
        if left_anchor and right_anchor and left_anchor != right_anchor:
            return True

        if left_req and re.match(r"^(讨论|解释|说明|分析|补充|增加|添加|给出|修正|更正|澄清)", right):
            return True

        return False

    def _clean_span(self, text: str) -> str:
        text = text.strip(" ，,;；。")
        text = re.sub(r"^(请|建议)\s*", "", text)
        return text.strip()
