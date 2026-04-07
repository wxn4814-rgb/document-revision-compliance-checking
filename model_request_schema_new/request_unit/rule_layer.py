from __future__ import annotations

import re
from typing import List

from .config import (
    DISCOURSE_PREFIXES,
    EXPLICIT_PATTERNS,
    NON_REQUEST_PHRASES,
    RATIONALE_CUES,
    REQUEST_CUES,
    SPLIT_CONNECTORS,
    WEAK_ANCHORS,
)
from .models import CandidateSpan


class RuleLayer:
    def normalize(self, text: str) -> str:
        text = text.replace("\u3000", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{2,}", "\n", text)
        return text.strip()

    def split(self, raw_text: str) -> List[CandidateSpan]:
        text = self.normalize(raw_text)
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

        spans: List[CandidateSpan] = []
        order = 0

        for p_idx, paragraph in enumerate(paragraphs):
            sentence_chunks = self._split_sentence_level(paragraph)

            for sentence in sentence_chunks:
                sentence = self._clean(sentence)
                if not sentence:
                    continue

                discourse_marker = self._infer_discourse_marker(sentence)
                explicit_anchors = self.extract_explicit_anchors(sentence)
                weak_anchors = self.extract_weak_anchors(sentence)
                is_request_candidate = self.is_request_candidate(sentence, explicit_anchors, weak_anchors)
                is_reason_candidate = self.is_reason_candidate(sentence)

                spans.append(
                    CandidateSpan(
                        span_id=f"S{order + 1}",
                        text=sentence,
                        paragraph_index=p_idx,
                        order_index=order,
                        explicit_anchors=explicit_anchors,
                        weak_anchors=weak_anchors,
                        discourse_marker=discourse_marker,
                        is_request_candidate=is_request_candidate,
                        is_reason_candidate=is_reason_candidate,
                    )
                )
                order += 1

        return spans

    def extract_explicit_anchors(self, text: str) -> List[str]:
        anchors: List[str] = []
        for pattern in EXPLICIT_PATTERNS:
            anchors.extend(re.findall(pattern, text, flags=re.IGNORECASE))

        return self._dedup_list(anchors)

    def extract_weak_anchors(self, text: str) -> List[str]:
        anchors = [w for w in WEAK_ANCHORS if w in text]
        return self._dedup_list(anchors)

    def is_request_candidate(
        self,
        text: str,
        explicit_anchors: List[str] | None = None,
        weak_anchors: List[str] | None = None,
    ) -> bool:
        explicit_anchors = explicit_anchors or []
        weak_anchors = weak_anchors or []

        if any(p in text for p in NON_REQUEST_PHRASES):
            return False

        if any(cue in text for cue in REQUEST_CUES):
            return True

        if explicit_anchors:
            return True

        if weak_anchors and re.search(r"(缺少|未明确|不清晰|不清楚|矛盾|需要|建议|应当|应该)", text):
            return True

        return False

    def is_reason_candidate(self, text: str) -> bool:
        if any(cue in text for cue in RATIONALE_CUES):
            return True
        if re.search(r"^(例如|然而|但是|因此|导致)", text):
            return True
        if re.search(r"(归因于|表现不一致|结论存在矛盾|解释较为困难)", text):
            return True
        return False

    def _split_sentence_level(self, paragraph: str) -> List[str]:
        chunks = re.split(r"(?<=[。！？!?；;])\s*", paragraph)
        results: List[str] = []

        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            results.extend(self._split_on_connectors(chunk))

        return results

    def _split_on_connectors(self, text: str) -> List[str]:
        spans = [text]

        for conn in SPLIT_CONNECTORS:
            new_spans: List[str] = []
            for span in spans:
                parts = re.split(conn, span)
                if len(parts) <= 1:
                    new_spans.append(span)
                    continue

                tentative = [self._clean(p) for p in parts if self._clean(p)]
                if len(tentative) == 2:
                    left, right = tentative
                    if self._looks_split_worthy(left, right):
                        new_spans.extend([left, right])
                    else:
                        new_spans.append(span)
                else:
                    new_spans.append(span)

            spans = new_spans

        return spans

    def _looks_split_worthy(self, left: str, right: str) -> bool:
        left_explicit = self.extract_explicit_anchors(left)
        right_explicit = self.extract_explicit_anchors(right)
        left_weak = self.extract_weak_anchors(left)
        right_weak = self.extract_weak_anchors(right)

        if left_explicit and right_explicit and left_explicit != right_explicit:
            return True

        if self.is_request_candidate(left, left_explicit, left_weak) and self.is_request_candidate(right, right_explicit, right_weak):
            return True

        if re.match(r"^(作者们需要|作者需要|需要|建议|请|应当|应该)", right):
            return True

        return False

    def _infer_discourse_marker(self, text: str) -> str:
        for p in DISCOURSE_PREFIXES:
            if text.startswith(p):
                return p
        return ""

    def _clean(self, text: str) -> str:
        text = text.strip()
        text = re.sub(r"\s+", " ", text)
        text = text.strip(" ，,;；。")
        return text

    def _dedup_list(self, items: List[str]) -> List[str]:
        seen = set()
        deduped = []
        for item in items:
            if item and item not in seen:
                deduped.append(item)
                seen.add(item)
        return deduped