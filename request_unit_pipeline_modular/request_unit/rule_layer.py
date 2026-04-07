from __future__ import annotations

import re
from typing import List

from .config import EXPLICIT_PATTERNS, NON_REQUEST_PHRASES, REQUEST_CUES, SPLIT_CONNECTORS
from .models import CandidateSpan


class RuleLayer:
    def normalize(self, text: str) -> str:
        text = text.replace("\u3000", " ")
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def split(self, raw_text: str) -> List[CandidateSpan]:
        text = self.normalize(raw_text)
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        spans: List[CandidateSpan] = []
        order = 0

        for p_idx, paragraph in enumerate(paragraphs):
            for sentence in self._split_sentence_level(paragraph):
                sentence = self._clean(sentence)
                if not sentence:
                    continue
                anchors = self.extract_explicit_anchors(sentence)
                spans.append(
                    CandidateSpan(
                        span_id=f"S{order+1}",
                        text=sentence,
                        paragraph_index=p_idx,
                        order_index=order,
                        explicit_anchors=anchors,
                    )
                )
                order += 1
        return spans

    def extract_explicit_anchors(self, text: str) -> List[str]:
        anchors: List[str] = []
        for pattern in EXPLICIT_PATTERNS:
            anchors.extend(re.findall(pattern, text, flags=re.IGNORECASE))
        deduped = []
        seen = set()
        for a in anchors:
            if a not in seen:
                deduped.append(a)
                seen.add(a)
        return deduped

    def is_request_candidate(self, text: str) -> bool:
        if any(p in text for p in NON_REQUEST_PHRASES):
            return False
        return any(cue in text for cue in REQUEST_CUES) or len(self.extract_explicit_anchors(text)) > 0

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
        left_anchor = self.extract_explicit_anchors(left)
        right_anchor = self.extract_explicit_anchors(right)
        if left_anchor and right_anchor and left_anchor != right_anchor:
            return True
        if self.is_request_candidate(left) and self.is_request_candidate(right):
            return True
        if re.match(r"^(作者们需要|作者需要|需要|建议|请)", right):
            return True
        return False

    def _clean(self, text: str) -> str:
        text = text.strip(" ，,;；。")
        text = re.sub(r"^(此外|例如|然而|另外)[，,]?", "", text)
        return re.sub(r"\s+", " ", text).strip()
