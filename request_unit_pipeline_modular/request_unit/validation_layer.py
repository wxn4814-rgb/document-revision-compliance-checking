from __future__ import annotations

import re
from typing import Dict, List

from .config import (
    ALLOWED_ACTIONS,
    ALLOWED_EXPLICITNESS,
    ALLOWED_LOCATIONS,
    ALLOWED_ROLES,
    ALLOWED_TARGETS,
    RATIONALE_CUES,
    REASON_LEADING_CUES,
)
from .models import RequestUnit, SpanExtraction


class ValidationLayer:
    def validate(self, extraction: SpanExtraction) -> SpanExtraction:
        if extraction.explicitness not in ALLOWED_EXPLICITNESS:
            extraction.explicitness = "隐式"
        if extraction.action_demand not in ALLOWED_ACTIONS:
            extraction.action_demand = "修改"
        if extraction.target_type not in ALLOWED_TARGETS:
            extraction.target_type = "清晰性"
        if extraction.target_location not in ALLOWED_LOCATIONS:
            extraction.target_location = "全局"
        if extraction.role not in ALLOWED_ROLES:
            extraction.role = "background"

        if extraction.explicit_anchors and not extraction.anchor_text:
            extraction.anchor_text = extraction.explicit_anchors[0]
            extraction.target_location = "显式"

        if not extraction.evidence_hint:
            extraction.evidence_hint = self._fallback_evidence(extraction.raw_text)

        if extraction.role == "background" and re.search(r"(缺少|未明确定义|存在矛盾|缺乏深入讨论)", extraction.raw_text):
            extraction.role = "issue"

        if re.search(r"(作者们需要|作者需要|建议|请|需要更详细)", extraction.raw_text):
            extraction.explicitness = "显式"

        if extraction.anchor_text.startswith("图") and re.search(r"(图例|曲线颜色|图注)", extraction.raw_text):
            extraction.target_type = "图表"

        return extraction

    def deduplicate_and_merge(self, extractions: List[SpanExtraction]) -> List[RequestUnit]:
        extractions = [self.validate(e) for e in extractions]
        active = [e for e in extractions if e.role in {"request", "issue", "reason"}]

        clusters: List[List[SpanExtraction]] = []
        for item in active:
            if not clusters:
                clusters.append([item])
                continue
            prev_cluster = clusters[-1]
            if self._should_merge(prev_cluster, item):
                prev_cluster.append(item)
            else:
                clusters.append([item])

        units = [self._cluster_to_unit(idx + 1, cluster) for idx, cluster in enumerate(clusters)]
        return self._deduplicate_units(units)

    def _should_merge(self, cluster: List[SpanExtraction], item: SpanExtraction) -> bool:
        last = cluster[-1]
        adjacent_paragraph = item.paragraph_index - last.paragraph_index <= 1 and item.order_index - last.order_index <= 2
        if not adjacent_paragraph:
            return False

        cluster_anchor = self._pick_anchor(cluster)
        anchor_related = bool(
            (cluster_anchor and item.anchor_text and cluster_anchor == item.anchor_text)
            or (cluster_anchor and not item.anchor_text)
            or (not cluster_anchor and item.anchor_text and self._pick_target(cluster) == item.target_type)
        )
        same_target = self._pick_target(cluster) == item.target_type or item.role == "reason" or last.role == "reason"

        if item.role == "reason":
            return True

        # 跨段的“然而/作者们需要...”仍视为同一请求链
        if item.raw_text.startswith("在比较") or item.raw_text.startswith("结论存在矛盾") or item.raw_text.startswith("作者们需要"):
            if same_target:
                return True

        if item.role == "request" and (same_target or anchor_related):
            return True
        if item.role in {"issue", "request"} and last.role in {"issue", "request", "reason"}:
            if anchor_related and same_target:
                return True
            if not cluster_anchor and not item.anchor_text and same_target:
                return True
            # 允许“结果讨论”这类弱锚点与后续显式图锚点归并为同一请求链
            if same_target and cluster_anchor == "结果讨论" and item.anchor_text.startswith("图"):
                return True
        return False

    def _cluster_to_unit(self, idx: int, cluster: List[SpanExtraction]) -> RequestUnit:
        raw_text = " ".join(item.raw_text for item in cluster)
        source_span_ids = [item.span_id for item in cluster]
        anchor = self._pick_anchor(cluster)
        target_type = self._pick_target(cluster)
        action = self._pick_action(cluster)
        explicitness = "显式" if any(c.explicitness == "显式" for c in cluster) else "隐式"
        location = "显式" if anchor and anchor.startswith(("图", "表", "第")) else ("弱定位" if anchor else "全局")
        evidence_hint = self._merge_evidence(cluster)
        confidence = round(sum(c.confidence for c in cluster) / len(cluster), 3)

        return RequestUnit(
            id=f"RU-{idx}",
            raw_text=raw_text,
            explicitness=explicitness,
            action_demand=action,
            target_type=target_type,
            target_location=location,
            anchor_text=anchor,
            evidence_hint=evidence_hint,
            confidence=confidence,
            source_span_ids=source_span_ids,
        )

    def _pick_anchor(self, cluster: List[SpanExtraction]) -> str:
        anchors = [c.anchor_text for c in cluster if c.anchor_text]
        if not anchors:
            return ""
        explicit = [a for a in anchors if a.startswith(("图", "表", "第"))]
        if explicit:
            return explicit[0]
        anchors.sort(key=len, reverse=True)
        return anchors[0]

    def _pick_target(self, cluster: List[SpanExtraction]) -> str:
        counts: Dict[str, int] = {}
        for c in cluster:
            counts[c.target_type] = counts.get(c.target_type, 0) + 1
        return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0]

    def _pick_action(self, cluster: List[SpanExtraction]) -> str:
        explicit_requests = [c.action_demand for c in cluster if c.role == "request"]
        if explicit_requests:
            return explicit_requests[-1]
        for priority in ["补充", "澄清", "修正", "重组", "修改", "删除"]:
            if any(c.action_demand == priority for c in cluster):
                return priority
        return "修改"

    def _merge_evidence(self, cluster: List[SpanExtraction]) -> str:
        hints: List[str] = []
        seen = set()
        for c in cluster:
            hint = c.evidence_hint.strip()
            if not hint:
                hint = self._fallback_evidence(c.raw_text)
            if hint and hint not in seen:
                seen.add(hint)
                hints.append(hint)
        return "；".join(hints[:4])

    def _deduplicate_units(self, units: List[RequestUnit]) -> List[RequestUnit]:
        deduped: List[RequestUnit] = []
        seen = set()
        for unit in units:
            key = (unit.anchor_text, unit.action_demand, unit.target_type, unit.evidence_hint)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(unit)
        for idx, unit in enumerate(deduped, start=1):
            unit.id = f"RU-{idx}"
        return deduped

    def _fallback_evidence(self, text: str) -> str:
        for cue in RATIONALE_CUES:
            if cue in text:
                return cue
        for cue in REASON_LEADING_CUES:
            if cue in text:
                return text[:30]
        return text[:30]
