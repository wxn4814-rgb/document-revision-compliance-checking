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

        if extraction.anchor_text and extraction.target_location != "显式":
            extraction.target_location = "显式"

        if extraction.weak_anchors and extraction.target_location == "全局":
            extraction.target_location = "弱定位"

        if not extraction.evidence_hint:
            extraction.evidence_hint = self._fallback_evidence(extraction.raw_text)

        if extraction.role == "background" and re.search(
            r"(缺少|未明确定义|存在矛盾|缺乏深入讨论|不清晰|不清楚|表现不一致)",
            extraction.raw_text,
        ):
            extraction.role = "issue"

        if re.search(r"(作者们需要|作者需要|建议|请|需要更详细|应当|应该)", extraction.raw_text):
            extraction.explicitness = "显式"

        if extraction.anchor_text.startswith("图") and re.search(
            r"(图例|曲线颜色|图注|图表说明)",
            extraction.raw_text,
        ):
            extraction.target_type = "图表"

        if not extraction.target_entity:
            extraction.target_entity = self._infer_target_entity(extraction)

        return extraction

    def deduplicate_and_merge(self, extractions: List[SpanExtraction]) -> List[RequestUnit]:
        extractions = [self.validate(e) for e in extractions]
        active = [e for e in extractions if e.role in {"request", "issue", "reason"}]

        if not active:
            return []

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
        units = [u for u in units if u.is_minimally_valid()]
        return self._deduplicate_units(units)

    def _should_merge(self, cluster: List[SpanExtraction], item: SpanExtraction) -> bool:
        last = cluster[-1]

        near_enough = (
            item.paragraph_index - last.paragraph_index <= 1
            and item.order_index - last.order_index <= 2
        )
        if not near_enough:
            return False

        cluster_anchor = self._pick_anchor(cluster)
        cluster_weak_anchors = self._pick_weak_anchors(cluster)
        cluster_target = self._pick_target(cluster)
        cluster_entity = self._pick_target_entity_from_cluster(cluster)

        same_anchor = bool(
            cluster_anchor and item.anchor_text and cluster_anchor == item.anchor_text
        )

        related_anchor = bool(
            same_anchor
            or (cluster_anchor and not item.anchor_text)
            or (not cluster_anchor and item.anchor_text and cluster_target == item.target_type)
            or (
                not cluster_anchor
                and not item.anchor_text
                and set(cluster_weak_anchors) & set(item.weak_anchors)
            )
        )

        same_target = (
            cluster_target == item.target_type
            or item.role == "reason"
            or last.role == "reason"
        )

        same_entity = bool(
            cluster_entity
            and item.target_entity
            and cluster_entity == item.target_entity
        )

        if item.role == "reason":
            return True

        if item.role == "request" and (same_target or related_anchor or same_entity):
            return True

        if item.role in {"issue", "request"} and last.role in {"issue", "request", "reason"}:
            if related_anchor and same_target:
                return True
            if same_entity:
                return True
            if not cluster_anchor and not item.anchor_text and same_target:
                return True
            if (
                same_target
                and (
                    cluster_anchor == "结果讨论"
                    or "结果讨论" in cluster_weak_anchors
                )
                and item.anchor_text.startswith("图")
            ):
                return True

        return False

    def _cluster_to_unit(self, idx: int, cluster: List[SpanExtraction]) -> RequestUnit:
        raw_text = " ".join(item.raw_text for item in cluster)
        source_span_ids = [item.span_id for item in cluster]

        request_texts = [c.raw_text for c in cluster if c.role == "request"]
        issue_texts = [c.raw_text for c in cluster if c.role == "issue"]
        reason_texts = [c.raw_text for c in cluster if c.role == "reason"]
        background_texts = [c.raw_text for c in cluster if c.role == "background"]

        anchor = self._pick_anchor(cluster)
        weak_anchors = self._pick_weak_anchors(cluster)
        target_type = self._pick_target(cluster)
        action = self._pick_action(cluster)
        target_entity = self._pick_target_entity_from_cluster(cluster)

        explicitness = "显式" if any(c.explicitness == "显式" for c in cluster) else "隐式"
        confidence = round(sum(c.confidence for c in cluster) / len(cluster), 3)
        evidence_hint = self._merge_evidence(cluster)

        unit = RequestUnit(
            id=f"RU-{idx}",
            raw_text=raw_text,
            source_span_ids=source_span_ids,

            request_text=" ".join(request_texts).strip(),
            issue_texts=issue_texts,
            reason_texts=reason_texts,
            background_texts=background_texts,

            explicitness=explicitness,
            action_demand=action,
            target_type=target_type,

            target_entity=target_entity,
            target_location="显式" if anchor else ("弱定位" if weak_anchors else "全局"),
            anchor_text=anchor,
            weak_anchors=weak_anchors,

            expected_revision_type=self._infer_expected_revision_type(action, target_type, target_entity),
            expected_evidence_type=self._infer_expected_evidence_type(target_type, target_entity, anchor),

            evidence_hint=evidence_hint,
            confidence=confidence,
            polarity=self._infer_polarity(cluster),
        )

        return unit.normalize().infer_verifiability()

    def _pick_anchor(self, cluster: List[SpanExtraction]) -> str:
        anchors = [c.anchor_text for c in cluster if c.anchor_text]
        if not anchors:
            return ""

        explicit = [a for a in anchors if a.startswith(("图", "表", "第"))]
        if explicit:
            return explicit[0]

        anchors.sort(key=len, reverse=True)
        return anchors[0]

    def _pick_weak_anchors(self, cluster: List[SpanExtraction]) -> List[str]:
        weak: List[str] = []
        for c in cluster:
            weak.extend(c.weak_anchors)
            if c.anchor_text and not c.anchor_text.startswith(("图", "表", "第")):
                weak.append(c.anchor_text)

        seen = set()
        deduped = []
        for w in weak:
            if w and w not in seen:
                deduped.append(w)
                seen.add(w)
        return deduped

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

    def _pick_target_entity_from_cluster(self, cluster: List[SpanExtraction]) -> str:
        entities = [c.target_entity for c in cluster if c.target_entity]
        if not entities:
            anchor = self._pick_anchor(cluster)
            target = self._pick_target(cluster)
            return self._fallback_target_entity(anchor, target, cluster)

        counts: Dict[str, int] = {}
        for e in entities:
            counts[e] = counts.get(e, 0) + 1

        return sorted(counts.items(), key=lambda x: (-x[1], -len(x[0])))[0][0]

    def _infer_target_entity(self, extraction: SpanExtraction) -> str:
        text = extraction.raw_text
        anchor = extraction.anchor_text

        if anchor.startswith("图") and re.search(r"(图例|图注|曲线颜色|图表说明)", text):
            return f"{anchor}图例"

        if re.search(r"(基线方法|baseline)", text):
            return "基线方法定义"

        if re.search(r"(数据集配对|GSM8K.*PIQA|PIQA.*GSM8K)", text):
            return "数据集配对结论"

        if re.search(r"(归因|原因|将此归因于)", text):
            return "归因解释"

        if re.search(r"(讨论|更详细的讨论|深入讨论)", text):
            return "结果讨论"

        if re.search(r"(定义|变量|方程|公式)", text):
            return "方法定义"

        if anchor:
            return anchor

        if extraction.weak_anchors:
            return extraction.weak_anchors[0]

        return ""

    def _fallback_target_entity(
        self,
        anchor: str,
        target_type: str,
        cluster: List[SpanExtraction],
    ) -> str:
        text = " ".join(c.raw_text for c in cluster)

        if target_type == "图表":
            if anchor:
                return f"{anchor}图表元素"
            return "图表元素"

        if target_type == "方法":
            if "基线" in text:
                return "基线方法定义"
            return "方法定义"

        if target_type == "论断":
            if "结论" in text:
                return "结论"
            if "归因" in text:
                return "归因解释"
            return "结果讨论"

        return anchor or ""

    def _infer_expected_revision_type(self, action: str, target_type: str, target_entity: str) -> str:
        if target_type == "图表":
            return "图表修改"
        if action == "补充" and target_type == "方法":
            return "方法补充"
        if action in {"澄清", "修正"} and target_type in {"论断", "清晰性"}:
            return "讨论补充"
        if action == "重组":
            return "重组结构"
        if action == "删除":
            return "删除内容"
        if action in {"修改", "修正"}:
            return "改写内容"
        if action == "补充":
            return "新增内容"
        return "未知"

    def _infer_expected_evidence_type(self, target_type: str, target_entity: str, anchor: str) -> str:
        if target_type == "图表":
            if "图例" in target_entity or "图注" in target_entity:
                return "图注表注"
            return "图表内容"

        if target_type == "方法":
            return "方法描述"

        if target_type == "证据":
            return "实验结果"

        if target_type == "论断":
            return "讨论分析"

        return "正文文本"

    def _infer_polarity(self, cluster: List[SpanExtraction]) -> str:
        text = " ".join(c.raw_text for c in cluster)

        if re.search(r"(需要|应当|应该|请|必须)", text):
            return "must"
        if re.search(r"(建议|我建议)", text):
            return "suggest"
        if re.search(r"(是否|能否|为什么|疑问)", text):
            return "question"
        return "must"

    def _merge_evidence(self, cluster: List[SpanExtraction]) -> str:
        hints: List[str] = []
        seen = set()

        for c in cluster:
            hint = c.evidence_hint.strip() if c.evidence_hint else ""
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
            key = unit.dedup_key()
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