from __future__ import annotations

from typing import List

from .models import DiscourseUnit, RequestGraphEdge


class RequestGraphBuilder:
    def build(self, units: List[DiscourseUnit]) -> List[RequestGraphEdge]:
        edges: List[RequestGraphEdge] = []
        for i, u1 in enumerate(units):
            for j in range(i + 1, len(units)):
                u2 = units[j]
                edges.extend(self._pair_edges(u1, u2))
        return edges

    def _pair_edges(self, u1: DiscourseUnit, u2: DiscourseUnit) -> List[RequestGraphEdge]:
        role1, role2 = u1.best_role(), u2.best_role()
        prox = self._proximity_score(u1, u2)
        same_block = u1.block_index == u2.block_index
        if not same_block:
            return []

        same_target = self._same_target_score(u1, u2)
        related = self._related_target_score(u1, u2)
        same_carrier_diff = self._same_carrier_diff_facet_score(u1, u2)
        edges: List[RequestGraphEdge] = []

        if same_target >= 0.78:
            edges.append(RequestGraphEdge(u1.unit_id, u2.unit_id, "same_target", round(min(1.0, same_target + 0.1 * prox), 3)))

        if {role1, role2} == {"request", "complaint"}:
            score = max(same_target, related)
            if score >= 0.68:
                req, cmp_ = (u1, u2) if role1 == "request" else (u2, u1)
                edges.append(RequestGraphEdge(req.unit_id, cmp_.unit_id, "request_for", round(min(1.0, 0.72 * score + 0.15 * prox + 0.08), 3)))

        # 同一块里的 complaint 链，可以围绕同 target / 相关 target 聚类
        if role1 == "complaint" and role2 == "complaint":
            score = max(same_target, related)
            if score >= 0.72 and prox >= 0.45:
                edges.append(RequestGraphEdge(u1.unit_id, u2.unit_id, "same_target", round(min(1.0, 0.78 * score + 0.1 * prox), 3)))

        if (role1 == "reason" and role2 in {"complaint", "request", "context"}) or (role2 == "reason" and role1 in {"complaint", "request", "context"}):
            reason_u, other_u = (u1, u2) if role1 == "reason" else (u2, u1)
            compat = max(same_target, related)
            if compat >= 0.58:
                edges.append(RequestGraphEdge(reason_u.unit_id, other_u.unit_id, "supports", round(min(1.0, 0.7 * compat + 0.12 * prox), 3)))

        if {role1, role2} & {"context"} and {role1, role2} & {"complaint", "request", "reason"}:
            compat = max(same_target, related)
            if compat >= 0.66:
                src, tgt = (u1, u2) if role1 == "context" else (u2, u1)
                edges.append(RequestGraphEdge(src.unit_id, tgt.unit_id, "elaborates", round(min(1.0, 0.62 * compat + 0.12 * prox), 3)))

        if same_carrier_diff >= 0.82:
            edges.append(RequestGraphEdge(u1.unit_id, u2.unit_id, "same_block_related", round(min(1.0, same_carrier_diff + 0.05 * prox), 3)))
        return edges

    def _same_target_score(self, u1: DiscourseUnit, u2: DiscourseUnit) -> float:
        best = 0.0
        for o1 in u1.object_candidates:
            for o2 in u2.object_candidates:
                if o1.resolved_target and o1.resolved_target == o2.resolved_target:
                    best = max(best, 0.72 + 0.18 * min(o1.confidence, o2.confidence))
        return best

    def _same_carrier_diff_facet_score(self, u1: DiscourseUnit, u2: DiscourseUnit) -> float:
        best = 0.0
        for o1 in u1.object_candidates:
            for o2 in u2.object_candidates:
                if o1.carrier and o1.carrier == o2.carrier and o1.facet and o2.facet and o1.facet != o2.facet:
                    best = max(best, 0.80 + 0.10 * min(o1.confidence, o2.confidence))
        return best

    def _related_target_score(self, u1: DiscourseUnit, u2: DiscourseUnit) -> float:
        best = 0.0
        for o1 in u1.object_candidates:
            for o2 in u2.object_candidates:
                score = 0.0
                if o1.carrier and o1.carrier == o2.carrier:
                    if o1.facet == o2.facet and o1.facet:
                        score = 0.90
                    elif (not o1.facet and o2.facet) or (o1.facet and not o2.facet):
                        score = 0.72
                    elif self._facet_family(o1.facet) == self._facet_family(o2.facet) and self._facet_family(o1.facet):
                        # 同 family 但 facet 不同，只保留中等相关，避免把不同子问题硬并成一个 RU
                        score = 0.58
                elif set(o1.topic_refs) & set(o2.topic_refs):
                    score = 0.64
                best = max(best, score)
        return best

    def _facet_family(self, facet: str) -> str:
        if facet in {"H值含义", "说明"}:
            return "clarification"
        if facet in {"排序说明", "排序"}:
            return "ordering"
        if facet in {"图例"}:
            return "legend"
        if facet in {"列顺序", "方法"}:
            return "table_layout"
        if facet in {"讨论", "结果解释", "归因解释"}:
            return "discussion"
        if facet in {"理论合理性", "必要充分性", "问题覆盖性", "基准一致性"}:
            return "framework_validation"
        return facet or ""

    def _proximity_score(self, u1: DiscourseUnit, u2: DiscourseUnit) -> float:
        paragraph_gap = abs(u1.paragraph_index - u2.paragraph_index)
        order_gap = abs(u1.order_index - u2.order_index)
        if paragraph_gap == 0 and order_gap <= 2:
            return 1.0
        if paragraph_gap <= 1 and order_gap <= 4:
            return 0.78
        if paragraph_gap <= 2 and order_gap <= 6:
            return 0.55
        return 0.25
