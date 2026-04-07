from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Set

from .models import DiscourseUnit, ObjectRef, RequestGraphEdge, RequestUnit


class Canonicalizer:
    STRONG_EDGE_TYPES = {"same_target", "request_for", "supports", "elaborates"}

    def build_request_units(self, units: List[DiscourseUnit], edges: List[RequestGraphEdge]) -> List[RequestUnit]:
        unit_map = {u.unit_id: u for u in units}
        adjacency = self._build_adjacency(edges)
        components = self._connected_components(unit_map.keys(), adjacency)
        rus: List[RequestUnit] = []
        for comp in components:
            comp_units = [unit_map[uid] for uid in sorted(comp, key=lambda x: unit_map[x].order_index)]
            if not self._should_emit_component(comp_units):
                continue
            head = self._pick_head(comp_units)
            ru = self._component_to_request_unit(f"RU-{len(rus)+1}", head, comp_units, edges)
            ru = ru.normalize()
            if self._should_drop_ru(ru, comp_units):
                continue
            rus.append(ru)
        return rus

    def _build_adjacency(self, edges: List[RequestGraphEdge]) -> Dict[str, Set[str]]:
        adjacency: Dict[str, Set[str]] = defaultdict(set)
        for e in edges:
            if e.edge_type not in self.STRONG_EDGE_TYPES:
                continue
            adjacency[e.source_id].add(e.target_id)
            adjacency[e.target_id].add(e.source_id)
        return adjacency

    def _connected_components(self, node_ids, adjacency) -> List[Set[str]]:
        visited = set()
        comps: List[Set[str]] = []
        for nid in node_ids:
            if nid in visited:
                continue
            stack = [nid]
            comp = set()
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.add(cur)
                for nb in adjacency.get(cur, set()):
                    if nb not in visited:
                        stack.append(nb)
            comps.append(comp)
        return comps

    def _should_emit_component(self, units: List[DiscourseUnit]) -> bool:
        roles = [u.best_role() for u in units]
        return any(r in {"request", "complaint", "reason"} for r in roles)

    def _pick_head(self, units: List[DiscourseUnit]) -> DiscourseUnit:
        requests = [u for u in units if u.best_role() == "request"]
        if requests:
            return sorted(requests, key=lambda u: (u.role_probs.get("request", 0.0), u.confidence, -u.order_index), reverse=True)[0]
        complaints = [u for u in units if u.best_role() == "complaint"]
        if complaints:
            return sorted(complaints, key=lambda u: (u.role_probs.get("complaint", 0.0), u.confidence, -u.order_index), reverse=True)[0]
        return units[-1]

    def _component_to_request_unit(self, ru_id: str, head: DiscourseUnit, units: List[DiscourseUnit], edges: List[RequestGraphEdge]) -> RequestUnit:
        issue_texts: List[str] = []
        reason_texts: List[str] = []
        context_texts: List[str] = []
        for u in units:
            role = u.best_role()
            if role == "complaint":
                issue_texts.append(u.text)
            elif role == "reason":
                reason_texts.append(u.text)
            elif role == "context":
                context_texts.append(u.text)

        request_text = head.text if head.best_role() in {"request", "complaint"} else ""
        target = self._resolve_target_for_component(head, units, edges)
        action = self._map_action(head, target, issue_texts)
        explicitness = "显式" if head.best_role() == "request" or head.text.endswith("？") or "建议" in head.text else "隐式"
        return RequestUnit(
            id=ru_id,
            head_unit_id=head.unit_id,
            member_unit_ids=[u.unit_id for u in units],
            raw_text=" ".join(u.text for u in units),
            request_text=request_text,
            issue_texts=issue_texts,
            reason_texts=reason_texts,
            context_texts=context_texts,
            explicitness=explicitness,
            action_demand=action,
            target_kind=target.kind,
            target_entity=target.resolved_target,
            explicit_refs=target.explicit_refs,
            topic_refs=target.topic_refs,
            expected_revision_type=self._infer_expected_revision_type(target.kind, action, target.resolved_target),
            expected_evidence_type=self._infer_expected_evidence_type(target.kind, target.resolved_target),
            verifiability=self._infer_verifiability(target, action),
            evidence_hint=self._build_evidence_hint(issue_texts, reason_texts, context_texts),
            confidence=round(sum(u.confidence for u in units) / len(units), 3),
        )

    def _resolve_target_for_component(self, head: DiscourseUnit, units: List[DiscourseUnit], edges: List[RequestGraphEdge]) -> ObjectRef:
        head_candidates = self._sorted_candidates(head.object_candidates, prefer_explicit=head.best_role() in {"request", "complaint"})
        if head_candidates and head_candidates[0].is_concrete():
            return head_candidates[0]
        linked = self._linked_units(head, units, edges)
        linked_objects: List[ObjectRef] = []
        for u in linked:
            linked_objects.extend(self._sorted_candidates(u.object_candidates, prefer_explicit=True))
        if linked_objects:
            best = self._pick_best_from_candidates(linked_objects)
            if best:
                return best
        all_objects: List[ObjectRef] = []
        for u in units:
            all_objects.extend(u.object_candidates)
        best = self._pick_best_from_candidates(all_objects)
        if best:
            return best
        return ObjectRef(ref_id="OBJ::未解析对象", kind="other", explicit_refs=[], topic_refs=[], carrier="", facet="", resolved_target="未解析对象", confidence=0.1)

    def _linked_units(self, head: DiscourseUnit, units: List[DiscourseUnit], edges: List[RequestGraphEdge]) -> List[DiscourseUnit]:
        linked_ids = set()
        for e in edges:
            if e.edge_type not in self.STRONG_EDGE_TYPES:
                continue
            if e.source_id == head.unit_id:
                linked_ids.add(e.target_id)
            if e.target_id == head.unit_id:
                linked_ids.add(e.source_id)
        unit_map = {u.unit_id: u for u in units}
        return [unit_map[uid] for uid in sorted(linked_ids, key=lambda x: unit_map[x].order_index) if uid in unit_map]

    def _sorted_candidates(self, candidates: List[ObjectRef], prefer_explicit: bool = False) -> List[ObjectRef]:
        return sorted(candidates, key=lambda o: (o.is_concrete(), bool(o.facet), bool(o.explicit_refs) if prefer_explicit else False, not o.inherited, o.confidence, len(o.resolved_target)), reverse=True)

    def _pick_best_from_candidates(self, candidates: List[ObjectRef]) -> ObjectRef | None:
        if not candidates:
            return None
        counter = Counter((c.resolved_target, c.kind) for c in candidates)
        return sorted(candidates, key=lambda c: (counter[(c.resolved_target, c.kind)], c.is_concrete(), bool(c.facet), bool(c.explicit_refs), not c.inherited, c.confidence, len(c.resolved_target)), reverse=True)[0]

    def _map_action(self, head: DiscourseUnit, target: ObjectRef, issue_texts: List[str]) -> str:
        best_action = head.best_action()
        if best_action == "add": return "补充"
        if best_action == "clarify": return "澄清"
        if best_action == "revise": return "修正"
        if best_action == "delete": return "删除"
        if best_action == "reorganize": return "重组"
        if best_action == "proofread": return "校对"
        if best_action == "justify": return "论证"
        if best_action == "compare": return "比较"
        text = " ".join([head.text] + issue_texts)
        if any(k in text for k in ["互换", "转换成", "调整顺序", "映射"]): return "重组"
        if any(k in text for k in ["拼写", "校样", "第186行"]): return "校对"
        if any(k in text for k in ["值得验证", "必要又充分", "说服力较弱"]): return "论证"
        if any(k in text for k in ["DualFocus", "相似", "自我反思"]): return "比较"
        if any(k in text for k in ["图例", "缺少", "未提到", "并未被提及"]): return "补充"
        if any(k in text for k in ["解释", "说明", "讨论", "定义", "代表什么"]): return "澄清"
        if any(k in text for k in ["矛盾", "不一致"]): return "修正"
        return "修改"

    def _infer_expected_revision_type(self, target_kind: str, action: str, target_entity: str) -> str:
        if action == "校对": return "校对修正"
        if action == "论证": return "论证补充"
        if action == "比较": return "相关工作补充"
        if target_kind in {"figure", "table"}: return "图表修改"
        if target_kind == "method": return "方法补充"
        if action == "重组": return "重组结构"
        if action == "删除": return "删除内容"
        if action in {"澄清", "修正"}: return "讨论补充"
        if action == "补充": return "新增内容"
        return "改写内容"

    def _infer_expected_evidence_type(self, target_kind: str, target_entity: str) -> str:
        if target_kind in {"figure", "table"}:
            if any(k in target_entity for k in ["图例", "图注", "表注"]): return "图注表注"
            return "图表内容"
        if target_kind == "method": return "方法描述"
        if target_kind == "equation": return "公式定义"
        if target_kind == "language" or "修正" in target_entity: return "行文表述"
        if target_kind == "related_work": return "相关工作"
        if target_kind in {"claim", "framework", "dataset"}: return "讨论分析"
        if target_kind == "result": return "实验结果"
        return "正文文本"

    def _infer_verifiability(self, target: ObjectRef, action: str) -> str:
        if target.explicit_refs and target.is_concrete() and action in {"补充", "澄清", "重组", "校对"}: return "high"
        if target.is_concrete() and target.kind in {"method", "equation", "claim", "framework", "dataset", "related_work", "result"}: return "medium"
        return "low"

    def _build_evidence_hint(self, issue_texts: List[str], reason_texts: List[str], context_texts: List[str]) -> str:
        hints: List[str] = []
        hints.extend(issue_texts[:2])
        hints.extend(reason_texts[:2])
        if not hints:
            hints.extend(context_texts[:1])
        return "；".join(hints)[:240]

    def _should_drop_ru(self, ru: RequestUnit, comp_units: List[DiscourseUnit]) -> bool:
        # 丢掉纯泛化、不可审核的总括性 complaint/context
        if ru.target_entity == "未解析对象" and len(comp_units) == 1 and comp_units[0].best_role() == "complaint":
            return True
        return False
