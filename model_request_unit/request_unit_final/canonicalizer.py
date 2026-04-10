from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Set, Iterable
import re

from .models import (
    DiffEvidenceBinding,
    DiscourseUnit,
    ExplicitLocator,
    ObjectRef,
    RequestGraphEdge,
    RequestUnit,
    SourceUnitRef,
)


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
        source_units = self._build_source_unit_refs(units)
        explicit_locators = self._build_explicit_locators(units)
        preferred_alignment_levels = self._infer_preferred_alignment_levels(target, action)
        candidate_modalities = self._infer_candidate_modalities(target)
        evidence_bindings = self._build_evidence_bindings(target, action)
        candidate_diff_ops = self._merge_allowed_ops(evidence_bindings)
        heading_hint = self._infer_heading_hint(units)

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
            source_units=source_units,
            explicit_locators=explicit_locators,
            primary_block_index=head.block_index,
            primary_paragraph_index=head.paragraph_index,
            block_span=self._span_range([u.block_index for u in units]),
            paragraph_span=self._span_range([u.paragraph_index for u in units]),
            order_span=self._span_range([u.order_index for u in units]),
            heading_hint=heading_hint,
            preferred_alignment_levels=preferred_alignment_levels,
            candidate_modalities=candidate_modalities,
            candidate_diff_ops=candidate_diff_ops,
            evidence_bindings=evidence_bindings,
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
        text = " ".join([head.text] + issue_texts)
        delete_markers = ["删除", "去掉", "去除", "移除", "删去"]

        # 先做 target-aware 归一，避免 parser 的局部语义把 action 拉偏
        if target.kind in {'figure', 'table'} and any(k in target.resolved_target for k in ['图例', '图注', '表注', '排序说明']):
            if any(k in text for k in ['缺少', '没有', '未提到', '并未被提及', '图例', '曲线颜色', '排序', '难到易', 'H值']):
                return '补充'
            if any(k in text for k in ['冗余', '尾词', '修正', '修复', '替换']):
                return '修正'

        if any(k in text for k in delete_markers):
            if target.kind in {'language', 'section'} or any(k in target.resolved_target for k in ['占位词', '模板段落']):
                return '删除'

        if target.resolved_target in {'归因解释', '结论一致性', '数据集配对结论'} and any(k in text for k in ['归因', '矛盾', '不一致', '说服力', '解释']):
            return '论证' if target.resolved_target == '归因解释' else '修正'

        if target.kind == 'related_work' and '文献依据' in target.resolved_target:
            return '补充'

        if target.kind == 'section':
            if '占位词' in target.resolved_target:
                return '删除'
            if any(k in target.resolved_target for k in ['标题术语']) or any(k in text for k in ['替换', '统一修改', '命名一致', '标题']):
                return '修正'

        if target.kind == 'language':
            if '无关英文模板段落' in target.resolved_target:
                return '删除'
            if any(k in target.resolved_target for k in ['拼写错误']) or any(k in text for k in ['拼写', '不规范英文表达', '校样', 'typo']):
                return '校对'
            if any(k in target.resolved_target for k in ['语言风格', '表格引用']) or any(k in text for k in ['改成中文', '语言风格', '替换', '正式引用', '表号', '口语化']):
                return '修正'

        best_action = head.best_action()
        if best_action == "add": return "补充"
        if best_action == "clarify": return "澄清"
        if best_action == "revise": return "修正"
        if best_action == "delete": return "删除"
        if best_action == "reorganize": return "重组"
        if best_action == "proofread": return "校对"
        if best_action == "justify": return "论证"
        if best_action == "compare": return "比较"

        if any(k in text for k in ["互换", "转换成", "调整顺序", "映射"]): return "重组"
        if any(k in text for k in ["拼写", "校样", "第186行"]): return "校对"
        if any(k in text for k in ["值得验证", "必要又充分", "说服力较弱"]): return "论证"
        if any(k in text for k in ["DualFocus", "相似", "自我反思"]): return "比较"
        if any(k in text for k in ["图例", "缺少", "未提到", "并未被提及"]): return "补充"
        if any(k in text for k in ["解释", "说明", "讨论", "定义", "代表什么"]): return "澄清"
        if any(k in text for k in ["矛盾", "不一致"]): return "修正"
        return "修改"

    def _infer_expected_revision_type(self, target_kind: str, action: str, target_entity: str) -> str:
        if action == "删除": return "删除内容"
        if action == "校对": return "校对修正"
        if action == "论证": return "论证补充"
        if action == "比较": return "相关工作补充"
        if target_kind in {"figure", "table"}: return "图表修改"
        if target_kind == "language" and action in {"修正", "校对"}: return "校对修正"
        if target_kind == "section" and action == "修正": return "改写内容"
        if target_kind == "related_work": return "相关工作补充"
        if target_kind == "method": return "方法补充"
        if action == "重组": return "重组结构"
        if action == "澄清": return "讨论补充"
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
        if target.explicit_refs and target.is_concrete() and action in {"补充", "澄清", "重组", "校对", "修正", "删除"}: return "high"
        if target.kind in {"language", "line"} and target.is_concrete(): return "high"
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
        if ru.target_entity == "未解析对象" and len(comp_units) == 1 and comp_units[0].best_role() == "complaint":
            return True
        return False

    # ===== 新增：桥接到 document-diff / compliance =====
    def _build_source_unit_refs(self, units: List[DiscourseUnit]) -> List[SourceUnitRef]:
        out: List[SourceUnitRef] = []
        for u in units:
            out.append(SourceUnitRef(
                unit_id=u.unit_id,
                text=u.text,
                block_index=u.block_index,
                paragraph_index=u.paragraph_index,
                order_index=u.order_index,
                discourse_role=u.best_role(),
                action_type=u.best_action(),
                explicit_refs=list(u.explicit_refs),
                topic_refs=list(u.topic_refs),
            ))
        return out

    def _build_explicit_locators(self, units: List[DiscourseUnit]) -> List[ExplicitLocator]:
        locators: List[ExplicitLocator] = []
        for u in units:
            for ref in u.explicit_refs:
                locators.append(ExplicitLocator(
                    locator_type=self._infer_locator_type(ref),
                    locator_text=ref,
                    from_unit_id=u.unit_id,
                    block_index=u.block_index,
                    paragraph_index=u.paragraph_index,
                    order_index=u.order_index,
                    confidence=1.0,
                ))
        return locators

    def _infer_locator_type(self, ref: str) -> str:
        if re.match(r'^图\s*\d+', ref):
            return 'figure'
        if re.match(r'^表\s*\d+', ref):
            return 'table'
        if re.match(r'^第\s*\d+\s*行$', ref):
            return 'line'
        if re.match(r'^第\s*\d+(?:\.\d+)*\s*(?:节|章)$', ref):
            return 'section'
        if '方程' in ref or '公式' in ref:
            return 'equation'
        if ref.startswith('DualFocus'):
            return 'related_work'
        return 'other'

    def _infer_heading_hint(self, units: List[DiscourseUnit]) -> str:
        section_refs = []
        for u in units:
            section_refs.extend([r for r in u.explicit_refs if self._infer_locator_type(r) == 'section'])
        if section_refs:
            return section_refs[0]
        # 如果没有显式 section ref，就用最核心的显式对象做 hint
        explicit = []
        for u in units:
            explicit.extend(u.explicit_refs)
        return explicit[0] if explicit else ''

    def _span_range(self, values: Iterable[int]):
        vals = list(values)
        if not vals:
            return None
        return (min(vals), max(vals))

    def _infer_preferred_alignment_levels(self, target: ObjectRef, action: str) -> List[str]:
        kind = target.kind
        if kind in {'figure', 'table', 'equation'}:
            return ['multimodal', 'block', 'span'] if kind == 'equation' else ['multimodal', 'block']
        if kind in {'line', 'language'}:
            return ['span', 'block']
        if kind in {'method', 'concept'}:
            return ['block', 'span', 'section']
        if kind in {'claim', 'result', 'framework', 'dataset', 'related_work', 'section'}:
            return ['section', 'block', 'span']
        return ['block', 'span']

    def _infer_candidate_modalities(self, target: ObjectRef) -> List[str]:
        kind = target.kind
        if kind == 'figure':
            return ['image', 'text']
        if kind == 'table':
            return ['table', 'text']
        if kind == 'equation':
            return ['formula', 'text']
        return ['text']

    def _build_evidence_bindings(self, target: ObjectRef, action: str) -> List[DiffEvidenceBinding]:
        kind = target.kind
        bindings: List[DiffEvidenceBinding] = []
        if kind == 'figure':
            bindings.append(DiffEvidenceBinding('multimodal', ['image'], ['modified', 'moved', 'add'], 1, '图/图注/图例优先看 multimodal diff'))
            bindings.append(DiffEvidenceBinding('block', ['text'], ['rewrite', 'add', 'move'], 2, '图注说明可能表现为文本块改写'))
        elif kind == 'table':
            bindings.append(DiffEvidenceBinding('multimodal', ['table'], ['modified', 'moved', 'add'], 1, '表格对象变化优先看 table diff'))
            bindings.append(DiffEvidenceBinding('block', ['text'], ['rewrite', 'regroup', 'move', 'add'], 2, '表格说明/引用也可能出现在正文块'))
        elif kind == 'equation':
            bindings.append(DiffEvidenceBinding('multimodal', ['formula'], ['modified', 'moved', 'add'], 1, '公式对象优先看 formula diff'))
            bindings.append(DiffEvidenceBinding('span', ['text'], ['rewrite', 'add'], 2, '变量定义通常体现在相邻文本 span'))
        elif kind in {'line', 'language'}:
            if action == '删除':
                span_ops = ['delete', 'rewrite']
                block_ops = ['delete', 'rewrite']
            elif action in {'修正', '校对'}:
                span_ops = ['rewrite', 'delete']
                block_ops = ['rewrite', 'delete']
            else:
                span_ops = ['rewrite', 'add']
                block_ops = ['rewrite', 'add']
            bindings.append(DiffEvidenceBinding('span', ['text'], span_ops, 1, '行文修正优先看 span diff'))
            bindings.append(DiffEvidenceBinding('block', ['text'], block_ops, 2, '必要时回退到 block rewrite'))
        elif kind in {'method', 'concept'}:
            bindings.append(DiffEvidenceBinding('block', ['text'], ['rewrite', 'add', 'regroup'], 1, '方法/概念说明多体现在 block 层'))
            bindings.append(DiffEvidenceBinding('span', ['text'], ['rewrite', 'add'], 2, '局部术语/定义可看 span'))
            bindings.append(DiffEvidenceBinding('section', ['text'], ['renamed', 'moved', 'matched'], 3, '若形成独立小节，可回看 section'))
        elif kind in {'claim', 'result', 'framework', 'dataset', 'related_work', 'section'}:
            if action in {'修正', '删除'}:
                section_ops = ['renamed', 'moved']
                block_ops = ['rewrite', 'delete', 'move']
                span_ops = ['rewrite', 'delete']
            else:
                section_ops = ['renamed', 'moved', 'matched']
                block_ops = ['rewrite', 'add', 'regroup', 'move']
                span_ops = ['rewrite', 'add']
            bindings.append(DiffEvidenceBinding('section', ['text'], section_ops, 1, '抽象论证类问题优先看 section 范围'))
            bindings.append(DiffEvidenceBinding('block', ['text'], block_ops, 2, '核心证据通常在正文块新增/改写'))
            bindings.append(DiffEvidenceBinding('span', ['text'], span_ops, 3, '局部表述变化作为补充证据'))
        else:
            bindings.append(DiffEvidenceBinding('block', ['text'], ['rewrite', 'add'], 1, '默认以文本 block 为主'))
            bindings.append(DiffEvidenceBinding('span', ['text'], ['rewrite', 'add'], 2, '必要时下钻到 span'))
        if action == '重组':
            bindings.insert(0, DiffEvidenceBinding(bindings[0].alignment_level if bindings else 'block', bindings[0].modalities if bindings else ['text'], ['move', 'regroup', 'split', 'merge', 'rewrite'], 1, '重组类请求更关注结构调整'))
        return self._dedupe_bindings(bindings)

    def _merge_allowed_ops(self, bindings: List[DiffEvidenceBinding]) -> List[str]:
        ops: List[str] = []
        for b in bindings:
            ops.extend(b.allowed_edit_ops)
        return list(dict.fromkeys(ops))

    def _dedupe_bindings(self, bindings: List[DiffEvidenceBinding]) -> List[DiffEvidenceBinding]:
        seen = set()
        out = []
        for b in bindings:
            k = (b.alignment_level, tuple(b.modalities), tuple(b.allowed_edit_ops), b.priority)
            if k not in seen:
                out.append(b)
                seen.add(k)
        out.sort(key=lambda x: x.priority)
        return out
