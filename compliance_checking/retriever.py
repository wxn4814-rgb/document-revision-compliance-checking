from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple
import math

from .schemas import CandidateEvidence, ComplianceProfile, EvidenceRecord, Obligation

try:
    from models import RequestUnit
except Exception:  # pragma: no cover
    from ..models import RequestUnit  # type: ignore


def _norm(text: str) -> str:
    return " ".join(str(text or "").replace("\u3000", " ").split()).strip().lower()


def _contains_any(haystack: str, needles: Sequence[str]) -> bool:
    norm_hay = _norm(haystack)
    return any(_norm(n) and _norm(n) in norm_hay for n in needles)


def _jaccard_terms(a: Iterable[str], b: Iterable[str]) -> float:
    sa = {_norm(x) for x in a if _norm(x)}
    sb = {_norm(x) for x in b if _norm(x)}
    if not sa and not sb:
        return 0.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def _span_overlap(a, b) -> float:
    if not a or not b:
        return 0.0
    a0, a1 = a
    b0, b1 = b
    inter = max(0, min(a1, b1) - max(a0, b0) + 1)
    union = max(a1, b1) - min(a0, b0) + 1
    return inter / union if union > 0 else 0.0


def _char_ngram_overlap(a: str, b: str, n: int = 2) -> float:
    a = _norm(a).replace(" ", "")
    b = _norm(b).replace(" ", "")
    if len(a) < n or len(b) < n:
        return 0.0
    sa = {a[i:i+n] for i in range(len(a)-n+1)}
    sb = {b[i:i+n] for i in range(len(b)-n+1)}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def _semantic_alias_score(expected_values: Sequence[str], hay: str) -> float:
    groups = [
        {"解释", "说明", "定义", "含义", "表示", "代表", "指"},
        {"补充", "新增", "增加", "加入", "补足"},
        {"讨论", "分析", "原因", "归因", "对照", "比较"},
        {"图例", "图注", "表注", "颜色", "caption", "legend"},
    ]
    norm_vals = [_norm(v) for v in expected_values if _norm(v)]
    norm_hay = _norm(hay)
    best = 0.0
    for group in groups:
        val_hit = any(any(g in v for g in group) for v in norm_vals)
        hay_hit = any(g in norm_hay for g in group)
        if val_hit and hay_hit:
            best = max(best, 0.65)
    return best


class EvidenceRetriever:
    """
    先基于上游 evidence_bindings 做硬过滤，再用目标/位置/操作/模态/语义五元信号排序。
    """

    def retrieve(
        self,
        request_unit: RequestUnit,
        profile: ComplianceProfile,
        obligations: Sequence[Obligation],
        evidence_pool: Sequence[EvidenceRecord],
        limit: int,
    ) -> List[CandidateEvidence]:
        candidates: List[CandidateEvidence] = []
        for ev in evidence_pool:
            comps = self._component_scores(request_unit, profile, obligations, ev)
            total = (
                0.30 * comps["target"]
                + 0.22 * comps["location"]
                + 0.18 * comps["edit"]
                + 0.10 * comps["modality"]
                + 0.20 * comps["semantic"]
            )
            total += 0.05 * max(0.0, min(1.0, ev.score))
            total += 0.03 if ev.strength == "strong" else (0.01 if ev.strength == "medium" else 0.0)
            obligation_scores = {ob.obligation_id: self._obligation_match_score(ob, request_unit, ev) for ob in obligations}
            matched_ids = [ob_id for ob_id, sc in obligation_scores.items() if sc >= 0.45]
            candidates.append(CandidateEvidence(
                evidence=ev,
                retrieval_score=round(min(1.0, total), 6),
                component_scores=comps,
                obligation_scores=obligation_scores,
                matched_obligation_ids=matched_ids,
            ))

        candidates.sort(key=lambda x: (x.retrieval_score, x.evidence.score, x.evidence.confidence), reverse=True)
        return candidates[:limit]

    def _component_scores(
        self,
        ru: RequestUnit,
        profile: ComplianceProfile,
        obligations: Sequence[Obligation],
        ev: EvidenceRecord,
    ) -> Dict[str, float]:
        return {
            "target": self._target_score(ru, ev),
            "location": self._location_score(ru, ev),
            "edit": self._edit_score(profile, ev),
            "modality": self._modality_score(profile, ev),
            "semantic": self._semantic_score(obligations, ru, ev),
        }

    def _target_score(self, ru: RequestUnit, ev: EvidenceRecord) -> float:
        target_values = [ru.target_entity] + list(ru.explicit_refs) + list(ru.topic_refs)
        target_values = [x for x in target_values if x]
        hay = ev.combined_text()
        if ru.explicit_refs and _contains_any(hay, ru.explicit_refs):
            return 1.0
        if ru.target_entity and _contains_any(hay, [ru.target_entity]):
            return 0.92
        if ru.topic_refs and _contains_any(hay, ru.topic_refs):
            return 0.72
        sim = _jaccard_terms(target_values, ev.explicit_refs + ev.topic_refs + ev.keywords)
        if sim > 0:
            return min(0.75, 0.45 + 0.35 * sim)
        return 0.15

    def _location_score(self, ru: RequestUnit, ev: EvidenceRecord) -> float:
        hay = " ".join(ev.heading_path_old + ev.heading_path_new + ev.explicit_refs + ev.keywords + ev.notes)
        locators = [loc.locator_text for loc in ru.explicit_locators if loc.locator_text]
        if locators and _contains_any(hay, locators):
            return 1.0
        if ru.heading_hint and _contains_any(hay, [ru.heading_hint]):
            return 0.85

        # 使用 block/paragraph span 做结构邻域重叠
        block_ov = max(_span_overlap(ru.block_span, ev.block_span_old), _span_overlap(ru.block_span, ev.block_span_new))
        para_ov = max(_span_overlap(ru.paragraph_span, ev.paragraph_span_old), _span_overlap(ru.paragraph_span, ev.paragraph_span_new))
        if block_ov > 0 or para_ov > 0:
            return min(0.80, 0.35 + 0.30 * block_ov + 0.25 * para_ov)

        if ru.target_location == "全局":
            return 0.55
        return 0.1

    def _edit_score(self, profile: ComplianceProfile, ev: EvidenceRecord) -> float:
        if ev.edit_op in profile.candidate_diff_ops:
            return 1.0
        # 允许近邻 edit op 作为泛化兜底
        neighbors = {
            "rewrite": {"modified", "add"},
            "modified": {"rewrite", "add"},
            "add": {"rewrite", "modified"},
            "move": {"moved", "regroup", "split", "merge"},
            "moved": {"move", "regroup"},
            "regroup": {"move", "split", "merge", "rewrite"},
            "split": {"merge", "regroup", "rewrite"},
            "merge": {"split", "regroup", "rewrite"},
            "delete": {"rewrite"},
        }
        for op in profile.candidate_diff_ops:
            if ev.edit_op in neighbors.get(op, set()):
                return 0.72
        return 0.18

    def _modality_score(self, profile: ComplianceProfile, ev: EvidenceRecord) -> float:
        if ev.modality in profile.candidate_modalities:
            return 1.0
        if ev.modality == "text" and "text" in profile.candidate_modalities:
            return 0.80
        return 0.15

    def _semantic_score(self, obligations: Sequence[Obligation], ru: RequestUnit, ev: EvidenceRecord) -> float:
        sem_obs = [ob for ob in obligations if ob.obligation_type == "semantic_aspect"]
        if not sem_obs:
            return 0.55 if ev.strength != "weak" else 0.35
        scores = [self._obligation_match_score(ob, ru, ev) for ob in sem_obs]
        return max(scores) if scores else 0.25

    def _obligation_match_score(self, ob: Obligation, ru: RequestUnit, ev: EvidenceRecord) -> float:
        hay = ev.combined_text()
        vals = ob.expected_values

        if ob.obligation_type == "target_anchor":
            if vals and _contains_any(hay, vals):
                return 1.0
            return _jaccard_terms(vals, ev.explicit_refs + ev.topic_refs + ev.keywords)

        if ob.obligation_type == "location_anchor":
            if vals and _contains_any(hay, vals):
                return 1.0
            return max(
                _span_overlap(ru.block_span, ev.block_span_old),
                _span_overlap(ru.block_span, ev.block_span_new),
                _span_overlap(ru.paragraph_span, ev.paragraph_span_old),
                _span_overlap(ru.paragraph_span, ev.paragraph_span_new),
            )

        if ob.obligation_type == "edit_intent":
            if ev.edit_op in vals:
                return 1.0
            return 0.0

        if ob.obligation_type == "modality_expectation":
            return 1.0 if ev.modality in vals else 0.0

        if ob.obligation_type == "semantic_aspect":
            if vals and _contains_any(hay, vals):
                return 1.0
            term_overlap = _jaccard_terms(vals, ev.keywords + ev.topic_refs + ev.explicit_refs)
            char_overlap = _char_ngram_overlap(" ".join(vals), hay, n=2)
            alias_overlap = _semantic_alias_score(vals, hay)
            proxy = 0.0
            if ev.strength == "strong" and self._target_score(ru, ev) >= 0.7 and ev.edit_op in {"rewrite", "add", "modified"}:
                proxy = 0.42
            return max(term_overlap, min(1.0, 0.75 * char_overlap + 0.25 * alias_overlap), alias_overlap, proxy)

        return 0.0
