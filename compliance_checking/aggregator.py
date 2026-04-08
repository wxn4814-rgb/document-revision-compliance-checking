from __future__ import annotations

from typing import Dict, List, Sequence

from .schemas import CandidateEvidence, ComplianceCheckConfig, CoverageResult, Obligation

try:
    from models import RequestUnit
except Exception:  # pragma: no cover
    from ..models import RequestUnit  # type: ignore


class CoverageAggregator:
    """
    将“是否满足请求”建模为一组 obligations 的覆盖问题。

    创新点落在这里：
    - 不是把 request 和单条 evidence 做一对一分类；
    - 而是把 request 拆成 target/location/edit/modality/semantic obligations；
    - 允许多条跨层级证据协同覆盖同一个 request。
    """

    def __init__(self, config: ComplianceCheckConfig | None = None):
        self.config = config or ComplianceCheckConfig()

    def aggregate(
        self,
        request_unit: RequestUnit,
        obligations: Sequence[Obligation],
        candidates: Sequence[CandidateEvidence],
    ) -> CoverageResult:
        coverage: Dict[str, float] = {ob.obligation_id: 0.0 for ob in obligations}
        selected: List[CandidateEvidence] = []
        remaining = list(candidates)
        notes: List[str] = []

        while remaining and len(selected) < self.config.max_selected_evidence:
            best_idx = None
            best_gain = 0.0
            for idx, cand in enumerate(remaining):
                gain = self._marginal_gain(cand, obligations, coverage)
                if gain > best_gain:
                    best_gain = gain
                    best_idx = idx
            if best_idx is None or best_gain < self.config.min_gain:
                break
            chosen = remaining.pop(best_idx)
            selected.append(chosen)
            for ob in obligations:
                cur = coverage[ob.obligation_id]
                inc = self._obligation_support(chosen, ob)
                coverage[ob.obligation_id] = max(cur, inc)
            notes.append(f"selected={chosen.evidence.evidence_id},gain={best_gain:.3f}")

        weighted_sum = 0.0
        total_weight = 0.0
        for ob in obligations:
            cov = coverage[ob.obligation_id]
            weighted_sum += ob.weight * cov
            total_weight += ob.weight
        score = (weighted_sum / total_weight) if total_weight > 0 else 0.0

        selected_evidences = [c.evidence for c in selected]
        strong_count = sum(1 for ev in selected_evidences if ev.strength == "strong")
        has_multimodal = any(ev.alignment_level == "multimodal" for ev in selected_evidences)
        only_structural = bool(selected_evidences) and all(
            ev.alignment_level == "section" and ev.edit_op in {"matched", "renamed", "moved"}
            for ev in selected_evidences
        )
        contradictory = self._is_contradictory(request_unit, selected_evidences)

        if strong_count > 0:
            score += self.config.strong_evidence_bonus * min(1.0, strong_count / 2.0)
        if has_multimodal and request_unit.target_kind in {"figure", "table", "equation"}:
            score += self.config.multimodal_bonus
        if contradictory:
            score -= self.config.contradictory_penalty
        if only_structural:
            score = min(score, self.config.structural_only_cap)
        if request_unit.verifiability == "low":
            score = min(score, self.config.low_verifiability_cap)

        score = max(0.0, min(1.0, score))

        return CoverageResult(
            obligation_coverage={k: round(v, 4) for k, v in coverage.items()},
            selected_evidence_ids=[ev.evidence_id for ev in selected_evidences],
            selected_alignment_levels=list(dict.fromkeys(ev.alignment_level for ev in selected_evidences)),
            selected_modalities=list(dict.fromkeys(ev.modality for ev in selected_evidences)),
            selected_edit_ops=list(dict.fromkeys(ev.edit_op for ev in selected_evidences)),
            global_score=round(score, 6),
            structural_only=only_structural,
            contradictory=contradictory,
            notes=notes,
        )

    def _marginal_gain(
        self,
        candidate: CandidateEvidence,
        obligations: Sequence[Obligation],
        current_coverage: Dict[str, float],
    ) -> float:
        gain = 0.0
        for ob in obligations:
            support = self._obligation_support(candidate, ob)
            if support <= current_coverage[ob.obligation_id]:
                continue
            gain += ob.weight * (support - current_coverage[ob.obligation_id])
        return gain

    def _obligation_support(self, candidate: CandidateEvidence, obligation: Obligation) -> float:
        raw = candidate.obligation_scores.get(obligation.obligation_id, 0.0)
        if raw > 0:
            boost = 0.08 * candidate.retrieval_score
            # 语义方面比 target/edit 更容易出现过拟合，单条证据的提升幅度收紧一些。
            if obligation.obligation_type == "semantic_aspect":
                boost = 0.04 * candidate.retrieval_score
            return min(1.0, raw + boost)

        ev = candidate.evidence
        if obligation.obligation_type == "edit_intent" and ev.edit_op in obligation.expected_values:
            return 0.6
        if obligation.obligation_type == "modality_expectation" and ev.modality in obligation.expected_values:
            return 0.55
        return 0.0

    def _is_contradictory(self, ru: RequestUnit, evidences) -> bool:
        # 对新增/补充类请求，只有 delete 而无 add/rewrite，视为冲突。
        if ru.action_demand in {"补充", "澄清", "论证", "比较"}:
            has_positive = any(ev.edit_op in {"add", "rewrite", "modified"} for ev in evidences)
            has_negative = any(ev.edit_op == "delete" for ev in evidences)
            return has_negative and not has_positive
        return False
