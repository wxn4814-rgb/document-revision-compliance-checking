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
                gain = self._marginal_gain(request_unit, cand, obligations, coverage, selected)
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
            if self._should_stop_early(request_unit, obligations, coverage, selected):
                break

        if self._needs_more_section_evidence(request_unit, selected):
            for cand in list(remaining):
                if len(selected) >= self.config.max_selected_evidence:
                    break
                ev = cand.evidence
                if ev.alignment_level != "section":
                    continue
                if ev.edit_op not in {"renamed", "moved", "rewrite", "matched"}:
                    continue
                selected.append(cand)
                for ob in obligations:
                    cur = coverage[ob.obligation_id]
                    inc = self._obligation_support(cand, ob)
                    coverage[ob.obligation_id] = max(cur, inc)
                notes.append(f"selected={cand.evidence.evidence_id},gain=section_support")
                if not self._needs_more_section_evidence(request_unit, selected):
                    break

        selected, compact_notes = self._compact_selected(request_unit, obligations, selected)
        notes.extend(compact_notes)
        coverage = self._coverage_from_selected(selected, obligations)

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
        target_ob_id = next((ob.obligation_id for ob in obligations if ob.obligation_type == "target_anchor"), "")
        edit_ob_id = next((ob.obligation_id for ob in obligations if ob.obligation_type == "edit_intent"), "")
        phrase_ob_ids = [ob.obligation_id for ob in obligations if ob.obligation_type == "phrase_change"]
        citation_ob_ids = [ob.obligation_id for ob in obligations if ob.obligation_type == "citation_signal"]
        joint_target_edit = any(
            cand.obligation_scores.get(target_ob_id, 0.0) >= 0.45
            and cand.obligation_scores.get(edit_ob_id, 0.0) >= 0.45
            for cand in selected
        ) if target_ob_id and edit_ob_id else False
        local_phrase_edit = any(
            cand.obligation_scores.get(target_ob_id, 0.0) >= 0.45
            and max((cand.obligation_scores.get(ob_id, 0.0) for ob_id in phrase_ob_ids), default=0.0) >= 0.55
            for cand in selected
        ) if target_ob_id and phrase_ob_ids else False
        citation_change = any(
            max((cand.obligation_scores.get(ob_id, 0.0) for ob_id in citation_ob_ids), default=0.0) >= 0.55
            and cand.obligation_scores.get(target_ob_id, 0.0) >= 0.35
            for cand in selected
        ) if citation_ob_ids else False

        if strong_count > 0:
            score += self.config.strong_evidence_bonus * min(1.0, strong_count / 2.0)
        if has_multimodal and request_unit.target_kind in {"figure", "table", "equation"}:
            score += self.config.multimodal_bonus
        if contradictory:
            score -= self.config.contradictory_penalty
        if only_structural and request_unit.target_kind not in {"section", "framework", "dataset", "claim", "related_work"}:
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
            joint_target_edit=joint_target_edit,
            local_phrase_edit=local_phrase_edit,
            citation_change=citation_change,
            notes=notes,
        )

    def _coverage_from_selected(
        self,
        selected: Sequence[CandidateEvidence],
        obligations: Sequence[Obligation],
    ) -> Dict[str, float]:
        coverage: Dict[str, float] = {ob.obligation_id: 0.0 for ob in obligations}
        for cand in selected:
            for ob in obligations:
                cur = coverage[ob.obligation_id]
                inc = self._obligation_support(cand, ob)
                coverage[ob.obligation_id] = max(cur, inc)
        return coverage

    def _compact_selected(
        self,
        request_unit: RequestUnit,
        obligations: Sequence[Obligation],
        selected: Sequence[CandidateEvidence],
    ) -> tuple[List[CandidateEvidence], List[str]]:
        if len(selected) <= 1:
            return list(selected), []

        core_types = {"target_anchor", "location_anchor", "edit_intent", "phrase_change", "citation_signal"}
        if request_unit.action_demand in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1", "\u6bd4\u8f83"}:
            core_types.add("semantic_aspect")
        core_obligations = [ob for ob in obligations if ob.obligation_type in core_types]
        core_coverage: Dict[str, float] = {ob.obligation_id: 0.0 for ob in core_obligations}
        kept: List[CandidateEvidence] = []
        notes: List[str] = []
        expected_section_count = max(1, min(3, len(request_unit.explicit_refs) or 1)) if request_unit.target_kind == "section" else 0

        ordered = sorted(selected, key=lambda cand: self._precision_score(request_unit, cand), reverse=True)
        for cand in ordered:
            ev = cand.evidence
            if not kept:
                kept.append(cand)
                for ob in core_obligations:
                    core_coverage[ob.obligation_id] = max(core_coverage[ob.obligation_id], self._obligation_support(cand, ob))
                continue

            if request_unit.target_kind == "section":
                section_kept = sum(
                    1
                    for item in kept
                    if item.evidence.alignment_level == "section"
                    and item.evidence.edit_op in {"renamed", "rewrite", "moved"}
                )
                if ev.alignment_level == "section" and ev.edit_op in {"renamed", "rewrite", "moved"} and section_kept < expected_section_count:
                    kept.append(cand)
                    for ob in core_obligations:
                        core_coverage[ob.obligation_id] = max(core_coverage[ob.obligation_id], self._obligation_support(cand, ob))
                    continue

            if self._adds_unique_core_support(request_unit, cand, core_obligations, core_coverage):
                kept.append(cand)
                for ob in core_obligations:
                    core_coverage[ob.obligation_id] = max(core_coverage[ob.obligation_id], self._obligation_support(cand, ob))
                continue

            notes.append(f"dropped={ev.evidence_id},reason=redundant_or_low_precision")

        kept_ids = {id(cand) for cand in kept}
        compacted = [cand for cand in selected if id(cand) in kept_ids]
        return compacted, notes

    def _adds_unique_core_support(
        self,
        request_unit: RequestUnit,
        candidate: CandidateEvidence,
        core_obligations: Sequence[Obligation],
        current_coverage: Dict[str, float],
    ) -> bool:
        target_support = max(
            (score for ob_id, score in candidate.obligation_scores.items() if ob_id.endswith(":target")),
            default=0.0,
        )
        phrase_support = max(
            (score for ob_id, score in candidate.obligation_scores.items() if ":phrase" in ob_id or ":citation" in ob_id),
            default=0.0,
        )
        semantic_support = max(
            (score for ob_id, score in candidate.obligation_scores.items() if ":semantic:" in ob_id),
            default=0.0,
        )
        for ob in core_obligations:
            support = self._obligation_support(candidate, ob)
            if ob.obligation_type == "location_anchor" and target_support < 0.45 and phrase_support < 0.45:
                continue
            if ob.obligation_type == "edit_intent" and target_support < 0.45 and phrase_support < 0.45:
                continue
            if (
                request_unit.action_demand in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1", "\u6bd4\u8f83"}
                and ob.obligation_type in {"location_anchor", "edit_intent"}
                and semantic_support < 0.35
                and phrase_support < 0.45
            ):
                continue
            if support >= 0.45 and support > current_coverage.get(ob.obligation_id, 0.0) + 0.15:
                return True
        return False

    def _precision_score(self, request_unit: RequestUnit, candidate: CandidateEvidence) -> float:
        ev = candidate.evidence
        target_score = max((score for ob_id, score in candidate.obligation_scores.items() if ob_id.endswith(":target")), default=0.0)
        phrase_score = max((score for ob_id, score in candidate.obligation_scores.items() if ":phrase" in ob_id), default=0.0)
        citation_score = max((score for ob_id, score in candidate.obligation_scores.items() if ":citation" in ob_id), default=0.0)
        edit_score = max((score for ob_id, score in candidate.obligation_scores.items() if ob_id.endswith(":edit")), default=0.0)
        semantic_score = max((score for ob_id, score in candidate.obligation_scores.items() if ":semantic:" in ob_id), default=0.0)

        score = 2.4 * target_score + 1.8 * max(phrase_score, citation_score) + 1.2 * edit_score + candidate.retrieval_score
        if ev.edit_op in {"rewrite", "add", "delete", "modified", "renamed", "moved"}:
            score += 0.45
        elif ev.edit_op == "match":
            score -= 0.20

        if request_unit.action_demand in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1", "\u6bd4\u8f83"}:
            score += 1.2 * semantic_score
            if semantic_score < 0.20 and phrase_score < 0.45 and citation_score < 0.45:
                score -= 0.60

        if request_unit.target_kind == "section":
            score += 0.90 if ev.alignment_level == "section" else -0.35
        elif request_unit.target_kind in {"language", "line"}:
            score += 0.55 if ev.alignment_level == "span" else (0.20 if ev.alignment_level == "block" else -0.20)
        elif request_unit.target_kind == "related_work":
            score += 0.45 if ev.alignment_level == "span" else 0.15

        return score

    def _marginal_gain(
        self,
        request_unit: RequestUnit,
        candidate: CandidateEvidence,
        obligations: Sequence[Obligation],
        current_coverage: Dict[str, float],
        current_selected: Sequence[CandidateEvidence],
    ) -> float:
        gain = 0.0
        for ob in obligations:
            support = self._obligation_support(candidate, ob)
            if support <= current_coverage[ob.obligation_id]:
                continue
            gain += ob.weight * (support - current_coverage[ob.obligation_id])
        ev = candidate.evidence
        if request_unit.target_kind == "section" and self._needs_more_section_evidence(request_unit, current_selected):
            if ev.alignment_level == "section" and ev.edit_op in {"renamed", "rewrite", "moved"}:
                gain += 0.35
            elif ev.alignment_level != "section" and ev.edit_op == "match":
                gain -= 0.12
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
        if obligation.obligation_type == "edit_intent":
            citation_like = max(
                (score for ob_id, score in candidate.obligation_scores.items() if ":citation" in ob_id),
                default=0.0,
            )
            if citation_like >= 0.55:
                return 0.8
        if obligation.obligation_type == "modality_expectation" and ev.modality in obligation.expected_values:
            return 0.55
        return 0.0

    def _should_stop_early(
        self,
        request_unit: RequestUnit,
        obligations: Sequence[Obligation],
        coverage: Dict[str, float],
        selected: Sequence[CandidateEvidence],
    ) -> bool:
        if self._needs_more_section_evidence(request_unit, selected):
            return False
        if request_unit.target_kind == "section":
            target_cov = max(
                (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "target_anchor"),
                default=0.0,
            )
            edit_cov = max(
                (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "edit_intent"),
                default=0.0,
            )
            phrase_cov = max(
                (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "phrase_change"),
                default=0.0,
            )
            section_edit_count = sum(
                1
                for cand in selected
                if cand.evidence.alignment_level == "section"
                and cand.evidence.edit_op in {"renamed", "rewrite", "moved"}
            )
            expected = max(1, min(3, len(request_unit.explicit_refs) or 1))
            if section_edit_count >= expected and target_cov >= 0.9 and edit_cov >= 0.75 and (phrase_cov == 0.0 or phrase_cov >= 0.75):
                return True
        if request_unit.action_demand in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1", "\u6bd4\u8f83"}:
            semantic_cov = max(
                (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "semantic_aspect"),
                default=0.0,
            )
            phrase_cov = max(
                (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "phrase_change"),
                default=0.0,
            )
            citation_cov = max(
                (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "citation_signal"),
                default=0.0,
            )
            if semantic_cov < 0.45 and phrase_cov < 0.45 and citation_cov < 0.45:
                return False
        required_obs = [ob for ob in obligations if ob.required]
        if not required_obs:
            return False
        if any(coverage.get(ob.obligation_id, 0.0) < 0.75 for ob in required_obs):
            return False
        citation_cov = max(
            (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "citation_signal"),
            default=0.0,
        )
        target_cov = max(
            (coverage.get(ob.obligation_id, 0.0) for ob in obligations if ob.obligation_type == "target_anchor"),
            default=0.0,
        )
        if citation_cov >= 0.75 and target_cov >= 0.9:
            return True
        weighted_sum = sum(ob.weight * coverage.get(ob.obligation_id, 0.0) for ob in obligations)
        total_weight = sum(ob.weight for ob in obligations)
        base_score = (weighted_sum / total_weight) if total_weight > 0 else 0.0
        return base_score >= (self.config.full_threshold - 0.03)

    def _needs_more_section_evidence(
        self,
        request_unit: RequestUnit,
        selected: Sequence[CandidateEvidence],
    ) -> bool:
        if request_unit.target_kind != "section":
            return False
        expected = min(3, len(request_unit.explicit_refs))
        if expected <= 1:
            return False
        current = sum(1 for cand in selected if cand.evidence.alignment_level == "section")
        return current < expected

    def _is_contradictory(self, ru: RequestUnit, evidences) -> bool:
        # 对新增/补充类请求，只有 delete 而无 add/rewrite，视为冲突。
        if ru.action_demand in {"补充", "澄清", "论证", "比较"}:
            has_positive = any(ev.edit_op in {"add", "rewrite", "modified"} for ev in evidences)
            has_negative = any(ev.edit_op == "delete" for ev in evidences)
            return has_negative and not has_positive
        return False
