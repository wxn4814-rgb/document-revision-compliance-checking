from __future__ import annotations

from typing import List, Sequence

from .aggregator import CoverageAggregator
from .llm import BaseComplianceCalibrator, NullComplianceCalibrator
from .obligation_builder import ObligationBuilder
from .profiles import ComplianceProfileRegistry
from .retriever import EvidenceRetriever
from .schemas import ComplianceCheckConfig, ComplianceResult, CoverageResult, DiffBundle
from .evidence_index import DiffEvidenceIndex

try:
    from models import RequestUnit
except Exception:  # pragma: no cover
    from ..models import RequestUnit  # type: ignore


class ComplianceChecker:
    def __init__(
        self,
        config: ComplianceCheckConfig | None = None,
        profile_registry: ComplianceProfileRegistry | None = None,
        obligation_builder: ObligationBuilder | None = None,
        evidence_retriever: EvidenceRetriever | None = None,
        coverage_aggregator: CoverageAggregator | None = None,
        calibrator: BaseComplianceCalibrator | None = None,
    ):
        self.config = config or ComplianceCheckConfig()
        self.profile_registry = profile_registry or ComplianceProfileRegistry(self.config)
        self.obligation_builder = obligation_builder or ObligationBuilder(self.config)
        self.evidence_retriever = evidence_retriever or EvidenceRetriever()
        self.coverage_aggregator = coverage_aggregator or CoverageAggregator(self.config)
        self.calibrator = calibrator or NullComplianceCalibrator()

    def build_evidence_index(self, diff_bundle: DiffBundle | DiffEvidenceIndex) -> DiffEvidenceIndex:
        if isinstance(diff_bundle, DiffEvidenceIndex):
            return diff_bundle
        return DiffEvidenceIndex.from_diff_bundle(diff_bundle)

    def check_one(self, request_unit: RequestUnit, diff_bundle: DiffBundle | DiffEvidenceIndex) -> ComplianceResult:
        evidence_index = self.build_evidence_index(diff_bundle)
        profile = self.profile_registry.resolve(request_unit)
        obligations = self.obligation_builder.build(request_unit, profile)

        evidence_pool = evidence_index.query(
            alignment_levels=profile.preferred_alignment_levels,
            modalities=profile.candidate_modalities,
            edit_ops=None,  # 不提前卡死 edit op，保留近邻泛化
        )
        if not evidence_pool:
            evidence_pool = evidence_index.evidences

        candidates = self.evidence_retriever.retrieve(
            request_unit=request_unit,
            profile=profile,
            obligations=obligations,
            evidence_pool=evidence_pool,
            limit=self.config.max_candidate_pool,
        )
        coverage = self.coverage_aggregator.aggregate(request_unit, obligations, candidates)
        result = self._to_result(request_unit, obligations, coverage)
        return self.calibrator.calibrate(request_unit, result)

    def check_batch(
        self,
        request_units: Sequence[RequestUnit],
        diff_bundle: DiffBundle | DiffEvidenceIndex,
    ) -> List[ComplianceResult]:
        evidence_index = self.build_evidence_index(diff_bundle)
        return [self.check_one(ru, evidence_index) for ru in request_units]

    def _to_result(self, request_unit: RequestUnit, obligations, coverage: CoverageResult) -> ComplianceResult:
        verdict = self._decide_verdict(request_unit, coverage)
        rationale = self._build_rationale(request_unit, coverage, verdict)
        missing = self._missing_aspects(obligations, coverage)
        confidence = self._estimate_confidence(request_unit, coverage)

        return ComplianceResult(
            request_id=request_unit.id,
            verdict=verdict,
            score=round(coverage.global_score, 4),
            confidence=round(confidence, 4),
            matched_evidence_ids=list(coverage.selected_evidence_ids),
            matched_alignment_levels=list(coverage.selected_alignment_levels),
            matched_modalities=list(coverage.selected_modalities),
            matched_edit_ops=list(coverage.selected_edit_ops),
            rationale=rationale,
            missing_aspects=missing,
            obligation_coverage=dict(coverage.obligation_coverage),
            notes=list(coverage.notes),
        )

    def _decide_verdict(self, ru: RequestUnit, coverage: CoverageResult) -> str:
        score = coverage.global_score
        target_cov = self._lookup_obligation(coverage, f"{ru.id}:target")
        edit_cov = self._lookup_obligation(coverage, f"{ru.id}:edit")

        if ru.verifiability == "low":
            if score >= self.config.partial_threshold:
                return "not_checkable"
            return "not_checkable"

        if not coverage.selected_evidence_ids:
            return "not_satisfied"

        if score >= self.config.full_threshold and target_cov >= 0.75 and edit_cov >= 0.60:
            if coverage.structural_only and ru.target_kind not in {"section", "framework", "dataset", "claim", "related_work"}:
                return "partially_satisfied"
            return "fully_satisfied"

        if score >= self.config.partial_threshold and target_cov >= 0.45:
            return "partially_satisfied"

        return "not_satisfied"

    def _estimate_confidence(self, ru: RequestUnit, coverage: CoverageResult) -> float:
        base = 0.55 + 0.30 * coverage.global_score
        if coverage.structural_only:
            base -= 0.08
        if coverage.contradictory:
            base -= 0.10
        if ru.verifiability == "low":
            base -= 0.12
        if len(coverage.selected_evidence_ids) >= 2:
            base += 0.05
        return max(0.0, min(1.0, base))

    def _build_rationale(self, ru: RequestUnit, coverage: CoverageResult, verdict: str) -> str:
        if not coverage.selected_evidence_ids:
            return f"未找到与请求“{ru.target_entity or ru.request_text}”相匹配的修改证据，因此判定为 {verdict}。"
        level = "/".join(coverage.selected_alignment_levels) if coverage.selected_alignment_levels else "unknown"
        ops = ",".join(coverage.selected_edit_ops) if coverage.selected_edit_ops else "unknown"
        return (
            f"围绕“{ru.target_entity or ru.request_text}”检索到 {len(coverage.selected_evidence_ids)} 条 {level} 证据，"
            f"其主要 edit op 为 {ops}，义务覆盖得分为 {coverage.global_score:.3f}，因此判定为 {verdict}。"
        )

    def _missing_aspects(self, obligations, coverage: CoverageResult) -> List[str]:
        missing: List[str] = []
        for ob in obligations:
            cov = coverage.obligation_coverage.get(ob.obligation_id, 0.0)
            if ob.required and cov < 0.5:
                missing.append(ob.description)
        if not missing and coverage.global_score < self.config.full_threshold:
            for ob in obligations:
                cov = coverage.obligation_coverage.get(ob.obligation_id, 0.0)
                if cov < 0.6:
                    missing.append(ob.description)
        return missing[:5]

    def _lookup_obligation(self, coverage: CoverageResult, prefix: str) -> float:
        for key, value in coverage.obligation_coverage.items():
            if key.startswith(prefix):
                return value
        return 0.0
