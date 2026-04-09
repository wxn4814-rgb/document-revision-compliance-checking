from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .schemas import ComplianceProfile, ComplianceCheckConfig

try:
    from models import RequestUnit
except Exception:  # pragma: no cover - package import fallback
    from ..models import RequestUnit  # type: ignore


class ComplianceProfileRegistry:
    """
    从 RequestUnit 的 evidence plan 出发生成 compliance profile。

    设计原则：
    1. 优先尊重上游 canonicalizer 已经生成的 evidence_bindings；
    2. 只在上游信息不足时做轻量兜底，不硬编码某一批数据；
    3. 通过 profile 控制“何时允许结构代理证据、何时必须要内容证据”。
    """

    def __init__(self, config: ComplianceCheckConfig | None = None):
        self.config = config or ComplianceCheckConfig()

    def resolve(self, request_unit: RequestUnit) -> ComplianceProfile:
        levels = list(dict.fromkeys(request_unit.preferred_alignment_levels or self._fallback_levels(request_unit)))
        modalities = list(dict.fromkeys(request_unit.candidate_modalities or self._fallback_modalities(request_unit)))
        edit_ops = list(dict.fromkeys(request_unit.candidate_diff_ops or self._fallback_edit_ops(request_unit)))

        allow_structural_proxy = self._allow_structural_proxy(request_unit)
        min_high_quality = self._min_high_quality_for_full(request_unit)
        semantic_limit = self.config.semantic_aspect_limit

        notes = [
            f"kind={request_unit.target_kind}",
            f"action={request_unit.action_demand}",
            f"verifiability={request_unit.verifiability}",
        ]
        if request_unit.expected_revision_type:
            notes.append(f"expected_revision={request_unit.expected_revision_type}")
        if request_unit.expected_evidence_type:
            notes.append(f"expected_evidence={request_unit.expected_evidence_type}")

        return ComplianceProfile(
            preferred_alignment_levels=levels,
            candidate_modalities=modalities,
            candidate_diff_ops=edit_ops,
            allow_structural_proxy=allow_structural_proxy,
            min_high_quality_evidence_for_full=min_high_quality,
            semantic_aspect_limit=semantic_limit,
            profile_notes=notes,
        )

    def _allow_structural_proxy(self, ru: RequestUnit) -> bool:
        if ru.verifiability == "low":
            return True
        if ru.target_kind in {"section", "framework", "dataset", "claim", "related_work"}:
            return True
        if ru.action_demand in {"重组", "比较", "论证"}:
            return True
        return False

    def _min_high_quality_for_full(self, ru: RequestUnit) -> int:
        if ru.verifiability == "high":
            return 1
        if ru.target_kind in {"figure", "table", "equation", "line", "language", "method", "concept"}:
            return 1
        return 2

    def _fallback_levels(self, ru: RequestUnit) -> List[str]:
        if ru.target_kind in {"figure", "table", "equation"}:
            return ["multimodal", "block", "span"]
        if ru.target_kind in {"line", "language"}:
            return ["span", "block"]
        if ru.target_kind in {"method", "concept"}:
            return ["block", "span", "section"]
        return ["section", "block", "span"]

    def _fallback_modalities(self, ru: RequestUnit) -> List[str]:
        if ru.target_kind == "figure":
            return ["image", "text"]
        if ru.target_kind == "table":
            return ["table", "text"]
        if ru.target_kind == "equation":
            return ["formula", "text"]
        return ["text"]

    def _fallback_edit_ops(self, ru: RequestUnit) -> List[str]:
        action = ru.action_demand
        if action == "重组":
            return ["move", "regroup", "split", "merge", "rewrite"]
        if action == "删除":
            return ["delete"]
        if action in {"补充", "澄清", "论证", "比较"}:
            return ["add", "rewrite", "modified"]
        if action == "校对":
            return ["rewrite", "delete", "add"]
        return ["rewrite", "add", "modified"]
