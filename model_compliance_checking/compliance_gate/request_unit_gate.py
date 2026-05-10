from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from model_compliance_checking.to_retrival.index import evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_compliance_checking.to_retrival.schemas import EvidenceBinding, RelevantEvidenceCandidate, RelevantEvidenceSet
from model_compliance_checking.to_retrival.text import normalize_text
from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .request_unit_payload import (
    build_request_unit_compliance_cache_key,
    build_request_unit_compliance_payload,
    request_unit_compliance_system_prompt,
)
from .schemas import ComplianceCitation, ComplianceDecision


@dataclass
class QwenComplianceGateConfig:
    qwen_model: str = "qwen-plus"
    qwen_api_key_env_var: str = "RAG_DASHSCOPE_API_KEY"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_cache_path: str = "report/rag_llm_cache/qwen_compliance_decisions.json"
    qwen_temperature: float = 0.0
    qwen_retry_attempts: int = 2
    qwen_retry_sleep_seconds: float = 1.5
    qwen_candidate_text_chars: int = 900
    fail_open: bool = False


def relevant_evidence_candidate_from_payload(payload: dict[str, Any]) -> RelevantEvidenceCandidate:
    evidence_payload = dict(payload)
    evidence_payload.pop("rank", None)
    evidence_unit = evidence_unit_from_payload(evidence_payload)
    return RelevantEvidenceCandidate(
        evidence_unit=evidence_unit,
        score=float(payload.get("candidate_score", payload.get("score", 0.0)) or 0.0),
        covered_slots=list(payload.get("covered_slots") or []),
        missing_slots=list(payload.get("missing_slots") or []),
        slot_scores=dict(payload.get("slot_scores") or {}),
        channel_scores=dict(payload.get("channel_scores") or {}),
        notes=list(payload.get("notes") or []),
        relation=str(payload.get("relation") or "unverified"),
        verifier_scores=dict(payload.get("verifier_scores") or {}),
    )


def _normalize_string_list(value: object) -> list[str]:
    if isinstance(value, str):
        items = re.split(r"[,;\n]+", value)
    elif isinstance(value, Sequence):
        items = [str(item) for item in value]
    else:
        items = []
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = normalize_text(item)
        if not text or text in seen:
            continue
        out.append(text)
        seen.add(text)
    return out


def _normalize_binding_role(value: object) -> str:
    text = normalize_text(value).lower()
    if text in {"contradict", "contradicting", "counter", "negative"}:
        return "contradict"
    return "support"


def relevant_evidence_set_from_payload(payload: dict[str, Any]) -> RelevantEvidenceSet:
    return RelevantEvidenceSet(
        request_id=str(payload.get("request_id") or ""),
        request_text=str(payload.get("request_text") or ""),
        relevant_evidence=[
            relevant_evidence_candidate_from_payload(item)
            for item in payload.get("evidence_units", [])
        ],
        evidence_bindings=[
            _evidence_binding_from_payload(item)
            for item in payload.get("evidence_bindings", [])
            if isinstance(item, dict)
        ],
        support_evidence_ids=_normalize_string_list(
            payload.get("support_evidence_ids") or payload.get("primary_evidence_ids")
        ),
        contradict_evidence_ids=_normalize_string_list(
            payload.get("contradict_evidence_ids") or payload.get("contradicting_evidence_ids")
        ),
        missing_ru_fields=_normalize_string_list(payload.get("missing_ru_fields")),
        coverage=dict(payload.get("coverage") or {}),
        missing_slots=list(payload.get("missing_slots") or []),
        notes=list(payload.get("notes") or []),
    )


def _evidence_binding_from_payload(payload: dict[str, Any]) -> EvidenceBinding:
    return EvidenceBinding(
        evidence_id=normalize_text(payload.get("evidence_id")),
        role=normalize_text(payload.get("role")),
        covered_ru_fields=_normalize_string_list(payload.get("covered_ru_fields")),
        relation_to_ru=normalize_text(payload.get("relation_to_ru")),
        selection_reason=normalize_text(payload.get("selection_reason")),
        sufficiency=normalize_text(payload.get("sufficiency")) or "weak",
        confidence=QwenComplianceGate._clamp(payload.get("confidence", 0.0)),
    )


def load_request_units_with_ids(path: str | Path) -> list[tuple[str, CoreRequestUnit]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload.get("request_units", [])
    out: list[tuple[str, CoreRequestUnit]] = []
    for index, item in enumerate(items, start=1):
        request_id = str(item.get("request_id") or f"RU-{index}")
        out.append((request_id, request_unit_from_payload(item)))
    return out


def load_relevant_evidence_sets(path: str | Path) -> list[RelevantEvidenceSet]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload.get("request_relevant_evidence_units") or payload.get("request_unit_evidence_units") or []
    return [relevant_evidence_set_from_payload(item) for item in items]


def build_compliance_review_report(
    decisions: Sequence[ComplianceDecision],
    *,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary = {
        "total_requests": len(decisions),
        "complied": sum(1 for decision in decisions if decision.verdict == "complied"),
        "partially_complied": sum(1 for decision in decisions if decision.verdict == "partially_complied"),
        "not_complied": sum(1 for decision in decisions if decision.verdict == "not_complied"),
    }
    return {
        "source": source or {},
        "note": "Compact human-review report over compliance-gate decisions.",
        "summary": summary,
        "reviews": [decision.to_review_dict() for decision in decisions],
    }


class QwenComplianceGate:
    """
    Final compliance gate over one RequestUnit and its retrieved relevant evidence.

    Retrieval answers "which evidence is relevant".
    The compliance gate answers "does this evidence set jointly show that the
    request has been addressed".
    """

    def __init__(self, config: QwenComplianceGateConfig | None = None) -> None:
        self.config = config or QwenComplianceGateConfig()
        self._client = None
        self._cache_loaded = False
        self._cache: dict[str, dict[str, Any]] = {}

    def evaluate(
        self,
        request_unit: CoreRequestUnit,
        relevant_evidence_set: RelevantEvidenceSet,
        request_id: str | None = None,
    ) -> ComplianceDecision:
        final_request_id = request_id or relevant_evidence_set.request_id or "request_unit"
        if not relevant_evidence_set.relevant_evidence:
            return ComplianceDecision(
                request_id=final_request_id,
                request_text=request_unit.request_text,
                verdict="not_complied",
                confidence=1.0,
                missing_evidence_reason="No relevant evidence was retrieved for this request.",
                explanation="没有检索到相关证据，无法证明请求已满足。",
                notes=["empty_relevant_evidence_set"],
            )

        try:
            payload = self._qwen_decision(request_unit, relevant_evidence_set, final_request_id)
        except Exception as exc:
            if not self.config.fail_open:
                raise
            return ComplianceDecision(
                request_id=final_request_id,
                request_text=request_unit.request_text,
                verdict="not_complied",
                confidence=0.0,
                missing_evidence_reason=f"Compliance gate failed: {type(exc).__name__}",
                explanation="合规门未返回可用结果，无法证明请求已满足。",
                notes=[f"qwen_compliance_failed={type(exc).__name__}"],
            )
        return self._decision_from_payload(final_request_id, request_unit.request_text, relevant_evidence_set, payload)

    def evaluate_batch(
        self,
        items: Sequence[tuple[str, CoreRequestUnit, RelevantEvidenceSet]],
    ) -> list[ComplianceDecision]:
        out: list[ComplianceDecision] = []
        for request_id, request_unit, relevant_evidence_set in items:
            out.append(self.evaluate(request_unit, relevant_evidence_set, request_id=request_id))
        return out

    def _decision_from_payload(
        self,
        request_id: str,
        request_text: str,
        relevant_evidence_set: RelevantEvidenceSet,
        payload: dict[str, Any],
    ) -> ComplianceDecision:
        verdict = self._normalize_verdict(payload.get("verdict"))
        satisfied_points = self._normalize_string_list(payload.get("satisfied_points"))
        valid_ids = {candidate.evidence_unit.evidence_id for candidate in relevant_evidence_set.relevant_evidence}
        unit_by_id = {
            candidate.evidence_unit.evidence_id: candidate.evidence_unit
            for candidate in relevant_evidence_set.relevant_evidence
        }
        citations: list[ComplianceCitation] = []
        for item in payload.get("citations", []):
            if not isinstance(item, dict):
                continue
            evidence_id = normalize_text(item.get("evidence_id"))
            if not evidence_id or evidence_id not in valid_ids:
                continue
            role = self._normalize_citation_role(
                item.get("role"),
                verdict=verdict,
                has_satisfied_points=bool(satisfied_points),
            )
            reason = normalize_text(item.get("reason"))
            covered_points = self._normalize_string_list(item.get("covered_points"))
            unit = unit_by_id.get(evidence_id)
            citations.append(
                ComplianceCitation(
                    evidence_id=evidence_id,
                    role=role,
                    reason=reason,
                    covered_points=covered_points,
                    old_text=normalize_text(unit.old_text) if unit is not None else "",
                    new_text=normalize_text(unit.new_text) if unit is not None else "",
                )
            )

        return ComplianceDecision(
            request_id=request_id,
            request_text=request_text,
            verdict=verdict,
            confidence=self._clamp(payload.get("confidence", 0.0)),
            satisfied_points=satisfied_points,
            unsatisfied_points=self._normalize_string_list(payload.get("unsatisfied_points")),
            missing_evidence_reason=normalize_text(payload.get("missing_evidence_reason")) or None,
            explanation=normalize_text(payload.get("explanation")),
            citations=citations,
            notes=self._normalize_string_list(payload.get("notes")),
        )

    def _qwen_decision(
        self,
        request_unit: CoreRequestUnit,
        relevant_evidence_set: RelevantEvidenceSet,
        request_id: str,
    ) -> dict[str, Any]:
        cache_key = self._cache_key(request_unit, relevant_evidence_set)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        last_exc: Exception | None = None
        for attempt in range(max(1, self.config.qwen_retry_attempts)):
            try:
                response = self._client_instance().chat.completions.create(
                    model=self.config.qwen_model,
                    messages=[
                        {"role": "system", "content": request_unit_compliance_system_prompt()},
                        {
                            "role": "user",
                            "content": json.dumps(
                                build_request_unit_compliance_payload(
                                    request_id,
                                    request_unit,
                                    relevant_evidence_set,
                                    candidate_text_chars=self.config.qwen_candidate_text_chars,
                                ),
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    temperature=self.config.qwen_temperature,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or "{}"
                payload = json.loads(self._extract_json_block(content))
                normalized = self._normalize_payload(payload)
                self._cache_set(cache_key, normalized)
                return normalized
            except Exception as exc:
                last_exc = exc
                if self._is_non_retriable_qwen_error(exc):
                    raise
                if attempt + 1 >= max(1, self.config.qwen_retry_attempts):
                    raise
                time.sleep(self.config.qwen_retry_sleep_seconds)
        raise last_exc or RuntimeError("Qwen compliance gate failed.")

    def _client_instance(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("The openai package is required to use the Qwen compliance gate.") from exc

        api_key = os.getenv(self.config.qwen_api_key_env_var)
        if not api_key:
            raise RuntimeError(f"Missing API key in environment variable: {self.config.qwen_api_key_env_var}")
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.config.qwen_base_url,
            timeout=_openai_timeout_seconds("RAG_QWEN_TIMEOUT_SECONDS", default=180.0),
            max_retries=_openai_max_retries("RAG_QWEN_MAX_RETRIES", default=3),
        )
        return self._client

    def _cache_key(self, request_unit: CoreRequestUnit, relevant_evidence_set: RelevantEvidenceSet) -> str:
        return build_request_unit_compliance_cache_key(
            model=self.config.qwen_model,
            request_unit=request_unit,
            relevant_evidence_set=relevant_evidence_set,
            candidate_text_chars=self.config.qwen_candidate_text_chars,
        )

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        self._load_cache()
        cached = self._cache.get(key)
        return cached if isinstance(cached, dict) else None

    def _cache_set(self, key: str, payload: dict[str, Any]) -> None:
        self._load_cache()
        self._cache[key] = payload
        self._save_cache()

    def _load_cache(self) -> None:
        if self._cache_loaded:
            return
        self._cache_loaded = True
        path = Path(self.config.qwen_cache_path)
        if not path.exists():
            self._cache = {}
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._cache = {}
            return
        self._cache = payload.get("decisions", {}) if isinstance(payload, dict) else {}

    def _save_cache(self) -> None:
        path = Path(self.config.qwen_cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"decisions": self._cache}, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "verdict": QwenComplianceGate._normalize_verdict(payload.get("verdict")),
            "confidence": QwenComplianceGate._clamp(payload.get("confidence", 0.0)),
            "satisfied_points": QwenComplianceGate._normalize_string_list(payload.get("satisfied_points")),
            "unsatisfied_points": QwenComplianceGate._normalize_string_list(payload.get("unsatisfied_points")),
            "missing_evidence_reason": normalize_text(payload.get("missing_evidence_reason")) or None,
            "explanation": normalize_text(payload.get("explanation")),
            "citations": payload.get("citations", []) if isinstance(payload.get("citations"), list) else [],
            "notes": QwenComplianceGate._normalize_string_list(payload.get("notes")),
        }

    @staticmethod
    def _normalize_verdict(value: object) -> str:
        text = normalize_text(value).lower()
        if text in {"complied", "satisfied", "fulfilled"}:
            return "complied"
        if text in {"partially_complied", "partial", "partially_satisfied"}:
            return "partially_complied"
        if text in {"not_complied", "not_satisfied", "rejected", "failed"}:
            return "not_complied"
        return "not_complied"

    @staticmethod
    def _normalize_citation_role(
        value: object,
        *,
        verdict: str = "",
        has_satisfied_points: bool = False,
    ) -> str:
        role = _normalize_binding_role(value)
        if verdict == "complied":
            return "support"
        if verdict == "not_complied" and not has_satisfied_points:
            return "contradict"
        return role

    @staticmethod
    def _normalize_string_list(value: object) -> list[str]:
        if isinstance(value, str):
            items = re.split(r"[,;\n]+", value)
        elif isinstance(value, Sequence):
            items = [str(item) for item in value]
        else:
            items = []
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = normalize_text(item)
            if not text or text in seen:
                continue
            out.append(text)
            seen.add(text)
        return out

    @staticmethod
    def _extract_json_block(text: str) -> str:
        fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if fenced_match:
            return fenced_match.group(1)
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        return text

    @staticmethod
    def _clamp(value: object) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _is_non_retriable_qwen_error(exc: Exception) -> bool:
        text = normalize_text(str(exc)).lower()
        return any(
            marker in text
            for marker in ["arrearage", "access denied", "invalid api key", "missing api key", "401", "403"]
        )

def _openai_timeout_seconds(component_env_var: str, *, default: float) -> float:
    raw = os.getenv(component_env_var) or os.getenv("DOC_COMPARE_OPENAI_TIMEOUT_SECONDS") or str(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _openai_max_retries(component_env_var: str, *, default: int) -> int:
    raw = os.getenv(component_env_var) or os.getenv("DOC_COMPARE_OPENAI_MAX_RETRIES") or str(default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default
