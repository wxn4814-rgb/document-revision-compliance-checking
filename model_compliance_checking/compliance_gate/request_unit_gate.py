from __future__ import annotations

import hashlib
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
        role=_normalize_binding_role(payload.get("role")),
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
        "insufficient_evidence": sum(1 for decision in decisions if decision.verdict == "insufficient_evidence"),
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
                verdict="insufficient_evidence",
                confidence=1.0,
                missing_evidence_reason="No relevant evidence was retrieved for this request.",
                explanation="The evidence set is empty, so compliance cannot be established.",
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
                verdict="insufficient_evidence",
                confidence=0.0,
                missing_evidence_reason=f"Compliance gate failed: {type(exc).__name__}",
                explanation="Compliance judgement failed because the LLM gate did not return a usable decision.",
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
        valid_ids = {candidate.evidence_unit.evidence_id for candidate in relevant_evidence_set.relevant_evidence}
        citations: list[ComplianceCitation] = []
        for item in payload.get("citations", []):
            if not isinstance(item, dict):
                continue
            evidence_id = normalize_text(item.get("evidence_id"))
            if not evidence_id or evidence_id not in valid_ids:
                continue
            role = self._normalize_citation_role(item.get("role"))
            reason = normalize_text(item.get("reason"))
            covered_points = self._normalize_string_list(item.get("covered_points"))
            citations.append(
                ComplianceCitation(
                    evidence_id=evidence_id,
                    role=role,
                    reason=reason,
                    covered_points=covered_points,
                )
            )

        return ComplianceDecision(
            request_id=request_id,
            request_text=request_text,
            verdict=self._normalize_verdict(payload.get("verdict")),
            confidence=self._clamp(payload.get("confidence", 0.0)),
            satisfied_points=self._normalize_string_list(payload.get("satisfied_points")),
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
                        {"role": "system", "content": self._system_prompt()},
                        {
                            "role": "user",
                            "content": json.dumps(
                                self._payload(request_id, request_unit, relevant_evidence_set),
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

    def _payload(
        self,
        request_id: str,
        request_unit: CoreRequestUnit,
        relevant_evidence_set: RelevantEvidenceSet,
    ) -> dict[str, Any]:
        return {
            "task": "compliance_gate",
            "request_id": request_id,
            "decision_boundary": {
                "goal": "Decide whether the retrieved evidence set jointly shows that the revision addressed the request.",
                "do_not_do": [
                    "Do not perform retrieval again.",
                    "Do not rely on retrieval score alone.",
                    "Do not judge the whole paper beyond the provided evidence.",
                ],
                "verdicts": {
                    "complied": "The evidence set clearly shows that the request has been addressed.",
                    "partially_complied": "The evidence set addresses only part of the request.",
                    "not_complied": "Within a sufficiently observed target scope, the evidence shows that the request obligation is not satisfied.",
                    "insufficient_evidence": "The evidence set is too weak, indirect, or incomplete to make a reliable judgement.",
                },
                "judgement_rules": [
                    "First infer the request obligation from target, action, location, and reasons: e.g. delete/remove, add/explain, rewrite/unify, or a combination.",
                    "Then judge whether the evidence establishes satisfaction of that obligation in the correct scope.",
                    "Use evidence_bindings to understand why the precision layer selected each EvidenceUnit and which RU fields it covers.",
                    "If support evidence is weak or key RU fields are listed as missing_ru_fields, be conservative and prefer insufficient_evidence unless other evidence clearly resolves the gap.",
                    "One request may require multiple EvidenceUnits together.",
                    "Paraphrased changes can still count as compliance if the requested intent is clearly satisfied.",
                    "Do not require explicit counter-evidence in every case. If the evidence sufficiently covers the requested scope and shows the required change is absent or not adopted, choose not_complied.",
                    "If the evidence is off-target, indirect, scope-mismatched, or too incomplete to support either satisfaction or non-satisfaction, choose insufficient_evidence.",
                    "For add/explain/clarify requests, absence in a sufficiently observed target scope can justify not_complied; but weak or nearby evidence only justifies insufficient_evidence.",
                    "For delete/remove requests, persistence of the problematic content in the requested scope can justify not_complied.",
                    "For rewrite/unify/rename requests, retention of the old disallowed wording or failure to adopt the requested direction in the requested scope can justify not_complied.",
                    "Use partially_complied only when some requested points are satisfied and others are not.",
                    "Use citations to explain which evidence supports, contradicts, or only contextualizes the judgement.",
                ],
            },
            "request_unit": {
                "request_text": request_unit.request_text,
                "target": {
                    "text_source": request_unit.target.text_source,
                    "target_explicit": request_unit.target.target_explicit,
                    "target_resolved": request_unit.target.target_resolved,
                    "aspect_text": request_unit.target.aspect_text,
                },
                "action": {
                    "text_source": request_unit.action.text_source,
                    "suggestion_text": request_unit.action.suggestion_text,
                    "operations": list(request_unit.action.operations),
                },
                "location": {
                    "text_source": request_unit.location.text_source,
                    "location_explicit": list(request_unit.location.location_explicit or []),
                    "location_resolved": list(request_unit.location.location_resolved or []),
                },
                "reasons": list(request_unit.reasons or []),
            },
            "relevant_evidence_set": {
                "coverage": dict(relevant_evidence_set.coverage),
                "missing_slots": list(relevant_evidence_set.missing_slots),
                "missing_ru_fields": list(relevant_evidence_set.missing_ru_fields),
                "support_evidence_ids": list(relevant_evidence_set.support_evidence_ids),
                "contradict_evidence_ids": list(relevant_evidence_set.contradict_evidence_ids),
                "evidence_bindings": [binding.to_dict() for binding in relevant_evidence_set.evidence_bindings],
                "evidence_units": [
                    self._candidate_payload(candidate, rank)
                    for rank, candidate in enumerate(relevant_evidence_set.relevant_evidence, start=1)
                ],
            },
            "output_schema": {
                "verdict": "complied | partially_complied | not_complied | insufficient_evidence",
                "confidence": "number between 0 and 1",
                "satisfied_points": ["string"],
                "unsatisfied_points": ["string"],
                "missing_evidence_reason": "string | null",
                "explanation": "short Chinese explanation",
                "citations": [
                    {
                        "evidence_id": "string",
                        "role": "support | contradict",
                        "reason": "short Chinese reason",
                        "covered_points": ["string"],
                    }
                ],
                "notes": ["string"],
            },
        }

    def _candidate_payload(self, candidate: RelevantEvidenceCandidate, rank: int) -> dict[str, Any]:
        unit = candidate.evidence_unit
        return {
            "rank": rank,
            "evidence_id": unit.evidence_id,
            "edit_type": unit.edit_type,
            "alignment_type": unit.alignment_type,
            "old_path": list(unit.old_path),
            "new_path": list(unit.new_path),
            "covered_slots": list(candidate.covered_slots),
            "missing_slots": list(candidate.missing_slots),
            "candidate_score": candidate.score,
            "relation": candidate.relation,
            "old_text": self._truncate(unit.old_text),
            "new_text": self._truncate(unit.new_text),
        }

    @staticmethod
    def _system_prompt() -> str:
        return "\n".join(
            [
                "You are the final compliance gate in a document revision auditing system.",
                "Input contains exactly one RequestUnit and one already-retrieved relevant evidence set.",
                "Your job is not retrieval. Your job is to decide whether the evidence set jointly proves that the request has been addressed.",
                "Be conservative: only output complied when the requested change is clearly supported by the evidence set.",
                "Use partially_complied when only some requested points are supported.",
                "Use not_complied when sufficiently in-scope evidence shows the request obligation is not satisfied.",
                "Use insufficient_evidence when the evidence is too weak, off-target, or incomplete to decide reliably.",
                "Use precision-layer evidence_bindings as the explanation of why each EvidenceUnit was selected.",
                "Only support and contradict evidence roles are available; do not introduce primary/context/background roles.",
                "Do not assume not_complied requires explicit counter-evidence in every case; what matters is whether the obligation can be judged as unsatisfied within the observed scope.",
                "A request may be satisfied by multiple EvidenceUnits together; reason over the whole set, not only one unit at a time.",
                "Return one JSON object only. Explanations and citation reasons must be Chinese.",
            ]
        )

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
        payload = {
            "model": self.config.qwen_model,
            "request_text": request_unit.request_text,
            "target": {
                "text_source": request_unit.target.text_source,
                "target_explicit": request_unit.target.target_explicit,
                "target_resolved": request_unit.target.target_resolved,
                "aspect_text": request_unit.target.aspect_text,
            },
            "action": {
                "text_source": request_unit.action.text_source,
                "suggestion_text": request_unit.action.suggestion_text,
                "operations": list(request_unit.action.operations),
            },
            "location": {
                "text_source": request_unit.location.text_source,
                "location_explicit": list(request_unit.location.location_explicit or []),
                "location_resolved": list(request_unit.location.location_resolved or []),
            },
            "reasons": list(request_unit.reasons or []),
            "evidence": [
                {
                    "evidence_id": candidate.evidence_unit.evidence_id,
                    "edit_type": candidate.evidence_unit.edit_type,
                    "alignment_type": candidate.evidence_unit.alignment_type,
                    "old_text": self._truncate(candidate.evidence_unit.old_text),
                    "new_text": self._truncate(candidate.evidence_unit.new_text),
                    "old_path": list(candidate.evidence_unit.old_path),
                    "new_path": list(candidate.evidence_unit.new_path),
                }
                for candidate in relevant_evidence_set.relevant_evidence
            ],
            "evidence_bindings": [binding.to_dict() for binding in relevant_evidence_set.evidence_bindings],
            "support_evidence_ids": list(relevant_evidence_set.support_evidence_ids),
            "contradict_evidence_ids": list(relevant_evidence_set.contradict_evidence_ids),
            "missing_ru_fields": list(relevant_evidence_set.missing_ru_fields),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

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
        return "insufficient_evidence"

    @staticmethod
    def _normalize_citation_role(value: object) -> str:
        return _normalize_binding_role(value)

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

    def _truncate(self, text: object) -> str:
        value = normalize_text(text)
        if len(value) <= self.config.qwen_candidate_text_chars:
            return value
        return value[: self.config.qwen_candidate_text_chars] + "..."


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
