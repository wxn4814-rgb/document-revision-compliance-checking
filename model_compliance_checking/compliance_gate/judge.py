from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from model_compliance_checking.to_retrival.schemas import RelevantEvidenceCandidate, RelevantEvidenceSet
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
                    "not_complied": "The evidence set shows the request was not addressed or was contradicted.",
                    "insufficient_evidence": "The evidence set is too weak, indirect, or incomplete to make a reliable judgement.",
                },
                "judgement_rules": [
                    "One request may require multiple EvidenceUnits together.",
                    "Paraphrased changes can still count as compliance if the requested intent is clearly satisfied.",
                    "If the evidence only shows related context but not the requested change, choose insufficient_evidence or partially_complied, not complied.",
                    "If evidence shows the old problematic content still exists, or the requested direction was not followed, choose not_complied.",
                    "Use citations to explain which evidence supports or contradicts the judgement.",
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
                        "role": "supporting | contradicting | context",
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
                "Use not_complied when the evidence shows the request was not followed or the old problematic content still persists.",
                "Use insufficient_evidence when the evidence is too weak or indirect to decide reliably.",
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
        self._client = OpenAI(api_key=api_key, base_url=self.config.qwen_base_url)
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
        text = normalize_text(value).lower()
        if text in {"supporting", "support", "positive"}:
            return "supporting"
        if text in {"contradicting", "contradict", "counter", "negative"}:
            return "contradicting"
        return "context"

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
