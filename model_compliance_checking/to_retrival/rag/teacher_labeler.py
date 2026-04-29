from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..schemas import EvidenceBinding, EvidenceRetrievalHit
from ..text import normalize_text
from .evidence_vectorizer import evidence_family_key


@dataclass(frozen=True)
class EuSelectionTeacherLabel:
    request_id: str
    selected_evidence_ids: tuple[str, ...]
    support_evidence_ids: tuple[str, ...]
    covered_slots: tuple[str, ...]
    missing_ru_fields: tuple[str, ...]
    sufficient: bool
    confidence: float
    reason: str = ""
    evidence_roles: dict[str, str] = field(default_factory=dict)
    evidence_bindings: tuple[EvidenceBinding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["selected_evidence_ids"] = list(self.selected_evidence_ids)
        payload["support_evidence_ids"] = list(self.support_evidence_ids)
        payload["covered_slots"] = list(self.covered_slots)
        payload["missing_ru_fields"] = list(self.missing_ru_fields)
        payload["evidence_roles"] = dict(self.evidence_roles)
        payload["evidence_bindings"] = [binding.to_dict() for binding in self.evidence_bindings]
        return payload


@dataclass
class EuSelectionTeacherLabelerConfig:
    qwen_model: str = "qwen-plus"
    qwen_api_key_env_var: str = "RAG_DASHSCOPE_API_KEY"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_cache_path: str = "report/rag_llm_cache/qwen_eu_selector_teacher_labels.json"
    qwen_prompt_version: str = "qwen_eu_selector_teacher_v8_support_contradict_roles"
    qwen_max_candidates: int = 16
    qwen_candidate_text_chars: int = 360
    qwen_temperature: float = 0.0
    qwen_retry_attempts: int = 1
    qwen_retry_sleep_seconds: float = 1.5
    qwen_cache_save_interval: int = 12


class EuSelectionTeacherLabeler:
    def __init__(self, config: EuSelectionTeacherLabelerConfig | None = None) -> None:
        self.config = config or EuSelectionTeacherLabelerConfig()
        self._client = None
        self._cache_loaded = False
        self._cache: dict[str, dict] = {}
        self._cache_dirty = False
        self._pending_cache_writes = 0
        atexit.register(self.flush_cache)

    def label_request(
        self,
        request_id: str,
        request_unit: CoreRequestUnit,
        candidate_hits: Sequence[EvidenceRetrievalHit],
    ) -> EuSelectionTeacherLabel:
        selected = list(candidate_hits[: max(1, self.config.qwen_max_candidates)])
        if not selected:
            return EuSelectionTeacherLabel(
                request_id=request_id,
                selected_evidence_ids=(),
                support_evidence_ids=(),
                covered_slots=(),
                missing_ru_fields=("target", "location", "operation"),
                sufficient=False,
                confidence=0.0,
                reason="",
                evidence_roles={},
                evidence_bindings=(),
            )
        key = self._cache_key(request_id, request_unit, selected)
        cached = self._cache_get(key)
        if cached is None:
            payload = self._qwen_decision_resilient(request_unit, selected)
            self._cache_set(key, payload)
            self.flush_cache()
            cached = payload
        return self._label_from_cached(request_id, cached)

    def flush_cache(self) -> None:
        if not self._cache_dirty:
            return
        path = Path(self.config.qwen_cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"decisions": self._cache}, ensure_ascii=False, indent=2), encoding="utf-8")
        self._cache_dirty = False
        self._pending_cache_writes = 0

    def _qwen_decision(
        self,
        request_unit: CoreRequestUnit,
        candidate_hits: Sequence[EvidenceRetrievalHit],
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(max(1, self.config.qwen_retry_attempts)):
            try:
                response = self._client_instance().chat.completions.create(
                    model=self.config.qwen_model,
                    messages=[
                        {"role": "system", "content": _eu_selector_teacher_system_prompt()},
                        {"role": "user", "content": json.dumps(self._qwen_payload(request_unit, candidate_hits), ensure_ascii=False)},
                    ],
                    temperature=self.config.qwen_temperature,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or "{}"
                payload = json.loads(_extract_json_block(content))
                return self._normalize_payload(payload)
            except Exception as exc:
                last_exc = exc
                if _is_non_retriable_qwen_error(exc):
                    raise
                if attempt + 1 >= max(1, self.config.qwen_retry_attempts):
                    raise
                self._client = None
                time.sleep(self.config.qwen_retry_sleep_seconds)
        raise last_exc or RuntimeError("EU selector teacher request failed.")

    def _qwen_decision_resilient(
        self,
        request_unit: CoreRequestUnit,
        candidate_hits: Sequence[EvidenceRetrievalHit],
    ) -> dict[str, Any]:
        try:
            return self._qwen_decision(request_unit, candidate_hits)
        except Exception as exc:
            if _is_non_retriable_qwen_error(exc) or len(candidate_hits) <= 1:
                raise
            reduced_count = max(1, len(candidate_hits) // 2)
            print(
                f"[RAG] eu_selector_fallback candidates={len(candidate_hits)} "
                f"-> {reduced_count} due to {type(exc).__name__}"
            )
            return self._qwen_decision_resilient(request_unit, list(candidate_hits[:reduced_count]))

    def _qwen_payload(
        self,
        request_unit: CoreRequestUnit,
        candidate_hits: Sequence[EvidenceRetrievalHit],
    ) -> dict[str, Any]:
        same_family_groups = _same_family_groups(candidate_hits)
        family_ids_by_evidence_id = {
            evidence_id: tuple(group["evidence_ids"])
            for group in same_family_groups
            for evidence_id in group["evidence_ids"]
        }
        return {
            "task": "minimal sufficient EvidenceUnit set selection for RU-conditioned document revision evidence",
            "request_unit": _request_payload(request_unit),
            "candidate_evidence_units": [
                self._candidate_payload(rank, hit, family_ids_by_evidence_id.get(hit.evidence_unit.evidence_id, ()))
                for rank, hit in enumerate(candidate_hits, start=1)
            ],
            "selection_constraints": {
                "select_only_from_candidates": True,
                "location_is_hard_filter": "If the RequestUnit has an explicit location, do not select an evidence unit from a different section/path just because its content is semantically related.",
                "structural_location_policy": "Treat structural_location candidates as exact location evidence. Do not infer exact location merely from block/span/paragraph granularity.",
                "same_family_block_span_policy": "If a block and spans describe the same changed block family and are relevant, select the relevant block/span members together.",
                "body_location_policy": "For opening sentence, opening paragraph, start, end, or paragraph body requests, section-title evidence alone is insufficient.",
                "unchanged_source_policy": "If the request asks to rewrite/add at a precise location and the exact-location candidate is an unchanged/match block, select it as support evidence to judge the requested location.",
                "minimality_policy": "Select the smallest set that preserves target, aspect, location, and operation evidence.",
                "same_family_groups": same_family_groups,
            },
            "output_schema": {
                "selected_evidence_ids": ["EU-id-1", "EU-id-2"],
                "support_evidence_ids": ["EU-id-1"],
                "covered_slots": ["target", "aspect", "location", "operation"],
                "missing_ru_fields": ["target | aspect | location | operation | reason"],
                "sufficient": "boolean",
                "confidence": "number between 0 and 1",
                "evidence_bindings": [
                    {
                        "evidence_id": "EU-id-1",
                        "role": "support | contradict",
                        "covered_ru_fields": ["target", "action", "location", "reason"],
                        "relation_to_ru": "short description of how this EU relates to the RU",
                        "selection_reason": "short Chinese reason for selecting this EU",
                        "sufficiency": "strong | partial | weak",
                        "confidence": "number between 0 and 1",
                    }
                ],
                "reason": "short Chinese reason",
            },
        }

    def _candidate_payload(self, rank: int, hit: EvidenceRetrievalHit, same_family_evidence_ids: Sequence[str] = ()) -> dict[str, Any]:
        unit = hit.evidence_unit
        notes = list(hit.notes)
        return {
            "rank": rank,
            "evidence_id": unit.evidence_id,
            "same_family_evidence_ids": list(same_family_evidence_ids),
            "alignment_type": unit.alignment_type,
            "edit_type": unit.edit_type,
            "old_path": list(unit.old_path),
            "new_path": list(unit.new_path),
            "old_text": _truncate(unit.old_text, self.config.qwen_candidate_text_chars),
            "new_text": _truncate(unit.new_text, self.config.qwen_candidate_text_chars),
            "retrieval_signals": {
                "score": hit.score,
                "relation": hit.relation,
                "covered_slots": list(hit.covered_slots),
                "slot_scores": dict(hit.slot_scores),
                "channel_scores": dict(hit.channel_scores),
                "structural_location_candidate": "query_view=structural_location" in set(notes),
                "notes": notes[:24],
            },
        }

    def _normalize_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        bindings = _normalize_evidence_bindings(payload.get("evidence_bindings"))
        roles: dict[str, str] = {}
        for binding in bindings:
            roles[binding.evidence_id] = binding.role
        for item in payload.get("evidence_roles", []) if isinstance(payload, dict) else []:
            if not isinstance(item, dict):
                continue
            evidence_id = normalize_text(item.get("evidence_id"))
            role = _normalize_binding_role(item.get("role"))
            if evidence_id and role:
                roles.setdefault(evidence_id, role)
        return {
            "selected_evidence_ids": _normalize_id_list(payload.get("selected_evidence_ids")),
            "support_evidence_ids": _normalize_id_list(
                payload.get("support_evidence_ids") or payload.get("primary_evidence_ids")
            ),
            "covered_slots": _normalize_slot_list(payload.get("covered_slots")),
            "missing_ru_fields": _normalize_ru_field_list(payload.get("missing_ru_fields")),
            "sufficient": _as_bool(payload.get("sufficient")),
            "confidence": _clamp(payload.get("confidence", payload.get("score", 0.0))),
            "reason": normalize_text(payload.get("reason")),
            "evidence_roles": roles,
            "evidence_bindings": [binding.to_dict() for binding in bindings],
        }

    def _label_from_cached(self, request_id: str, payload: dict[str, Any]) -> EuSelectionTeacherLabel:
        return EuSelectionTeacherLabel(
            request_id=request_id,
            selected_evidence_ids=tuple(_normalize_id_list(payload.get("selected_evidence_ids"))),
            support_evidence_ids=tuple(
                _normalize_id_list(payload.get("support_evidence_ids") or payload.get("primary_evidence_ids"))
            ),
            covered_slots=tuple(_normalize_slot_list(payload.get("covered_slots"))),
            missing_ru_fields=tuple(_normalize_ru_field_list(payload.get("missing_ru_fields"))),
            sufficient=_as_bool(payload.get("sufficient")),
            confidence=_clamp(payload.get("confidence", 0.0)),
            reason=normalize_text(payload.get("reason")),
            evidence_roles={
                normalize_text(key): _normalize_binding_role(value)
                for key, value in dict(payload.get("evidence_roles", {}) or {}).items()
                if normalize_text(key)
            },
            evidence_bindings=tuple(_normalize_evidence_bindings(payload.get("evidence_bindings"))),
        )

    def _cache_key(
        self,
        request_id: str,
        request_unit: CoreRequestUnit,
        candidate_hits: Sequence[EvidenceRetrievalHit],
    ) -> str:
        payload = {
            "prompt_version": self.config.qwen_prompt_version,
            "model": self.config.qwen_model,
            "request_id": request_id,
            "selector_payload": self._qwen_payload(request_unit, candidate_hits),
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
        self._cache_dirty = True
        self._pending_cache_writes += 1
        if self._pending_cache_writes >= max(1, self.config.qwen_cache_save_interval):
            self.flush_cache()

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

    def _client_instance(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("The openai package is required to use EU set teacher labelling.") from exc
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


def _request_payload(request_unit: CoreRequestUnit) -> dict[str, Any]:
    return {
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
    }


def _same_family_groups(candidate_hits: Sequence[EvidenceRetrievalHit]) -> list[dict[str, Any]]:
    grouped: dict[str, list[EvidenceRetrievalHit]] = {}
    for hit in candidate_hits:
        family_key = evidence_family_key(hit.evidence_unit)
        if family_key:
            grouped.setdefault(family_key, []).append(hit)

    groups: list[dict[str, Any]] = []
    for family_key, hits in grouped.items():
        alignment_types = [
            normalize_text(hit.evidence_unit.alignment_type).lower()
            for hit in hits
            if normalize_text(hit.evidence_unit.alignment_type)
        ]
        if not {"block", "span"} <= set(alignment_types):
            continue
        groups.append(
            {
                "family_key": family_key,
                "evidence_ids": [hit.evidence_unit.evidence_id for hit in hits],
                "alignment_types": alignment_types,
                "edit_types": [normalize_text(hit.evidence_unit.edit_type).lower() for hit in hits],
            }
        )
    return groups


def _eu_selector_teacher_system_prompt() -> str:
    return "\n".join(
        [
            "You select a minimal sufficient EvidenceUnit set for a document revision request.",
            "Input contains one RequestUnit and candidate EvidenceUnits retrieved by an EU-level retrieval system.",
            "Focus on target/aspect/location/operation evidence, not final compliance judgement.",
            "Select only candidate evidence IDs. Prefer direct changed evidence first.",
            "For every selected evidence ID, explain why it was selected and how it relates to the RequestUnit.",
            "Classify selected evidence as support or contradict only. Do not use primary/context/background roles.",
            "Do not select general nearby edits, same-section edits, or background-only evidence. Every selected EvidenceUnit must be directly useful for compliance judgement.",
            "Report which RU fields each selected evidence covers: target, action, location, and/or reason.",
            "Report sufficiency as strong, partial, or weak. Do not mark weak evidence as support unless no stronger evidence exists.",
            "Location is a hard filter: if the request names a section/path/body position, reject candidates from other locations even when their content looks relevant.",
            "For precise body locations, candidates marked structural_location are location evidence; plain block/span granularity is not enough.",
            "If the exact-location candidate is unchanged but the request asks to rewrite/add there, select it as support source evidence rather than selecting a changed candidate from a wrong location.",
            "When block/span evidence from the same changed family are both directly relevant, keep both as support evidence.",
            "For body-location requests such as opening sentence/paragraph/start/end, section-title evidence alone is insufficient.",
            "Return only one JSON object.",
        ]
    )


def _normalize_slot_list(value: object) -> list[str]:
    allowed = {"target", "aspect", "location", "operation"}
    if isinstance(value, str):
        raw_items = re.split(r"[,;\s]+", value)
    elif isinstance(value, Sequence):
        raw_items = [str(item) for item in value]
    else:
        raw_items = []
    out: list[str] = []
    for item in raw_items:
        slot = normalize_text(item).lower()
        if slot in allowed and slot not in out:
            out.append(slot)
    return out


def _normalize_ru_field_list(value: object) -> list[str]:
    alias = {
        "target": "target",
        "aspect": "target",
        "action": "action",
        "operation": "action",
        "location": "location",
        "reason": "reason",
        "reasons": "reason",
    }
    if isinstance(value, str):
        raw_items = re.split(r"[,;\s]+", value)
    elif isinstance(value, Sequence):
        raw_items = [str(item) for item in value]
    else:
        raw_items = []
    out: list[str] = []
    for item in raw_items:
        field_name = alias.get(normalize_text(item).lower())
        if field_name and field_name not in out:
            out.append(field_name)
    return out


def _normalize_id_list(value: object) -> list[str]:
    if isinstance(value, str):
        raw_items = re.split(r"[,;\s]+", value)
    elif isinstance(value, Sequence):
        raw_items = [str(item) for item in value]
    else:
        raw_items = []
    out: list[str] = []
    for item in raw_items:
        text = normalize_text(item)
        if not text or text in out:
            continue
        out.append(text)
    return out


def _normalize_binding_role(value: object) -> str:
    text = normalize_text(value).lower()
    if text in {"primary", "support", "supporting", "direct", "positive", "context"}:
        return "support"
    if text in {"contradicting", "contradict", "counter", "negative"}:
        return "contradict"
    return "support"


def _normalize_sufficiency(value: object) -> str:
    text = normalize_text(value).lower()
    if text in {"strong", "sufficient", "full", "high"}:
        return "strong"
    if text in {"partial", "partially", "medium"}:
        return "partial"
    return "weak"


def _normalize_evidence_bindings(value: object) -> list[EvidenceBinding]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    out: list[EvidenceBinding] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        evidence_id = normalize_text(item.get("evidence_id"))
        if not evidence_id or evidence_id in seen:
            continue
        out.append(
            EvidenceBinding(
                evidence_id=evidence_id,
                role=_normalize_binding_role(item.get("role")),
                covered_ru_fields=_normalize_ru_field_list(item.get("covered_ru_fields")),
                relation_to_ru=normalize_text(item.get("relation_to_ru")),
                selection_reason=normalize_text(item.get("selection_reason") or item.get("reason")),
                sufficiency=_normalize_sufficiency(item.get("sufficiency")),
                confidence=_clamp(item.get("confidence", 0.0)),
            )
        )
        seen.add(evidence_id)
    return out


def _extract_json_block(text: str) -> str:
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _truncate(text: object, limit: int) -> str:
    value = normalize_text(text)
    if len(value) <= limit:
        return value
    return value[:limit] + "..."


def _clamp(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = normalize_text(value).lower()
    return text in {"true", "yes", "y", "1"}


def _is_non_retriable_qwen_error(exc: Exception) -> bool:
    text = normalize_text(str(exc)).lower()
    return any(
        marker in text
        for marker in [
            "arrearage",
            "access denied",
            "invalid api key",
            "missing api key",
            "401",
            "403",
        ]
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
