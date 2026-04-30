from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from model_compliance_checking.to_retrival.text import normalize_text
from model_request_extract_llm.request_unit.models import CoreRequestUnit

from .schemas import CommentComplianceDecision, ComplianceDecision, RuComplianceSummary


COMMENT_COMPLIANCE_PROMPT_VERSION = "qwen_comment_compliance_gate_v3_compact_reason"


@dataclass
class RequestUnitRecord:
    request_id: str
    comment_id: str
    comment_text: str
    request_unit: CoreRequestUnit


@dataclass
class CommentComplianceInput:
    comment_id: str
    comment_text: str
    ru_summaries: list[RuComplianceSummary]


@dataclass
class QwenCommentComplianceGateConfig:
    qwen_model: str = "qwen-plus"
    qwen_api_key_env_var: str = "RAG_DASHSCOPE_API_KEY"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_cache_path: str = "report/rag_llm_cache/qwen_comment_compliance_decisions.json"
    qwen_temperature: float = 0.0
    qwen_retry_attempts: int = 2
    qwen_retry_sleep_seconds: float = 1.5
    fail_open: bool = False


def load_request_unit_records(path: str | Path) -> list[RequestUnitRecord]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload.get("request_units", [])
    records: list[RequestUnitRecord] = []
    for index, item in enumerate(items, start=1):
        request_id = str(item.get("request_id") or f"RU-{index}")
        comment_id = normalize_text(item.get("comment_id"))
        comment_text = normalize_text(item.get("comment_text"))
        if not comment_id:
            raise ValueError(f"Missing first-class comment_id for request unit: {request_id}")
        if not comment_text:
            raise ValueError(f"Missing first-class comment_text for request unit: {request_id}")
        from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload

        records.append(
            RequestUnitRecord(
                request_id=request_id,
                comment_id=comment_id,
                comment_text=comment_text,
                request_unit=request_unit_from_payload(item),
            )
        )
    return records


def build_comment_compliance_inputs(
    records: Sequence[RequestUnitRecord],
    ru_decisions: Sequence[ComplianceDecision],
) -> list[CommentComplianceInput]:
    record_by_request_id = {record.request_id: record for record in records}
    grouped: dict[str, CommentComplianceInput] = {}
    for decision in ru_decisions:
        record = record_by_request_id.get(decision.request_id)
        if record is None:
            raise ValueError(f"Missing RequestUnit record for compliance decision: {decision.request_id}")
        comment_id = record.comment_id
        comment_text = record.comment_text
        input_item = grouped.setdefault(
            comment_id,
            CommentComplianceInput(comment_id=comment_id, comment_text=comment_text, ru_summaries=[]),
        )
        input_item.ru_summaries.append(
            RuComplianceSummary(
                request_id=decision.request_id,
                request_text=decision.request_text,
                verdict=decision.verdict,
                confidence=decision.confidence,
                satisfied_points=list(decision.satisfied_points),
                unsatisfied_points=list(decision.unsatisfied_points),
                missing_evidence_reason=decision.missing_evidence_reason,
                explanation=decision.explanation,
                key_evidence_ids=[citation.evidence_id for citation in decision.citations],
            )
        )
    return list(grouped.values())


def build_comment_compliance_review_report(
    decisions: Sequence[CommentComplianceDecision],
    *,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary = {
        "total_comments": len(decisions),
        "complied": sum(1 for decision in decisions if decision.verdict == "complied"),
        "partially_complied": sum(1 for decision in decisions if decision.verdict == "partially_complied"),
        "not_complied": sum(1 for decision in decisions if decision.verdict == "not_complied"),
    }
    return {
        "source": source or {},
        "note": "Compact human-review report over comment-level compliance decisions.",
        "summary": summary,
        "reviews": [decision.to_review_dict() for decision in decisions],
    }


class QwenCommentComplianceGate:
    def __init__(self, config: QwenCommentComplianceGateConfig | None = None) -> None:
        self.config = config or QwenCommentComplianceGateConfig()
        self._client = None
        self._cache_loaded = False
        self._cache: dict[str, dict[str, Any]] = {}

    def evaluate(self, item: CommentComplianceInput) -> CommentComplianceDecision:
        if not item.ru_summaries:
            return CommentComplianceDecision(
                comment_id=item.comment_id,
                comment_text=item.comment_text,
                verdict="not_complied",
                confidence=1.0,
                explanation="没有可用于聚合判定的 RU 级合规结果。",
                notes=["empty_ru_decisions"],
            )

        try:
            payload = self._qwen_decision(item)
        except Exception as exc:
            if not self.config.fail_open:
                raise
            return CommentComplianceDecision(
                comment_id=item.comment_id,
                comment_text=item.comment_text,
                verdict="not_complied",
                confidence=0.0,
                explanation="评论级合规门未返回可用结果，无法证明评论已满足。",
                notes=[f"qwen_comment_compliance_failed={type(exc).__name__}"],
            )
        return self._decision_from_payload(item, payload)

    def evaluate_batch(self, items: Sequence[CommentComplianceInput]) -> list[CommentComplianceDecision]:
        return [self.evaluate(item) for item in items]

    def _decision_from_payload(
        self,
        item: CommentComplianceInput,
        payload: dict[str, Any],
    ) -> CommentComplianceDecision:
        valid_ru_ids = {summary.request_id for summary in item.ru_summaries}
        ru_text_by_id = {summary.request_id: summary.request_text for summary in item.ru_summaries}
        valid_evidence_ids = {
            evidence_id
            for summary in item.ru_summaries
            for evidence_id in summary.key_evidence_ids
        }
        satisfied_ru_ids = self._normalize_id_list(payload.get("satisfied_ru_ids"), valid_ru_ids)
        partially_complied_ru_ids = self._normalize_id_list(payload.get("partially_complied_ru_ids"), valid_ru_ids)
        not_complied_ru_ids = self._normalize_id_list(payload.get("not_complied_ru_ids"), valid_ru_ids)
        blocking_ru_ids = self._normalize_id_list(payload.get("blocking_ru_ids"), valid_ru_ids)
        return CommentComplianceDecision(
            comment_id=item.comment_id,
            comment_text=item.comment_text,
            verdict=self._normalize_verdict(payload.get("verdict")),
            confidence=self._clamp(payload.get("confidence", 0.0)),
            satisfied_ru_ids=satisfied_ru_ids,
            partially_complied_ru_ids=partially_complied_ru_ids,
            not_complied_ru_ids=not_complied_ru_ids,
            blocking_ru_ids=blocking_ru_ids,
            satisfied_ru_texts=[ru_text_by_id[request_id] for request_id in satisfied_ru_ids],
            partially_complied_ru_texts=[ru_text_by_id[request_id] for request_id in partially_complied_ru_ids],
            not_complied_ru_texts=[ru_text_by_id[request_id] for request_id in not_complied_ru_ids],
            blocking_ru_texts=[ru_text_by_id[request_id] for request_id in blocking_ru_ids],
            key_evidence_ids=self._normalize_id_list(payload.get("key_evidence_ids"), valid_evidence_ids),
            explanation=normalize_text(payload.get("explanation")),
            notes=self._normalize_string_list(payload.get("notes")),
        )

    def _qwen_decision(self, item: CommentComplianceInput) -> dict[str, Any]:
        cache_key = self._cache_key(item)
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
                        {"role": "user", "content": json.dumps(self._payload(item), ensure_ascii=False)},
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
        raise last_exc or RuntimeError("Qwen comment compliance gate failed.")

    def _payload(self, item: CommentComplianceInput) -> dict[str, Any]:
        return {
            "task": "comment_level_compliance_gate",
            "prompt_version": COMMENT_COMPLIANCE_PROMPT_VERSION,
            "comment_id": item.comment_id,
            "comment_text": item.comment_text,
            "decision_boundary": {
                "goal": "Decide whether the whole RequestComment has been addressed, based on RU-level compliance decisions.",
                "do_not_do": [
                    "Do not perform retrieval.",
                    "Do not re-judge RU-level evidence from scratch.",
                    "Use the provided RU-level decisions as the main input for comment-level aggregation.",
                ],
                "judgement_rules": [
                    "The RequestComment is the final judgement unit; RequestUnits are its atomic requested points.",
                    "First check whether all RU requested points are satisfied, then whether only part of them is satisfied, then whether the comment should be judged as not_complied.",
                    "Default to not_complied when the comment cannot be judged as complied or partially_complied and at least one RU is clearly unsatisfied.",
                    "If one RU is satisfied but another RU remains unsatisfied, the final comment verdict is usually partially_complied, not complied.",
                    "A blocking RU is an unsatisfied RU that prevents the whole comment from being judged as complied.",
                    "Use key_evidence_ids to point to the most important evidence ids already surfaced by RU-level decisions.",
                ],
            },
            "ru_decisions": [
                {
                    "request_id": summary.request_id,
                    "request_text": summary.request_text,
                    "verdict": summary.verdict,
                    "confidence": summary.confidence,
                    "satisfied_points": list(summary.satisfied_points),
                    "unsatisfied_points": list(summary.unsatisfied_points),
                    "missing_evidence_reason": summary.missing_evidence_reason,
                    "explanation": summary.explanation,
                    "key_evidence_ids": list(summary.key_evidence_ids),
                }
                for summary in item.ru_summaries
            ],
            "output_schema": {
                "verdict": "complied | partially_complied | not_complied",
                "confidence": "number between 0 and 1",
                "satisfied_ru_ids": ["string"],
                "partially_complied_ru_ids": ["string"],
                "not_complied_ru_ids": ["string"],
                "blocking_ru_ids": ["string"],
                "key_evidence_ids": ["string"],
                "explanation": "one short Chinese sentence, max 80 Chinese characters; only explain why the final comment verdict holds",
                "notes": ["string"],
            },
        }

    @staticmethod
    def _system_prompt() -> str:
        return "\n".join(
            [
                "You are the final comment-level compliance gate in a document revision auditing system.",
                "Input contains one original RequestComment and multiple RU-level compliance decisions derived from it.",
                "Your job is to aggregate RU-level decisions into one final comment-level decision.",
                "Do not redo retrieval and do not ignore the RU-level decisions.",
                "Prefer complied when all RU requested points are satisfied.",
                "Prefer partially_complied when some RU requested points are satisfied but not all.",
                "Prefer not_complied when the comment cannot be judged as complied or partially_complied and at least one RU is clearly unsatisfied.",
                "Return one JSON object only. Explanations and notes must be Chinese.",
                "Keep explanation concise: one sentence only, no long analysis, only say why the final comment is satisfied or unsatisfied.",
            ]
        )

    def _client_instance(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("The openai package is required to use the Qwen comment compliance gate.") from exc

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

    def _cache_key(self, item: CommentComplianceInput) -> str:
        raw = json.dumps(
            {
                "model": self.config.qwen_model,
                "prompt_version": COMMENT_COMPLIANCE_PROMPT_VERSION,
                "comment_id": item.comment_id,
                "comment_text": item.comment_text,
                "ru_decisions": [summary.to_dict() for summary in item.ru_summaries],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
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
            "verdict": QwenCommentComplianceGate._normalize_verdict(payload.get("verdict")),
            "confidence": QwenCommentComplianceGate._clamp(payload.get("confidence", 0.0)),
            "satisfied_ru_ids": payload.get("satisfied_ru_ids", []),
            "partially_complied_ru_ids": payload.get("partially_complied_ru_ids", []),
            "not_complied_ru_ids": payload.get("not_complied_ru_ids", []),
            "blocking_ru_ids": payload.get("blocking_ru_ids", []),
            "key_evidence_ids": payload.get("key_evidence_ids", []),
            "explanation": normalize_text(payload.get("explanation")),
            "notes": QwenCommentComplianceGate._normalize_string_list(payload.get("notes")),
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
    def _normalize_id_list(value: object, valid_ids: set[str]) -> list[str]:
        items = QwenCommentComplianceGate._normalize_string_list(value)
        return [item for item in items if item in valid_ids]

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
