from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..schemas import EvidenceRetrievalHit
from ..text import normalize_text
from .link_verifier import CONTEXT_ONLY, IRRELEVANT, POSITIVE_CHANGE


@dataclass
class PairwiseEvidenceVerifierConfig:
    """Qwen LLM based RU-EU precision gate after high-recall retrieval."""

    min_keep_score: float = 0.26
    qwen_prompt_version: str = "qwen_pairwise_relevance_v2"
    qwen_model: str = "qwen-plus"
    qwen_api_key_env_var: str = "RAG_DASHSCOPE_API_KEY"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_cache_path: str = "report/rag_llm_cache/qwen_pairwise_decisions.json"
    qwen_max_candidates: int = 120
    qwen_batch_size: int = 12
    qwen_candidate_text_chars: int = 700
    qwen_temperature: float = 0.0
    fail_open: bool = False


class PairwiseEvidenceVerifier:
    """
    Re-score each retrieved RU-EU pair with an LLM pairwise judgement.

    This layer does not derive a new query object and does not perform
    compliance judgement. It only asks whether each candidate EvidenceUnit is a
    plausible version-change evidence for the current RequestUnit.
    """

    def __init__(self, config: PairwiseEvidenceVerifierConfig | None = None) -> None:
        self.config = config or PairwiseEvidenceVerifierConfig()
        self._client = None
        self._cache_loaded = False
        self._cache: dict[str, dict] = {}

    def verify_hits(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        candidates = [hit for hit in hits if hit.relation != IRRELEVANT and hit.score >= self.config.min_keep_score]
        try:
            llm_verified = self._verify_with_qwen(request_unit, candidates)
        except Exception as exc:
            if not self.config.fail_open:
                raise
            return [
                replace(hit, notes=sorted(set([*hit.notes, f"qwen_pairwise_failed={type(exc).__name__}"])))
                for hit in candidates
            ]
        return [hit for hit in llm_verified if hit.relation != IRRELEVANT and hit.score >= self.config.min_keep_score]

    def _verify_with_qwen(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        if not hits:
            return []

        selected = list(hits[: max(1, self.config.qwen_max_candidates)])
        selected_ids = {hit.evidence_unit.evidence_id for hit in selected}
        decisions: dict[str, dict] = {}
        batch_size = max(1, self.config.qwen_batch_size)
        for index in range(0, len(selected), batch_size):
            batch = selected[index : index + batch_size]
            decisions.update(self._qwen_decisions(request_unit, batch))

        out: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.evidence_unit.evidence_id not in selected_ids:
                out.append(
                    replace(
                        hit,
                        notes=sorted(set([*hit.notes, "qwen_pairwise_not_checked_candidate_limit"])),
                    )
                )
                continue
            decision = decisions.get(hit.evidence_unit.evidence_id)
            if decision is None:
                out.append(
                    replace(
                        hit,
                        notes=sorted(set([*hit.notes, "qwen_pairwise_missing_decision"])),
                    )
                )
                continue
            out.append(self._apply_qwen_decision(hit, decision))
        out.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        return out

    def _qwen_decisions(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> dict[str, dict]:
        cache_key = self._cache_key(request_unit, hits)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        response = self._client_instance().chat.completions.create(
            model=self.config.qwen_model,
            messages=[
                {"role": "system", "content": self._qwen_system_prompt()},
                {"role": "user", "content": json.dumps(self._qwen_payload(request_unit, hits), ensure_ascii=False)},
            ],
            temperature=self.config.qwen_temperature,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        payload = json.loads(self._extract_json_block(content))
        decisions = self._normalize_decisions(payload)
        self._cache_set(cache_key, decisions)
        return decisions

    def _apply_qwen_decision(self, hit: EvidenceRetrievalHit, decision: dict) -> EvidenceRetrievalHit:
        llm_relation = self._normalize_relation(decision.get("relation"))
        llm_score = self._clamp(decision.get("score", 0.0))
        reason = normalize_text(decision.get("reason"))[:120]
        relation_factor = {
            POSITIVE_CHANGE: 1.00,
            "counter_evidence": 0.92,
            CONTEXT_ONLY: 0.68,
            IRRELEVANT: 0.0,
        }.get(llm_relation, 0.0)
        new_score = min(1.0, (0.34 * hit.score + 0.66 * llm_score) * relation_factor)
        if llm_relation != IRRELEVANT:
            new_score = max(new_score, self.config.min_keep_score + 0.01)

        verifier_scores = dict(hit.verifier_scores)
        verifier_scores["qwen_pairwise_score"] = round(llm_score, 6)
        notes = [
            *hit.notes,
            "qwen_pairwise_verified",
            f"qwen_pairwise_relation={llm_relation}",
            f"pairwise_relation={llm_relation}",
        ]
        if reason:
            notes.append(f"qwen_reason={reason}")
        return replace(
            hit,
            score=round(new_score, 6),
            relation=llm_relation,
            verifier_scores=verifier_scores,
            notes=sorted(set(notes)),
        )

    def _qwen_payload(self, request_unit: CoreRequestUnit, hits: Sequence[EvidenceRetrievalHit]) -> dict:
        return {
            "task": "high-recall pairwise relevance judgement between one RequestUnit and candidate EvidenceUnits",
            "decision_boundary": {
                "purpose": "保留可用于后续合规判定的版本变化证据候选，而不是判断请求是否已经完全满足。",
                "keep_if": [
                    "EvidenceUnit 直接展示了对 RequestUnit 的 target/aspect/location/operation 的相关修改。",
                    "EvidenceUnit 是包含相关 span 的父级 block，或是相关 block 下的子级 span。",
                    "EvidenceUnit 提供同一修改组中的必要上下文，可帮助解释另一个直接证据。",
                    "EvidenceUnit 表明目标内容没有变化、仍然保留、或修改方向与请求相反。",
                ],
                "drop_only_if": [
                    "EvidenceUnit 与 RequestUnit 的目标、方面、位置和修改意图均无实质关系。",
                    "EvidenceUnit 只是同一章节的泛化背景，且不包含目标、方面、操作或必要上下文。",
                ],
                "uncertain_policy": "如果候选可能是父级/子级/同组证据，但无法单独证明修改完成，应标为 context_only，不要标为 irrelevant。",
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
            "candidate_evidence_units": [self._qwen_candidate_payload(hit) for hit in hits],
            "output_schema": {
                "decisions": [
                    {
                        "evidence_id": "string",
                        "relation": "positive_change | counter_evidence | context_only | irrelevant",
                        "score": "number between 0 and 1",
                        "reason": "short Chinese reason",
                    }
                ]
            },
        }

    def _qwen_candidate_payload(self, hit: EvidenceRetrievalHit) -> dict:
        unit = hit.evidence_unit
        return {
            "evidence_id": unit.evidence_id,
            "edit_type": unit.edit_type,
            "alignment_type": unit.alignment_type,
            "old_path": list(unit.old_path),
            "new_path": list(unit.new_path),
            "old_text": self._truncate(unit.old_text),
            "new_text": self._truncate(unit.new_text),
            "retrieval_signals": {
                "score": hit.score,
                "relation": hit.relation,
                "covered_slots": list(hit.covered_slots),
                "slot_scores": dict(hit.slot_scores),
                "verifier_scores": dict(hit.verifier_scores),
                "notes": list(hit.notes),
            },
        }

    @staticmethod
    def _qwen_system_prompt() -> str:
        return "\n".join(
            [
                "你是版本变化证据检索中的 RU-EU 成对判别器。",
                "输入包含一个 RequestUnit 和若干 EvidenceUnit。你只判断每个 EvidenceUnit 是否应作为该 RequestUnit 的版本变化证据候选被保留，不做最终合规判定。",
                "判别标签只能是：positive_change、counter_evidence、context_only、irrelevant。",
                "positive_change：该 EvidenceUnit 的 old_text -> new_text 变化直接回应了 RequestUnit 的修改要求，或其父级 block 明确包含直接回应请求的变化。",
                "counter_evidence：该 EvidenceUnit 表明相关内容未变化、仍保留、删除请求未完成，或与要求相反。",
                "context_only：该 EvidenceUnit 提供位置、父级/子级上下文、同组修改背景或辅助解释；它不一定能单独证明修改完成，但应保留给后续合规判定。",
                "irrelevant：只有在 EvidenceUnit 与 RequestUnit 的 target、aspect、location、operation、reason 均不构成实质证据关系时才使用。",
                "优先依据 target 和 aspect 是否被实际覆盖；其次看 location 是否一致；最后看 edit_type 是否符合 operations。",
                "不要因为语义相似或同一章节就判为 positive_change；positive_change 必须能从 old_text/new_text 中观察到与请求相关的变化。",
                "如果 target 明确但 EvidenceUnit 未覆盖该 target，通常判为 context_only 或 irrelevant；若它是父级 block、相邻同组修改或必要上下文，应判为 context_only。",
                "如果 EvidenceUnit 是更大的 block，且包含相关 span，可判为 positive_change；如果只是同章背景且不含目标/方面/同组上下文，才判为 irrelevant。",
                "如果不确定是否应保留，不要过早删除；优先判为 context_only。",
                "只输出 JSON 对象，不要输出 markdown 或解释性正文。",
            ]
        )

    def _client_instance(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("The openai package is required to use Qwen pairwise verification.") from exc

        api_key = os.getenv(self.config.qwen_api_key_env_var)
        if not api_key:
            raise RuntimeError(f"Missing API key in environment variable: {self.config.qwen_api_key_env_var}")
        self._client = OpenAI(api_key=api_key, base_url=self.config.qwen_base_url)
        return self._client

    def _cache_key(self, request_unit: CoreRequestUnit, hits: Sequence[EvidenceRetrievalHit]) -> str:
        payload = {
            "prompt_version": self.config.qwen_prompt_version,
            "model": self.config.qwen_model,
            "request": self._qwen_payload(request_unit, [])["request_unit"],
            "candidates": [
                {
                    "evidence_id": hit.evidence_unit.evidence_id,
                    "edit_type": hit.evidence_unit.edit_type,
                    "old_text": self._truncate(hit.evidence_unit.old_text),
                    "new_text": self._truncate(hit.evidence_unit.new_text),
                    "old_path": list(hit.evidence_unit.old_path),
                    "new_path": list(hit.evidence_unit.new_path),
                }
                for hit in hits
            ],
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict[str, dict] | None:
        self._load_cache()
        cached = self._cache.get(key)
        return cached if isinstance(cached, dict) else None

    def _cache_set(self, key: str, decisions: dict[str, dict]) -> None:
        self._load_cache()
        self._cache[key] = decisions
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
    def _normalize_decisions(payload: dict) -> dict[str, dict]:
        items = payload.get("decisions", []) if isinstance(payload, dict) else []
        out: dict[str, dict] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            evidence_id = normalize_text(item.get("evidence_id"))
            if not evidence_id:
                continue
            out[evidence_id] = {
                "relation": PairwiseEvidenceVerifier._normalize_relation(item.get("relation")),
                "score": PairwiseEvidenceVerifier._clamp(item.get("score", 0.0)),
                "reason": normalize_text(item.get("reason")),
            }
        return out

    @staticmethod
    def _normalize_relation(value: object) -> str:
        text = normalize_text(value).lower()
        if text in {POSITIVE_CHANGE, "positive", "change", "direct"}:
            return POSITIVE_CHANGE
        if text in {"counter_evidence", "counter", "negative"}:
            return "counter_evidence"
        if text in {CONTEXT_ONLY, "context", "contextual"}:
            return CONTEXT_ONLY
        return IRRELEVANT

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

    def _truncate(self, text: object) -> str:
        value = normalize_text(text)
        if len(value) <= self.config.qwen_candidate_text_chars:
            return value
        return value[: self.config.qwen_candidate_text_chars] + "..."
