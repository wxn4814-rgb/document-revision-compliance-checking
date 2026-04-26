from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..schemas import EvidenceRetrievalHit
from ..text import normalize_text
from .link_verifier import CONTEXT_ONLY, COUNTER_EVIDENCE, DIRECT_POSITIVE, IRRELEVANT, PARTIAL_POSITIVE


@dataclass
class PairwiseEvidenceVerifierConfig:
    """Qwen LLM based RU-EU precision gate after high-recall retrieval."""

    min_keep_score: float = 0.26
    qwen_prompt_version: str = "qwen_pairwise_relevance_v5"
    qwen_model: str = "qwen-plus"
    qwen_api_key_env_var: str = "RAG_DASHSCOPE_API_KEY"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_cache_path: str = "report/rag_llm_cache/qwen_pairwise_decisions.json"
    qwen_max_candidates: int = 30
    qwen_batch_size: int = 8
    qwen_candidate_text_chars: int = 720
    qwen_temperature: float = 0.0
    qwen_retry_attempts: int = 2
    qwen_retry_sleep_seconds: float = 1.5
    qwen_cache_save_interval: int = 16
    fail_open: bool = False


class PairwiseEvidenceVerifier:
    """
    Re-score each retrieved RU-EU pair with a Qwen pairwise judgement.

    This layer does not derive a new query object and does not perform final
    compliance judgement. It only asks whether each candidate EvidenceUnit is a
    plausible version-change evidence for the current RequestUnit.
    """

    def __init__(self, config: PairwiseEvidenceVerifierConfig | None = None) -> None:
        self.config = config or PairwiseEvidenceVerifierConfig()
        self._client = None
        self._cache_loaded = False
        self._cache: dict[str, dict] = {}
        self._cache_dirty = False
        self._pending_cache_writes = 0
        atexit.register(self.flush_cache)

    def verify_hits(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        candidates = [
            hit
            for hit in hits
            if hit.relation != IRRELEVANT and hit.score >= self.config.min_keep_score
        ]
        try:
            llm_verified = self._verify_with_qwen(request_unit, candidates)
        except Exception as exc:
            if not self.config.fail_open:
                raise
            return [
                replace(hit, notes=sorted(set([*hit.notes, f"qwen_pairwise_failed={type(exc).__name__}"])))
                for hit in candidates
            ]
        return [
            hit
            for hit in llm_verified
            if hit.relation != IRRELEVANT and hit.score >= self.config.min_keep_score
        ]

    def _verify_with_qwen(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        if not hits:
            return []

        selected = self._select_qwen_candidates(hits)
        selected_ids = {hit.evidence_unit.evidence_id for hit in selected}
        decisions: dict[str, dict] = {}
        batch_size = max(1, self.config.qwen_batch_size)
        for index in range(0, len(selected), batch_size):
            batch = selected[index : index + batch_size]
            decisions.update(self._qwen_decisions_resilient(request_unit, batch))

        out: list[EvidenceRetrievalHit] = []
        for hit in hits:
            if hit.evidence_unit.evidence_id not in selected_ids:
                continue
            decision = decisions.get(hit.evidence_unit.evidence_id)
            if decision is None:
                continue
            out.append(self._apply_qwen_decision(request_unit, hit, decision))
        out.sort(key=lambda item: (item.score, item.evidence_unit.score), reverse=True)
        return out

    def _select_qwen_candidates(self, hits: Sequence[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        """
        Select a bounded but recall-oriented candidate set for Qwen judgement.

        The selection strategy is generic:
        1. keep top-ranked retrieval hits,
        2. keep strongly grounded target/aspect/location views,
        3. expand parent-child evidence families,
        4. add semantic and operation views,
        5. fill remaining slots by rank order.
        """

        cap = max(18, self.config.qwen_max_candidates)
        selected: list[EvidenceRetrievalHit] = []
        seen: set[str] = set()

        def add(hit: EvidenceRetrievalHit) -> None:
            if len(selected) >= cap:
                return
            evidence_id = hit.evidence_unit.evidence_id
            if evidence_id in seen:
                return
            selected.append(hit)
            seen.add(evidence_id)

        for hit in hits[: max(3, cap // 4)]:
            add(hit)

        view_size = max(2, cap // 6)
        grounding_views = [
            sorted(hits, key=self._target_location_key, reverse=True),
            sorted(hits, key=self._target_aspect_key, reverse=True),
            sorted(hits, key=self._unchanged_target_key, reverse=True),
            sorted(hits, key=self._location_boundary_key, reverse=True),
        ]
        for view in grounding_views:
            for hit in view[:view_size]:
                add(hit)
                if len(selected) >= cap:
                    break
            if len(selected) >= cap:
                break

        selected_for_group = sorted(
            list(selected),
            key=lambda item: (
                max(self._slot_score(item, "target"), self._slot_score(item, "aspect")),
                max(self._slot_score(item, "operation"), self._slot_score(item, "location")),
                self._slot_score(item, "location_boundary"),
                item.score,
            ),
            reverse=True,
        )
        for hit in selected_for_group:
            if not (
                (set(hit.covered_slots) & {"target", "aspect"} and set(hit.covered_slots) & {"location", "operation"})
                or (
                    self._slot_score(hit, "location_boundary") >= 0.50
                    and self._slot_score(hit, "operation") >= 0.70
                )
            ):
                continue
            for peer in self._same_block_family_hits(hit, hits):
                add(peer)
                if len(selected) >= cap:
                    break
            if len(selected) >= cap:
                break

        for view in [
            sorted(hits, key=self._operation_key, reverse=True),
            sorted(hits, key=self._semantic_key, reverse=True),
        ]:
            for hit in view[:view_size]:
                add(hit)
                if len(selected) >= cap:
                    break
            if len(selected) >= cap:
                break

        for hit in hits:
            add(hit)
            if len(selected) >= cap:
                break
        return selected

    @classmethod
    def _same_block_family_hits(
        cls,
        anchor: EvidenceRetrievalHit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> list[EvidenceRetrievalHit]:
        anchor_blocks = cls._block_family_ids(anchor)
        if not anchor_blocks:
            return []
        peers = [
            hit
            for hit in hits
            if hit.evidence_unit.evidence_id != anchor.evidence_unit.evidence_id
            and anchor_blocks & cls._block_family_ids(hit)
        ]
        peers.sort(
            key=lambda item: (
                cls._slot_score(item, "location"),
                cls._slot_score(item, "operation"),
                cls._slot_score(item, "target"),
                item.score,
            ),
            reverse=True,
        )
        return peers[:3]

    @staticmethod
    def _block_family_ids(hit: EvidenceRetrievalHit) -> set[str]:
        out: set[str] = set()
        values = [hit.evidence_unit.old_id, hit.evidence_unit.new_id, *hit.evidence_unit.old_path, *hit.evidence_unit.new_path]
        for value in values:
            text = normalize_text(value).lower()
            for match in re.finditer(r"blk[_-]([0-9]+)", text):
                out.add(match.group(1))
        return out

    def _qwen_decisions(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> dict[str, dict]:
        cache_key = self._cache_key(request_unit, hits)
        cached_batch = self._cache_get_batch(cache_key)
        if cached_batch is not None:
            return cached_batch

        decisions: dict[str, dict] = {}
        missing_hits: list[EvidenceRetrievalHit] = []
        for hit in hits:
            cached = self._cache_get_pair(self._pair_cache_key(request_unit, hit))
            if cached is None:
                missing_hits.append(hit)
                continue
            decisions[hit.evidence_unit.evidence_id] = cached
        if not missing_hits:
            return decisions

        last_exc: Exception | None = None
        for attempt in range(max(1, self.config.qwen_retry_attempts)):
            try:
                response = self._client_instance().chat.completions.create(
                    model=self.config.qwen_model,
                    messages=[
                        {"role": "system", "content": self._qwen_system_prompt()},
                        {"role": "user", "content": json.dumps(self._qwen_payload(request_unit, missing_hits), ensure_ascii=False)},
                    ],
                    temperature=self.config.qwen_temperature,
                    response_format={"type": "json_object"},
                )
                break
            except Exception as exc:
                last_exc = exc
                if self._is_non_retriable_qwen_error(exc):
                    raise
                if attempt + 1 >= max(1, self.config.qwen_retry_attempts):
                    raise
                time.sleep(self.config.qwen_retry_sleep_seconds)
        else:
            raise last_exc or RuntimeError("Qwen pairwise request failed.")

        content = response.choices[0].message.content or "{}"
        payload = json.loads(self._extract_json_block(content))
        fetched_decisions = self._normalize_decisions(payload)
        self._cache_set_pairs(request_unit, missing_hits, fetched_decisions)
        decisions.update(fetched_decisions)
        return decisions

    def _qwen_decisions_resilient(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
    ) -> dict[str, dict]:
        try:
            return self._qwen_decisions(request_unit, hits)
        except Exception as exc:
            if self._is_non_retriable_qwen_error(exc):
                raise
            if len(hits) <= 1:
                raise
            mid = max(1, len(hits) // 2)
            decisions: dict[str, dict] = {}
            decisions.update(self._qwen_decisions_resilient(request_unit, hits[:mid]))
            decisions.update(self._qwen_decisions_resilient(request_unit, hits[mid:]))
            return decisions

    @staticmethod
    def _is_non_retriable_qwen_error(exc: Exception) -> bool:
        text = normalize_text(str(exc)).lower()
        return any(
            marker in text
            for marker in ["arrearage", "access denied", "invalid api key", "missing api key", "401", "403"]
        )

    @staticmethod
    def _slot_score(hit: EvidenceRetrievalHit, key: str) -> float:
        try:
            return max(0.0, min(1.0, float(hit.slot_scores.get(key, 0.0) or 0.0)))
        except (TypeError, ValueError):
            return 0.0

    @classmethod
    def _target_location_key(cls, hit: EvidenceRetrievalHit) -> tuple:
        target = cls._slot_score(hit, "target")
        location = cls._slot_score(hit, "location")
        return (min(target, location), target, location, hit.score)

    @classmethod
    def _target_aspect_key(cls, hit: EvidenceRetrievalHit) -> tuple:
        target = cls._slot_score(hit, "target")
        aspect = cls._slot_score(hit, "aspect")
        return (min(target, aspect), target, aspect, hit.score)

    @classmethod
    def _unchanged_target_key(cls, hit: EvidenceRetrievalHit) -> tuple:
        target = cls._slot_score(hit, "target")
        aspect = cls._slot_score(hit, "aspect")
        location = cls._slot_score(hit, "location")
        semantic = max(cls._slot_score(hit, "semantic"), cls._slot_score(hit, "semantic_recall"))
        unchanged = 1.0 if cls._is_unchanged(hit) else 0.0
        return (unchanged, max(target, aspect), location, semantic, hit.score)

    @classmethod
    def _semantic_key(cls, hit: EvidenceRetrievalHit) -> tuple:
        semantic = max(cls._slot_score(hit, "semantic"), cls._slot_score(hit, "semantic_recall"))
        grounding = max(cls._slot_score(hit, "target"), cls._slot_score(hit, "aspect"), cls._slot_score(hit, "location"))
        return (semantic, grounding, hit.score)

    @classmethod
    def _operation_key(cls, hit: EvidenceRetrievalHit) -> tuple:
        return (
            cls._slot_score(hit, "operation"),
            max(cls._slot_score(hit, "target"), cls._slot_score(hit, "aspect"), cls._slot_score(hit, "location")),
            hit.score,
        )

    @classmethod
    def _location_boundary_key(cls, hit: EvidenceRetrievalHit) -> tuple:
        return (
            cls._slot_score(hit, "location_boundary"),
            cls._slot_score(hit, "operation"),
            max(cls._slot_score(hit, "target"), cls._slot_score(hit, "aspect")),
            hit.score,
        )

    @staticmethod
    def _is_unchanged(hit: EvidenceRetrievalHit) -> bool:
        edit_type = normalize_text(hit.evidence_unit.edit_type).lower()
        old_text = normalize_text(hit.evidence_unit.old_text)
        new_text = normalize_text(hit.evidence_unit.new_text)
        return edit_type in {"match", "matched"} or (old_text and old_text == new_text)

    def _apply_qwen_decision(
        self,
        request_unit: CoreRequestUnit,
        hit: EvidenceRetrievalHit,
        decision: dict,
    ) -> EvidenceRetrievalHit:
        llm_relation = self._normalize_relation(decision.get("relation"))
        llm_score = self._clamp(decision.get("score", 0.0))
        target_match = self._as_bool(decision.get("target_match"))
        aspect_match = self._as_bool(decision.get("aspect_match"))
        location_match = self._as_bool(decision.get("location_match"))
        operation_match = self._as_bool(decision.get("operation_match"))
        observed_change = self._as_bool(decision.get("observed_change"))
        reason = normalize_text(decision.get("reason"))[:120]
        evidence_role = self._normalize_evidence_role(decision.get("evidence_role"))
        guard_notes: list[str] = []

        if self._delete_target_still_survives(request_unit, hit):
            if llm_relation in {DIRECT_POSITIVE, PARTIAL_POSITIVE}:
                llm_relation = COUNTER_EVIDENCE
                evidence_role = "counter"
                operation_match = False
                observed_change = False
                guard_notes.append("consistency_guard=delete_target_still_in_new_text")

        if self._request_is_title_scoped(request_unit) and not self._evidence_is_title_scoped(hit):
            if llm_relation in {DIRECT_POSITIVE, PARTIAL_POSITIVE}:
                llm_relation = CONTEXT_ONLY
                evidence_role = "background"
                target_match = False
                aspect_match = False
                operation_match = False
                guard_notes.append("consistency_guard=title_request_requires_title_evidence")

        if llm_relation == DIRECT_POSITIVE and not observed_change:
            llm_relation = CONTEXT_ONLY
        if llm_relation == DIRECT_POSITIVE and not any([target_match, aspect_match, location_match, operation_match]):
            llm_relation = IRRELEVANT

        relation_factor = {
            DIRECT_POSITIVE: 1.00,
            PARTIAL_POSITIVE: 0.88,
            COUNTER_EVIDENCE: 0.92,
            CONTEXT_ONLY: 0.68,
            IRRELEVANT: 0.0,
        }.get(llm_relation, 0.0)
        new_score = min(1.0, (0.34 * hit.score + 0.66 * llm_score) * relation_factor)
        if llm_relation != IRRELEVANT:
            new_score = max(new_score, self.config.min_keep_score + 0.01)

        verifier_scores = dict(hit.verifier_scores)
        verifier_scores["qwen_pairwise_score"] = round(llm_score, 6)
        verifier_scores["qwen_target_match"] = 1.0 if target_match else 0.0
        verifier_scores["qwen_aspect_match"] = 1.0 if aspect_match else 0.0
        verifier_scores["qwen_location_match"] = 1.0 if location_match else 0.0
        verifier_scores["qwen_operation_match"] = 1.0 if operation_match else 0.0
        verifier_scores["qwen_observed_change"] = 1.0 if observed_change else 0.0

        covered_slots = self._covered_slots_from_decision(hit, decision)
        if guard_notes:
            covered_slots = [
                slot
                for slot in covered_slots
                if not (
                    (slot == "operation" and not operation_match)
                    or (slot == "target" and not target_match)
                    or (slot == "aspect" and not aspect_match)
                )
            ]

        notes = [
            *hit.notes,
            *guard_notes,
            "qwen_pairwise_verified",
            f"qwen_pairwise_relation={llm_relation}",
            f"pairwise_relation={llm_relation}",
            f"qwen_evidence_role={evidence_role}",
            f"qwen_target_match={int(target_match)}",
            f"qwen_aspect_match={int(aspect_match)}",
            f"qwen_location_match={int(location_match)}",
            f"qwen_operation_match={int(operation_match)}",
            f"qwen_observed_change={int(observed_change)}",
        ]
        if reason:
            notes.append(f"qwen_reason={reason}")

        return replace(
            hit,
            score=round(new_score, 6),
            relation=llm_relation,
            covered_slots=covered_slots,
            verifier_scores=verifier_scores,
            notes=sorted(set(notes)),
        )

    def _delete_target_still_survives(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> bool:
        if "delete" not in set(request_unit.action.operations):
            return False
        old_text = normalize_text(hit.evidence_unit.old_text)
        new_text = normalize_text(hit.evidence_unit.new_text)
        if not old_text or not new_text:
            return False
        for term in self._request_target_terms(request_unit):
            if term in old_text and term in new_text:
                return True
        return False

    @staticmethod
    def _request_is_title_scoped(request_unit: CoreRequestUnit) -> bool:
        text = " ".join(
            normalize_text(value)
            for value in [
                request_unit.request_text,
                request_unit.target.text_source,
                request_unit.target.target_explicit,
                request_unit.target.target_resolved,
                request_unit.target.aspect_text,
                request_unit.location.text_source,
                *(request_unit.location.location_explicit or []),
                *(request_unit.location.location_resolved or []),
            ]
        ).lower()
        return any(marker in text for marker in ["标题", "题名", "heading", "title"])

    @staticmethod
    def _evidence_is_title_scoped(hit: EvidenceRetrievalHit) -> bool:
        return normalize_text(hit.evidence_unit.alignment_type).lower() == "section"

    @staticmethod
    def _request_target_terms(request_unit: CoreRequestUnit) -> list[str]:
        terms = [
            request_unit.target.target_explicit,
            request_unit.target.target_resolved,
            request_unit.target.text_source,
        ]
        out: list[str] = []
        seen: set[str] = set()
        for value in terms:
            text = normalize_text(value).strip(" “”\"'‘’` ")
            if len(text.replace(" ", "")) < 2 or text in seen:
                continue
            out.append(text)
            seen.add(text)
        return out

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
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.config.qwen_base_url,
            timeout=_openai_timeout_seconds("RAG_QWEN_TIMEOUT_SECONDS", default=180.0),
            max_retries=_openai_max_retries("RAG_QWEN_MAX_RETRIES", default=3),
        )
        return self._client

    def _cache_key(self, request_unit: CoreRequestUnit, hits: Sequence[EvidenceRetrievalHit]) -> str:
        payload = {
            "prompt_version": self.config.qwen_prompt_version,
            "model": self.config.qwen_model,
            "request": self._qwen_payload(request_unit, [])["request_unit"],
            "candidates": [self._cache_candidate_payload(hit) for hit in hits],
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _pair_cache_key(self, request_unit: CoreRequestUnit, hit: EvidenceRetrievalHit) -> str:
        payload = {
            "prompt_version": self.config.qwen_prompt_version,
            "model": self.config.qwen_model,
            "request": self._qwen_payload(request_unit, [])["request_unit"],
            "candidate": self._cache_candidate_payload(hit),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get_batch(self, key: str) -> dict[str, dict] | None:
        self._load_cache()
        cached = self._cache.get(key)
        if not isinstance(cached, dict):
            return None
        if self._looks_like_single_decision(cached):
            return None
        if all(isinstance(value, dict) for value in cached.values()):
            return cached
        return None

    def _cache_get_pair(self, key: str) -> dict | None:
        self._load_cache()
        cached = self._cache.get(key)
        if isinstance(cached, dict) and self._looks_like_single_decision(cached):
            return cached
        return None

    def _cache_set_pairs(
        self,
        request_unit: CoreRequestUnit,
        hits: Sequence[EvidenceRetrievalHit],
        decisions: dict[str, dict],
    ) -> None:
        self._load_cache()
        for hit in hits:
            evidence_id = hit.evidence_unit.evidence_id
            decision = decisions.get(evidence_id)
            if decision is None:
                continue
            self._cache[self._pair_cache_key(request_unit, hit)] = decision
            self._cache_dirty = True
            self._pending_cache_writes += 1
        if self._pending_cache_writes >= max(1, self.config.qwen_cache_save_interval):
            self.flush_cache()

    def flush_cache(self) -> None:
        if not self._cache_dirty:
            return
        self._save_cache()
        self._cache_dirty = False
        self._pending_cache_writes = 0

    @staticmethod
    def _looks_like_single_decision(value: dict) -> bool:
        return "relation" in value and "score" in value

    def _cache_candidate_payload(self, hit: EvidenceRetrievalHit) -> dict:
        return {
            "evidence_id": hit.evidence_unit.evidence_id,
            "edit_type": hit.evidence_unit.edit_type,
            "old_text": self._truncate(hit.evidence_unit.old_text),
            "new_text": self._truncate(hit.evidence_unit.new_text),
            "old_path": list(hit.evidence_unit.old_path),
            "new_path": list(hit.evidence_unit.new_path),
        }

    def _cache_get(self, key: str) -> dict[str, dict] | None:
        self._load_cache()
        cached = self._cache.get(key)
        return cached if isinstance(cached, dict) else None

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
                "score": PairwiseEvidenceVerifier._clamp(item.get("confidence", item.get("score", 0.0))),
                "covered_slots": PairwiseEvidenceVerifier._normalize_covered_slots(item.get("covered_slots")),
                "target_match": PairwiseEvidenceVerifier._as_bool(item.get("target_match")),
                "aspect_match": PairwiseEvidenceVerifier._as_bool(item.get("aspect_match")),
                "location_match": PairwiseEvidenceVerifier._as_bool(item.get("location_match")),
                "operation_match": PairwiseEvidenceVerifier._as_bool(item.get("operation_match")),
                "observed_change": PairwiseEvidenceVerifier._as_bool(item.get("observed_change")),
                "evidence_role": PairwiseEvidenceVerifier._normalize_evidence_role(item.get("evidence_role")),
                "reason": normalize_text(item.get("reason")),
            }
        return out

    @staticmethod
    def _normalize_relation(value: object) -> str:
        text = normalize_text(value).lower()
        if text in {DIRECT_POSITIVE, "positive_change", "positive", "change", "direct"}:
            return DIRECT_POSITIVE
        if text in {PARTIAL_POSITIVE, "partial", "partial_change", "weak_positive"}:
            return PARTIAL_POSITIVE
        if text in {COUNTER_EVIDENCE, "counter", "negative"}:
            return COUNTER_EVIDENCE
        if text in {CONTEXT_ONLY, "context", "contextual"}:
            return CONTEXT_ONLY
        return IRRELEVANT

    @staticmethod
    def _normalize_covered_slots(value: object) -> list[str]:
        allowed = {"target", "aspect", "location", "operation"}
        if isinstance(value, str):
            raw_items = re.split(r"[,，、；;\s]+", value)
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

    @staticmethod
    def _normalize_evidence_role(value: object) -> str:
        text = normalize_text(value).lower()
        allowed = {"direct", "parent_context", "child_detail", "same_group_context", "counter", "background"}
        return text if text in allowed else "background"

    @staticmethod
    def _covered_slots_from_decision(hit: EvidenceRetrievalHit, decision: dict) -> list[str]:
        slots = set(PairwiseEvidenceVerifier._normalize_covered_slots(decision.get("covered_slots")))
        mapping = {
            "target": PairwiseEvidenceVerifier._as_bool(decision.get("target_match")),
            "aspect": PairwiseEvidenceVerifier._as_bool(decision.get("aspect_match")),
            "location": PairwiseEvidenceVerifier._as_bool(decision.get("location_match")),
            "operation": PairwiseEvidenceVerifier._as_bool(decision.get("operation_match")),
        }
        for slot, matched in mapping.items():
            if matched:
                slots.add(slot)
        if not slots:
            slots.update(hit.covered_slots)
        return [slot for slot in ["target", "aspect", "location", "operation"] if slot in slots]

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
    def _as_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        text = normalize_text(value).lower()
        return text in {"true", "yes", "y", "1", "是", "匹配", "相关", "覆盖"}

    def _qwen_payload(self, request_unit: CoreRequestUnit, hits: Sequence[EvidenceRetrievalHit]) -> dict:
        """Effective v5 Qwen payload."""

        return {
            "task": "pairwise relevance judgement between one RequestUnit and candidate EvidenceUnits",
            "retrieval_boundary": {
                "goal": "Keep EvidenceUnits that may be useful for a later compliance gate. Do not decide whether the request is fully satisfied.",
                "use_structure_first": "For location matching, prefer old_path/new_path/alignment_type over section numbers or references written inside old_text/new_text.",
                "keep": [
                    "The EvidenceUnit directly shows a change related to the requested target, aspect, location, or operation.",
                    "The EvidenceUnit is a parent block containing a relevant span, or a child span under a relevant block.",
                    "The EvidenceUnit is changed context in the requested location and the change explains a requested definition, motivation, reason, example, or clarification.",
                    "The EvidenceUnit shows counter-evidence: the requested target still exists, did not change, or changed in the opposite direction.",
                ],
                "drop": [
                    "The EvidenceUnit only shares a broad section or nearby position but does not contain the requested concrete content, aspect, operation, or necessary parent/child context.",
                    "For title-scoped requests, a sibling or descendant title is relevant only if it contains the old unwanted wording, the new requested wording, or an observable same-group rewrite.",
                ],
                "uncertain_policy": "If a candidate may be parent/child/same-group context, keep it as context_only instead of dropping it.",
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
                        "relation": "direct_positive | partial_positive | counter_evidence | context_only | irrelevant",
                        "confidence": "number between 0 and 1",
                        "score": "number between 0 and 1, same meaning as confidence",
                        "covered_slots": ["target | aspect | location | operation"],
                        "target_match": "boolean",
                        "aspect_match": "boolean",
                        "location_match": "boolean",
                        "operation_match": "boolean",
                        "observed_change": "boolean",
                        "evidence_role": "direct | parent_context | child_detail | same_group_context | counter | background",
                        "reason": "short Chinese reason",
                    }
                ]
            },
        }

    @staticmethod
    def _qwen_system_prompt() -> str:
        return "\n".join(
            [
                "You are the RU-EU pairwise verifier in a document revision evidence retrieval system.",
                "Input contains one RequestUnit and multiple EvidenceUnits. Judge only whether each EvidenceUnit should be kept as retrieval evidence for the RequestUnit. Do not perform final compliance judgement.",
                "Allowed relation labels: direct_positive, partial_positive, counter_evidence, context_only, irrelevant.",
                "direct_positive: old_text -> new_text directly shows a relevant requested change.",
                "partial_positive: the EvidenceUnit covers part of the request, or is a parent block / child span of direct evidence, but alone is not sufficient.",
                "counter_evidence: the requested target remains unchanged, still exists, was not deleted, or changed opposite to the request.",
                "context_only: useful parent/child/same-group context. It may not prove compliance alone, but can support a later compliance gate.",
                "irrelevant: use only when target, aspect, location, operation, and reason have no substantive evidence relation.",
                "Prefer structural metadata old_path/new_path/alignment_type for location. Section numbers inside text may be stale text being revised and should not override paths.",
                "For requests asking to add motivation, definition, explanation, reason, example, or clarification, a newly added purpose/explanation/definition sentence can match the requested aspect even if it paraphrases the target.",
                "For title-scoped requests, do not keep a sibling or descendant heading merely because it is nearby. Keep it only if it contains the unwanted old wording, requested new wording, or an observable same-group rewrite.",
                "A larger block containing a relevant span should usually be partial_positive or context_only, not irrelevant.",
                "covered_slots must describe only actually covered slots; do not copy retrieval covered_slots blindly.",
                "Return only one JSON object. Reasons should be short Chinese strings.",
            ]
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
