from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_compliance_checking.to_retrival.index import evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_compliance_checking.to_retrival.schemas import RelevantEvidenceCandidate, RelevantEvidenceSet
from model_request_extract_llm.request_unit.models import CoreRequestUnit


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


def relevant_evidence_set_from_payload(payload: dict[str, Any]) -> RelevantEvidenceSet:
    return RelevantEvidenceSet(
        request_id=str(payload.get("request_id") or ""),
        request_text=str(payload.get("request_text") or ""),
        relevant_evidence=[
            relevant_evidence_candidate_from_payload(item)
            for item in payload.get("evidence_units", [])
        ],
        coverage=dict(payload.get("coverage") or {}),
        missing_slots=list(payload.get("missing_slots") or []),
        notes=list(payload.get("notes") or []),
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
