from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .verification_plan import (
    VerificationPlanBuilder,
    core_request_unit_from_payload,
)

from .index import EvidenceIndex
from .normalizer import coerce_revision_bundle
from .schemas import EvidenceRecord


def evidence_from_dict(payload: dict[str, Any]) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=payload["evidence_id"],
        alignment_type=payload.get("alignment_type") or payload.get("alignment_level", ""),
        modality_type=payload.get("modality_type") or payload.get("modality", ""),
        edit_type=payload.get("edit_type") or payload.get("edit_op", ""),
        score=float(payload.get("score", 0.0) or 0.0),
        confidence=float(payload.get("confidence", 1.0) or 1.0),
        strength=payload.get("strength", "weak"),
        old_id=payload.get("old_id"),
        new_id=payload.get("new_id"),
        old_text=payload.get("old_text", ""),
        new_text=payload.get("new_text", ""),
        old_path=list(payload.get("old_path") or payload.get("heading_path_old", []) or []),
        new_path=list(payload.get("new_path") or payload.get("heading_path_new", []) or []),
        explicit_refs=list(payload.get("explicit_refs", []) or []),
        keywords=list(payload.get("keywords", []) or []),
        notes=list(payload.get("notes", []) or []),
        raw_details=dict(payload.get("raw_details", {}) or {}),
    )


def load_evidence_index(path: Path) -> EvidenceIndex:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "evidences" in payload:
        return EvidenceIndex([evidence_from_dict(item) for item in payload["evidences"]])
    return EvidenceIndex.from_revision_bundle(coerce_revision_bundle(payload))


def load_verification_plans(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "verification_plans" in payload:
        return payload["verification_plans"]
    request_units = [core_request_unit_from_payload(item) for item in payload.get("request_units", [])]
    return VerificationPlanBuilder().build_batch(request_units)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
