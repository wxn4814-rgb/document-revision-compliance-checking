from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable


def _normalized_text(value: object) -> str | None:
    text = str(value or "").strip()
    return text or None


def _request_unit_payload(request_unit: object) -> dict:
    core_unit = getattr(request_unit, "request_unit", request_unit)
    payload = {
        "request_text": core_unit.request_text,
        "target": {
            "text_source": core_unit.target.text_source,
            "target_explicit": core_unit.target.target_explicit,
            "target_resolved": core_unit.target.target_resolved,
            "aspect_text": core_unit.target.aspect_text,
        },
        "action": {
            "text_source": core_unit.action.text_source,
            "suggestion_text": core_unit.action.suggestion_text,
            "operations": core_unit.action.operations,
        },
        "location": {
            "text_source": core_unit.location.text_source,
            "location_explicit": core_unit.location.location_explicit,
            "location_resolved": core_unit.location.location_resolved,
        },
        "reasons": core_unit.reasons,
    }
    comment_id = _normalized_text(getattr(request_unit, "comment_id", None))
    comment_text = _normalized_text(getattr(request_unit, "comment_text", None))
    if comment_id:
        payload["comment_id"] = comment_id
    if comment_text:
        payload["comment_text"] = comment_text
    return payload


def request_units_to_payload(request_units: Iterable[object]) -> dict:
    return {
        "request_units": [_request_unit_payload(request_unit) for request_unit in request_units]
    }


def build_result_path(result_dir: Path, *, now: datetime | None = None) -> Path:
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    candidate = result_dir / f"result-{timestamp}.txt"
    index = 2
    while candidate.exists():
        candidate = result_dir / f"result-{timestamp}-{index}.txt"
        index += 1
    return candidate


def save_result_payload(payload: dict, result_dir: Path) -> Path:
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = build_result_path(result_dir)
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return result_path
