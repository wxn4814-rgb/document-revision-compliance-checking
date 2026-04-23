from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable


def request_units_to_payload(request_units: Iterable[object]) -> dict:
    return {
        "request_units": [
            {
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
                    "operations": request_unit.action.operations,
                },
                "location": {
                    "text_source": request_unit.location.text_source,
                    "location_explicit": request_unit.location.location_explicit,
                    "location_resolved": request_unit.location.location_resolved,
                },
                "reasons": request_unit.reasons,
            }
            for request_unit in request_units
        ]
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
