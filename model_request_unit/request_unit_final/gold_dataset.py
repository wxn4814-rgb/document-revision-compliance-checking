from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class GoldRequestUnit:
    gold_id: str
    action_demand: str
    target_entity: str
    target_kind: str
    request_text: str
    source_text: str
    target_location: str = "弱定位"
    explicit_refs: List[str] = field(default_factory=list)
    topic_refs: List[str] = field(default_factory=list)
    preferred_alignment_levels: List[str] = field(default_factory=list)
    candidate_modalities: List[str] = field(default_factory=list)
    candidate_diff_ops: List[str] = field(default_factory=list)
    expected_revision_type: str = ""
    expected_evidence_type: str = ""
    is_primary_request: bool = True
    notes: str = ""


def load_gold_request_units(path: str | Path | None = None) -> List[GoldRequestUnit]:
    if path is None:
        path = Path(__file__).resolve().parent.parent / 'datasets' / 'gold_request_units_v2.json'
    else:
        path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    return [GoldRequestUnit(**item) for item in data]
