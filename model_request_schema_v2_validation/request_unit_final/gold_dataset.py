from __future__ import annotations

import json
from dataclasses import dataclass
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
    is_primary_request: bool = True


def load_gold_request_units(path: str | Path | None = None) -> List[GoldRequestUnit]:
    if path is None:
        path = Path(__file__).resolve().parent.parent / 'datasets' / 'gold_request_units_v1.json'
    else:
        path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    return [GoldRequestUnit(**item) for item in data]
