from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .models import RequestUnit


@dataclass
class DiffQueryPlan:
    request_id: str
    target_entity: str
    target_kind: str
    action_demand: str
    target_location: str
    primary_block_index: Optional[int] = None
    block_span: Optional[tuple[int, int]] = None
    paragraph_span: Optional[tuple[int, int]] = None
    order_span: Optional[tuple[int, int]] = None
    explicit_locators: List[Dict[str, Any]] = field(default_factory=list)
    preferred_alignment_levels: List[str] = field(default_factory=list)
    candidate_modalities: List[str] = field(default_factory=list)
    candidate_diff_ops: List[str] = field(default_factory=list)
    expected_revision_type: str = ""
    expected_evidence_type: str = ""


def build_diff_query_plan(request_unit: RequestUnit) -> DiffQueryPlan:
    q = request_unit.build_diff_query()
    return DiffQueryPlan(**q)
