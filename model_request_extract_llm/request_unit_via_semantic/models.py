from __future__ import annotations

from dataclasses import dataclass, field

from ..request_semantic.models import RequestSemanticBlock
from ..request_unit.models import CoreRequestUnit


@dataclass
class RequestUnitViaSemanticResult:
    request_semantic_block: RequestSemanticBlock = field(default_factory=RequestSemanticBlock)
    request_units: list[CoreRequestUnit] = field(default_factory=list)

    def normalize(self) -> "RequestUnitViaSemanticResult":
        self.request_semantic_block.normalize()
        normalized_units: list[CoreRequestUnit] = []
        for unit in self.request_units:
            normalized = unit.normalize()
            if normalized.has_meaningful_content():
                normalized_units.append(normalized)
        self.request_units = normalized_units
        return self
