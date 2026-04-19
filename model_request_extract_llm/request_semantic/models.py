from __future__ import annotations

from dataclasses import dataclass, field


def _norm_text(value: str | None) -> str | None:
    text = (value or "").strip()
    return text or None


def _norm_optional_list(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = (value or "").strip()
        if not text or text in seen:
            continue
        out.append(text)
        seen.add(text)
    return out or None


@dataclass
class RequestSemanticUnit:
    text_source: str | None = None
    actions: list[str] | None = None
    targets: list[str] | None = None
    locations: list[str] | None = None
    reasons: list[str] | None = None
    others: list[str] | None = None

    def normalize(self) -> "RequestSemanticUnit":
        self.text_source = _norm_text(self.text_source)
        self.actions = _norm_optional_list(self.actions)
        self.targets = _norm_optional_list(self.targets)
        self.locations = _norm_optional_list(self.locations)
        self.reasons = _norm_optional_list(self.reasons)
        self.others = _norm_optional_list(self.others)
        return self

    def has_meaningful_content(self) -> bool:
        return any(
            [
                self.text_source,
                self.actions,
                self.targets,
                self.locations,
                self.reasons,
                self.others,
            ]
        )


@dataclass
class RequestSemanticBlock:
    semantic_units: list[RequestSemanticUnit] = field(default_factory=list)

    def normalize(self) -> "RequestSemanticBlock":
        normalized_units: list[RequestSemanticUnit] = []
        seen: set[tuple[str | None, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = set()
        for unit in self.semantic_units:
            normalized = unit.normalize()
            if not normalized.has_meaningful_content():
                continue
            key = (
                normalized.text_source,
                tuple(normalized.actions or []),
                tuple(normalized.targets or []),
                tuple(normalized.locations or []),
                tuple(normalized.reasons or []),
                tuple(normalized.others or []),
            )
            if key in seen:
                continue
            seen.add(key)
            normalized_units.append(normalized)
        self.semantic_units = normalized_units
        return self

    def has_meaningful_content(self) -> bool:
        return any(unit.has_meaningful_content() for unit in self.semantic_units)
