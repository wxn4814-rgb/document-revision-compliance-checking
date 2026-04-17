from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


OperationLabel = Literal["add", "rewrite", "delete", "move", "other"]


def _norm_text(value: str | None) -> str | None:
    text = (value or "").strip()
    return text or None


def _norm_list(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = (value or "").strip()
        if not text or text in seen:
            continue
        out.append(text)
        seen.add(text)
    return out


@dataclass
class RequestTarget:
    text_source: str | None = None
    target_explicit: str | None = None
    target_resolved: str | None = None
    aspect_text: str | None = None

    def normalize(self) -> "RequestTarget":
        # Keep target fields in a compact, model-friendly form for downstream validation.
        self.text_source = _norm_text(self.text_source)
        self.target_explicit = _norm_text(self.target_explicit)
        self.target_resolved = _norm_text(self.target_resolved)
        self.aspect_text = _norm_text(self.aspect_text)
        return self

    @property
    def primary_target(self) -> str:
        return self.target_resolved or self.target_explicit or ""


@dataclass
class RequestAction:
    text_source: str | None = None
    operation: OperationLabel = "other"

    def normalize(self) -> "RequestAction":
        self.text_source = _norm_text(self.text_source)
        # Collapse unexpected operation labels into the coarse operation vocabulary.
        self.operation = self.operation if self.operation in {"add", "rewrite", "delete", "move", "other"} else "other"
        return self


@dataclass
class RequestLocation:
    text_source: str | None = None
    location_explicit: list[str] = field(default_factory=list)
    location_resolved: str | None = None

    def normalize(self) -> "RequestLocation":
        # Explicit anchors are deduplicated because LLM outputs often repeat the same ref.
        self.text_source = _norm_text(self.text_source)
        self.location_explicit = _norm_list(self.location_explicit)
        self.location_resolved = _norm_text(self.location_resolved)
        return self


@dataclass
class CoreRequestUnit:
    request_text: str = ""
    target: RequestTarget = field(default_factory=RequestTarget)
    action: RequestAction = field(default_factory=RequestAction)
    location: RequestLocation = field(default_factory=RequestLocation)

    def normalize(self) -> "CoreRequestUnit":
        # This is the single normalization gate before units enter the rest of the pipeline.
        self.request_text = (self.request_text or "").strip()
        self.target.normalize()
        self.action.normalize()
        self.location.normalize()
        return self

    @property
    def primary_target(self) -> str:
        return self.target.primary_target

    @property
    def explicit_refs(self) -> list[str]:
        return list(self.location.location_explicit)

    def has_meaningful_content(self) -> bool:
        # Drop empty shells so fallback/LLM noise does not leak into later stages.
        return any(
            [
                self.request_text,
                self.target.target_explicit,
                self.target.target_resolved,
                self.target.aspect_text,
                self.action.text_source,
                self.location.text_source,
                self.location.location_explicit,
                self.location.location_resolved,
            ]
        )
