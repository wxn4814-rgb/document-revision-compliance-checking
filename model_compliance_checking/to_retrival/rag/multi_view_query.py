from __future__ import annotations

from dataclasses import dataclass

from model_request_extract_llm.request_unit.models import CoreRequestUnit

from ..schemas import EvidenceUnit
from ..text import normalize_text, unique_keep_order
from .request_utils import (
    expanded_slot_terms,
    location_descriptor_terms,
    operation_edit_terms,
    precise_location_terms,
    query_text,
    quoted_terms,
    requested_slots,
    section_title_aliases_from_index,
    scope_location_terms,
)


@dataclass(frozen=True)
class QueryView:
    name: str
    text: str
    weight: float


@dataclass(frozen=True)
class MultiViewQuery:
    request_text: str
    requested_slots: tuple[str, ...]
    slot_terms: dict[str, list[str]]
    target_terms: tuple[str, ...]
    precise_location_terms: tuple[str, ...]
    location_descriptor_terms: tuple[str, ...]
    operation_terms: tuple[str, ...]
    quoted_terms: tuple[str, ...]
    boundary_hint: str | None
    views: tuple[QueryView, ...]


def build_multi_view_query(request_unit: CoreRequestUnit, evidence_units: list[EvidenceUnit]) -> MultiViewQuery:
    terms_by_slot = expanded_slot_terms(request_unit)
    scope_terms = unique_keep_order(scope_location_terms(request_unit))
    scope_aliases = section_title_aliases_from_index(scope_terms, evidence_units)
    terms_by_slot["location"] = unique_keep_order([*(terms_by_slot.get("location") or []), *scope_aliases])

    target_terms = tuple(unique_keep_order([*(terms_by_slot.get("target") or []), *quoted_terms(request_unit)]))
    aspect_terms = unique_keep_order(terms_by_slot.get("aspect") or [])
    location_terms = unique_keep_order(terms_by_slot.get("location") or [])
    precise_terms = tuple(unique_keep_order(precise_location_terms(request_unit)))
    location_descriptors = tuple(unique_keep_order(location_descriptor_terms(request_unit)))
    operation_terms = tuple(operation_edit_terms(request_unit.action.operations))
    quoted = tuple(unique_keep_order(quoted_terms(request_unit)))

    views = _build_views(
        request_unit=request_unit,
        target_terms=list(target_terms),
        aspect_terms=aspect_terms,
        location_terms=location_terms,
        operation_terms=list(operation_terms),
        quoted=list(quoted),
    )
    return MultiViewQuery(
        request_text=request_unit.request_text,
        requested_slots=tuple(requested_slots(request_unit)),
        slot_terms=terms_by_slot,
        target_terms=target_terms,
        precise_location_terms=precise_terms,
        location_descriptor_terms=location_descriptors,
        operation_terms=operation_terms,
        quoted_terms=quoted,
        boundary_hint=_boundary_hint(request_unit),
        views=views,
    )


def _build_views(
    *,
    request_unit: CoreRequestUnit,
    target_terms: list[str],
    aspect_terms: list[str],
    location_terms: list[str],
    operation_terms: list[str],
    quoted: list[str],
) -> tuple[QueryView, ...]:
    view_specs: list[tuple[str, str, float]] = [
        ("full_request", query_text(request_unit), 1.0),
        ("request_text", request_unit.request_text, 0.94),
        ("target_aspect", " ".join(unique_keep_order([*target_terms, *aspect_terms])), 0.96),
        ("target_location", " ".join(unique_keep_order([*target_terms, *location_terms])), 0.94),
        ("operation_target", " ".join(unique_keep_order([*operation_terms, *target_terms])), 0.90),
        ("operation_location", " ".join(unique_keep_order([*operation_terms, *location_terms])), 0.88),
        ("quoted_target", " ".join(unique_keep_order([*quoted, *target_terms])), 0.92),
    ]
    out: list[QueryView] = []
    seen: set[str] = set()
    for name, text, weight in view_specs:
        clean = normalize_text(text)
        if not clean or clean in seen:
            continue
        out.append(QueryView(name=name, text=clean, weight=weight))
        seen.add(clean)
    return tuple(out)


def _boundary_hint(request_unit: CoreRequestUnit) -> str | None:
    text = normalize_text(
        " ".join(
            [
                request_unit.request_text or "",
                request_unit.location.text_source or "",
                *(request_unit.location.location_explicit or []),
                *(request_unit.location.location_resolved or []),
            ]
        )
    ).lower()
    if not text:
        return None
    if any(marker in text for marker in ["first sentence", "first paragraph", "opening", "beginning", "首句", "开头", "首段"]):
        return "start"
    if any(marker in text for marker in ["last paragraph", "ending", "at the end", "结尾", "末尾", "最后一段"]):
        return "end"
    return None

