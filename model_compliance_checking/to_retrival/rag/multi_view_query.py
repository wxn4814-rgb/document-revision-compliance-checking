from __future__ import annotations

import re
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
class AnchorProfile:
    target_score: float
    location_score: float
    target_strength: str
    location_strength: str
    retrieval_mode: str
    target_explicit: bool
    location_explicit: bool
    reasons: tuple[str, ...]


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
    anchor_profile: AnchorProfile
    views: tuple[QueryView, ...]


def build_multi_view_query(
    request_unit: CoreRequestUnit,
    evidence_units: list[EvidenceUnit],
    *,
    include_evidence_need_views: bool = True,
) -> MultiViewQuery:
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
    anchor_profile = _anchor_profile(
        request_unit=request_unit,
        target_terms=list(target_terms),
        location_terms=location_terms,
        precise_location_terms=list(precise_terms),
        location_descriptor_terms=list(location_descriptors),
        quoted=list(quoted),
    )

    views = _build_views(
        request_unit=request_unit,
        target_terms=list(target_terms),
        aspect_terms=aspect_terms,
        location_terms=location_terms,
        operation_terms=list(operation_terms),
        quoted=list(quoted),
        include_evidence_need_views=include_evidence_need_views,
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
        anchor_profile=anchor_profile,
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
    include_evidence_need_views: bool,
) -> tuple[QueryView, ...]:
    base_terms = unique_keep_order(
        [
            request_unit.request_text,
            *target_terms,
            *aspect_terms,
            *location_terms,
            request_unit.action.suggestion_text,
            request_unit.action.text_source,
            *(request_unit.reasons or []),
        ]
    )
    view_specs: list[tuple[str, str, float]] = [
        ("full_request", query_text(request_unit), 1.0),
        ("request_text", request_unit.request_text, 0.94),
        ("target_aspect", " ".join(unique_keep_order([*target_terms, *aspect_terms])), 0.96),
        ("target_location", " ".join(unique_keep_order([*target_terms, *location_terms])), 0.94),
        ("operation_target", " ".join(unique_keep_order([*operation_terms, *target_terms])), 0.90),
        ("operation_location", " ".join(unique_keep_order([*operation_terms, *location_terms])), 0.88),
        ("quoted_target", " ".join(unique_keep_order([*quoted, *target_terms])), 0.92),
    ]
    if include_evidence_need_views:
        view_specs.extend(
            [
                (
                    "evidence_need",
                    " ".join(
                        unique_keep_order(
                            [
                                "\u68c0\u7d22\u4e0e\u4fee\u6539\u8981\u6c42\u76f8\u5173\u7684\u8bc1\u636e",
                                "\u8bc1\u636e\u9700\u8981\u8bf4\u660e\u4fee\u6539\u524d\u540e\u6587\u672c\u53d8\u5316\u6216\u4fee\u8ba2\u540e\u72b6\u6001",
                                "retrieve evidence need old-to-new revision post-revision state",
                                *base_terms,
                            ]
                        )
                    ),
                    1.02,
                ),
                (
                    "satisfied_evidence_need",
                    " ".join(
                        unique_keep_order(
                            [
                                "\u5bfb\u627e\u53ef\u80fd\u8868\u660e\u8981\u6c42\u5df2\u6ee1\u8db3\u7684\u4fee\u6539\u8bc1\u636e",
                                "\u5df2\u4fee\u6539 \u5df2\u8865\u5145 \u5df2\u5220\u9664 \u5df2\u6539\u5199 \u53ef\u590d\u73b0 \u89c4\u8303 \u4e00\u81f4",
                                "satisfied compliant revision evidence added deleted rewritten clarified standardized",
                                *base_terms,
                            ]
                        )
                    ),
                    0.98,
                ),
                (
                    "unsatisfied_state_need",
                    " ".join(
                        unique_keep_order(
                            [
                                "\u5bfb\u627e\u53ef\u80fd\u8868\u660e\u95ee\u9898\u4ecd\u5b58\u5728\u6216\u672a\u5145\u5206\u4fee\u6539\u7684\u8bc1\u636e",
                                "\u4fee\u8ba2\u540e\u4ecd\u7136\u5b58\u5728 \u672a\u4fee\u6539 \u672a\u8865\u5145 \u4e0d\u5145\u5206 \u4e0d\u6e05\u695a \u4e0d\u4e00\u81f4",
                                "unsatisfied noncompliant remaining issue unchanged missing unclear inconsistent",
                                *base_terms,
                            ]
                        )
                    ),
                    0.98,
                ),
            ]
        )
    out: list[QueryView] = []
    seen: set[str] = set()
    for name, text, weight in view_specs:
        clean = normalize_text(text)
        if not clean or clean in seen:
            continue
        out.append(QueryView(name=name, text=clean, weight=weight))
        seen.add(clean)
    return tuple(out)


def _anchor_profile(
    *,
    request_unit: CoreRequestUnit,
    target_terms: list[str],
    location_terms: list[str],
    precise_location_terms: list[str],
    location_descriptor_terms: list[str],
    quoted: list[str],
) -> AnchorProfile:
    target_score, target_reasons = _target_anchor_score(request_unit, target_terms, quoted)
    location_score, location_reasons = _location_anchor_score(
        request_unit,
        location_terms,
        precise_location_terms,
        location_descriptor_terms,
    )
    target_strength = _strength_label(target_score)
    location_strength = _strength_label(location_score)
    if target_strength == "weak" and location_strength == "weak":
        mode = "broad_semantic"
    elif target_strength == "strong" or location_strength == "strong":
        mode = "anchored"
    else:
        mode = "balanced_semantic"
    return AnchorProfile(
        target_score=round(target_score, 6),
        location_score=round(location_score, 6),
        target_strength=target_strength,
        location_strength=location_strength,
        retrieval_mode=mode,
        target_explicit=target_score >= 0.45,
        location_explicit=location_score >= 0.45,
        reasons=tuple(unique_keep_order([*target_reasons, *location_reasons])),
    )


def _target_anchor_score(
    request_unit: CoreRequestUnit,
    target_terms: list[str],
    quoted: list[str],
) -> tuple[float, list[str]]:
    scores: list[float] = []
    reasons: list[str] = []
    for term in unique_keep_order([*target_terms, request_unit.target.target_explicit, request_unit.target.target_resolved]):
        score = _term_anchor_score(term)
        if score <= 0.0:
            continue
        scores.append(score)
        reasons.append(f"target_term={_anchor_reason_term(term)}:{round(score, 3)}")
    for term in quoted:
        score = max(0.78, _term_anchor_score(term))
        scores.append(score)
        reasons.append(f"quoted_target={_anchor_reason_term(term)}:{round(score, 3)}")
    return (max(scores) if scores else 0.0), reasons


def _location_anchor_score(
    request_unit: CoreRequestUnit,
    location_terms: list[str],
    precise_location_terms: list[str],
    location_descriptor_terms: list[str],
) -> tuple[float, list[str]]:
    scores: list[float] = []
    reasons: list[str] = []
    if precise_location_terms:
        scores.append(0.92)
        reasons.append("precise_location_term:0.92")
    if location_descriptor_terms and location_terms:
        scores.append(0.72)
        reasons.append("location_descriptor_with_anchor:0.72")
    for term in unique_keep_order(
        [
            *location_terms,
            request_unit.location.text_source,
            *(request_unit.location.location_explicit or []),
            *(request_unit.location.location_resolved or []),
        ]
    ):
        score = _term_anchor_score(term, location=True)
        if score <= 0.0:
            continue
        scores.append(score)
        reasons.append(f"location_term={_anchor_reason_term(term)}:{round(score, 3)}")
    return (max(scores) if scores else 0.0), reasons


def _strength_label(score: float) -> str:
    if score >= 0.75:
        return "strong"
    if score >= 0.45:
        return "medium"
    return "weak"


def _term_anchor_score(term: object, *, location: bool = False) -> float:
    text = normalize_text(term)
    compact = text.replace(" ", "")
    lowered = compact.lower()
    if not compact or _is_low_information_anchor(lowered):
        return 0.0
    if _has_precise_marker(text):
        return 0.92 if location else 0.86
    if _has_symbolic_marker(text):
        return 0.84
    if re.search(r"[A-Za-z][A-Za-z0-9_\-/]{2,}", text):
        return 0.72 if len(compact) >= 4 else 0.52
    if len(compact) >= 12:
        return 0.78 if location else 0.70
    if len(compact) >= 8:
        return 0.64 if location else 0.58
    if len(compact) >= 4:
        return 0.46
    return 0.22


def _has_precise_marker(text: str) -> bool:
    lowered = normalize_text(text).lower()
    return bool(
        re.search(r"(?:^|[^0-9])\d+(?:\.\d+)+(?:[^0-9]|$)", lowered)
        or re.search(r"\b(?:figure|fig\.?|table|tab\.?|section|sec\.?)\s*\d+", lowered)
        or re.search(r"[\u56fe\u8868\u7b2c]\s*\d+", text)
        or re.search(r"(?:blk|block|spn|span)[_-]?\d+", lowered)
    )


def _has_symbolic_marker(text: str) -> bool:
    return bool(
        re.search(r"[A-Za-z]\s*[_\u2080-\u2089]?\s*\d", text)
        or re.search(r"[\u03b1-\u03c9\u0391-\u03a9][_\u2080-\u2089A-Za-z0-9]*", text)
        or re.search(r"\d+(?:\.\d+)?\s*%", text)
        or re.search(r"[=<>+\-*/^]", text)
    )


def _is_low_information_anchor(compact_lower: str) -> bool:
    low_values = {
        "\u8bba\u6587",
        "\u5168\u6587",
        "\u8bba\u6587\u5168\u6587",
        "\u6587\u6863",
        "\u539f\u6587",
        "\u6b63\u6587",
        "\u5185\u5bb9",
        "\u90e8\u5206",
        "\u8bf4\u660e",
        "\u95ee\u9898",
        "\u8868\u8ff0",
        "\u65b9\u6cd5",
        "\u5b9e\u9a8c",
        "\u7ed3\u679c",
        "\u8ba8\u8bba",
        "paper",
        "manuscript",
        "document",
        "content",
        "text",
        "section",
        "paragraph",
    }
    if compact_lower in low_values:
        return True
    return compact_lower in {f"\u8bba\u6587{item}" for item in ["\u5168\u6587", "\u5185\u5bb9"]}


def _anchor_reason_term(term: object) -> str:
    text = normalize_text(term).replace("|", " ")
    if len(text) > 32:
        return text[:32] + "..."
    return text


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

