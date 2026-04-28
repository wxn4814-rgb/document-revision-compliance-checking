from __future__ import annotations

import re
from typing import Iterable, Sequence

from model_request_extract_llm.request_unit.models import (
    CoreRequestUnit,
    RequestAction,
    RequestLocation,
    RequestTarget,
)

from ..text import normalize_text, unique_keep_order


PROOF_SLOTS = ["target", "aspect", "location", "operation"]
CONTEXT_SLOTS = ["action", "reason", "full_request"]
EDIT_FAMILIES = [
    {"rewrite", "modified", "renamed", "split", "merge", "regroup"},
    {"move", "moved", "regroup"},
    {"add", "added"},
    {"delete", "deleted"},
]
SECTION_ALIASES = {
    "引言": ["Introduction"],
    "绪论": ["Introduction"],
    "摘要": ["Abstract"],
    "结论": ["Conclusion"],
    "讨论": ["Discussion"],
    "方法": ["Method", "Methods"],
    "实验": ["Experiment", "Experiments"],
    "结果": ["Results"],
}
FIGURE_RE = re.compile(r"图\s*([0-9]+[A-Za-z]?)")
TABLE_RE = re.compile(r"表\s*([0-9]+[A-Za-z]?)")
SECTION_WITH_SUFFIX_RE = re.compile(r"(?:第\s*)?([0-9]+(?:\.[0-9]+)*)\s*节")
SECTION_NUMBER_ONLY_RE = re.compile(r"(?<![A-Za-z0-9_])([0-9]+(?:\.[0-9]+){1,3})(?![A-Za-z0-9_])")
QUOTED_TEXT_RE = re.compile(r"[“\"'‘]([^”\"'’]{2,100})[”\"'’]")
SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
LOW_VALUE_TERMS = {
    "标题",
    "章节标题",
    "内容",
    "正文",
    "问题",
    "方式",
    "作用",
    "说明",
    "表述",
    "给出",
    "补充",
    "修改",
    "修正",
}

PRECISE_LOCATION_MARKERS = (
    "\u6807\u9898",
    "\u9898\u540d",
    "\u9996\u6bb5",
    "\u9996\u53e5",
    "\u5f00\u5934",
    "\u5f00\u7bc7",
    "\u8d77\u59cb",
    "\u672b\u5c3e",
    "\u7ed3\u5c3e",
    "\u6700\u540e\u4e00\u6bb5",
    "\u7ed3\u679c\u6bb5",
    "\u7b2c\u4e00\u6bb5",
    "\u7b2c\u4e8c\u6bb5",
    "\u7b2c\u4e09\u6bb5",
    "\u9996\u6b21\u51fa\u73b0",
    "title",
    "heading",
    "opening",
    "beginning",
    "first sentence",
    "first paragraph",
    "last paragraph",
)
TITLE_MARKERS = ("\u6807\u9898", "\u9898\u540d", "title", "heading")
START_MARKERS = (
    "\u9996\u6bb5",
    "\u9996\u53e5",
    "\u5f00\u5934",
    "\u5f00\u7bc7",
    "\u8d77\u59cb",
    "\u7b2c\u4e00\u6bb5",
    "\u9996\u6b21\u51fa\u73b0",
    "opening",
    "beginning",
    "first sentence",
    "first paragraph",
)
END_MARKERS = (
    "\u672b\u5c3e",
    "\u7ed3\u5c3e",
    "\u6700\u540e\u4e00\u6bb5",
    "ending",
    "at the end",
    "last paragraph",
)
PARAGRAPH_MARKERS = ("\u6bb5", "\u7ed3\u679c\u6bb5", "paragraph")
SENTENCE_MARKERS = ("\u9996\u53e5", "\u53e5", "sentence")


def request_unit_from_payload(payload: dict) -> CoreRequestUnit:
    target = payload.get("target") or {}
    action = payload.get("action") or {}
    location = payload.get("location") or {}
    return CoreRequestUnit(
        request_text=payload.get("request_text") or "",
        target=RequestTarget(
            text_source=target.get("text_source"),
            target_explicit=target.get("target_explicit"),
            target_resolved=target.get("target_resolved"),
            aspect_text=target.get("aspect_text"),
        ),
        action=RequestAction(
            text_source=action.get("text_source"),
            suggestion_text=action.get("suggestion_text"),
            operations=list(action.get("operations") or ["other"]),
        ),
        location=RequestLocation(
            text_source=location.get("text_source"),
            location_explicit=location.get("location_explicit"),
            location_resolved=location.get("location_resolved"),
        ),
        reasons=payload.get("reasons"),
    ).normalize()


def as_request_unit(value: object) -> CoreRequestUnit:
    if isinstance(value, CoreRequestUnit):
        return value.normalize()
    if isinstance(value, dict):
        return request_unit_from_payload(value)
    raise TypeError(f"Unsupported RequestUnit payload: {type(value)!r}")


def quoted_terms(unit: CoreRequestUnit) -> list[str]:
    """Extract quoted source spans as high-confidence retrieval anchors.

    Review comments often cite the exact text that should be changed, while the
    LLM-normalized target may become abstract, e.g. "测试性残留语句". Keeping the
    quoted source span as a target anchor improves recall without weakening the
    downstream target-first relevance constraint.
    """

    chunks: list[object] = [
        unit.request_text,
        unit.target.text_source,
        unit.action.suggestion_text,
        unit.action.text_source,
        *(unit.reasons or []),
    ]
    out: list[str] = []
    for chunk in chunks:
        text = normalize_text(chunk)
        if not text:
            continue
        for match in QUOTED_TEXT_RE.finditer(text):
            item = normalize_text(match.group(1)).strip(" “”\"'‘’")
            if _is_useful_subterm(item):
                out.append(item)
    return unique_keep_order(out)


def slot_terms(unit: CoreRequestUnit) -> dict[str, list[str]]:
    return {
        "target": unique_keep_order(
            [
                unit.target.target_explicit,
                unit.target.target_resolved,
                unit.target.text_source,
                *quoted_terms(unit),
            ]
        ),
        "aspect": unique_keep_order([unit.target.aspect_text]),
        "location": unique_keep_order(
            [
                unit.location.text_source,
                *(unit.location.location_explicit or []),
                *(unit.location.location_resolved or []),
            ]
        ),
        "action": unique_keep_order([unit.action.suggestion_text, unit.action.text_source]),
        "reason": unique_keep_order(unit.reasons or []),
        "full_request": unique_keep_order([unit.request_text]),
    }


def raw_location_terms(unit: CoreRequestUnit) -> list[str]:
    return unique_keep_order(
        [
            unit.location.text_source,
            *(unit.location.location_explicit or []),
            *(unit.location.location_resolved or []),
        ]
    )


def explicit_location_terms(unit: CoreRequestUnit) -> list[str]:
    return unique_keep_order(unit.location.location_explicit or [])


def resolved_location_terms(unit: CoreRequestUnit) -> list[str]:
    return unique_keep_order(
        [
            unit.location.text_source,
            *(unit.location.location_resolved or []),
        ]
    )


def scope_location_terms(unit: CoreRequestUnit) -> list[str]:
    explicit_terms = explicit_location_terms(unit)
    if explicit_terms:
        return explicit_terms
    return raw_location_terms(unit)


def location_descriptor_terms(unit: CoreRequestUnit) -> list[str]:
    descriptors: list[str] = []
    for term in raw_location_terms(unit):
        descriptors.extend(_location_descriptors_from_text(term))
    return unique_keep_order(descriptors)


def precise_location_terms(unit: CoreRequestUnit) -> list[str]:
    out: list[str] = []
    for term in raw_location_terms(unit):
        text = normalize_text(term)
        if not text or not _looks_precise_location_text(text):
            continue
        out.append(text)
        out.extend(_strip_section_locator_prefix(text))
    return [term for term in unique_keep_order(out) if _is_high_value_retrieval_term(term)]


def has_precise_location(unit: CoreRequestUnit) -> bool:
    return bool(precise_location_terms(unit) or location_descriptor_terms(unit))


def expanded_slot_terms(unit: CoreRequestUnit) -> dict[str, list[str]]:
    return {slot: expand_retrieval_terms(terms) for slot, terms in slot_terms(unit).items()}


def expand_retrieval_terms(terms: Iterable[object]) -> list[str]:
    expanded: list[str] = []
    for term in unique_keep_order(terms):
        expanded.append(term)
        expanded.extend(_strip_section_locator_prefix(term))
        expanded.extend(_split_parallel_terms(term))
        expanded.extend(_section_numbers_from_text(normalize_text(term)))
        expanded.extend(_aliases_for_term(term))
        expanded.extend(_symbol_variants(term))
    return [term for term in unique_keep_order(expanded) if _is_high_value_retrieval_term(term)]


def _split_parallel_terms(term: str) -> list[str]:
    text = normalize_text(term)
    if not text:
        return []
    parts = re.split(r"[、,，;/／]|以及|及|和|与", text)
    out: list[str] = []
    for part in parts:
        cleaned = normalize_text(part).strip(" “”\"'（）()[]【】")
        if _is_useful_subterm(cleaned):
            out.append(cleaned)
            out.extend(_symbol_variants(cleaned))
    out.extend(_latin_symbol_terms(text))
    return unique_keep_order(out)


def _latin_symbol_terms(term: str) -> list[str]:
    return [
        item
        for item in re.findall(r"[A-Za-z][A-Za-z0-9_\-/]*", term)
        if len(item) > 1
    ]


def _symbol_variants(term: str) -> list[str]:
    compact = normalize_text(term).replace(" ", "")
    if not compact:
        return []
    normalized = compact.translate(SUBSCRIPT_DIGITS)
    variants: list[str] = []
    if normalized != compact:
        variants.append(normalized)
    match = re.fullmatch(r"([A-Za-zεθμδλρτ])_?([0-9]+)", normalized)
    if match:
        base, number = match.groups()
        variants.extend([f"{base}{number}", f"{base}_{number}"])
    return unique_keep_order(variants)


def _is_useful_subterm(term: str) -> bool:
    if not term:
        return False
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_\-]*", term):
        return len(term) > 1
    if re.search(r"[εθμδλρτ][₀₁₂₃₄₅₆₇₈₉0-9_]*", term):
        return True
    return len(term.replace(" ", "")) >= 2


def _is_high_value_retrieval_term(term: str) -> bool:
    text = normalize_text(term).strip(" “”\"'（）()[]【】")
    if not text:
        return False
    if text in LOW_VALUE_TERMS:
        return False
    return True


def _looks_precise_location_text(text: str) -> bool:
    lowered = normalize_text(text).lower()
    if not lowered:
        return False
    return any(marker.lower() in lowered for marker in PRECISE_LOCATION_MARKERS)


def _location_marker_terms(text: str) -> list[str]:
    lowered = normalize_text(text).lower()
    terms: list[str] = []
    if any(marker.lower() in lowered for marker in TITLE_MARKERS):
        terms.append("\u6807\u9898")
    if any(marker.lower() in lowered for marker in START_MARKERS):
        terms.append("\u5f00\u5934")
    if any(marker.lower() in lowered for marker in END_MARKERS):
        terms.append("\u7ed3\u5c3e")
    if any(marker.lower() in lowered for marker in PARAGRAPH_MARKERS):
        terms.append("\u6bb5")
    if any(marker.lower() in lowered for marker in SENTENCE_MARKERS):
        terms.append("\u53e5")
    return unique_keep_order(terms)


def _location_descriptors_from_text(text: str) -> list[str]:
    lowered = normalize_text(text).lower()
    descriptors: list[str] = []
    if not lowered:
        return descriptors
    if any(marker.lower() in lowered for marker in TITLE_MARKERS):
        descriptors.append("title")
    if any(marker.lower() in lowered for marker in PARAGRAPH_MARKERS):
        descriptors.append("paragraph")
    if any(marker.lower() in lowered for marker in SENTENCE_MARKERS):
        descriptors.append("sentence")
    if any(marker.lower() in lowered for marker in START_MARKERS):
        descriptors.append("start")
    if any(marker.lower() in lowered for marker in END_MARKERS):
        descriptors.append("end")
    return unique_keep_order(descriptors)


def _aliases_for_term(term: str) -> list[str]:
    aliases: list[str] = []
    compact = normalize_text(term).replace(" ", "")
    for zh, en_items in SECTION_ALIASES.items():
        if _looks_like_section_name(compact, zh):
            aliases.extend(en_items)
    for match in FIGURE_RE.finditer(term):
        number = match.group(1)
        aliases.extend([f"Figure {number}", f"Figure{number}", f"Fig. {number}", f"Fig.{number}"])
    for match in TABLE_RE.finditer(term):
        number = match.group(1)
        aliases.extend([f"Table {number}", f"Table{number}", f"Tab. {number}", f"Tab.{number}"])
    return aliases


def _strip_section_locator_prefix(term: str) -> list[str]:
    text = normalize_text(term)
    if not text:
        return []
    stripped = re.sub(r"^\s*(?:第\s*)?[0-9]+(?:\.[0-9]+)*\s*(?:节|小节|章|部分)?\s*(?:中|里|内|的)?\s*", "", text)
    stripped = stripped.strip(" ：:，,。；;")
    if stripped and stripped != text and _is_useful_subterm(stripped):
        return [stripped]
    return []


def _looks_like_section_name(compact_text: str, section_name: str) -> bool:
    if compact_text == section_name:
        return True
    if compact_text.startswith(section_name):
        suffix = compact_text[len(section_name) :]
        locator_suffixes = (
            "\u9996\u6bb5",
            "\u9996\u53e5",
            "\u5f00\u5934",
            "\u5f00\u7bc7",
            "\u8d77\u59cb",
            "\u672b\u5c3e",
            "\u7ed3\u5c3e",
            "\u6700\u540e\u4e00\u6bb5",
            "\u7b2c\u4e00\u6bb5",
            "\u7b2c\u4e8c\u6bb5",
            "\u7b2c\u4e09\u6bb5",
            "\u6807\u9898",
            "\u9898\u540d",
            "\u6bb5",
            "\u53e5",
        )
        if any(marker in suffix for marker in locator_suffixes):
            return True
    allowed_suffixes = ("中", "里", "内", "部分", "章节", "节", "小节", "部分中", "部分里", "部分内")
    return compact_text in {f"{section_name}{suffix}" for suffix in allowed_suffixes}


def section_title_aliases_from_index(terms: Iterable[object], evidence_units: Iterable[object]) -> list[str]:
    section_numbers = _section_numbers_from_terms(terms)
    if not section_numbers:
        return []

    aliases: list[str] = []
    for evidence_unit in evidence_units:
        old_id = str(getattr(evidence_unit, "old_id", "") or "")
        new_id = str(getattr(evidence_unit, "new_id", "") or "")
        old_text = normalize_text(getattr(evidence_unit, "old_text", ""))
        new_text = normalize_text(getattr(evidence_unit, "new_text", ""))
        for number in section_numbers:
            if str(getattr(evidence_unit, "alignment_type", "")).lower() == "section":
                if _section_id_matches(old_id, number) or _section_id_matches(new_id, number):
                    aliases.extend([old_text, new_text])
                elif _section_title_matches(old_text, number) or _section_title_matches(new_text, number):
                    aliases.extend([old_text, new_text])
            aliases.extend(_section_path_aliases(getattr(evidence_unit, "old_path", []) or [], number))
            aliases.extend(_section_path_aliases(getattr(evidence_unit, "new_path", []) or [], number))
    return unique_keep_order(aliases)


def _section_numbers_from_terms(terms: Iterable[object]) -> list[str]:
    numbers: list[str] = []
    for term in unique_keep_order(terms):
        numbers.extend(_section_numbers_from_text(term))
    return unique_keep_order(numbers)


def _section_numbers_from_text(text: str) -> list[str]:
    numbers: list[str] = []
    numbers.extend(match.group(1) for match in SECTION_WITH_SUFFIX_RE.finditer(text))
    numbers.extend(match.group(1) for match in SECTION_NUMBER_ONLY_RE.finditer(text))
    return unique_keep_order(numbers)


def _section_id_matches(section_id: str, number: str) -> bool:
    if not section_id:
        return False
    return section_id.endswith(f"_{number}") or section_id.endswith(f"_{number.replace('.', '_')}")


def _section_title_matches(title: str, number: str) -> bool:
    compact = title.replace(" ", "")
    return bool(re.match(rf"^{re.escape(number)}(?:[^\d.]|$)", compact))


def _section_path_aliases(path: Iterable[object], number: str) -> list[str]:
    items = [normalize_text(item) for item in path if normalize_text(item)]
    aliases: list[str] = []
    for index, title in enumerate(items):
        if _section_title_matches(title, number) or _is_descendant_section_title(title, number):
            # The matched section title is a scope anchor. Ancestor headings are
            # intentionally excluded because they over-expand precise locators
            # such as "5.5" to the whole parent chapter.
            aliases.append(title)
        if _is_descendant_section_title(title, number) and index > 0:
            # Some aligners drop the numeric prefix from a parent section title
            # while keeping numbered descendant headings. A locator such as
            # "2.2 section start" should still resolve to the parent 2.2 path,
            # not only to descendants such as 2.2.1/2.2.2.
            aliases.append(items[index - 1])
    return aliases


def _is_descendant_section_title(title: str, number: str) -> bool:
    compact = title.replace(" ", "")
    return compact.startswith(f"{number}.")


def requested_slots(unit: CoreRequestUnit) -> list[str]:
    terms = slot_terms(unit)
    slots = [slot for slot in PROOF_SLOTS if slot != "operation" and terms.get(slot)]
    if operation_edit_terms(unit.action.operations):
        slots.append("operation")
    return slots


def query_text(unit: CoreRequestUnit) -> str:
    terms = slot_terms(unit)
    chunks = [unit.request_text]
    for slot in ["target", "aspect", "location", "action", "reason"]:
        chunks.extend(terms.get(slot, []))
    return " ".join(unique_keep_order(chunks))


def evidence_anchor_fields(slot: str) -> list[str]:
    if slot == "location":
        return ["new_path", "old_path", "new_text", "old_text"]
    if slot in {"target", "aspect"}:
        return ["new_text", "old_text"]
    return ["new_text", "old_text"]


def operation_edit_terms(operations: Sequence[str]) -> list[str]:
    aliases = {
        "add": ["add", "added"],
        "rewrite": ["rewrite", "modified", "renamed", "split", "merge", "regroup"],
        "delete": ["delete", "deleted"],
        "move": ["move", "moved", "regroup"],
    }
    terms: list[str] = []
    for operation in operations:
        terms.extend(aliases.get(operation, []))
    return unique_keep_order(terms)


def edit_similarity(actual: str, expected_edit_types: Sequence[str]) -> float:
    actual_norm = normalize_text(actual).lower()
    expected = {normalize_text(item).lower() for item in expected_edit_types if normalize_text(item)}
    if not actual_norm or not expected:
        return 0.0
    if actual_norm in expected:
        return 1.0
    for family in EDIT_FAMILIES:
        if actual_norm in family and family & expected:
            return 0.72
    return 0.0


def text_fields_for_operations(operations: Sequence[str]) -> list[str]:
    ops = {normalize_text(item).lower() for item in operations}
    if "move" in ops:
        return ["old_path", "new_path", "old_text", "new_text"]
    if "delete" in ops and not ({"add", "rewrite"} & ops):
        return ["old_text", "old_path"]
    if "add" in ops and not ({"delete", "rewrite"} & ops):
        return ["new_text", "new_path"]
    return ["new_text", "old_text", "new_path", "old_path"]


def content_fields_for_operations(operations: Sequence[str]) -> list[str]:
    ops = {normalize_text(item).lower() for item in operations}
    if "delete" in ops and not ({"add", "rewrite"} & ops):
        return ["old_text"]
    if "add" in ops and not ({"delete", "rewrite"} & ops):
        return ["new_text"]
    return ["new_text", "old_text"]


def fields_for_slot(slot: str, operations: Sequence[str]) -> list[str]:
    if slot == "location":
        return ["new_path", "old_path", "new_text", "old_text"]
    if slot == "full_request":
        return ["new_text", "old_text"]
    if slot in {"target", "aspect", "action", "reason"}:
        return content_fields_for_operations(operations)
    return text_fields_for_operations(operations)
