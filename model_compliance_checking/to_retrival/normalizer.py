from __future__ import annotations

import re
from typing import Any, Iterable

from .schemas import EvidenceRecord, RevisionDiffBundle
from .text import normalize_text, unique_keep_order


def _get(obj: object, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _enum_value(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(getattr(value, "value", value) or default)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _flatten_text_chunks(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        if isinstance(value, (list, tuple, set)):
            out.extend(_flatten_text_chunks(value))
            continue
        text = normalize_text(value)
        if text:
            out.append(text)
    return out


def _split_path(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return unique_keep_order(value)
    text = normalize_text(value)
    if not text:
        return []
    if " > " in text:
        return unique_keep_order(part.strip() for part in text.split(" > "))
    return [text]


def _canonical_edit_op(value: Any) -> str:
    raw = _enum_value(value, "").strip().lower()
    aliases = {
        "matched": "match",
        "match": "match",
        "same": "match",
        "added": "add",
        "add": "add",
        "deleted": "delete",
        "delete": "delete",
        "modified": "modified",
        "modify": "modified",
        "rewrite": "rewrite",
        "rewritten": "rewrite",
        "renamed": "renamed",
        "rename": "renamed",
        "moved": "move",
        "move": "move",
        "split": "split",
        "merge": "merge",
        "regroup": "regroup",
    }
    return aliases.get(raw, raw or "unknown")


def _extract_refs(*chunks: Any, limit: int = 12) -> list[str]:
    text = " ".join(_flatten_text_chunks(chunks))
    if not text:
        return []
    refs: list[str] = []
    patterns = [
        r"(?:图|表|式|第)\s*\d+(?:\.\d+)*(?:\s*节)?",
        r"(?:Section|Figure|Fig\.?|Table|Eq\.?|Equation)\s*\d+(?:\.\d+)*",
        r"\b\d+(?:\.\d+){1,5}\b",
    ]
    for pattern in patterns:
        refs.extend(match.group(0).replace(" ", "") for match in re.finditer(pattern, text, flags=re.I))
    return unique_keep_order(refs)[:limit]


def _extract_keywords(*chunks: Any, limit: int = 32) -> list[str]:
    text = " ".join(_flatten_text_chunks(chunks))
    if not text:
        return []
    tokens: list[str] = []
    for match in re.finditer(r"[A-Za-z][A-Za-z0-9_\-.]{1,}|\d+(?:\.\d+)*|[\u4e00-\u9fff]{2,20}", text):
        token = match.group(0)
        tokens.append(token)
        if re.fullmatch(r"[\u4e00-\u9fff]{4,20}", token):
            for n in range(min(4, len(token)), 1, -1):
                tokens.extend(token[i : i + n] for i in range(0, len(token) - n + 1))
    return unique_keep_order(tokens)[:limit]


def _strength_for(level: str, edit_op: str, score: float) -> str:
    if level == "multimodal" and edit_op in {"modified", "add", "delete", "move"}:
        return "strong"
    if level in {"block", "span"} and edit_op in {"rewrite", "add", "delete", "modified"}:
        return "strong"
    if score >= 0.86:
        return "medium"
    return "weak"


def _modality_for_text_evidence(raw_modality: Any, block_types: Iterable[Any] = ()) -> str:
    modality = _enum_value(raw_modality, "").lower()
    if modality:
        return modality
    types = {_enum_value(item, "").lower() for item in block_types}
    if any("formula" in item for item in types):
        return "formula"
    if any("table" in item for item in types):
        return "table"
    if any("image" in item or "figure" in item for item in types):
        return "image"
    return "text"


def _iter_sections(items: Iterable[object]) -> list[object]:
    out: list[object] = []

    def visit(item: object) -> None:
        out.append(item)
        for child in _get(item, "children", []) or []:
            visit(child)

    for item in items or []:
        visit(item)
    return out


def coerce_revision_bundle(value: Any) -> RevisionDiffBundle:
    if isinstance(value, RevisionDiffBundle):
        return value
    if isinstance(value, dict):
        return RevisionDiffBundle(
            section_alignments=value.get("section_alignments", []),
            block_matches=value.get("block_matches", []),
            span_matches=value.get("span_matches", []),
            multimodal_matches=value.get("multimodal_matches", []),
        )
    multimodal = _get(value, "multimodal_matches", None)
    if multimodal is None and hasattr(value, "all_matches"):
        multimodal = value.all_matches()
    return RevisionDiffBundle(
        section_alignments=_get(value, "section_alignments", []),
        block_matches=_get(value, "block_matches", []),
        span_matches=_get(value, "span_matches", []),
        multimodal_matches=multimodal or [],
    )


class RevisionEvidenceNormalizer:
    """Normalize revision alignment outputs into searchable EvidenceRecords."""

    def normalize(self, revision_bundle: Any) -> list[EvidenceRecord]:
        bundle = coerce_revision_bundle(revision_bundle)
        section_records, old_ctx, new_ctx = self._normalize_sections(bundle.section_alignments)
        records = list(section_records)
        records.extend(self._normalize_blocks(bundle.block_matches, old_ctx, new_ctx))
        records.extend(self._normalize_spans(bundle.span_matches, old_ctx, new_ctx))
        records.extend(self._normalize_multimodal(bundle.multimodal_matches))
        return records

    def _normalize_sections(self, items: Iterable[object]):
        records: list[EvidenceRecord] = []
        old_ctx: dict[str, dict[str, Any]] = {}
        new_ctx: dict[str, dict[str, Any]] = {}

        for index, item in enumerate(_iter_sections(items), start=1):
            old_title = normalize_text(_get(item, "old_title", ""))
            new_title = normalize_text(_get(item, "new_title", ""))
            old_path = _split_path(_get(item, "old_path", ""))
            new_path = _split_path(_get(item, "new_path", ""))
            old_id = _get(item, "old_section_id")
            new_id = _get(item, "new_section_id")
            refs = _extract_refs(old_title, new_title, " ".join(old_path), " ".join(new_path))
            if old_id:
                old_ctx[str(old_id)] = {"title": old_title, "path": old_path, "refs": refs}
            if new_id:
                new_ctx[str(new_id)] = {"title": new_title, "path": new_path, "refs": refs}
            edit_op = _canonical_edit_op(_get(item, "status", "match"))
            score = float(_get(item, "score", 0.0) or 0.0)
            records.append(
                EvidenceRecord(
                    evidence_id=f"SEC-{index}",
                    alignment_level="section",
                    modality="text",
                    edit_op=edit_op,
                    score=score,
                    confidence=0.95,
                    strength=_strength_for("section", edit_op, score),
                    old_id=str(old_id) if old_id else None,
                    new_id=str(new_id) if new_id else None,
                    old_text=old_title,
                    new_text=new_title,
                    section_title_old=old_title,
                    section_title_new=new_title,
                    heading_path_old=old_path,
                    heading_path_new=new_path,
                    explicit_refs=refs,
                    keywords=_extract_keywords(old_title, new_title, old_path, new_path, _get(item, "reason", "")),
                    notes=unique_keep_order([_get(item, "reason", "")]),
                    raw_details={
                        "title_score": _get(item, "title_score", 0.0),
                        "number_score": _get(item, "number_score", 0.0),
                        "path_score": _get(item, "path_score", 0.0),
                        "order_score": _get(item, "order_score", 0.0),
                        "subtree_score": _get(item, "subtree_score", 0.0),
                    },
                )
            )
        return records, old_ctx, new_ctx

    def _normalize_blocks(self, items: Iterable[object], old_ctx: dict[str, dict[str, Any]], new_ctx: dict[str, dict[str, Any]]):
        records: list[EvidenceRecord] = []
        for index, item in enumerate(items or [], start=1):
            old_section_id = _get(item, "section_old_id")
            new_section_id = _get(item, "section_new_id")
            old_section = old_ctx.get(str(old_section_id), {})
            new_section = new_ctx.get(str(new_section_id), {})
            old_text = normalize_text(_get(item, "old_text", ""))
            new_text = normalize_text(_get(item, "new_text", ""))
            edit_op = _canonical_edit_op(_get(item, "edit_type", "rewrite"))
            score = float(_get(item, "score", 0.0) or 0.0)
            old_title = normalize_text(old_section.get("title", ""))
            new_title = normalize_text(new_section.get("title", ""))
            old_path = _split_path(old_section.get("path", []))
            new_path = _split_path(new_section.get("path", []))
            refs = _extract_refs(old_text, new_text, old_title, new_title, old_path, new_path)
            refs = unique_keep_order([*old_section.get("refs", []), *new_section.get("refs", []), *refs])
            block_types = [*_as_list(_get(item, "old_block_types", [])), *_as_list(_get(item, "new_block_types", []))]
            records.append(
                EvidenceRecord(
                    evidence_id=f"BLK-{index}",
                    alignment_level="block",
                    modality=_modality_for_text_evidence(None, block_types),
                    edit_op=edit_op,
                    score=score,
                    confidence=float(_get(item, "confidence", 1.0) or 1.0),
                    strength=_strength_for("block", edit_op, score),
                    old_id="|".join(str(x) for x in _as_list(_get(item, "old_block_ids", []))),
                    new_id="|".join(str(x) for x in _as_list(_get(item, "new_block_ids", []))),
                    old_text=old_text,
                    new_text=new_text,
                    section_title_old=old_title,
                    section_title_new=new_title,
                    heading_path_old=old_path,
                    heading_path_new=new_path,
                    old_position={"block_span": _get(item, "order_span_old"), "page_span": _get(item, "page_span_old")},
                    new_position={"block_span": _get(item, "order_span_new"), "page_span": _get(item, "page_span_new")},
                    explicit_refs=refs,
                    keywords=_extract_keywords(old_text, new_text, old_title, new_title, old_path, new_path),
                    notes=unique_keep_order(_as_list(_get(item, "notes", []))),
                    raw_details=dict(_get(item, "score_breakdown", {}) or {}),
                )
            )
        return records

    def _normalize_spans(self, items: Iterable[object], old_ctx: dict[str, dict[str, Any]], new_ctx: dict[str, dict[str, Any]]):
        records: list[EvidenceRecord] = []
        for index, item in enumerate(items or [], start=1):
            old_section_id = _get(item, "parent_old_section_id")
            new_section_id = _get(item, "parent_new_section_id")
            old_section = old_ctx.get(str(old_section_id), {})
            new_section = new_ctx.get(str(new_section_id), {})
            old_text = normalize_text(_get(item, "old_text", ""))
            new_text = normalize_text(_get(item, "new_text", ""))
            edit_op = _canonical_edit_op(_get(item, "edit_type", "rewrite"))
            score = float(_get(item, "score", 0.0) or 0.0)
            old_title = normalize_text(old_section.get("title", ""))
            new_title = normalize_text(new_section.get("title", ""))
            old_path = _split_path(old_section.get("path", []))
            new_path = _split_path(new_section.get("path", []))
            refs = _extract_refs(old_text, new_text, old_title, new_title, old_path, new_path)
            refs = unique_keep_order([*old_section.get("refs", []), *new_section.get("refs", []), *refs])
            span_types = [*_as_list(_get(item, "old_span_types", [])), *_as_list(_get(item, "new_span_types", []))]
            records.append(
                EvidenceRecord(
                    evidence_id=f"SPN-{index}",
                    alignment_level="span",
                    modality=_modality_for_text_evidence(None, span_types),
                    edit_op=edit_op,
                    score=score,
                    confidence=float(_get(item, "confidence", 1.0) or 1.0),
                    strength=_strength_for("span", edit_op, score),
                    old_id="|".join(str(x) for x in _as_list(_get(item, "old_span_ids", []))),
                    new_id="|".join(str(x) for x in _as_list(_get(item, "new_span_ids", []))),
                    old_text=old_text,
                    new_text=new_text,
                    section_title_old=old_title,
                    section_title_new=new_title,
                    heading_path_old=old_path,
                    heading_path_new=new_path,
                    old_position={"span": _get(item, "local_span_old"), "blocks": _get(item, "parent_old_block_ids", [])},
                    new_position={"span": _get(item, "local_span_new"), "blocks": _get(item, "parent_new_block_ids", [])},
                    explicit_refs=refs,
                    keywords=_extract_keywords(old_text, new_text, old_title, new_title, old_path, new_path),
                    notes=unique_keep_order(_as_list(_get(item, "notes", []))),
                    raw_details=dict(_get(item, "score_breakdown", {}) or {}),
                )
            )
        return records

    def _normalize_multimodal(self, items: Iterable[object]):
        records: list[EvidenceRecord] = []
        for index, item in enumerate(items or [], start=1):
            details = dict(_get(item, "details", {}) or {})
            old_text = normalize_text(details.get("caption_old") or details.get("old_text") or "")
            new_text = normalize_text(details.get("caption_new") or details.get("new_text") or "")
            modality = _enum_value(_get(item, "modality", "text"), "text").lower()
            edit_op = _canonical_edit_op(_get(item, "relation", "modified"))
            score = float(_get(item, "score", 0.0) or 0.0)
            old_path = _split_path(details.get("heading_path_old") or details.get("old_heading_path") or [])
            new_path = _split_path(details.get("heading_path_new") or details.get("new_heading_path") or [])
            refs = unique_keep_order(
                [
                    *_as_list(details.get("explicit_refs", [])),
                    *_extract_refs(old_text, new_text, old_path, new_path),
                ]
            )
            records.append(
                EvidenceRecord(
                    evidence_id=f"MM-{index}",
                    alignment_level="multimodal",
                    modality=modality,
                    edit_op=edit_op,
                    score=score,
                    confidence=0.98,
                    strength=_strength_for("multimodal", edit_op, score),
                    old_id=str(_get(item, "old_id")) if _get(item, "old_id") else None,
                    new_id=str(_get(item, "new_id")) if _get(item, "new_id") else None,
                    old_text=old_text,
                    new_text=new_text,
                    heading_path_old=old_path,
                    heading_path_new=new_path,
                    explicit_refs=refs,
                    keywords=_extract_keywords(old_text, new_text, details.get("breakdown", ""), details.get("changes", "")),
                    notes=unique_keep_order([details.get("reason", ""), old_text, new_text]),
                    raw_details=details,
                )
            )
        return records
