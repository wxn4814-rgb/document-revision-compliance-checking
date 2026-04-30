from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from enum import Enum
from pathlib import Path
from textwrap import wrap
from typing import Any, Dict, Iterable, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = PROJECT_ROOT / "model_revision_align"
for _path in (PROJECT_ROOT, MODEL_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.section_aligner import align_document_trees, format_alignment
from model_revision_align.span_aligner import SpanAligner


DEFAULT_REPORT_ROOT = PROJECT_ROOT / "report" / "pdf_compare_test"
DOCTREE_WRAP_WIDTH = 110

# Manual run config:
# If you run this script without command-line arguments, these two PDF paths
# will be used as the default old/new documents. Replace them with your files.
OLD_PDF_FILE = PROJECT_ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "original.pdf"
NEW_PDF_FILE = PROJECT_ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "revised.pdf"

# Set this to a Path if you want a fixed output directory. Keep None to create
# report/pdf_compare_test/<timestamp>_<old>_vs_<new> automatically.
FIXED_OUTPUT_DIR: Optional[Path] = None


def run_pdf_compare_test(old_pdf: str | Path, new_pdf: str | Path, output_dir: str | Path) -> Dict[str, str]:
    old_pdf_path = _validate_pdf_path(old_pdf, "old_pdf")
    new_pdf_path = _validate_pdf_path(new_pdf, "new_pdf")
    report_dir = Path(output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    old_doc = build_document_tree(str(old_pdf_path))
    new_doc = build_document_tree(str(new_pdf_path))

    tree_result = align_document_trees(old_doc, new_doc)
    old_sections = _collect_sections(old_doc)
    new_sections = _collect_sections(new_doc)
    old_blocks = _collect_blocks(old_doc)
    new_blocks = _collect_blocks(new_doc)
    flat_sections = _flatten_section_alignments(tree_result)

    block_aligner = BlockAligner()
    span_aligner = SpanAligner()
    block_matches_by_section: Dict[str, List[Any]] = {}
    span_matches_by_block_match: Dict[str, List[Any]] = {}

    for sec_align in flat_sections:
        status = getattr(sec_align, "status", "")
        old_sid = getattr(sec_align, "old_section_id", None)
        new_sid = getattr(sec_align, "new_section_id", None)
        if status not in {"matched", "renamed", "moved"}:
            continue
        if not old_sid or not new_sid:
            continue
        old_sec = old_sections.get(old_sid)
        new_sec = new_sections.get(new_sid)
        if old_sec is None or new_sec is None:
            continue

        block_matches = block_aligner.align_sections(old_sec, new_sec)
        sec_key = _section_pair_key(old_sid, new_sid)
        block_matches_by_section[sec_key] = block_matches

        for block_match in block_matches:
            match_id = str(getattr(block_match, "match_id", ""))
            if not match_id:
                continue
            span_matches_by_block_match[match_id] = span_aligner.align_block_match(
                block_match,
                old_blocks,
                new_blocks,
            )

    old_doctree_txt = report_dir / "old_doctree.txt"
    new_doctree_txt = report_dir / "new_doctree.txt"
    old_doctree_json = report_dir / "old_doctree.json"
    new_doctree_json = report_dir / "new_doctree.json"
    compare_result_txt = report_dir / "compare_result.txt"
    summary_json = report_dir / "run_summary.json"

    old_doctree_txt.write_text(format_document_tree(old_doc), encoding="utf-8")
    new_doctree_txt.write_text(format_document_tree(new_doc), encoding="utf-8")
    old_doctree_json.write_text(
        json.dumps(document_tree_to_dict(old_doc), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    new_doctree_json.write_text(
        json.dumps(document_tree_to_dict(new_doc), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    compare_result_txt.write_text(
        _format_compare_report(
            old_pdf=old_pdf_path,
            new_pdf=new_pdf_path,
            old_doc=old_doc,
            new_doc=new_doc,
            tree_result=tree_result,
            flat_sections=flat_sections,
            old_sections=old_sections,
            new_sections=new_sections,
            block_matches_by_section=block_matches_by_section,
            span_matches_by_block_match=span_matches_by_block_match,
        ),
        encoding="utf-8",
    )

    summary = {
        "old_pdf": str(old_pdf_path),
        "new_pdf": str(new_pdf_path),
        "output_dir": str(report_dir),
        "outputs": {
            "old_doctree": str(old_doctree_txt),
            "new_doctree": str(new_doctree_txt),
            "old_doctree_json": str(old_doctree_json),
            "new_doctree_json": str(new_doctree_json),
            "compare_result": str(compare_result_txt),
        },
        "old_stats": _doc_stats(old_doc),
        "new_stats": _doc_stats(new_doc),
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "old_doctree": str(old_doctree_txt),
        "new_doctree": str(new_doctree_txt),
        "old_doctree_json": str(old_doctree_json),
        "new_doctree_json": str(new_doctree_json),
        "compare_result": str(compare_result_txt),
        "summary": str(summary_json),
    }


def format_document_tree(doc_root: Any) -> str:
    lines: List[str] = []
    stats = _doc_stats(doc_root)
    lines.append(
        "DocumentRoot: "
        f"{getattr(doc_root, 'title', '')} "
        f"[doc_id={getattr(doc_root, 'doc_id', '')}, "
        f"source={_enum_value(getattr(doc_root, 'source_type', ''))}, "
        f"pages={getattr(doc_root, 'page_count', None)}]"
    )
    lines.append(f"stats: {_format_stats(stats)}")
    source_path = getattr(doc_root, "source_path", "")
    if source_path:
        lines.append(f"source_path: {source_path}")
    warnings = list(getattr(doc_root, "warnings", []) or [])
    if warnings:
        lines.append("warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")
    parse_notes = list(getattr(doc_root, "parse_notes", []) or [])
    if parse_notes:
        lines.append("parse_notes:")
        for note in parse_notes:
            lines.append(f"  - {note}")

    regions = [
        region
        for region in getattr(doc_root, "regions", []) or []
        if getattr(region, "children_blocks", None) or getattr(region, "children_sections", None)
    ]
    if not regions:
        lines.append("(empty document tree)")
        return "\n".join(lines) + "\n"

    lines.append("")
    for region in regions:
        _append_region(lines, region, indent=0)
    return "\n".join(lines) + "\n"


def document_tree_to_dict(doc_root: Any) -> Dict[str, Any]:
    return {
        "doc_id": getattr(doc_root, "doc_id", ""),
        "title": getattr(doc_root, "title", ""),
        "source_path": getattr(doc_root, "source_path", ""),
        "source_type": _enum_value(getattr(doc_root, "source_type", "")),
        "language": getattr(doc_root, "language", ""),
        "page_count": getattr(doc_root, "page_count", None),
        "global_block_count": getattr(doc_root, "global_block_count", 0),
        "meta": _json_safe(getattr(doc_root, "meta", {})),
        "parse_notes": _json_safe(getattr(doc_root, "parse_notes", [])),
        "warnings": _json_safe(getattr(doc_root, "warnings", [])),
        "regions": [_region_to_dict(region) for region in getattr(doc_root, "regions", []) or []],
    }


def _append_region(lines: List[str], region: Any, indent: int) -> None:
    pad = "  " * indent
    blocks = list(getattr(region, "children_blocks", []) or [])
    sections = list(getattr(region, "children_sections", []) or [])
    if not blocks and not sections:
        return

    lines.append(
        f"{pad}# Region[{_enum_value(getattr(region, 'region_type', ''))}] "
        f"id={getattr(region, 'region_id', '')} "
        f"page={_page_range(region)} "
        f"blocks={len(blocks)} sections={len(sections)}"
    )
    _append_readable_blocks(lines, blocks, indent + 1)
    for section in sections:
        _append_section(lines, section, indent + 1)


def _append_section(lines: List[str], section: Any, indent: int) -> None:
    pad = "  " * indent
    blocks = list(getattr(section, "children_blocks", []) or [])
    children = list(getattr(section, "children_sections", []) or [])
    if lines and lines[-1]:
        lines.append("")
    lines.append(
        f"{pad}## Section L{getattr(section, 'level', '')} "
        f"id={getattr(section, 'section_id', '')} "
        f"page={_page_range(section)} "
        f"blocks={len(blocks)} children={len(children)}"
    )
    lines.append(f"{pad}title: {_one_line(getattr(section, 'title_text', ''))}")
    heading_path = list(getattr(section, "heading_path", []) or [])
    if heading_path:
        lines.append(f"{pad}path : {' > '.join(str(x) for x in heading_path)}")
    _append_readable_blocks(lines, blocks, indent + 1)
    for child in children:
        _append_section(lines, child, indent + 1)


def _append_readable_blocks(lines: List[str], blocks: List[Any], indent: int) -> None:
    groups = _group_readable_blocks(blocks)
    for item in groups:
        if item["kind"] == "merged_paragraph":
            _append_merged_paragraph(lines, item, indent)
        else:
            _append_block(lines, item["block"], indent)


def _append_merged_paragraph(lines: List[str], item: Dict[str, Any], indent: int) -> None:
    pad = "  " * indent
    label = f"P{item['index']:03d}"
    lines.append(
        f"{pad}- {label} page={item['page_range']} "
        f"blocks={item['block_range']} spans={item['span_count']}"
    )
    _append_wrapped(lines, item["text"], indent + 1)


def _append_block(lines: List[str], block: Any, indent: int) -> None:
    pad = "  " * indent
    block_type = _enum_value(getattr(block, "block_type", ""))
    lines.append(
        f"{pad}- Block[{block_type}] "
        f"id={getattr(block, 'block_id', '')} "
        f"page={getattr(block, 'page', None)}"
    )
    text = _one_line(getattr(block, "text", ""), limit=600)
    if text:
        _append_wrapped(lines, text, indent + 1)


def _group_readable_blocks(blocks: List[Any]) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    paragraph_buffer: List[Any] = []
    paragraph_index = 1

    def flush_paragraph() -> None:
        nonlocal paragraph_buffer, paragraph_index
        if not paragraph_buffer:
            return
        text = _merge_block_texts(paragraph_buffer)
        block_ids = [str(getattr(block, "block_id", "")) for block in paragraph_buffer]
        pages = [
            int(getattr(block, "page", 0) or 0)
            for block in paragraph_buffer
            if getattr(block, "page", None) is not None
        ]
        span_count = sum(len(getattr(block, "spans", []) or []) for block in paragraph_buffer)
        groups.append(
            {
                "kind": "merged_paragraph",
                "index": paragraph_index,
                "text": text,
                "block_range": _compact_id_range(block_ids),
                "page_range": _compact_number_range(pages),
                "span_count": span_count,
            }
        )
        paragraph_buffer = []
        paragraph_index += 1

    for block in blocks:
        block_type = _enum_value(getattr(block, "block_type", ""))
        text = str(getattr(block, "text", "") or "").strip()
        if block_type in {"paragraph", "list"} and text:
            paragraph_buffer.append(block)
            if _ends_paragraph_like(text):
                flush_paragraph()
            continue

        flush_paragraph()
        groups.append({"kind": "block", "block": block})

    flush_paragraph()
    return groups


def _merge_block_texts(blocks: List[Any]) -> str:
    merged = ""
    for block in blocks:
        text = re.sub(r"\s+", " ", str(getattr(block, "text", "") or "")).strip()
        if not text:
            continue
        merged = _concat_text(merged, text)
    return merged


def _concat_text(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if left.endswith("-"):
        return left[:-1] + right
    if _needs_space_between(left[-1], right[0]):
        return left + " " + right
    return left + right


def _needs_space_between(left_char: str, right_char: str) -> bool:
    if right_char in ",.;:!?)]}，。；：！？、）】》":
        return False
    if left_char in "([{（【《":
        return False
    return left_char.isascii() and right_char.isascii() and (left_char.isalnum() or left_char in ")]}") and (
        right_char.isalnum() or right_char in "([{"
    )


def _ends_paragraph_like(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if re.match(r"^(关键词|关键字|Keywords?)[:：]", stripped, flags=re.IGNORECASE):
        return True
    return bool(re.search(r"[。！？!?\.][\"'”’）)\]]*$", stripped))


def _append_wrapped(lines: List[str], text: str, indent: int) -> None:
    pad = "  " * indent
    wrapped = wrap(
        text,
        width=DOCTREE_WRAP_WIDTH,
        break_long_words=True,
        break_on_hyphens=False,
    )
    if not wrapped:
        lines.append(pad)
        return
    for line in wrapped:
        lines.append(f"{pad}{line}")


def _page_range(node: Any) -> str:
    start = getattr(node, "page_start", None)
    end = getattr(node, "page_end", None)
    if start is None and end is None:
        return "-"
    if start == end or end is None:
        return str(start)
    if start is None:
        return str(end)
    return f"{start}-{end}"


def _compact_id_range(ids: List[str]) -> str:
    ids = [item for item in ids if item]
    if not ids:
        return "-"
    if len(ids) == 1:
        return ids[0]
    return f"{ids[0]}..{ids[-1]}"


def _compact_number_range(values: List[int]) -> str:
    values = [value for value in values if value > 0]
    if not values:
        return "-"
    first = min(values)
    last = max(values)
    if first == last:
        return str(first)
    return f"{first}-{last}"


def _format_compare_report(
    *,
    old_pdf: Path,
    new_pdf: Path,
    old_doc: Any,
    new_doc: Any,
    tree_result: Any,
    flat_sections: Iterable[Any],
    old_sections: Dict[str, Any],
    new_sections: Dict[str, Any],
    block_matches_by_section: Dict[str, List[Any]],
    span_matches_by_block_match: Dict[str, List[Any]],
) -> str:
    flat_sections_list = list(flat_sections)
    all_block_matches = [
        match
        for matches in block_matches_by_section.values()
        for match in matches
    ]
    all_span_matches = [
        match
        for matches in span_matches_by_block_match.values()
        for match in matches
    ]

    lines: List[str] = []
    lines.append("PDF compare test result")
    lines.append("=" * 100)
    lines.append(f"old_pdf: {old_pdf}")
    lines.append(f"new_pdf: {new_pdf}")
    lines.append("")
    lines.append("[Document stats]")
    lines.append(f"- old: {_format_stats(_doc_stats(old_doc))}")
    lines.append(f"- new: {_format_stats(_doc_stats(new_doc))}")
    lines.append("")
    lines.append("[Alignment stats]")
    lines.append(f"- sections: {_format_counter(_status_counter(flat_sections_list))}")
    lines.append(f"- blocks: {_format_counter(_edit_type_counter(all_block_matches))}")
    lines.append(f"- spans: {_format_counter(_edit_type_counter(all_span_matches))}")
    lines.append("")
    lines.append(format_alignment(tree_result))
    lines.append("")
    lines.append("Block and span details")
    lines.append("=" * 100)

    has_details = False
    for sec_align in flat_sections_list:
        status = getattr(sec_align, "status", "")
        old_sid = getattr(sec_align, "old_section_id", None)
        new_sid = getattr(sec_align, "new_section_id", None)
        if status not in {"matched", "renamed", "moved"} or not old_sid or not new_sid:
            continue
        old_sec = old_sections.get(old_sid)
        new_sec = new_sections.get(new_sid)
        if old_sec is None or new_sec is None:
            continue

        sec_key = _section_pair_key(old_sid, new_sid)
        block_matches = block_matches_by_section.get(sec_key, [])
        if not block_matches:
            continue

        has_details = True
        lines.append("")
        lines.append(
            "## Section "
            f"{_one_line(getattr(old_sec, 'title_text', old_sid))} "
            f"-> {_one_line(getattr(new_sec, 'title_text', new_sid))} "
            f"[{status}]"
        )
        for block_match in block_matches:
            lines.append(_format_block_match(block_match))
            span_matches = span_matches_by_block_match.get(str(getattr(block_match, "match_id", "")), [])
            changed_spans = [m for m in span_matches if _edit_value(m) != "match"]
            if changed_spans:
                lines.append("  span changes:")
                for span_match in changed_spans:
                    lines.append(_indent(_format_span_match(span_match), "    "))
            else:
                lines.append("  span changes: none")

    if not has_details:
        lines.append("(no matched sections with block-level details)")
    return "\n".join(lines) + "\n"


def _format_block_match(block_match: Any) -> str:
    edit_type = _edit_value(block_match)
    score = getattr(block_match, "score", None)
    old_ids = getattr(block_match, "old_block_ids", []) or []
    new_ids = getattr(block_match, "new_block_ids", []) or []
    lines = [
        f"- {edit_type.upper()} | old={old_ids or '-'} -> new={new_ids or '-'}"
        + (f" | score={score:.3f}" if isinstance(score, (int, float)) else "")
    ]
    old_text = _one_line(getattr(block_match, "old_text", ""))
    new_text = _one_line(getattr(block_match, "new_text", ""))
    if old_text:
        lines.append(f"  OLD: {old_text}")
    if new_text:
        lines.append(f"  NEW: {new_text}")
    breakdown = getattr(block_match, "score_breakdown", None) or {}
    if breakdown:
        lines.append(f"  scores: {_format_float_map(breakdown)}")
    notes = list(getattr(block_match, "notes", []) or [])
    if notes:
        lines.append(f"  notes: {'; '.join(str(note) for note in notes)}")
    return "\n".join(lines)


def _format_span_match(span_match: Any) -> str:
    edit_type = _edit_value(span_match)
    score = getattr(span_match, "score", None)
    old_ids = getattr(span_match, "old_span_ids", []) or []
    new_ids = getattr(span_match, "new_span_ids", []) or []
    lines = [
        f"- {edit_type.upper()} | old={old_ids or '-'} -> new={new_ids or '-'}"
        + (f" | score={score:.3f}" if isinstance(score, (int, float)) else "")
    ]
    old_text = _one_line(getattr(span_match, "old_text", ""))
    new_text = _one_line(getattr(span_match, "new_text", ""))
    if old_text:
        lines.append(f"  OLD: {old_text}")
    if new_text:
        lines.append(f"  NEW: {new_text}")
    breakdown = getattr(span_match, "score_breakdown", None) or {}
    if breakdown:
        lines.append(f"  scores: {_format_float_map(breakdown)}")
    notes = list(getattr(span_match, "notes", []) or [])
    if notes:
        lines.append(f"  notes: {'; '.join(str(note) for note in notes)}")
    return "\n".join(lines)


def _collect_sections(doc_root: Any) -> Dict[str, Any]:
    section_map: Dict[str, Any] = {}

    def dfs(section: Any) -> None:
        section_id = getattr(section, "section_id", None)
        if section_id:
            section_map[str(section_id)] = section
        for child in getattr(section, "children_sections", []) or []:
            dfs(child)

    for region in getattr(doc_root, "regions", []) or []:
        for section in getattr(region, "children_sections", []) or []:
            dfs(section)
    return section_map


def _collect_blocks(doc_root: Any) -> Dict[str, Any]:
    block_map: Dict[str, Any] = {}

    def add_block(block: Any) -> None:
        block_id = getattr(block, "block_id", None)
        if block_id:
            block_map[str(block_id)] = block

    def dfs(section: Any) -> None:
        for block in getattr(section, "children_blocks", []) or []:
            add_block(block)
        for child in getattr(section, "children_sections", []) or []:
            dfs(child)

    for region in getattr(doc_root, "regions", []) or []:
        for block in getattr(region, "children_blocks", []) or []:
            add_block(block)
        for section in getattr(region, "children_sections", []) or []:
            dfs(section)
    return block_map


def _flatten_section_alignments(tree_alignment_result: Any) -> List[Any]:
    if hasattr(tree_alignment_result, "flatten_sections"):
        return list(tree_alignment_result.flatten_sections())

    out: List[Any] = []

    def dfs(items: Iterable[Any]) -> None:
        for item in items:
            out.append(item)
            dfs(getattr(item, "children", []) or [])

    dfs(getattr(tree_alignment_result, "section_alignments", []) or [])
    return out


def _region_to_dict(region: Any) -> Dict[str, Any]:
    return {
        "region_id": getattr(region, "region_id", ""),
        "region_type": _enum_value(getattr(region, "region_type", "")),
        "order_start": getattr(region, "order_start", None),
        "order_end": getattr(region, "order_end", None),
        "page_start": getattr(region, "page_start", None),
        "page_end": getattr(region, "page_end", None),
        "confidence": getattr(region, "confidence", None),
        "title_hint": getattr(region, "title_hint", None),
        "children_blocks": [_block_to_dict(block) for block in getattr(region, "children_blocks", []) or []],
        "children_sections": [
            _section_to_dict(section)
            for section in getattr(region, "children_sections", []) or []
        ],
    }


def _section_to_dict(section: Any) -> Dict[str, Any]:
    return {
        "section_id": getattr(section, "section_id", ""),
        "title_text": getattr(section, "title_text", ""),
        "level": getattr(section, "level", None),
        "parent_id": getattr(section, "parent_id", None),
        "heading_path": _json_safe(getattr(section, "heading_path", [])),
        "order_index": getattr(section, "order_index", None),
        "number_prefix": getattr(section, "number_prefix", None),
        "page_start": getattr(section, "page_start", None),
        "page_end": getattr(section, "page_end", None),
        "block_start": getattr(section, "block_start", None),
        "block_end": getattr(section, "block_end", None),
        "confidence": getattr(section, "confidence", None),
        "title_style": getattr(section, "title_style", None),
        "title_source": _enum_value(getattr(section, "title_source", "")),
        "children_blocks": [_block_to_dict(block) for block in getattr(section, "children_blocks", []) or []],
        "children_sections": [
            _section_to_dict(child)
            for child in getattr(section, "children_sections", []) or []
        ],
    }


def _block_to_dict(block: Any) -> Dict[str, Any]:
    return {
        "block_id": getattr(block, "block_id", ""),
        "block_type": _enum_value(getattr(block, "block_type", "")),
        "parent_section_id": getattr(block, "parent_section_id", None),
        "text": getattr(block, "text", ""),
        "order_index": getattr(block, "order_index", None),
        "page": getattr(block, "page", None),
        "paragraph_id": getattr(block, "paragraph_id", None),
        "block_index": getattr(block, "block_index", None),
        "bbox": _json_safe(getattr(block, "bbox", None)),
        "confidence": getattr(block, "confidence", None),
        "attach_reason": _enum_value(getattr(block, "attach_reason", "")),
        "object_ref_ids": _json_safe(getattr(block, "object_ref_ids", [])),
        "spans": [_span_to_dict(span) for span in getattr(block, "spans", []) or []],
    }


def _span_to_dict(span: Any) -> Dict[str, Any]:
    return {
        "span_id": getattr(span, "span_id", ""),
        "span_type": _enum_value(getattr(span, "span_type", "")),
        "parent_block_id": getattr(span, "parent_block_id", ""),
        "text": getattr(span, "text", ""),
        "local_index": getattr(span, "local_index", None),
        "char_start": getattr(span, "char_start", None),
        "char_end": getattr(span, "char_end", None),
        "confidence": getattr(span, "confidence", None),
        "split_reason": _enum_value(getattr(span, "split_reason", "")),
    }


def _validate_pdf_path(path: str | Path, name: str) -> Path:
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"{name} does not exist: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"{name} must be a PDF file: {pdf_path}")
    return pdf_path


def _doc_stats(doc_root: Any) -> Dict[str, int]:
    regions = list(getattr(doc_root, "regions", []) or [])
    sections = list(doc_root.all_sections()) if hasattr(doc_root, "all_sections") else []
    blocks = list(doc_root.all_blocks()) if hasattr(doc_root, "all_blocks") else []
    span_count = sum(len(getattr(block, "spans", []) or []) for block in blocks)
    return {
        "regions": len(regions),
        "sections": len(sections),
        "blocks": len(blocks),
        "spans": span_count,
        "pages": int(getattr(doc_root, "page_count", 0) or 0),
    }


def _status_counter(items: Iterable[Any]) -> Counter[str]:
    return Counter(str(getattr(item, "status", "")) for item in items)


def _edit_type_counter(items: Iterable[Any]) -> Counter[str]:
    return Counter(_edit_value(item) for item in items)


def _format_stats(stats: Dict[str, int]) -> str:
    return ", ".join(f"{key}={value}" for key, value in stats.items())


def _format_counter(counter: Counter[str]) -> str:
    if not counter:
        return "none"
    return ", ".join(f"{key}={counter[key]}" for key in sorted(counter))


def _format_float_map(values: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key, value in values.items():
        if isinstance(value, (int, float)):
            parts.append(f"{key}={value:.3f}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def _section_pair_key(old_sid: str, new_sid: str) -> str:
    return f"{old_sid}->{new_sid}"


def _edit_value(match: Any) -> str:
    edit_type = getattr(match, "edit_type", "")
    return str(getattr(edit_type, "value", edit_type) or "")


def _enum_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(_json_safe(k)): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _one_line(text: Any, limit: int = 240) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line if line else line for line in text.splitlines())


def _default_output_dir(old_pdf: Path, new_pdf: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    old_name = _safe_name(old_pdf.stem)
    new_name = _safe_name(new_pdf.stem)
    return DEFAULT_REPORT_ROOT / f"{timestamp}_{old_name}_vs_{new_name}"


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return safe or "pdf"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build doctrees for two PDFs and output their alignment result.",
    )
    parser.add_argument("old_pdf", nargs="?", help="Path to the original PDF. Defaults to OLD_PDF_FILE.")
    parser.add_argument("new_pdf", nargs="?", help="Path to the revised PDF. Defaults to NEW_PDF_FILE.")
    parser.add_argument("--old-pdf", dest="old_pdf_opt", help="Path to the original PDF.")
    parser.add_argument("--new-pdf", dest="new_pdf_opt", help="Path to the revised PDF.")
    parser.add_argument(
        "--output-dir",
        help="Output directory. Defaults to FIXED_OUTPUT_DIR or report/pdf_compare_test/<timestamp>_<old>_vs_<new>.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    old_pdf = args.old_pdf_opt or args.old_pdf or OLD_PDF_FILE
    new_pdf = args.new_pdf_opt or args.new_pdf or NEW_PDF_FILE

    old_pdf_path = _validate_pdf_path(old_pdf, "old_pdf")
    new_pdf_path = _validate_pdf_path(new_pdf, "new_pdf")
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif FIXED_OUTPUT_DIR is not None:
        output_dir = Path(FIXED_OUTPUT_DIR)
    else:
        output_dir = _default_output_dir(old_pdf_path, new_pdf_path)
    outputs = run_pdf_compare_test(old_pdf_path, new_pdf_path, output_dir)

    print("PDF compare test finished.")
    print(f"output_dir: {output_dir}")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
