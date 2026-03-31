from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import re
import difflib


SECTION_PRIORITY = {"deleted": 100, "added": 95, "moved": 92, "renamed": 90, "matched": 10}
BLOCK_PRIORITY = {"delete": 100, "add": 95, "regroup": 92, "merge": 90, "split": 90, "rewrite": 85, "move": 80, "match": 10}
SPAN_PRIORITY = BLOCK_PRIORITY.copy()


def _norm(text: str) -> str:
    text = (text or "").replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def _safe_score(score: Optional[float]) -> str:
    return f"{score:.3f}" if score is not None else "-"


def _window_shape(old_ids, new_ids) -> str:
    old_n = len(old_ids or [])
    new_n = len(new_ids or [])
    return f"{old_n}→{new_n}"


def _shorten(text: str, limit: int = 160) -> str:
    text = _norm(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def classify_rewrite_severity(old_text: str, new_text: str, score: Optional[float], level: str) -> str:
    old_len = len(_norm(old_text))
    new_len = len(_norm(new_text))
    max_len = max(old_len, new_len, 1)
    len_gap = abs(old_len - new_len) / max_len
    sim = _sim(old_text, new_text)
    model_score = 1.0 if score is None else score
    fusion = 0.70 * sim + 0.20 * model_score + 0.10 * (1 - len_gap)

    if level == "span":
        if fusion >= 0.93 and len_gap <= 0.12:
            return "轻度"
        if fusion >= 0.78 and len_gap <= 0.35:
            return "中度"
        return "重度"

    if fusion >= 0.92 and len_gap <= 0.15:
        return "轻度"
    if fusion >= 0.76 and len_gap <= 0.40:
        return "中度"
    return "重度"


@dataclass
class ReportSpanChange:
    relation: str
    score: Optional[float]
    old_text: str
    new_text: str
    severity: Optional[str] = None
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReportBlockChange:
    relation: str
    score: Optional[float]
    old_text: str
    new_text: str
    severity: Optional[str] = None
    spans: List[ReportSpanChange] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReportSectionChange:
    relation: str
    old_title: str
    new_title: str
    score: Optional[float]
    path_old: str = ""
    path_new: str = ""
    blocks: List[ReportBlockChange] = field(default_factory=list)
    children: List["ReportSectionChange"] = field(default_factory=list)


def _flatten_section_alignments(section_alignments):
    out = []

    def dfs(items):
        for item in items:
            out.append(item)
            ch = getattr(item, "children", None) or []
            dfs(ch)

    dfs(section_alignments)
    return out


def _format_block_line(rel: str, bm: Any, score: Optional[float], old_text: str, new_text: str, bidx: int) -> List[str]:
    lines: List[str] = []

    if rel == "rewrite":
        sev = classify_rewrite_severity(old_text, new_text, score, "block")
        lines.append(f"  [Block-{bidx}] 改写 | {_window_shape(getattr(bm, 'old_block_ids', []), getattr(bm, 'new_block_ids', []))} | {sev} | score={_safe_score(score)}")
        lines.append(f"    OLD: {old_text}")
        lines.append(f"    NEW: {new_text}")
    elif rel == "split":
        shape = _window_shape(getattr(bm, "old_block_ids", []), getattr(bm, "new_block_ids", []))
        lines.append(f"  [Block-{bidx}] 拆分 | {shape} | score={_safe_score(score)}")
        lines.append(f"    OLD: {old_text}")
        lines.append(f"    NEW: {new_text}")
    elif rel == "merge":
        shape = _window_shape(getattr(bm, "old_block_ids", []), getattr(bm, "new_block_ids", []))
        lines.append(f"  [Block-{bidx}] 合并 | {shape} | score={_safe_score(score)}")
        lines.append(f"    OLD: {old_text}")
        lines.append(f"    NEW: {new_text}")
    elif rel == "regroup":
        shape = _window_shape(getattr(bm, "old_block_ids", []), getattr(bm, "new_block_ids", []))
        lines.append(f"  [Block-{bidx}] 重组 | {shape} | score={_safe_score(score)}")
        lines.append(f"    OLD: {old_text}")
        lines.append(f"    NEW: {new_text}")
    elif rel == "move":
        shape = _window_shape(getattr(bm, "old_block_ids", []), getattr(bm, "new_block_ids", []))
        lines.append(f"  [Block-{bidx}] 移动 | {shape} | score={_safe_score(score)}")
        lines.append(f"    OLD: {old_text}")
        lines.append(f"    NEW: {new_text}")
    elif rel == "add":
        lines.append(f"  [Block-{bidx}] 新增")
        lines.append(f"    NEW: {new_text}")
    elif rel == "delete":
        lines.append(f"  [Block-{bidx}] 删除")
        lines.append(f"    OLD: {old_text}")

    return lines


def _format_span_line(srel: str, sm: Any, sscore: Optional[float], sold: str, snew: str, sidx: int) -> List[str]:
    lines: List[str] = []

    if srel == "rewrite":
        sev = classify_rewrite_severity(sold, snew, sscore, "span")
        lines.append(f"    [Span-{sidx}] 改写 | {_window_shape(getattr(sm, 'old_span_ids', []), getattr(sm, 'new_span_ids', []))} | {sev} | score={_safe_score(sscore)}")
        lines.append(f"      OLD: {sold}")
        lines.append(f"      NEW: {snew}")
    elif srel == "split":
        shape = _window_shape(getattr(sm, "old_span_ids", []), getattr(sm, "new_span_ids", []))
        lines.append(f"    [Span-{sidx}] 拆分 | {shape} | score={_safe_score(sscore)}")
        lines.append(f"      OLD: {sold}")
        lines.append(f"      NEW: {snew}")
    elif srel == "merge":
        shape = _window_shape(getattr(sm, "old_span_ids", []), getattr(sm, "new_span_ids", []))
        lines.append(f"    [Span-{sidx}] 合并 | {shape} | score={_safe_score(sscore)}")
        lines.append(f"      OLD: {sold}")
        lines.append(f"      NEW: {snew}")
    elif srel == "regroup":
        shape = _window_shape(getattr(sm, "old_span_ids", []), getattr(sm, "new_span_ids", []))
        lines.append(f"    [Span-{sidx}] 重组 | {shape} | score={_safe_score(sscore)}")
        lines.append(f"      OLD: {sold}")
        lines.append(f"      NEW: {snew}")
    elif srel == "add":
        lines.append(f"    [Span-{sidx}] 新增")
        lines.append(f"      NEW: {snew}")
    elif srel == "delete":
        lines.append(f"    [Span-{sidx}] 删除")
        lines.append(f"      OLD: {sold}")

    return lines


def build_text_change_report_from_structured(
    tree_alignment_result,
    block_matches_by_section: Dict[str, list],
    span_matches_by_blockpair: Dict[str, list]
) -> str:
    lines: List[str] = []
    lines.append("文本修改报告")
    lines.append("=" * 88)
    lines.append("说明：Section > Block > Span；Rewrite 细分为 轻度 / 中度 / 重度。")
    lines.append("")

    flat_sections = _flatten_section_alignments(getattr(tree_alignment_result, "section_alignments", []))

    # ------------------------------------------------------------------
    # 一、Section 层
    # ------------------------------------------------------------------
    lines.append("[一、Section 层变化]")
    any_section = False
    for sec in flat_sections:
        status = getattr(sec, "status", "")
        if status == "matched":
            continue

        any_section = True
        old_title = getattr(sec, "old_title", "") or ""
        new_title = getattr(sec, "new_title", "") or ""
        score = getattr(sec, "score", None)

        if status == "renamed":
            lines.append(f"- 改名：{old_title}  ->  {new_title} | score={_safe_score(score)}")
        elif status == "moved":
            lines.append(f"- 移动：{old_title}  ->  {new_title} | score={_safe_score(score)}")
        elif status == "deleted":
            lines.append(f"- 删除：{old_title}")
        elif status == "added":
            lines.append(f"- 新增：{new_title}")

    if not any_section:
        lines.append("无 Section 层显著变化。")

    # ------------------------------------------------------------------
    # 二、Block / Span 层
    # ------------------------------------------------------------------
    lines.append("")
    lines.append("[二、Block / Span 层变化]")

    any_block = False
    for sec in flat_sections:
        status = getattr(sec, "status", "")
        if status not in {"matched", "renamed", "moved"}:
            continue

        sec_key = f"{getattr(sec, 'old_section_id', '')}->{getattr(sec, 'new_section_id', '')}"
        block_matches = block_matches_by_section.get(sec_key, [])

        interesting_blocks = []
        for bm in block_matches:
            rel = getattr(getattr(bm, "edit_type", None), "value", None) or getattr(bm, "edit_type", "")
            rel = str(rel).lower()
            if rel == "match":
                continue
            interesting_blocks.append((rel, bm))

        if not interesting_blocks:
            continue

        any_block = True
        sec_old = getattr(sec, "old_title", "") or "∅"
        sec_new = getattr(sec, "new_title", "") or "∅"

        lines.append("")
        lines.append("─" * 88)
        lines.append(f"[Section] {sec_old}  ->  {sec_new}")
        lines.append("─" * 88)

        for bidx, (rel, bm) in enumerate(interesting_blocks, 1):
            old_text = _shorten(getattr(bm, "old_text", ""))
            new_text = _shorten(getattr(bm, "new_text", ""))
            score = getattr(bm, "score", None)

            lines.extend(_format_block_line(rel, bm, score, old_text, new_text, bidx))

            pair_key = ",".join(getattr(bm, "old_block_ids", [])) + "->" + ",".join(getattr(bm, "new_block_ids", []))
            span_matches = span_matches_by_blockpair.get(pair_key, [])

            interesting_spans = []
            for sm in span_matches:
                srel = getattr(getattr(sm, "edit_type", None), "value", None) or getattr(sm, "edit_type", "")
                srel = str(srel).lower()
                if srel == "match":
                    continue

                sold = _norm(getattr(sm, "old_text", ""))
                snew = _norm(getattr(sm, "new_text", ""))
                if max(len(sold), len(snew)) <= 1:
                    continue

                interesting_spans.append((srel, sm))

            if interesting_spans:
                lines.append("    Span细节：")
                for sidx, (srel, sm) in enumerate(interesting_spans, 1):
                    sold = _shorten(getattr(sm, "old_text", ""), limit=140)
                    snew = _shorten(getattr(sm, "new_text", ""), limit=140)
                    sscore = getattr(sm, "score", None)
                    lines.extend(_format_span_line(srel, sm, sscore, sold, snew, sidx))

            lines.append("")

    if not any_block:
        lines.append("无 Block / Span 层显著变化。")

    return "\n".join(lines) + "\n"