from __future__ import annotations

"""
多模态输出模块（增强美化版）

增强点：
1. 图片结果完整输出五类：added / removed / modified / moved / matched
2. 文本报告中把内部 relation=delete 显示为 REMOVED
3. export_image_results 默认导出 matched
4. moved 单独导出 moved/
5. 图片与表格文本报告增加逐条明细
6. 表格/图片优先打印描述信息（caption / 编号标题），并补充 heading_path，便于定位
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docx import Document


DISPLAY_RELATION = {
    "add": "ADDED",
    "delete": "REMOVED",
    "modified": "MODIFIED",
    "moved": "MOVED",
    "match": "MATCH",
}


def _norm(text: str) -> str:
    if text is None:
        return ""
    return " ".join(str(text).replace("\u3000", " ").split()).strip()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _safe_name(name: str, max_len: int = 80) -> str:
    name = _norm(name)
    name = re.sub(r'[\\/:*?"<>|]+', '_', name)
    name = name.replace(' ', '_')
    if not name:
        name = 'unnamed'
    return name[:max_len]


def _shorten(text: str, limit: int = 120) -> str:
    text = _norm(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _format_heading_path(obj: Any) -> str:
    hp = getattr(obj, "heading_path", None) or []
    hp = [_norm(x) for x in hp if _norm(x)]
    return " > ".join(hp)


def _guess_ext(image_name: str | None, raw_meta: Dict[str, Any] | None = None) -> str:
    image_name = image_name or ""
    if "." in image_name:
        ext = image_name.rsplit(".", 1)[-1].lower()
        if ext:
            return ext
    if raw_meta:
        ext = raw_meta.get("extension")
        if ext:
            return str(ext).lstrip(".").lower()
    return "bin"


def _extract_docx_image_bytes_by_name(docx_path: str) -> Dict[str, bytes]:
    mapping: Dict[str, bytes] = {}
    doc = Document(docx_path)
    for rel in doc.part.rels.values():
        target = getattr(rel, "target_part", None)
        if target is None:
            continue
        ctype = getattr(target, "content_type", "") or ""
        if not str(ctype).startswith("image/"):
            continue
        partname = str(getattr(target, "partname", ""))
        name = Path(partname).name
        try:
            blob = bytes(target.blob)
        except Exception:
            continue
        if name:
            mapping[name] = blob
    return mapping


def _resolve_image_bytes(img: Any, docx_image_map: Dict[str, bytes]) -> Optional[bytes]:
    raw_meta = getattr(img, "raw_meta", {}) or {}
    img_bytes = raw_meta.get("image_bytes")
    if isinstance(img_bytes, (bytes, bytearray)) and img_bytes:
        return bytes(img_bytes)
    image_name = getattr(img, "image_name", None)
    if image_name:
        image_name = Path(str(image_name)).name
        if image_name in docx_image_map:
            return docx_image_map[image_name]
    return None


def _save_binary(path: Path, data: bytes) -> None:
    _ensure_dir(path.parent)
    with open(path, "wb") as f:
        f.write(data)


def _dump_meta(path: Path, meta: Dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _shape_tuple(table_obj: Any) -> Tuple[int, int]:
    rows = getattr(table_obj, "rows", []) or []
    r = len(rows)
    c = max((len(x) for x in rows), default=0)
    return r, c


def _is_number_like(s: str) -> bool:
    s = _norm(s)
    if not s:
        return False
    return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", s))


def _table_label(table_obj: Any, fallback: str = "unknown") -> str:
    if table_obj is None:
        return fallback
    caption = _norm(getattr(table_obj, "caption", "") or "")
    title_text = _norm(getattr(table_obj, "title_text", "") or "")
    block_text = _norm(getattr(table_obj, "text", "") or "")
    label = caption or title_text or block_text or fallback
    return _shorten(label, 100)


def _image_label(img: Any, fallback: str) -> str:
    if img is None:
        return fallback
    caption = _norm(getattr(img, "caption", "") or "")
    title_text = _norm(getattr(img, "title_text", "") or "")
    name = _norm(getattr(img, "image_name", "") or "")
    raw_meta = getattr(img, "raw_meta", {}) or {}
    alt_text = _norm(raw_meta.get("alt_text", "") or raw_meta.get("title", "") or "")
    label = caption or title_text or alt_text or name or fallback
    return _shorten(label, 100)


def _pair_dir_name(old_label: str | None, new_label: str | None, max_len_each: int = 60) -> str:
    old_part = _shorten(_norm(old_label) or "∅", max_len_each)
    new_part = _shorten(_norm(new_label) or "∅", max_len_each)
    return _safe_name(f"{old_part}   ： {new_part}", max_len=160)


def _formula_label(formula_obj: Any, fallback: str = "unknown") -> str:
    if formula_obj is None:
        return fallback
    txt = _norm(getattr(formula_obj, "text", "") or "")
    return _shorten(txt, 100) or fallback


def classify_table_modified(match: Any, old_table: Any | None, new_table: Any | None) -> Dict[str, Any]:
    details = getattr(match, "details", {}) or {}
    changes = details.get("changes", []) or []
    breakdown = details.get("breakdown", {}) or {}

    old_rows = getattr(old_table, "rows", []) or []
    new_rows = getattr(new_table, "rows", []) or []
    old_r, old_c = _shape_tuple(old_table) if old_table else (0, 0)
    new_r, new_c = _shape_tuple(new_table) if new_table else (0, 0)

    tags: List[str] = []

    if (old_r, old_c) != (new_r, new_c):
        tags.append("结构修改")

    cap_old = _norm(getattr(old_table, "caption", "") if old_table else "")
    cap_new = _norm(getattr(new_table, "caption", "") if new_table else "")
    if cap_old != cap_new:
        tags.append("表题修改")

    header_old = old_rows[0] if old_rows else []
    header_new = new_rows[0] if new_rows else []
    header_changed = False
    max_h = max(len(header_old), len(header_new))
    for j in range(max_h):
        v1 = _norm(header_old[j]) if j < len(header_old) else ""
        v2 = _norm(header_new[j]) if j < len(header_new) else ""
        if v1 != v2:
            header_changed = True
            break
    if header_changed:
        tags.append("表头修改")

    numeric_only = True if changes else False
    text_change = False
    for ch in changes:
        old_v = _norm(ch.get("old", ""))
        new_v = _norm(ch.get("new", ""))
        if not (_is_number_like(old_v) and _is_number_like(new_v)):
            numeric_only = False
        if old_v != new_v and not (_is_number_like(old_v) and _is_number_like(new_v)):
            text_change = True

    if changes and numeric_only:
        tags.append("数值修改")
    elif changes and text_change:
        tags.append("单元格内容修改")

    total_cells = max(old_r * max(old_c, 1), new_r * max(new_c, 1), 1)
    change_ratio = len(changes) / total_cells

    if "结构修改" in tags or change_ratio >= 0.35:
        severity = "重度"
    elif change_ratio >= 0.10 or "表头修改" in tags or "表题修改" in tags:
        severity = "中度"
    else:
        severity = "轻度"

    if not tags:
        tags = ["内容修改"]

    return {
        "tags": tags,
        "severity": severity,
        "change_count": len(changes),
        "change_ratio": round(change_ratio, 4),
        "breakdown": breakdown,
    }


def format_multimodal_text_report(result: Any, old_root: Any, new_root: Any) -> str:
    old_tables = {t.table_id: t for t in (old_root.meta.get("tables", []) or [])}
    new_tables = {t.table_id: t for t in (new_root.meta.get("tables", []) or [])}
    old_images = {i.image_id: i for i in (old_root.meta.get("images", []) or [])}
    new_images = {i.image_id: i for i in (new_root.meta.get("images", []) or [])}
    old_formulas = {f.formula_id: f for f in (old_root.meta.get("formulas", []) or [])}
    new_formulas = {f.formula_id: f for f in (new_root.meta.get("formulas", []) or [])}

    out: List[str] = []
    out.append("多模态对比报告")
    out.append("=" * 88)
    out.append("")

    # ------------------------------------------------------
    # 一、表格
    # ------------------------------------------------------
    out.append("[一、表格对比结果]")
    table_matches = getattr(result, "table_matches", None) or []
    if not table_matches:
        out.append("无表格结果。")
    else:
        for m in table_matches:
            if m.relation == "match":
                old_t = old_tables.get(m.old_id)
                new_t = new_tables.get(m.new_id)
                label = _table_label(old_t or new_t, m.old_id or m.new_id or "unknown")
                path = _format_heading_path(old_t or new_t)
                out.append(f"- MATCH | {label} | score={m.score:.3f}")
                if path:
                    out.append(f"  位置: {path}")

            elif m.relation == "moved":
                old_t = old_tables.get(m.old_id)
                new_t = new_tables.get(m.new_id)
                label = _table_label(old_t or new_t, m.old_id or m.new_id or "unknown")
                old_path = _format_heading_path(old_t)
                new_path = _format_heading_path(new_t)
                out.append(f"- MOVED | {label} | score={m.score:.3f}")
                if old_path or new_path:
                    out.append(f"  OLD位置: {old_path or '-'}")
                    out.append(f"  NEW位置: {new_path or '-'}")

            elif m.relation == "modified":
                old_t = old_tables.get(m.old_id)
                new_t = new_tables.get(m.new_id)
                label = _table_label(old_t or new_t, m.old_id or m.new_id or "unknown")
                path = _format_heading_path(new_t or old_t)
                detail = classify_table_modified(m, old_t, new_t)
                out.append(f"- MODIFIED | {label} | {detail['severity']}修改 | {', '.join(detail['tags'])} | score={m.score:.3f}")
                if path:
                    out.append(f"  位置: {path}")
                out.append(f"  变更单元格数: {detail['change_count']} | 变更比例: {detail['change_ratio']:.3f}")
                changes = (m.details or {}).get("changes", [])[:10]
                for ch in changes:
                    out.append(f"  - cell(r={ch['row']}, c={ch['col']}): '{ch['old']}' -> '{ch['new']}'")

            elif m.relation == "add":
                new_t = new_tables.get(m.new_id)
                label = _table_label(new_t, m.new_id or "unknown")
                path = _format_heading_path(new_t)
                out.append(f"- ADDED | {label}")
                if path:
                    out.append(f"  位置: {path}")

            elif m.relation == "delete":
                old_t = old_tables.get(m.old_id)
                label = _table_label(old_t, m.old_id or "unknown")
                path = _format_heading_path(old_t)
                out.append(f"- REMOVED | {label}")
                if path:
                    out.append(f"  位置: {path}")

    out.append("")

    # ------------------------------------------------------
    # 二、图片
    # ------------------------------------------------------
    out.append("[二、图片对比结果]")
    image_matches = getattr(result, "image_matches", None) or []
    if not image_matches:
        out.append("无图片结果。")
    else:
        order = ["add", "delete", "modified", "moved", "match"]
        stats = {k: 0 for k in order}
        for m in image_matches:
            if m.relation in stats:
                stats[m.relation] += 1

        out.append(
            "统计：" + ", ".join([
                f"added={stats['add']}",
                f"removed={stats['delete']}",
                f"modified={stats['modified']}",
                f"moved={stats['moved']}",
                f"match={stats['match']}",
            ])
        )

        for m in image_matches:
            rel = DISPLAY_RELATION.get(m.relation, str(m.relation).upper())

            if m.relation == "add":
                img = new_images.get(m.new_id)
                label = _image_label(img, m.new_id or "unknown")
                path = _format_heading_path(img)
                out.append(f"- {rel} | {label}")
                if path:
                    out.append(f"  位置: {path}")

            elif m.relation == "delete":
                img = old_images.get(m.old_id)
                label = _image_label(img, m.old_id or "unknown")
                path = _format_heading_path(img)
                out.append(f"- {rel} | {label}")
                if path:
                    out.append(f"  位置: {path}")

            elif m.relation in {"modified", "moved", "match"}:
                old_img = old_images.get(m.old_id)
                new_img = new_images.get(m.new_id)
                old_label = _image_label(old_img, m.old_id or "unknown")
                new_label = _image_label(new_img, m.new_id or "unknown")
                old_path = _format_heading_path(old_img)
                new_path = _format_heading_path(new_img)

                if old_label == new_label:
                    out.append(f"- {rel} | {new_label} | score={m.score:.3f}")
                else:
                    out.append(f"- {rel} | {old_label} -> {new_label} | score={m.score:.3f}")

                if m.relation == "moved":
                    out.append(f"  OLD位置: {old_path or '-'}")
                    out.append(f"  NEW位置: {new_path or '-'}")
                else:
                    path = new_path or old_path
                    if path:
                        out.append(f"  位置: {path}")

    out.append("")

    # ------------------------------------------------------
    # 三、公式
    # ------------------------------------------------------
    out.append("[三、公式对比结果]")
    formula_matches = getattr(result, "formula_matches", None) or []
    if not formula_matches:
        out.append("无公式结果。")
    else:
        for m in formula_matches:
            rel = DISPLAY_RELATION.get(m.relation, str(m.relation).upper())
            if m.relation in {"match", "moved", "modified"}:
                old_f = old_formulas.get(m.old_id)
                new_f = new_formulas.get(m.new_id)
                old_txt = _formula_label(old_f, m.old_id or "unknown")
                new_txt = _formula_label(new_f, m.new_id or "unknown")
                old_path = _format_heading_path(old_f)
                new_path = _format_heading_path(new_f)

                out.append(f"- {rel} | score={m.score:.3f}")
                out.append(f"  OLD: {old_txt}")
                out.append(f"  NEW: {new_txt}")

                if m.relation == "moved":
                    out.append(f"  OLD位置: {old_path or '-'}")
                    out.append(f"  NEW位置: {new_path or '-'}")
                else:
                    path = new_path or old_path
                    if path:
                        out.append(f"  位置: {path}")

            elif m.relation == "add":
                new_f = new_formulas.get(m.new_id)
                txt = _formula_label(new_f, m.new_id or "unknown")
                path = _format_heading_path(new_f)
                out.append(f"- ADDED | {txt}")
                if path:
                    out.append(f"  位置: {path}")

            elif m.relation == "delete":
                old_f = old_formulas.get(m.old_id)
                txt = _formula_label(old_f, m.old_id or "unknown")
                path = _format_heading_path(old_f)
                out.append(f"- REMOVED | {txt}")
                if path:
                    out.append(f"  位置: {path}")

    return "\n".join(out) + "\n"


@dataclass
class ImageExportSummary:
    run_dir: str
    exported_added: int = 0
    exported_removed: int = 0
    exported_modified: int = 0
    exported_moved: int = 0
    exported_matched: int = 0
    missing_bytes: int = 0
    notes: List[str] = field(default_factory=list)

    def __getitem__(self, item: str):
        return getattr(self, item)


def export_image_results(
    result: Any,
    old_root: Any,
    new_root: Any,
    old_docx_path: str,
    new_docx_path: str,
    output_root: str,
    export_matched: bool = True,
) -> ImageExportSummary:
    output_root = Path(output_root)
    run_dir = output_root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    added_dir = run_dir / "added"
    removed_dir = run_dir / "removed"
    modified_dir = run_dir / "modified"
    moved_dir = run_dir / "moved"
    matched_dir = run_dir / "matched"

    for d in [added_dir, removed_dir, modified_dir, moved_dir]:
        _ensure_dir(d)
    if export_matched:
        _ensure_dir(matched_dir)

    old_images = {i.image_id: i for i in (old_root.meta.get("images", []) or [])}
    new_images = {i.image_id: i for i in (new_root.meta.get("images", []) or [])}

    old_docx_image_map = _extract_docx_image_bytes_by_name(old_docx_path)
    new_docx_image_map = _extract_docx_image_bytes_by_name(new_docx_path)

    summary = ImageExportSummary(run_dir=str(run_dir))

    for m in getattr(result, "image_matches", []) or []:
        rel = m.relation

        if rel == "add":
            img = new_images.get(m.new_id)
            if img is None:
                continue
            b = _resolve_image_bytes(img, new_docx_image_map)
            if not b:
                summary.missing_bytes += 1
                summary.notes.append(f"ADD 缺失图片字节: {m.new_id}")
                continue
            ext = _guess_ext(getattr(img, "image_name", None), getattr(img, "raw_meta", None))
            new_label = _image_label(img, m.new_id or "unknown")
            pair_dir = added_dir / _pair_dir_name(None, new_label)
            _ensure_dir(pair_dir)
            img_path = pair_dir / f"new.{ext}"
            meta_path = pair_dir / "meta.json"
            _save_binary(img_path, b)
            _dump_meta(meta_path, {
                "relation": "added",
                "raw_relation": rel,
                "image_id": m.new_id,
                "caption": getattr(img, "caption", None),
                "image_name": getattr(img, "image_name", None),
                "heading_path": getattr(img, "heading_path", None),
                "label": new_label,
                "score": m.score,
                "details": getattr(m, "details", {}),
            })
            summary.exported_added += 1

        elif rel == "delete":
            img = old_images.get(m.old_id)
            if img is None:
                continue
            b = _resolve_image_bytes(img, old_docx_image_map)
            if not b:
                summary.missing_bytes += 1
                summary.notes.append(f"REMOVED 缺失图片字节: {m.old_id}")
                continue
            ext = _guess_ext(getattr(img, "image_name", None), getattr(img, "raw_meta", None))
            old_label = _image_label(img, m.old_id or "unknown")
            pair_dir = removed_dir / _pair_dir_name(old_label, None)
            _ensure_dir(pair_dir)
            img_path = pair_dir / f"old.{ext}"
            meta_path = pair_dir / "meta.json"
            _save_binary(img_path, b)
            _dump_meta(meta_path, {
                "relation": "removed",
                "raw_relation": rel,
                "image_id": m.old_id,
                "caption": getattr(img, "caption", None),
                "image_name": getattr(img, "image_name", None),
                "heading_path": getattr(img, "heading_path", None),
                "label": old_label,
                "score": m.score,
                "details": getattr(m, "details", {}),
            })
            summary.exported_removed += 1

        elif rel in {"modified", "moved"}:
            old_img = old_images.get(m.old_id)
            new_img = new_images.get(m.new_id)
            if old_img is None or new_img is None:
                continue
            old_b = _resolve_image_bytes(old_img, old_docx_image_map)
            new_b = _resolve_image_bytes(new_img, new_docx_image_map)
            base_dir = modified_dir if rel == "modified" else moved_dir
            old_label = _image_label(old_img, m.old_id or "unknown")
            new_label = _image_label(new_img, m.new_id or "unknown")
            pair_dir = base_dir / _pair_dir_name(old_label, new_label)
            _ensure_dir(pair_dir)
            if old_b:
                ext = _guess_ext(getattr(old_img, "image_name", None), getattr(old_img, "raw_meta", None))
                _save_binary(pair_dir / f"old.{ext}", old_b)
            else:
                summary.missing_bytes += 1
                summary.notes.append(f"{rel} 缺失 old 图片字节: {m.old_id}")
            if new_b:
                ext = _guess_ext(getattr(new_img, "image_name", None), getattr(new_img, "raw_meta", None))
                _save_binary(pair_dir / f"new.{ext}", new_b)
            else:
                summary.missing_bytes += 1
                summary.notes.append(f"{rel} 缺失 new 图片字节: {m.new_id}")
            _dump_meta(pair_dir / "meta.json", {
                "relation": rel,
                "old_id": m.old_id,
                "new_id": m.new_id,
                "score": m.score,
                "old_caption": getattr(old_img, "caption", None),
                "new_caption": getattr(new_img, "caption", None),
                "old_name": getattr(old_img, "image_name", None),
                "new_name": getattr(new_img, "image_name", None),
                "old_heading_path": getattr(old_img, "heading_path", None),
                "new_heading_path": getattr(new_img, "heading_path", None),
                "old_label": old_label,
                "new_label": new_label,
                "details": getattr(m, "details", {}),
            })
            if rel == "modified":
                summary.exported_modified += 1
            else:
                summary.exported_moved += 1

        elif rel == "match" and export_matched:
            old_img = old_images.get(m.old_id)
            new_img = new_images.get(m.new_id)
            img = new_img or old_img
            if img is None:
                continue
            b = _resolve_image_bytes(img, new_docx_image_map if new_img else old_docx_image_map)
            if not b:
                summary.missing_bytes += 1
                summary.notes.append(f"MATCH 缺失图片字节: {m.new_id or m.old_id}")
                continue
            ext = _guess_ext(getattr(img, "image_name", None), getattr(img, "raw_meta", None))
            old_label = _image_label(old_img, m.old_id or "unknown") if old_img else None
            new_label = _image_label(new_img, m.new_id or "unknown") if new_img else None
            pair_dir = matched_dir / _pair_dir_name(old_label, new_label)
            _ensure_dir(pair_dir)
            img_path = pair_dir / f"match.{ext}"
            meta_path = pair_dir / "meta.json"
            _save_binary(img_path, b)
            _dump_meta(meta_path, {
                "relation": "match",
                "old_id": m.old_id,
                "new_id": m.new_id,
                "caption": getattr(img, "caption", None),
                "image_name": getattr(img, "image_name", None),
                "heading_path": getattr(img, "heading_path", None),
                "label": _image_label(img, m.new_id or m.old_id or "unknown"),
                "old_label": old_label,
                "new_label": new_label,
                "score": m.score,
                "details": getattr(m, "details", {}),
            })
            summary.exported_matched += 1

    return summary