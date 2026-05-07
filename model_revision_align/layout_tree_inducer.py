from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

BBox = Tuple[float, float, float, float]
NormalizeText = Callable[[str], str]
CaptionPredicate = Callable[[str], bool]


@dataclass(frozen=True)
class LayoutItem:
    """Source-neutral layout atom used before building the canonical document tree."""

    kind: str
    text: str
    raw_text: str
    page: Optional[int]
    bbox: Optional[BBox]
    font_size: float = 0.0
    bold_ratio: float = 0.0
    block_index: int = 0
    paragraph_id: int = 0
    style_name: str = ""
    is_heading: bool = False
    is_title: bool = False
    payload: Dict[str, object] = field(default_factory=dict)


def raw_item_to_layout(item: dict) -> LayoutItem:
    return LayoutItem(
        kind=str(item.get("kind") or "paragraph"),
        text=str(item.get("text") or ""),
        raw_text=str(item.get("raw_text") or item.get("text") or ""),
        page=int(item["page"]) if item.get("page") is not None else None,
        bbox=_coerce_bbox(item.get("bbox")),
        font_size=float(item.get("font_size", 0.0) or 0.0),
        bold_ratio=float(item.get("bold_ratio", 0.0) or 0.0),
        block_index=int(item.get("block_index", 0) or 0),
        paragraph_id=int(item.get("paragraph_id", 0) or 0),
        style_name=str(item.get("style_name") or ""),
        is_heading=bool(item.get("heading_candidate")),
        is_title=bool(item.get("is_title_candidate")),
        payload=dict(item),
    )


def reconstruct_paragraph_items(
    raw_items: List[dict],
    *,
    body_font_size: float,
    normalize_text: NormalizeText,
    is_caption_like: CaptionPredicate,
    text_kind: str = "paragraph",
) -> List[dict]:
    """Merge visual text lines into paragraph-level raw items.

    The algorithm only uses source-neutral layout signals: object kind, text, page,
    bounding box, font size, bold ratio, heading/title flags, and indentation.
    """

    if not raw_items:
        return []

    items = [raw_item_to_layout(item) for item in raw_items]
    page_lefts = _page_body_lefts(items, body_font_size=body_font_size, text_kind=text_kind)
    merged: List[dict] = []
    group: List[LayoutItem] = []

    def flush() -> None:
        if not group:
            return
        merged.append(
            _merge_item_group(
                group,
                paragraph_id=len(merged),
                block_index=len(merged),
                normalize_text=normalize_text,
            )
        )
        group.clear()

    for item in items:
        if not group:
            group.append(item)
            continue
        if _should_merge_visual_lines(
            group[-1],
            item,
            body_font_size=body_font_size,
            page_lefts=page_lefts,
            normalize_text=normalize_text,
            is_caption_like=is_caption_like,
            text_kind=text_kind,
        ):
            group.append(item)
        else:
            flush()
            group.append(item)
    flush()
    return merged


def _coerce_bbox(value: object) -> Optional[BBox]:
    if not value:
        return None
    try:
        values = list(value)  # type: ignore[arg-type]
    except TypeError:
        return None
    if len(values) != 4:
        return None
    try:
        return tuple(float(item) for item in values)  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _bbox_union(items: List[LayoutItem]) -> Optional[BBox]:
    boxes = [item.bbox for item in items if item.bbox is not None]
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _line_left(item: LayoutItem) -> float:
    return item.bbox[0] if item.bbox else 0.0


def _line_top(item: LayoutItem) -> float:
    return item.bbox[1] if item.bbox else 0.0


def _line_bottom(item: LayoutItem) -> float:
    return item.bbox[3] if item.bbox else 0.0


def _is_close_font(item: LayoutItem, body_font_size: float, tolerance: float = 1.5) -> bool:
    return item.font_size > 0 and (not body_font_size or abs(item.font_size - body_font_size) <= tolerance)


def _terminal_text(text: str, normalize_text: NormalizeText) -> bool:
    text = normalize_text(text)
    return bool(text) and text[-1] in "。！？；;.!?：:"


def _join_text_parts(parts: List[str], normalize_text: NormalizeText) -> str:
    def cjk(ch: str) -> bool:
        return "\u4e00" <= ch <= "\u9fff"

    out = ""
    for part in [normalize_text(part) for part in parts if normalize_text(part)]:
        if not out:
            out = part
            continue
        if out.endswith("-") and part[:1].islower():
            out = out[:-1] + part
        elif out[-1:] and part[:1] and (cjk(out[-1]) or cjk(part[0])):
            out += part
        else:
            out += " " + part
    return normalize_text(out)


def _page_body_lefts(items: List[LayoutItem], *, body_font_size: float, text_kind: str) -> Dict[int, float]:
    page_left_values: Dict[int, List[float]] = {}
    all_left_values: List[float] = []
    for item in items:
        if item.kind != text_kind or not item.text:
            continue
        if not _is_close_font(item, body_font_size):
            continue
        if item.is_heading or item.is_title:
            continue
        left = _line_left(item)
        if left <= 0:
            continue
        page = int(item.page or 0)
        page_left_values.setdefault(page, []).append(left)
        all_left_values.append(left)

    default_left = min(all_left_values) if all_left_values else 0.0
    out = {page: min(values) if values else default_left for page, values in page_left_values.items()}
    out[0] = default_left
    return out


def _line_starts_new_paragraph(item: LayoutItem, page_lefts: Dict[int, float]) -> bool:
    page = int(item.page or 0)
    left_margin = page_lefts.get(page, page_lefts.get(0, 0.0))
    return left_margin > 0 and _line_left(item) >= left_margin + 14.0


def _is_small_caption_line(
    item: LayoutItem,
    *,
    body_font_size: float,
    normalize_text: NormalizeText,
    is_caption_like: CaptionPredicate,
) -> bool:
    text = normalize_text(item.text)
    if not text:
        return False
    if is_caption_like(text):
        return True
    return bool(body_font_size and item.font_size > 0 and item.font_size <= body_font_size - 2.0)


def _should_merge_visual_lines(
    prev: LayoutItem,
    cur: LayoutItem,
    *,
    body_font_size: float,
    page_lefts: Dict[int, float],
    normalize_text: NormalizeText,
    is_caption_like: CaptionPredicate,
    text_kind: str,
) -> bool:
    if prev.kind != text_kind or cur.kind != text_kind:
        return False
    if not prev.text or not cur.text:
        return False

    if prev.is_title or cur.is_title:
        return (
            prev.is_title
            and cur.is_title
            and prev.page == cur.page
            and abs(prev.font_size - cur.font_size) <= 1.5
        )

    if prev.is_heading or cur.is_heading:
        return False

    prev_caption = _is_small_caption_line(
        prev,
        body_font_size=body_font_size,
        normalize_text=normalize_text,
        is_caption_like=is_caption_like,
    )
    cur_caption = _is_small_caption_line(
        cur,
        body_font_size=body_font_size,
        normalize_text=normalize_text,
        is_caption_like=is_caption_like,
    )
    if prev_caption or cur_caption:
        return (
            prev_caption
            and cur_caption
            and prev.page == cur.page
            and abs(prev.font_size - cur.font_size) <= 1.0
        )

    if not (_is_close_font(prev, body_font_size) and _is_close_font(cur, body_font_size)):
        return False

    prev_page = int(prev.page or 0)
    cur_page = int(cur.page or 0)
    same_page = prev_page == cur_page
    next_page = prev_page > 0 and cur_page == prev_page + 1
    if not same_page and not next_page:
        return False

    if _line_starts_new_paragraph(cur, page_lefts):
        if _terminal_text(prev.text, normalize_text):
            return False
        if same_page and (_line_top(cur) - _line_bottom(prev)) >= 12.0:
            return False

    if same_page and (_line_top(cur) - _line_bottom(prev)) >= 24.0:
        return False
    if next_page and _line_starts_new_paragraph(cur, page_lefts):
        return False
    return True


def _merge_item_group(
    group: List[LayoutItem],
    *,
    paragraph_id: int,
    block_index: int,
    normalize_text: NormalizeText,
) -> dict:
    item = dict(group[0].payload)
    if len(group) > 1:
        texts = [part.text for part in group]
        raw_texts = [part.raw_text or part.text for part in group]
        item["raw_text"] = _join_text_parts(raw_texts, normalize_text)
        item["text"] = _join_text_parts(texts, normalize_text)
        item["full_text"] = item["text"]
        item["bbox"] = _bbox_union(group)
        item["font_size"] = max(part.font_size for part in group)
        total_chars = sum(max(1, len(part.text)) for part in group)
        item["bold_ratio"] = sum(part.bold_ratio * max(1, len(part.text)) for part in group) / total_chars
        item["layout_merged_line_count"] = len(group)
        item["layout_merged_block_indices"] = [part.block_index for part in group]

    item["paragraph_id"] = paragraph_id
    item["block_index"] = block_index
    item["heading_candidate"] = None
    item["is_title_candidate"] = False
    return item
