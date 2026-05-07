from __future__ import annotations

from layout_tree_inducer import reconstruct_paragraph_items
from document_tree_builder import normalize_text


def test_reconstruct_paragraph_items_merges_visual_text_lines() -> None:
    raw_items = [
        _line("精准施肥是提高作物产量", idx=0, x0=114, y0=100, y1=112),
        _line("与资源利用效率的关键。", idx=1, x0=90, y0=121, y1=133),
        _line("第二段重新开始。", idx=2, x0=114, y0=160, y1=172),
    ]

    items = reconstruct_paragraph_items(
        raw_items,
        body_font_size=12.0,
        normalize_text=normalize_text,
        is_caption_like=lambda text: text.startswith("Figure"),
    )

    assert len(items) == 2
    assert items[0]["text"] == "精准施肥是提高作物产量与资源利用效率的关键。"
    assert items[0]["layout_merged_line_count"] == 2
    assert items[1]["text"] == "第二段重新开始。"


def test_reconstruct_paragraph_items_keeps_heading_and_object_boundaries() -> None:
    raw_items = [
        _line("1 Introduction", idx=0, x0=90, y0=80, y1=100, font_size=15, heading=True),
        _line("This paragraph is split across", idx=1, x0=114, y0=130, y1=142),
        _image(idx=2, y0=160, y1=220),
        _line("visual lines after the image.", idx=3, x0=90, y0=240, y1=252),
    ]

    items = reconstruct_paragraph_items(
        raw_items,
        body_font_size=12.0,
        normalize_text=normalize_text,
        is_caption_like=lambda text: text.startswith("Figure"),
    )

    assert [item["kind"] for item in items] == ["paragraph", "paragraph", "image", "paragraph"]
    assert items[0]["text"] == "1 Introduction"
    assert items[1]["text"] == "This paragraph is split across"
    assert items[3]["text"] == "visual lines after the image."


def _line(
    text: str,
    *,
    idx: int,
    x0: float,
    y0: float,
    y1: float,
    font_size: float = 12.0,
    heading: bool = False,
) -> dict:
    return {
        "kind": "paragraph",
        "text": text,
        "raw_text": text,
        "full_text": text,
        "page": 1,
        "bbox": (x0, y0, 505.0, y1),
        "font_size": font_size,
        "bold_ratio": 0.0,
        "block_index": idx,
        "paragraph_id": idx,
        "style_name": "fixture",
        "heading_candidate": {"title_text": text} if heading else None,
        "is_title_candidate": False,
    }


def _image(*, idx: int, y0: float, y1: float) -> dict:
    return {
        "kind": "image",
        "text": "image.png",
        "raw_text": "image.png",
        "page": 1,
        "bbox": (90.0, y0, 505.0, y1),
        "font_size": 0.0,
        "bold_ratio": 0.0,
        "block_index": idx,
        "paragraph_id": idx,
        "style_name": "fixture",
        "images": [{"image_name": "image.png"}],
        "heading_candidate": None,
        "is_title_candidate": False,
    }
