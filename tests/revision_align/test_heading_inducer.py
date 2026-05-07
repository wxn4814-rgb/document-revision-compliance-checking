from __future__ import annotations

import re

import heading_inducer
from document_tree_builder import normalize_text
from document_tree_nodes import RegionType, TitleSource


def test_infer_heading_levels_uses_numbering_and_forward_inference() -> None:
    candidates = [
        {"title_text": "Methods", "style_level": 1, "numbered_level": None, "is_major": False},
        {"title_text": "2.1 Calibration", "style_level": None, "numbered_level": 2, "is_major": False},
        {"title_text": "2.1.1 Details", "style_level": None, "numbered_level": 3, "is_major": False},
    ]

    heading_inducer.infer_heading_levels(candidates)

    assert [item["final_level"] for item in candidates] == [1, 2, 3]
    assert candidates[0]["title_source"] == TitleSource.FORWARD_INFERENCE


def test_find_doc_title_merges_adjacent_title_lines() -> None:
    raw_items = [
        _item("Bound the Risk, Gate the Bias", 0, is_title=True, font_size=14.0),
        _item("Self-Fitting Error", 1, is_title=True, font_size=14.0),
        _item("Abstract", 2, heading=True, font_size=15.0),
    ]

    title, title_idx = heading_inducer.find_doc_title(raw_items, normalize_text=normalize_text)

    assert title == "Bound the Risk, Gate the Bias Self-Fitting Error"
    assert title_idx == 1


def test_assign_regions_splits_cover_body_and_appendix() -> None:
    raw_items = [
        _item("Paper Title", 0, is_title=True, font_size=16.0),
        _item("Abstract", 1, heading=True, number_level=1),
        _item("Abstract body paragraph", 2),
        _item("Appendix A Extra", 3, heading=True, number_level=1),
        _item("Appendix paragraph", 4),
    ]

    regions = heading_inducer.assign_regions(
        raw_items,
        normalize_text=normalize_text,
        toc_anchor_re=re.compile(r"^(contents?)$", re.I),
        toc_entry_re=re.compile(r"^\d+\s+\S+"),
        appendix_re=re.compile(r"^Appendix\b", re.I),
    )

    assert regions[0] == RegionType.COVER
    assert regions[1] == RegionType.BODY
    assert regions[2] == RegionType.BODY
    assert regions[3] == RegionType.APPENDIX
    assert regions[4] == RegionType.APPENDIX


def _item(
    text: str,
    block_index: int,
    *,
    is_title: bool = False,
    heading: bool = False,
    number_level: int | None = 1,
    font_size: float = 12.0,
) -> dict:
    heading_candidate = None
    if heading:
        heading_candidate = {
            "title_text": text,
            "style_level": number_level,
            "numbered_level": number_level,
            "is_major": number_level == 1,
        }
    return {
        "kind": "paragraph",
        "text": text,
        "page": 1,
        "font_size": font_size,
        "style_name": "",
        "block_index": block_index,
        "heading_candidate": heading_candidate,
        "is_title_candidate": is_title,
    }
