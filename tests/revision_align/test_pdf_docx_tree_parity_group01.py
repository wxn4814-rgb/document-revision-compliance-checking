from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from document_tree_builder import build_document_tree, normalize_text


GROUP_01 = Path(__file__).resolve().parents[2] / "docs" / "multimodal_testset_20groups" / "group_01"


@pytest.mark.parametrize("stem", ["original", "revised"])
def test_group01_pdf_tree_matches_docx_structure(stem: str) -> None:
    docx_tree = build_document_tree(str(GROUP_01 / f"{stem}.docx"))
    pdf_tree = build_document_tree(str(GROUP_01 / f"{stem}.pdf"))

    assert pdf_tree.title == docx_tree.title
    assert len(pdf_tree.all_sections()) == len(docx_tree.all_sections())

    pdf_section_titles = [_canonical_heading(section.title_text) for section in pdf_tree.all_sections()]
    for section in docx_tree.all_sections():
        docx_title = _canonical_heading(section.title_text)
        assert _best_ratio(docx_title, pdf_section_titles) >= 0.9, section.title_text

    docx_blocks = docx_tree.all_blocks()
    pdf_blocks = pdf_tree.all_blocks()
    block_ratio = len(pdf_blocks) / max(1, len(docx_blocks))
    assert 0.85 <= block_ratio <= 1.10

    assert len(pdf_tree.meta.get("images", [])) == len(docx_tree.meta.get("images", []))
    assert _table_shapes(pdf_tree) == _table_shapes(docx_tree)
    if stem == "original":
        assert "初始校准配置𝑔∈{1,…,𝐺}" in _all_block_text(pdf_tree)
    if stem == "revised":
        assert "校准参数𝜃₁" in _all_block_text(pdf_tree)
        assert "模拟数据集𝑆₁" in _all_block_text(pdf_tree)
    for docx_table, pdf_table in zip(docx_tree.meta.get("tables", []), pdf_tree.meta.get("tables", [])):
        assert SequenceMatcher(
            None,
            _canonical_text(_table_text(docx_table)),
            _canonical_text(_table_text(pdf_table)),
        ).ratio() >= 0.80

    docx_text_blocks = [
        _canonical_text(block.text)
        for block in docx_blocks
        if block.block_type.value not in {"image", "table", "formula"} and len(_canonical_text(block.text)) >= 12
    ]
    pdf_text_blocks = [
        _canonical_text(block.text)
        for block in pdf_blocks
        if block.block_type.value not in {"image", "formula"} and len(_canonical_text(block.text)) >= 12
    ]
    covered = sum(1 for text in docx_text_blocks if _text_is_covered(text, pdf_text_blocks))
    assert covered / max(1, len(docx_text_blocks)) >= 0.72


def _canonical_heading(text: str) -> str:
    text = _squash(text)
    text = re.sub(r"^(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)[.．、]?", "", text)
    return text


def _canonical_text(text: str) -> str:
    text = re.sub(r"\[FORMULA_\d+:[^\]]+\]", "□", normalize_text(text or ""))
    text = re.sub(r"[A-Za-z]_[A-Za-z0-9]+(?:\^[A-Za-z0-9]+)?", "□", text)
    text = re.sub(r"\s+", "", text)
    return text


def _table_shapes(tree) -> list[tuple[int, int]]:
    return [
        (len(table.rows), max((len(row) for row in table.rows), default=0))
        for table in tree.meta.get("tables", [])
    ]


def _table_text(table) -> str:
    return "\n".join(" | ".join(row) for row in table.rows)


def _all_block_text(tree) -> str:
    return "\n".join(block.text for block in tree.all_blocks())


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", normalize_text(text or ""))


def _best_ratio(text: str, candidates: list[str]) -> float:
    return max((SequenceMatcher(None, text, item).ratio() for item in candidates), default=0.0)


def _text_is_covered(text: str, candidates: list[str]) -> bool:
    if any(text[:80] and text[:80] in item for item in candidates):
        return True
    return _best_ratio(text[:260], [item[:260] for item in candidates]) >= 0.66
