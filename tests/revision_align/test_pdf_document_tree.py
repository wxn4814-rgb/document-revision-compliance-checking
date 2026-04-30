from __future__ import annotations

import shutil
import time
import uuid
import gc
from pathlib import Path

import pytest

from document_tree_builder import build_document_tree
from document_tree_nodes import SourceType
from section_aligner import align_document_trees
from scripts.revision_align.run_pdf_compare_test import run_pdf_compare_test


fitz = pytest.importorskip("fitz")


@pytest.fixture()
def pdf_tmp_dir():
    base = Path(__file__).resolve().parent / ".tmp_pdf_document_tree"
    base.mkdir(parents=True, exist_ok=True)
    for child in base.iterdir():
        if child.is_dir():
            _rmtree_retry(child)
    run_dir = base / uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield run_dir
    finally:
        _rmtree_retry(run_dir)


def _rmtree_retry(path: Path) -> None:
    for attempt in range(10):
        try:
            gc.collect()
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except (OSError, PermissionError):
            if attempt == 9:
                return
            time.sleep(0.25)


def _write_sample_pdf(path, body_sentence: str) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Sample Revision Audit Paper", fontsize=18)
    page.insert_text((72, 118), "1 Introduction", fontsize=15)
    page.insert_text((72, 148), "This paragraph introduces the work.", fontsize=11)
    page.insert_text((72, 190), "1.1 Motivation", fontsize=13)
    page.insert_text((72, 220), body_sentence, fontsize=11)
    doc.save(str(path))
    doc.close()


def _write_plain_pdf(path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "This PDF has no explicit section heading.", fontsize=11)
    page.insert_text((72, 104), "The fallback section should still expose blocks to alignment.", fontsize=11)
    doc.save(str(path))
    doc.close()


def test_pdf_build_document_tree_extracts_sections_blocks_and_spans(pdf_tmp_dir):
    pdf_path = pdf_tmp_dir / "sample.pdf"
    _write_sample_pdf(pdf_path, "The motivation paragraph explains why revision evidence matters.")

    root = build_document_tree(str(pdf_path))

    assert root.source_type == SourceType.PDF
    assert root.page_count == 1
    assert root.title == "Sample Revision Audit Paper"

    section_titles = [section.title_text for section in root.all_sections()]
    assert "1 Introduction" in section_titles
    assert "1.1 Motivation" in section_titles

    blocks = root.all_blocks()
    assert any("motivation paragraph" in block.text for block in blocks)
    assert any(block.spans for block in blocks)


def test_pdf_document_tree_can_enter_section_alignment(pdf_tmp_dir):
    old_pdf = pdf_tmp_dir / "old.pdf"
    new_pdf = pdf_tmp_dir / "new.pdf"
    _write_sample_pdf(old_pdf, "The motivation paragraph explains why revision evidence matters.")
    _write_sample_pdf(new_pdf, "The motivation paragraph explains why location evidence matters.")

    old_tree = build_document_tree(str(old_pdf))
    new_tree = build_document_tree(str(new_pdf))
    result = align_document_trees(old_tree, new_tree)

    assert result.section_alignments


def test_pdf_without_headings_gets_fallback_body_section(pdf_tmp_dir):
    pdf_path = pdf_tmp_dir / "plain.pdf"
    _write_plain_pdf(pdf_path)

    root = build_document_tree(str(pdf_path))

    assert root.all_sections()
    assert root.all_blocks()


def test_pdf_compare_test_outputs_doctrees_and_alignment_result(pdf_tmp_dir):
    old_pdf = pdf_tmp_dir / "old_compare.pdf"
    new_pdf = pdf_tmp_dir / "new_compare.pdf"
    output_dir = pdf_tmp_dir / "pdf_compare_output"
    _write_sample_pdf(old_pdf, "The motivation paragraph explains why revision evidence matters.")
    _write_sample_pdf(new_pdf, "The motivation paragraph explains why location evidence matters.")

    outputs = run_pdf_compare_test(old_pdf, new_pdf, output_dir)

    old_doctree = Path(outputs["old_doctree"])
    new_doctree = Path(outputs["new_doctree"])
    compare_result = Path(outputs["compare_result"])
    summary = Path(outputs["summary"])

    assert old_doctree.exists()
    assert new_doctree.exists()
    assert compare_result.exists()
    assert summary.exists()

    old_doctree_text = old_doctree.read_text(encoding="utf-8")
    new_doctree_text = new_doctree.read_text(encoding="utf-8")
    assert "DocumentRoot:" in old_doctree_text
    assert "1 Introduction" in old_doctree_text
    assert "1.1 Motivation" in new_doctree_text
    assert "P001" in new_doctree_text
    assert "Span[" not in new_doctree_text

    compare_text = compare_result.read_text(encoding="utf-8")
    assert "Tree alignment:" in compare_text
    assert "revision evidence" in compare_text
    assert "location evidence" in compare_text
