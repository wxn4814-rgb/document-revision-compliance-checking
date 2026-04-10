from __future__ import annotations

from pathlib import Path

from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.section_aligner import align_document_trees, format_alignment


ROOT = Path(__file__).resolve().parents[2]
OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_06" / "original.docx"
NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_06" / "revised.docx"
GROUP01_OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "original.docx"
GROUP01_NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "revised.docx"


def test_section_alignment_smoke():
    old_tree = build_document_tree(str(OLD_DOC))
    new_tree = build_document_tree(str(NEW_DOC))
    result = align_document_trees(old_tree, new_tree, min_match_score=0.54)
    text = format_alignment(result)

    assert "[Regions]" in text
    assert "[Sections]" in text
    assert result.region_alignments
    assert any(item.status in {"matched", "renamed", "moved"} for item in result.flatten_sections())


def test_same_number_section_rename_is_not_split_into_add_delete():
    old_tree = build_document_tree(str(GROUP01_OLD_DOC))
    new_tree = build_document_tree(str(GROUP01_NEW_DOC))
    result = align_document_trees(old_tree, new_tree, min_match_score=0.54)
    flat = result.flatten_sections()

    renamed = [
        item for item in flat
        if item.status == "renamed"
        and "2.2.1偏差刻画" in item.old_title
        and "2.2.1 偏差分析" in item.new_title
    ]
    assert renamed, "expected 2.2.1 偏差刻画 -> 2.2.1 偏差分析 to be a renamed section"

    split_adds = [item for item in flat if item.status == "added" and "2.2.1 偏差分析" in item.new_title]
    split_deletes = [item for item in flat if item.status == "deleted" and "2.2.1偏差刻画" in item.old_title]
    assert not split_adds, "2.2.1 偏差分析 should not remain as an added section"
    assert not split_deletes, "2.2.1偏差刻画 should not remain as a deleted section"
