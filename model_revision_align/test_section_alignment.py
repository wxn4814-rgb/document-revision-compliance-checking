from __future__ import annotations

from pathlib import Path

from document_tree_builder import build_document_tree
from section_aligner import align_document_trees, format_alignment


ROOT = Path(__file__).resolve().parents[1]
OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_06" / "original.docx"
NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_06" / "revised.docx"


def test_section_alignment_smoke():
    old_tree = build_document_tree(str(OLD_DOC))
    new_tree = build_document_tree(str(NEW_DOC))
    result = align_document_trees(old_tree, new_tree, min_match_score=0.54)
    text = format_alignment(result)

    assert "[Regions]" in text
    assert "[Sections]" in text
    assert result.region_alignments
    assert any(item.status in {"matched", "renamed", "moved"} for item in result.flatten_sections())
