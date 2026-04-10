from __future__ import annotations

from pathlib import Path

from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal


ROOT = Path(__file__).resolve().parents[2]
OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_04" / "original.docx"
NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_04" / "revised.docx"


def test_multimodal_alignment_smoke():
    old_tree = build_document_tree(str(OLD_DOC))
    new_tree = build_document_tree(str(NEW_DOC))
    result = align_multimodal(old_tree, new_tree)

    matches = result.all_matches()
    assert matches, "multimodal alignment produced no matches"
    assert any(match.modality in {"table", "image", "formula"} for match in matches)
