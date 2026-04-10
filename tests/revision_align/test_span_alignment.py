from __future__ import annotations

from pathlib import Path

from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.section_aligner import align_document_trees
from model_revision_align.span_aligner import SpanAligner


ROOT = Path(__file__).resolve().parents[2]
OLD_DOC = ROOT / "docs" / "test03-tables-images" / "v1.docx"
NEW_DOC = ROOT / "docs" / "test03-tables-images" / "v2.docx"


def _flatten_alignments(items):
    out = []

    def dfs(nodes):
        for node in nodes:
            out.append(node)
            dfs(getattr(node, "children", []) or [])

    dfs(items)
    return out


def test_span_alignment_runs_on_real_docs():
    old_tree = build_document_tree(str(OLD_DOC))
    new_tree = build_document_tree(str(NEW_DOC))
    result = align_document_trees(old_tree, new_tree)

    old_sections = {s.section_id: s for s in old_tree.all_sections()}
    new_sections = {s.section_id: s for s in new_tree.all_sections()}
    old_blocks = {b.block_id: b for s in old_tree.all_sections() for b in s.children_blocks}
    new_blocks = {b.block_id: b for s in new_tree.all_sections() for b in s.children_blocks}

    matched_sections = [
        item for item in _flatten_alignments(result.section_alignments)
        if item.status in {"matched", "renamed"} and item.old_section_id and item.new_section_id
    ]
    assert matched_sections, "section alignment produced no matched sections"

    block_aligner = BlockAligner()
    span_aligner = SpanAligner()
    span_matches = []

    for item in matched_sections[:3]:
        block_matches = block_aligner.align_sections(
            old_sections[item.old_section_id],
            new_sections[item.new_section_id],
        )
        span_matches.extend(span_aligner.align_block_matches(block_matches, old_blocks, new_blocks))

    assert span_matches, "span alignment produced no matches"
    assert any(match.edit_type.value in {"match", "rewrite", "split", "merge", "regroup", "add", "delete"} for match in span_matches)
