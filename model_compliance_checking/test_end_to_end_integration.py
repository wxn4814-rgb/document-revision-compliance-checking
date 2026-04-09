from __future__ import annotations

from pathlib import Path

from model_request_schema_v3_diff_aware.request_unit_final import RequestUnitPipelineFinal
from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal
from model_revision_align.section_aligner import align_document_trees
from model_revision_align.span_aligner import SpanAligner

from model_compliance_checking import ComplianceChecker, DiffBundle


ROOT = Path(__file__).resolve().parents[1]
REVIEW_FILE = ROOT / "model_request_schema_v3_diff_aware" / "real_reviews_sample.txt"
OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_04" / "original.docx"
NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_04" / "revised.docx"


def _flatten_alignments(items):
    out = []

    def dfs(nodes):
        for node in nodes:
            out.append(node)
            dfs(getattr(node, "children", []) or [])

    dfs(items)
    return out


def _build_diff_bundle(old_doc, new_doc) -> DiffBundle:
    section_result = align_document_trees(old_doc, new_doc)
    flat_sections = _flatten_alignments(section_result.section_alignments)

    old_sections = {section.section_id: section for section in old_doc.all_sections()}
    new_sections = {section.section_id: section for section in new_doc.all_sections()}
    old_blocks = {block.block_id: block for section in old_doc.all_sections() for block in section.children_blocks}
    new_blocks = {block.block_id: block for section in new_doc.all_sections() for block in section.children_blocks}

    block_aligner = BlockAligner()
    span_aligner = SpanAligner()
    block_matches = []
    span_matches = []

    for item in flat_sections:
        if item.status not in {"matched", "renamed", "moved"}:
            continue
        if not item.old_section_id or not item.new_section_id:
            continue

        old_section = old_sections.get(item.old_section_id)
        new_section = new_sections.get(item.new_section_id)
        if old_section is None or new_section is None:
            continue

        section_block_matches = block_aligner.align_sections(old_section, new_section)
        block_matches.extend(section_block_matches)
        span_matches.extend(span_aligner.align_block_matches(section_block_matches, old_blocks, new_blocks))

    multimodal_result = align_multimodal(old_doc, new_doc)
    return DiffBundle(
        section_alignments=flat_sections,
        block_matches=block_matches,
        span_matches=span_matches,
        multimodal_matches=multimodal_result.all_matches(),
    )


def test_request_diff_compliance_end_to_end():
    review_text = REVIEW_FILE.read_text(encoding="utf-8")
    _, _, request_units = RequestUnitPipelineFinal().run(review_text)

    old_doc = build_document_tree(str(OLD_DOC))
    new_doc = build_document_tree(str(NEW_DOC))
    diff_bundle = _build_diff_bundle(old_doc, new_doc)

    results = ComplianceChecker().check_batch(request_units, diff_bundle)

    assert len(request_units) == 20
    assert len(results) == len(request_units)
    assert len(diff_bundle.section_alignments) >= 20
    assert len(diff_bundle.block_matches) >= 100
    assert len(diff_bundle.span_matches) >= 200
    assert len(diff_bundle.multimodal_matches) >= 40

    assert all(result.matched_evidence_ids for result in results)
    assert any("multimodal" in result.matched_alignment_levels for result in results)
    assert any(result.verdict == "not_checkable" for result in results)
