from __future__ import annotations

import json
from pathlib import Path

from model_compliance_checking.to_retrival.evidence_unit_generate import EvidenceUnitGenerate
from model_compliance_checking.to_retrival.schemas import RevisionDiffBundle
from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal
from model_revision_align.section_aligner import align_document_trees
from model_revision_align.span_aligner import SpanAligner


ROOT = Path(__file__).resolve().parents[2]
OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "original.docx"
NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "revised.docx"
OUTPUT_DIR = ROOT / "report" / "evidence_unit_test"
OUTPUT_FILE = OUTPUT_DIR / "evidence_units.json"


class TestEvidenceUnitGenerationFromRealRevisionAlign:
    def test_generates_evidence_units_from_real_revision_alignment_outputs(self):
        old_tree = build_document_tree(str(OLD_DOC))
        new_tree = build_document_tree(str(NEW_DOC))

        section_result = align_document_trees(old_tree, new_tree, min_match_score=0.54)
        section_alignments = section_result.flatten_sections()

        old_sections = {section.section_id: section for section in old_tree.all_sections()}
        new_sections = {section.section_id: section for section in new_tree.all_sections()}
        matched_sections = [
            item
            for item in section_alignments
            if item.status in {"matched", "renamed", "moved"} and item.old_section_id and item.new_section_id
        ]
        assert matched_sections, "real section alignment should produce matched sections"

        block_aligner = BlockAligner()
        block_matches = []
        for item in matched_sections[:5]:
            block_matches.extend(
                block_aligner.align_sections(
                    old_sections[item.old_section_id],
                    new_sections[item.new_section_id],
                )
            )
        assert block_matches, "real block alignment should produce block matches"

        old_blocks = {block.block_id: block for section in old_tree.all_sections() for block in section.children_blocks}
        new_blocks = {block.block_id: block for section in new_tree.all_sections() for block in section.children_blocks}
        span_matches = SpanAligner().align_block_matches(block_matches, old_blocks, new_blocks)
        assert span_matches, "real span alignment should produce span matches"

        multimodal_matches = align_multimodal(old_tree, new_tree).all_matches()
        assert multimodal_matches, "real multimodal alignment should produce multimodal matches"

        units = EvidenceUnitGenerate().normalize(
            RevisionDiffBundle(
                section_alignments=section_result.section_alignments,
                block_matches=block_matches,
                span_matches=span_matches,
                multimodal_matches=multimodal_matches,
            )
        )
        self._write_evidence_units(units)

        unit_types = {unit.alignment_type for unit in units}
        assert {"section", "block", "span", "multimodal"}.issubset(unit_types)

        section_unit = next(unit for unit in units if unit.alignment_type == "section")
        assert section_unit.evidence_id.startswith("SEC-")
        assert section_unit.modality_type == "text"
        assert section_unit.edit_type in {"match", "renamed", "move", "add", "delete"}
        assert section_unit.old_text or section_unit.new_text
        assert section_unit.old_path or section_unit.new_path
        assert "title_score" in section_unit.raw_details

        block_unit = next(unit for unit in units if unit.alignment_type == "block")
        assert block_unit.evidence_id.startswith("BLK-")
        assert block_unit.edit_type in {"match", "rewrite", "split", "merge", "regroup", "move", "add", "delete"}
        assert block_unit.old_id or block_unit.new_id
        assert block_unit.old_text or block_unit.new_text
        assert block_unit.old_path or block_unit.new_path
        assert "score_breakdown" in block_unit.raw_details

        span_unit = next(unit for unit in units if unit.alignment_type == "span")
        assert span_unit.evidence_id.startswith("SPN-")
        assert span_unit.edit_type in {"match", "rewrite", "split", "merge", "regroup", "add", "delete"}
        assert span_unit.old_id or span_unit.new_id
        assert span_unit.old_text or span_unit.new_text
        assert span_unit.old_path or span_unit.new_path
        assert "old_position" in span_unit.raw_details

        multimodal_unit = next(unit for unit in units if unit.alignment_type == "multimodal")
        assert multimodal_unit.evidence_id.startswith("MM-")
        assert multimodal_unit.modality_type in {"table", "image", "formula"}
        assert multimodal_unit.edit_type in {"match", "modified", "move", "moved", "add", "delete"}
        assert multimodal_unit.old_id or multimodal_unit.new_id

        for unit in units:
            payload = unit.to_dict()
            assert "confidence" not in payload
            assert "strength" not in payload
            assert "explicit_refs" not in payload
            assert "keywords" not in payload
            assert set(payload).issuperset(
                {
                    "evidence_id",
                    "alignment_type",
                    "modality_type",
                    "edit_type",
                    "score",
                    "old_text",
                    "new_text",
                    "old_path",
                    "new_path",
                    "raw_details",
                }
            )

    def _write_evidence_units(self, units):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": {
                "old_doc": str(OLD_DOC),
                "new_doc": str(NEW_DOC),
            },
            "counts": {
                "total": len(units),
                "section": sum(1 for unit in units if unit.alignment_type == "section"),
                "block": sum(1 for unit in units if unit.alignment_type == "block"),
                "span": sum(1 for unit in units if unit.alignment_type == "span"),
                "multimodal": sum(1 for unit in units if unit.alignment_type == "multimodal"),
            },
            "evidence_units": [unit.to_dict() for unit in units],
        }
        OUTPUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nEvidenceUnit output: {OUTPUT_FILE}")
