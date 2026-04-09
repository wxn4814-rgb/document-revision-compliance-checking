from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from model_request_schema_v3_diff_aware.request_unit_final import RequestUnitPipelineFinal
from model_request_schema_v3_diff_aware.request_unit_final.diff_bridge import build_diff_query_plan
from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal
from model_revision_align.output_immultimodal import build_text_change_report_from_structured
from model_revision_align.output_multimodal import format_multimodal_text_report
from model_revision_align.section_aligner import align_document_trees
from model_revision_align.section_aligner import format_alignment
from model_revision_align.span_aligner import SpanAligner

from model_compliance_checking import ComplianceChecker, DiffBundle
from model_compliance_checking.evidence_index import DiffEvidenceIndex


ROOT = Path(__file__).resolve().parents[1]
REVIEW_FILE = ROOT / "model_request_schema_v3_diff_aware" / "real_reviews_sample.txt"
OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_04" / "original.docx"
NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_04" / "revised.docx"
REPORT_DIR = ROOT / "report" / "integration_test"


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


def _group_block_matches_by_section(block_matches):
    grouped = {}
    for match in block_matches:
        old_section_id = getattr(match, "section_old_id", None) or "-"
        new_section_id = getattr(match, "section_new_id", None) or "-"
        key = f"{old_section_id}->{new_section_id}"
        grouped.setdefault(key, []).append(match)
    return grouped


def _group_span_matches_by_blockpair(span_matches):
    grouped = {}
    for match in span_matches:
        old_ids = list(getattr(match, "parent_old_block_ids", []) or [])
        new_ids = list(getattr(match, "parent_new_block_ids", []) or [])
        key = ",".join(old_ids) + "->" + ",".join(new_ids)
        grouped.setdefault(key, []).append(match)
    return grouped


def _write_revision_outputs(old_doc, new_doc, diff_bundle) -> None:
    section_result = align_document_trees(old_doc, new_doc)
    block_matches_by_section = _group_block_matches_by_section(diff_bundle.block_matches)
    span_matches_by_blockpair = _group_span_matches_by_blockpair(diff_bundle.span_matches)

    revision_lines = [
        "Revision Alignment",
        "=" * 80,
        "",
        "[Section Alignment]",
        format_alignment(section_result),
        "",
        "[Text Change Report]",
        build_text_change_report_from_structured(
            tree_alignment_result=section_result,
            block_matches_by_section=block_matches_by_section,
            span_matches_by_blockpair=span_matches_by_blockpair,
        ),
        "",
        "[Multimodal Report]",
        format_multimodal_text_report(
            align_multimodal(old_doc, new_doc),
            old_doc,
            new_doc,
        ),
    ]
    (REPORT_DIR / "revision_alignment.txt").write_text(
        "\n".join(revision_lines) + "\n",
        encoding="utf-8",
    )


def _write_request_outputs(request_units) -> None:
    request_payload = []
    request_lines = [
        "Request Extraction",
        "=" * 80,
    ]

    for request_unit in request_units:
        plan = build_diff_query_plan(request_unit)
        request_payload.append(
            {
                "id": request_unit.id,
                "request_text": request_unit.request_text,
                "action_demand": request_unit.action_demand,
                "target_kind": request_unit.target_kind,
                "target_entity": request_unit.target_entity,
                "explicit_refs": list(request_unit.explicit_refs),
                "topic_refs": list(request_unit.topic_refs),
                "source_units": [
                    {
                        "unit_id": source.unit_id,
                        "text": source.text,
                        "block_index": source.block_index,
                        "paragraph_index": source.paragraph_index,
                        "order_index": source.order_index,
                        "discourse_role": source.discourse_role,
                        "action_type": source.action_type,
                    }
                    for source in request_unit.source_units
                ],
                "diff_query_plan": {
                    "target_entity": plan.target_entity,
                    "target_kind": plan.target_kind,
                    "action_demand": plan.action_demand,
                    "target_location": plan.target_location,
                    "explicit_locators": list(plan.explicit_locators),
                    "preferred_alignment_levels": list(plan.preferred_alignment_levels),
                    "candidate_modalities": list(plan.candidate_modalities),
                    "candidate_diff_ops": list(plan.candidate_diff_ops),
                    "primary_block_index": plan.primary_block_index,
                    "block_span": plan.block_span,
                    "paragraph_span": plan.paragraph_span,
                    "order_span": plan.order_span,
                },
            }
        )

        request_lines.extend(
            [
                f"[{request_unit.id}] {request_unit.target_entity or request_unit.request_text}",
                f"request_text: {request_unit.request_text}",
                f"action: {request_unit.action_demand}",
                f"target_kind: {request_unit.target_kind}",
                f"target_entity: {request_unit.target_entity}",
                f"explicit_refs: {', '.join(request_unit.explicit_refs) or '-'}",
                f"topic_refs: {', '.join(request_unit.topic_refs) or '-'}",
                f"preferred_alignment_levels: {', '.join(request_unit.preferred_alignment_levels) or '-'}",
                f"candidate_modalities: {', '.join(request_unit.candidate_modalities) or '-'}",
                f"candidate_diff_ops: {', '.join(request_unit.candidate_diff_ops) or '-'}",
                "source_units:",
            ]
        )
        for source in request_unit.source_units:
            request_lines.append(
                f"  - {source.unit_id} | role={source.discourse_role} | action={source.action_type} | "
                f"block={source.block_index} para={source.paragraph_index} | text={source.text}"
            )
        request_lines.append("")

    (REPORT_DIR / "request_extraction.json").write_text(
        json.dumps(request_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (REPORT_DIR / "request_extraction.txt").write_text(
        "\n".join(request_lines) + "\n",
        encoding="utf-8",
    )


def _write_compliance_alignment_outputs(request_units, diff_bundle, results) -> None:
    evidence_index = DiffEvidenceIndex.from_diff_bundle(diff_bundle)
    evidence_by_id = {evidence.evidence_id: evidence for evidence in evidence_index.evidences}
    request_by_id = {request_unit.id: request_unit for request_unit in request_units}

    lines = [
        "Compliance Alignment",
        "=" * 80,
    ]
    payload = []

    for result in results:
        request_unit = request_by_id[result.request_id]
        matched_evidences = []
        lines.extend(
            [
                f"[{result.request_id}] verdict={result.verdict} score={result.score:.4f} confidence={result.confidence:.4f}",
                f"request_text: {request_unit.request_text}",
                f"target_entity: {request_unit.target_entity}",
                f"matched_alignment_levels: {', '.join(result.matched_alignment_levels) or '-'}",
                f"matched_modalities: {', '.join(result.matched_modalities) or '-'}",
                f"matched_edit_ops: {', '.join(result.matched_edit_ops) or '-'}",
                "matched_evidences:",
            ]
        )

        for evidence_id in result.matched_evidence_ids:
            evidence = evidence_by_id.get(evidence_id)
            if evidence is None:
                continue
            matched_evidences.append(
                {
                    "evidence_id": evidence.evidence_id,
                    "alignment_level": evidence.alignment_level,
                    "modality": evidence.modality,
                    "edit_op": evidence.edit_op,
                    "score": evidence.score,
                    "old_id": evidence.old_id,
                    "new_id": evidence.new_id,
                    "old_text": evidence.old_text,
                    "new_text": evidence.new_text,
                    "keywords": list(evidence.keywords),
                    "topic_refs": list(evidence.topic_refs),
                    "explicit_refs": list(evidence.explicit_refs),
                }
            )
            lines.append(
                f"  - {evidence.evidence_id} | level={evidence.alignment_level} | modality={evidence.modality} | "
                f"edit={evidence.edit_op} | score={evidence.score:.4f}"
            )
            if evidence.old_text:
                lines.append(f"    OLD: {evidence.old_text}")
            if evidence.new_text:
                lines.append(f"    NEW: {evidence.new_text}")
            if evidence.explicit_refs or evidence.topic_refs:
                lines.append(
                    f"    refs: explicit={','.join(evidence.explicit_refs) or '-'} | "
                    f"topic={','.join(evidence.topic_refs) or '-'}"
                )

        if result.missing_aspects:
            lines.append(f"missing_aspects: {' | '.join(result.missing_aspects)}")
        lines.append(f"rationale: {result.rationale}")
        lines.append("")

        payload.append(
            {
                "request_id": result.request_id,
                "request_text": request_unit.request_text,
                "target_entity": request_unit.target_entity,
                "verdict": result.verdict,
                "score": result.score,
                "confidence": result.confidence,
                "matched_evidences": matched_evidences,
                "missing_aspects": list(result.missing_aspects),
                "rationale": result.rationale,
            }
        )

    (REPORT_DIR / "compliance_alignment.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    (REPORT_DIR / "compliance_alignment.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_result_files(request_units, old_doc, new_doc, diff_bundle, results) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    verdict_counts = dict(Counter(result.verdict for result in results))
    alignment_level_counts = dict(
        Counter(level for result in results for level in result.matched_alignment_levels)
    )
    modality_counts = dict(
        Counter(modality for result in results for modality in result.matched_modalities)
    )

    payload = {
        "review_file": str(REVIEW_FILE.relative_to(ROOT)),
        "old_doc": str(OLD_DOC.relative_to(ROOT)),
        "new_doc": str(NEW_DOC.relative_to(ROOT)),
        "request_unit_count": len(request_units),
        "diff_bundle": {
            "section_alignments": len(diff_bundle.section_alignments),
            "block_matches": len(diff_bundle.block_matches),
            "span_matches": len(diff_bundle.span_matches),
            "multimodal_matches": len(diff_bundle.multimodal_matches),
        },
        "verdict_counts": verdict_counts,
        "matched_alignment_levels": alignment_level_counts,
        "matched_modalities": modality_counts,
        "results": [
            {
                "request_id": result.request_id,
                "verdict": result.verdict,
                "score": result.score,
                "confidence": result.confidence,
                "matched_evidence_ids": list(result.matched_evidence_ids),
                "matched_alignment_levels": list(result.matched_alignment_levels),
                "matched_modalities": list(result.matched_modalities),
                "matched_edit_ops": list(result.matched_edit_ops),
                "missing_aspects": list(result.missing_aspects),
                "rationale": result.rationale,
            }
            for result in results
        ],
    }

    summary_lines = [
        "End-to-End Integration Test",
        "=" * 80,
        f"review_file: {payload['review_file']}",
        f"old_doc: {payload['old_doc']}",
        f"new_doc: {payload['new_doc']}",
        f"request_unit_count: {payload['request_unit_count']}",
        "",
        "Diff Bundle",
        f"  section_alignments: {payload['diff_bundle']['section_alignments']}",
        f"  block_matches: {payload['diff_bundle']['block_matches']}",
        f"  span_matches: {payload['diff_bundle']['span_matches']}",
        f"  multimodal_matches: {payload['diff_bundle']['multimodal_matches']}",
        "",
        f"Verdict Counts: {verdict_counts}",
        f"Matched Alignment Levels: {alignment_level_counts}",
        f"Matched Modalities: {modality_counts}",
        "",
        "Per-Request Summary",
    ]
    for result in results:
        summary_lines.append(
            f"- {result.request_id}: verdict={result.verdict}, score={result.score:.4f}, "
            f"evidence={len(result.matched_evidence_ids)}, levels={','.join(result.matched_alignment_levels) or '-'}"
        )

    (REPORT_DIR / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (REPORT_DIR / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_revision_outputs(old_doc, new_doc, diff_bundle)
    _write_request_outputs(request_units)
    _write_compliance_alignment_outputs(request_units, diff_bundle, results)


def test_request_diff_compliance_end_to_end():
    review_text = REVIEW_FILE.read_text(encoding="utf-8")
    _, _, request_units = RequestUnitPipelineFinal().run(review_text)

    old_doc = build_document_tree(str(OLD_DOC))
    new_doc = build_document_tree(str(NEW_DOC))
    diff_bundle = _build_diff_bundle(old_doc, new_doc)

    results = ComplianceChecker().check_batch(request_units, diff_bundle)
    _write_result_files(request_units, old_doc, new_doc, diff_bundle, results)

    assert len(request_units) == 20
    assert len(results) == len(request_units)
    assert len(diff_bundle.section_alignments) >= 20
    assert len(diff_bundle.block_matches) >= 100
    assert len(diff_bundle.span_matches) >= 200
    assert len(diff_bundle.multimodal_matches) >= 40

    assert all(result.matched_evidence_ids for result in results)
    assert any("multimodal" in result.matched_alignment_levels for result in results)
    assert any(result.verdict == "not_checkable" for result in results)
