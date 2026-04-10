from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

from model_compliance_checking import ComplianceChecker, DiffBundle, DiffEvidenceIndex
from model_request_unit.request_unit_final import RequestUnitPipelineFinal
from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal, format_multimodal_result
from model_revision_align.output_multimodal import export_image_results
from model_revision_align.output_immultimodal import build_text_change_report_from_structured
from model_revision_align.section_aligner import align_document_trees, format_alignment
from model_revision_align.span_aligner import SpanAligner


ROOT = Path(__file__).resolve().parents[2]
REVIEW_FILE = ROOT / "model_request_unit" / "real_reviews_sample.txt"
OLD_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "original.docx"
NEW_DOC = ROOT / "docs" / "multimodal_testset_20groups" / "group_01" / "revised.docx"
REPORT_ROOT = ROOT / "report" / "integration_test"


def _flatten_section_alignments(items):
    out = []

    def dfs(nodes):
        for node in nodes:
            out.append(node)
            dfs(getattr(node, "children", []) or [])

    dfs(items)
    return out


def _to_plain(value):
    if is_dataclass(value):
        return {k: _to_plain(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def _timestamped_run_dir() -> Path:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    base_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPORT_ROOT / base_name
    suffix = 1
    while run_dir.exists():
        run_dir = REPORT_ROOT / f"{base_name}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _module_dirs(run_dir: Path) -> dict[str, Path]:
    dirs = {
        "revision_alignment": run_dir / "revision_alignment",
        "request_extraction": run_dir / "request_extraction",
        "compliance_checking": run_dir / "compliance_checking",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _build_diff_bundle(old_tree, new_tree):
    section_result = align_document_trees(old_tree, new_tree, min_match_score=0.54)
    flat_sections = _flatten_section_alignments(section_result.section_alignments)
    old_sections = {s.section_id: s for s in old_tree.all_sections()}
    new_sections = {s.section_id: s for s in new_tree.all_sections()}

    matched_sections = [
        item for item in flat_sections
        if item.status in {"matched", "renamed", "moved"} and item.old_section_id and item.new_section_id
    ]

    block_aligner = BlockAligner()
    block_matches = []
    for item in matched_sections:
        block_matches.extend(
            block_aligner.align_sections(
                old_sections[item.old_section_id],
                new_sections[item.new_section_id],
            )
        )

    old_blocks = {b.block_id: b for s in old_tree.all_sections() for b in s.children_blocks}
    new_blocks = {b.block_id: b for s in new_tree.all_sections() for b in s.children_blocks}

    span_matches = SpanAligner().align_block_matches(block_matches, old_blocks, new_blocks)
    multimodal_result = align_multimodal(old_tree, new_tree)
    diff_bundle = DiffBundle(
        section_alignments=flat_sections,
        block_matches=block_matches,
        span_matches=span_matches,
        multimodal_matches=multimodal_result.all_matches(),
    )
    return section_result, block_matches, span_matches, multimodal_result, diff_bundle


def _group_block_matches_by_section(block_matches):
    grouped = {}
    for match in block_matches:
        if not match.section_old_id or not match.section_new_id:
            continue
        key = f"{match.section_old_id}->{match.section_new_id}"
        grouped.setdefault(key, []).append(match)
    return grouped


def _group_span_matches_by_blockpair(span_matches):
    grouped = {}
    for match in span_matches:
        old_ids = list(match.parent_old_block_ids or [])
        new_ids = list(match.parent_new_block_ids or [])
        if not old_ids or not new_ids:
            continue
        key = ",".join(old_ids) + "->" + ",".join(new_ids)
        grouped.setdefault(key, []).append(match)
    return grouped


def _format_full_block_matches(block_matches):
    lines = ["[Block Alignment]"]
    for match in block_matches:
        lines.append(
            f"- {match.edit_type.value.upper():8s} | "
            f"old={match.old_block_ids or '-'} -> new={match.new_block_ids or '-'} | "
            f"score={match.score:.3f}"
        )
        if match.old_text:
            lines.append(f"    OLD: {match.old_text}")
        if match.new_text:
            lines.append(f"    NEW: {match.new_text}")
        if match.score_breakdown:
            breakdown = ", ".join(f"{k}={v:.3f}" for k, v in match.score_breakdown.items())
            lines.append(f"    scores: {breakdown}")
        if match.notes:
            lines.append(f"    notes: {'; '.join(match.notes)}")
    return "\n".join(lines)


def _format_full_span_matches(span_matches):
    lines = ["[Span Alignment]"]
    for match in span_matches:
        lines.append(
            f"- {match.edit_type.value.upper():8s} | "
            f"old={match.old_span_ids or '-'} -> new={match.new_span_ids or '-'} | "
            f"score={match.score:.3f}"
        )
        if match.old_text:
            lines.append(f"    OLD: {match.old_text}")
        if match.new_text:
            lines.append(f"    NEW: {match.new_text}")
        if match.score_breakdown:
            breakdown = ", ".join(f"{k}={v:.3f}" for k, v in match.score_breakdown.items())
            lines.append(f"    scores: {breakdown}")
        if match.notes:
            lines.append(f"    notes: {'; '.join(match.notes)}")
    return "\n".join(lines)


def _write_revision_alignment(run_dir, section_result, block_matches, span_matches, multimodal_result):
    revision_dir = run_dir / "revision_alignment"
    legacy_path = revision_dir / "revision_alignment.txt"
    if legacy_path.exists():
        legacy_path.unlink()
    section_text = format_alignment(section_result)
    text_change_text = build_text_change_report_from_structured(
        tree_alignment_result=section_result,
        block_matches_by_section=_group_block_matches_by_section(block_matches),
        span_matches_by_blockpair=_group_span_matches_by_blockpair(span_matches),
    )
    multimodal_text = format_multimodal_result(multimodal_result)
    full_compare_text = "\n\n".join(
        [
            section_text,
            _format_full_block_matches(block_matches),
            _format_full_span_matches(span_matches),
            multimodal_text,
        ]
    )

    (revision_dir / "full_compare_output.txt").write_text(full_compare_text, encoding="utf-8")
    (revision_dir / "text_change_report.txt").write_text(text_change_text, encoding="utf-8")
    (revision_dir / "multimodal_report.txt").write_text(multimodal_text, encoding="utf-8")


def _write_revision_diff_images(run_dir, old_tree, new_tree, multimodal_result):
    revision_dir = run_dir / "revision_alignment"
    export_image_results(
        result=multimodal_result,
        old_root=old_tree,
        new_root=new_tree,
        old_docx_path=str(OLD_DOC),
        new_docx_path=str(NEW_DOC),
        output_root=str(revision_dir / "diff_images"),
        export_matched=True,
    )


def _write_request_extraction(run_dir, request_units):
    request_dir = run_dir / "request_extraction"
    plain = [_to_plain(ru) for ru in request_units]
    lines = []
    for i, ru in enumerate(request_units, start=1):
        lines.append(f"[{i}] {ru.id}")
        lines.append(f"request_text: {ru.request_text}")
        lines.append(f"target_entity: {ru.target_entity}")
        lines.append(f"action_demand: {ru.action_demand}")
        lines.append(f"preferred_alignment_levels: {ru.preferred_alignment_levels}")
        lines.append(f"candidate_modalities: {ru.candidate_modalities}")
        lines.append(f"candidate_diff_ops: {ru.candidate_diff_ops}")
        lines.append(f"source_units: {[ref.unit_id for ref in ru.source_units]}")
        lines.append("")
    (request_dir / "request_extraction.txt").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    (request_dir / "request_extraction.json").write_text(json.dumps(plain, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_compliance_alignment(run_dir, request_units, results, evidence_index):
    compliance_dir = run_dir / "compliance_checking"
    evidence_by_id = {e.evidence_id: e for e in evidence_index.evidences}
    plain_results = []
    lines = []

    for ru, result in zip(request_units, results):
        lines.append(f"[{ru.id}] {ru.request_text}")
        lines.append(f"verdict: {result.verdict}")
        lines.append(f"score: {result.score}")
        lines.append(f"matched_evidence_ids: {result.matched_evidence_ids}")
        for evidence_id in result.matched_evidence_ids:
            evidence = evidence_by_id.get(evidence_id)
            if evidence is None:
                continue
            lines.append(
                "  - "
                f"{evidence.evidence_id} | level={evidence.alignment_level} | modality={evidence.modality} | "
                f"edit_op={evidence.edit_op}"
            )
            if evidence.old_text:
                lines.append(f"    OLD: {evidence.old_text}")
            if evidence.new_text:
                lines.append(f"    NEW: {evidence.new_text}")
        lines.append(f"rationale: {result.rationale}")
        lines.append("")

        plain_results.append(
            {
                "request_unit": _to_plain(ru),
                "result": _to_plain(result),
                "matched_evidences": [_to_plain(evidence_by_id[eid]) for eid in result.matched_evidence_ids if eid in evidence_by_id],
            }
        )

    (compliance_dir / "compliance_alignment.txt").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    (compliance_dir / "compliance_alignment.json").write_text(json.dumps(plain_results, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_summary(run_dir, request_units, diff_bundle, results):
    verdict_counts = {}
    for result in results:
        verdict_counts[result.verdict] = verdict_counts.get(result.verdict, 0) + 1

    lines = [
        "Request Units",
        f"  total: {len(request_units)}",
        "",
        "Diff Bundle",
        f"  section_alignments: {len(diff_bundle.section_alignments)}",
        f"  block_matches: {len(diff_bundle.block_matches)}",
        f"  span_matches: {len(diff_bundle.span_matches)}",
        f"  multimodal_matches: {len(diff_bundle.multimodal_matches)}",
        "",
        "Compliance Verdicts",
    ]
    for verdict in sorted(verdict_counts):
        lines.append(f"  {verdict}: {verdict_counts[verdict]}")
    lines.extend(["", "Per Request"])
    for ru, result in zip(request_units, results):
        lines.append(f"  {ru.id}: {result.verdict} | score={result.score:.3f} | evidence={len(result.matched_evidence_ids)}")

    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "request_units": [_to_plain(ru) for ru in request_units],
                "diff_bundle_stats": {
                    "section_alignments": len(diff_bundle.section_alignments),
                    "block_matches": len(diff_bundle.block_matches),
                    "span_matches": len(diff_bundle.span_matches),
                    "multimodal_matches": len(diff_bundle.multimodal_matches),
                },
                "results": [_to_plain(result) for result in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def test_request_diff_compliance_end_to_end():
    run_dir = _timestamped_run_dir()
    _module_dirs(run_dir)

    review_text = REVIEW_FILE.read_text(encoding="utf-8")
    request_units = RequestUnitPipelineFinal().run(review_text)[2]
    old_tree = build_document_tree(str(OLD_DOC))
    new_tree = build_document_tree(str(NEW_DOC))
    section_result, block_matches, span_matches, multimodal_result, diff_bundle = _build_diff_bundle(old_tree, new_tree)

    checker = ComplianceChecker()
    evidence_index = DiffEvidenceIndex.from_diff_bundle(diff_bundle)
    results = checker.check_batch(request_units, evidence_index)
    results_by_id = {result.request_id: result for result in results}

    _write_revision_alignment(run_dir, section_result, block_matches, span_matches, multimodal_result)
    _write_revision_diff_images(run_dir, old_tree, new_tree, multimodal_result)
    _write_request_extraction(run_dir, request_units)
    _write_compliance_alignment(run_dir, request_units, results, evidence_index)
    _write_summary(run_dir, request_units, diff_bundle, results)

    assert len(request_units) >= 10
    assert len(results) == len(request_units)
    assert len(diff_bundle.section_alignments) >= 20
    assert len(diff_bundle.block_matches) >= 70
    assert len(diff_bundle.span_matches) >= 150
    assert len(diff_bundle.multimodal_matches) >= 15
    assert all(result.matched_evidence_ids for result in results)
    assert (run_dir / "revision_alignment" / "full_compare_output.txt").exists()
    assert (run_dir / "revision_alignment" / "text_change_report.txt").exists()
    assert (run_dir / "revision_alignment" / "multimodal_report.txt").exists()
    assert not (run_dir / "revision_alignment" / "revision_alignment.txt").exists()
    assert any((run_dir / "revision_alignment" / "diff_images").rglob("meta.json"))
    assert (run_dir / "request_extraction" / "request_extraction.json").exists()
    assert (run_dir / "compliance_checking" / "compliance_alignment.json").exists()
    assert any(result.verdict == "fully_satisfied" for result in results)
    assert any(result.verdict == "not_satisfied" for result in results)
    assert results_by_id["RU-2"].verdict == "fully_satisfied"
    assert {"SEC-7", "SEC-9"}.issubset(set(results_by_id["RU-2"].matched_evidence_ids))
    assert "SPN-41" not in results_by_id["RU-2"].matched_evidence_ids
    assert results_by_id["RU-5"].verdict == "fully_satisfied"
    assert results_by_id["RU-8"].verdict != "fully_satisfied"
