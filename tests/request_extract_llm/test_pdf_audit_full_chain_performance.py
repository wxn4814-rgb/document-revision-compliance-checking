from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import pytest

from model_compliance_checking.interactive_audit import (
    DEFAULT_LOCAL_QWEN_KEYS_FILE,
    RAG_API_KEY_ENV,
    InteractiveAuditConfig,
    run_document_compliance_audit,
)
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.document_tree_nodes import SourceType


ROOT = Path(__file__).resolve().parents[2]
REQUEST_COMMENT_FILE = ROOT / "data" / "request_unit" / "request_comment.txt"
DEFAULT_PDF_DIR = ROOT / "docs" / "multimodal_testset_20groups" / "group_01"
REPORT_ROOT = ROOT / "report" / "pdf_audit_full_chain_performance"


def test_request_unit_pdf_inputs_are_parseable(record_property: Any) -> None:
    request_comment = _request_comment()
    assert request_comment, f"Missing or empty request comment file: {REQUEST_COMMENT_FILE}"
    request_lines = _request_comment_lines()

    origin_pdf, revised_pdf = _pdf_paths()
    record_property("origin_pdf", str(origin_pdf))
    record_property("revised_pdf", str(revised_pdf))
    record_property("request_comment_chars", len(request_comment))
    record_property("request_comment_line_count", len(request_lines))

    start = perf_counter()
    origin_tree = build_document_tree(str(origin_pdf))
    revised_tree = build_document_tree(str(revised_pdf))
    elapsed = perf_counter() - start
    record_property("pdf_parse_seconds", round(elapsed, 6))

    max_seconds = _env_float("PDF_PARSE_MAX_SECONDS", 45.0)
    assert elapsed <= max_seconds, f"PDF parsing took {elapsed:.3f}s, threshold={max_seconds:.3f}s"

    for label, tree in [("origin", origin_tree), ("revised", revised_tree)]:
        stats = _tree_stats(tree)
        record_property(f"{label}_pdf_tree_stats", json.dumps(stats, ensure_ascii=False, sort_keys=True))
        assert getattr(tree, "source_type", None) == SourceType.PDF
        assert int(getattr(tree, "page_count", 0) or 0) > 0
        assert stats["sections"] > 0, f"{label} PDF parsed no sections"
        assert stats["blocks"] > 0, f"{label} PDF parsed no body blocks"
        assert stats["spans"] > 0, f"{label} PDF parsed no spans"
        assert stats["text_chars"] > 0, f"{label} PDF parsed no text"
        assert stats["text_chars"] >= _env_int("PDF_PARSE_MIN_TEXT_CHARS", 500), (
            f"{label} PDF parsed too little text: {stats['text_chars']} chars"
        )
        assert not _has_scanned_pdf_warning(tree), f"{label} PDF appears to need OCR: {tree.warnings}"


def test_request_unit_pdf_full_chain_performance() -> None:
    if not _env_bool("PDF_AUDIT_RUN_FULL_CHAIN", False):
        pytest.skip(
            "Set PDF_AUDIT_RUN_FULL_CHAIN=1 to run the Qwen-backed full-chain performance test."
        )

    request_comment = _request_comment()
    if not request_comment:
        pytest.skip(f"Empty request comment file: {REQUEST_COMMENT_FILE}")
    request_lines = _request_comment_lines()
    _load_local_qwen_key()
    if not os.getenv(RAG_API_KEY_ENV, "").strip():
        pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")

    origin_pdf, revised_pdf = _pdf_paths()
    force = _env_bool("PDF_AUDIT_FORCE", True)
    config = InteractiveAuditConfig(
        output_root=REPORT_ROOT,
        force=force,
        qwen_timeout_seconds=_env_float("PDF_AUDIT_QWEN_TIMEOUT_SECONDS", 90.0),
        qwen_max_retries=_env_int("PDF_AUDIT_QWEN_MAX_RETRIES", 1),
        qwen_retry_attempts=_env_int("PDF_AUDIT_QWEN_RETRY_ATTEMPTS", 2),
        final_evidence_limit=_env_int("PDF_AUDIT_FINAL_EVIDENCE_LIMIT", 12),
        recall_top_k_per_query=_env_int("PDF_AUDIT_RECALL_TOP_K", 32),
        recall_max_internal_eus=_env_int("PDF_AUDIT_MAX_INTERNAL_EUS", 120),
        recall_max_precision_eus=_env_int("PDF_AUDIT_MAX_PRECISION_EUS", 16),
    )

    start = perf_counter()
    result = run_document_compliance_audit(
        origin_docx=origin_pdf,
        revised_docx=revised_pdf,
        request_comment=request_comment,
        config=config,
    )
    wall_seconds = perf_counter() - start

    summary = result["summary"]
    timings = summary.get("timings", {})
    max_seconds = _env_float("PDF_AUDIT_MAX_TOTAL_SECONDS", 240.0)
    assert wall_seconds <= max_seconds, f"full-chain wall time {wall_seconds:.3f}s > {max_seconds:.3f}s"
    assert float(timings.get("total_seconds", wall_seconds)) <= max_seconds

    assert summary["request_units"] > 0
    assert summary["request_units"] >= len(request_lines), (
        "Each non-empty line in request_comment.txt is an independent modification request; "
        f"extracted request_units={summary['request_units']}, lines={len(request_lines)}"
    )
    assert summary["evidence_units"] > 0
    assert summary["retrieved_sets"] == summary["request_units"]
    if force:
        assert timings.get("alignment_and_eu_generation_seconds", 0.0) > 0
        assert timings.get("request_unit_extraction_seconds", 0.0) > 0
    else:
        assert timings.get("alignment_and_eu_generation_seconds", 0.0) > 0 or timings.get(
            "load_evidence_units_seconds", 0.0
        ) > 0
        assert timings.get("request_unit_extraction_seconds", 0.0) > 0 or timings.get(
            "load_request_units_seconds", 0.0
        ) > 0
    assert timings.get("evidence_retrieval_seconds", 0.0) > 0
    assert timings.get("ru_compliance_seconds", 0.0) > 0

    output_dir = Path(result["output_dir"])
    assert (output_dir / "request_units.json").exists()
    assert (output_dir / "evidence_units.json").exists()
    assert (output_dir / "retrieved_evidence_units.json").exists()
    assert (output_dir / "audit_result.json").exists()


def _request_comment() -> str:
    lines = _request_comment_lines()
    if not lines:
        return ""
    rendered_lines = [f"REQ-{index:02d}: {line}" for index, line in enumerate(lines, start=1)]
    return "\n".join(
        [
            "下面每一行都是一个独立的文档修改审核要求。",
            "请逐行抽取 RequestUnit：不要把多行合并成一个整体要求；每个 REQ 至少保留一个可核验修改点。",
            *rendered_lines,
        ]
    )


def _request_comment_lines() -> list[str]:
    if not REQUEST_COMMENT_FILE.exists():
        return []
    lines: list[str] = []
    for raw_line in REQUEST_COMMENT_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            lines.append(line)
    return lines


def _pdf_paths() -> tuple[Path, Path]:
    origin = _env_path("PDF_AUDIT_ORIGIN_PDF") or DEFAULT_PDF_DIR / "original.pdf"
    revised = _env_path("PDF_AUDIT_REVISED_PDF") or DEFAULT_PDF_DIR / "revised.pdf"
    if not origin.exists():
        pytest.skip(f"Missing origin PDF: {origin}")
    if not revised.exists():
        pytest.skip(f"Missing revised PDF: {revised}")
    return origin.resolve(), revised.resolve()


def _tree_stats(tree: Any) -> dict[str, int]:
    stats = {
        "sections": 0,
        "blocks": 0,
        "spans": 0,
        "text_chars": 0,
        "images": len(getattr(tree, "meta", {}).get("images", []) or []),
        "tables": len(getattr(tree, "meta", {}).get("tables", []) or []),
    }

    def visit_section(section: Any) -> None:
        stats["sections"] += 1
        for block in getattr(section, "children_blocks", []) or []:
            visit_block(block)
        for child in getattr(section, "children_sections", []) or []:
            visit_section(child)

    def visit_block(block: Any) -> None:
        stats["blocks"] += 1
        text = str(getattr(block, "text", "") or getattr(block, "full_text", "") or "")
        stats["text_chars"] += len(text.strip())
        for span in getattr(block, "spans", []) or []:
            stats["spans"] += 1

    for region in getattr(tree, "regions", []) or []:
        for block in getattr(region, "children_blocks", []) or []:
            visit_block(block)
        for section in getattr(region, "children_sections", []) or []:
            visit_section(section)
    return stats


def _has_scanned_pdf_warning(tree: Any) -> bool:
    warnings = " ".join(str(item) for item in getattr(tree, "warnings", []) or [])
    return "OCR" in warnings or "未提取到文本块" in warnings


def _load_local_qwen_key() -> None:
    if not DEFAULT_LOCAL_QWEN_KEYS_FILE.exists():
        return
    try:
        payload = json.loads(DEFAULT_LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    key = str(
        payload.get("rag_api_key")
        or payload.get("dashscope_api_key")
        or payload.get("api_key")
        or ""
    ).strip()
    if key:
        os.environ.setdefault(RAG_API_KEY_ENV, key)
        os.environ.setdefault("DASHSCOPE_API_KEY", key)


def _env_path(name: str) -> Path | None:
    value = os.getenv(name, "").strip().strip('"')
    return Path(value).resolve() if value else None


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "y", "on"}
