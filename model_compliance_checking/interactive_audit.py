from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REVISION_ALIGN_DIR = PROJECT_ROOT / "model_revision_align"
if str(REVISION_ALIGN_DIR) not in sys.path:
    sys.path.insert(0, str(REVISION_ALIGN_DIR))

from model_compliance_checking.compliance_gate import (
    QwenCommentComplianceGate,
    QwenCommentComplianceGateConfig,
    QwenComplianceGate,
    QwenComplianceGateConfig,
    build_comment_compliance_inputs,
    build_comment_compliance_review_report,
    build_compliance_review_report,
    load_relevant_evidence_sets,
)
from model_compliance_checking.compliance_gate.request_comment_gate import RequestUnitRecord
from model_compliance_checking.to_retrival.evidence_unit_generate import EvidenceUnitGenerate
from model_compliance_checking.to_retrival.index import EvidenceIndex, evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag import (
    EvidenceCandidateRetrieverConfig,
    EvidenceSetOptimizerConfig,
    HybridEvidenceRagRetriever,
    HybridEvidenceRagRetrieverConfig,
    RagEmbeddingConfig,
)
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_compliance_checking.to_retrival.schemas import EvidenceUnit, RelevantEvidenceSet, RevisionAlignmentPayload
from model_request_extract_llm.request_unit.llm import RequestExtractLLMConfig, RequestExtractLLMProviderConfig, build_request_extract_llm
from model_request_extract_llm.request_unit.models import CoreRequestUnit
from model_request_extract_llm.request_unit.pipeline import RequestExtractLLMPipeline
from model_request_extract_llm.request_unit.serialization import request_units_to_payload
from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal
from model_revision_align.section_aligner import align_document_trees
from model_revision_align.span_aligner import SpanAligner


DEFAULT_REPORT_ROOT = PROJECT_ROOT / "report" / "interactive_audit"
DEFAULT_LOCAL_QWEN_KEYS_FILE = PROJECT_ROOT / "config" / "local_qwen_keys.json"
DEFAULT_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"
REQUEST_EXTRACT_API_KEY_ENV = "DASHSCOPE_API_KEY"
INTERACTIVE_AUDIT_VERSION = "interactive_document_compliance_audit_v2_docx_pdf"


class InteractiveAuditError(RuntimeError):
    """User-facing pipeline error with stage context."""


@dataclass(frozen=True)
class InteractiveAuditConfig:
    output_root: Path = DEFAULT_REPORT_ROOT
    local_qwen_keys_file: Path = DEFAULT_LOCAL_QWEN_KEYS_FILE
    qwen_api_key_env_var: str = RAG_API_KEY_ENV
    qwen_base_url: str = DEFAULT_QWEN_BASE_URL
    request_extract_model: str = "qwen-plus"
    embedding_model: str = "text-embedding-v4"
    eu_selector_model: str = "qwen-plus"
    compliance_model: str = "qwen-plus"
    final_evidence_limit: int = 12
    recall_top_k_per_query: int = 32
    recall_max_internal_eus: int = 120
    recall_max_precision_eus: int = 16
    eu_selector_max_candidates: int = 16
    eu_selector_candidate_text_chars: int = 360
    compliance_candidate_text_chars: int = 900
    qwen_timeout_seconds: float = 90.0
    qwen_max_retries: int = 1
    qwen_retry_attempts: int = 2
    qwen_retry_sleep_seconds: float = 1.5
    force: bool = False
    request_comment_line_mode: bool = False


def run_document_compliance_audit(
    *,
    origin_docx: str | Path,
    revised_docx: str | Path,
    request_comment: str,
    config: InteractiveAuditConfig | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg = config or InteractiveAuditConfig()
    origin_path = Path(origin_docx).resolve()
    revised_path = Path(revised_docx).resolve()
    _validate_inputs(origin_path, revised_path, request_comment)
    _configure_runtime(cfg)

    input_hash = compute_input_hash(
        origin_path,
        revised_path,
        request_comment,
        request_comment_line_mode=cfg.request_comment_line_mode,
    )
    run_dir = Path(output_dir).resolve() if output_dir else _default_run_dir(cfg.output_root, input_hash)
    run_dir.mkdir(parents=True, exist_ok=True)
    final_result_path = run_dir / "audit_result.json"
    if final_result_path.exists() and not cfg.force:
        return json.loads(final_result_path.read_text(encoding="utf-8"))

    timings: dict[str, float] = {}
    total_start = perf_counter()

    evidence_units = _load_or_build_evidence_units(
        run_dir=run_dir,
        origin_docx=origin_path,
        revised_docx=revised_path,
        timings=timings,
        force=cfg.force,
    )
    request_units = _load_or_extract_request_units(
        run_dir=run_dir,
        request_comment=request_comment,
        cfg=cfg,
        timings=timings,
        force=cfg.force,
    )
    relevant_sets = _load_or_retrieve_evidence(
        run_dir=run_dir,
        request_units=request_units,
        evidence_units=evidence_units,
        cfg=cfg,
        timings=timings,
        force=cfg.force,
    )
    ru_decisions, comment_decisions = _run_compliance_gate(
        run_dir=run_dir,
        request_units=request_units,
        relevant_sets=relevant_sets,
        cfg=cfg,
        timings=timings,
    )

    ru_report = build_compliance_review_report(
        ru_decisions,
        source={
            "origin_docx": str(origin_path),
            "revised_docx": str(revised_path),
            "request_units_file": str(run_dir / "request_units.json"),
            "retrieved_evidence_file": str(run_dir / "retrieved_evidence_units.json"),
        },
    )
    comment_report = build_comment_compliance_review_report(
        comment_decisions,
        source={
            "origin_docx": str(origin_path),
            "revised_docx": str(revised_path),
            "request_units_file": str(run_dir / "request_units.json"),
            "retrieved_evidence_file": str(run_dir / "retrieved_evidence_units.json"),
        },
    )
    _write_json(run_dir / "ru_compliance_reviews.json", ru_report)
    _write_json(run_dir / "comment_compliance_reviews.json", comment_report)

    timings["total_seconds"] = round(perf_counter() - total_start, 6)
    result = {
        "run_id": run_dir.name,
        "input_hash": input_hash,
        "output_dir": str(run_dir),
        "source": {
            "origin_docx": str(origin_path),
            "revised_docx": str(revised_path),
            "request_comment": request_comment,
        },
        "summary": {
            "request_units": len(request_units),
            "evidence_units": len(evidence_units),
            "retrieved_sets": len(relevant_sets),
            "ru_compliance": ru_report["summary"],
            "comment_compliance": comment_report["summary"],
            "timings": timings,
        },
        "reports": {
            "request_units": str(run_dir / "request_units.json"),
            "evidence_units": str(run_dir / "evidence_units.json"),
            "retrieved_evidence_units": str(run_dir / "retrieved_evidence_units.json"),
            "ru_compliance_reviews": str(run_dir / "ru_compliance_reviews.json"),
            "comment_compliance_reviews": str(run_dir / "comment_compliance_reviews.json"),
        },
        "ru_reviews": ru_report["reviews"],
        "comment_reviews": comment_report["reviews"],
    }
    _write_json(final_result_path, result)
    return result


def compute_input_hash(
    origin_docx: Path,
    revised_docx: Path,
    request_comment: str,
    *,
    request_comment_line_mode: bool = False,
) -> str:
    digest = hashlib.sha256()
    digest.update(INTERACTIVE_AUDIT_VERSION.encode("utf-8"))
    if request_comment_line_mode:
        digest.update(b"request_comment_line_mode=true")
    for path in [origin_docx, revised_docx]:
        digest.update(path.name.encode("utf-8", errors="ignore"))
        digest.update(path.read_bytes())
    digest.update((request_comment or "").strip().encode("utf-8"))
    return digest.hexdigest()


def build_revision_alignment_payload(origin_docx: str | Path, revised_docx: str | Path) -> RevisionAlignmentPayload:
    old_doc = build_document_tree(str(origin_docx))
    new_doc = build_document_tree(str(revised_docx))
    tree_result = align_document_trees(old_doc, new_doc)
    old_sections = _collect_sections(old_doc)
    new_sections = _collect_sections(new_doc)
    old_blocks = _collect_blocks(old_doc)
    new_blocks = _collect_blocks(new_doc)
    block_aligner = BlockAligner()
    span_aligner = SpanAligner()
    block_matches: list[object] = []
    span_matches: list[object] = []

    for section_alignment in _flatten_section_alignments(tree_result):
        status = getattr(section_alignment, "status", "")
        old_section_id = getattr(section_alignment, "old_section_id", None)
        new_section_id = getattr(section_alignment, "new_section_id", None)
        if status not in {"matched", "renamed", "moved"}:
            continue
        if not old_section_id or not new_section_id:
            continue
        old_section = old_sections.get(old_section_id)
        new_section = new_sections.get(new_section_id)
        if old_section is None or new_section is None:
            continue

        section_block_matches = block_aligner.align_sections(old_section, new_section)
        block_matches.extend(section_block_matches)
        for block_match in section_block_matches:
            old_ids = list(getattr(block_match, "old_block_ids", []) or [])
            new_ids = list(getattr(block_match, "new_block_ids", []) or [])
            if not old_ids and not new_ids:
                continue
            span_matches.extend(span_aligner.align_block_match(block_match, old_blocks, new_blocks))

    multimodal_result = align_multimodal(old_doc, new_doc)
    return RevisionAlignmentPayload(
        section_alignments=list(getattr(tree_result, "section_alignments", []) or []),
        block_matches=block_matches,
        span_matches=span_matches,
        multimodal_matches=multimodal_result.all_matches(),
    )


def _load_or_build_evidence_units(
    *,
    run_dir: Path,
    origin_docx: Path,
    revised_docx: Path,
    timings: dict[str, float],
    force: bool,
) -> list[EvidenceUnit]:
    evidence_file = run_dir / "evidence_units.json"
    if evidence_file.exists() and not force:
        start = perf_counter()
        payload = json.loads(evidence_file.read_text(encoding="utf-8"))
        timings["load_evidence_units_seconds"] = round(perf_counter() - start, 6)
        return [evidence_unit_from_payload(item) for item in payload.get("evidence_units", [])]

    start = perf_counter()
    revision_payload = build_revision_alignment_payload(origin_docx, revised_docx)
    evidence_units = EvidenceUnitGenerate().normalize(revision_payload)
    timings["alignment_and_eu_generation_seconds"] = round(perf_counter() - start, 6)
    _write_json(
        evidence_file,
        {
            "source": {"origin_docx": str(origin_docx), "revised_docx": str(revised_docx)},
            "counts": {"evidence_units": len(evidence_units)},
            "evidence_units": [unit.to_dict() for unit in evidence_units],
        },
    )
    return evidence_units


def _load_or_extract_request_units(
    *,
    run_dir: Path,
    request_comment: str,
    cfg: InteractiveAuditConfig,
    timings: dict[str, float],
    force: bool,
) -> list[tuple[str, CoreRequestUnit]]:
    request_units_file = run_dir / "request_units.json"
    if request_units_file.exists() and not force:
        start = perf_counter()
        payload = json.loads(request_units_file.read_text(encoding="utf-8"))
        timings["load_request_units_seconds"] = round(perf_counter() - start, 6)
        return [
            (str(item.get("request_id") or f"C01-RU{index:02d}"), request_unit_from_payload(item))
            for index, item in enumerate(payload.get("request_units", []), start=1)
        ]

    start = perf_counter()
    llm = build_request_extract_llm(
        RequestExtractLLMProviderConfig(
            provider="qwen_chat",
            model=cfg.request_extract_model,
            api_key_env_var=cfg.qwen_api_key_env_var,
            base_url=cfg.qwen_base_url,
            temperature=0.0,
        )
    )
    pipeline = RequestExtractLLMPipeline(
        llm_client=llm,
        config=RequestExtractLLMConfig(use_parser_fallback=False, fail_open=False),
    )
    comment_items = _request_comment_items(request_comment, line_mode=cfg.request_comment_line_mode)
    try:
        request_units: list[tuple[str, CoreRequestUnit]] = []
        export_records: list[_RequestUnitExportRecord] = []
        for comment_index, comment_text in enumerate(comment_items, start=1):
            comment_id = f"C{comment_index:02d}"
            units = pipeline.run(comment_text)
            if not units:
                raise RuntimeError(f"RequestUnit extraction returned no units for {comment_id}.")
            for unit_index, unit in enumerate(units, start=1):
                request_id = f"{comment_id}-RU{unit_index:02d}"
                request_units.append((request_id, unit))
                export_records.append(
                    _RequestUnitExportRecord(
                        request_id=request_id,
                        comment_id=comment_id,
                        comment_text=comment_text,
                        request_unit=unit,
                    )
                )
    except Exception as exc:
        raise _stage_error(
            "RU 抽取",
            exc,
            cfg,
            "正在调用 Qwen 将 RequestComment 拆成 RequestUnit。",
        ) from exc
    if not request_units:
        raise RuntimeError("RequestUnit extraction returned no units; cannot continue compliance audit.")
    timings["request_unit_extraction_seconds"] = round(perf_counter() - start, 6)

    payload = request_units_to_payload(
        [
            _RequestUnitExportRecord(
                request_id=request_id,
                comment_id="C01",
                comment_text=request_comment,
                request_unit=unit,
            )
            for request_id, unit in request_units
        ]
    )
    payload = request_units_to_payload(export_records)
    for request_id, item in zip([item[0] for item in request_units], payload["request_units"]):
        item["request_id"] = request_id
    _write_json(
        request_units_file,
        {
            "source": {
                "request_comment": request_comment,
                "request_comment_line_mode": cfg.request_comment_line_mode,
                "request_comment_items": comment_items,
            },
            "counts": {"request_units": len(request_units)},
            "request_units": payload["request_units"],
        },
    )
    return request_units


def _request_comment_items(request_comment: str, *, line_mode: bool) -> list[str]:
    if not line_mode:
        text = (request_comment or "").strip()
        return [text] if text else []
    return [
        line.strip()
        for line in (request_comment or "").splitlines()
        if line.strip()
    ]


def _load_or_retrieve_evidence(
    *,
    run_dir: Path,
    request_units: list[tuple[str, CoreRequestUnit]],
    evidence_units: list[EvidenceUnit],
    cfg: InteractiveAuditConfig,
    timings: dict[str, float],
    force: bool,
) -> list[RelevantEvidenceSet]:
    retrieved_file = run_dir / "retrieved_evidence_units.json"
    if retrieved_file.exists() and not force:
        start = perf_counter()
        relevant_sets = load_relevant_evidence_sets(retrieved_file)
        timings["load_retrieved_evidence_seconds"] = round(perf_counter() - start, 6)
        return relevant_sets

    start = perf_counter()
    retriever = _build_rag_retriever(cfg)
    evidence_index = EvidenceIndex(evidence_units)
    try:
        traces = [
            retriever.retrieve_trace(unit, evidence_index, limit=cfg.final_evidence_limit, request_id=request_id)
            for request_id, unit in request_units
        ]
    except Exception as exc:
        raise _stage_error(
            "证据检索/精确层",
            exc,
            cfg,
            "正在调用 Qwen embedding 或 EU selector。",
        ) from exc
    timings["evidence_retrieval_seconds"] = round(perf_counter() - start, 6)
    _write_json(
        retrieved_file,
        {
            "source": {
                "request_units_file": str(run_dir / "request_units.json"),
                "evidence_units_file": str(run_dir / "evidence_units.json"),
            },
            "note": "Selected EvidenceUnits for each RequestUnit. Compliance judgement is not performed here.",
            "request_unit_evidence_units": [
                _relevant_set_report_item(trace.request_id, trace.request_text, trace.relevant_evidence_set)
                for trace in traces
            ],
        },
    )
    return [trace.relevant_evidence_set for trace in traces]


def _run_compliance_gate(
    *,
    run_dir: Path,
    request_units: list[tuple[str, CoreRequestUnit]],
    relevant_sets: list[RelevantEvidenceSet],
    cfg: InteractiveAuditConfig,
    timings: dict[str, float],
) -> tuple[list[Any], list[Any]]:
    request_by_id = dict(request_units)
    ru_gate = QwenComplianceGate(
        QwenComplianceGateConfig(
            qwen_model=cfg.compliance_model,
            qwen_api_key_env_var=cfg.qwen_api_key_env_var,
            qwen_base_url=cfg.qwen_base_url,
            qwen_cache_path=str(PROJECT_ROOT / "report" / "rag_llm_cache" / "qwen_compliance_decisions.json"),
            qwen_retry_attempts=cfg.qwen_retry_attempts,
            qwen_retry_sleep_seconds=cfg.qwen_retry_sleep_seconds,
            qwen_candidate_text_chars=cfg.compliance_candidate_text_chars,
        )
    )
    start = perf_counter()
    try:
        ru_decisions = [
            ru_gate.evaluate(request_by_id[relevant_set.request_id], relevant_set, request_id=relevant_set.request_id)
            for relevant_set in relevant_sets
            if relevant_set.request_id in request_by_id
        ]
    except Exception as exc:
        raise _stage_error(
            "RU 合规判定",
            exc,
            cfg,
            "正在调用 Qwen 判断单个 RequestUnit 是否满足。",
        ) from exc
    timings["ru_compliance_seconds"] = round(perf_counter() - start, 6)

    request_payload = json.loads((run_dir / "request_units.json").read_text(encoding="utf-8"))
    record_by_id = {
        str(item.get("request_id")): RequestUnitRecord(
            request_id=str(item.get("request_id")),
            comment_id=str(item.get("comment_id") or "C01"),
            comment_text=str(item.get("comment_text") or ""),
            request_unit=request_unit_from_payload(item),
        )
        for item in request_payload.get("request_units", [])
    }
    records = [record_by_id[request_id] for request_id, _ in request_units if request_id in record_by_id]
    comment_inputs = build_comment_compliance_inputs(records, ru_decisions)
    comment_gate = QwenCommentComplianceGate(
        QwenCommentComplianceGateConfig(
            qwen_model=cfg.compliance_model,
            qwen_api_key_env_var=cfg.qwen_api_key_env_var,
            qwen_base_url=cfg.qwen_base_url,
            qwen_cache_path=str(PROJECT_ROOT / "report" / "rag_llm_cache" / "qwen_comment_compliance_decisions.json"),
            qwen_retry_attempts=cfg.qwen_retry_attempts,
            qwen_retry_sleep_seconds=cfg.qwen_retry_sleep_seconds,
        )
    )
    start = perf_counter()
    try:
        comment_decisions = comment_gate.evaluate_batch(comment_inputs)
    except Exception as exc:
        raise _stage_error(
            "Comment 合规聚合",
            exc,
            cfg,
            "正在调用 Qwen 聚合 RU 判定结果。",
        ) from exc
    timings["comment_compliance_seconds"] = round(perf_counter() - start, 6)
    return ru_decisions, comment_decisions


def _build_rag_retriever(cfg: InteractiveAuditConfig) -> HybridEvidenceRagRetriever:
    return HybridEvidenceRagRetriever(
        config=HybridEvidenceRagRetrieverConfig(
            embedding=RagEmbeddingConfig(
                backend="qwen",
                qwen_model=cfg.embedding_model,
                qwen_api_key_env_var=cfg.qwen_api_key_env_var,
                qwen_base_url=cfg.qwen_base_url,
                qwen_cache_path=str(PROJECT_ROOT / "report" / "rag_embedding_cache" / "qwen_embeddings.json"),
            ),
            evidence_candidate_retriever=EvidenceCandidateRetrieverConfig(
                top_k_per_query_view=cfg.recall_top_k_per_query,
                max_internal_hits=cfg.recall_max_internal_eus,
                max_compressed_hits=cfg.recall_max_precision_eus,
            ),
            evidence_set_optimizer=EvidenceSetOptimizerConfig(
                llm_qwen_model=cfg.eu_selector_model,
                llm_qwen_api_key_env_var=cfg.qwen_api_key_env_var,
                llm_qwen_base_url=cfg.qwen_base_url,
                llm_qwen_cache_path=str(PROJECT_ROOT / "report" / "rag_llm_cache" / "qwen_eu_selector_teacher_labels.json"),
                llm_max_candidates=cfg.eu_selector_max_candidates,
                llm_candidate_text_chars=cfg.eu_selector_candidate_text_chars,
            ),
        )
    )


def _relevant_set_report_item(request_id: str, request_text: str, relevant_set: RelevantEvidenceSet) -> dict[str, Any]:
    binding_by_id = {
        binding.evidence_id: binding.to_dict()
        for binding in relevant_set.evidence_bindings
    }
    return {
        "request_id": request_id,
        "request_text": request_text,
        "relevant_evidence_count": len(relevant_set.relevant_evidence),
        "selected_evidence_ids": [
            candidate.evidence_unit.evidence_id
            for candidate in relevant_set.relevant_evidence
        ],
        "missing_ru_fields": list(relevant_set.missing_ru_fields),
        "evidence_bindings": [binding.to_dict() for binding in relevant_set.evidence_bindings],
        "evidence_units": [
            _candidate_report_item(candidate, rank, binding_by_id)
            for rank, candidate in enumerate(relevant_set.relevant_evidence, start=1)
        ],
    }


def _candidate_report_item(candidate: Any, rank: int, binding_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    unit = candidate.evidence_unit
    binding = binding_by_id.get(unit.evidence_id, {})
    return {
        "rank": rank,
        "evidence_id": unit.evidence_id,
        "edit_type": unit.edit_type,
        "alignment_type": unit.alignment_type,
        "modality_type": unit.modality_type,
        "candidate_score": candidate.score,
        "covered_slots": list(candidate.covered_slots),
        "missing_slots": list(candidate.missing_slots),
        "old_id": unit.old_id,
        "new_id": unit.new_id,
        "old_text": unit.old_text,
        "new_text": unit.new_text,
        "old_path": list(unit.old_path),
        "new_path": list(unit.new_path),
    }


def _collect_sections(doc_root: Any) -> dict[str, Any]:
    section_map: dict[str, Any] = {}

    def visit(section: Any) -> None:
        section_id = getattr(section, "section_id", None)
        if section_id:
            section_map[str(section_id)] = section
        for child in getattr(section, "children_sections", []) or []:
            visit(child)

    for region in getattr(doc_root, "regions", []) or []:
        for section in getattr(region, "children_sections", []) or []:
            visit(section)
    return section_map


def _collect_blocks(doc_root: Any) -> dict[str, Any]:
    block_map: dict[str, Any] = {}

    def visit(section: Any) -> None:
        for block in getattr(section, "children_blocks", []) or []:
            block_id = getattr(block, "block_id", None)
            if block_id:
                block_map[str(block_id)] = block
        for child in getattr(section, "children_sections", []) or []:
            visit(child)

    for region in getattr(doc_root, "regions", []) or []:
        for block in getattr(region, "children_blocks", []) or []:
            block_id = getattr(block, "block_id", None)
            if block_id:
                block_map[str(block_id)] = block
        for section in getattr(region, "children_sections", []) or []:
            visit(section)
    return block_map


def _flatten_section_alignments(tree_alignment_result: Any) -> list[Any]:
    if hasattr(tree_alignment_result, "flatten_sections"):
        return list(tree_alignment_result.flatten_sections())
    out: list[Any] = []

    def visit(items: Iterable[Any]) -> None:
        for item in items:
            out.append(item)
            visit(getattr(item, "children", []) or [])

    visit(getattr(tree_alignment_result, "section_alignments", []) or [])
    return out


def _configure_runtime(cfg: InteractiveAuditConfig) -> None:
    _load_local_qwen_config(cfg)
    os.environ["RAG_QWEN_TIMEOUT_SECONDS"] = str(cfg.qwen_timeout_seconds)
    os.environ["RAG_QWEN_MAX_RETRIES"] = str(cfg.qwen_max_retries)
    os.environ["DOC_COMPARE_OPENAI_TIMEOUT_SECONDS"] = str(cfg.qwen_timeout_seconds)
    os.environ["DOC_COMPARE_OPENAI_MAX_RETRIES"] = str(cfg.qwen_max_retries)
    _clear_broken_local_proxy_env()


def _stage_error(stage: str, exc: Exception, cfg: InteractiveAuditConfig, action: str) -> InteractiveAuditError:
    error_text = " ".join([type(exc).__name__, str(exc)]).strip()
    if _is_network_error(exc):
        message = "\n".join(
            [
                f"{stage}阶段连接 Qwen 失败。",
                f"当前动作：{action}",
                f"模型：{cfg.request_extract_model if stage == 'RU 抽取' else cfg.compliance_model}",
                f"Base URL：{cfg.qwen_base_url}",
                f"API Key 环境变量：{cfg.qwen_api_key_env_var}",
                f"超时设置：{cfg.qwen_timeout_seconds}s，SDK retries={cfg.qwen_max_retries}，业务 retries={cfg.qwen_retry_attempts}",
                "处理建议：检查网络/代理是否能访问 dashscope.aliyuncs.com；确认 config/local_qwen_keys.json 或 RAG_DASHSCOPE_API_KEY 有效；如果网络慢，把侧边栏 Qwen timeout seconds 调大后重试。",
                f"底层错误：{error_text}",
            ]
        )
        return InteractiveAuditError(message)
    return InteractiveAuditError(f"{stage}阶段失败。当前动作：{action}\n底层错误：{error_text}")


def _is_network_error(exc: Exception) -> bool:
    text = " ".join([type(exc).__name__, str(exc)]).lower()
    return any(
        marker in text
        for marker in [
            "apiconnectionerror",
            "api connection error",
            "connection error",
            "connecterror",
            "connecttimeout",
            "readtimeout",
            "timeout",
            "timed out",
            "remoteprotocolerror",
            "winerror 10061",
            "actively refused",
            "connection aborted",
        ]
    )


def _load_local_qwen_config(cfg: InteractiveAuditConfig) -> None:
    path = cfg.local_qwen_keys_file
    if not path.exists():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    key = str(
        payload.get("rag_api_key")
        or payload.get("dashscope_api_key")
        or payload.get("api_key")
        or ""
    ).strip()
    if not key:
        return
    os.environ.setdefault(cfg.qwen_api_key_env_var, key)
    os.environ.setdefault(RAG_API_KEY_ENV, key)
    os.environ.setdefault(REQUEST_EXTRACT_API_KEY_ENV, key)


def _clear_broken_local_proxy_env() -> None:
    for name in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
        value = os.getenv(name, "").strip().lower().rstrip("/")
        if value in {"http://127.0.0.1:9", "https://127.0.0.1:9", "http://localhost:9", "https://localhost:9"}:
            os.environ.pop(name, None)


def _validate_inputs(origin_docx: Path, revised_docx: Path, request_comment: str) -> None:
    if not origin_docx.exists():
        raise FileNotFoundError(f"origin_docx does not exist: {origin_docx}")
    if not revised_docx.exists():
        raise FileNotFoundError(f"revised_docx does not exist: {revised_docx}")
    supported_suffixes = {".docx", ".pdf"}
    if origin_docx.suffix.lower() not in supported_suffixes:
        raise ValueError(f"origin_docx must be a .docx or .pdf file: {origin_docx}")
    if revised_docx.suffix.lower() not in supported_suffixes:
        raise ValueError(f"revised_docx must be a .docx or .pdf file: {revised_docx}")
    if not (request_comment or "").strip():
        raise ValueError("request_comment must not be empty.")


def _default_run_dir(output_root: Path, input_hash: str) -> Path:
    short_hash = input_hash[:12]
    output_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_root.glob(f"*-{short_hash}-interactive-audit"))
    if existing:
        return existing[-1]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return output_root / f"{timestamp}-{short_hash}-interactive-audit"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class _RequestUnitExportRecord:
    request_id: str
    comment_id: str
    comment_text: str
    request_unit: CoreRequestUnit


def new_upload_session_dir(root: str | Path | None = None) -> Path:
    base = Path(root) if root else PROJECT_ROOT / "report" / "interactive_audit_uploads"
    session_dir = base / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir
