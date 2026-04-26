from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Iterable

import pytest

from model_compliance_checking.to_retrival.evidence_unit_generate import EvidenceUnitGenerate
from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.rag import (
    HybridEvidenceRagRetriever,
    HybridEvidenceRagRetrieverConfig,
    PairwiseEvidenceVerifierConfig,
    RagEmbeddingConfig,
)
from model_compliance_checking.to_retrival.schemas import EvidenceUnit, RelevantEvidenceSet, RevisionDiffBundle
from model_compliance_checking.to_retrival.index import evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_request_extract_llm.request_unit import RequestExtractLLMProviderConfig, RequestExtractLLMPipeline, build_request_extract_llm
from model_request_extract_llm.request_unit.serialization import request_units_to_payload
from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal
from model_revision_align.section_aligner import align_document_trees
from model_revision_align.span_aligner import SpanAligner


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / "report" / "qwen_docx_rag_test"
GLOBAL_RAG_CACHE_PATH = ROOT / "report" / "rag_embedding_cache" / "qwen_embeddings.json"
GLOBAL_RAG_LLM_CACHE_PATH = ROOT / "report" / "rag_llm_cache" / "qwen_pairwise_decisions.json"
LOCAL_QWEN_KEYS_FILE = ROOT / "config" / "local_qwen_keys.json"
REQUEST_UNIT_API_KEY_ENV = "REQUEST_UNIT_DASHSCOPE_API_KEY"
RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"


def _env_path(name: str, config_key: str, config: dict | None = None) -> Path | None:
    config = config or {}
    value = os.getenv(name, "").strip().strip('"') or str(config.get(config_key) or "").strip().strip('"')
    return Path(value).resolve() if value else None


def _load_local_qwen_config() -> dict:
    if not LOCAL_QWEN_KEYS_FILE.exists():
        return {}
    payload = json.loads(LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    request_unit_key = str(payload.get("request_unit_api_key") or "").strip()
    rag_key = str(payload.get("rag_api_key") or "").strip()
    if request_unit_key:
        os.environ.setdefault(REQUEST_UNIT_API_KEY_ENV, request_unit_key)
    if rag_key:
        os.environ.setdefault(RAG_API_KEY_ENV, rag_key)
    return payload


def _require_real_qwen_inputs() -> tuple[Path, Path, Path]:
    local_config = _load_local_qwen_config()

    old_docx = _env_path("DOC_COMPARE_OLD_DOCX", "old_docx", local_config)
    new_docx = _env_path("DOC_COMPARE_NEW_DOCX", "new_docx", local_config)
    request_comment = _env_path("DOC_COMPARE_REQUEST_COMMENT", "request_comment", local_config)
    missing = [
        name
        for name, value in [
            ("DOC_COMPARE_OLD_DOCX", old_docx),
            ("DOC_COMPARE_NEW_DOCX", new_docx),
            ("DOC_COMPARE_REQUEST_COMMENT", request_comment),
        ]
        if value is None
    ]
    if missing:
        pytest.skip(f"Missing required path env vars: {', '.join(missing)}")

    for path in [old_docx, new_docx, request_comment]:
        if path is None or not path.exists():
            pytest.fail(f"Input path does not exist: {path}")

    missing_keys = [name for name in [REQUEST_UNIT_API_KEY_ENV, RAG_API_KEY_ENV] if not os.getenv(name, "").strip()]
    if missing_keys:
        pytest.skip(f"Missing Qwen API key env vars: {', '.join(missing_keys)}")

    return old_docx, new_docx, request_comment


def _read_request_comment(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise ImportError("python-docx is required to read requestComment .docx files.") from exc

        document = Document(str(path))
        texts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [" ".join(cell.text.split()).strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    texts.append(" | ".join(cells))
        return "\n\n".join(texts).strip()

    return path.read_text(encoding=os.getenv("REQUEST_COMMENT_ENCODING", "utf-8")).strip()


def _split_request_comments(raw_text: str) -> list[str]:
    text = (raw_text or "").strip()
    if not text:
        return []

    blocks = [block.strip() for block in re.split(r"(?:\r?\n){2,}", text) if block.strip()]
    if len(blocks) > 1:
        return blocks

    return [line.strip() for line in text.splitlines() if line.strip()]


def _extract_request_units_with_comment_metadata(request_comment: str, request_llm: object) -> list[object]:
    pipeline = RequestExtractLLMPipeline(llm_client=request_llm)
    comment_texts = _split_request_comments(request_comment)
    request_units: list[object] = []
    for index, comment_text in enumerate(comment_texts, start=1):
        units = pipeline.run(comment_text)
        comment_id = f"RC{index:02d}"
        for unit in units:
            setattr(unit, "comment_id", comment_id)
            setattr(unit, "comment_text", comment_text)
            request_units.append(unit)
    return request_units


def _flatten_section_alignments(section_result: object) -> list[object]:
    if hasattr(section_result, "flatten_sections"):
        return list(section_result.flatten_sections())

    items: list[object] = []

    def visit(nodes: Iterable[object]) -> None:
        for node in nodes:
            items.append(node)
            visit(getattr(node, "children", []) or [])

    visit(getattr(section_result, "section_alignments", []) or [])
    return items


def _build_revision_evidence_units(old_docx: Path, new_docx: Path) -> list[EvidenceUnit]:
    old_tree = build_document_tree(str(old_docx))
    new_tree = build_document_tree(str(new_docx))
    section_result = align_document_trees(old_tree, new_tree, min_match_score=float(os.getenv("DOC_COMPARE_SECTION_MIN_SCORE", "0.54")))

    old_sections = {section.section_id: section for section in old_tree.all_sections()}
    new_sections = {section.section_id: section for section in new_tree.all_sections()}
    matched_sections = [
        item
        for item in _flatten_section_alignments(section_result)
        if getattr(item, "status", "") in {"matched", "renamed", "moved"}
        and getattr(item, "old_section_id", None)
        and getattr(item, "new_section_id", None)
    ]

    max_sections = int(os.getenv("DOC_COMPARE_MAX_SECTIONS", "0") or "0")
    if max_sections > 0:
        matched_sections = matched_sections[:max_sections]

    block_aligner = BlockAligner()
    block_matches = []
    for item in matched_sections:
        old_section = old_sections.get(item.old_section_id)
        new_section = new_sections.get(item.new_section_id)
        if old_section is None or new_section is None:
            continue
        block_matches.extend(block_aligner.align_sections(old_section, new_section))

    old_blocks = {block.block_id: block for section in old_tree.all_sections() for block in section.children_blocks}
    new_blocks = {block.block_id: block for section in new_tree.all_sections() for block in section.children_blocks}
    span_matches = SpanAligner().align_block_matches(block_matches, old_blocks, new_blocks) if block_matches else []
    multimodal_matches = align_multimodal(old_tree, new_tree).all_matches()

    return EvidenceUnitGenerate().normalize(
        RevisionDiffBundle(
            section_alignments=section_result.section_alignments,
            block_matches=block_matches,
            span_matches=span_matches,
            multimodal_matches=multimodal_matches,
        )
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def _load_evidence_units(path: Path) -> list[EvidenceUnit]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [evidence_unit_from_payload(item) for item in payload.get("evidence_units", [])]


def _load_request_units(path: Path) -> list[object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [request_unit_from_payload(item) for item in payload.get("request_units", [])]


def _load_gold_relevance() -> dict[str, set[str]]:
    path_text = os.getenv("RAG_GOLD_RELEVANCE_FILE", "").strip().strip('"')
    if not path_text:
        return {}
    path = Path(path_text).resolve()
    if not path.exists():
        pytest.fail(f"Gold relevance file does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "items" in payload:
        return {
            str(item.get("request_id")): {str(eid) for eid in item.get("relevant_evidence_ids", []) if str(eid)}
            for item in payload.get("items", [])
        }
    if isinstance(payload, dict) and "gold" in payload:
        payload = payload["gold"]
    if isinstance(payload, dict):
        return {
            str(request_id): {str(eid) for eid in evidence_ids if str(eid)}
            for request_id, evidence_ids in payload.items()
            if isinstance(evidence_ids, list)
        }
    pytest.fail(f"Unsupported gold relevance file format: {path}")
    return {}


def _latest_reusable_qwen_run() -> tuple[Path, Path] | None:
    if not REPORT_ROOT.exists():
        return None
    for run_dir in sorted((item for item in REPORT_ROOT.iterdir() if item.is_dir()), key=lambda item: item.stat().st_mtime, reverse=True):
        evidence_output = run_dir / "evidence_units.json"
        request_output = run_dir / "request_units.json"
        if evidence_output.exists() and request_output.exists() and _has_non_empty_items(evidence_output, "evidence_units") and _has_non_empty_items(request_output, "request_units"):
            return evidence_output, request_output
    return None


def _has_non_empty_items(path: Path, key: str) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(payload.get(key))


def _build_rag_retriever() -> HybridEvidenceRagRetriever:
    return HybridEvidenceRagRetriever(
        config=HybridEvidenceRagRetrieverConfig(
            embedding=RagEmbeddingConfig(
                backend="qwen",
                qwen_model=os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("RAG_QWEN_EMBEDDING_CACHE", str(GLOBAL_RAG_CACHE_PATH)),
            ),
            pairwise_verifier=PairwiseEvidenceVerifierConfig(
                qwen_model=os.getenv("RAG_PAIRWISE_QWEN_MODEL", "qwen-plus"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("RAG_PAIRWISE_QWEN_CACHE", str(GLOBAL_RAG_LLM_CACHE_PATH)),
                qwen_max_candidates=int(os.getenv("RAG_PAIRWISE_MAX_CANDIDATES", "30")),
                qwen_batch_size=int(os.getenv("RAG_PAIRWISE_BATCH_SIZE", "8")),
            )
        )
    )


def _trace_stage_timing_summary(traces: Iterable[object]) -> dict[str, float]:
    keys = [
        "layered_recall_seconds",
        "recall_union_seconds",
        "link_verify_seconds",
        "pairwise_verify_seconds",
        "relevant_select_seconds",
        "total_seconds",
    ]
    trace_list = list(traces)
    if not trace_list:
        return {f"avg_{key}": 0.0 for key in keys}
    return {
        f"avg_{key}": round(
            sum(float((getattr(trace, "stage_timings", {}) or {}).get(key, 0.0) or 0.0) for trace in trace_list) / len(trace_list),
            6,
        )
        for key in keys
    }


def _build_real_qwen_intermediate_outputs(output_dir: Path) -> tuple[list[EvidenceUnit], list[object], Path, Path]:
    old_docx, new_docx, request_comment_path = _require_real_qwen_inputs()

    request_comment = _read_request_comment(request_comment_path)
    assert request_comment, f"Empty request comment document: {request_comment_path}"

    evidence_units = _build_revision_evidence_units(old_docx, new_docx)
    evidence_payload = {
        "source": {
            "old_docx": str(old_docx),
            "new_docx": str(new_docx),
        },
        "counts": {
            "total": len(evidence_units),
            "section": sum(1 for unit in evidence_units if unit.alignment_type == "section"),
            "block": sum(1 for unit in evidence_units if unit.alignment_type == "block"),
            "span": sum(1 for unit in evidence_units if unit.alignment_type == "span"),
            "multimodal": sum(1 for unit in evidence_units if unit.alignment_type == "multimodal"),
        },
        "evidence_units": [unit.to_dict() for unit in evidence_units],
    }
    evidence_output = output_dir / "evidence_units.json"
    _write_json(evidence_output, evidence_payload)

    request_llm = build_request_extract_llm(
        RequestExtractLLMProviderConfig(
            provider="qwen_chat",
            model=os.getenv("REQUEST_UNIT_QWEN_MODEL", "qwen-plus"),
            api_key_env_var=REQUEST_UNIT_API_KEY_ENV,
            temperature=0.0,
        )
    )
    request_units = _extract_request_units_with_comment_metadata(request_comment, request_llm)
    request_payload = {
        "source": {
            "request_comment_path": str(request_comment_path),
            "request_comment_count": len(_split_request_comments(request_comment)),
        },
        **request_units_to_payload(request_units),
    }
    request_output = output_dir / "request_units.json"
    _write_json(request_output, request_payload)

    return evidence_units, request_units, evidence_output, request_output


def _write_rag_outputs(
    *,
    output_dir: Path,
    evidence_units: list[EvidenceUnit],
    request_units: list[object],
    evidence_output: Path,
    request_output: Path,
) -> tuple[Path, Path]:
    step_start = perf_counter()
    evidence_index = EvidenceIndex(evidence_units)
    build_evidence_index_seconds = perf_counter() - step_start

    step_start = perf_counter()
    traces = _build_rag_retriever().retrieve_batch_traces(
        request_units,
        evidence_index,
        limit=int(os.getenv("RAG_PROOF_LIMIT", "12")),
    )
    rag_retrieval_total_seconds = perf_counter() - step_start
    relevant_sets = [trace.relevant_evidence_set for trace in traces]
    retrieval_payload = {
        "source": {
            "evidence_units_file": str(evidence_output),
            "request_units_file": str(request_output),
            "embedding_backend": "qwen",
            "embedding_cache_file": os.getenv("RAG_QWEN_EMBEDDING_CACHE", str(GLOBAL_RAG_CACHE_PATH)),
        },
        "note": "Retrieved evidence is the final relevant EvidenceUnit set after Qwen pairwise verification and relevant-evidence selection. Recall-first candidates are written to recall_candidate_pool.json.",
        "counts": {
            "request_units": len(request_units),
            "relevant_evidence_sets": len(relevant_sets),
            "unique_relevant_evidence_units": len(_unique_relevant_evidence_units(relevant_sets)),
        },
        "request_relevant_evidence_units": _request_relevant_evidence_units(relevant_sets),
    }
    retrieval_output = output_dir / "retrieved_evidence_units.json"
    _write_json(retrieval_output, retrieval_payload)

    diagnostics_output = output_dir / "retrieval_diagnostics.json"
    _write_json(
        diagnostics_output,
        {
            "source": {
                "evidence_units_file": str(evidence_output),
                "request_units_file": str(request_output),
                "retrieved_evidence_units_file": str(retrieval_output),
                "gold_relevance_file": os.getenv("RAG_GOLD_RELEVANCE_FILE", "").strip(),
            },
            "summary": _retrieval_quality_summary(traces, _load_gold_relevance()),
            "timings": {
                "build_evidence_index_seconds": round(build_evidence_index_seconds, 6),
                "rag_retrieval_total_seconds": round(rag_retrieval_total_seconds, 6),
                **_trace_stage_timing_summary(traces),
            },
            "traces": [trace.to_dict(top_per_stage=int(os.getenv("RAG_DIAGNOSTIC_TOP_N", "20"))) for trace in traces],
        },
    )

    recall_candidate_pool_output = output_dir / "recall_candidate_pool.json"
    _write_json(
        recall_candidate_pool_output,
        {
            "source": {
                "evidence_units_file": str(evidence_output),
                "request_units_file": str(request_output),
                "retrieved_evidence_units_file": str(retrieval_output),
                "diagnostics_file": str(diagnostics_output),
            },
            "note": "Retrieval-stage candidate diagnostics. link_verified_ids are the EU ids sent from link_verifier to pairwise_verifier; candidates are the pairwise-verified hits.",
            "items": [_recall_candidate_pool_item(trace) for trace in traces],
        },
    )

    gold_relevance_template_output = output_dir / "gold_relevance_template.json"
    _write_json(
        gold_relevance_template_output,
        {
            "source": {
                "candidate_pool_file": str(recall_candidate_pool_output),
            },
            "items": [
                {
                    "request_id": trace.request_id,
                    "request_text": trace.request_text,
                    "relevant_evidence_ids": [],
                }
                for trace in traces
            ],
        },
    )

    request_unit_evidence_output = output_dir / "request_unit_evidence_units.json"
    _write_json(
        request_unit_evidence_output,
        {
            "source": {
                "evidence_units_file": str(evidence_output),
                "request_units_file": str(request_output),
                "retrieved_evidence_units_file": str(retrieval_output),
            },
            "counts": {
                "request_units": len(request_units),
                "relevant_evidence_sets": len(relevant_sets),
            },
            "request_unit_evidence_units": _request_unit_evidence_units(request_units, relevant_sets),
        },
    )

    assert relevant_sets and len(relevant_sets) == len(request_units)
    return retrieval_output, request_unit_evidence_output


def _recall_candidate_pool_item(trace: object) -> dict:
    link_verified_hits = list(trace.link_verified_hits)
    verified_hits = list(trace.verified_hits)
    relevant_ids = {candidate.evidence_unit.evidence_id for candidate in trace.relevant_evidence_set.relevant_evidence}
    return {
        "request_id": trace.request_id,
        "request_text": trace.request_text,
        "relevant_evidence_ids": sorted(relevant_ids),
        "link_verified_count": len(link_verified_hits),
        "link_verified_ids": [hit.evidence_unit.evidence_id for hit in link_verified_hits],
        "pairwise_verified_count": len(verified_hits),
        "pairwise_verified_ids": [hit.evidence_unit.evidence_id for hit in verified_hits],
        "timings": dict(getattr(trace, "stage_timings", {}) or {}),
        "candidate_count": len(verified_hits),
        "candidates": [
            _compact_hit_payload(hit, rank, evidence_id in relevant_ids)
            for rank, hit in enumerate(verified_hits, start=1)
            for evidence_id in [hit.evidence_unit.evidence_id]
        ],
    }


def test_recall_candidate_pool_item_includes_link_verified_ids() -> None:
    evidence_unit = EvidenceUnit(
        evidence_id="EU-1",
        alignment_type="block",
        modality_type="text",
        edit_type="rewrite",
        score=0.9,
        old_id="old-1",
        new_id="new-1",
        old_text="old text",
        new_text="new text",
        old_path=["Results", "3.2", "blk_01"],
        new_path=["Results", "3.2", "blk_01"],
    )
    hit = SimpleNamespace(
        evidence_unit=evidence_unit,
        score=0.87,
        relation="direct_positive",
        covered_slots=["target", "location"],
        slot_scores={"target": 1.0, "location": 0.9},
        verifier_scores={"qwen_pairwise_score": 0.87},
    )
    trace = SimpleNamespace(
        request_id="RU-1",
        request_text="rewrite section 3.2 opening sentence",
        link_verified_hits=[hit],
        verified_hits=[hit],
        relevant_evidence_set=SimpleNamespace(relevant_evidence=[hit]),
    )

    item = _recall_candidate_pool_item(trace)

    assert item["link_verified_ids"] == ["EU-1"]
    assert item["pairwise_verified_ids"] == ["EU-1"]
    assert item["link_verified_count"] == 1
    assert item["pairwise_verified_count"] == 1
    assert item["timings"] == {}


def _compact_hit_payload(hit: object, rank: int, in_relevant_set: bool) -> dict:
    evidence_unit = hit.evidence_unit
    return {
        "rank": rank,
        "evidence_id": evidence_unit.evidence_id,
        "score": hit.score,
        "relation": hit.relation,
        "in_relevant_set": in_relevant_set,
        "covered_slots": list(hit.covered_slots),
        "slot_scores": dict(hit.slot_scores),
        "verifier_scores": dict(hit.verifier_scores),
        "edit_type": evidence_unit.edit_type,
        "alignment_type": evidence_unit.alignment_type,
        "old_text": evidence_unit.old_text,
        "new_text": evidence_unit.new_text,
        "old_path": list(evidence_unit.old_path),
        "new_path": list(evidence_unit.new_path),
    }


def _unique_relevant_evidence_units(relevant_sets: list[RelevantEvidenceSet]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for relevant_set in relevant_sets:
        for candidate in relevant_set.relevant_evidence:
            evidence_id = candidate.evidence_unit.evidence_id
            if evidence_id in seen:
                continue
            seen.add(evidence_id)
            payload = candidate.evidence_unit.to_dict()
            payload["best_candidate_score"] = candidate.score
            payload["covered_slots"] = list(candidate.covered_slots)
            payload["missing_slots"] = list(candidate.missing_slots)
            out.append(payload)
    return out


def _unique_verified_evidence_units(traces: list[object]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for trace in traces:
        for hit in trace.verified_hits:
            evidence_id = hit.evidence_unit.evidence_id
            if evidence_id in seen:
                continue
            seen.add(evidence_id)
            payload = hit.evidence_unit.to_dict()
            payload["best_retrieval_score"] = hit.score
            payload["relation"] = hit.relation
            payload["covered_slots"] = list(hit.covered_slots)
            payload["verifier_scores"] = dict(hit.verifier_scores)
            out.append(payload)
    return out


def _request_relevant_evidence_units(relevant_sets: list[RelevantEvidenceSet]) -> list[dict]:
    request_items: list[dict] = []
    for relevant_set in relevant_sets:
        evidence_items: list[dict] = []
        for rank, candidate in enumerate(relevant_set.relevant_evidence, start=1):
            evidence_payload = candidate.evidence_unit.to_dict()
            evidence_payload["rank"] = rank
            evidence_payload["candidate_score"] = candidate.score
            evidence_payload["covered_slots"] = list(candidate.covered_slots)
            evidence_payload["missing_slots"] = list(candidate.missing_slots)
            evidence_items.append(evidence_payload)

        request_items.append(
            {
                "request_id": relevant_set.request_id,
                "request_text": relevant_set.request_text,
                "coverage": dict(relevant_set.coverage),
                "missing_slots": list(relevant_set.missing_slots),
                "evidence_count": len(evidence_items),
                "evidence_units": evidence_items,
            }
        )
    return request_items


def _request_verified_evidence_units(traces: list[object]) -> list[dict]:
    request_items: list[dict] = []
    for trace in traces:
        evidence_items = [
            _compact_verified_payload(hit, rank)
            for rank, hit in enumerate(trace.verified_hits, start=1)
        ]
        request_items.append(
            {
                "request_id": trace.request_id,
                "request_text": trace.request_text,
                "retrieved_evidence_count": len(evidence_items),
                "relevant_evidence_count": len(trace.relevant_evidence_set.relevant_evidence),
                "evidence_units": evidence_items,
            }
        )
    return request_items


def _request_unit_evidence_units(request_units: list[object], relevant_sets: list[RelevantEvidenceSet]) -> list[dict]:
    request_payloads = request_units_to_payload(request_units).get("request_units", [])
    request_items: list[dict] = []
    for index, relevant_set in enumerate(relevant_sets):
        request_unit_payload = request_payloads[index] if index < len(request_payloads) else {}
        evidence_items = [
            _compact_evidence_payload(candidate, rank)
            for rank, candidate in enumerate(relevant_set.relevant_evidence, start=1)
        ]
        request_items.append(
            {
                "request_id": relevant_set.request_id,
                "request_unit": request_unit_payload,
                "request_text": relevant_set.request_text,
                "coverage": dict(relevant_set.coverage),
                "missing_slots": list(relevant_set.missing_slots),
                "evidence_count": len(evidence_items),
                "evidence_units": evidence_items,
            }
        )
    return request_items


def _request_unit_verified_evidence_units(request_units: list[object], traces: list[object]) -> list[dict]:
    request_payloads = request_units_to_payload(request_units).get("request_units", [])
    request_items: list[dict] = []
    for index, trace in enumerate(traces):
        request_unit_payload = request_payloads[index] if index < len(request_payloads) else {}
        evidence_items = [
            _compact_verified_payload(hit, rank)
            for rank, hit in enumerate(trace.verified_hits, start=1)
        ]
        request_items.append(
            {
                "request_id": trace.request_id,
                "request_unit": request_unit_payload,
                "request_text": trace.request_text,
                "retrieved_evidence_count": len(evidence_items),
                "relevant_evidence_count": len(trace.relevant_evidence_set.relevant_evidence),
                "evidence_units": evidence_items,
            }
        )
    return request_items


def _compact_evidence_payload(candidate: object, rank: int) -> dict:
    evidence_unit = candidate.evidence_unit
    return {
        "rank": rank,
        "evidence_id": evidence_unit.evidence_id,
        "edit_type": evidence_unit.edit_type,
        "alignment_type": evidence_unit.alignment_type,
        "candidate_score": candidate.score,
        "covered_slots": list(candidate.covered_slots),
        "missing_slots": list(candidate.missing_slots),
        "old_text": evidence_unit.old_text,
        "new_text": evidence_unit.new_text,
    }


def _compact_verified_payload(hit: object, rank: int) -> dict:
    evidence_unit = hit.evidence_unit
    return {
        "rank": rank,
        "evidence_id": evidence_unit.evidence_id,
        "edit_type": evidence_unit.edit_type,
        "alignment_type": evidence_unit.alignment_type,
        "retrieval_score": hit.score,
        "relation": hit.relation,
        "covered_slots": list(hit.covered_slots),
        "slot_scores": dict(hit.slot_scores),
        "verifier_scores": dict(hit.verifier_scores),
        "old_text": evidence_unit.old_text,
        "new_text": evidence_unit.new_text,
    }


def _retrieval_quality_summary(traces: list[object], gold: dict[str, set[str]] | None = None) -> dict:
    total = len(traces)
    if total <= 0:
        return {
            "note": "No traces available. This is not a recall estimate because no gold labels were provided.",
            "request_units": 0,
        }
    gold = gold or {}

    empty_relevant = [trace for trace in traces if not trace.relevant_evidence_set.relevant_evidence]
    empty_verified = [trace for trace in traces if not trace.verified_hits]
    relevant_counts = [len(trace.relevant_evidence_set.relevant_evidence) for trace in traces]
    verified_counts = [len(trace.verified_hits) for trace in traces]
    relation_counts: dict[str, int] = {}
    for trace in traces:
        for candidate in trace.relevant_evidence_set.relevant_evidence:
            relation_counts[candidate.relation] = relation_counts.get(candidate.relation, 0) + 1
    missing_target = [
        trace
        for trace in traces
        if "target" in set(trace.relevant_evidence_set.missing_slots)
    ]
    missing_location = [
        trace
        for trace in traces
        if "location" in set(trace.relevant_evidence_set.missing_slots)
    ]
    missing_operation = [
        trace
        for trace in traces
        if "operation" in set(trace.relevant_evidence_set.missing_slots)
    ]
    summary = {
        "note": "These are retrieval health metrics, not true recall. True recall requires a gold RU-EU relevance file.",
        "request_units": total,
        "empty_relevant_evidence_sets": len(empty_relevant),
        "empty_relevant_evidence_set_rate": round(len(empty_relevant) / total, 6),
        "empty_verified_candidate_sets": len(empty_verified),
        "empty_verified_candidate_rate": round(len(empty_verified) / total, 6),
        "avg_relevant_evidence": round(sum(relevant_counts) / total, 6),
        "avg_verified_candidates": round(sum(verified_counts) / total, 6),
        "relevant_relation_counts": relation_counts,
        "missing_target_in_relevant_set": len(missing_target),
        "missing_location_in_relevant_set": len(missing_location),
        "missing_operation_in_relevant_set": len(missing_operation),
        "empty_request_ids": [trace.request_id for trace in empty_relevant],
        "missing_target_request_ids": [trace.request_id for trace in missing_target],
        "missing_location_request_ids": [trace.request_id for trace in missing_location],
        "missing_operation_request_ids": [trace.request_id for trace in missing_operation],
    }
    if gold:
        summary["gold_evaluation"] = _gold_recall_summary(traces, gold)
        summary["note"] = "Gold recall is computed from RAG_GOLD_RELEVANCE_FILE. Health metrics remain diagnostic only."
    return summary


def _gold_recall_summary(traces: list[object], gold: dict[str, set[str]]) -> dict:
    evaluated = [trace for trace in traces if gold.get(trace.request_id)]
    if not evaluated:
        return {
            "gold_request_units": 0,
            "note": "Gold file loaded, but no request_id matched the current traces.",
        }

    def recall(retrieved: set[str], relevant: set[str]) -> float:
        return len(retrieved & relevant) / max(1, len(relevant))

    per_request = []
    for trace in evaluated:
        relevant = gold[trace.request_id]
        relevant_ids = {candidate.evidence_unit.evidence_id for candidate in trace.relevant_evidence_set.relevant_evidence}
        verified20_ids = {hit.evidence_unit.evidence_id for hit in trace.verified_hits[:20]}
        verified50_ids = {hit.evidence_unit.evidence_id for hit in trace.verified_hits[:50]}
        per_request.append(
            {
                "request_id": trace.request_id,
                "gold_relevant_count": len(relevant),
                "relevant_evidence_recall": round(recall(relevant_ids, relevant), 6),
                "verified_recall_at_20": round(recall(verified20_ids, relevant), 6),
                "verified_recall_at_50": round(recall(verified50_ids, relevant), 6),
                "missed_by_relevant_evidence": sorted(relevant - relevant_ids),
                "missed_by_verified_at_50": sorted(relevant - verified50_ids),
            }
        )

    return {
        "gold_request_units": len(evaluated),
        "macro_relevant_evidence_recall": round(sum(item["relevant_evidence_recall"] for item in per_request) / len(per_request), 6),
        "macro_verified_recall_at_20": round(sum(item["verified_recall_at_20"] for item in per_request) / len(per_request), 6),
        "macro_verified_recall_at_50": round(sum(item["verified_recall_at_50"] for item in per_request) / len(per_request), 6),
        "per_request": per_request,
    }


class TestRealQwenDocxRagPipeline:
    def test_real_qwen_docx_to_request_unit_evidence_unit_and_rag_outputs(self):
        output_dir = REPORT_ROOT / _run_id()
        evidence_units, request_units, evidence_output, request_output = _build_real_qwen_intermediate_outputs(output_dir)

        retrieval_output, request_unit_evidence_output = _write_rag_outputs(
            output_dir=output_dir,
            evidence_units=evidence_units,
            request_units=request_units,
            evidence_output=evidence_output,
            request_output=request_output,
        )

        print(f"\nEvidenceUnit output: {evidence_output}")
        print(f"RequestUnit output: {request_output}")
        print(f"RAG retrieved EvidenceUnit output: {retrieval_output}")
        print(f"RequestUnit -> EvidenceUnit output: {request_unit_evidence_output}")

        assert evidence_units, "EvidenceUnit generation produced no units."
        assert request_units, "RequestUnit extraction produced no units."

    def test_reuse_existing_request_unit_and_evidence_unit_for_rag_outputs(self):
        _load_local_qwen_config()
        evidence_output = _env_path("RAG_REUSE_EVIDENCE_UNITS", "reuse_evidence_units")
        request_output = _env_path("RAG_REUSE_REQUEST_UNITS", "reuse_request_units")
        output_dir = REPORT_ROOT / f"{_run_id()}-reuse-rag"
        if evidence_output is None or request_output is None:
            reusable_run = _latest_reusable_qwen_run()
            if reusable_run is not None:
                evidence_output, request_output = reusable_run
            else:
                output_dir = REPORT_ROOT / _run_id()
                evidence_units, request_units, evidence_output, request_output = _build_real_qwen_intermediate_outputs(output_dir)
                retrieval_output, request_unit_evidence_output = _write_rag_outputs(
                    output_dir=output_dir,
                    evidence_units=evidence_units,
                    request_units=request_units,
                    evidence_output=evidence_output,
                    request_output=request_output,
                )
                print("\nNo reusable RU/EU artifacts found; ran full real Qwen pipeline.")
                print(f"EvidenceUnit output: {evidence_output}")
                print(f"RequestUnit output: {request_output}")
                print(f"RAG retrieved EvidenceUnit output: {retrieval_output}")
                print(f"RequestUnit -> EvidenceUnit output: {request_unit_evidence_output}")
                assert evidence_units, "EvidenceUnit generation produced no units."
                assert request_units, "RequestUnit extraction produced no units."
                return
        if not os.getenv(RAG_API_KEY_ENV, "").strip():
            pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")
        if not evidence_output.exists():
            pytest.fail(f"EvidenceUnit file does not exist: {evidence_output}")
        if not request_output.exists():
            pytest.fail(f"RequestUnit file does not exist: {request_output}")

        evidence_units = _load_evidence_units(evidence_output)
        request_units = _load_request_units(request_output)
        assert evidence_units, f"No evidence units in {evidence_output}"
        assert request_units, f"No request units in {request_output}"

        retrieval_output, request_unit_evidence_output = _write_rag_outputs(
            output_dir=output_dir,
            evidence_units=evidence_units,
            request_units=request_units,
            evidence_output=evidence_output,
            request_output=request_output,
        )

        print(f"\nReuse EvidenceUnit input: {evidence_output}")
        print(f"Reuse RequestUnit input: {request_output}")
        print(f"RAG retrieved EvidenceUnit output: {retrieval_output}")
        print(f"RequestUnit -> EvidenceUnit output: {request_unit_evidence_output}")
