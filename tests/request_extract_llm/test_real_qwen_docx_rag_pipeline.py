from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pytest

from model_compliance_checking.to_retrival.evidence_unit_generate import EvidenceUnitGenerate
from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.rag import (
    DenseEvidenceRetrieverConfig,
    HybridEvidenceRagRetriever,
    HybridEvidenceRagRetrieverConfig,
)
from model_compliance_checking.to_retrival.schemas import EvidenceProofSet, EvidenceUnit, RevisionDiffBundle
from model_compliance_checking.to_retrival.index import evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_request_extract_llm.request_unit import RequestExtractLLMProviderConfig, RequestExtractLLMPipeline, build_request_extract_llm
from model_request_extract_llm.request_unit.demo_openai import request_units_to_payload
from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal
from model_revision_align.section_aligner import align_document_trees
from model_revision_align.span_aligner import SpanAligner


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / "report" / "qwen_docx_rag_test"
GLOBAL_RAG_CACHE_PATH = ROOT / "report" / "rag_embedding_cache" / "qwen_embeddings.json"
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


def _latest_reusable_qwen_run() -> tuple[Path, Path] | None:
    if not REPORT_ROOT.exists():
        return None
    for run_dir in sorted((item for item in REPORT_ROOT.iterdir() if item.is_dir()), key=lambda item: item.stat().st_mtime, reverse=True):
        evidence_output = run_dir / "evidence_units.json"
        request_output = run_dir / "request_units.json"
        if evidence_output.exists() and request_output.exists():
            return evidence_output, request_output
    return None


def _build_rag_retriever() -> HybridEvidenceRagRetriever:
    return HybridEvidenceRagRetriever(
        config=HybridEvidenceRagRetrieverConfig(
            dense=DenseEvidenceRetrieverConfig(
                embedding_backend="qwen",
                qwen_model=os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("RAG_QWEN_EMBEDDING_CACHE", str(GLOBAL_RAG_CACHE_PATH)),
                fallback_to_hashing=False,
                min_score=float(os.getenv("RAG_DENSE_MIN_SCORE", "0.18")),
            )
        )
    )


def _write_rag_outputs(
    *,
    output_dir: Path,
    evidence_units: list[EvidenceUnit],
    request_units: list[object],
    evidence_output: Path,
    request_output: Path,
) -> tuple[Path, Path]:
    evidence_index = EvidenceIndex(evidence_units)
    proof_sets = _build_rag_retriever().retrieve_batch(
        request_units,
        evidence_index,
        limit=int(os.getenv("RAG_PROOF_LIMIT", "8")),
    )
    retrieval_payload = {
        "source": {
            "evidence_units_file": str(evidence_output),
            "request_units_file": str(request_output),
            "embedding_backend": "qwen",
            "embedding_cache_file": os.getenv("RAG_QWEN_EMBEDDING_CACHE", str(GLOBAL_RAG_CACHE_PATH)),
        },
        "counts": {
            "request_units": len(request_units),
            "proof_sets": len(proof_sets),
            "unique_retrieved_evidence_units": len(_unique_retrieved_evidence_units(proof_sets)),
        },
        "request_evidence_units": _request_evidence_units(proof_sets),
        "retrieved_evidence_units": _unique_retrieved_evidence_units(proof_sets),
        "evidence_proof_sets": [proof_set.to_dict() for proof_set in proof_sets],
    }
    retrieval_output = output_dir / "retrieved_evidence_units.json"
    _write_json(retrieval_output, retrieval_payload)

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
                "proof_sets": len(proof_sets),
            },
            "request_unit_evidence_units": _request_unit_evidence_units(request_units, proof_sets),
        },
    )

    assert proof_sets and len(proof_sets) == len(request_units)
    return retrieval_output, request_unit_evidence_output


def _unique_retrieved_evidence_units(proof_sets: list[EvidenceProofSet]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for proof_set in proof_sets:
        for candidate in proof_set.candidates:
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


def _request_evidence_units(proof_sets: list[EvidenceProofSet]) -> list[dict]:
    request_items: list[dict] = []
    for proof_set in proof_sets:
        evidence_items: list[dict] = []
        for rank, candidate in enumerate(proof_set.candidates, start=1):
            evidence_payload = candidate.evidence_unit.to_dict()
            evidence_payload["rank"] = rank
            evidence_payload["candidate_score"] = candidate.score
            evidence_payload["covered_slots"] = list(candidate.covered_slots)
            evidence_payload["missing_slots"] = list(candidate.missing_slots)
            evidence_payload["slot_scores"] = dict(candidate.slot_scores)
            evidence_payload["channel_scores"] = dict(candidate.channel_scores)
            evidence_payload["notes"] = list(candidate.notes)
            evidence_items.append(evidence_payload)

        request_items.append(
            {
                "request_id": proof_set.request_id,
                "request_text": proof_set.request_text,
                "coverage": dict(proof_set.coverage),
                "missing_slots": list(proof_set.missing_slots),
                "evidence_count": len(evidence_items),
                "evidence_units": evidence_items,
            }
        )
    return request_items


def _request_unit_evidence_units(request_units: list[object], proof_sets: list[EvidenceProofSet]) -> list[dict]:
    request_payloads = request_units_to_payload(request_units).get("request_units", [])
    request_items: list[dict] = []
    for index, proof_set in enumerate(proof_sets):
        request_unit_payload = request_payloads[index] if index < len(request_payloads) else {}
        evidence_items = [
            _compact_evidence_payload(candidate, rank)
            for rank, candidate in enumerate(proof_set.candidates, start=1)
        ]
        request_items.append(
            {
                "request_id": proof_set.request_id,
                "request_unit": request_unit_payload,
                "request_text": proof_set.request_text,
                "coverage": dict(proof_set.coverage),
                "missing_slots": list(proof_set.missing_slots),
                "evidence_count": len(evidence_items),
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


class TestRealQwenDocxRagPipeline:
    def test_real_qwen_docx_to_request_unit_evidence_unit_and_rag_outputs(self):
        old_docx, new_docx, request_comment_path = _require_real_qwen_inputs()
        output_dir = REPORT_ROOT / _run_id()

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
        request_units = RequestExtractLLMPipeline(llm_client=request_llm).run(request_comment)
        request_payload = {
            "source": {
                "request_comment_path": str(request_comment_path),
            },
            **request_units_to_payload(request_units),
        }
        request_output = output_dir / "request_units.json"
        _write_json(request_output, request_payload)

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
        if evidence_output is None or request_output is None:
            reusable_run = _latest_reusable_qwen_run()
            if reusable_run is None:
                pytest.skip("Missing RAG_REUSE_EVIDENCE_UNITS/RAG_REUSE_REQUEST_UNITS and no reusable qwen_docx_rag_test run found.")
            evidence_output, request_output = reusable_run
        if not os.getenv(RAG_API_KEY_ENV, "").strip():
            pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")
        if not evidence_output.exists():
            pytest.fail(f"EvidenceUnit file does not exist: {evidence_output}")
        if not request_output.exists():
            pytest.fail(f"RequestUnit file does not exist: {request_output}")

        output_dir = REPORT_ROOT / f"{_run_id()}-reuse-rag"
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
