from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_compliance_checking.to_retrival.index import EvidenceIndex, evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag import (
    BundleReranker,
    BundleRerankerConfig,
    BundleTeacherLabeler,
    BundleTeacherLabelerConfig,
    EvidenceSetOptimizer,
    EvidenceSetOptimizerConfig,
    EuSelectionTeacherLabeler,
    EuSelectionTeacherLabelerConfig,
    HybridBundleCandidateRetrieverV2,
    RagEmbeddingConfig,
    RagTrainingDataExporter,
    RagTrainingDataExporterConfig,
    TrainingExportRequest,
    build_embedding_model,
)
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload


REPORT_ROOT = ROOT / "report" / "rag_training_export"
LOCAL_QWEN_KEYS_FILE = ROOT / "config" / "local_qwen_keys.json"
DEFAULT_RU_GOLD_FILE = ROOT / "data" / "gold" / "RU" / "request_target_explicit_location_explicit_02.json"
DEFAULT_EU_GOLD_FILE = ROOT / "data" / "gold" / "RU_EU_retrival" / "retrieve_target_explicit_location_explicit_02.json"
DEFAULT_EVIDENCE_UNITS_FILE = ROOT / "report" / "qwen_docx_rag_test" / "20260421-172810-recovered-ru-eu" / "evidence_units.json"
DEFAULT_EMBEDDING_CACHE = ROOT / "report" / "rag_embedding_cache" / "qwen_embeddings.json"
DEFAULT_BUNDLE_TEACHER_CACHE = ROOT / "report" / "rag_llm_cache" / "qwen_bundle_teacher_labels.json"
DEFAULT_EU_TEACHER_CACHE = ROOT / "report" / "rag_llm_cache" / "qwen_eu_selector_teacher_labels.json"
RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"


@dataclass(frozen=True)
class RuGoldItem:
    request_id: str
    comment_id: str
    comment_text: str
    request_unit: object
    unit_payload: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export teacher-labelled RAG training data from gold RU/EU files.")
    parser.add_argument("--ru-gold", type=Path, default=DEFAULT_RU_GOLD_FILE)
    parser.add_argument("--eu-gold", type=Path, default=DEFAULT_EU_GOLD_FILE)
    parser.add_argument("--evidence-units", type=Path, default=DEFAULT_EVIDENCE_UNITS_FILE)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--request-ids", default="", help="Comma-separated request ids to export. Empty means all.")
    parser.add_argument("--use-llm-teacher", action="store_true", help="Enable Qwen teacher labellers for bundle/EU data.")
    parser.add_argument("--embedding-model", default=os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4"))
    parser.add_argument("--api-key-env", default=RAG_API_KEY_ENV)
    parser.add_argument("--embedding-cache", type=Path, default=DEFAULT_EMBEDDING_CACHE)
    parser.add_argument("--bundle-teacher-cache", type=Path, default=DEFAULT_BUNDLE_TEACHER_CACHE)
    parser.add_argument("--eu-teacher-cache", type=Path, default=DEFAULT_EU_TEACHER_CACHE)
    parser.add_argument("--max-bundle-examples", type=int, default=32)
    parser.add_argument("--max-eu-candidates", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _load_local_qwen_config(args.api_key_env)

    step_start = perf_counter()
    ru_gold_items = _load_ru_gold(args.ru_gold.resolve())
    load_ru_gold_seconds = perf_counter() - step_start

    step_start = perf_counter()
    eu_gold = _load_eu_gold(args.eu_gold.resolve())
    load_eu_gold_seconds = perf_counter() - step_start

    step_start = perf_counter()
    evidence_units = _load_evidence_units(args.evidence_units.resolve())
    load_evidence_units_seconds = perf_counter() - step_start

    requested_ids = _requested_ids(args.request_ids)
    requests = [
        TrainingExportRequest(
            request_id=item.request_id,
            request_unit=item.request_unit,
            gold_evidence_ids=frozenset(eu_gold.get(item.request_id, set())),
            metadata={
                "comment_id": item.comment_id,
                "comment_text": item.comment_text,
            },
        )
        for item in ru_gold_items
        if not requested_ids or item.request_id in requested_ids
    ]
    if not requests:
        raise SystemExit("No matching RequestUnits found for export.")

    output_dir = args.output_dir.resolve() if args.output_dir else REPORT_ROOT / _run_id()
    output_dir.mkdir(parents=True, exist_ok=True)

    evidence_index = EvidenceIndex(evidence_units)
    embedding_model = build_embedding_model(
        RagEmbeddingConfig(
            backend="qwen",
            qwen_model=args.embedding_model,
            qwen_api_key_env_var=args.api_key_env,
            qwen_cache_path=str(args.embedding_cache.resolve()),
        )
    )
    candidate_retriever = HybridBundleCandidateRetrieverV2(embedding_model=embedding_model)
    bundle_reranker = BundleReranker(BundleRerankerConfig())
    evidence_selector = EvidenceSetOptimizer(EvidenceSetOptimizerConfig())

    bundle_teacher = None
    eu_teacher = None
    if args.use_llm_teacher:
        bundle_teacher = BundleTeacherLabeler(
            BundleTeacherLabelerConfig(
                qwen_api_key_env_var=args.api_key_env,
                qwen_cache_path=str(args.bundle_teacher_cache.resolve()),
            )
        )
        eu_teacher = EuSelectionTeacherLabeler(
            EuSelectionTeacherLabelerConfig(
                qwen_api_key_env_var=args.api_key_env,
                qwen_cache_path=str(args.eu_teacher_cache.resolve()),
            )
        )

    exporter = RagTrainingDataExporter(
        RagTrainingDataExporterConfig(
            max_bundle_examples_per_request=max(1, args.max_bundle_examples),
            max_eu_candidates_per_request=max(1, args.max_eu_candidates),
        ),
        bundle_teacher=bundle_teacher,
        eu_selector_teacher=eu_teacher,
    )

    export_start = perf_counter()
    summary = exporter.export_dataset(
        output_dir,
        requests=requests,
        evidence_index=evidence_index,
        candidate_retriever=candidate_retriever,
        bundle_reranker=bundle_reranker,
        evidence_selector=evidence_selector,
    )
    export_seconds = perf_counter() - export_start

    _write_json(output_dir / "request_units_from_gold.json", {"items": [item.unit_payload for item in ru_gold_items if not requested_ids or item.request_id in requested_ids]})
    _write_json(output_dir / "gold_evidence_map.json", {"items": [{"request_id": item.request_id, "relevant_evidence_ids": sorted(eu_gold.get(item.request_id, set()))} for item in ru_gold_items if not requested_ids or item.request_id in requested_ids]})
    _write_json(output_dir / "evidence_units.json", {"evidence_units": [unit.to_dict() for unit in evidence_units]})

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_files": {
            "ru_gold": str(args.ru_gold.resolve()),
            "eu_gold": str(args.eu_gold.resolve()),
            "evidence_units": str(args.evidence_units.resolve()),
        },
        "use_llm_teacher": bool(args.use_llm_teacher),
        "timings": {
            "load_ru_gold_seconds": round(load_ru_gold_seconds, 6),
            "load_eu_gold_seconds": round(load_eu_gold_seconds, 6),
            "load_evidence_units_seconds": round(load_evidence_units_seconds, 6),
            "export_seconds": round(export_seconds, 6),
        },
        "summary": summary,
    }
    _write_json(output_dir / "manifest.json", manifest)

    print(json.dumps({"output_dir": str(output_dir), **summary}, ensure_ascii=False, indent=2))


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8] + "-rag-training-export"


def _load_local_qwen_config(api_key_env: str) -> None:
    if not LOCAL_QWEN_KEYS_FILE.exists():
        return
    payload = json.loads(LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    rag_key = str(payload.get("rag_api_key") or "").strip()
    if rag_key:
        os.environ.setdefault(api_key_env, rag_key)


def _load_ru_gold(path: Path) -> list[RuGoldItem]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items: list[RuGoldItem] = []
    for entry in payload.get("items", []):
        comment_id = str(entry.get("comment_id") or "").strip()
        comment_text = str(entry.get("comment_text") or "").strip()
        for unit_payload in entry.get("gold_request_units", []):
            request_id = str(unit_payload.get("request_id") or "").strip()
            if not request_id:
                continue
            payload_with_comment = dict(unit_payload)
            if comment_id:
                payload_with_comment["comment_id"] = comment_id
            if comment_text:
                payload_with_comment["comment_text"] = comment_text
            items.append(
                RuGoldItem(
                    request_id=request_id,
                    comment_id=comment_id,
                    comment_text=comment_text,
                    request_unit=request_unit_from_payload(payload_with_comment),
                    unit_payload=payload_with_comment,
                )
            )
    return items


def _load_eu_gold(path: Path) -> dict[str, set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(item.get("request_id")): {
            str(evidence_id)
            for evidence_id in item.get("relevant_evidence_ids", [])
            if str(evidence_id).strip()
        }
        for item in payload.get("items", [])
        if str(item.get("request_id") or "").strip()
    }


def _load_evidence_units(path: Path) -> list[object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [evidence_unit_from_payload(item) for item in payload.get("evidence_units", [])]


def _requested_ids(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
