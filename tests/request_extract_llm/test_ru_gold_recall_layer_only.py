from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep
import uuid

import pytest

from model_compliance_checking.to_retrival.index import EvidenceIndex, evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag import (
    EvidenceCandidateRetriever,
    EvidenceCandidateRetrieverConfig,
    RagEmbeddingConfig,
    build_embedding_model,
)
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / "report" / "qwen_docx_rag_test"
LOCAL_QWEN_KEYS_FILE = ROOT / "config" / "local_qwen_keys.json"
GLOBAL_RAG_CACHE_PATH = ROOT / "report" / "rag_embedding_cache" / "qwen_embeddings.json"

DEFAULT_RU_GOLD_FILE = ROOT / "data" / "gold" / "RU" / "request_target_explicit_location_explicit_02.json"
DEFAULT_EU_GOLD_FILE = ROOT / "data" / "gold" / "RU_EU_retrival" / "retrieve_target_explicit_location_explicit_02.json"
DEFAULT_EVIDENCE_UNITS_FILE = ROOT / "report" / "qwen_docx_rag_test" / "20260421-172810-recovered-ru-eu" / "evidence_units.json"

RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"
FAST_FAIL_TIMEOUT_SECONDS = "12"
FAST_FAIL_MAX_RETRIES = "0"
_PROXY_ENV_NAMES = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]


@dataclass(frozen=True)
class RuGoldItem:
    request_id: str
    request_unit: object


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def _load_local_qwen_config() -> None:
    if not LOCAL_QWEN_KEYS_FILE.exists():
        return
    payload = json.loads(LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    rag_key = str(payload.get("rag_api_key") or "").strip()
    if rag_key:
        os.environ.setdefault(RAG_API_KEY_ENV, rag_key)


def _clear_broken_local_proxy_env() -> list[str]:
    cleared: list[str] = []
    for name in _PROXY_ENV_NAMES:
        value = os.getenv(name, "").strip()
        normalized = value.lower().rstrip("/")
        if normalized in {
            "http://127.0.0.1:9",
            "https://127.0.0.1:9",
            "http://localhost:9",
            "https://localhost:9",
        }:
            os.environ.pop(name, None)
            try:
                os.unsetenv(name)
            except Exception:
                pass
            cleared.append(name)
    return cleared


def _configure_fast_fail_embedding_env() -> None:
    os.environ.setdefault("RAG_QWEN_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS)
    os.environ.setdefault("RAG_QWEN_MAX_RETRIES", FAST_FAIL_MAX_RETRIES)
    cleared = _clear_broken_local_proxy_env()
    if cleared:
        print(f"Cleared broken proxy envs: {cleared}")


def _assert_qwen_embedding_preflight() -> None:
    try:
        from openai import OpenAI
    except ImportError as exc:
        pytest.fail(f"Qwen embedding preflight failed: openai package missing: {exc}")

    api_key = os.getenv(RAG_API_KEY_ENV, "").strip()
    if not api_key:
        pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")

    timeout_seconds = float(os.getenv("RAG_QWEN_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS))
    max_retries = int(os.getenv("RAG_QWEN_MAX_RETRIES", FAST_FAIL_MAX_RETRIES))
    base_url = os.getenv("RAG_QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    embedding_model = os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4")
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_seconds,
        max_retries=max_retries,
    )
    print(
        f"Qwen embedding preflight start: base_url={base_url} "
        f"embedding_model={embedding_model} timeout={timeout_seconds}s max_retries={max_retries}"
    )
    last_exc: Exception | None = None
    for attempt in range(1, 3):
        try:
            client.embeddings.create(model=embedding_model, input=["ping"])
            print("Qwen embedding preflight ok.")
            return
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                print(f"Qwen embedding preflight retry {attempt}/2 due to {type(exc).__name__}: {exc}")
                sleep(2.0)
                continue
            pytest.fail(f"Qwen embedding preflight failed. {type(exc).__name__}: {exc}")
    pytest.fail(
        "Qwen embedding preflight failed. "
        f"{type(last_exc).__name__ if last_exc else 'RuntimeError'}: {last_exc or 'unknown error'}"
    )


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip().strip('"')
    return Path(value).resolve() if value else default


def _ru_gold_file() -> Path:
    return _env_path("RAG_RU_GOLD_FILE", DEFAULT_RU_GOLD_FILE)


def _eu_gold_file() -> Path:
    return _env_path("RAG_EU_GOLD_FILE", DEFAULT_EU_GOLD_FILE)


def _evidence_units_file() -> Path:
    return _env_path("RAG_EVIDENCE_UNITS_FILE", DEFAULT_EVIDENCE_UNITS_FILE)


def _requested_eval_ids() -> set[str]:
    raw = os.getenv("RAG_RECALL_ONLY_REQUEST_IDS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_ru_gold(path: Path) -> list[RuGoldItem]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    units: list[RuGoldItem] = []
    for item in payload.get("items", []):
        comment_id = str(item.get("comment_id") or "").strip()
        comment_text = str(item.get("comment_text") or "").strip()
        for unit_payload in item.get("gold_request_units", []):
            request_id = str(unit_payload.get("request_id") or "").strip()
            if not request_id:
                continue
            payload_with_comment = dict(unit_payload)
            if comment_id:
                payload_with_comment["comment_id"] = comment_id
            if comment_text:
                payload_with_comment["comment_text"] = comment_text
            units.append(
                RuGoldItem(
                    request_id=request_id,
                    request_unit=request_unit_from_payload(payload_with_comment),
                )
            )
    return units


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


def _load_evidence_index(path: Path) -> EvidenceIndex:
    payload = json.loads(path.read_text(encoding="utf-8"))
    evidence_units = [evidence_unit_from_payload(item) for item in payload.get("evidence_units", [])]
    return EvidenceIndex(evidence_units)


def _dedup_evidence_ids(hits: list[object]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for hit in hits:
        text = str(hit.evidence_unit.evidence_id or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _precision(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    if not retrieved_ids:
        return 0.0
    return len(set(retrieved_ids) & relevant_ids) / len(set(retrieved_ids))


def _recall(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids) & relevant_ids) / len(relevant_ids)


def _aggregate_metrics(records: list[dict], field_name: str) -> dict:
    with_gold = [record for record in records if record["gold_eu_ids"]]
    total_retrieved = 0
    total_relevant = 0
    total_hits = 0
    macro_precision_values: list[float] = []
    macro_recall_values: list[float] = []

    for record in with_gold:
        retrieved = set(record[field_name])
        relevant = set(record["gold_eu_ids"])
        hits = len(retrieved & relevant)
        total_retrieved += len(retrieved)
        total_relevant += len(relevant)
        total_hits += hits
        macro_precision_values.append(hits / len(retrieved) if retrieved else 0.0)
        macro_recall_values.append(hits / len(relevant) if relevant else 0.0)

    return {
        "macro_precision": round(sum(macro_precision_values) / max(1, len(macro_precision_values)), 6),
        "macro_recall": round(sum(macro_recall_values) / max(1, len(macro_recall_values)), 6),
        "micro_precision": round(total_hits / max(1, total_retrieved), 6),
        "micro_recall": round(total_hits / max(1, total_relevant), 6),
        "total_hits": total_hits,
        "total_retrieved": total_retrieved,
        "total_relevant": total_relevant,
        "request_count_with_gold": len(with_gold),
    }


def test_ru_gold_recall_layer_only_trace() -> None:
    _load_local_qwen_config()
    _configure_fast_fail_embedding_env()
    _assert_qwen_embedding_preflight()

    ru_items = _load_ru_gold(_ru_gold_file())
    gold_by_request_id = _load_eu_gold(_eu_gold_file())
    requested_ids = _requested_eval_ids()
    if requested_ids:
        ru_items = [item for item in ru_items if item.request_id in requested_ids]
        if not ru_items:
            pytest.skip(f"Requested RAG_RECALL_ONLY_REQUEST_IDS not found in RU gold: {sorted(requested_ids)}")

    evidence_index = _load_evidence_index(_evidence_units_file())
    embedding_model = build_embedding_model(
        RagEmbeddingConfig(
            backend="qwen",
            qwen_model=os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4"),
            qwen_api_key_env_var=RAG_API_KEY_ENV,
            qwen_cache_path=os.getenv("RAG_QWEN_EMBEDDING_CACHE", str(GLOBAL_RAG_CACHE_PATH)),
        )
    )
    retriever = EvidenceCandidateRetriever(
        EvidenceCandidateRetrieverConfig(
            top_k_per_query_view=int(os.getenv("RAG_RECALL_TOP_K_PER_QUERY", "32")),
            max_internal_hits=int(os.getenv("RAG_RECALL_MAX_INTERNAL_EUS", "120")),
            max_compressed_hits=int(os.getenv("RAG_RECALL_MAX_PRECISION_EUS", "16")),
        ),
        embedding_model=embedding_model,
    )
    output_dir = REPORT_ROOT / f"{_run_id()}-ru-gold-recall-only"
    output_file = output_dir / "recall_layer_only.json"

    assert ru_items, "RU gold is empty."
    assert any(item.request_id in gold_by_request_id for item in ru_items), "EU gold has no entries for selected RU items."
    records: list[dict] = []
    for index, item in enumerate(ru_items, start=1):
        start = perf_counter()
        candidate_result = retriever.retrieve(item.request_unit, evidence_index)
        elapsed = perf_counter() - start

        internal_ids = _dedup_evidence_ids(candidate_result.internal_hits)
        compressed_ids = _dedup_evidence_ids(candidate_result.compressed_hits)
        gold_ids = sorted(gold_by_request_id.get(item.request_id, set()))
        gold_set = set(gold_ids)

        print(f"[RecallOnly] {index}/{len(ru_items)} request_id={item.request_id} elapsed_seconds={elapsed:.6f}")
        print(f"[RecallOnly] internal_recall_eu_ids={internal_ids}")
        print(f"[RecallOnly] compressed_recall_eu_ids={compressed_ids}")
        print(
            "[RecallOnly] metrics "
            f"internal_recall={_recall(internal_ids, gold_set):.6f} "
            f"internal_precision={_precision(internal_ids, gold_set):.6f} "
            f"compressed_recall={_recall(compressed_ids, gold_set):.6f} "
            f"compressed_precision={_precision(compressed_ids, gold_set):.6f}"
        )

        records.append(
            {
                "request_id": item.request_id,
                "elapsed_seconds": round(elapsed, 6),
                "gold_eu_ids": gold_ids,
                "internal_recall_eu_ids": internal_ids,
                "compressed_recall_eu_ids": compressed_ids,
                "internal_recall": round(_recall(internal_ids, gold_set), 6),
                "internal_precision": round(_precision(internal_ids, gold_set), 6),
                "compressed_recall": round(_recall(compressed_ids, gold_set), 6),
                "compressed_precision": round(_precision(compressed_ids, gold_set), 6),
            }
        )
        assert internal_ids, f"Recall layer returned no internal EU ids for request_id={item.request_id}"

    summary = {
        "internal_recall": _aggregate_metrics(records, "internal_recall_eu_ids"),
        "compressed_recall": _aggregate_metrics(records, "compressed_recall_eu_ids"),
        "total_elapsed_seconds": round(sum(float(record["elapsed_seconds"]) for record in records), 6),
    }
    _write_json(
        output_file,
        {
            "ru_gold_file": str(_ru_gold_file()),
            "eu_gold_file": str(_eu_gold_file()),
            "evidence_units_file": str(_evidence_units_file()),
            "request_count": len(records),
            "summary": summary,
            "items": records,
        },
    )
    print(f"[RecallOnly] summary={summary}")
    print(f"Recall-only report: {output_file}")
