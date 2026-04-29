from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep
from typing import Iterable

import pytest

from model_compliance_checking.to_retrival.index import EvidenceIndex, evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag import (
    EvidenceCandidateRetrieverConfig,
    EvidenceSetOptimizerConfig,
    HybridEvidenceRagRetriever,
    HybridEvidenceRagRetrieverConfig,
    RagEmbeddingConfig,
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
FAST_FAIL_TIMEOUT_SECONDS = "45"
FAST_FAIL_MAX_RETRIES = "0"
_PROXY_ENV_NAMES = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]


@dataclass(frozen=True)
class RuGoldItem:
    request_id: str
    comment_id: str
    comment_text: str
    request_unit: object
    unit_payload: dict


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def _load_local_qwen_config() -> None:
    if not LOCAL_QWEN_KEYS_FILE.exists():
        return
    payload = json.loads(LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    rag_key = str(payload.get("rag_api_key") or "").strip()
    if rag_key:
        os.environ.setdefault(RAG_API_KEY_ENV, rag_key)


def _configure_fast_fail_qwen_env() -> None:
    os.environ.setdefault("RAG_QWEN_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS)
    os.environ.setdefault("RAG_QWEN_MAX_RETRIES", FAST_FAIL_MAX_RETRIES)
    os.environ.setdefault("DOC_COMPARE_OPENAI_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS)
    os.environ.setdefault("DOC_COMPARE_OPENAI_MAX_RETRIES", FAST_FAIL_MAX_RETRIES)
    cleared = _clear_broken_local_proxy_env()
    if cleared:
        print(f"Cleared broken proxy envs: {cleared}")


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


def _assert_qwen_preflight() -> None:
    try:
        from openai import OpenAI
    except ImportError as exc:
        pytest.fail(f"Qwen preflight failed: openai package missing: {exc}")

    api_key = os.getenv(RAG_API_KEY_ENV, "").strip()
    if not api_key:
        pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")

    timeout_seconds = float(os.getenv("RAG_QWEN_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS))
    max_retries = int(os.getenv("RAG_QWEN_MAX_RETRIES", FAST_FAIL_MAX_RETRIES))
    base_url = os.getenv("RAG_QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    embedding_model = os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4")
    chat_model = os.getenv("RAG_EU_SELECTOR_QWEN_MODEL", "qwen-plus")
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_seconds,
        max_retries=max_retries,
    )
    print(
        f"Qwen preflight start: base_url={base_url} embedding_model={embedding_model} "
        f"chat_model={chat_model} timeout={timeout_seconds}s max_retries={max_retries}"
    )
    last_exc: Exception | None = None
    for attempt in range(1, 3):
        try:
            client.embeddings.create(model=embedding_model, input=["ping"])
            client.chat.completions.create(
                model=chat_model,
                messages=[
                    {"role": "system", "content": "Return valid JSON."},
                    {"role": "user", "content": "{\"ping\": true}"},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            print("Qwen preflight ok.")
            return
        except Exception as exc:
            last_exc = exc
            if attempt < 2 and _is_qwen_runtime_network_error(exc):
                print(f"Qwen preflight retry {attempt}/2 due to {type(exc).__name__}: {exc}")
                sleep(2.0)
                continue
            pytest.fail(
                "Qwen preflight failed before full gold evaluation. "
                f"{type(exc).__name__}: {exc}"
            )
    pytest.fail(
        "Qwen preflight failed before full gold evaluation. "
        f"{type(last_exc).__name__ if last_exc else 'RuntimeError'}: {last_exc or 'unknown error'}"
    )


def _is_qwen_runtime_network_error(exc: Exception) -> bool:
    text = " ".join([type(exc).__name__, str(exc)]).lower()
    return any(
        marker in text
        for marker in [
            "timeout",
            "timed out",
            "connection error",
            "connecterror",
            "connecttimeout",
            "readtimeout",
            "apitimeouterror",
            "apiconnectionerror",
            "winerror 10061",
            "actively refused",
        ]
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
                    comment_id=comment_id,
                    comment_text=comment_text,
                    request_unit=request_unit_from_payload(payload_with_comment),
                    unit_payload=payload_with_comment,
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


def _load_evidence_units(path: Path) -> list[object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [evidence_unit_from_payload(item) for item in payload.get("evidence_units", [])]


def _requested_eval_ids() -> set[str]:
    raw = os.getenv("RAG_EVAL_REQUEST_IDS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _short_list(items: Iterable[object], *, limit: int) -> list[str]:
    out: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if not text:
            continue
        out.append(text)
        if len(out) >= limit:
            break
    return out


def _build_rag_retriever() -> HybridEvidenceRagRetriever:
    return HybridEvidenceRagRetriever(
        config=HybridEvidenceRagRetrieverConfig(
            embedding=RagEmbeddingConfig(
                backend="qwen",
                qwen_model=os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("RAG_QWEN_EMBEDDING_CACHE", str(GLOBAL_RAG_CACHE_PATH)),
            ),
            evidence_candidate_retriever=EvidenceCandidateRetrieverConfig(
                top_k_per_query_view=int(os.getenv("RAG_RECALL_TOP_K_PER_QUERY", "32")),
                max_internal_hits=int(os.getenv("RAG_RECALL_MAX_INTERNAL_EUS", "120")),
                max_compressed_hits=int(os.getenv("RAG_RECALL_MAX_PRECISION_EUS", "16")),
            ),
            evidence_set_optimizer=EvidenceSetOptimizerConfig(
                llm_qwen_model=os.getenv("RAG_EU_SELECTOR_QWEN_MODEL", "qwen-plus"),
                llm_qwen_api_key_env_var=RAG_API_KEY_ENV,
                llm_qwen_cache_path=os.getenv(
                    "RAG_EU_SELECTOR_QWEN_CACHE",
                    str(ROOT / "report" / "rag_llm_cache" / "qwen_eu_selector_teacher_labels.json"),
                ),
                llm_max_candidates=int(os.getenv("RAG_EU_SELECTOR_MAX_CANDIDATES", "16")),
                llm_candidate_text_chars=int(os.getenv("RAG_EU_SELECTOR_CANDIDATE_TEXT_CHARS", "360")),
            ),
        )
    )


def _recall(retrieved: Iterable[str], relevant: set[str]) -> float:
    retrieved_set = set(retrieved)
    return len(retrieved_set & relevant) / max(1, len(relevant))


def _precision(retrieved: Iterable[str], relevant: set[str]) -> float:
    retrieved_list = list(retrieved)
    return len(set(retrieved_list) & relevant) / max(1, len(retrieved_list))


def _ids(items: Iterable[object]) -> list[str]:
    return [item.evidence_unit.evidence_id for item in items]


def _internal_recall_eu_ids(trace: object) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for hit in getattr(trace, "internal_recall_hits", []) or []:
        evidence_id = hit.evidence_unit.evidence_id
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        out.append(evidence_id)
    return out


def _precision_input_eu_ids(trace: object) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for hit in getattr(trace, "precision_input_hits", []) or []:
        evidence_id = hit.evidence_unit.evidence_id
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        out.append(evidence_id)
    return out


def _relevant_ids(relevant_set: object) -> list[str]:
    return [candidate.evidence_unit.evidence_id for candidate in relevant_set.relevant_evidence]


def _evidence_binding_dicts(relevant_set: object) -> list[dict]:
    return [
        binding.to_dict() if hasattr(binding, "to_dict") else dict(binding)
        for binding in getattr(relevant_set, "evidence_bindings", []) or []
    ]


def _evidence_ids_by_role(relevant_set: object, role_attr: str) -> list[str]:
    return [str(item) for item in getattr(relevant_set, role_attr, []) or [] if str(item).strip()]


def _trace_stage_timings(trace: object) -> dict[str, float]:
    timings = getattr(trace, "stage_timings", {}) or {}
    return {str(key): round(float(value), 6) for key, value in timings.items()}


def _print_trace_progress(trace: object) -> None:
    max_items = _env_int("RAG_TRACE_PRINT_MAX_ITEMS", 8)
    internal_eu_ids = _ids(getattr(trace, "internal_recall_hits", []) or [])
    precision_input_eu_ids = _ids(getattr(trace, "precision_input_hits", []) or [])
    precision_input_summary = [
        f"{hit.evidence_unit.evidence_id}:{round(float(hit.score), 3)}:{hit.relation}"
        for hit in list(getattr(trace, "precision_input_hits", []) or [])[:max_items]
    ]
    final_selected_ids = _relevant_ids(trace.relevant_evidence_set)
    support_ids = _evidence_ids_by_role(trace.relevant_evidence_set, "support_evidence_ids")
    query_views = list(getattr(trace, "query_view_names", []) or [])

    print(f"[RAG] request_id={trace.request_id}")
    print(f"[RAG] query_views={_short_list(query_views, limit=max_items)}")
    print(
        f"[RAG] internal_recall_eu_ids count={len(internal_eu_ids)} "
        f"sample={_short_list(internal_eu_ids, limit=max_items)}"
    )
    print(
        f"[RAG] precision_input_eu_ids count={len(precision_input_eu_ids)} "
        f"sample={_short_list(precision_input_eu_ids, limit=max_items)}"
    )
    print(f"[RAG] precision_input_top={precision_input_summary}")
    print(f"[RAG] final_selected_ids={_short_list(final_selected_ids, limit=max_items)}")
    print(f"[RAG] support_ids={_short_list(support_ids, limit=max_items)}")
    print(f"[RAG] timings={_trace_stage_timings(trace)}")


def _average_trace_stage_timings(traces: Iterable[object]) -> dict[str, float]:
    keys = [
        "evidence_recall_seconds",
        "evidence_select_seconds",
        "total_seconds",
    ]
    trace_list = list(traces)
    if not trace_list:
        return {f"avg_{key}": 0.0 for key in keys}
    return {
        f"avg_{key}": round(
            sum(float((_trace_stage_timings(trace).get(key, 0.0) or 0.0)) for trace in trace_list) / len(trace_list),
            6,
        )
        for key in keys
    }


def _evaluate_traces(
    traces: list[object],
    gold: dict[str, set[str]],
    evidence_ids: set[str],
    *,
    ru_gold_file: Path,
    eu_gold_file: Path,
    evidence_units_file: Path,
    test_timings: dict[str, float] | None = None,
) -> dict:
    per_request: list[dict] = []
    missing_gold_evidence_ids = {
        request_id: sorted(relevant_ids - evidence_ids)
        for request_id, relevant_ids in gold.items()
        if relevant_ids - evidence_ids
    }

    for trace in traces:
        relevant = gold.get(trace.request_id, set())
        if not relevant:
            continue

        internal_recall_eu_ids = _internal_recall_eu_ids(trace)
        precision_input_eu_ids = _precision_input_eu_ids(trace)
        final_selected_evidence_ids = _relevant_ids(trace.relevant_evidence_set)
        support_evidence_ids = _evidence_ids_by_role(trace.relevant_evidence_set, "support_evidence_ids")
        contradict_evidence_ids = _evidence_ids_by_role(trace.relevant_evidence_set, "contradict_evidence_ids")
        evidence_bindings = _evidence_binding_dicts(trace.relevant_evidence_set)
        trace_timings = _trace_stage_timings(trace)

        per_request.append(
            {
                "request_id": trace.request_id,
                "request_text": trace.request_text,
                "gold_relevant_evidence_ids": sorted(relevant),
                "internal_recall_eu_count": len(internal_recall_eu_ids),
                "precision_input_eu_count": len(precision_input_eu_ids),
                "final_selected_evidence_count": len(final_selected_evidence_ids),
                "final_selected_evidence_ids": final_selected_evidence_ids,
                "support_evidence_count": len(support_evidence_ids),
                "support_evidence_ids": support_evidence_ids,
                "contradict_evidence_ids": contradict_evidence_ids,
                "evidence_bindings": evidence_bindings,
                "missing_ru_fields": list(getattr(trace.relevant_evidence_set, "missing_ru_fields", []) or []),
                "internal_recall_eu_recall": round(_recall(internal_recall_eu_ids, relevant), 6),
                "precision_input_eu_recall": round(_recall(precision_input_eu_ids, relevant), 6),
                "precision_input_eu_recall_at_20": round(_recall(precision_input_eu_ids[:20], relevant), 6),
                "precision_input_eu_recall_at_50": round(_recall(precision_input_eu_ids[:50], relevant), 6),
                "precision_input_eu_precision": round(_precision(precision_input_eu_ids, relevant), 6),
                "final_selected_evidence_recall": round(_recall(final_selected_evidence_ids, relevant), 6),
                "final_selected_evidence_precision": round(_precision(final_selected_evidence_ids, relevant), 6),
                "support_evidence_recall": round(_recall(support_evidence_ids, relevant), 6),
                "support_evidence_precision": round(_precision(support_evidence_ids, relevant), 6),
                "final_selected_false_positive_count": len(set(final_selected_evidence_ids) - relevant),
                "final_selected_false_positive_ids": sorted(set(final_selected_evidence_ids) - relevant),
                "missed_by_internal_recall": sorted(relevant - set(internal_recall_eu_ids)),
                "missed_by_precision_input": sorted(relevant - set(precision_input_eu_ids)),
                "missed_by_final_selected_evidence": sorted(relevant - set(final_selected_evidence_ids)),
                "timings": trace_timings,
            }
        )

    def macro(key: str) -> float:
        if not per_request:
            return 0.0
        return round(sum(float(item[key]) for item in per_request) / len(per_request), 6)

    return {
        "source": {
            "ru_gold_file": str(ru_gold_file),
            "eu_gold_file": str(eu_gold_file),
            "evidence_units_file": str(evidence_units_file),
        },
        "counts": {
            "gold_request_units": len(gold),
            "evaluated_request_units": len(per_request),
            "evidence_units": len(evidence_ids),
            "missing_gold_evidence_id_requests": len(missing_gold_evidence_ids),
        },
        "summary": {
            "macro_internal_recall_eu_recall": macro("internal_recall_eu_recall"),
            "macro_precision_input_eu_recall": macro("precision_input_eu_recall"),
            "macro_precision_input_eu_recall_at_20": macro("precision_input_eu_recall_at_20"),
            "macro_precision_input_eu_recall_at_50": macro("precision_input_eu_recall_at_50"),
            "macro_precision_input_eu_precision": macro("precision_input_eu_precision"),
            "macro_final_selected_evidence_recall": macro("final_selected_evidence_recall"),
            "macro_final_selected_evidence_precision": macro("final_selected_evidence_precision"),
            "macro_support_evidence_recall": macro("support_evidence_recall"),
            "macro_support_evidence_precision": macro("support_evidence_precision"),
            "avg_final_selected_evidence_count": round(
                sum(item["final_selected_evidence_count"] for item in per_request) / max(1, len(per_request)),
                6,
            ),
            "avg_precision_input_eu_count": round(
                sum(item["precision_input_eu_count"] for item in per_request) / max(1, len(per_request)),
                6,
            ),
            "empty_final_selected_evidence_but_should_hit_rate": round(
                sum(1 for item in per_request if item["final_selected_evidence_count"] == 0 and item["gold_relevant_evidence_ids"]) / max(1, len(per_request)),
                6,
            ),
            **_average_trace_stage_timings(trace for trace in traces if gold.get(trace.request_id, set())),
        },
        "timings": dict(test_timings or {}),
        "missing_gold_evidence_ids": missing_gold_evidence_ids,
        "per_request": per_request,
    }


def _compact_evidence_hit(candidate: object, rank: int, binding_by_id: dict[str, dict] | None = None) -> dict:
    evidence_unit = candidate.evidence_unit
    binding = (binding_by_id or {}).get(evidence_unit.evidence_id, {})
    return {
        "rank": rank,
        "evidence_id": evidence_unit.evidence_id,
        "role": binding.get("role", ""),
        "edit_type": evidence_unit.edit_type,
        "alignment_type": evidence_unit.alignment_type,
        "candidate_score": candidate.score,
        "covered_slots": list(candidate.covered_slots),
        "missing_slots": list(candidate.missing_slots),
        "old_text": evidence_unit.old_text,
        "new_text": evidence_unit.new_text,
    }


def _compact_precision_input_hit(hit: object, rank: int) -> dict:
    evidence_unit = hit.evidence_unit
    return {
        "rank": rank,
        "evidence_id": evidence_unit.evidence_id,
        "score": hit.score,
        "relation": hit.relation,
        "covered_slots": list(hit.covered_slots),
        "slot_scores": dict(hit.slot_scores),
        "verifier_scores": dict(hit.verifier_scores),
        "notes": [
            note
            for note in hit.notes
            if note.startswith("qwen_")
            or note.startswith("consistency_guard")
            or note.startswith("eu_")
            or note.startswith("eu_selector")
        ],
        "edit_type": evidence_unit.edit_type,
        "alignment_type": evidence_unit.alignment_type,
        "old_text": evidence_unit.old_text,
        "new_text": evidence_unit.new_text,
        "old_path": list(evidence_unit.old_path),
        "new_path": list(evidence_unit.new_path),
    }


def _write_outputs(
    *,
    output_dir: Path,
    ru_gold_items: list[RuGoldItem],
    evidence_units: list[object],
    traces: list[object],
    evaluation: dict,
    ru_gold_file: Path,
    evidence_units_file: Path,
) -> None:
    _write_json(
        output_dir / "request_units_from_gold.json",
        {
            "source": {"ru_gold_file": str(ru_gold_file)},
            "request_units": [
                {"request_id": item.request_id, **item.unit_payload}
                for item in ru_gold_items
            ],
        },
    )
    _write_json(
        output_dir / "evidence_units.json",
        {
            "source": {"evidence_units_file": str(evidence_units_file)},
            "counts": {"evidence_units": len(evidence_units)},
            "evidence_units": [unit.to_dict() for unit in evidence_units],
        },
    )
    _write_json(
        output_dir / "retrieved_evidence_units.json",
        {
            "source": {
                "request_units_file": str(output_dir / "request_units_from_gold.json"),
                "evidence_units_file": str(output_dir / "evidence_units.json"),
            },
            "note": "Final relevant EvidenceUnits selected for each RequestUnit. Compliance judgement is not performed here.",
            "request_unit_evidence_units": [
                {
                    "request_id": trace.request_id,
                    "request_text": trace.request_text,
                    "relevant_evidence_count": len(trace.relevant_evidence_set.relevant_evidence),
                    "selected_evidence_ids": {
                        "support": _evidence_ids_by_role(trace.relevant_evidence_set, "support_evidence_ids"),
                        "contradict": _evidence_ids_by_role(trace.relevant_evidence_set, "contradict_evidence_ids"),
                    },
                    "missing_ru_fields": list(getattr(trace.relevant_evidence_set, "missing_ru_fields", []) or []),
                    "evidence_bindings": _evidence_binding_dicts(trace.relevant_evidence_set),
                    "evidence_units": [
                        _compact_evidence_hit(
                            candidate,
                            rank,
                            {
                                item.get("evidence_id"): item
                                for item in _evidence_binding_dicts(trace.relevant_evidence_set)
                            },
                        )
                        for rank, candidate in enumerate(trace.relevant_evidence_set.relevant_evidence, start=1)
                    ],
                }
                for trace in traces
            ],
        },
    )
    _write_json(
        output_dir / "candidate_pool_for_gold.json",
        {
            "request_candidate_pools": [
                {
                    "request_id": trace.request_id,
                    "request_text": trace.request_text,
                    "query_view_names": list(getattr(trace, "query_view_names", []) or []),
                    "internal_recall_eu_ids": _ids(trace.internal_recall_hits),
                    "precision_input_eu_ids": _ids(trace.precision_input_hits),
                    "final_selected_evidence_ids": _relevant_ids(trace.relevant_evidence_set),
                    "support_evidence_ids": _evidence_ids_by_role(trace.relevant_evidence_set, "support_evidence_ids"),
                    "contradict_evidence_ids": _evidence_ids_by_role(trace.relevant_evidence_set, "contradict_evidence_ids"),
                    "evidence_bindings": _evidence_binding_dicts(trace.relevant_evidence_set),
                    "missing_ru_fields": list(getattr(trace.relevant_evidence_set, "missing_ru_fields", []) or []),
                    "timings": _trace_stage_timings(trace),
                    "precision_input_eu_candidates": [
                        _compact_precision_input_hit(hit, rank)
                        for rank, hit in enumerate(trace.precision_input_hits, start=1)
                    ],
                }
                for trace in traces
            ],
        },
    )
    _write_json(output_dir / "gold_recall_evaluation.json", evaluation)


class TestRuGoldEuRetrievalRecall:
    def test_ru_gold_to_eu_gold_recall_outputs(self):
        total_start = perf_counter()
        _load_local_qwen_config()
        _configure_fast_fail_qwen_env()
        if not os.getenv(RAG_API_KEY_ENV, "").strip():
            pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")
        _assert_qwen_preflight()
        ru_gold_file = _ru_gold_file()
        eu_gold_file = _eu_gold_file()
        evidence_units_file = _evidence_units_file()
        for path in [ru_gold_file, eu_gold_file, evidence_units_file]:
            if not path.exists():
                pytest.fail(f"Required file does not exist: {path}")

        step_start = perf_counter()
        ru_gold_items = _load_ru_gold(ru_gold_file)
        load_ru_gold_seconds = perf_counter() - step_start

        step_start = perf_counter()
        eu_gold = _load_eu_gold(eu_gold_file)
        load_eu_gold_seconds = perf_counter() - step_start

        available_ru_request_ids = {item.request_id for item in ru_gold_items}
        available_eu_request_ids = set(eu_gold)
        requested_ids = _requested_eval_ids()
        if requested_ids:
            matched_ids = requested_ids & available_ru_request_ids & available_eu_request_ids
            ru_gold_items = [item for item in ru_gold_items if item.request_id in matched_ids]
            eu_gold = {request_id: relevant for request_id, relevant in eu_gold.items() if request_id in matched_ids}
            if not matched_ids:
                available_preview = sorted(available_ru_request_ids)[:20]
                pytest.skip(
                    "Requested RAG_EVAL_REQUEST_IDS do not exist in the current RU/EU gold files. "
                    f"requested={sorted(requested_ids)} available_sample={available_preview}"
                )

        step_start = perf_counter()
        evidence_units = _load_evidence_units(evidence_units_file)
        load_evidence_units_seconds = perf_counter() - step_start
        evidence_ids = {unit.evidence_id for unit in evidence_units}

        assert ru_gold_items, f"No RU gold units in {ru_gold_file}"
        assert eu_gold, f"No EU retrieval gold labels in {eu_gold_file}"
        assert evidence_units, f"No EvidenceUnits in {evidence_units_file}"

        output_dir = REPORT_ROOT / f"{_run_id()}-ru-gold-rag"
        step_start = perf_counter()
        retriever = _build_rag_retriever()
        build_rag_retriever_seconds = perf_counter() - step_start

        step_start = perf_counter()
        evidence_index = EvidenceIndex(evidence_units)
        build_evidence_index_seconds = perf_counter() - step_start

        step_start = perf_counter()
        traces: list[object] = []
        for index, item in enumerate(ru_gold_items, start=1):
            print(f"Running real-gold retrieval {index}/{len(ru_gold_items)}: request_id={item.request_id}")
            try:
                trace = retriever.retrieve_trace(
                    item.request_unit,
                    evidence_index,
                    limit=int(os.getenv("RAG_PROOF_LIMIT", "12")),
                    request_id=item.request_id,
                )
            except Exception as exc:
                if _is_qwen_runtime_network_error(exc):
                    pytest.fail(
                        "Qwen runtime failed during full gold evaluation. "
                        f"request_id={item.request_id} timeout={os.getenv('RAG_QWEN_TIMEOUT_SECONDS', FAST_FAIL_TIMEOUT_SECONDS)}s "
                        f"max_retries={os.getenv('RAG_QWEN_MAX_RETRIES', FAST_FAIL_MAX_RETRIES)} "
                        f"error={type(exc).__name__}: {exc}"
                    )
                raise
            _print_trace_progress(trace)
            traces.append(trace)
        retrieval_loop_seconds = perf_counter() - step_start

        step_start = perf_counter()
        evaluation = _evaluate_traces(
            traces,
            eu_gold,
            evidence_ids,
            ru_gold_file=ru_gold_file,
            eu_gold_file=eu_gold_file,
            evidence_units_file=evidence_units_file,
            test_timings={
                "load_ru_gold_seconds": round(load_ru_gold_seconds, 6),
                "load_eu_gold_seconds": round(load_eu_gold_seconds, 6),
                "load_evidence_units_seconds": round(load_evidence_units_seconds, 6),
                "build_rag_retriever_seconds": round(build_rag_retriever_seconds, 6),
                "build_evidence_index_seconds": round(build_evidence_index_seconds, 6),
                "retrieval_loop_seconds": round(retrieval_loop_seconds, 6),
            },
        )
        evaluation_seconds = perf_counter() - step_start
        evaluation["timings"]["evaluation_seconds"] = round(evaluation_seconds, 6)

        step_start = perf_counter()
        _write_outputs(
            output_dir=output_dir,
            ru_gold_items=ru_gold_items,
            evidence_units=evidence_units,
            traces=traces,
            evaluation=evaluation,
            ru_gold_file=ru_gold_file,
            evidence_units_file=evidence_units_file,
        )
        write_outputs_seconds = perf_counter() - step_start
        evaluation["timings"]["write_outputs_seconds"] = round(write_outputs_seconds, 6)
        evaluation["timings"]["total_test_seconds"] = round(perf_counter() - total_start, 6)
        _write_json(output_dir / "gold_recall_evaluation.json", evaluation)

        print(f"\nRU gold RAG output: {output_dir}")
        print(f"Gold recall evaluation: {output_dir / 'gold_recall_evaluation.json'}")
        print(json.dumps(evaluation["summary"], ensure_ascii=False, indent=2))

        assert evaluation["counts"]["missing_gold_evidence_id_requests"] == 0
        assert evaluation["counts"]["evaluated_request_units"] == len(eu_gold)
