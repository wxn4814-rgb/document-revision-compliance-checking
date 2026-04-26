from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Iterable

import pytest

from model_compliance_checking.to_retrival.index import EvidenceIndex, evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag import (
    HybridEvidenceRagRetriever,
    HybridEvidenceRagRetrieverConfig,
    PairwiseEvidenceVerifierConfig,
    RagEmbeddingConfig,
)
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / "report" / "qwen_docx_rag_test"
LOCAL_QWEN_KEYS_FILE = ROOT / "config" / "local_qwen_keys.json"
GLOBAL_RAG_CACHE_PATH = ROOT / "report" / "rag_embedding_cache" / "qwen_embeddings.json"
GLOBAL_RAG_LLM_CACHE_PATH = ROOT / "report" / "rag_llm_cache" / "qwen_pairwise_decisions.json"

DEFAULT_RU_GOLD_FILE = ROOT / "data" / "gold" / "RU" / "request_target_explicit_location_explicit_02.json"
DEFAULT_EU_GOLD_FILE = ROOT / "data" / "gold" / "RU_EU_retrival" / "retrieve_target_explicit_location_explicit_02.json"
DEFAULT_EVIDENCE_UNITS_FILE = ROOT / "report" / "qwen_docx_rag_test" / "20260421-172810-recovered-ru-eu" / "evidence_units.json"

RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"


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


def _recall(retrieved: Iterable[str], relevant: set[str]) -> float:
    retrieved_set = set(retrieved)
    return len(retrieved_set & relevant) / max(1, len(relevant))


def _precision(retrieved: Iterable[str], relevant: set[str]) -> float:
    retrieved_list = list(retrieved)
    return len(set(retrieved_list) & relevant) / max(1, len(retrieved_list))


def _ids(items: Iterable[object]) -> list[str]:
    return [item.evidence_unit.evidence_id for item in items]


def _candidate_union_ids(trace: object) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for hit in [*trace.scope_hits, *trace.lexical_hits, *trace.semantic_hits, *trace.verified_hits]:
        evidence_id = hit.evidence_unit.evidence_id
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        out.append(evidence_id)
    return out


def _relevant_ids(relevant_set: object) -> list[str]:
    return [candidate.evidence_unit.evidence_id for candidate in relevant_set.relevant_evidence]


def _trace_stage_timings(trace: object) -> dict[str, float]:
    timings = getattr(trace, "stage_timings", {}) or {}
    return {str(key): round(float(value), 6) for key, value in timings.items()}


def _average_trace_stage_timings(traces: Iterable[object]) -> dict[str, float]:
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

        candidate_ids = _candidate_union_ids(trace)
        verified_ids = _ids(trace.verified_hits)
        relevant_ids = _relevant_ids(trace.relevant_evidence_set)
        trace_timings = _trace_stage_timings(trace)

        per_request.append(
            {
                "request_id": trace.request_id,
                "request_text": trace.request_text,
                "gold_relevant_evidence_ids": sorted(relevant),
                "candidate_union_count": len(candidate_ids),
                "verified_candidate_count": len(verified_ids),
                "relevant_evidence_count": len(relevant_ids),
                "candidate_union_recall": round(_recall(candidate_ids, relevant), 6),
                "verified_recall": round(_recall(verified_ids, relevant), 6),
                "verified_recall_at_20": round(_recall(verified_ids[:20], relevant), 6),
                "verified_recall_at_50": round(_recall(verified_ids[:50], relevant), 6),
                "verified_precision": round(_precision(verified_ids, relevant), 6),
                "relevant_evidence_recall": round(_recall(relevant_ids, relevant), 6),
                "relevant_evidence_precision": round(_precision(relevant_ids, relevant), 6),
                "relevant_false_positive_count": len(set(relevant_ids) - relevant),
                "relevant_false_positive_ids": sorted(set(relevant_ids) - relevant),
                "missed_by_candidate_union": sorted(relevant - set(candidate_ids)),
                "missed_by_verified": sorted(relevant - set(verified_ids)),
                "missed_by_relevant_evidence": sorted(relevant - set(relevant_ids)),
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
            "macro_candidate_union_recall": macro("candidate_union_recall"),
            "macro_verified_recall": macro("verified_recall"),
            "macro_verified_recall_at_20": macro("verified_recall_at_20"),
            "macro_verified_recall_at_50": macro("verified_recall_at_50"),
            "macro_verified_precision": macro("verified_precision"),
            "macro_relevant_evidence_recall": macro("relevant_evidence_recall"),
            "macro_relevant_evidence_precision": macro("relevant_evidence_precision"),
            "avg_relevant_evidence_count": round(
                sum(item["relevant_evidence_count"] for item in per_request) / max(1, len(per_request)),
                6,
            ),
            "avg_verified_count": round(
                sum(item["verified_candidate_count"] for item in per_request) / max(1, len(per_request)),
                6,
            ),
            "empty_but_should_hit_rate": round(
                sum(1 for item in per_request if item["relevant_evidence_count"] == 0 and item["gold_relevant_evidence_ids"]) / max(1, len(per_request)),
                6,
            ),
            **_average_trace_stage_timings(trace for trace in traces if gold.get(trace.request_id, set())),
        },
        "timings": dict(test_timings or {}),
        "missing_gold_evidence_ids": missing_gold_evidence_ids,
        "per_request": per_request,
    }


def _compact_evidence_hit(candidate: object, rank: int) -> dict:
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


def _compact_verified_hit(hit: object, rank: int) -> dict:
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
            or note.startswith("link_")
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
                    "evidence_units": [
                        _compact_evidence_hit(candidate, rank)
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
                    "scope_ids": _ids(trace.scope_hits),
                    "lexical_ids": _ids(trace.lexical_hits),
                    "semantic_ids": _ids(trace.semantic_hits),
                    "link_verified_ids": _ids(trace.link_verified_hits),
                    "verified_ids": _ids(trace.verified_hits),
                    "candidate_union_ids": _candidate_union_ids(trace),
                    "timings": _trace_stage_timings(trace),
                    "verified_candidates": [
                        _compact_verified_hit(hit, rank)
                        for rank, hit in enumerate(trace.verified_hits, start=1)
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
        if not os.getenv(RAG_API_KEY_ENV, "").strip():
            pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")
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

        requested_ids = _requested_eval_ids()
        if requested_ids:
            ru_gold_items = [item for item in ru_gold_items if item.request_id in requested_ids]
            eu_gold = {request_id: relevant for request_id, relevant in eu_gold.items() if request_id in requested_ids}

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
        traces = [
            retriever.retrieve_trace(request_unit, evidence_index, limit=int(os.getenv("RAG_PROOF_LIMIT", "12")), request_id=request_id)
            for request_id, request_unit in ((item.request_id, item.request_unit) for item in ru_gold_items)
        ]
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
