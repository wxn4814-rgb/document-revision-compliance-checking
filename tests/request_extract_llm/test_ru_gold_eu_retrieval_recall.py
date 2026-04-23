from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pytest

from model_compliance_checking.to_retrival.index import EvidenceIndex, evidence_unit_from_payload
from model_compliance_checking.to_retrival.rag import (
    DenseEvidenceRetrieverConfig,
    HybridEvidenceRagRetriever,
    HybridEvidenceRagRetrieverConfig,
    PairwiseEvidenceVerifierConfig,
)
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / "report" / "qwen_docx_rag_test"
LOCAL_QWEN_KEYS_FILE = ROOT / "config" / "local_qwen_keys.json"
GLOBAL_RAG_CACHE_PATH = ROOT / "report" / "rag_embedding_cache" / "qwen_embeddings.json"
GLOBAL_RAG_LLM_CACHE_PATH = ROOT / "report" / "rag_llm_cache" / "qwen_pairwise_decisions.json"

RU_GOLD_FILE = ROOT / "model_request_extract_llm" / "request_unit" / "gold" / "request_unit_gold_sample_request_comments.json"
EU_GOLD_FILE = ROOT / "model_compliance_checking" / "to_retrival" / "gold" / "evidence_unit_retrieval_gold_sample_request_comments.json"
EVIDENCE_UNITS_FILE = ROOT / "report" / "qwen_docx_rag_test" / "20260421-172810-recovered-ru-eu" / "evidence_units.json"

RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def _load_local_qwen_config() -> None:
    if not LOCAL_QWEN_KEYS_FILE.exists():
        return
    payload = json.loads(LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    rag_key = str(payload.get("rag_api_key") or "").strip()
    if rag_key:
        os.environ.setdefault(RAG_API_KEY_ENV, rag_key)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_ru_gold(path: Path) -> list[tuple[str, object, dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    units: list[tuple[str, object, dict]] = []
    for item in payload.get("items", []):
        for unit_payload in item.get("gold_request_units", []):
            request_id = str(unit_payload.get("request_id") or "").strip()
            if not request_id:
                continue
            units.append((request_id, request_unit_from_payload(unit_payload), unit_payload))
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
            dense=DenseEvidenceRetrieverConfig(
                embedding_backend="qwen",
                qwen_model=os.getenv("RAG_QWEN_EMBEDDING_MODEL", "text-embedding-v4"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("RAG_QWEN_EMBEDDING_CACHE", str(GLOBAL_RAG_CACHE_PATH)),
                min_score=float(os.getenv("RAG_DENSE_MIN_SCORE", "0.18")),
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


def _proof_ids(proof_set: object) -> list[str]:
    return [candidate.evidence_unit.evidence_id for candidate in proof_set.candidates]


def _bucket_ids(candidates: Iterable[object]) -> list[str]:
    return [candidate.evidence_unit.evidence_id for candidate in candidates]


def _evaluate_traces(traces: list[object], gold: dict[str, set[str]], evidence_ids: set[str]) -> dict:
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
        proof_ids = _proof_ids(trace.proof_set)
        positive_ids = _bucket_ids(trace.proof_set.positive_evidence)
        counter_ids = _bucket_ids(trace.proof_set.counter_evidence)
        context_ids = _bucket_ids(trace.proof_set.context_evidence)
        decisive_ids = [*positive_ids, *counter_ids]
        group_ids = {
            str(evidence_id)
            for group in trace.proof_set.evidence_groups
            for evidence_id in group.get("evidence_ids", [])
        }

        per_request.append(
            {
                "request_id": trace.request_id,
                "request_text": trace.request_text,
                "gold_relevant_evidence_ids": sorted(relevant),
                "candidate_union_count": len(candidate_ids),
                "verified_candidate_count": len(verified_ids),
                "proof_count": len(proof_ids),
                "positive_proof_count": len(positive_ids),
                "counter_proof_count": len(counter_ids),
                "context_proof_count": len(context_ids),
                "evidence_group_count": len(trace.proof_set.evidence_groups),
                "candidate_union_recall": round(_recall(candidate_ids, relevant), 6),
                "verified_recall": round(_recall(verified_ids, relevant), 6),
                "verified_recall_at_20": round(_recall(verified_ids[:20], relevant), 6),
                "verified_recall_at_50": round(_recall(verified_ids[:50], relevant), 6),
                "verified_precision": round(_precision(verified_ids, relevant), 6),
                "proof_recall": round(_recall(proof_ids, relevant), 6),
                "proof_precision": round(_precision(proof_ids, relevant), 6),
                "decisive_proof_recall": round(_recall(decisive_ids, relevant), 6),
                "decisive_proof_precision": round(_precision(decisive_ids, relevant), 6),
                "positive_proof_recall": round(_recall(positive_ids, relevant), 6),
                "positive_proof_precision": round(_precision(positive_ids, relevant), 6),
                "group_evidence_recall": round(_recall(group_ids, relevant), 6),
                "proof_false_positive_count": len(set(proof_ids) - relevant),
                "proof_false_positive_ids": sorted(set(proof_ids) - relevant),
                "missed_by_candidate_union": sorted(relevant - set(candidate_ids)),
                "missed_by_verified": sorted(relevant - set(verified_ids)),
                "missed_by_proof": sorted(relevant - set(proof_ids)),
            }
        )

    def macro(key: str) -> float:
        if not per_request:
            return 0.0
        return round(sum(float(item[key]) for item in per_request) / len(per_request), 6)

    return {
        "source": {
            "ru_gold_file": str(RU_GOLD_FILE),
            "eu_gold_file": str(EU_GOLD_FILE),
            "evidence_units_file": str(EVIDENCE_UNITS_FILE),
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
            "macro_proof_recall": macro("proof_recall"),
            "macro_proof_precision": macro("proof_precision"),
            "macro_decisive_proof_recall": macro("decisive_proof_recall"),
            "macro_decisive_proof_precision": macro("decisive_proof_precision"),
            "macro_positive_proof_recall": macro("positive_proof_recall"),
            "macro_positive_proof_precision": macro("positive_proof_precision"),
            "macro_group_evidence_recall": macro("group_evidence_recall"),
            "avg_proof_count": round(
                sum(item["proof_count"] for item in per_request) / max(1, len(per_request)),
                6,
            ),
            "avg_verified_count": round(
                sum(item["verified_candidate_count"] for item in per_request) / max(1, len(per_request)),
                6,
            ),
            "empty_but_should_hit_rate": round(
                sum(1 for item in per_request if item["proof_count"] == 0 and item["gold_relevant_evidence_ids"]) / max(1, len(per_request)),
                6,
            ),
        },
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
        "relation": candidate.relation,
        "covered_slots": list(candidate.covered_slots),
        "missing_slots": list(candidate.missing_slots),
        "verifier_scores": dict(candidate.verifier_scores),
        "notes": list(candidate.notes),
        "old_text": evidence_unit.old_text,
        "new_text": evidence_unit.new_text,
    }


def _compact_verified_hit(hit: object, rank: int) -> dict:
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


def _write_outputs(
    *,
    output_dir: Path,
    ru_gold_items: list[tuple[str, object, dict]],
    evidence_units: list[object],
    traces: list[object],
    evaluation: dict,
) -> None:
    _write_json(
        output_dir / "request_units_from_gold.json",
        {
            "source": {"ru_gold_file": str(RU_GOLD_FILE)},
            "request_units": [
                {"request_id": request_id, **unit_payload}
                for request_id, _, unit_payload in ru_gold_items
            ],
        },
    )
    _write_json(
        output_dir / "evidence_units.json",
        {
            "source": {"evidence_units_file": str(EVIDENCE_UNITS_FILE)},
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
            "note": "This file contains all Qwen-verified retrieved EvidenceUnits for each RequestUnit. Compact proof sets are written to compact_proof_sets.json.",
            "request_unit_evidence_units": [
                {
                    "request_id": trace.request_id,
                    "request_text": trace.request_text,
                    "retrieved_evidence_count": len(trace.verified_hits),
                    "compact_proof_count": len(trace.proof_set.candidates),
                    "evidence_units": [
                        _compact_verified_hit(hit, rank)
                        for rank, hit in enumerate(trace.verified_hits, start=1)
                    ],
                }
                for trace in traces
            ],
        },
    )
    _write_json(
        output_dir / "compact_proof_sets.json",
        {
            "note": "Compact evidence sets selected from retrieved_evidence_units. These are for downstream compliance checking, not for EU recall measurement.",
            "request_unit_proof_sets": [
                {
                    "request_id": trace.request_id,
                    "request_text": trace.request_text,
                    "evidence_count": len(trace.proof_set.candidates),
                    "positive_evidence_count": len(trace.proof_set.positive_evidence),
                    "counter_evidence_count": len(trace.proof_set.counter_evidence),
                    "context_evidence_count": len(trace.proof_set.context_evidence),
                    "evidence_groups": list(trace.proof_set.evidence_groups),
                    "positive_evidence": [
                        _compact_evidence_hit(candidate, rank)
                        for rank, candidate in enumerate(trace.proof_set.positive_evidence, start=1)
                    ],
                    "counter_evidence": [
                        _compact_evidence_hit(candidate, rank)
                        for rank, candidate in enumerate(trace.proof_set.counter_evidence, start=1)
                    ],
                    "context_evidence": [
                        _compact_evidence_hit(candidate, rank)
                        for rank, candidate in enumerate(trace.proof_set.context_evidence, start=1)
                    ],
                    "evidence_units": [
                        _compact_evidence_hit(candidate, rank)
                        for rank, candidate in enumerate(trace.proof_set.candidates, start=1)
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
                    "verified_ids": _ids(trace.verified_hits),
                    "candidate_union_ids": _candidate_union_ids(trace),
                }
                for trace in traces
            ],
        },
    )
    _write_json(output_dir / "gold_recall_evaluation.json", evaluation)


class TestRuGoldEuRetrievalRecall:
    def test_ru_gold_to_eu_gold_recall_outputs(self):
        _load_local_qwen_config()
        if not os.getenv(RAG_API_KEY_ENV, "").strip():
            pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")
        for path in [RU_GOLD_FILE, EU_GOLD_FILE, EVIDENCE_UNITS_FILE]:
            if not path.exists():
                pytest.fail(f"Required file does not exist: {path}")

        ru_gold_items = _load_ru_gold(RU_GOLD_FILE)
        eu_gold = _load_eu_gold(EU_GOLD_FILE)
        requested_ids = _requested_eval_ids()
        if requested_ids:
            ru_gold_items = [item for item in ru_gold_items if item[0] in requested_ids]
            eu_gold = {request_id: relevant for request_id, relevant in eu_gold.items() if request_id in requested_ids}
        evidence_units = _load_evidence_units(EVIDENCE_UNITS_FILE)
        evidence_ids = {unit.evidence_id for unit in evidence_units}

        assert ru_gold_items, f"No RU gold units in {RU_GOLD_FILE}"
        assert eu_gold, f"No EU retrieval gold labels in {EU_GOLD_FILE}"
        assert evidence_units, f"No EvidenceUnits in {EVIDENCE_UNITS_FILE}"

        output_dir = REPORT_ROOT / f"{_run_id()}-ru-gold-rag"
        retriever = _build_rag_retriever()
        evidence_index = EvidenceIndex(evidence_units)
        traces = [
            retriever.retrieve_trace(request_unit, evidence_index, limit=int(os.getenv("RAG_PROOF_LIMIT", "12")), request_id=request_id)
            for request_id, request_unit, _ in ru_gold_items
        ]
        evaluation = _evaluate_traces(traces, eu_gold, evidence_ids)
        _write_outputs(
            output_dir=output_dir,
            ru_gold_items=ru_gold_items,
            evidence_units=evidence_units,
            traces=traces,
            evaluation=evaluation,
        )

        print(f"\nRU gold RAG output: {output_dir}")
        print(f"Gold recall evaluation: {output_dir / 'gold_recall_evaluation.json'}")
        print(json.dumps(evaluation["summary"], ensure_ascii=False, indent=2))

        assert evaluation["counts"]["missing_gold_evidence_id_requests"] == 0
        assert evaluation["counts"]["evaluated_request_units"] == len(eu_gold)
