from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from model_compliance_checking.compliance_gate import (
    QwenCommentComplianceGate,
    QwenCommentComplianceGateConfig,
    QwenComplianceGate,
    QwenComplianceGateConfig,
    build_comment_compliance_inputs,
    build_comment_compliance_review_report,
    build_compliance_review_report,
    load_relevant_evidence_sets,
    load_request_unit_records,
    load_request_units_with_ids,
)
from tests.request_extract_llm.test_real_qwen_docx_rag_pipeline import (
    REPORT_ROOT,
    RAG_API_KEY_ENV,
    _build_real_qwen_intermediate_outputs,
    _load_local_qwen_config,
    _run_id,
    _write_rag_outputs,
)


ROOT = Path(__file__).resolve().parents[2]
GLOBAL_COMPLIANCE_CACHE_PATH = ROOT / "report" / "rag_llm_cache" / "qwen_compliance_decisions.json"
GLOBAL_COMMENT_COMPLIANCE_CACHE_PATH = ROOT / "report" / "rag_llm_cache" / "qwen_comment_compliance_decisions.json"
DEFAULT_RU_GOLD_FILE = ROOT / "data" / "gold" / "RU" / "request_target_explicit_location_explicit_02.json"
DEFAULT_RETRIEVAL_GOLD_FILE = ROOT / "data" / "gold" / "RU_EU_retrival" / "retrieve_target_explicit_location_explicit_02.json"
DEFAULT_RU_COMPLIANCE_GOLD_FILE = ROOT / "data" / "gold" / "RU_compliance_gate" / "ru_compliance_target_explicit_location_explicit_02.json"
DEFAULT_COMMENT_COMPLIANCE_GOLD_FILE = ROOT / "data" / "gold" / "RC_compliance_gate" / "rc_compliance_target_explicit_location_explicit_02.json"


def _gold_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    env_mapping = {
        "ru_gold_file": "RAG_RU_GOLD_FILE",
        "retrieval_gold_file": "RAG_EU_GOLD_FILE",
        "ru_compliance_gold_file": "RU_COMPLIANCE_GOLD_FILE",
        "comment_compliance_gold_file": "RC_COMPLIANCE_GOLD_FILE",
    }
    defaults = {
        "ru_gold_file": DEFAULT_RU_GOLD_FILE,
        "retrieval_gold_file": DEFAULT_RETRIEVAL_GOLD_FILE,
        "ru_compliance_gold_file": DEFAULT_RU_COMPLIANCE_GOLD_FILE,
        "comment_compliance_gold_file": DEFAULT_COMMENT_COMPLIANCE_GOLD_FILE,
    }
    for target_key, env_name in env_mapping.items():
        value = os.getenv(env_name, "").strip().strip('"')
        if not value and target_key in defaults:
            value = str(defaults[target_key])
        if value:
            sources[target_key] = str(Path(value).resolve())
    return sources


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_key(text: object) -> str:
    value = str(text or "").strip().lower()
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[，。、“”‘’：:；;,.!?！？（）()【】\[\]<>《》/\\'\"`·-]", "", value)
    return value


def _safe_recall(hit_count: int, gold_count: int) -> float:
    return round(hit_count / max(1, gold_count), 6)


def _safe_precision(hit_count: int, pred_count: int) -> float:
    return round(hit_count / max(1, pred_count), 6)


def _load_ru_gold_items(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items: list[dict] = []
    for comment_item in payload.get("items", []):
        comment_text = str(comment_item.get("comment_text") or "")
        for ru in comment_item.get("gold_request_units", []):
            items.append(
                {
                    "request_id": str(ru.get("request_id") or ""),
                    "comment_text": comment_text,
                    "request_text": str(ru.get("request_text") or ""),
                    "target": str(((ru.get("target") or {}).get("target_explicit")) or ((ru.get("target") or {}).get("target_resolved")) or ""),
                    "locations": {
                        _normalize_key(loc)
                        for loc in (((ru.get("location") or {}).get("location_explicit")) or []) + (((ru.get("location") or {}).get("location_resolved")) or [])
                        if _normalize_key(loc)
                    },
                    "operations": set(((ru.get("action") or {}).get("operations")) or []),
                }
            )
    return items


def _load_retrieval_gold_items(path: Path) -> dict[str, set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(item.get("request_id") or ""): {str(eid) for eid in item.get("relevant_evidence_ids", []) if str(eid)}
        for item in payload.get("items", [])
        if str(item.get("request_id") or "")
    }


def _load_ru_compliance_gold_items(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(item.get("request_id") or ""): item
        for item in payload.get("items", [])
        if str(item.get("request_id") or "")
    }


def _load_rc_compliance_gold_items(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        _normalize_key(item.get("comment_text")): item
        for item in payload.get("items", [])
        if _normalize_key(item.get("comment_text"))
    }


def _request_unit_signature_from_record(record: object) -> dict:
    unit = record.request_unit
    target = unit.target.target_resolved or unit.target.target_explicit or unit.target.text_source or ""
    locations = set(
        _normalize_key(loc)
        for loc in list(unit.location.location_explicit or []) + list(unit.location.location_resolved or [])
        if _normalize_key(loc)
    )
    return {
        "request_text": _normalize_key(unit.request_text),
        "target": _normalize_key(target),
        "locations": locations,
        "operations": set(unit.action.operations or []),
    }


def _match_score(pred: dict, gold: dict) -> int:
    score = 0
    if pred["target"] and pred["target"] == _normalize_key(gold["target"]):
        score += 3
    if pred["request_text"] and pred["request_text"] == _normalize_key(gold["request_text"]):
        score += 2
    if pred["locations"] and gold["locations"] and pred["locations"] & gold["locations"]:
        score += 1
    if pred["operations"] and gold["operations"] and pred["operations"] & gold["operations"]:
        score += 1
    return score


def _align_request_units_to_gold(request_unit_records: list[object], ru_gold_items: list[dict]) -> tuple[dict[str, str], dict]:
    gold_by_comment: dict[str, list[dict]] = {}
    for item in ru_gold_items:
        gold_by_comment.setdefault(_normalize_key(item["comment_text"]), []).append(item)

    matched_pred_to_gold: dict[str, str] = {}
    matched_gold_ids: set[str] = set()
    unmatched_predicted_request_ids: list[str] = []

    for record in request_unit_records:
        comment_key = _normalize_key(record.comment_text)
        pred_sig = _request_unit_signature_from_record(record)
        best: tuple[int, dict] | None = None
        for gold in gold_by_comment.get(comment_key, []):
            if gold["request_id"] in matched_gold_ids:
                continue
            score = _match_score(pred_sig, gold)
            if score <= 0:
                continue
            if best is None or score > best[0]:
                best = (score, gold)
        if best is None or best[0] < 2:
            unmatched_predicted_request_ids.append(record.request_id)
            continue
        matched_pred_to_gold[record.request_id] = best[1]["request_id"]
        matched_gold_ids.add(best[1]["request_id"])

    unmatched_gold_request_ids = [
        item["request_id"] for item in ru_gold_items if item["request_id"] not in matched_gold_ids
    ]
    metrics = {
        "predicted_request_units": len(request_unit_records),
        "gold_request_units": len(ru_gold_items),
        "matched_request_units": len(matched_pred_to_gold),
        "precision": _safe_precision(len(matched_pred_to_gold), len(request_unit_records)),
        "recall": _safe_recall(len(matched_pred_to_gold), len(ru_gold_items)),
        "unmatched_predicted_request_ids": unmatched_predicted_request_ids,
        "unmatched_gold_request_ids": unmatched_gold_request_ids,
    }
    return matched_pred_to_gold, metrics


def _evaluate_retrieval_metrics(relevant_sets: list[object], pred_to_gold: dict[str, str], retrieval_gold: dict[str, set[str]]) -> dict:
    per_request: list[dict] = []
    for relevant_set in relevant_sets:
        gold_request_id = pred_to_gold.get(relevant_set.request_id)
        if not gold_request_id:
            continue
        gold_ids = retrieval_gold.get(gold_request_id, set())
        if not gold_ids:
            continue
        pred_ids = {candidate.evidence_unit.evidence_id for candidate in relevant_set.relevant_evidence}
        hit_count = len(pred_ids & gold_ids)
        per_request.append(
            {
                "predicted_request_id": relevant_set.request_id,
                "gold_request_id": gold_request_id,
                "precision": _safe_precision(hit_count, len(pred_ids)),
                "recall": _safe_recall(hit_count, len(gold_ids)),
            }
        )
    if not per_request:
        return {"evaluated_request_units": 0}
    return {
        "evaluated_request_units": len(per_request),
        "macro_precision": round(sum(item["precision"] for item in per_request) / len(per_request), 6),
        "macro_recall": round(sum(item["recall"] for item in per_request) / len(per_request), 6),
        "per_request": per_request,
    }


def _evaluate_ru_compliance_metrics(ru_decisions: list[object], pred_to_gold: dict[str, str], ru_compliance_gold: dict[str, dict]) -> dict:
    evaluated: list[dict] = []
    correct = 0
    for decision in ru_decisions:
        gold_request_id = pred_to_gold.get(decision.request_id)
        if not gold_request_id:
            continue
        gold_item = ru_compliance_gold.get(gold_request_id)
        if not gold_item:
            continue
        gold_verdict = str(gold_item.get("verdict") or "")
        is_correct = decision.verdict == gold_verdict
        correct += int(is_correct)
        evaluated.append(
            {
                "predicted_request_id": decision.request_id,
                "gold_request_id": gold_request_id,
                "predicted_verdict": decision.verdict,
                "gold_verdict": gold_verdict,
                "correct": is_correct,
            }
        )
    if not evaluated:
        return {"evaluated_request_units": 0}
    return {
        "evaluated_request_units": len(evaluated),
        "accuracy": round(correct / len(evaluated), 6),
        "mismatches": [item for item in evaluated if not item["correct"]],
    }


def _evaluate_rc_compliance_metrics(comment_decisions: list[object], rc_compliance_gold: dict[str, dict]) -> dict:
    evaluated: list[dict] = []
    correct = 0
    for decision in comment_decisions:
        gold_item = rc_compliance_gold.get(_normalize_key(decision.comment_text))
        if not gold_item:
            continue
        gold_verdict = str(gold_item.get("verdict") or "")
        is_correct = decision.verdict == gold_verdict
        correct += int(is_correct)
        evaluated.append(
            {
                "predicted_comment_id": decision.comment_id,
                "gold_comment_id": str(gold_item.get("comment_id") or ""),
                "predicted_verdict": decision.verdict,
                "gold_verdict": gold_verdict,
                "correct": is_correct,
            }
        )
    if not evaluated:
        return {"evaluated_comments": 0}
    return {
        "evaluated_comments": len(evaluated),
        "accuracy": round(correct / len(evaluated), 6),
        "mismatches": [item for item in evaluated if not item["correct"]],
    }


def _build_metrics_summary(
    *,
    evidence_units: list[object],
    request_unit_records: list[object],
    relevant_sets: list[object],
    ru_decisions: list[object],
    comment_decisions: list[object],
    sources: dict[str, str],
) -> dict:
    ru_gold_path = Path(sources["ru_gold_file"]) if sources.get("ru_gold_file") else None
    retrieval_gold_path = Path(sources["retrieval_gold_file"]) if sources.get("retrieval_gold_file") else None
    ru_compliance_gold_path = Path(sources["ru_compliance_gold_file"]) if sources.get("ru_compliance_gold_file") else None
    comment_compliance_gold_path = Path(sources["comment_compliance_gold_file"]) if sources.get("comment_compliance_gold_file") else None

    ru_alignment = {}
    retrieval_metrics = {}
    ru_compliance_metrics = {}
    comment_compliance_metrics = {}

    pred_to_gold: dict[str, str] = {}
    if ru_gold_path and ru_gold_path.exists():
        ru_gold_items = _load_ru_gold_items(ru_gold_path)
        pred_to_gold, ru_alignment = _align_request_units_to_gold(request_unit_records, ru_gold_items)

        if retrieval_gold_path and retrieval_gold_path.exists():
            retrieval_gold = _load_retrieval_gold_items(retrieval_gold_path)
            retrieval_metrics = _evaluate_retrieval_metrics(relevant_sets, pred_to_gold, retrieval_gold)

        if ru_compliance_gold_path and ru_compliance_gold_path.exists():
            ru_compliance_gold = _load_ru_compliance_gold_items(ru_compliance_gold_path)
            ru_compliance_metrics = _evaluate_ru_compliance_metrics(ru_decisions, pred_to_gold, ru_compliance_gold)

    if comment_compliance_gold_path and comment_compliance_gold_path.exists():
        rc_compliance_gold = _load_rc_compliance_gold_items(comment_compliance_gold_path)
        comment_compliance_metrics = _evaluate_rc_compliance_metrics(comment_decisions, rc_compliance_gold)

    return {
        "source": sources,
        "counts": {
            "evidence_units": len(evidence_units),
            "request_units": len(request_unit_records),
            "relevant_evidence_sets": len(relevant_sets),
            "ru_compliance_decisions": len(ru_decisions),
            "comment_compliance_decisions": len(comment_decisions),
        },
        "ru_extraction_alignment": ru_alignment,
        "ru_eu_retrieval": retrieval_metrics,
        "ru_compliance_gate": ru_compliance_metrics,
        "rc_compliance_gate": comment_compliance_metrics,
    }


class TestRealQwenFullChainPipeline:
    def test_real_qwen_full_chain_from_docx_to_comment_gate_outputs(self) -> None:
        _load_local_qwen_config()
        if not os.getenv(RAG_API_KEY_ENV, "").strip():
            pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")

        output_dir = REPORT_ROOT / f"{_run_id()}-full-chain"
        evidence_units, request_units, evidence_output, request_output = _build_real_qwen_intermediate_outputs(output_dir)
        retrieval_output, _ = _write_rag_outputs(
            output_dir=output_dir,
            evidence_units=evidence_units,
            request_units=request_units,
            evidence_output=evidence_output,
            request_output=request_output,
        )

        request_units_file = request_output
        retrieved_evidence_file = retrieval_output
        request_units_by_id = dict(load_request_units_with_ids(request_units_file))
        request_unit_records = load_request_unit_records(request_units_file)
        relevant_sets = load_relevant_evidence_sets(retrieved_evidence_file)

        ru_gate = QwenComplianceGate(
            QwenComplianceGateConfig(
                qwen_model=os.getenv("COMPLIANCE_GATE_QWEN_MODEL", "qwen-plus"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("COMPLIANCE_GATE_QWEN_CACHE", str(GLOBAL_COMPLIANCE_CACHE_PATH)),
            )
        )
        ru_decisions = [
            ru_gate.evaluate(
                request_units_by_id[relevant_set.request_id],
                relevant_set,
                request_id=relevant_set.request_id,
            )
            for relevant_set in relevant_sets
            if relevant_set.request_id in request_units_by_id
        ]

        compliance_output = output_dir / "compliance_decisions.json"
        _write_json(
            compliance_output,
            {
                "source": {
                    "request_units_file": str(request_units_file),
                    "retrieved_evidence_units_file": str(retrieved_evidence_file),
                    **_gold_sources(),
                },
                "note": "RU-level compliance decisions for the full chain run.",
                "decisions": [decision.to_dict() for decision in ru_decisions],
            },
        )

        comment_inputs = build_comment_compliance_inputs(request_unit_records, ru_decisions)
        comment_gate = QwenCommentComplianceGate(
            QwenCommentComplianceGateConfig(
                qwen_model=os.getenv("COMMENT_COMPLIANCE_GATE_QWEN_MODEL", "qwen-plus"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("COMMENT_COMPLIANCE_GATE_QWEN_CACHE", str(GLOBAL_COMMENT_COMPLIANCE_CACHE_PATH)),
            )
        )
        comment_decisions = comment_gate.evaluate_batch(comment_inputs)

        comment_output = output_dir / "comment_compliance_decisions.json"
        _write_json(
            comment_output,
            {
                "source": {
                    "request_units_file": str(request_units_file),
                    "retrieved_evidence_units_file": str(retrieved_evidence_file),
                    "ru_compliance_decisions_file": str(compliance_output),
                    **_gold_sources(),
                },
                "note": "Comment-level compliance decisions for the full chain run.",
                "decisions": [decision.to_dict() for decision in comment_decisions],
            },
        )

        metrics_output = output_dir / "metrics_summary.json"
        sources = {
            "evidence_units_file": str(evidence_output),
            "request_units_file": str(request_output),
            "retrieved_evidence_units_file": str(retrieval_output),
            "ru_compliance_decisions_file": str(compliance_output),
            "comment_compliance_decisions_file": str(comment_output),
            **_gold_sources(),
        }
        _write_json(
            metrics_output,
            _build_metrics_summary(
                evidence_units=evidence_units,
                request_unit_records=request_unit_records,
                relevant_sets=relevant_sets,
                ru_decisions=ru_decisions,
                comment_decisions=comment_decisions,
                sources=sources,
            ),
        )

        for extra_path in [
            output_dir / "request_unit_evidence_units.json",
            output_dir / "compliance_review_report.json",
            output_dir / "comment_compliance_review_report.json",
            output_dir / "gold_relevance_template.json",
            output_dir / "full_chain_summary.json",
        ]:
            if extra_path.exists():
                extra_path.unlink()

        print(f"\nEvidenceUnit output: {evidence_output}")
        print(f"RequestUnit output: {request_output}")
        print(f"RAG retrieved EvidenceUnit output: {retrieval_output}")
        print(f"RAG recall candidate pool: {output_dir / 'recall_candidate_pool.json'}")
        print(f"RAG retrieval diagnostics: {output_dir / 'retrieval_diagnostics.json'}")
        print(f"RU compliance output: {compliance_output}")
        print(f"Comment compliance output: {comment_output}")
        print(f"Metrics summary: {metrics_output}")

        assert evidence_units, "EvidenceUnit generation produced no units."
        assert request_units, "RequestUnit extraction produced no units."
        assert relevant_sets, "RAG retrieval produced no relevant evidence sets."
        assert ru_decisions, "RU compliance gate produced no decisions."
        assert comment_decisions, "Comment compliance gate produced no decisions."
