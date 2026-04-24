from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from model_compliance_checking.compliance_gate import (
    build_comment_compliance_inputs,
    build_comment_compliance_review_report,
    build_compliance_review_report,
    load_request_unit_records,
    QwenComplianceGate,
    QwenComplianceGateConfig,
    QwenCommentComplianceGate,
    QwenCommentComplianceGateConfig,
    load_relevant_evidence_sets,
    load_request_units_with_ids,
)


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / "report" / "qwen_docx_rag_test"
GLOBAL_COMPLIANCE_CACHE_PATH = ROOT / "report" / "rag_llm_cache" / "qwen_compliance_decisions.json"
GLOBAL_COMMENT_COMPLIANCE_CACHE_PATH = ROOT / "report" / "rag_llm_cache" / "qwen_comment_compliance_decisions.json"
RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"


def _latest_report_dir() -> Path | None:
    if not REPORT_ROOT.exists():
        return None
    candidates = []
    for item in REPORT_ROOT.iterdir():
        if not item.is_dir():
            continue
        if (item / "request_units_from_gold.json").exists() and (item / "retrieved_evidence_units.json").exists():
            candidates.append(item)
    if not candidates:
        return None
    return sorted(candidates, key=lambda value: value.stat().st_mtime, reverse=True)[0]


def _load_request_unit_map(path: Path) -> dict[str, object]:
    return dict(load_request_units_with_ids(path))


class TestRealQwenComplianceGate:
    def test_real_qwen_compliance_gate_on_latest_rag_output(self) -> None:
        if not os.getenv(RAG_API_KEY_ENV, "").strip():
            pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")

        report_dir = _latest_report_dir()
        if report_dir is None:
            pytest.skip("No reusable RAG report with request_units_from_gold.json + retrieved_evidence_units.json found.")

        request_units_file = report_dir / "request_units_from_gold.json"
        retrieved_evidence_file = report_dir / "retrieved_evidence_units.json"

        request_units = _load_request_unit_map(request_units_file)
        request_unit_records = load_request_unit_records(request_units_file)
        relevant_sets = load_relevant_evidence_sets(retrieved_evidence_file)
        assert relevant_sets, f"No relevant evidence sets in {retrieved_evidence_file}"

        gate = QwenComplianceGate(
            QwenComplianceGateConfig(
                qwen_model=os.getenv("COMPLIANCE_GATE_QWEN_MODEL", "qwen-plus"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("COMPLIANCE_GATE_QWEN_CACHE", str(GLOBAL_COMPLIANCE_CACHE_PATH)),
            )
        )

        decisions = []
        for relevant_set in relevant_sets:
            request_unit = request_units.get(relevant_set.request_id)
            assert request_unit is not None, f"Missing request unit for {relevant_set.request_id}"
            decisions.append(gate.evaluate(request_unit, relevant_set, request_id=relevant_set.request_id))

        output_path = report_dir / "compliance_decisions.json"
        review_output_path = report_dir / "compliance_review_report.json"
        comment_output_path = report_dir / "comment_compliance_decisions.json"
        comment_review_output_path = report_dir / "comment_compliance_review_report.json"
        output_path.write_text(
            json.dumps(
                {
                    "source": {
                        "request_units_file": str(request_units_file),
                        "retrieved_evidence_units_file": str(retrieved_evidence_file),
                    },
                    "note": "Final compliance-gate decisions over RequestUnit + relevant evidence set.",
                    "decisions": [decision.to_dict() for decision in decisions],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        review_output_path.write_text(
            json.dumps(
                build_compliance_review_report(
                    decisions,
                    source={
                        "request_units_file": str(request_units_file),
                        "retrieved_evidence_units_file": str(retrieved_evidence_file),
                        "compliance_decisions_file": str(output_path),
                    },
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        comment_gate = QwenCommentComplianceGate(
            QwenCommentComplianceGateConfig(
                qwen_model=os.getenv("COMMENT_COMPLIANCE_GATE_QWEN_MODEL", "qwen-plus"),
                qwen_api_key_env_var=RAG_API_KEY_ENV,
                qwen_cache_path=os.getenv("COMMENT_COMPLIANCE_GATE_QWEN_CACHE", str(GLOBAL_COMMENT_COMPLIANCE_CACHE_PATH)),
            )
        )
        comment_inputs = build_comment_compliance_inputs(request_unit_records, decisions)
        comment_decisions = comment_gate.evaluate_batch(comment_inputs)
        comment_output_path.write_text(
            json.dumps(
                {
                    "source": {
                        "request_units_file": str(request_units_file),
                        "retrieved_evidence_units_file": str(retrieved_evidence_file),
                        "ru_compliance_decisions_file": str(output_path),
                    },
                    "note": "Final comment-level compliance decisions aggregated from RU-level decisions.",
                    "decisions": [decision.to_dict() for decision in comment_decisions],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        comment_review_output_path.write_text(
            json.dumps(
                build_comment_compliance_review_report(
                    comment_decisions,
                    source={
                        "request_units_file": str(request_units_file),
                        "retrieved_evidence_units_file": str(retrieved_evidence_file),
                        "ru_compliance_decisions_file": str(output_path),
                        "comment_compliance_decisions_file": str(comment_output_path),
                    },
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"\nCompliance output: {output_path}")
        print(f"Compliance review report: {review_output_path}")
        print(f"Comment compliance output: {comment_output_path}")
        print(f"Comment compliance review report: {comment_review_output_path}")
        assert decisions
