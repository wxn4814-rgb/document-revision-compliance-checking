from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from model_compliance_checking.compliance_gate import (
    build_comment_compliance_inputs,
    QwenCommentComplianceGate,
    load_request_unit_records,
)
from model_compliance_checking.compliance_gate.request_comment_gate import RequestUnitRecord
from model_compliance_checking.compliance_gate.schemas import ComplianceDecision, ComplianceCitation
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.choices = [type("Choice", (), {"message": type("Msg", (), {"content": json.dumps(payload, ensure_ascii=False)})()})()]


class _FakeChatCompletions:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def create(self, **_: object) -> _FakeResponse:
        return _FakeResponse(self.payload)


class _FakeClient:
    def __init__(self, payload: dict) -> None:
        self.chat = type("Chat", (), {"completions": _FakeChatCompletions(payload)})()


def _workspace_temp_file(prefix: str) -> Path:
    temp_dir = Path(__file__).resolve().parent / ".tmp_comment_gate"
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir / f"{prefix}-{uuid.uuid4().hex}.json"


def test_load_request_unit_records_requires_first_class_comment_fields() -> None:
    payload = {
        "request_units": [
            {
                "request_id": "C01-RU01",
                "request_text": "删除占位词",
            }
        ]
    }
    path = _workspace_temp_file("missing-comment-fields")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="comment_id"):
        load_request_unit_records(path)


def test_load_request_unit_records_reads_first_class_comment_fields() -> None:
    payload = {
        "request_units": [
            {
                "request_id": "C01-RU01",
                "comment_id": "C01",
                "comment_text": "请删除占位词并补充定义说明。",
                "request_text": "删除占位词",
            }
        ]
    }
    path = _workspace_temp_file("first-class-comment-fields")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    records = load_request_unit_records(path)

    assert len(records) == 1
    assert records[0].comment_id == "C01"
    assert records[0].comment_text == "请删除占位词并补充定义说明。"


def test_build_comment_inputs_groups_multiple_ru_under_same_comment() -> None:
    records = [
        RequestUnitRecord(
            request_id="C01-RU01",
            comment_id="C01",
            comment_text="请删除占位词并补充定义说明。",
            request_unit=request_unit_from_payload({"request_text": "删除占位词"}),
        ),
        RequestUnitRecord(
            request_id="C01-RU02",
            comment_id="C01",
            comment_text="请删除占位词并补充定义说明。",
            request_unit=request_unit_from_payload({"request_text": "补充定义说明"}),
        ),
    ]
    ru_decisions = [
        ComplianceDecision(
            request_id="C01-RU01",
            request_text="删除占位词",
            verdict="complied",
            confidence=0.9,
            citations=[ComplianceCitation(evidence_id="SEC-1", role="supporting")],
        ),
        ComplianceDecision(
            request_id="C01-RU02",
            request_text="补充定义说明",
            verdict="not_complied",
            confidence=0.85,
            citations=[ComplianceCitation(evidence_id="SEC-2", role="contradicting")],
        ),
    ]

    items = build_comment_compliance_inputs(records, ru_decisions)

    assert len(items) == 1
    assert items[0].comment_id == "C01"
    assert items[0].comment_text == "请删除占位词并补充定义说明。"
    assert [summary.request_id for summary in items[0].ru_summaries] == ["C01-RU01", "C01-RU02"]


def test_qwen_comment_gate_parses_structured_output() -> None:
    item = build_comment_compliance_inputs(
        records=[
            RequestUnitRecord(
                request_id="C01-RU01",
                comment_id="C01",
                comment_text="请删除占位词并补充定义说明。",
                request_unit=request_unit_from_payload({"request_text": "删除占位词"}),
            ),
            RequestUnitRecord(
                request_id="C01-RU02",
                comment_id="C01",
                comment_text="请删除占位词并补充定义说明。",
                request_unit=request_unit_from_payload({"request_text": "补充定义说明"}),
            ),
        ],
        ru_decisions=[
            ComplianceDecision(
                request_id="C01-RU01",
                request_text="删除占位词",
                verdict="complied",
                confidence=0.91,
                citations=[ComplianceCitation(evidence_id="SEC-1", role="supporting")],
            ),
            ComplianceDecision(
                request_id="C01-RU02",
                request_text="补充定义说明",
                verdict="not_complied",
                confidence=0.88,
                citations=[ComplianceCitation(evidence_id="SEC-2", role="contradicting")],
            ),
        ],
    )[0]

    gate = QwenCommentComplianceGate()
    gate._client = _FakeClient(
        {
            "verdict": "partially_complied",
            "confidence": 0.92,
            "satisfied_ru_ids": ["C01-RU01"],
            "partially_complied_ru_ids": [],
            "not_complied_ru_ids": ["C01-RU02"],
            "insufficient_ru_ids": [],
            "blocking_ru_ids": ["C01-RU02"],
            "key_evidence_ids": ["SEC-1", "SEC-2"],
            "explanation": "该评论包含两个原子要求，其中一个已满足，另一个未满足，因此整体为部分满足。",
            "notes": ["stubbed_qwen_comment_gate"],
        }
    )

    decision = gate.evaluate(item)

    assert decision.comment_id == "C01"
    assert decision.verdict == "partially_complied"
    assert decision.satisfied_ru_ids == ["C01-RU01"]
    assert decision.not_complied_ru_ids == ["C01-RU02"]
    assert decision.key_evidence_ids == ["SEC-1", "SEC-2"]
    assert "部分满足" == decision.verdict_label
