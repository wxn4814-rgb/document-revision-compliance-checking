from __future__ import annotations

import json

from model_compliance_checking.compliance_gate import QwenComplianceGate, relevant_evidence_set_from_payload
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


def test_compliance_gate_parses_structured_qwen_output() -> None:
    request_unit = request_unit_from_payload(
        {
            "request_text": "Please remove placeholder wording from the section title.",
            "target": {
                "text_source": "placeholder wording",
                "target_explicit": "placeholder wording",
                "target_resolved": None,
                "aspect_text": "title wording",
            },
            "action": {
                "text_source": "remove",
                "suggestion_text": "remove placeholder wording",
                "operations": ["delete", "rewrite"],
            },
            "location": {
                "text_source": "section title",
                "location_explicit": ["section title"],
                "location_resolved": ["section title"],
            },
            "reasons": None,
        }
    )
    relevant_set = relevant_evidence_set_from_payload(
        {
            "request_id": "RU-1",
            "request_text": request_unit.request_text,
            "coverage": {"target": True, "location": True},
            "missing_slots": ["aspect", "operation"],
            "evidence_units": [
                {
                    "evidence_id": "SEC-3",
                    "alignment_type": "section",
                    "modality_type": "text",
                    "edit_type": "renamed",
                    "candidate_score": 0.98,
                    "covered_slots": ["target", "location", "operation"],
                    "missing_slots": ["aspect"],
                    "old_text": "Research Problem and Framework (TBD)",
                    "new_text": "Research Problem and Framework",
                }
            ],
        }
    )

    gate = QwenComplianceGate()
    gate._client = _FakeClient(
        {
            "verdict": "complied",
            "confidence": 0.93,
            "satisfied_points": ["标题中的占位词已删除"],
            "unsatisfied_points": [],
            "missing_evidence_reason": None,
            "explanation": "证据显示标题中的占位词已经被删除，符合该修改要求。",
            "citations": [
                {
                    "evidence_id": "SEC-3",
                    "role": "supporting",
                    "reason": "旧标题包含占位词，新标题已去除",
                    "covered_points": ["删除占位词"],
                }
            ],
            "notes": ["stubbed_qwen"],
        }
    )

    decision = gate.evaluate(request_unit, relevant_set, request_id="RU-1")

    assert decision.verdict == "complied"
    assert decision.confidence == 0.93
    assert decision.citations[0].evidence_id == "SEC-3"
    assert decision.citations[0].role == "supporting"
    assert "占位词" in decision.explanation


def test_compliance_gate_short_circuits_empty_evidence() -> None:
    request_unit = request_unit_from_payload(
        {
            "request_text": "Please explain why bias decomposition is introduced here.",
            "target": {
                "text_source": "why bias decomposition is introduced",
                "target_explicit": "bias decomposition",
                "target_resolved": None,
                "aspect_text": "motivation",
            },
            "action": {
                "text_source": "explain",
                "suggestion_text": "add a motivation sentence",
                "operations": ["add", "rewrite"],
            },
            "location": {
                "text_source": "section 2.2 opening",
                "location_explicit": ["2.2"],
                "location_resolved": ["2.2 opening"],
            },
            "reasons": ["readers cannot understand why this step comes first"],
        }
    )
    relevant_set = relevant_evidence_set_from_payload(
        {
            "request_id": "RU-2",
            "request_text": request_unit.request_text,
            "coverage": {},
            "missing_slots": ["target", "aspect", "location", "operation"],
            "evidence_units": [],
        }
    )

    decision = QwenComplianceGate().evaluate(request_unit, relevant_set, request_id="RU-2")

    assert decision.verdict == "insufficient_evidence"
    assert decision.citations == []
    assert "empty_relevant_evidence_set" in decision.notes
