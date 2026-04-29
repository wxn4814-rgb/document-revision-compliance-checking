from __future__ import annotations

from model_compliance_checking.compliance_gate.request_unit_gate import relevant_evidence_set_from_payload
from model_compliance_checking.to_retrival.schemas import (
    EvidenceBinding,
    EvidenceUnit,
    RelevantEvidenceCandidate,
    RelevantEvidenceSet,
)


def test_relevant_evidence_set_serializes_evidence_bindings() -> None:
    unit = EvidenceUnit(
        evidence_id="EU-1",
        alignment_type="span",
        modality_type="text",
        edit_type="replace",
        old_text="old",
        new_text="new",
    )
    evidence_set = RelevantEvidenceSet(
        request_id="RU-1",
        request_text="rewrite target sentence",
        relevant_evidence=[RelevantEvidenceCandidate(evidence_unit=unit, score=0.9)],
        evidence_bindings=[
            EvidenceBinding(
                evidence_id="EU-1",
                role="support",
                covered_ru_fields=["target", "action", "location"],
                relation_to_ru="directly rewrites the requested target sentence",
                selection_reason="直接覆盖 RU 的目标和改写动作",
                sufficiency="strong",
                confidence=0.91,
            )
        ],
        support_evidence_ids=["EU-1"],
    )

    payload = evidence_set.to_dict()

    assert payload["support_evidence_ids"] == ["EU-1"]
    assert payload["evidence_bindings"][0]["role"] == "support"
    assert payload["evidence_bindings"][0]["covered_ru_fields"] == ["target", "action", "location"]


def test_relevant_evidence_set_from_payload_preserves_bindings() -> None:
    evidence_set = relevant_evidence_set_from_payload(
        {
            "request_id": "RU-1",
            "request_text": "delete template sentence",
            "support_evidence_ids": ["SPN-1"],
            "missing_ru_fields": [],
            "evidence_bindings": [
                {
                    "evidence_id": "SPN-1",
                    "role": "support",
                    "covered_ru_fields": ["target", "action", "location"],
                    "relation_to_ru": "span contains the deleted template sentence",
                    "selection_reason": "直接证明模板句被删除",
                    "sufficiency": "strong",
                    "confidence": 0.95,
                }
            ],
            "evidence_units": [
                {
                    "evidence_id": "SPN-1",
                    "alignment_type": "span",
                    "modality_type": "text",
                    "edit_type": "delete",
                    "old_text": "template sentence",
                    "new_text": "",
                }
            ],
        }
    )

    assert evidence_set.support_evidence_ids == ["SPN-1"]
    assert evidence_set.evidence_bindings[0].evidence_id == "SPN-1"
    assert evidence_set.evidence_bindings[0].sufficiency == "strong"
