from __future__ import annotations

from model_compliance_checking.compliance_gate.request_unit_payload import (
    REQUEST_UNIT_COMPLIANCE_PROMPT_VERSION,
    build_request_unit_compliance_payload,
    request_unit_compliance_system_prompt,
)
from model_compliance_checking.compliance_gate.request_unit_gate import relevant_evidence_set_from_payload
from model_compliance_checking.compliance_gate.request_unit_gate import QwenComplianceGate
from model_compliance_checking.compliance_gate.schemas import (
    CommentComplianceDecision,
    ComplianceCitation,
    ComplianceDecision,
)
from model_compliance_checking.to_retrival.schemas import (
    EvidenceBinding,
    EvidenceUnit,
    RelevantEvidenceCandidate,
    RelevantEvidenceSet,
)
from model_request_extract_llm.request_unit.models import CoreRequestUnit, RequestAction, RequestLocation, RequestTarget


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
                selection_reason="directly covers target and rewrite action",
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
                    "selection_reason": "directly proves template sentence was deleted",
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


def test_retrieval_binding_without_role_omits_role_from_payload() -> None:
    binding = EvidenceBinding(
        evidence_id="SPN-1",
        role="",
        covered_ru_fields=["target", "action"],
        relation_to_ru="selected as relevant changed text",
        selection_reason="covers target and action",
        sufficiency="strong",
        confidence=0.9,
    )

    payload = binding.to_dict()

    assert "role" not in payload


def test_compliance_payload_does_not_trust_retrieval_roles() -> None:
    unit = EvidenceUnit(
        evidence_id="SPN-1",
        alignment_type="span",
        modality_type="text",
        edit_type="delete",
        old_text="stale sentence",
        new_text="",
    )
    evidence_set = RelevantEvidenceSet(
        request_id="RU-1",
        request_text="delete stale sentence",
        relevant_evidence=[RelevantEvidenceCandidate(evidence_unit=unit, score=0.9)],
        evidence_bindings=[
            EvidenceBinding(
                evidence_id="SPN-1",
                role="contradict",
                covered_ru_fields=["target", "action"],
                relation_to_ru="retrieval-only relevance explanation",
                selection_reason="selected by EU selector",
                sufficiency="strong",
                confidence=0.91,
            )
        ],
        support_evidence_ids=["SPN-1"],
        contradict_evidence_ids=["OTHER"],
    )
    request_unit = CoreRequestUnit(
        request_text="delete stale sentence",
        target=RequestTarget(target_explicit="stale sentence"),
        action=RequestAction(operations=["delete"]),
        location=RequestLocation(location_explicit=["paragraph 1"]),
    )

    payload = build_request_unit_compliance_payload(
        "RU-1",
        request_unit,
        evidence_set,
        candidate_text_chars=200,
    )
    relevant = payload["relevant_evidence_set"]

    assert relevant["selected_evidence_ids"] == ["SPN-1"]
    assert "support_evidence_ids" not in relevant
    assert "contradict_evidence_ids" not in relevant
    assert "role" not in relevant["evidence_bindings"][0]
    assert payload["output_schema"]["citations"][0]["role"] == "support | contradict"


def test_compliance_gate_normalizes_citation_role_against_verdict() -> None:
    unit = EvidenceUnit(
        evidence_id="EU-1",
        alignment_type="span",
        modality_type="text",
        edit_type="match",
        old_text="stale sentence",
        new_text="stale sentence",
    )
    evidence_set = RelevantEvidenceSet(
        request_id="RU-1",
        request_text="delete stale sentence",
        relevant_evidence=[RelevantEvidenceCandidate(evidence_unit=unit, score=0.9)],
    )

    decision = QwenComplianceGate()._decision_from_payload(
        "RU-1",
        "delete stale sentence",
        evidence_set,
        {
            "verdict": "not_complied",
            "confidence": 0.9,
            "satisfied_points": [],
            "unsatisfied_points": ["target remains"],
            "explanation": "target remains",
            "citations": [
                {
                    "evidence_id": "EU-1",
                    "role": "support",
                    "reason": "target remains unchanged",
                    "covered_points": ["target"],
                }
            ],
        },
    )

    assert decision.citations[0].role == "contradict"


def test_request_unit_compliance_prompt_preserves_core_boundary() -> None:
    prompt = request_unit_compliance_system_prompt()

    assert "compact_few_shot" in REQUEST_UNIT_COMPLIANCE_PROMPT_VERSION
    assert "通用判定原则" in prompt
    assert "实质满足" in prompt
    assert "revision_delta" in prompt
    assert "输出 not_complied" in prompt
    assert "RU 原文 request_text" in prompt
    assert "不要只看结构化字段" in prompt
    assert "few-shot 示例" in prompt
    assert "verdict=partially_complied" in prompt
    assert "Citation role is relative to RU satisfaction" in prompt


def test_request_unit_compliance_payload_does_not_duplicate_prompt_policy() -> None:
    import inspect

    source = inspect.getsource(build_request_unit_compliance_payload)

    assert "decision_boundary" not in source
    assert "judgement_rules" not in source


def test_compliance_review_reason_is_compact() -> None:
    decision = ComplianceDecision(
        request_id="RU-1",
        request_text="define MAE at first occurrence",
        verdict="not_complied",
        explanation="证据只说明 MAE 的作用，没有给出定义。后续长篇分析不应该进入人工审阅报告。",
    )

    review = decision.to_review_dict()

    assert review["reason"] == "证据只说明 MAE 的作用，没有给出定义。"


def test_compliance_review_reason_keeps_section_number() -> None:
    decision = ComplianceDecision(
        request_id="RU-2",
        request_text="add motivation at section 2.2",
        verdict="complied",
        explanation="BLK-23在2.2节开头新增动机说明，满足请求。",
    )

    review = decision.to_review_dict()

    assert review["reason"] == "BLK-23在2.2节开头新增动机说明，满足请求。"


def test_ru_review_omits_label_and_keeps_evidence_text() -> None:
    decision = ComplianceDecision(
        request_id="RU-1",
        request_text="delete stale sentence",
        verdict="not_complied",
        explanation="target remains",
        citations=[
            ComplianceCitation(
                evidence_id="EU-1",
                role="contradict",
                reason="target remains",
                old_text="stale sentence",
                new_text="stale sentence",
            )
        ],
    )

    review = decision.to_review_dict()

    assert "verdict_label" not in review
    assert review["evidence"][0]["old_text"] == "stale sentence"
    assert review["evidence"][0]["new_text"] == "stale sentence"


def test_comment_review_uses_ru_texts_in_ru_status() -> None:
    decision = CommentComplianceDecision(
        comment_id="C01",
        comment_text="fix both points",
        verdict="partially_complied",
        satisfied_ru_ids=["RU-1"],
        not_complied_ru_ids=["RU-2"],
        satisfied_ru_texts=["add citation"],
        not_complied_ru_texts=["delete stale sentence"],
        blocking_ru_texts=["delete stale sentence"],
        explanation="one point remains",
    )

    review = decision.to_review_dict()

    assert "verdict_label" not in review
    assert "blocking_ru" not in review
    assert "key_evidence_ids" not in review
    assert review["ru_status"]["satisfied"] == ["add citation"]
    assert review["ru_status"]["not_complied"] == ["delete stale sentence"]
