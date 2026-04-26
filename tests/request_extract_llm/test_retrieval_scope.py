from __future__ import annotations

from model_compliance_checking.to_retrival.rag.link_verifier import CONTEXT_ONLY, DIRECT_POSITIVE
from model_compliance_checking.to_retrival.rag.relevant_evidence_selector import RelevantEvidenceSelector
from model_compliance_checking.to_retrival.rag.request_utils import (
    has_precise_location,
    location_descriptor_terms,
    precise_location_terms,
    request_unit_from_payload,
    resolved_location_terms,
    scope_location_terms,
)
from model_compliance_checking.to_retrival.schemas import EvidenceRetrievalHit, EvidenceUnit


def _hit(
    evidence_id: str,
    *,
    alignment_type: str,
    old_id: str,
    new_id: str,
    old_text: str,
    new_text: str,
    old_path: list[str],
    new_path: list[str],
    relation: str,
    score: float,
    covered_slots: list[str],
    slot_scores: dict[str, float],
) -> EvidenceRetrievalHit:
    return EvidenceRetrievalHit(
        evidence_unit=EvidenceUnit(
            evidence_id=evidence_id,
            alignment_type=alignment_type,
            modality_type="text",
            edit_type="rewrite" if old_text != new_text else "match",
            score=score,
            old_id=old_id,
            new_id=new_id,
            old_text=old_text,
            new_text=new_text,
            old_path=old_path,
            new_path=new_path,
        ),
        score=score,
        channel="test",
        covered_slots=covered_slots,
        slot_scores=slot_scores,
        channel_scores={"test": score},
        relation=relation,
        verifier_scores={
            "qwen_pairwise_score": score,
            "qwen_location_match": 1.0 if "location" in covered_slots else 0.0,
            "qwen_operation_match": 1.0 if "operation" in covered_slots else 0.0,
            "qwen_observed_change": 1.0 if old_text != new_text else 0.0,
        },
        notes=[],
    )


def test_precise_location_helpers_detect_fine_scope_terms():
    request_unit = request_unit_from_payload(
        {
            "request_text": "第 3.2 节结果段中的“全部20组实验均顺利通过”需要改写为包含“零误差检验”的具体表述。",
            "target": {
                "text_source": "“全部20组实验均顺利通过”",
                "target_explicit": "全部20组实验均顺利通过",
                "aspect_text": "具体表述",
            },
            "action": {
                "text_source": "需要改写",
                "suggestion_text": "改写为包含“零误差检验”的具体表述",
                "operations": ["rewrite"],
            },
            "location": {
                "text_source": "第 3.2 节结果段",
                "location_explicit": ["第3.2节"],
                "location_resolved": ["第3.2节结果段"],
            },
        }
    )

    assert has_precise_location(request_unit) is True
    assert "第3.2节结果段" in precise_location_terms(request_unit)
    assert "paragraph" in location_descriptor_terms(request_unit)


def test_scope_location_terms_prefer_explicit_anchor_and_keep_resolved_expansion():
    request_unit = request_unit_from_payload(
        {
            "request_text": "Rewrite the opening sentence in section 3.2.",
            "target": {
                "text_source": "opening sentence",
                "target_explicit": "opening sentence",
                "aspect_text": "rewrite",
            },
            "action": {
                "text_source": "rewrite",
                "suggestion_text": "rewrite it",
                "operations": ["rewrite"],
            },
            "location": {
                "text_source": "section 3.2 opening sentence",
                "location_explicit": ["section 3.2"],
                "location_resolved": ["3.2 opening sentence"],
            },
        }
    )

    assert scope_location_terms(request_unit) == ["section 3.2"]
    assert resolved_location_terms(request_unit) == [
        "section 3.2 opening sentence",
        "3.2 opening sentence",
    ]


def test_selector_drops_broad_same_section_noise_and_same_group_overflow():
    request_unit = request_unit_from_payload(
        {
            "request_text": "第 3.2 节结果段中的“全部20组实验均顺利通过”需要改写为包含“零误差检验”的具体表述。",
            "target": {
                "text_source": "“全部20组实验均顺利通过”",
                "target_explicit": "全部20组实验均顺利通过",
                "aspect_text": "具体表述",
            },
            "action": {
                "text_source": "需要改写",
                "suggestion_text": "改写为包含“零误差检验”的具体表述",
                "operations": ["rewrite"],
            },
            "location": {
                "text_source": "第 3.2 节结果段",
                "location_explicit": ["第3.2节"],
                "location_resolved": ["第3.2节结果段"],
            },
        }
    )
    selector = RelevantEvidenceSelector()

    block_hit = _hit(
        "BLK-64",
        alignment_type="block",
        old_id="blk_64",
        new_id="blk_64",
        old_text="全部20组实验均顺利通过。",
        new_text="20组实验均顺利通过零误差检验。",
        old_path=["Results", "3.2 Zero Error Validation", "blk_64"],
        new_path=["Results", "3.2 Zero Error Validation", "blk_64"],
        relation=DIRECT_POSITIVE,
        score=0.95,
        covered_slots=["target", "location", "operation"],
        slot_scores={
            "target": 1.0,
            "location": 1.0,
            "location_raw": 1.0,
            "location_precise": 0.78,
            "location_boundary": 0.0,
            "location_structure": 0.0,
            "operation": 1.0,
        },
    )
    span_hit = _hit(
        "SPN-130",
        alignment_type="span",
        old_id="blk_64_span_0",
        new_id="blk_64_span_0",
        old_text="全部20组实验均顺利通过",
        new_text="20组实验均顺利通过零误差检验",
        old_path=["Results", "3.2 Zero Error Validation", "blk_64"],
        new_path=["Results", "3.2 Zero Error Validation", "blk_64"],
        relation=DIRECT_POSITIVE,
        score=0.94,
        covered_slots=["target", "location", "operation"],
        slot_scores={
            "target": 1.0,
            "location": 1.0,
            "location_raw": 1.0,
            "location_precise": 0.82,
            "location_boundary": 0.0,
            "location_structure": 0.0,
            "operation": 1.0,
        },
    )
    same_group_noise = _hit(
        "SPN-132",
        alignment_type="span",
        old_id="blk_64_span_2",
        new_id="blk_64_span_2",
        old_text="结论说明",
        new_text="测试一下能不能识别出该条新增内容。",
        old_path=["Results", "3.2 Zero Error Validation", "blk_64"],
        new_path=["Results", "3.2 Zero Error Validation", "blk_64"],
        relation=CONTEXT_ONLY,
        score=0.72,
        covered_slots=["location", "operation"],
        slot_scores={
            "location": 0.25,
            "location_raw": 1.0,
            "location_precise": 0.12,
            "location_boundary": 0.0,
            "location_structure": 0.0,
            "operation": 1.0,
        },
    )
    broad_noise = _hit(
        "BLK-63",
        alignment_type="block",
        old_id="blk_63",
        new_id="blk_63",
        old_text="机制参考下界（MRLB）验证结果如下。",
        new_text="机制参考下界（MRLB）验证结果如下。",
        old_path=["Results", "3.2 Zero Error Validation", "blk_63"],
        new_path=["Results", "3.2 Zero Error Validation", "blk_63"],
        relation=CONTEXT_ONLY,
        score=0.70,
        covered_slots=["location"],
        slot_scores={
            "location": 0.18,
            "location_raw": 1.0,
            "location_precise": 0.0,
            "location_boundary": 0.0,
            "location_structure": 0.0,
            "operation": 0.0,
        },
    )

    result = selector.build(
        request_unit,
        [block_hit, span_hit, same_group_noise, broad_noise],
        request_id="RU-17",
    )

    assert [item.evidence_unit.evidence_id for item in result.relevant_evidence] == ["BLK-64", "SPN-130"]


def test_selector_keeps_precise_scope_changed_hit_without_target_surface_form():
    request_unit = request_unit_from_payload(
        {
            "request_text": "请将第 3.4 节首段关于扰乱模式的说明拆成两句，不要在同一句中连续堆叠多个并列分句。",
            "target": {
                "text_source": "关于扰乱模式的说明",
                "target_explicit": "扰乱模式的说明",
                "aspect_text": "拆成两句",
            },
            "action": {
                "text_source": "拆成两句",
                "suggestion_text": "将说明拆成两句",
                "operations": ["rewrite"],
            },
            "location": {
                "text_source": "第 3.4 节首段",
                "location_explicit": ["第3.4节"],
                "location_resolved": ["第3.4节首段"],
            },
        }
    )
    selector = RelevantEvidenceSelector()
    changed_hit = _hit(
        "BLK-69",
        alignment_type="block",
        old_id="blk_69",
        new_id="blk_69",
        old_text="原句将多个并列分句连续堆叠在一起。",
        new_text="第一句说明前三种模式。第二句说明不包括扰乱对照组SYs。",
        old_path=["Results", "3.4 Placebo", "blk_69"],
        new_path=["Results", "3.4 Placebo", "blk_69"],
        relation=DIRECT_POSITIVE,
        score=0.88,
        covered_slots=["location", "operation"],
        slot_scores={
            "target": 0.0,
            "location": 1.0,
            "location_raw": 1.0,
            "location_precise": 0.74,
            "location_boundary": 0.58,
            "location_structure": 0.0,
            "operation": 1.0,
        },
    )

    result = selector.build(request_unit, [changed_hit], request_id="RU-14")

    assert [item.evidence_unit.evidence_id for item in result.relevant_evidence] == ["BLK-69"]
