from __future__ import annotations

from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.rag import EvidenceCandidateRetriever, EvidenceCandidateRetrieverConfig
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_compliance_checking.to_retrival.schemas import EvidenceUnit


def test_exact_target_is_not_removed_by_ambiguous_location_scope() -> None:
    evidence_index = EvidenceIndex(
        [
            EvidenceUnit(
                evidence_id="SPN-73",
                alignment_type="span",
                modality_type="text",
                edit_type="match",
                score=0.98,
                old_text="由于真实产量结构与模型结构的失配程度高于完美校准情景，因此可推导期望下界：：",
                new_text="由于真实产量结构与模型结构的失配程度高于完美校准情景，因此可推导期望下界：",
                old_path=["研究问题与总体框架（待定）", "2.1机理模型校准与风险评估", "机制参考下界（MRLB）", "blk_20"],
                new_path=["研究问题与总体框架（待定）", "2.1机理模型校准与风险评估", "机制参考下界（MRLB）", "blk_23"],
            ),
            EvidenceUnit(
                evidence_id="BLK-20",
                alignment_type="block",
                modality_type="text",
                edit_type="match",
                score=0.95,
                old_text="由于真实产量结构与模型结构的失配程度高于完美校准情景，因此可推导期望下界：：",
                new_text="由于真实产量结构与模型结构的失配程度高于完美校准情景，因此可推导期望下界：",
                old_path=["研究问题与总体框架（待定）", "2.1机理模型校准与风险评估", "机制参考下界（MRLB）", "29"],
                new_path=["研究问题与总体框架（待定）", "2.1机理模型校准与风险评估", "机制参考下界（MRLB）", "32"],
            ),
            EvidenceUnit(
                evidence_id="BLK-65",
                alignment_type="block",
                modality_type="text",
                edit_type="rewrite",
                score=0.90,
                old_text="这与理论推导一致，从而确认可将MRLB作为首次校准误差的统计期望下界。",
                new_text="这与理论推导一致，因此，可将MRLB作为首次校准误差的统计期望下界。",
                old_path=["Results & Discussion", "3.2 零误差检验与机制参考下界（MRLB）验证结果", "101"],
                new_path=["Results & Discussion", "3.2 零误差检验与机制参考下界（MRLB）验证结果", "92"],
            ),
        ]
    )
    request_unit = request_unit_from_payload(
        {
            "request_text": "MRLB 推导段落中，“可推导期望下界：：”存在重复冒号，应删除多余标点",
            "target": {
                "text_source": "“可推导期望下界：：”",
                "target_explicit": "可推导期望下界：：",
                "aspect_text": "标点",
            },
            "action": {
                "text_source": "应删除多余标点",
                "suggestion_text": "应删除多余标点",
                "operations": ["delete", "rewrite"],
            },
            "location": {
                "text_source": "MRLB 推导段落",
                "location_resolved": ["MRLB推导段落"],
            },
            "reasons": ["存在重复冒号"],
        }
    )

    result = EvidenceCandidateRetriever(
        EvidenceCandidateRetrieverConfig(max_internal_hits=12, max_compressed_hits=6),
        embedding_model=None,
    ).retrieve(request_unit, evidence_index)

    compressed_ids = [hit.evidence_unit.evidence_id for hit in result.compressed_hits]
    assert "SPN-73" in compressed_ids
    assert "BLK-20" in compressed_ids
    assert compressed_ids.index("SPN-73") < compressed_ids.index("BLK-65")

    span_hit = next(hit for hit in result.internal_hits if hit.evidence_unit.evidence_id == "SPN-73")
    assert span_hit.slot_scores["target"] == 1.0
    assert span_hit.slot_scores["operation"] >= 0.78
    assert "exact_target_protected" in span_hit.notes


def test_single_character_delete_target_is_exact_protected_under_precise_location() -> None:
    evidence_index = EvidenceIndex(
        [
            EvidenceUnit(
                evidence_id="BLK-WRONG",
                alignment_type="block",
                modality_type="text",
                edit_type="match",
                score=1.0,
                old_text="The unrelated template paragraph remains unchanged.",
                new_text="The unrelated template paragraph remains unchanged.",
                old_path=["1. Introduction", "10", "3"],
                new_path=["1. Introduction", "10", "3"],
            ),
            EvidenceUnit(
                evidence_id="BLK-Z",
                alignment_type="block",
                modality_type="text",
                edit_type="match",
                score=0.99,
                old_text="系统性误差导致纠偏措施有效性受限。z",
                new_text="系统性误差导致纠偏措施有效性受限。",
                old_path=["1. Introduction", "6", "2"],
                new_path=["1. Introduction", "6", "2"],
            ),
            EvidenceUnit(
                evidence_id="SPN-Z",
                alignment_type="span",
                modality_type="text",
                edit_type="delete",
                score=1.0,
                old_text="z",
                new_text="",
                old_path=["1. Introduction", "7", "blk_3"],
                new_path=["1. Introduction", "blk_3"],
            ),
        ]
    )
    request_unit = request_unit_from_payload(
        {
            "request_text": "删除 Introduction 第二段末尾误输入字符 z，保持正文表述正式、干净。",
            "target": {
                "text_source": "误输入字符 z",
                "target_explicit": "z",
                "aspect_text": "拼写错误",
            },
            "action": {
                "text_source": "删除",
                "suggestion_text": "删除 Introduction 第二段末尾误输入字符 z",
                "operations": ["delete", "rewrite"],
            },
            "location": {
                "text_source": "Introduction 第二段末尾",
                "location_explicit": ["Introduction"],
                "location_resolved": ["Introduction第二段末尾"],
            },
        }
    )

    result = EvidenceCandidateRetriever(
        EvidenceCandidateRetrieverConfig(max_internal_hits=12, max_compressed_hits=6),
        embedding_model=None,
    ).retrieve(request_unit, evidence_index)

    compressed_ids = [hit.evidence_unit.evidence_id for hit in result.compressed_hits]
    assert "SPN-Z" in compressed_ids
    assert compressed_ids.index("SPN-Z") < compressed_ids.index("BLK-WRONG")

    span_hit = next(hit for hit in result.internal_hits if hit.evidence_unit.evidence_id == "SPN-Z")
    assert span_hit.slot_scores["target"] == 1.0
    assert span_hit.slot_scores["operation"] == 1.0
    assert "exact_target_protected" in span_hit.notes
