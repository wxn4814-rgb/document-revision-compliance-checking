from __future__ import annotations

from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.rag.evidence_set_optimizer import EvidenceSetOptimizer, EvidenceSetOptimizerConfig
from model_compliance_checking.to_retrival.rag.teacher_labeler import EuSelectionTeacherLabel
from model_compliance_checking.to_retrival.schemas import EvidenceBinding, EvidenceRetrievalHit, EvidenceUnit
from model_request_extract_llm.request_unit.models import CoreRequestUnit, RequestAction, RequestTarget


class _FakeSelector:
    def __init__(self):
        self.calls = []

    def label_request(self, request_id, request_unit, candidate_hits, **kwargs):
        self.calls.append(
            {
                "request_id": request_id,
                "candidate_count": len(candidate_hits),
                "kwargs": dict(kwargs),
            }
        )
        return EuSelectionTeacherLabel(
            request_id=request_id,
            selected_evidence_ids=("EU-1",),
            support_evidence_ids=("EU-1",),
            covered_slots=("target", "operation"),
            missing_ru_fields=(),
            sufficient=True,
            confidence=0.9,
            evidence_roles={"EU-1": "contradict"},
            evidence_bindings=(
                EvidenceBinding(
                    evidence_id="EU-1",
                    role="contradict",
                    covered_ru_fields=["target", "action"],
                    relation_to_ru="legacy selector attempted to assign a role",
                    selection_reason="relevant changed span",
                    sufficiency="strong",
                    confidence=0.9,
                ),
            ),
        )


def test_eu_selector_roles_are_not_promoted_to_retrieval_output() -> None:
    unit = EvidenceUnit(
        evidence_id="EU-1",
        alignment_type="span",
        modality_type="text",
        edit_type="delete",
        old_text="stale sentence",
        new_text="",
    )
    hit = EvidenceRetrievalHit(
        evidence_unit=unit,
        score=0.9,
        channel="test",
        covered_slots=["target", "operation"],
    )
    request_unit = CoreRequestUnit(
        request_text="delete stale sentence",
        target=RequestTarget(target_explicit="stale sentence"),
        action=RequestAction(operations=["delete"]),
    )

    result = EvidenceSetOptimizer(
        EvidenceSetOptimizerConfig(min_evidence_score=0.0),
        eu_selector_llm=_FakeSelector(),
    ).build(
        request_unit,
        [hit],
        EvidenceIndex([unit]),
        request_id="RU-1",
    )

    assert [candidate.evidence_unit.evidence_id for candidate in result.relevant_evidence] == ["EU-1"]
    assert result.support_evidence_ids == []
    assert result.contradict_evidence_ids == []
    assert result.evidence_bindings[0].role == ""
    assert "role" not in result.evidence_bindings[0].to_dict()


def test_weak_anchor_ru_uses_larger_llm_candidate_budget() -> None:
    units = [
        EvidenceUnit(
            evidence_id=f"EU-{index}",
            alignment_type="block",
            modality_type="text",
            edit_type="match",
            old_text=f"remaining issue candidate {index}",
            new_text=f"remaining issue candidate {index}",
        )
        for index in range(1, 10)
    ]
    hits = [
        EvidenceRetrievalHit(
            evidence_unit=unit,
            score=0.9 - index * 0.01,
            channel="test",
            covered_slots=[],
        )
        for index, unit in enumerate(units)
    ]
    request_unit = CoreRequestUnit(
        request_text="\u8bba\u6587\u4ecd\u5b58\u5728\u660e\u663e\u8349\u7a3f\u75d5\u8ff9",
        target=RequestTarget(target_explicit="\u8bba\u6587\u5168\u6587"),
        action=RequestAction(operations=["rewrite"]),
    )
    selector = _FakeSelector()

    EvidenceSetOptimizer(
        EvidenceSetOptimizerConfig(
            min_evidence_score=0.0,
            llm_max_candidates=4,
            weak_anchor_llm_max_candidates=8,
        ),
        eu_selector_llm=selector,
    ).build(
        request_unit,
        hits,
        EvidenceIndex(units),
        request_id="RU-WEAK",
    )

    assert selector.calls[-1]["candidate_count"] == 8
    assert selector.calls[-1]["kwargs"]["max_candidates"] == 8
