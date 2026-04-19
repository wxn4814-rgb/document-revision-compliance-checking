from __future__ import annotations

from model_request_extract_llm.request_unit import (
    CoreRequestUnit,
    RequestAction,
    RequestLocation,
    RequestTarget,
)
from model_compliance_checking.to_retrival.verification_plan import (
    VerificationPlanBuilder,
    core_request_unit_from_payload,
    verification_plans_to_payload,
)


def test_verification_plan_builds_target_aspect_and_edit_constraints():
    unit = CoreRequestUnit(
        request_text="请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
        target=RequestTarget(
            text_source="图3的图注",
            target_explicit="图3",
            aspect_text="图注",
        ),
        action=RequestAction(
            text_source="请澄清",
            suggestion_text="请澄清图3的图注",
            operations=["rewrite", "add"],
        ),
        location=RequestLocation(
            text_source="图3",
            location_explicit=["图3"],
            location_resolved=["图3"],
        ),
        reasons=["目前读者很难看出三条曲线分别对应什么含义"],
    )

    plan = VerificationPlanBuilder().build(unit, plan_id="VP-FIG")

    assert plan.plan_id == "VP-FIG"
    assert plan.target_label == "图3"
    assert plan.aspect_text == "图注"
    assert plan.evidence_requirement.candidate_edit_ops == [
        "rewrite",
        "modified",
        "rename",
        "renamed",
        "split",
        "merge",
        "add",
    ]
    assert plan.evidence_requirement.preferred_alignment_levels == ["multimodal", "block", "span"]
    assert plan.evidence_requirement.candidate_modalities == ["image", "text"]
    assert any(query.query_id == "target_aspect" and "图3 图注" in query.query_text for query in plan.retrieval_queries)
    assert any(criterion.criterion_id == "location_anchor" and criterion.required for criterion in plan.verification_criteria)


def test_verification_plan_soft_location_is_not_a_hard_constraint():
    unit = CoreRequestUnit(
        request_text="消融实验部分目前看不到对模块 B 的单独分析，这会削弱对整体设计合理性的支撑。",
        target=RequestTarget(
            text_source="对模块 B 的单独分析",
            target_explicit="模块 B",
            aspect_text="单独分析",
        ),
        action=RequestAction(
            text_source="看不到",
            operations=["add", "rewrite"],
        ),
        location=RequestLocation(
            text_source="消融实验部分",
            location_resolved=["消融实验部分"],
        ),
        reasons=["这会削弱对整体设计合理性的支撑"],
    )

    plan = VerificationPlanBuilder().build(unit)
    location_criteria = [c for c in plan.verification_criteria if c.criterion_id == "location_anchor"]

    assert location_criteria
    assert location_criteria[0].required is False
    assert location_criteria[0].expected_terms == ["消融实验部分"]
    assert any(query.query_id == "reason" for query in plan.retrieval_queries)


def test_verification_plan_round_trips_request_unit_payload():
    payload = {
        "request_text": "建议增加一节“错误分析”，列举2-3个案例。",
        "target": {
            "text_source": "2-3个案例",
            "target_explicit": None,
            "target_resolved": "典型错误案例",
            "aspect_text": "案例列举",
        },
        "action": {
            "text_source": "列举2-3个案例",
            "suggestion_text": "列举2-3个案例",
            "operations": ["add"],
        },
        "location": {
            "text_source": "一节“错误分析”",
            "location_explicit": None,
            "location_resolved": ["错误分析小节"],
        },
        "reasons": ["只报告了性能数字，没有分析典型错误"],
    }

    unit = core_request_unit_from_payload(payload)
    plan = VerificationPlanBuilder().build(unit)
    out = verification_plans_to_payload([plan])

    assert out["verification_plans"][0]["target_label"] == "典型错误案例"
    assert out["verification_plans"][0]["aspect_text"] == "案例列举"
    assert out["verification_plans"][0]["evidence_requirement"]["candidate_edit_ops"] == ["add"]
    assert out["verification_plans"][0]["retrieval_queries"]
