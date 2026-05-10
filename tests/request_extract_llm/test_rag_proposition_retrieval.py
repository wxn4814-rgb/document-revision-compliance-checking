from __future__ import annotations

from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.rag.evidence_candidate_retriever import (
    EvidenceCandidateRetriever,
    EvidenceCandidateRetrieverConfig,
)
from model_compliance_checking.to_retrival.rag.evidence_vectorizer import EvidenceUnitVectorizer
from model_compliance_checking.to_retrival.rag.multi_view_query import build_multi_view_query
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_compliance_checking.to_retrival.schemas import EvidenceUnit


def test_evidence_vectorizer_adds_grounded_proposition_views() -> None:
    unit = EvidenceUnit(
        evidence_id="BLK-DRAFT",
        alignment_type="block",
        modality_type="text",
        edit_type="match",
        old_text="TODO placeholder: test whether this draft paragraph is detected.",
        new_text="TODO placeholder: test whether this draft paragraph is detected.",
        old_path=["1 Introduction", "blk_1"],
        new_path=["1 Introduction", "blk_1"],
    )

    views = {view.name: view.text for view in EvidenceUnitVectorizer().vectorize(unit).views}

    assert "proposition" in views
    assert "evidence_state" in views
    assert "evidence_signal" in views
    assert "TODO" in views["evidence_signal"]
    assert "placeholder" in views["evidence_signal"]
    assert "TODO placeholder" in views["proposition"]


def test_proposition_views_can_be_disabled_to_preserve_legacy_vectorization() -> None:
    unit = EvidenceUnit(
        evidence_id="BLK-LEGACY",
        alignment_type="block",
        modality_type="text",
        edit_type="rewrite",
        old_text="Old text.",
        new_text="New text.",
    )

    views = {
        view.name
        for view in EvidenceUnitVectorizer().vectorize(unit, include_proposition_views=False).views
    }

    assert "content" in views
    assert "diff" in views
    assert "proposition" not in views
    assert "evidence_signal" not in views


def test_multi_view_query_adds_evidence_need_views_and_can_disable_them() -> None:
    request_unit = request_unit_from_payload(
        {
            "request_text": "\u8bba\u6587\u4ecd\u5b58\u5728\u660e\u663e\u8349\u7a3f\u75d5\u8ff9",
            "target": {"aspect_text": "\u8349\u7a3f\u75d5\u8ff9"},
            "action": {"operations": ["rewrite"]},
        }
    )

    enabled = {view.name for view in build_multi_view_query(request_unit, []).views}
    disabled = {
        view.name
        for view in build_multi_view_query(
            request_unit,
            [],
            include_evidence_need_views=False,
        ).views
    }

    assert {"evidence_need", "satisfied_evidence_need", "unsatisfied_state_need"} <= enabled
    assert "evidence_need" not in disabled
    assert "request_text" in disabled


def test_anchor_profile_switches_weak_ru_to_broad_semantic_mode() -> None:
    request_unit = request_unit_from_payload(
        {
            "request_text": "\u8bba\u6587\u4ecd\u5b58\u5728\u660e\u663e\u8349\u7a3f\u75d5\u8ff9",
            "target": {"target_explicit": "\u8bba\u6587\u5168\u6587"},
            "action": {"operations": ["rewrite"]},
        }
    )

    query = build_multi_view_query(request_unit, [])

    assert query.anchor_profile.retrieval_mode == "broad_semantic"
    assert query.anchor_profile.target_strength == "weak"
    assert query.anchor_profile.location_strength == "weak"
    assert query.anchor_profile.target_explicit is False
    assert query.anchor_profile.location_explicit is False


def test_anchor_profile_keeps_precise_location_anchored() -> None:
    request_unit = request_unit_from_payload(
        {
            "request_text": "Revise Section 2.1 paragraph about Figure 1.",
            "target": {"target_explicit": "Figure 1"},
            "location": {"location_explicit": ["Section 2.1"]},
            "action": {"operations": ["rewrite"]},
        }
    )

    query = build_multi_view_query(request_unit, [])

    assert query.anchor_profile.retrieval_mode == "anchored"
    assert query.anchor_profile.location_strength == "strong"
    assert query.anchor_profile.location_explicit is True


def test_proposition_retrieval_recalls_generic_draft_signal_without_location_anchor() -> None:
    evidence_index = EvidenceIndex(
        [
            EvidenceUnit(
                evidence_id="BLK-DRAFT",
                alignment_type="block",
                modality_type="text",
                edit_type="match",
                score=1.0,
                old_text="TODO placeholder: test/debug paragraph remains in the manuscript.",
                new_text="TODO placeholder: test/debug paragraph remains in the manuscript.",
                old_path=["1 Introduction", "blk_1"],
                new_path=["1 Introduction", "blk_1"],
            ),
            EvidenceUnit(
                evidence_id="BLK-METHOD",
                alignment_type="block",
                modality_type="text",
                edit_type="rewrite",
                score=1.0,
                old_text="The method paragraph was too short.",
                new_text="The calibration configuration is now described in more detail.",
                old_path=["2 Method", "blk_2"],
                new_path=["2 Method", "blk_2"],
            ),
        ]
    )
    request_unit = request_unit_from_payload(
        {
            "request_text": "\u8bba\u6587\u4ecd\u5b58\u5728\u660e\u663e\u8349\u7a3f\u75d5\u8ff9",
            "target": {"aspect_text": "\u8349\u7a3f\u75d5\u8ff9"},
            "action": {"operations": ["rewrite"]},
        }
    )

    result = EvidenceCandidateRetriever(
        EvidenceCandidateRetrieverConfig(
            top_k_per_query_view=8,
            lexical_top_k_full_request=0,
            lexical_top_k_per_slot=0,
            max_internal_hits=8,
            max_compressed_hits=3,
        ),
        embedding_model=None,
    ).retrieve(request_unit, evidence_index)

    compressed_ids = [hit.evidence_unit.evidence_id for hit in result.compressed_hits]
    assert "BLK-DRAFT" in compressed_ids
    draft_hit = next(hit for hit in result.internal_hits if hit.evidence_unit.evidence_id == "BLK-DRAFT")
    assert "query_view=evidence_need" in draft_hit.notes
    assert any(
        note in {"evidence_view=evidence_signal", "evidence_view=proposition", "evidence_view=joint"}
        for note in draft_hit.notes
    )


def test_candidate_retriever_legacy_switch_removes_proposition_query_views() -> None:
    evidence_index = EvidenceIndex(
        [
            EvidenceUnit(
                evidence_id="BLK-1",
                alignment_type="block",
                modality_type="text",
                edit_type="match",
                old_text="Text.",
                new_text="Text.",
            )
        ]
    )
    request_unit = request_unit_from_payload({"request_text": "Need text evidence."})

    result = EvidenceCandidateRetriever(
        EvidenceCandidateRetrieverConfig(enable_proposition_retrieval=False),
        embedding_model=None,
    ).retrieve(request_unit, evidence_index)

    assert "evidence_need" not in {view.name for view in result.query.views}
    assert all("evidence_view=evidence_signal" not in hit.notes for hit in result.internal_hits)


def test_weak_anchor_mode_broadens_compressed_candidate_budget() -> None:
    evidence_index = EvidenceIndex(
        [
            EvidenceUnit(
                evidence_id=f"BLK-{index}",
                alignment_type="block",
                modality_type="text",
                edit_type="match",
                old_text=f"remaining issue candidate {index}",
                new_text=f"remaining issue candidate {index}",
            )
            for index in range(1, 8)
        ]
    )
    request_unit = request_unit_from_payload(
        {
            "request_text": "\u8bba\u6587\u4ecd\u5b58\u5728\u660e\u663e\u8349\u7a3f\u75d5\u8ff9",
            "target": {"target_explicit": "\u8bba\u6587\u5168\u6587"},
            "action": {"operations": ["rewrite"]},
        }
    )

    legacy = EvidenceCandidateRetriever(
        EvidenceCandidateRetrieverConfig(
            enable_anchor_adaptive_recall=False,
            max_internal_hits=4,
            max_compressed_hits=2,
        ),
        embedding_model=None,
    ).retrieve(request_unit, evidence_index)
    adaptive = EvidenceCandidateRetriever(
        EvidenceCandidateRetrieverConfig(
            max_internal_hits=4,
            max_compressed_hits=2,
        ),
        embedding_model=None,
    ).retrieve(request_unit, evidence_index)

    assert legacy.query.anchor_profile.retrieval_mode == "broad_semantic"
    assert len(legacy.compressed_hits) == 2
    assert len(adaptive.compressed_hits) == 4
    assert any("adaptive_max_compressed_hits=4" in hit.notes for hit in adaptive.compressed_hits)
