from __future__ import annotations

from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.rag import (
    HybridEvidenceRagRetriever,
    HybridEvidenceRagRetrieverConfig,
    LayeredEvidenceRetriever,
    LayeredEvidenceRetrieverConfig,
    LayeredRetrievalResult,
)
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_compliance_checking.to_retrival.schemas import EvidenceRetrievalHit, EvidenceUnit, RelevantEvidenceSet


def _unit(
    evidence_id: str,
    *,
    edit_type: str,
    old_text: str,
    new_text: str,
    old_path: list[str],
    new_path: list[str],
    alignment_type: str = "block",
    score: float = 0.9,
) -> EvidenceUnit:
    return EvidenceUnit(
        evidence_id=evidence_id,
        alignment_type=alignment_type,
        modality_type="text",
        edit_type=edit_type,
        score=score,
        old_id=evidence_id.lower(),
        new_id=evidence_id.lower(),
        old_text=old_text,
        new_text=new_text,
        old_path=old_path,
        new_path=new_path,
    )


def _hit(
    evidence_id: str,
    *,
    score: float,
    covered_slots: list[str],
    slot_scores: dict[str, float],
) -> EvidenceRetrievalHit:
    return EvidenceRetrievalHit(
        evidence_unit=_unit(
            evidence_id,
            edit_type="rewrite",
            old_text=f"{evidence_id} old text",
            new_text=f"{evidence_id} new text",
            old_path=["Results", "3.2", evidence_id.lower()],
            new_path=["Results", "3.2", evidence_id.lower()],
            score=score,
        ),
        score=score,
        channel="test",
        covered_slots=covered_slots,
        slot_scores=slot_scores,
        channel_scores={"test": score},
        notes=[],
    )


def test_layered_retriever_prefers_explicit_scope_before_global_fallback():
    request_unit = request_unit_from_payload(
        {
            "request_text": "Rewrite the opening sentence in section 3.2 so the bias decomposition motivation is explicit.",
            "target": {
                "text_source": "bias decomposition motivation",
                "target_explicit": "bias decomposition",
                "target_resolved": None,
                "aspect_text": "motivation",
            },
            "action": {
                "text_source": "rewrite",
                "suggestion_text": "make the motivation explicit",
                "operations": ["rewrite"],
            },
            "location": {
                "text_source": "section 3.2 opening sentence",
                "location_explicit": ["section 3.2"],
                "location_resolved": ["3.2 opening sentence"],
            },
            "reasons": None,
        }
    )
    evidence_units = [
        _unit(
            f"IN-{index}",
            edit_type="rewrite",
            old_text="Bias decomposition is used here.",
            new_text="Bias decomposition is used here because it separates estimation bias from variance.",
            old_path=["Results", "3.2 Bias Decomposition", f"blk_{index:02d}"],
            new_path=["Results", "3.2 Bias Decomposition", f"blk_{index:02d}"],
            score=0.92 - index * 0.01,
        )
        for index in range(1, 5)
    ] + [
        _unit(
            f"OUT-{index}",
            edit_type="rewrite",
            old_text="Bias decomposition is used here.",
            new_text="Bias decomposition is used here because it separates estimation bias from variance.",
            old_path=["Appendix", "8.1 Extra Analysis", f"blk_{index + 20:02d}"],
            new_path=["Appendix", "8.1 Extra Analysis", f"blk_{index + 20:02d}"],
            score=0.88 - index * 0.01,
        )
        for index in range(1, 5)
    ]

    retriever = LayeredEvidenceRetriever(
        LayeredEvidenceRetrieverConfig(
            use_embedding_semantic=False,
            min_primary_ranked_hits=2,
            max_scope_hits=6,
            max_lexical_hits=6,
            max_semantic_hits=4,
            max_candidates=6,
        )
    )

    result = retriever.retrieve(request_unit, EvidenceIndex(evidence_units))
    selected_ids = {
        hit.evidence_unit.evidence_id
        for hit in [*result.scope_hits, *result.lexical_hits, *result.semantic_hits, *result.ranked_hits]
    }

    assert selected_ids
    assert all(evidence_id.startswith("IN-") for evidence_id in selected_ids)
    assert len(result.scope_hits) <= 6
    assert len(result.lexical_hits) <= 6
    assert len(result.semantic_hits) <= 4
    assert len(result.ranked_hits) <= 6


def test_layered_retriever_does_not_let_resolved_phrase_override_explicit_scope():
    request_unit = request_unit_from_payload(
        {
            "request_text": "Rewrite the opening sentence in section 3.2 so the bias decomposition motivation is explicit.",
            "target": {
                "text_source": "bias decomposition motivation",
                "target_explicit": "bias decomposition",
                "target_resolved": None,
                "aspect_text": "motivation",
            },
            "action": {
                "text_source": "rewrite",
                "suggestion_text": "make the motivation explicit",
                "operations": ["rewrite"],
            },
            "location": {
                "text_source": "section 3.2 opening sentence",
                "location_explicit": ["section 3.2"],
                "location_resolved": ["opening sentence"],
            },
            "reasons": None,
        }
    )
    evidence_units = [
        _unit(
            "IN-OPEN",
            edit_type="rewrite",
            old_text="Bias decomposition is used here.",
            new_text="Bias decomposition is used here because it separates estimation bias from variance.",
            old_path=["Results", "3.2 Bias Decomposition", "blk_01"],
            new_path=["Results", "3.2 Bias Decomposition", "blk_01"],
            score=0.92,
        ),
        _unit(
            "OUT-OPEN",
            edit_type="rewrite",
            old_text="Bias decomposition is used here.",
            new_text="The opening sentence about bias decomposition is now explicit.",
            old_path=["Discussion", "5.1 Limitations", "blk_01"],
            new_path=["Discussion", "5.1 Limitations", "blk_01"],
            score=0.91,
        ),
    ]

    retriever = LayeredEvidenceRetriever(
        LayeredEvidenceRetrieverConfig(
            use_embedding_semantic=False,
            min_primary_ranked_hits=1,
            max_scope_hits=4,
            max_lexical_hits=4,
            max_semantic_hits=2,
            max_candidates=4,
        )
    )

    result = retriever.retrieve(request_unit, EvidenceIndex(evidence_units))
    selected_ids = {
        hit.evidence_unit.evidence_id
        for hit in [*result.scope_hits, *result.lexical_hits, *result.semantic_hits, *result.ranked_hits]
    }

    assert "IN-OPEN" in selected_ids
    assert "OUT-OPEN" not in selected_ids


def test_layered_retriever_backfills_match_evidence_for_delete_requests():
    request_unit = request_unit_from_payload(
        {
            "request_text": "Delete the placeholder wording from the section 2.1 title.",
            "target": {
                "text_source": "placeholder wording",
                "target_explicit": "placeholder wording",
                "target_resolved": None,
                "aspect_text": "section title wording",
            },
            "action": {
                "text_source": "delete",
                "suggestion_text": "remove the placeholder wording",
                "operations": ["delete"],
            },
            "location": {
                "text_source": "section 2.1 title",
                "location_explicit": ["section 2.1"],
                "location_resolved": ["section 2.1 title"],
            },
            "reasons": None,
        }
    )
    evidence_units = [
        _unit(
            "MATCH-1",
            edit_type="match",
            old_text="2.1 Placeholder wording",
            new_text="2.1 Placeholder wording",
            old_path=["Results", "2.1 Placeholder wording"],
            new_path=["Results", "2.1 Placeholder wording"],
            alignment_type="section",
            score=0.93,
        ),
        _unit(
            "CHG-1",
            edit_type="rewrite",
            old_text="This paragraph explains the dataset split.",
            new_text="This paragraph explains the updated dataset split.",
            old_path=["Results", "2.3 Dataset", "blk_07"],
            new_path=["Results", "2.3 Dataset", "blk_07"],
            score=0.84,
        ),
    ]

    retriever = LayeredEvidenceRetriever(
        LayeredEvidenceRetrieverConfig(
            use_embedding_semantic=False,
            max_match_backfill_hits=2,
            max_candidates=4,
        )
    )

    result = retriever.retrieve(request_unit, EvidenceIndex(evidence_units))
    ranked_by_id = {hit.evidence_unit.evidence_id: hit for hit in result.ranked_hits}

    assert "MATCH-1" in ranked_by_id
    assert "match_backfill_candidate" in ranked_by_id["MATCH-1"].notes


class _DummyEmbeddingModel:
    def embed(self, text: str) -> list[float]:
        return [1.0, float(len(text) or 1.0)]


class _FakeLayered:
    def __init__(self, result: LayeredRetrievalResult) -> None:
        self.result = result

    def retrieve(self, request_unit: object, evidence_index: EvidenceIndex) -> LayeredRetrievalResult:
        return self.result


class _CaptureLinkVerifier:
    def __init__(self) -> None:
        self.last_ids: list[str] = []

    def verify_hits(self, request_unit: object, hits: list[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        self.last_ids = [hit.evidence_unit.evidence_id for hit in hits]
        return list(hits)


class _PassThroughPairwiseVerifier:
    def verify_hits(self, request_unit: object, hits: list[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
        return list(hits)


class _CaptureSelector:
    def __init__(self) -> None:
        self.last_ids: list[str] = []

    def build(
        self,
        request_unit: object,
        hits: list[EvidenceRetrievalHit],
        request_id: str | None = None,
        limit: int | None = None,
    ) -> RelevantEvidenceSet:
        self.last_ids = [hit.evidence_unit.evidence_id for hit in hits]
        return RelevantEvidenceSet(
            request_id=request_id or "RU-1",
            request_text=getattr(request_unit, "request_text", "request"),
            relevant_evidence=[],
        )


def test_hybrid_retriever_uses_budgeted_multi_route_union_before_link_verifier():
    layered_result = LayeredRetrievalResult(
        scope_hits=[
            _hit("S1", score=0.95, covered_slots=["location", "operation"], slot_scores={"location": 1.0, "operation": 1.0}),
            _hit("S2", score=0.94, covered_slots=["location", "operation"], slot_scores={"location": 0.96, "operation": 1.0}),
            _hit("S3", score=0.93, covered_slots=["location"], slot_scores={"location": 0.92, "operation": 0.0}),
        ],
        lexical_hits=[
            _hit("L1", score=0.92, covered_slots=["target", "location"], slot_scores={"target": 1.0, "location": 0.9}),
            _hit("L2", score=0.91, covered_slots=["target", "operation"], slot_scores={"target": 0.96, "operation": 0.9}),
            _hit("L3", score=0.90, covered_slots=["target", "aspect"], slot_scores={"target": 0.95, "aspect": 0.9}),
        ],
        semantic_hits=[
            _hit("M1", score=0.89, covered_slots=["target", "aspect"], slot_scores={"target": 0.84, "aspect": 0.83, "semantic_recall": 0.91}),
            _hit("M2", score=0.88, covered_slots=["target", "operation"], slot_scores={"target": 0.82, "operation": 0.8, "semantic_recall": 0.9}),
        ],
        ranked_hits=[
            _hit("R1", score=0.87, covered_slots=["target", "location", "operation"], slot_scores={"target": 0.9, "location": 0.88, "operation": 0.86}),
            _hit("R2", score=0.86, covered_slots=["target", "aspect"], slot_scores={"target": 0.88, "aspect": 0.84}),
        ],
    )
    request_unit = request_unit_from_payload(
        {
            "request_text": "Rewrite the section 3.2 opening sentence.",
            "target": {"text_source": "opening sentence", "target_explicit": "opening sentence", "aspect_text": "rewrite"},
            "action": {"text_source": "rewrite", "suggestion_text": "rewrite it", "operations": ["rewrite"]},
            "location": {"text_source": "section 3.2", "location_explicit": ["section 3.2"], "location_resolved": ["3.2 opening"]},
            "reasons": None,
        }
    )
    retriever = HybridEvidenceRagRetriever(
        config=HybridEvidenceRagRetrieverConfig(
            max_scope_union_hits=2,
            max_lexical_union_hits=2,
            max_ranked_union_hits=1,
            max_semantic_union_hits=1,
            max_recall_union_candidates=5,
        ),
        embedding_model=_DummyEmbeddingModel(),
    )
    capture_link = _CaptureLinkVerifier()
    capture_selector = _CaptureSelector()
    retriever.layered = _FakeLayered(layered_result)
    retriever.link_verifier = capture_link
    retriever.pairwise_verifier = _PassThroughPairwiseVerifier()
    retriever.relevant_evidence_selector = capture_selector

    trace = retriever.retrieve_trace(request_unit, EvidenceIndex([]), request_id="RU-1")

    assert capture_link.last_ids == ["S1", "S2", "L1", "L2", "R1"]
    assert capture_selector.last_ids == ["S1", "S2", "L1", "L2", "R1"]
    assert [hit.evidence_unit.evidence_id for hit in trace.link_verified_hits] == ["S1", "S2", "L1", "L2", "R1"]
    assert [hit.evidence_unit.evidence_id for hit in trace.verified_hits] == ["S1", "S2", "L1", "L2", "R1"]
    assert trace.to_dict()["counts"]["link_verified_hits"] == 5
    assert set(trace.stage_timings) == {
        "layered_recall_seconds",
        "recall_union_seconds",
        "link_verify_seconds",
        "pairwise_verify_seconds",
        "relevant_select_seconds",
        "total_seconds",
    }
