from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from model_compliance_checking.to_retrival.rag.pairwise_verifier import PairwiseEvidenceVerifier, PairwiseEvidenceVerifierConfig
from model_compliance_checking.to_retrival.rag.request_utils import request_unit_from_payload
from model_compliance_checking.to_retrival.schemas import EvidenceRetrievalHit, EvidenceUnit


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.choices = [type("Choice", (), {"message": type("Msg", (), {"content": json.dumps(payload, ensure_ascii=False)})()})()]


class _FakeChatCompletions:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def create(self, **_: object) -> _FakeResponse:
        self.calls += 1
        return _FakeResponse(self.payload)


class _FakeClient:
    def __init__(self, payload: dict) -> None:
        self.chat = type("Chat", (), {"completions": _FakeChatCompletions(payload)})()


def _workspace_cache_dir() -> Path:
    path = Path("tests/request_extract_llm/.tmp_pairwise_cache") / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path


def _hit(evidence_id: str, old_text: str, new_text: str) -> EvidenceRetrievalHit:
    return EvidenceRetrievalHit(
        evidence_unit=EvidenceUnit(
            evidence_id=evidence_id,
            alignment_type="block",
            modality_type="text",
            edit_type="rewrite",
            score=0.9,
            old_id=f"{evidence_id.lower()}_old",
            new_id=f"{evidence_id.lower()}_new",
            old_text=old_text,
            new_text=new_text,
            old_path=["Results", "3.2", f"{evidence_id.lower()}_old"],
            new_path=["Results", "3.2", f"{evidence_id.lower()}_new"],
        ),
        score=0.91,
        channel="test",
        covered_slots=["target", "location", "operation"],
        slot_scores={"target": 1.0, "location": 1.0, "operation": 1.0},
        channel_scores={"test": 0.91},
        notes=[],
    )


def test_pairwise_verifier_reuses_single_pair_cache_across_batch_shapes():
    cache_dir = _workspace_cache_dir()
    verifier = PairwiseEvidenceVerifier(
        PairwiseEvidenceVerifierConfig(
            qwen_cache_path=str(cache_dir / "pairwise.json"),
            qwen_cache_save_interval=64,
        )
    )
    verifier._client = _FakeClient(
        {
            "decisions": [
                {
                    "evidence_id": "EV-1",
                    "relation": "direct_positive",
                    "score": 0.95,
                    "covered_slots": ["target", "location", "operation"],
                    "target_match": True,
                    "aspect_match": False,
                    "location_match": True,
                    "operation_match": True,
                    "observed_change": True,
                    "evidence_role": "direct",
                    "reason": "matched",
                },
                {
                    "evidence_id": "EV-2",
                    "relation": "partial_positive",
                    "score": 0.8,
                    "covered_slots": ["target", "location"],
                    "target_match": True,
                    "aspect_match": False,
                    "location_match": True,
                    "operation_match": False,
                    "observed_change": True,
                    "evidence_role": "child_detail",
                    "reason": "partial",
                },
            ]
        }
    )
    request_unit = request_unit_from_payload(
        {
            "request_text": "Rewrite the opening sentence in section 3.2.",
            "target": {"text_source": "opening sentence", "target_explicit": "opening sentence", "aspect_text": "rewrite"},
            "action": {"text_source": "rewrite", "suggestion_text": "rewrite it", "operations": ["rewrite"]},
            "location": {"text_source": "section 3.2", "location_explicit": ["section 3.2"], "location_resolved": ["3.2 opening"]},
            "reasons": None,
        }
    )
    hit_a = _hit("EV-1", "old sentence", "new sentence")
    hit_b = _hit("EV-2", "old support", "new support")

    try:
        first = verifier._qwen_decisions(request_unit, [hit_a, hit_b])
        second = verifier._qwen_decisions(request_unit, [hit_a])
        third = verifier._qwen_decisions(request_unit, [hit_b, hit_a])
        verifier.flush_cache()

        assert set(first) == {"EV-1", "EV-2"}
        assert set(second) == {"EV-1"}
        assert set(third) == {"EV-1", "EV-2"}
        assert verifier._client.chat.completions.calls == 1
        assert Path(verifier.config.qwen_cache_path).exists()
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
