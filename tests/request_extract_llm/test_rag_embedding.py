from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from model_compliance_checking.to_retrival.rag import (
    DenseEvidenceRetriever,
    DenseEvidenceRetrieverConfig,
    JsonEmbeddingCache,
    QwenEmbeddingModel,
)
from model_compliance_checking.to_retrival.schemas import EvidenceProofCandidate, EvidenceProofSet, EvidenceUnit
from tests.request_extract_llm.test_real_qwen_docx_rag_pipeline import _request_evidence_units


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = type("EmbeddingItem", (), {"embedding": [3.0, 4.0]})()
        return type("EmbeddingResponse", (), {"data": [item]})()


class FakeEmbeddingClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


def _workspace_cache_dir() -> Path:
    path = Path("tests/request_extract_llm/.tmp_embedding_cache") / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_qwen_embedding_model_uses_local_json_cache():
    cache_dir = _workspace_cache_dir()
    client = FakeEmbeddingClient()
    cache = JsonEmbeddingCache(cache_dir / "qwen_embeddings.json")
    model = QwenEmbeddingModel(client=client, cache=cache)

    try:
        first = model.embed("请补充文献支撑")
        second = model.embed("请补充文献支撑")

        assert first == second
        assert len(client.embeddings.calls) == 1
        assert cache.path.exists()
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_dense_retriever_can_build_qwen_backend_with_fallback():
    cache_dir = _workspace_cache_dir()
    config = DenseEvidenceRetrieverConfig(
        embedding_backend="qwen",
        qwen_cache_path=str(cache_dir / "qwen_embeddings.json"),
        fallback_to_hashing=True,
    )

    try:
        retriever = DenseEvidenceRetriever(config=config)

        assert retriever.embedding_model is not None
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_dense_retriever_config_defaults_to_required_qwen_backend(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("RAG_QWEN_FALLBACK_TO_HASHING", "1")
    config = DenseEvidenceRetrieverConfig()

    assert config.embedding_backend == "qwen"
    assert config.fallback_to_hashing is False


def test_request_evidence_units_groups_candidates_by_request():
    evidence_a = EvidenceUnit("EV-A", "span", "text", "add", new_text="补充文献")
    evidence_b = EvidenceUnit("EV-B", "block", "text", "rewrite", new_text="改写定义")
    proof_sets = [
        EvidenceProofSet(
            request_id="RU-1",
            request_text="请补充文献支撑",
            candidates=[EvidenceProofCandidate(evidence_unit=evidence_a, score=0.8, covered_slots=["target"])],
        ),
        EvidenceProofSet(
            request_id="RU-2",
            request_text="请改写定义",
            candidates=[EvidenceProofCandidate(evidence_unit=evidence_b, score=0.7, covered_slots=["aspect"])],
        ),
    ]

    grouped = _request_evidence_units(proof_sets)

    assert len(grouped) == 2
    assert grouped[0]["request_id"] == "RU-1"
    assert grouped[0]["evidence_units"][0]["evidence_id"] == "EV-A"
    assert grouped[1]["request_id"] == "RU-2"
    assert grouped[1]["evidence_units"][0]["evidence_id"] == "EV-B"
