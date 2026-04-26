from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from model_compliance_checking.to_retrival.rag import (
    JsonEmbeddingCache,
    QwenEmbeddingModel,
    RagEmbeddingConfig,
    build_embedding_model,
)
from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.schemas import EvidenceUnit, RelevantEvidenceCandidate, RelevantEvidenceSet
from tests.request_extract_llm.test_real_qwen_docx_rag_pipeline import _request_relevant_evidence_units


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
        first = model.embed("supplement references")
        second = model.embed("supplement references")
        cache.flush()

        assert first == second
        assert len(client.embeddings.calls) == 1
        assert cache.path.exists()
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_evidence_index_reuses_document_embedding_vectors():
    cache_dir = _workspace_cache_dir()
    client = FakeEmbeddingClient()
    cache = JsonEmbeddingCache(cache_dir / "qwen_embeddings.json")
    model = QwenEmbeddingModel(client=client, cache=cache)
    evidence = EvidenceUnit(
        "EV-1",
        "block",
        "text",
        "rewrite",
        old_text="old bias decomposition explanation",
        new_text="new bias decomposition explanation",
    )
    index = EvidenceIndex([evidence])

    try:
        index.ensure_document_embeddings(model, evidence_units=[evidence], fields=("new_text", "old_text"))
        index.ensure_document_embeddings(model, evidence_units=[evidence], fields=("new_text", "old_text"))
        cache.flush()

        assert len(client.embeddings.calls) == 1
        assert index.get_document_embedding(evidence, ("new_text", "old_text")) is not None
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_build_embedding_model_builds_qwen_backend():
    cache_dir = _workspace_cache_dir()
    config = RagEmbeddingConfig(
        backend="qwen",
        qwen_cache_path=str(cache_dir / "qwen_embeddings.json"),
    )

    try:
        model = build_embedding_model(config)

        assert isinstance(model, QwenEmbeddingModel)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_rag_embedding_config_defaults_to_required_qwen_backend():
    config = RagEmbeddingConfig()

    assert config.backend == "qwen"


def test_request_relevant_evidence_units_groups_candidates_by_request():
    evidence_a = EvidenceUnit("EV-A", "span", "text", "add", new_text="supplemented references")
    evidence_b = EvidenceUnit("EV-B", "block", "text", "rewrite", new_text="rewritten definition")
    relevant_sets = [
        RelevantEvidenceSet(
            request_id="RU-1",
            request_text="please supplement references",
            relevant_evidence=[RelevantEvidenceCandidate(evidence_unit=evidence_a, score=0.8, covered_slots=["target"])],
        ),
        RelevantEvidenceSet(
            request_id="RU-2",
            request_text="please rewrite definition",
            relevant_evidence=[RelevantEvidenceCandidate(evidence_unit=evidence_b, score=0.7, covered_slots=["aspect"])],
        ),
    ]

    grouped = _request_relevant_evidence_units(relevant_sets)

    assert len(grouped) == 2
    assert grouped[0]["request_id"] == "RU-1"
    assert grouped[0]["evidence_units"][0]["evidence_id"] == "EV-A"
    assert grouped[1]["request_id"] == "RU-2"
    assert grouped[1]["evidence_units"][0]["evidence_id"] == "EV-B"
