from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .dense_retriever import DenseEvidenceRetriever, DenseEvidenceRetrieverConfig, EmbeddingModel
from .fusion import ReciprocalRankFusion, ReciprocalRankFusionConfig
from ..index import EvidenceIndex
from .proof_set_builder import EvidenceProofSetBuilder, EvidenceProofSetBuilderConfig
from .request_utils import as_request_unit
from ..schemas import EvidenceProofSet
from .sparse_retriever import SparseEvidenceRetriever, SparseEvidenceRetrieverConfig
from .structure_retriever import StructureEvidenceRetriever, StructureEvidenceRetrieverConfig


@dataclass
class HybridEvidenceRagRetrieverConfig:
    sparse: SparseEvidenceRetrieverConfig | None = None
    dense: DenseEvidenceRetrieverConfig | None = None
    structure: StructureEvidenceRetrieverConfig | None = None
    fusion: ReciprocalRankFusionConfig | None = None
    proof_set: EvidenceProofSetBuilderConfig | None = None


class HybridEvidenceRagRetriever:
    """
    Hybrid RAG retriever for RequestUnit-conditioned EvidenceUnit retrieval.

    It separates evidence preparation into sparse recall, dense recall, structure recall,
    RRF fusion, and minimal proof-set selection. It does not perform compliance judgement.
    """

    def __init__(
        self,
        config: HybridEvidenceRagRetrieverConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.config = config or HybridEvidenceRagRetrieverConfig()
        self.sparse = SparseEvidenceRetriever(self.config.sparse)
        self.dense = DenseEvidenceRetriever(embedding_model=embedding_model, config=self.config.dense)
        self.structure = StructureEvidenceRetriever(self.config.structure)
        self.fusion = ReciprocalRankFusion(self.config.fusion)
        self.proof_set_builder = EvidenceProofSetBuilder(self.config.proof_set)

    def retrieve(self, request_unit: object, evidence_index: EvidenceIndex, limit: int = 8, request_id: str | None = None) -> EvidenceProofSet:
        unit = as_request_unit(request_unit)
        sparse_hits = self.sparse.retrieve(unit, evidence_index)
        dense_hits = self.dense.retrieve(unit, evidence_index)
        structure_hits = self.structure.retrieve(unit, evidence_index)
        fused_hits = self.fusion.fuse([sparse_hits, dense_hits, structure_hits])
        proof_set = self.proof_set_builder.build(unit, fused_hits, request_id=request_id, limit=limit)
        proof_set.notes.extend(
            [
                "rag_pipeline=sparse+dense+structure+rrf+proof_set",
                f"sparse_hits={len(sparse_hits)}",
                f"dense_hits={len(dense_hits)}",
                f"structure_hits={len(structure_hits)}",
                f"fused_hits={len(fused_hits)}",
            ]
        )
        return proof_set

    def retrieve_batch(self, request_units: Iterable[object], evidence_index: EvidenceIndex, limit: int = 8) -> list[EvidenceProofSet]:
        return [
            self.retrieve(unit, evidence_index, limit=limit, request_id=f"RU-{index}")
            for index, unit in enumerate(request_units, start=1)
        ]


class RevisionRagRetrievalSystem:
    """Facade: revision diff outputs -> EvidenceIndex -> hybrid RAG evidence proof sets."""

    def __init__(self, evidence_index: EvidenceIndex, retriever: HybridEvidenceRagRetriever | None = None) -> None:
        self.evidence_index = evidence_index
        self.retriever = retriever or HybridEvidenceRagRetriever()

    @classmethod
    def from_revision_bundle(cls, revision_bundle: object) -> "RevisionRagRetrievalSystem":
        return cls(EvidenceIndex.from_revision_bundle(revision_bundle))

    def retrieve(self, request_unit: object, limit: int = 8) -> EvidenceProofSet:
        return self.retriever.retrieve(request_unit, self.evidence_index, limit=limit)

    def retrieve_batch(self, request_units: Iterable[object], limit: int = 8) -> list[EvidenceProofSet]:
        return self.retriever.retrieve_batch(request_units, self.evidence_index, limit=limit)


EvidenceRagRetriever = HybridEvidenceRagRetriever
EvidenceRagRetrieverConfig = HybridEvidenceRagRetrieverConfig
