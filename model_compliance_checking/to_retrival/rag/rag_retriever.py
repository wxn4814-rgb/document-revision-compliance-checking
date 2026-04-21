from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .dense_retriever import DenseEvidenceRetriever, DenseEvidenceRetrieverConfig, EmbeddingModel
from .fusion import ReciprocalRankFusion, ReciprocalRankFusionConfig
from .layered_retriever import LayeredEvidenceRetriever, LayeredEvidenceRetrieverConfig
from .link_verifier import EvidenceLinkVerifier, EvidenceLinkVerifierConfig
from ..index import EvidenceIndex
from .proof_set_builder import EvidenceProofSetBuilder, EvidenceProofSetBuilderConfig
from .request_utils import as_request_unit
from ..schemas import EvidenceProofSet, EvidenceRetrievalHit
from .sparse_retriever import SparseEvidenceRetriever, SparseEvidenceRetrieverConfig
from .structure_retriever import StructureEvidenceRetriever, StructureEvidenceRetrieverConfig


@dataclass
class HybridEvidenceRagRetrieverConfig:
    sparse: SparseEvidenceRetrieverConfig | None = None
    dense: DenseEvidenceRetrieverConfig | None = None
    structure: StructureEvidenceRetrieverConfig | None = None
    fusion: ReciprocalRankFusionConfig | None = None
    proof_set: EvidenceProofSetBuilderConfig | None = None
    layered: LayeredEvidenceRetrieverConfig | None = None
    link_verifier: EvidenceLinkVerifierConfig | None = None
    retrieval_strategy: str = "layered"


@dataclass
class HybridEvidenceRetrievalTrace:
    """Trace all retrieval stages for recall analysis and tuning."""

    request_id: str
    request_text: str
    sparse_hits: list[EvidenceRetrievalHit]
    dense_hits: list[EvidenceRetrievalHit]
    structure_hits: list[EvidenceRetrievalHit]
    fused_hits: list[EvidenceRetrievalHit]
    proof_set: EvidenceProofSet

    def to_dict(self, top_per_stage: int = 20) -> dict:
        return {
            "request_id": self.request_id,
            "request_text": self.request_text,
            "counts": {
                "sparse_hits": len(self.sparse_hits),
                "dense_hits": len(self.dense_hits),
                "structure_hits": len(self.structure_hits),
                "fused_hits": len(self.fused_hits),
                "proof_candidates": len(self.proof_set.candidates),
            },
            "proof_set": self.proof_set.to_dict(),
            "top_hits": {
                "sparse": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.sparse_hits[:top_per_stage], start=1)],
                "dense": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.dense_hits[:top_per_stage], start=1)],
                "structure": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.structure_hits[:top_per_stage], start=1)],
                "fused": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.fused_hits[:top_per_stage], start=1)],
            },
        }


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
        self.layered = LayeredEvidenceRetriever(self.config.layered, embedding_model=self.dense.embedding_model)
        self.link_verifier = EvidenceLinkVerifier(self.config.link_verifier)
        self.proof_set_builder = EvidenceProofSetBuilder(self.config.proof_set)

    def retrieve(self, request_unit: object, evidence_index: EvidenceIndex, limit: int = 8, request_id: str | None = None) -> EvidenceProofSet:
        return self.retrieve_trace(request_unit, evidence_index, limit=limit, request_id=request_id).proof_set

    def retrieve_trace(
        self,
        request_unit: object,
        evidence_index: EvidenceIndex,
        limit: int = 8,
        request_id: str | None = None,
    ) -> HybridEvidenceRetrievalTrace:
        unit = as_request_unit(request_unit)
        if self.config.retrieval_strategy == "layered":
            layered_result = self.layered.retrieve(unit, evidence_index)
            verified_hits = self.link_verifier.verify_hits(unit, layered_result.ranked_hits)
            proof_set = self.proof_set_builder.build(unit, verified_hits, request_id=request_id, limit=limit)
            proof_set.notes.extend(
                [
                    "rag_pipeline=layered_recall+pairwise_link_verification+proof_set",
                    f"scope_hits={len(layered_result.scope_hits)}",
                    f"lexical_hits={len(layered_result.lexical_hits)}",
                    f"semantic_hits={len(layered_result.semantic_hits)}",
                    f"ranked_hits={len(layered_result.ranked_hits)}",
                    f"verified_hits={len(verified_hits)}",
                ]
            )
            return HybridEvidenceRetrievalTrace(
                request_id=request_id or unit.request_text[:48] or "request_unit",
                request_text=unit.request_text,
                sparse_hits=layered_result.lexical_hits,
                dense_hits=layered_result.semantic_hits,
                structure_hits=layered_result.scope_hits,
                fused_hits=verified_hits,
                proof_set=proof_set,
            )

        sparse_hits = self.sparse.retrieve(unit, evidence_index)
        dense_hits = self.dense.retrieve(unit, evidence_index)
        structure_hits = self.structure.retrieve(unit, evidence_index)
        fused_hits = self.fusion.fuse([sparse_hits, dense_hits, structure_hits])
        verified_hits = self.link_verifier.verify_hits(unit, fused_hits)
        proof_set = self.proof_set_builder.build(unit, verified_hits, request_id=request_id, limit=limit)
        proof_set.notes.extend(
            [
                "rag_pipeline=sparse+dense+structure+rrf+pairwise_link_verification+proof_set",
                f"sparse_hits={len(sparse_hits)}",
                f"dense_hits={len(dense_hits)}",
                f"structure_hits={len(structure_hits)}",
                f"fused_hits={len(fused_hits)}",
                f"verified_hits={len(verified_hits)}",
            ]
        )
        return HybridEvidenceRetrievalTrace(
            request_id=request_id or unit.request_text[:48] or "request_unit",
            request_text=unit.request_text,
            sparse_hits=sparse_hits,
            dense_hits=dense_hits,
            structure_hits=structure_hits,
            fused_hits=verified_hits,
            proof_set=proof_set,
        )

    def retrieve_batch(self, request_units: Iterable[object], evidence_index: EvidenceIndex, limit: int = 8) -> list[EvidenceProofSet]:
        return [
            self.retrieve(unit, evidence_index, limit=limit, request_id=f"RU-{index}")
            for index, unit in enumerate(request_units, start=1)
        ]

    def retrieve_batch_traces(
        self,
        request_units: Iterable[object],
        evidence_index: EvidenceIndex,
        limit: int = 8,
    ) -> list[HybridEvidenceRetrievalTrace]:
        return [
            self.retrieve_trace(unit, evidence_index, limit=limit, request_id=f"RU-{index}")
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


def _hit_to_compact_dict(hit: EvidenceRetrievalHit, rank: int) -> dict:
    evidence_unit = hit.evidence_unit
    return {
        "rank": rank,
        "evidence_id": evidence_unit.evidence_id,
        "score": hit.score,
        "channel": hit.channel,
        "covered_slots": list(hit.covered_slots),
        "slot_scores": dict(hit.slot_scores),
        "channel_scores": dict(hit.channel_scores),
        "relation": hit.relation,
        "verifier_scores": dict(hit.verifier_scores),
        "notes": list(hit.notes),
        "edit_type": evidence_unit.edit_type,
        "alignment_type": evidence_unit.alignment_type,
        "old_text": evidence_unit.old_text,
        "new_text": evidence_unit.new_text,
        "old_path": list(evidence_unit.old_path),
        "new_path": list(evidence_unit.new_path),
    }
