from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterable

from .embedding import EmbeddingModel, RagEmbeddingConfig, build_embedding_model
from .evidence_set_optimizer import EvidenceSetOptimizer, EvidenceSetOptimizerConfig
from .evidence_vector_index import EvidenceUnitVectorIndexConfig
from .evidence_candidate_retriever import (
    EvidenceCandidateRetriever,
    EvidenceCandidateRetrieverConfig,
)
from ..index import EvidenceIndex
from .request_utils import as_request_unit
from ..schemas import EvidenceRetrievalHit, RelevantEvidenceSet


@dataclass
class HybridEvidenceRagRetrieverConfig:
    embedding: RagEmbeddingConfig | None = None
    evidence_index: EvidenceUnitVectorIndexConfig | None = None
    evidence_candidate_retriever: EvidenceCandidateRetrieverConfig | None = None
    evidence_set_optimizer: EvidenceSetOptimizerConfig | None = None


@dataclass
class HybridEvidenceRetrievalTrace:
    request_id: str
    request_text: str
    internal_recall_hits: list[EvidenceRetrievalHit]
    precision_input_hits: list[EvidenceRetrievalHit]
    stage_timings: dict[str, float]
    relevant_evidence_set: RelevantEvidenceSet
    query_view_names: list[str] = field(default_factory=list)

    @property
    def compressed_recall_hits(self) -> list[EvidenceRetrievalHit]:
        return self.precision_input_hits

    def to_dict(self, top_per_stage: int = 20) -> dict:
        return {
            "request_id": self.request_id,
            "request_text": self.request_text,
            "counts": {
                "internal_recall_hits": len(self.internal_recall_hits),
                "precision_input_hits": len(self.precision_input_hits),
                "relevant_evidence": len(self.relevant_evidence_set.relevant_evidence),
                "query_views": len(self.query_view_names),
            },
            "stage_timings": dict(self.stage_timings),
            "relevant_evidence_set": self.relevant_evidence_set.to_dict(),
            "recall_routes": {
                "internal_recall_eu_ids": [hit.evidence_unit.evidence_id for hit in self.internal_recall_hits],
                "precision_input_eu_ids": [hit.evidence_unit.evidence_id for hit in self.precision_input_hits],
                "query_view_names": list(self.query_view_names),
            },
            "top_hits": {
                "internal_recall": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.internal_recall_hits[:top_per_stage], start=1)],
                "precision_input": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.precision_input_hits[:top_per_stage], start=1)],
            },
        }


class HybridEvidenceRagRetriever:
    """
    Main RAG retriever for RequestUnit-conditioned EvidenceUnit retrieval.

    The retrieval chain is:
    RequestUnit -> EU-level multi-vector recall -> family-aware compression
    -> Qwen EU set selection.
    """

    def __init__(
        self,
        config: HybridEvidenceRagRetrieverConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.config = config or HybridEvidenceRagRetrieverConfig()
        embedding_model = embedding_model or build_embedding_model(self.config.embedding)
        self.embedding_model = embedding_model
        self.evidence_candidate_retriever = EvidenceCandidateRetriever(
            self.config.evidence_candidate_retriever,
            embedding_model=embedding_model,
            evidence_index_config=self.config.evidence_index,
        )
        self.evidence_set_optimizer = EvidenceSetOptimizer(self.config.evidence_set_optimizer)

    def retrieve(self, request_unit: object, evidence_index: EvidenceIndex, limit: int = 12, request_id: str | None = None) -> RelevantEvidenceSet:
        return self.retrieve_trace(request_unit, evidence_index, limit=limit, request_id=request_id).relevant_evidence_set

    def retrieve_trace(
        self,
        request_unit: object,
        evidence_index: EvidenceIndex,
        limit: int = 12,
        request_id: str | None = None,
    ) -> HybridEvidenceRetrievalTrace:
        unit = as_request_unit(request_unit)
        total_start = perf_counter()

        stage_start = perf_counter()
        candidate_result = self.evidence_candidate_retriever.retrieve(unit, evidence_index)
        candidate_seconds = perf_counter() - stage_start

        internal_recall_hits = list(candidate_result.internal_hits)
        precision_input_hits = list(candidate_result.compressed_hits)

        stage_start = perf_counter()
        relevant_evidence_set = self.evidence_set_optimizer.build(
            unit,
            precision_input_hits,
            evidence_index,
            request_id=request_id,
            limit=limit,
        )
        evidence_select_seconds = perf_counter() - stage_start
        total_seconds = perf_counter() - total_start

        stage_timings = {
            "evidence_recall_seconds": round(candidate_seconds, 6),
            "evidence_select_seconds": round(evidence_select_seconds, 6),
            "total_seconds": round(total_seconds, 6),
        }
        relevant_evidence_set.notes.extend(
            [
                "rag_pipeline=eu_hybrid_recall+family_aware_compression+llm_eu_selector",
                f"internal_eu_candidates={len(candidate_result.internal_hits)}",
                f"precision_input_eu_candidates={len(precision_input_hits)}",
                f"query_views={len(candidate_result.query.views)}",
                f"retrieval_mode={candidate_result.query.anchor_profile.retrieval_mode}",
                f"target_anchor_strength={candidate_result.query.anchor_profile.target_strength}",
                f"location_anchor_strength={candidate_result.query.anchor_profile.location_strength}",
                f"target_anchor_score={candidate_result.query.anchor_profile.target_score}",
                f"location_anchor_score={candidate_result.query.anchor_profile.location_score}",
            ]
        )
        return HybridEvidenceRetrievalTrace(
            request_id=request_id or unit.request_text[:48] or "request_unit",
            request_text=unit.request_text,
            internal_recall_hits=internal_recall_hits,
            precision_input_hits=precision_input_hits,
            stage_timings=stage_timings,
            relevant_evidence_set=relevant_evidence_set,
            query_view_names=[view.name for view in candidate_result.query.views],
        )

    def retrieve_batch(self, request_units: Iterable[object], evidence_index: EvidenceIndex, limit: int = 12) -> list[RelevantEvidenceSet]:
        return [
            self.retrieve(unit, evidence_index, limit=limit, request_id=f"RU-{index}")
            for index, unit in enumerate(request_units, start=1)
        ]

    def retrieve_batch_traces(
        self,
        request_units: Iterable[object],
        evidence_index: EvidenceIndex,
        limit: int = 12,
    ) -> list[HybridEvidenceRetrievalTrace]:
        return [
            self.retrieve_trace(unit, evidence_index, limit=limit, request_id=f"RU-{index}")
            for index, unit in enumerate(request_units, start=1)
        ]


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
