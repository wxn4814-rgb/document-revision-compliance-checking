from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Iterable

from .embedding import EmbeddingModel, RagEmbeddingConfig, build_embedding_model
from .layered_retriever import LayeredEvidenceRetriever, LayeredEvidenceRetrieverConfig
from .link_verifier import EvidenceLinkVerifier, EvidenceLinkVerifierConfig
from .pairwise_verifier import PairwiseEvidenceVerifier, PairwiseEvidenceVerifierConfig
from ..index import EvidenceIndex
from .relevant_evidence_selector import RelevantEvidenceSelector, RelevantEvidenceSelectorConfig
from .request_utils import as_request_unit
from ..schemas import EvidenceRetrievalHit, RelevantEvidenceSet


@dataclass
class HybridEvidenceRagRetrieverConfig:
    embedding: RagEmbeddingConfig | None = None
    relevant_evidence: RelevantEvidenceSelectorConfig | None = None
    layered: LayeredEvidenceRetrieverConfig | None = None
    link_verifier: EvidenceLinkVerifierConfig | None = None
    pairwise_verifier: PairwiseEvidenceVerifierConfig | None = None
    max_scope_union_hits: int = 12
    max_lexical_union_hits: int = 12
    max_ranked_union_hits: int = 12
    max_semantic_union_hits: int = 8
    max_recall_union_candidates: int = 28


@dataclass
class HybridEvidenceRetrievalTrace:
    """Trace all retrieval stages for recall analysis and tuning."""

    request_id: str
    request_text: str
    lexical_hits: list[EvidenceRetrievalHit]
    semantic_hits: list[EvidenceRetrievalHit]
    scope_hits: list[EvidenceRetrievalHit]
    link_verified_hits: list[EvidenceRetrievalHit]
    verified_hits: list[EvidenceRetrievalHit]
    stage_timings: dict[str, float]
    relevant_evidence_set: RelevantEvidenceSet

    def to_dict(self, top_per_stage: int = 20) -> dict:
        return {
            "request_id": self.request_id,
            "request_text": self.request_text,
            "counts": {
                "lexical_hits": len(self.lexical_hits),
                "semantic_hits": len(self.semantic_hits),
                "scope_hits": len(self.scope_hits),
                "link_verified_hits": len(self.link_verified_hits),
                "verified_hits": len(self.verified_hits),
                "relevant_evidence": len(self.relevant_evidence_set.relevant_evidence),
            },
            "stage_timings": dict(self.stage_timings),
            "relevant_evidence_set": self.relevant_evidence_set.to_dict(),
            "top_hits": {
                "lexical": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.lexical_hits[:top_per_stage], start=1)],
                "semantic": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.semantic_hits[:top_per_stage], start=1)],
                "scope": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.scope_hits[:top_per_stage], start=1)],
                "link_verified": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.link_verified_hits[:top_per_stage], start=1)],
                "verified": [_hit_to_compact_dict(hit, rank) for rank, hit in enumerate(self.verified_hits[:top_per_stage], start=1)],
            },
        }


class HybridEvidenceRagRetriever:
    """
    Main RAG retriever for RequestUnit-conditioned EvidenceUnit retrieval.

    The formal retrieval chain is:
    RequestUnit -> layered recall -> link verification -> pairwise verification
    -> relevant evidence selection. It does not perform compliance judgement.
    """

    def __init__(
        self,
        config: HybridEvidenceRagRetrieverConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.config = config or HybridEvidenceRagRetrieverConfig()
        embedding_model = embedding_model or build_embedding_model(self.config.embedding)
        self.layered = LayeredEvidenceRetriever(self.config.layered, embedding_model=embedding_model)
        self.link_verifier = EvidenceLinkVerifier(self.config.link_verifier)
        self.pairwise_verifier = PairwiseEvidenceVerifier(self.config.pairwise_verifier)
        self.relevant_evidence_selector = RelevantEvidenceSelector(self.config.relevant_evidence)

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
        layered_result = self.layered.retrieve(unit, evidence_index)
        layered_seconds = perf_counter() - stage_start

        stage_start = perf_counter()
        recall_candidates = _budgeted_recall_candidates(layered_result, self.config)
        recall_union_seconds = perf_counter() - stage_start

        stage_start = perf_counter()
        link_verified_hits = self.link_verifier.verify_hits(unit, recall_candidates)
        link_verify_seconds = perf_counter() - stage_start

        stage_start = perf_counter()
        pairwise_verified_hits = self.pairwise_verifier.verify_hits(unit, link_verified_hits)
        pairwise_verify_seconds = perf_counter() - stage_start

        stage_start = perf_counter()
        relevant_evidence_set = self.relevant_evidence_selector.build(unit, pairwise_verified_hits, request_id=request_id, limit=limit)
        relevant_select_seconds = perf_counter() - stage_start
        total_seconds = perf_counter() - total_start

        stage_timings = {
            "layered_recall_seconds": round(layered_seconds, 6),
            "recall_union_seconds": round(recall_union_seconds, 6),
            "link_verify_seconds": round(link_verify_seconds, 6),
            "pairwise_verify_seconds": round(pairwise_verify_seconds, 6),
            "relevant_select_seconds": round(relevant_select_seconds, 6),
            "total_seconds": round(total_seconds, 6),
        }
        relevant_evidence_set.notes.extend(
            [
                "rag_pipeline=layered_recall+budgeted_union+link_verification+qwen_pairwise_verification+relevant_evidence_selection",
                f"scope_hits={len(layered_result.scope_hits)}",
                f"lexical_hits={len(layered_result.lexical_hits)}",
                f"semantic_hits={len(layered_result.semantic_hits)}",
                f"ranked_hits={len(layered_result.ranked_hits)}",
                f"recall_union_hits={len(recall_candidates)}",
                f"link_verified_hits={len(link_verified_hits)}",
                f"pairwise_verified_hits={len(pairwise_verified_hits)}",
            ]
        )
        return HybridEvidenceRetrievalTrace(
            request_id=request_id or unit.request_text[:48] or "request_unit",
            request_text=unit.request_text,
            lexical_hits=layered_result.lexical_hits,
            semantic_hits=layered_result.semantic_hits,
            scope_hits=layered_result.scope_hits,
            link_verified_hits=link_verified_hits,
            verified_hits=pairwise_verified_hits,
            stage_timings=stage_timings,
            relevant_evidence_set=relevant_evidence_set,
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


def _dedupe_hits(hits: Iterable[EvidenceRetrievalHit]) -> list[EvidenceRetrievalHit]:
    best_by_id: dict[str, EvidenceRetrievalHit] = {}
    for hit in hits:
        evidence_id = hit.evidence_unit.evidence_id
        current = best_by_id.get(evidence_id)
        if current is None:
            best_by_id[evidence_id] = hit
        else:
            best_by_id[evidence_id] = _merge_hit_signals(current, hit)
    return sorted(best_by_id.values(), key=lambda item: (item.score, item.evidence_unit.score), reverse=True)


def _merge_hit_signals(left: EvidenceRetrievalHit, right: EvidenceRetrievalHit) -> EvidenceRetrievalHit:
    if (right.score, right.evidence_unit.score) > (left.score, left.evidence_unit.score):
        base, other = right, left
    else:
        base, other = left, right
    slot_scores = dict(other.slot_scores)
    for key, value in base.slot_scores.items():
        slot_scores[key] = max(float(slot_scores.get(key, 0.0) or 0.0), float(value or 0.0))
    channel_scores = dict(other.channel_scores)
    for key, value in base.channel_scores.items():
        channel_scores[key] = max(float(channel_scores.get(key, 0.0) or 0.0), float(value or 0.0))
    covered_slots = []
    for slot in [*other.covered_slots, *base.covered_slots]:
        if slot not in covered_slots:
            covered_slots.append(slot)
    notes = sorted(set([*other.notes, *base.notes, "recall_channel_union"]))
    return replace(
        base,
        score=max(base.score, other.score),
        covered_slots=covered_slots,
        slot_scores=slot_scores,
        channel_scores=channel_scores,
        notes=notes,
    )


def _budgeted_recall_candidates(
    layered_result: LayeredRetrievalResult,
    config: HybridEvidenceRagRetrieverConfig,
) -> list[EvidenceRetrievalHit]:
    selected: list[EvidenceRetrievalHit] = []
    total_limit = max(1, int(config.max_recall_union_candidates or 0))
    for hits, limit in [
        (layered_result.scope_hits, config.max_scope_union_hits),
        (layered_result.lexical_hits, config.max_lexical_union_hits),
        (layered_result.ranked_hits, config.max_ranked_union_hits),
        (layered_result.semantic_hits, config.max_semantic_union_hits),
    ]:
        count = 0
        for hit in hits:
            if count >= max(0, int(limit or 0)):
                break
            if len(selected) >= total_limit:
                break
            selected.append(hit)
            count += 1
        if len(selected) >= total_limit:
            break
    return _dedupe_hits(selected)[:total_limit]
