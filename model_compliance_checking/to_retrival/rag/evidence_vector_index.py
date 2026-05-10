from __future__ import annotations

from dataclasses import dataclass, field

from ..schemas import EvidenceUnit
from ..text import BM25Scorer, normalize_text
from .embedding import EmbeddingModel, cosine_similarity
from .evidence_vectorizer import EvidenceUnitVectorizer, VectorizedEvidenceUnit
from .multi_view_query import QueryView

_SPARSE_ONLY_VIEW_NAMES = {"evidence_state", "evidence_signal"}


@dataclass
class EvidenceUnitVectorIndexConfig:
    hybrid_dense_weight: float = 0.70
    hybrid_sparse_weight: float = 0.30
    enable_proposition_views: bool = True


@dataclass(frozen=True)
class EvidenceUnitViewScore:
    evidence_unit: EvidenceUnit
    query_view_name: str
    evidence_view_name: str
    score: float
    dense_score: float
    sparse_score: float


@dataclass
class EvidenceUnitVectorIndex:
    evidence_units: list[EvidenceUnit]
    config: EvidenceUnitVectorIndexConfig = field(default_factory=EvidenceUnitVectorIndexConfig)
    vectorizer: EvidenceUnitVectorizer = field(default_factory=EvidenceUnitVectorizer)
    _vectorized_units: list[VectorizedEvidenceUnit] = field(init=False, default_factory=list)
    _view_docs: dict[str, list[str]] = field(init=False, default_factory=dict)
    _view_bm25: dict[str, BM25Scorer] = field(init=False, default_factory=dict)
    _unit_views: dict[str, dict[str, str]] = field(init=False, default_factory=dict)
    _dense_vectors: dict[tuple[str, str], list[float]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._vectorized_units = [
            self.vectorizer.vectorize(
                unit,
                include_proposition_views=self.config.enable_proposition_views,
            )
            for unit in self.evidence_units
        ]
        view_names = sorted({view.name for item in self._vectorized_units for view in item.views})
        for view_name in view_names:
            docs: list[str] = []
            for item in self._vectorized_units:
                text = next((view.text for view in item.views if view.name == view_name), "")
                docs.append(text)
                self._unit_views.setdefault(item.evidence_unit.evidence_id, {})[view_name] = text
            self._view_docs[view_name] = docs
            self._view_bm25[view_name] = BM25Scorer(docs)

    def representative_vector(self, evidence_unit: EvidenceUnit, embedding_model: EmbeddingModel | None) -> list[float]:
        return self._unit_vector(evidence_unit.evidence_id, "joint", embedding_model)

    def score_query_view(
        self,
        query_view: QueryView,
        *,
        embedding_model: EmbeddingModel | None,
    ) -> list[EvidenceUnitViewScore]:
        query_vector = self._embed(query_view.text, embedding_model)
        scores: list[EvidenceUnitViewScore] = []
        for index, item in enumerate(self._vectorized_units):
            best: EvidenceUnitViewScore | None = None
            for view in item.views:
                sparse = self._view_bm25[view.name].normalized_score(query_view.text, index)
                dense = 0.0
                if view.name not in _SPARSE_ONLY_VIEW_NAMES:
                    dense = self._cosine(
                        query_vector,
                        self._unit_vector(item.evidence_unit.evidence_id, view.name, embedding_model),
                    )
                if dense <= 0.0:
                    blended = sparse
                elif sparse <= 0.0:
                    blended = dense
                else:
                    blended = self.config.hybrid_dense_weight * dense + self.config.hybrid_sparse_weight * sparse
                candidate = EvidenceUnitViewScore(
                    evidence_unit=item.evidence_unit,
                    query_view_name=query_view.name,
                    evidence_view_name=view.name,
                    score=round(blended, 6),
                    dense_score=round(dense, 6),
                    sparse_score=round(sparse, 6),
                )
                if best is None or candidate.score > best.score:
                    best = candidate
            if best is not None:
                scores.append(best)
        scores.sort(
            key=lambda item: (
                item.score,
                item.dense_score,
                item.sparse_score,
            ),
            reverse=True,
        )
        return scores

    def _unit_vector(
        self,
        evidence_id: str,
        view_name: str,
        embedding_model: EmbeddingModel | None,
    ) -> list[float]:
        key = (evidence_id, view_name)
        cached = self._dense_vectors.get(key)
        if cached is not None:
            return cached
        if embedding_model is None:
            self._dense_vectors[key] = []
            return []
        text = normalize_text(self._unit_views.get(evidence_id, {}).get(view_name, ""))
        if not text:
            self._dense_vectors[key] = []
            return []
        try:
            vector = embedding_model.embed(text)
        except Exception:
            vector = []
        self._dense_vectors[key] = vector
        return vector

    @staticmethod
    def _embed(text: str, embedding_model: EmbeddingModel | None) -> list[float]:
        if embedding_model is None:
            return []
        clean = normalize_text(text)
        if not clean:
            return []
        try:
            return embedding_model.embed(clean)
        except Exception:
            return []

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        if not left or not right:
            return 0.0
        return max(0.0, cosine_similarity(left, right))
