from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from app.adaptive.classifier import QueryIntent, classify_question
from app.core.config import settings
from app.retrieval.embedder import BaseEmbedder, get_embedder
from app.retrieval.reranker import BaseReranker, HybridLexicalReranker
from app.services.vector_store import RetrievedNode, VectorStoreService, get_vector_store


@dataclass
class AdaptiveRetrievalResult:
    """Output of the adaptive multi-hop retrieval controller."""

    intent: QueryIntent
    evidence: List[RetrievedNode]
    iterations: int
    searched_modalities: List[str]
    hop_traces: List[Dict[str, Any]] = field(default_factory=list)


class AdaptiveRetrievalController:
    """Core Phase 4 research component: transparent multi-hop modality-aware retrieval.

    1. Classifies question intent and required modalities.
    2. Executes hybrid search over target modalities and reranks candidates.
    3. Evaluates modality coverage and top-score sufficiency.
    4. Triggers a targeted second hop if a primary modality is missing or relevance is low.
    """

    ALL_MODALITIES = ["text", "table", "chart", "figure"]

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[VectorStoreService] = None,
        reranker: Optional[BaseReranker] = None,
        max_iterations: Optional[int] = None,
        relevance_threshold: float = 0.50,
    ):
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.reranker = reranker or HybridLexicalReranker()
        self.max_iterations = max_iterations or settings.MAX_RETRIEVAL_HOPS
        self.relevance_threshold = relevance_threshold

    async def retrieve(
        self,
        query: str,
        tenant_id: str,
        document_id: Optional[str] = None,
        top_n: int = 5,
    ) -> AdaptiveRetrievalResult:
        intent = classify_question(query)
        seen_chunk_ids: Set[str] = set()
        candidate_pool: List[RetrievedNode] = []
        searched_modalities: List[str] = []
        hop_traces: List[Dict[str, Any]] = []

        current_query = query
        target_modalities = list(intent.required_modalities)

        for iteration in range(1, self.max_iterations + 1):
            query_vec = await self.embedder.embed_query(current_query)
            hits = self.vector_store.hybrid_search(
                query_text=current_query,
                query_vector=query_vec,
                tenant_id=tenant_id,
                document_id=document_id,
                modalities=target_modalities,
                top_k=intent.candidate_k,
            )

            for m in target_modalities:
                if m not in searched_modalities:
                    searched_modalities.append(m)

            new_hits = 0
            for hit in hits:
                if hit.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(hit.chunk_id)
                    candidate_pool.append(hit)
                    new_hits += 1

            ranked = self.reranker.rerank(
                query=query,
                candidates=candidate_pool,
                top_n=top_n,
                referenced_labels=intent.referenced_labels,
            )

            retrieved_modalities = {n.modality for n in ranked}
            missing_primary = [m for m in intent.primary_modalities if m not in retrieved_modalities]
            top_score = max((n.score for n in ranked), default=0.0)

            hop_traces.append(
                {
                    "iteration": iteration,
                    "query": current_query,
                    "target_modalities": list(target_modalities),
                    "new_hits": new_hits,
                    "top_score": round(top_score, 4),
                    "missing_primary_modalities": missing_primary,
                }
            )

            # Stop early if all primary modalities are covered and top relevance passes threshold
            if not missing_primary and top_score >= self.relevance_threshold:
                return AdaptiveRetrievalResult(
                    intent=intent,
                    evidence=ranked,
                    iterations=iteration,
                    searched_modalities=searched_modalities,
                    hop_traces=hop_traces,
                )

            # Prepare targeted second hop if we have remaining budget
            if iteration < self.max_iterations:
                if missing_primary:
                    target_modalities = missing_primary
                    current_query = f"{query} {' '.join(missing_primary)}".strip()
                else:
                    # Broaden to all modalities if initial restricted set had low relevance
                    unsearched = [m for m in self.ALL_MODALITIES if m not in searched_modalities]
                    target_modalities = unsearched if unsearched else self.ALL_MODALITIES
                    current_query = query

        final_ranked = self.reranker.rerank(
            query=query,
            candidates=candidate_pool,
            top_n=top_n,
            referenced_labels=intent.referenced_labels,
        )
        return AdaptiveRetrievalResult(
            intent=intent,
            evidence=final_ranked,
            iterations=len(hop_traces),
            searched_modalities=searched_modalities,
            hop_traces=hop_traces,
        )

