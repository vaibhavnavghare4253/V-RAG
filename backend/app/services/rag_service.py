from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional

from app.adaptive.classifier import classify_question
from app.adaptive.controller import AdaptiveRetrievalController
from app.generation.llm_provider import BaseLLMProvider, get_llm_provider
from app.generation.prompt_templates import BASELINE_A_SYSTEM_PROMPT, build_rag_user_prompt
from app.retrieval.embedder import BaseEmbedder, get_embedder
from app.schemas.chat import CitationRead
from app.services.vector_store import RetrievedNode, VectorStoreService, get_vector_store


@dataclass
class RAGQueryResult:
    """Result of executing a RAG query pipeline."""

    answer: str
    decision: str
    uncertainty_score: float
    citations: List[CitationRead]
    retrieved_nodes: List[RetrievedNode]
    latency_ms: int
    total_tokens: int
    model: str
    intent_category: str = "TEXT"
    selected_modalities: List[str] = field(default_factory=lambda: ["text"])
    iterations: int = 1
    hop_traces: Optional[List[Dict[str, Any]]] = None


class BaselineTextRAGService:
    """Baseline A: Standard Text-Only RAG.

    Retrieves top-K text chunks via dense vector similarity and generates a grounded
    answer with page-level citations. Always answers (no calibrated abstention).
    """

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[VectorStoreService] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ):
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.llm_provider = llm_provider or get_llm_provider()

    async def query(
        self,
        query_text: str,
        tenant_id: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
    ) -> RAGQueryResult:
        start_time = time.perf_counter()

        # 1. Embed query
        query_vector = await self.embedder.embed_query(query_text)

        # 2. Retrieve top-K text chunks scoped to tenant (and optional document)
        nodes = self.vector_store.search(
            query_vector=query_vector,
            tenant_id=tenant_id,
            document_id=document_id,
            modalities=["text"],
            top_k=top_k,
        )

        # 3. Generate grounded answer
        user_prompt = build_rag_user_prompt(query_text, nodes)
        llm_resp = await self.llm_provider.generate(
            system_prompt=BASELINE_A_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # 4. Build citations
        citations = [
            CitationRead(
                document_id=node.document_id,
                document_name=node.document_name,
                page_number=node.page_number,
                asset_id=node.asset_id,
                asset_type=node.modality,
                bounding_box=node.bounding_box,
                snippet=node.content[:300] + ("..." if len(node.content) > 300 else ""),
            )
            for node in nodes
        ]

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        # Baseline A does not perform calibrated uncertainty estimation; store raw 1 - top_score proxy
        top_score = max((n.score for n in nodes), default=0.0)
        naive_uncertainty = round(max(0.0, min(1.0, 1.0 - top_score)), 4)

        return RAGQueryResult(
            answer=llm_resp.content,
            decision="ANSWER",
            uncertainty_score=naive_uncertainty,
            citations=citations,
            retrieved_nodes=nodes,
            latency_ms=elapsed_ms,
            total_tokens=llm_resp.prompt_tokens + llm_resp.completion_tokens,
            model=llm_resp.model,
            intent_category="TEXT_BASELINE_A",
            selected_modalities=["text"],
            iterations=1,
        )


class AdaptiveRAGBaselineCService:
    """Baseline C: Existing Adaptive RAG Literature Baseline.

    Performs single-pass query intent routing to select modalities and applies a
    simple binary similarity threshold without multi-hop gap recovery or
    multi-factor calibrated uncertainty.
    """

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[VectorStoreService] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        similarity_threshold: float = 0.20,
    ):
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.llm_provider = llm_provider or get_llm_provider()
        self.similarity_threshold = similarity_threshold

    async def query(
        self,
        query_text: str,
        tenant_id: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
    ) -> RAGQueryResult:
        start_time = time.perf_counter()
        intent = classify_question(query_text)

        query_vector = await self.embedder.embed_query(query_text)
        nodes = self.vector_store.hybrid_search(
            query_text=query_text,
            query_vector=query_vector,
            tenant_id=tenant_id,
            document_id=document_id,
            modalities=intent.required_modalities,
            top_k=top_k,
        )

        top_score = max((n.score for n in nodes), default=0.0)
        naive_uncertainty = round(max(0.0, min(1.0, 1.0 - top_score)), 4)

        if not nodes or top_score < self.similarity_threshold:
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            return RAGQueryResult(
                answer="Insufficient retrieval similarity to answer reliably (Baseline C threshold).",
                decision="ABSTAIN",
                uncertainty_score=naive_uncertainty,
                citations=[],
                retrieved_nodes=nodes,
                latency_ms=elapsed_ms,
                total_tokens=0,
                model="threshold-abstain",
                intent_category=intent.question_type,
                selected_modalities=intent.required_modalities,
                iterations=1,
            )

        user_prompt = build_rag_user_prompt(query_text, nodes)
        llm_resp = await self.llm_provider.generate(
            system_prompt=BASELINE_A_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        citations = [
            CitationRead(
                document_id=n.document_id,
                document_name=n.document_name,
                page_number=n.page_number,
                asset_id=n.asset_id,
                asset_type=n.modality,
                bounding_box=n.bounding_box,
                snippet=n.content[:300] + ("..." if len(n.content) > 300 else ""),
            )
            for n in nodes
        ]
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return RAGQueryResult(
            answer=llm_resp.content,
            decision="ANSWER",
            uncertainty_score=naive_uncertainty,
            citations=citations,
            retrieved_nodes=nodes,
            latency_ms=elapsed_ms,
            total_tokens=llm_resp.prompt_tokens + llm_resp.completion_tokens,
            model=llm_resp.model,
            intent_category=intent.question_type,
            selected_modalities=intent.required_modalities,
            iterations=1,
        )


class AdaptiveMultimodalRAGService:
    """Phase 4 Adaptive Multimodal RAG using multi-hop modality-aware retrieval and reranking."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[VectorStoreService] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        controller: Optional[AdaptiveRetrievalController] = None,
    ):
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.llm_provider = llm_provider or get_llm_provider()
        self.controller = controller or AdaptiveRetrievalController(
            embedder=self.embedder,
            vector_store=self.vector_store,
        )

    async def query(
        self,
        query_text: str,
        tenant_id: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
    ) -> RAGQueryResult:
        start_time = time.perf_counter()

        retrieval = await self.controller.retrieve(
            query=query_text,
            tenant_id=tenant_id,
            document_id=document_id,
            top_n=top_k,
        )
        nodes = retrieval.evidence

        user_prompt = build_rag_user_prompt(query_text, nodes)
        llm_resp = await self.llm_provider.generate(
            system_prompt=BASELINE_A_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        citations = [
            CitationRead(
                document_id=n.document_id,
                document_name=n.document_name,
                page_number=n.page_number,
                asset_id=n.asset_id,
                asset_type=n.modality,
                bounding_box=n.bounding_box,
                snippet=n.content[:300] + ("..." if len(n.content) > 300 else ""),
            )
            for n in nodes
        ]

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        top_score = max((n.score for n in nodes), default=0.0)
        naive_uncertainty = round(max(0.0, min(1.0, 1.0 - top_score)), 4)

        return RAGQueryResult(
            answer=llm_resp.content,
            decision="ANSWER",
            uncertainty_score=naive_uncertainty,
            citations=citations,
            retrieved_nodes=nodes,
            latency_ms=elapsed_ms,
            total_tokens=llm_resp.prompt_tokens + llm_resp.completion_tokens,
            model=llm_resp.model,
            intent_category=retrieval.intent.question_type,
            selected_modalities=retrieval.searched_modalities,
            iterations=retrieval.iterations,
            hop_traces=retrieval.hop_traces,
        )


class FixedMultimodalRAGService:
    """Baseline B: Fixed Multimodal RAG.

    Searches all modalities (text, table, chart, figure) uniformly using hybrid
    dense + sparse retrieval with a fixed top-K, without adaptive routing or
    calibrated uncertainty abstention.
    """

    ALL_MODALITIES = ["text", "table", "chart", "figure"]

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[VectorStoreService] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ):
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.llm_provider = llm_provider or get_llm_provider()

    async def query(
        self,
        query_text: str,
        tenant_id: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
    ) -> RAGQueryResult:
        start_time = time.perf_counter()

        query_vector = await self.embedder.embed_query(query_text)
        nodes = self.vector_store.hybrid_search(
            query_text=query_text,
            query_vector=query_vector,
            tenant_id=tenant_id,
            document_id=document_id,
            modalities=self.ALL_MODALITIES,
            top_k=top_k,
        )

        user_prompt = build_rag_user_prompt(query_text, nodes)
        llm_resp = await self.llm_provider.generate(
            system_prompt=BASELINE_A_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        citations = [
            CitationRead(
                document_id=node.document_id,
                document_name=node.document_name,
                page_number=node.page_number,
                asset_id=node.asset_id,
                asset_type=node.modality,
                bounding_box=node.bounding_box,
                snippet=node.content[:300] + ("..." if len(node.content) > 300 else ""),
            )
            for node in nodes
        ]

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        top_score = max((n.score for n in nodes), default=0.0)
        naive_uncertainty = round(max(0.0, min(1.0, 1.0 - top_score)), 4)

        return RAGQueryResult(
            answer=llm_resp.content,
            decision="ANSWER",
            uncertainty_score=naive_uncertainty,
            citations=citations,
            retrieved_nodes=nodes,
            latency_ms=elapsed_ms,
            total_tokens=llm_resp.prompt_tokens + llm_resp.completion_tokens,
            model=llm_resp.model,
            intent_category="MULTIMODAL_BASELINE_B",
            selected_modalities=list(self.ALL_MODALITIES),
            iterations=1,
        )


class AdaptiveRAGBaselineCService:
    """Baseline C: Existing Adaptive RAG Literature Baseline.

    Performs single-pass query intent routing to select modalities and applies a
    simple binary similarity threshold without multi-hop gap recovery or
    multi-factor calibrated uncertainty.
    """

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[VectorStoreService] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        similarity_threshold: float = 0.20,
    ):
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.llm_provider = llm_provider or get_llm_provider()
        self.similarity_threshold = similarity_threshold

    async def query(
        self,
        query_text: str,
        tenant_id: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
    ) -> RAGQueryResult:
        start_time = time.perf_counter()
        intent = classify_question(query_text)

        query_vector = await self.embedder.embed_query(query_text)
        nodes = self.vector_store.hybrid_search(
            query_text=query_text,
            query_vector=query_vector,
            tenant_id=tenant_id,
            document_id=document_id,
            modalities=intent.required_modalities,
            top_k=top_k,
        )

        top_score = max((n.score for n in nodes), default=0.0)
        naive_uncertainty = round(max(0.0, min(1.0, 1.0 - top_score)), 4)

        if not nodes or top_score < self.similarity_threshold:
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            return RAGQueryResult(
                answer="Insufficient retrieval similarity to answer reliably (Baseline C threshold).",
                decision="ABSTAIN",
                uncertainty_score=naive_uncertainty,
                citations=[],
                retrieved_nodes=nodes,
                latency_ms=elapsed_ms,
                total_tokens=0,
                model="threshold-abstain",
                intent_category=intent.question_type,
                selected_modalities=intent.required_modalities,
                iterations=1,
            )

        user_prompt = build_rag_user_prompt(query_text, nodes)
        llm_resp = await self.llm_provider.generate(
            system_prompt=BASELINE_A_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        citations = [
            CitationRead(
                document_id=n.document_id,
                document_name=n.document_name,
                page_number=n.page_number,
                asset_id=n.asset_id,
                asset_type=n.modality,
                bounding_box=n.bounding_box,
                snippet=n.content[:300] + ("..." if len(n.content) > 300 else ""),
            )
            for n in nodes
        ]
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return RAGQueryResult(
            answer=llm_resp.content,
            decision="ANSWER",
            uncertainty_score=naive_uncertainty,
            citations=citations,
            retrieved_nodes=nodes,
            latency_ms=elapsed_ms,
            total_tokens=llm_resp.prompt_tokens + llm_resp.completion_tokens,
            model=llm_resp.model,
            intent_category=intent.question_type,
            selected_modalities=intent.required_modalities,
            iterations=1,
        )


class AdaptiveMultimodalRAGService:
    """Phase 4 Adaptive Multimodal RAG using multi-hop modality-aware retrieval and reranking."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[VectorStoreService] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        controller: Optional[AdaptiveRetrievalController] = None,
    ):
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.llm_provider = llm_provider or get_llm_provider()
        self.controller = controller or AdaptiveRetrievalController(
            embedder=self.embedder,
            vector_store=self.vector_store,
        )

    async def query(
        self,
        query_text: str,
        tenant_id: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
    ) -> RAGQueryResult:
        start_time = time.perf_counter()

        retrieval = await self.controller.retrieve(
            query=query_text,
            tenant_id=tenant_id,
            document_id=document_id,
            top_n=top_k,
        )
        nodes = retrieval.evidence

        user_prompt = build_rag_user_prompt(query_text, nodes)
        llm_resp = await self.llm_provider.generate(
            system_prompt=BASELINE_A_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        citations = [
            CitationRead(
                document_id=n.document_id,
                document_name=n.document_name,
                page_number=n.page_number,
                asset_id=n.asset_id,
                asset_type=n.modality,
                bounding_box=n.bounding_box,
                snippet=n.content[:300] + ("..." if len(n.content) > 300 else ""),
            )
            for n in nodes
        ]

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        top_score = max((n.score for n in nodes), default=0.0)
        naive_uncertainty = round(max(0.0, min(1.0, 1.0 - top_score)), 4)

        return RAGQueryResult(
            answer=llm_resp.content,
            decision="ANSWER",
            uncertainty_score=naive_uncertainty,
            citations=citations,
            retrieved_nodes=nodes,
            latency_ms=elapsed_ms,
            total_tokens=llm_resp.prompt_tokens + llm_resp.completion_tokens,
            model=llm_resp.model,
            intent_category=retrieval.intent.question_type,
            selected_modalities=retrieval.searched_modalities,
            iterations=retrieval.iterations,
            hop_traces=retrieval.hop_traces,
        )

