import abc
import re
from typing import List, Optional

from app.retrieval.sparse import BM25SparseEncoder
from app.services.vector_store import RetrievedNode


class BaseReranker(abc.ABC):
    """Abstract interface for candidate evidence reranking."""

    @abc.abstractmethod
    def rerank(
        self,
        query: str,
        candidates: List[RetrievedNode],
        top_n: int = 5,
        referenced_labels: Optional[List[str]] = None,
    ) -> List[RetrievedNode]:
        """Score and reorder candidate nodes, returning the top_n most relevant."""
        pass


class HybridLexicalReranker(BaseReranker):
    """Fast deterministic reranker combining vector hybrid score, BM25 coverage, and label match."""

    def __init__(self) -> None:
        self.sparse = BM25SparseEncoder()

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedNode],
        top_n: int = 5,
        referenced_labels: Optional[List[str]] = None,
    ) -> List[RetrievedNode]:
        if not candidates:
            return []

        labels = [lbl.lower() for lbl in (referenced_labels or [])]
        reranked: List[RetrievedNode] = []

        for node in candidates:
            base_score = max(0.0, min(1.0, node.score))
            lexical = self.sparse.score_pair(query, node.content)

            # Bonus if an explicit label like "Figure 4" or "Table 2" appears in the node
            label_bonus = 0.0
            if labels:
                content_lower = node.content.lower()
                if any(re.search(rf"\b{re.escape(lbl)}\b", content_lower) for lbl in labels):
                    label_bonus = 0.20

            combined = min(1.0, 0.50 * base_score + 0.35 * lexical + label_bonus)
            reranked.append(
                RetrievedNode(
                    point_id=node.point_id,
                    score=round(combined, 6),
                    document_id=node.document_id,
                    document_name=node.document_name,
                    chunk_id=node.chunk_id,
                    page_number=node.page_number,
                    modality=node.modality,
                    content=node.content,
                    asset_id=node.asset_id,
                    bounding_box=node.bounding_box,
                )
            )

        reranked.sort(key=lambda n: n.score, reverse=True)
        return reranked[:top_n]

