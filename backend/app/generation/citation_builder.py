import re
from typing import Any, Dict, List, Tuple

from app.retrieval.sparse import BM25SparseEncoder
from app.schemas.chat import CitationRead
from app.services.vector_store import RetrievedNode


def build_claim_citations(
    answer_text: str,
    nodes: List[RetrievedNode],
) -> Tuple[List[CitationRead], List[Dict[str, Any]]]:
    """Map each sentence/claim in the generated answer to its best-supporting retrieved node.

    Returns:
        - Deduplicated list of CitationRead ordered by relevance/support.
        - List of claim-level provenance dicts: {claim, document_name, page_number, modality, support_score}.
    """
    if not nodes:
        return [], []

    sparse = BM25SparseEncoder()
    clean_answer = re.sub(r"\[Source:[^\]]+\]", "", answer_text or "").strip()
    sentences = [s.strip().rstrip(".!?") for s in re.split(r"(?<=[.!?])\s+", clean_answer) if len(s.strip().split()) >= 3]

    claim_mappings: List[Dict[str, Any]] = []
    cited_chunk_ids = set()
    ordered_nodes: List[RetrievedNode] = []

    for sent in sentences:
        best_node = None
        best_score = -1.0
        for node in nodes:
            score = sparse.score_pair(sent, node.content)
            if score > best_score:
                best_score = score
                best_node = node
        if best_node is not None:
            claim_mappings.append(
                {
                    "claim": sent,
                    "document_id": best_node.document_id,
                    "document_name": best_node.document_name,
                    "page_number": best_node.page_number,
                    "modality": best_node.modality,
                    "asset_id": best_node.asset_id,
                    "support_score": round(max(0.0, best_score), 4),
                }
            )
            if best_node.chunk_id not in cited_chunk_ids:
                cited_chunk_ids.add(best_node.chunk_id)
                ordered_nodes.append(best_node)

    # Append remaining retrieved nodes so full context provenance is preserved
    for node in nodes:
        if node.chunk_id not in cited_chunk_ids:
            ordered_nodes.append(node)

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
        for n in ordered_nodes
    ]
    return citations, claim_mappings

