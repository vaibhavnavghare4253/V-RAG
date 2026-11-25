from typing import List

from app.services.vector_store import RetrievedNode

BASELINE_A_SYSTEM_PROMPT = (
    "You are AdaptiveDocAI, an accurate document question-answering assistant. "
    "Answer the user's question using ONLY the provided document evidence passages. "
    "Always include page-level citations in the format [Source: <document_name>, Page <page_number>]. "
    "If the provided passages do not contain enough information, clearly state that the answer "
    "is not found in the retrieved passages."
)

PROPOSED_GROUNDED_SYSTEM_PROMPT = (
    "You are AdaptiveDocAI, an uncertainty-aware multimodal document assistant. "
    "Synthesize a direct, factual answer grounded strictly in the provided text, table, chart, and figure evidence. "
    "Cite every claim inline with [Source: <document_name>, Page <page_number>] and reference specific "
    "tables or figures when applicable. Never invent numbers or extrapolate beyond the evidence."
)


def build_rag_user_prompt(query: str, nodes: List[RetrievedNode]) -> str:
    """Format retrieved passages with document name and page provenance for LLM grounding."""
    if not nodes:
        return f"No evidence passages were retrieved.\n\nQuestion: {query}\nAnswer:"

    blocks = []
    for idx, node in enumerate(nodes, start=1):
        modality_label = f" | {node.modality.upper()}" if node.modality and node.modality != "text" else ""
        blocks.append(
            f"[Evidence {idx} | {node.document_name} | Page {node.page_number}{modality_label}]\n{node.content}"
        )
    context_str = "\n\n".join(blocks)
    return f"Retrieved Evidence:\n\n{context_str}\n\nQuestion: {query}\nAnswer:"

