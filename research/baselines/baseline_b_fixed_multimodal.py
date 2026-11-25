"""Reproducible Evaluation Script for Baseline B (Fixed Multimodal RAG).

Evaluates Exact Match / Token F1, Page Recall@3, and Modality Hit Rate across
text, table, chart, and figure nodes using hybrid dense + BM25 sparse search.

Usage:
    python research/baselines/baseline_b_fixed_multimodal.py
"""

import asyncio
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from qdrant_client import QdrantClient
from app.models.base import generate_uuid
from app.retrieval.embedder import LocalHashEmbedder
from app.services.rag_service import FixedMultimodalRAGService
from app.services.vector_store import VectorNode, VectorStoreService


def normalize_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def compute_token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize_text(pred).split()
    gold_tokens = normalize_text(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = sum(min(pred_tokens.count(w), gold_tokens.count(w)) for w in common) / len(pred_tokens)
    recall = sum(min(pred_tokens.count(w), gold_tokens.count(w)) for w in common) / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


async def run_baseline_b_benchmark() -> Dict[str, Any]:
    embedder = LocalHashEmbedder(dimension=384)
    vector_store = VectorStoreService(client=QdrantClient(":memory:"), collection_name="baseline_b_eval")
    rag = FixedMultimodalRAGService(embedder=embedder, vector_store=vector_store)

    multimodal_items = [
        ("text", 1, "AdaptiveDocAI introduces multimodal retrieval and uncertainty calibration.", None),
        (
            "table",
            4,
            "| Model | DocVQA | ChartQA |\n| --- | --- | --- |\n| Baseline A | 68.4% | 42.1% |\n| Proposed | 91.5% | 84.7% |",
            "asset_tbl_1",
        ),
        (
            "chart",
            6,
            "[CHART on Page 6] Figure 4 compares accuracy across epochs; Proposed reaches 94.2% peak accuracy.",
            "asset_chart_1",
        ),
    ]

    vectors = await embedder.embed_texts([item[2] for item in multimodal_items])
    nodes = [
        VectorNode(
            point_id=generate_uuid(),
            vector=vec,
            tenant_id="eval_tenant",
            document_id="eval_doc_mm",
            document_name="multimodal_paper.pdf",
            chunk_id=f"mm_chunk_{idx}",
            page_number=page,
            modality=modality,
            content=content,
            asset_id=asset_id,
        )
        for idx, ((modality, page, content, asset_id), vec) in enumerate(zip(multimodal_items, vectors))
    ]
    vector_store.upsert_nodes(nodes, dimension=embedder.dimension)

    qa_pairs = [
        {
            "question": "What ChartQA score is reported in the table for Proposed?",
            "gold_answer": "84.7%",
            "gold_page": 4,
            "gold_modality": "table",
        },
        {
            "question": "What peak accuracy does Figure 4 chart show?",
            "gold_answer": "94.2%",
            "gold_page": 6,
            "gold_modality": "chart",
        },
    ]

    f1_scores: List[float] = []
    recall_hits = 0
    modality_hits = 0
    latencies: List[int] = []

    for item in qa_pairs:
        res = await rag.query(item["question"], tenant_id="eval_tenant", document_id="eval_doc_mm", top_k=3)
        f1_scores.append(compute_token_f1(res.answer, item["gold_answer"]))
        if item["gold_page"] in {c.page_number for c in res.citations}:
            recall_hits += 1
        if item["gold_modality"] in {c.asset_type for c in res.citations}:
            modality_hits += 1
        latencies.append(res.latency_ms)

    return {
        "system": "Baseline B (Fixed Multimodal RAG)",
        "num_samples": len(qa_pairs),
        "mean_token_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "page_recall_at_3": round(recall_hits / len(qa_pairs), 4),
        "modality_hit_rate_at_3": round(modality_hits / len(qa_pairs), 4),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
    }


if __name__ == "__main__":
    results = asyncio.run(run_baseline_b_benchmark())
    print(json.dumps(results, indent=2))

