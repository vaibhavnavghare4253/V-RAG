"""Reproducible Evaluation Script for Baseline C (Adaptive RAG Literature Baseline).

Evaluates single-pass query routing with binary similarity threshold abstention
on multimodal document nodes.

Usage:
    python research/baselines/baseline_c_adaptive_rag.py
"""

import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from qdrant_client import QdrantClient
from app.models.base import generate_uuid
from app.retrieval.embedder import LocalHashEmbedder
from app.services.rag_service import AdaptiveRAGBaselineCService
from app.services.vector_store import VectorNode, VectorStoreService


async def run_baseline_c_benchmark() -> Dict[str, Any]:
    embedder = LocalHashEmbedder(dimension=384)
    vector_store = VectorStoreService(client=QdrantClient(":memory:"), collection_name="baseline_c_eval")
    rag = AdaptiveRAGBaselineCService(embedder=embedder, vector_store=vector_store)

    items = [
        ("text", 1, "AdaptiveDocAI routes questions across text, tables, and charts."),
        ("table", 4, "| Model | DocVQA | ChartQA |\n| Proposed | 91.5% | 84.7% |"),
        ("chart", 6, "[CHART on Page 6] Figure 4 accuracy curve reaches 94.2%."),
    ]
    vecs = await embedder.embed_texts([x[2] for x in items])
    nodes = [
        VectorNode(
            point_id=generate_uuid(),
            vector=v,
            tenant_id="eval_tenant",
            document_id="eval_doc",
            document_name="paper.pdf",
            chunk_id=f"c_{i}",
            page_number=p,
            modality=m,
            content=txt,
        )
        for i, ((m, p, txt), v) in enumerate(zip(items, vecs))
    ]
    vector_store.upsert_nodes(nodes, dimension=embedder.dimension)

    queries = [
        ("What is the ChartQA score in Table 1?", "ANSWER"),
        ("What does Figure 4 chart show?", "ANSWER"),
        ("Explain the AdaptiveDocAI architecture.", "ANSWER"),
    ]
    latencies: List[int] = []
    correct_decisions = 0
    for q, expected_decision in queries:
        res = await rag.query(q, tenant_id="eval_tenant", document_id="eval_doc", top_k=3)
        latencies.append(res.latency_ms)
        if res.decision == expected_decision:
            correct_decisions += 1

    return {
        "system": "Baseline C (Adaptive RAG)",
        "num_samples": len(queries),
        "decision_accuracy": round(correct_decisions / len(queries), 4),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_baseline_c_benchmark()), indent=2))

