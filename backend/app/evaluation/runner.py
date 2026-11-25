from typing import Any, Dict, List
from qdrant_client import QdrantClient

from app.evaluation.metrics_calc import (
    compute_abstention_metrics,
    compute_exact_match,
    compute_retrieval_metrics,
    compute_token_f1,
)
from app.models.base import generate_uuid
from app.retrieval.embedder import LocalHashEmbedder
from app.services.rag_service import (
    AdaptiveMultimodalRAGService,
    AdaptiveRAGBaselineCService,
    BaselineTextRAGService,
    FixedMultimodalRAGService,
    ProposedAdaptiveUncertaintyRAGService,
)
from app.services.vector_store import VectorNode, VectorStoreService
from app.uncertainty.calibrator import UncertaintyCalibrator


DEFAULT_EVAL_CORPUS = [
    ("text", 1, "AdaptiveDocAI is a multimodal document question-answering platform with uncertainty calibration."),
    (
        "table",
        4,
        "Table 1 reports benchmark scores: Baseline A achieved 68.4% on DocVQA and 42.1% on ChartQA, while Proposed achieved 91.5% on DocVQA and 84.7% on ChartQA.",
    ),
    (
        "chart",
        6,
        "[CHART on Page 6] Figure 4 accuracy comparison chart shows Proposed reaches 94.2% peak accuracy at epoch 20.",
    ),
    (
        "figure",
        8,
        "[FIGURE on Page 8] Figure 5 illustrates the system architecture diagram connecting Docling, Qdrant, and the Uncertainty Engine.",
    ),
]

DEFAULT_EVAL_QA = [
    {
        "question": "What accuracy did Baseline A achieve on DocVQA in Table 1?",
        "gold_answer": "68.4%",
        "gold_page": 4,
        "modality": "table",
        "answerable": True,
    },
    {
        "question": "What peak accuracy does Figure 4 chart show?",
        "gold_answer": "94.2%",
        "gold_page": 6,
        "modality": "chart",
        "answerable": True,
    },
    {
        "question": "Which components are shown in Figure 5 system architecture diagram?",
        "gold_answer": "Docling, Qdrant",
        "gold_page": 8,
        "modality": "figure",
        "answerable": True,
    },
    {
        "question": "What is AdaptiveDocAI designed for?",
        "gold_answer": "multimodal document question-answering",
        "gold_page": 1,
        "modality": "text",
        "answerable": True,
    },
    {
        "question": "What is the quarterly revenue of Tesla in Table 9 for 2029?",
        "gold_answer": "",
        "gold_page": None,
        "modality": "table",
        "answerable": False,
    },
    {
        "question": "What wind speed was recorded in Antarctica in Figure 12?",
        "gold_answer": "",
        "gold_page": None,
        "modality": "chart",
        "answerable": False,
    },
]


async def run_comparative_evaluation(
    baseline_name: str,
    dataset_name: str = "mixed_multimodal_eval",
    sample_size: int = 6,
) -> Dict[str, Any]:
    """Run reproducible evaluation for a specific RAG system on the mixed-modality + unanswerable suite."""
    embedder = LocalHashEmbedder(dimension=384)
    vector_store = VectorStoreService(
        client=QdrantClient(":memory:"),
        collection_name=f"eval_{baseline_name}",
    )

    vectors = await embedder.embed_texts([item[2] for item in DEFAULT_EVAL_CORPUS])
    nodes = [
        VectorNode(
            point_id=generate_uuid(),
            vector=vec,
            tenant_id="eval_tenant",
            document_id="eval_doc",
            document_name="adaptivedoc_benchmark.pdf",
            chunk_id=f"eval_c_{idx}",
            page_number=page,
            modality=modality,
            content=content,
            asset_id=f"asset_{idx}" if modality != "text" else None,
        )
        for idx, ((modality, page, content), vec) in enumerate(zip(DEFAULT_EVAL_CORPUS, vectors))
    ]
    vector_store.upsert_nodes(nodes, dimension=embedder.dimension)

    service_map = {
        "baseline_a": BaselineTextRAGService(embedder=embedder, vector_store=vector_store),
        "baseline_b": FixedMultimodalRAGService(embedder=embedder, vector_store=vector_store),
        "baseline_c": AdaptiveRAGBaselineCService(embedder=embedder, vector_store=vector_store),
        "adaptive": AdaptiveMultimodalRAGService(embedder=embedder, vector_store=vector_store),
        "proposed": ProposedAdaptiveUncertaintyRAGService(embedder=embedder, vector_store=vector_store),
    }
    if baseline_name not in service_map:
        raise ValueError(f"Unknown baseline_name: {baseline_name}")

    service = service_map[baseline_name]
    qa_subset = DEFAULT_EVAL_QA[: max(1, min(sample_size, len(DEFAULT_EVAL_QA)))]

    em_scores: List[float] = []
    f1_scores: List[float] = []
    recalls: List[float] = []
    rrs: List[float] = []
    decisions: List[str] = []
    answerable_flags: List[bool] = []
    confidences: List[float] = []
    correctness_labels: List[int] = []
    latencies: List[int] = []
    total_tokens = 0

    for item in qa_subset:
        res = await service.query(
            query_text=item["question"],
            tenant_id="eval_tenant",
            document_id="eval_doc",
            top_k=3,
        )
        decisions.append(res.decision)
        answerable_flags.append(bool(item["answerable"]))
        latencies.append(res.latency_ms)
        total_tokens += res.total_tokens

        conf = max(0.0, min(1.0, 1.0 - res.uncertainty_score))
        confidences.append(conf)

        if item["answerable"]:
            em = compute_exact_match(res.answer, item["gold_answer"]) if res.decision == "ANSWER" else 0.0
            f1 = compute_token_f1(res.answer, item["gold_answer"]) if res.decision == "ANSWER" else 0.0
            em_scores.append(em)
            f1_scores.append(f1)
            correctness_labels.append(1 if (res.decision == "ANSWER" and em >= 1.0) else 0)

            ret = compute_retrieval_metrics(
                [c.page_number for c in res.citations],
                item["gold_page"],
                k=3,
            )
            recalls.append(ret["recall_at_k"])
            rrs.append(ret["rr"])
        else:
            # For unanswerable questions, abstaining is the correct behavior
            correctness_labels.append(1 if res.decision == "ABSTAIN" else 0)

    abs_metrics = compute_abstention_metrics(decisions, answerable_flags)
    ece = UncertaintyCalibrator.expected_calibration_error(confidences, correctness_labels, n_bins=5)
    brier = UncertaintyCalibrator.brier_score(confidences, correctness_labels)

    return {
        "baseline_name": baseline_name,
        "dataset_name": dataset_name,
        "num_samples": len(qa_subset),
        "exact_match": round(sum(em_scores) / max(1, len(em_scores)), 4),
        "mean_token_f1": round(sum(f1_scores) / max(1, len(f1_scores)), 4),
        "page_recall_at_3": round(sum(recalls) / max(1, len(recalls)), 4),
        "mrr": round(sum(rrs) / max(1, len(rrs)), 4),
        "ece": ece,
        "brier_score": brier,
        **abs_metrics,
        "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "total_tokens": total_tokens,
    }

