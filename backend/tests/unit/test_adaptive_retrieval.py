import pytest
from qdrant_client import QdrantClient

from app.adaptive.classifier import classify_question
from app.adaptive.controller import AdaptiveRetrievalController
from app.models.base import generate_uuid
from app.retrieval.embedder import LocalHashEmbedder
from app.retrieval.reranker import HybridLexicalReranker
from app.services.vector_store import RetrievedNode, VectorNode, VectorStoreService


def test_classify_question_modalities():
    assert classify_question("Summarize the methodology of AdaptiveDocAI.").question_type == "TEXT"
    assert classify_question("Summarize the methodology of AdaptiveDocAI.").required_modalities == ["text"]

    tbl_intent = classify_question("What numerical accuracy is shown in Table 2?")
    assert tbl_intent.question_type == "TABLE"
    assert "table" in tbl_intent.required_modalities
    assert "Table 2" in tbl_intent.referenced_labels

    chart_intent = classify_question("What accuracy did Figure 4 chart achieve across epochs?")
    assert chart_intent.question_type == "CHART"
    assert "chart" in chart_intent.required_modalities
    assert "Figure 4" in chart_intent.referenced_labels

    img_intent = classify_question("Explain the system architecture diagram in Figure 1.")
    assert img_intent.question_type == "IMAGE"
    assert "figure" in img_intent.required_modalities

    cmp_intent = classify_question("Compare Figure 4 chart with Table 2 results.")
    assert cmp_intent.question_type == "COMPARISON"
    assert set(cmp_intent.required_modalities) == {"text", "table", "chart", "figure"}


def test_hybrid_lexical_reranker_label_boost():
    reranker = HybridLexicalReranker()
    n1 = RetrievedNode("p1", 0.70, "d1", "doc.pdf", "c1", 1, "text", "General accuracy discussion.")
    n2 = RetrievedNode("p2", 0.65, "d1", "doc.pdf", "c2", 4, "chart", "Figure 4 shows 94.2% accuracy.")

    ranked = reranker.rerank(
        query="What accuracy is in Figure 4?",
        candidates=[n1, n2],
        top_n=2,
        referenced_labels=["Figure 4"],
    )
    assert ranked[0].chunk_id == "c2"


@pytest.mark.asyncio
async def test_adaptive_controller_multi_hop_recovery():
    embedder = LocalHashEmbedder(dimension=384)
    store = VectorStoreService(client=QdrantClient(":memory:"), collection_name="test_adaptive_ctrl")

    items = [
        ("text", 1, "The conclusion states the proposed model outperforms baselines."),
        ("chart", 6, "[CHART on Page 6] Figure 4 accuracy plot reaches 94.2%."),
    ]
    vecs = await embedder.embed_texts([x[2] for x in items])
    nodes = [
        VectorNode(generate_uuid(), v, "t1", "d1", "paper.pdf", f"c_{i}", p, m, txt)
        for i, ((m, p, txt), v) in enumerate(zip(items, vecs))
    ]
    store.upsert_nodes(nodes, dimension=384)

    # Set high relevance_threshold so controller exercises 2nd hop when needed
    controller = AdaptiveRetrievalController(
        embedder=embedder,
        vector_store=store,
        max_iterations=2,
        relevance_threshold=0.95,
    )
    res = await controller.retrieve(
        query="Compare Figure 4 accuracy chart with Table 1.",
        tenant_id="t1",
        document_id="d1",
        top_n=3,
    )
    assert res.intent.question_type == "COMPARISON"
    assert res.iterations == 2
    assert len(res.hop_traces) == 2
    assert any(n.modality == "chart" for n in res.evidence)

