import pymupdf
import pytest
from qdrant_client import QdrantClient

from app.ingestion.ocr_engine import NoOpOCREngine
from app.ingestion.table_extractor import extract_tables_from_pdf
from app.ingestion.visual_extractor import extract_visual_assets_from_pdf
from app.ingestion.vlm_descriptor import MockVLMDescriptor
from app.retrieval.embedder import LocalHashEmbedder
from app.retrieval.sparse import BM25SparseEncoder
from app.services.vector_store import VectorNode, VectorStoreService


def _make_multimodal_pdf() -> bytes:
    doc = pymupdf.open()

    # Page 1: Drawn bordered table
    p1 = doc.new_page()
    p1.insert_text((50, 40), "Table 1: Model Accuracy Comparison")
    # Draw 3x2 grid
    cols = [50, 200, 350]
    rows = [60, 90, 120, 150]
    for r in range(len(rows) - 1):
        for c in range(len(cols) - 1):
            p1.draw_rect(pymupdf.Rect(cols[c], rows[r], cols[c + 1], rows[r + 1]))
    p1.insert_text((60, 80), "Model")
    p1.insert_text((210, 80), "DocVQA")
    p1.insert_text((60, 110), "Baseline A")
    p1.insert_text((210, 110), "68.4%")
    p1.insert_text((60, 140), "Proposed")
    p1.insert_text((210, 140), "94.2%")

    # Page 2: Drawn vector chart with caption
    p2 = doc.new_page()
    chart_box = pymupdf.Rect(80, 100, 400, 320)
    p2.draw_rect(chart_box, color=(0, 0, 1), width=1.5)
    p2.draw_line((100, 280), (380, 140), color=(1, 0, 0), width=2)
    p2.insert_text((80, 340), "Figure 4: Accuracy comparison chart across training epochs.")

    return doc.tobytes()


def test_table_and_visual_extraction():
    pdf_bytes = _make_multimodal_pdf()

    tables = extract_tables_from_pdf(pdf_bytes)
    assert len(tables) >= 1
    assert tables[0].page_number == 1
    assert "Proposed" in tables[0].markdown
    assert "DocVQA" in tables[0].markdown
    assert tables[0].bounding_box["x1"] > tables[0].bounding_box["x0"]

    page_renders, visuals = extract_visual_assets_from_pdf(pdf_bytes)
    assert 1 in page_renders and 2 in page_renders
    assert page_renders[1].startswith(b"\x89PNG")
    assert any(v.page_number == 2 and v.asset_type == "chart" for v in visuals)


@pytest.mark.asyncio
async def test_bm25_sparse_and_hybrid_search():
    encoder = BM25SparseEncoder()
    ids, weights = encoder.encode("Figure 4 accuracy chart 94.2%")
    assert len(ids) == len(weights) and len(ids) > 0
    assert encoder.score_pair("Figure 4 accuracy", "Figure 4 accuracy chart shows 94.2%") > 0.5

    store = VectorStoreService(client=QdrantClient(":memory:"), collection_name="test_mm_hybrid")
    embedder = LocalHashEmbedder(dimension=384)
    texts = [
        "Introduction to document parsing.",
        "| Model | Accuracy |\n| Proposed | 94.2% |",
        "[CHART on Page 2] Figure 4 accuracy comparison chart.",
    ]
    vecs = await embedder.embed_texts(texts)
    nodes = [
        VectorNode("11111111-1111-1111-1111-111111111111", vecs[0], "t1", "d1", "doc.pdf", "c0", 1, "text", texts[0]),
        VectorNode("22222222-2222-2222-2222-222222222222", vecs[1], "t1", "d1", "doc.pdf", "c1", 1, "table", texts[1], "a1"),
        VectorNode("33333333-3333-3333-3333-333333333333", vecs[2], "t1", "d1", "doc.pdf", "c2", 2, "chart", texts[2], "a2"),
    ]
    store.upsert_nodes(nodes, dimension=384)

    q = "Figure 4 accuracy comparison chart"
    q_vec = await embedder.embed_query(q)
    hits = store.hybrid_search(q, q_vec, tenant_id="t1", modalities=["text", "table", "chart", "figure"], top_k=3)
    assert len(hits) == 3
    assert hits[0].modality == "chart"


@pytest.mark.asyncio
async def test_mock_vlm_and_noop_ocr():
    vlm = MockVLMDescriptor()
    desc = await vlm.describe_image(b"pngbytes", "chart", "Figure 4: Accuracy", page_number=4)
    assert "CHART on Page 4" in desc
    assert "Figure 4: Accuracy" in desc

    ocr = NoOpOCREngine()
    assert ocr.extract_text(b"pngbytes") == ""

