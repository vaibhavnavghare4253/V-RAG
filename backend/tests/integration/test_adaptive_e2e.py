import io
import pymupdf
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.models.trace import RetrievalTrace


def _make_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 50), "Introduction: AdaptiveDocAI routes queries dynamically.")

    p2 = doc.new_page()
    p2.draw_rect(pymupdf.Rect(80, 100, 400, 320), color=(0, 0, 1), width=1.5)
    p2.draw_line((100, 280), (380, 140), color=(1, 0, 0), width=2)
    p2.insert_text((80, 340), "Figure 4: Accuracy comparison chart showing 94.2%.")
    return doc.tobytes()


@pytest.mark.asyncio
async def test_e2e_adaptive_and_baseline_c_modes(client: AsyncClient, test_db, test_user_and_token):
    headers = test_user_and_token["headers"]
    files = {"file": ("adaptive_test.pdf", io.BytesIO(_make_pdf()), "application/pdf")}
    up_res = await client.post("/api/v1/documents/upload", headers=headers, files=files)
    assert up_res.status_code == 202
    doc_id = up_res.json()["document_id"]

    # 1. Adaptive mode on chart query
    q_adaptive = await client.post(
        "/api/v1/chat/query",
        headers=headers,
        json={
            "document_id": doc_id,
            "query": "What accuracy does Figure 4 chart show?",
            "rag_mode": "adaptive",
        },
    )
    assert q_adaptive.status_code == 200
    data_a = q_adaptive.json()
    assert data_a["diagnostics"]["mode"] == "adaptive_multimodal_rag"
    assert data_a["diagnostics"]["intent_category"] == "CHART"
    assert "chart" in data_a["diagnostics"]["selected_modalities"]

    trace_a = (
        await test_db.execute(select(RetrievalTrace).where(RetrievalTrace.message_id == data_a["message_id"]))
    ).scalar_one()
    assert trace_a.intent_category == "CHART"

    # 2. Baseline C mode on text query
    q_c = await client.post(
        "/api/v1/chat/query",
        headers=headers,
        json={
            "document_id": doc_id,
            "query": "Explain how AdaptiveDocAI routes queries.",
            "rag_mode": "baseline_c",
        },
    )
    assert q_c.status_code == 200
    data_c = q_c.json()
    assert data_c["diagnostics"]["mode"] == "baseline_c_adaptive_rag"
    assert data_c["diagnostics"]["intent_category"] == "TEXT"
    assert data_c["diagnostics"]["selected_modalities"] == ["text"]

