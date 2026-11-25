import io
import pymupdf
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.models.trace import RetrievalTrace


def _make_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 50), "AdaptiveDocAI achieves 94.2% accuracy on DocVQA using multimodal retrieval.")
    return doc.tobytes()


@pytest.mark.asyncio
async def test_e2e_proposed_answer_and_abstention(client: AsyncClient, test_db, test_user_and_token):
    headers = test_user_and_token["headers"]
    files = {"file": ("uncertainty_paper.pdf", io.BytesIO(_make_pdf()), "application/pdf")}
    up_res = await client.post("/api/v1/documents/upload", headers=headers, files=files)
    assert up_res.status_code == 202
    doc_id = up_res.json()["document_id"]

    # 1. Answerable question -> ANSWER with 4-factor breakdown
    q_ans = await client.post(
        "/api/v1/chat/query",
        headers=headers,
        json={
            "document_id": doc_id,
            "query": "What accuracy does AdaptiveDocAI achieve on DocVQA?",
            "rag_mode": "proposed",
        },
    )
    assert q_ans.status_code == 200
    d_ans = q_ans.json()
    assert d_ans["decision"] == "ANSWER"
    assert d_ans["uncertainty_score"] < 0.65
    assert len(d_ans["citations"]) >= 1
    bd = d_ans["diagnostics"]["uncertainty_breakdown"]
    assert all(k in bd for k in ("R", "E", "C", "M", "U", "confidence"))

    # 2. Unanswerable / missing-modality question -> ABSTAIN
    q_abs = await client.post(
        "/api/v1/chat/query",
        headers=headers,
        json={
            "document_id": doc_id,
            "query": "What is the quarterly revenue of Tesla in Table 9 for 2029?",
            "rag_mode": "proposed",
        },
    )
    assert q_abs.status_code == 200
    d_abs = q_abs.json()
    assert d_abs["decision"] == "ABSTAIN"
    assert d_abs["uncertainty_score"] >= 0.65
    assert d_abs["citations"] == []
    assert "could not reliably establish" in d_abs["answer"].lower()

    trace_abs = (
        await test_db.execute(select(RetrievalTrace).where(RetrievalTrace.message_id == d_abs["message_id"]))
    ).scalar_one()
    assert trace_abs.uncertainty_breakdown["U"] >= 0.65

