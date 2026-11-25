import io
import pymupdf
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.security import create_access_token, get_password_hash
from app.models.trace import RetrievalTrace
from app.models.user import Organization, User, UserRole


def _build_multimodal_pdf_bytes() -> bytes:
    doc = pymupdf.open()

    # Page 1: Narrative + Table
    p1 = doc.new_page()
    p1.insert_text((50, 40), "AdaptiveDocAI Multimodal Benchmark Results")
    cols = [50, 200, 350]
    rows = [60, 90, 120]
    for r in range(len(rows) - 1):
        for c in range(len(cols) - 1):
            p1.draw_rect(pymupdf.Rect(cols[c], rows[r], cols[c + 1], rows[r + 1]))
    p1.insert_text((60, 80), "System")
    p1.insert_text((210, 80), "ChartQA")
    p1.insert_text((60, 110), "Proposed")
    p1.insert_text((210, 110), "88.5%")

    # Page 2: Vector chart
    p2 = doc.new_page()
    p2.draw_rect(pymupdf.Rect(80, 100, 400, 320), color=(0, 0, 1), width=1.5)
    p2.draw_line((100, 280), (380, 140), color=(1, 0, 0), width=2)
    p2.insert_text((80, 340), "Figure 5: Calibration curve across uncertainty thresholds.")

    return doc.tobytes()


@pytest.mark.asyncio
async def test_e2e_multimodal_ingestion_assets_and_baseline_b_query(
    client: AsyncClient,
    test_db,
    test_user_and_token,
):
    headers = test_user_and_token["headers"]
    pdf_bytes = _build_multimodal_pdf_bytes()

    files = {"file": ("mm_benchmark.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    up_res = await client.post("/api/v1/documents/upload", headers=headers, files=files)
    assert up_res.status_code == 202
    doc_id = up_res.json()["document_id"]

    # List extracted assets
    assets_res = await client.get(f"/api/v1/documents/{doc_id}/assets", headers=headers)
    assert assets_res.status_code == 200
    assets = assets_res.json()
    assert len(assets) >= 1
    asset_types = {a["asset_type"] for a in assets}
    assert "table" in asset_types or "chart" in asset_types

    # Fetch cropped image for any visual asset with storage_path
    visual_assets = [a for a in assets if a.get("storage_path")]
    assert len(visual_assets) >= 1
    img_res = await client.get(
        f"/api/v1/documents/{doc_id}/assets/{visual_assets[0]['id']}/image",
        headers=headers,
    )
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/png"
    assert img_res.content.startswith(b"\x89PNG")

    # Query via Baseline B (Fixed Multimodal RAG)
    q_res = await client.post(
        "/api/v1/chat/query",
        headers=headers,
        json={
            "document_id": doc_id,
            "query": "What does Figure 5 calibration curve show?",
            "rag_mode": "baseline_b",
        },
    )
    assert q_res.status_code == 200
    q_data = q_res.json()
    assert q_data["diagnostics"]["mode"] == "baseline_b_fixed_multimodal"
    assert len(q_data["citations"]) >= 1

    trace_stmt = select(RetrievalTrace).where(RetrievalTrace.message_id == q_data["message_id"])
    trace = (await test_db.execute(trace_stmt)).scalar_one_or_none()
    assert trace is not None
    assert trace.intent_category == "MULTIMODAL_BASELINE_B"
    assert set(trace.selected_modalities) == {"text", "table", "chart", "figure"}

    # Verify tenant isolation on asset image endpoint
    org2 = Organization(name="Other Lab", tier="standard")
    test_db.add(org2)
    await test_db.flush()
    user2 = User(
        organization_id=org2.id,
        email="other@lab.org",
        hashed_password=get_password_hash("Pass1234!"),
        role=UserRole.ADMIN,
        is_active=True,
    )
    test_db.add(user2)
    await test_db.commit()
    token2 = create_access_token(subject=user2.id, extra_claims={"org_id": org2.id, "role": "admin"})
    leak_img = await client.get(
        f"/api/v1/documents/{doc_id}/assets/{visual_assets[0]['id']}/image",
        headers={"Authorization": f"Bearer {token2}"},
    )
    assert leak_img.status_code == 404

