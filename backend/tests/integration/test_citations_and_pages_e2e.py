import io
import pymupdf
import pytest
from httpx import AsyncClient

from app.core.security import create_access_token, get_password_hash
from app.models.user import Organization, User, UserRole


def _build_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 50), "Page 1: AdaptiveDocAI achieves 94.2% accuracy on DocVQA.")
    return doc.tobytes()


@pytest.mark.asyncio
async def test_page_preview_image_and_claim_mappings(client: AsyncClient, test_db, test_user_and_token):
    headers = test_user_and_token["headers"]
    files = {"file": ("preview_paper.pdf", io.BytesIO(_build_pdf()), "application/pdf")}
    up_res = await client.post("/api/v1/documents/upload", headers=headers, files=files)
    assert up_res.status_code == 202
    doc_id = up_res.json()["document_id"]

    # Fetch rendered page 1 preview
    page_res = await client.get(f"/api/v1/documents/{doc_id}/pages/1/image", headers=headers)
    assert page_res.status_code == 200
    assert page_res.headers["content-type"] == "image/png"
    assert page_res.content.startswith(b"\x89PNG")

    # Query with proposed mode -> check claim_mappings in diagnostics
    q_res = await client.post(
        "/api/v1/chat/query",
        headers=headers,
        json={
            "document_id": doc_id,
            "query": "What accuracy does AdaptiveDocAI achieve on DocVQA?",
            "rag_mode": "proposed",
        },
    )
    assert q_res.status_code == 200
    diag = q_res.json()["diagnostics"]
    assert isinstance(diag.get("claim_mappings"), list)
    assert len(diag["claim_mappings"]) >= 1
    assert diag["claim_mappings"][0]["page_number"] == 1

    # Tenant isolation on page preview endpoint
    org2 = Organization(name="Unauthorized Org", tier="standard")
    test_db.add(org2)
    await test_db.flush()
    user2 = User(
        organization_id=org2.id,
        email="unauth@org.com",
        hashed_password=get_password_hash("Pass1234!"),
        role=UserRole.ADMIN,
        is_active=True,
    )
    test_db.add(user2)
    await test_db.commit()
    token2 = create_access_token(subject=user2.id, extra_claims={"org_id": org2.id, "role": "admin"})
    leak_res = await client.get(
        f"/api/v1/documents/{doc_id}/pages/1/image",
        headers={"Authorization": f"Bearer {token2}"},
    )
    assert leak_res.status_code == 404

