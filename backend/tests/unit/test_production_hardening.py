from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

from app.core.rate_limit import RateLimitMiddleware
from app.workers.celery_app import celery_app


@pytest.mark.asyncio
async def test_health_and_request_id_headers(client: AsyncClient):
    live_res = await client.get("/health/live")
    assert live_res.status_code == 200
    assert live_res.json()["status"] == "ok"
    assert "X-Request-ID" in live_res.headers

    ready_res = await client.get("/health/ready")
    assert ready_res.status_code in (200, 503)
    assert "dependencies" in ready_res.json()


@pytest.mark.asyncio
async def test_rate_limit_middleware_enforces_429():
    mini_app = FastAPI()
    mini_app.add_middleware(RateLimitMiddleware, requests_per_minute=2, enabled=True)

    @mini_app.get("/ping")
    async def ping():
        return {"ok": True}

    async with AsyncClient(transport=ASGITransport(app=mini_app), base_url="http://test") as ac:
        assert (await ac.get("/ping")).status_code == 200
        assert (await ac.get("/ping")).status_code == 200
        blocked = await ac.get("/ping")
        assert blocked.status_code == 429
        assert blocked.headers.get("Retry-After") == "60"


def test_celery_ingestion_task_registered():
    import app.workers.tasks  # noqa: F401

    assert "adaptivedocai.ingest_document" in celery_app.tasks

