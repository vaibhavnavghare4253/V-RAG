from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.v1.router import api_v1_router
from app.core.config import settings
from app.core.database import AsyncSessionLocal, init_db
from app.core.rate_limit import RateLimitMiddleware
from app.core.telemetry import RequestTelemetryMiddleware
from app.services.vector_store import get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version="0.1.0",
    description="Adaptive Multimodal RAG with Uncertainty Awareness",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware stack: Telemetry -> Rate Limiting -> CORS
app.add_middleware(RequestTelemetryMiddleware)
app.add_middleware(
    RateLimitMiddleware,
    requests_per_minute=settings.RATE_LIMIT_RPM,
    enabled=settings.RATE_LIMIT_ENABLED,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API v1 Router
app.include_router(api_v1_router, prefix=settings.API_V1_STR)


@app.get("/health/live", tags=["Health"])
async def liveness_check():
    """Liveness probe indicating the service is running."""
    return {"status": "ok", "service": settings.PROJECT_NAME}


@app.get("/health/ready", tags=["Health"])
async def readiness_check():
    """Readiness probe verifying database and vector store connectivity."""
    db_ok = False
    qdrant_ok = False
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    try:
        vec_store = get_vector_store()
        vec_store.client.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False

    overall_ok = db_ok and qdrant_ok
    payload = {
        "status": "ready" if overall_ok else "degraded",
        "service": settings.PROJECT_NAME,
        "environment": settings.ENVIRONMENT,
        "storage_backend": settings.STORAGE_BACKEND,
        "dependencies": {
            "database": "ok" if db_ok else "unavailable",
            "qdrant": "ok" if qdrant_ok else "unavailable",
        },
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if overall_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )


@app.get("/", tags=["Root"])
async def root():
    return {
        "project": settings.PROJECT_NAME,
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health/ready",
    }
