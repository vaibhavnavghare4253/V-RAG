import asyncio

from app.ingestion.pipeline import run_multimodal_ingestion_pipeline
from app.workers.celery_app import celery_app


@celery_app.task(
    name="adaptivedocai.ingest_document",
    bind=True,
    max_retries=3,
    default_retry_delay=10,
)
def ingest_document_task(self, document_id: str, job_id: str) -> dict:
    """Celery task executing the multimodal PDF ingestion pipeline with retries."""
    try:
        asyncio.run(run_multimodal_ingestion_pipeline(document_id=document_id, job_id=job_id))
        return {"status": "completed", "document_id": document_id, "job_id": job_id}
    except Exception as exc:
        raise self.retry(exc=exc)

