from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.database import AsyncSessionLocal
from app.ingestion.chunker import chunk_pages
from app.ingestion.ocr_engine import BaseOCREngine, get_ocr_engine
from app.ingestion.table_extractor import extract_tables_from_pdf
from app.ingestion.text_extractor import extract_text_from_pdf
from app.ingestion.visual_extractor import extract_visual_assets_from_pdf
from app.ingestion.vlm_descriptor import BaseVLMDescriptor, get_vlm_descriptor
from app.models.base import generate_uuid
from app.models.document import (
    AssetType,
    Document,
    DocumentAsset,
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
    IngestionJob,
    JobStatus,
)
from app.retrieval.embedder import BaseEmbedder, get_embedder
from app.services.storage import StorageService, get_storage_service
from app.services.vector_store import VectorNode, VectorStoreService, get_vector_store


async def _update_job_stage(
    db: AsyncSession,
    job: IngestionJob,
    stage: int,
    stage_name: str,
    status: JobStatus = JobStatus.PROCESSING,
) -> None:
    job.status = status
    job.current_stage = stage
    job.stage_name = stage_name
    await db.commit()


async def run_multimodal_ingestion_pipeline(
    document_id: str,
    job_id: str,
    session_factory: Optional[async_sessionmaker[AsyncSession]] = None,
    storage: Optional[StorageService] = None,
    vector_store: Optional[VectorStoreService] = None,
    embedder: Optional[BaseEmbedder] = None,
    ocr_engine: Optional[BaseOCREngine] = None,
    vlm_descriptor: Optional[BaseVLMDescriptor] = None,
) -> None:
    """Execute Phase 3 multimodal PDF ingestion pipeline:
    1. Load PDF bytes
    2. Extract page text + render pages + OCR fallback for scanned pages
    3. Extract structured tables
    4. Extract cropped figures/charts + generate VLM visual descriptions
    5. Chunk text and assemble multimodal nodes
    6. Generate embeddings and index in Qdrant
    """
    factory = session_factory or AsyncSessionLocal
    storage_svc = storage or get_storage_service()
    vec_store = vector_store or get_vector_store()
    emb = embedder or get_embedder()
    ocr = ocr_engine or get_ocr_engine()
    vlm = vlm_descriptor or get_vlm_descriptor()

    async with factory() as db:
        doc = (await db.execute(select(Document).where(Document.id == document_id))).scalar_one_or_none()
        job = (await db.execute(select(IngestionJob).where(IngestionJob.id == job_id))).scalar_one_or_none()
        if not doc or not job:
            return

        try:
            job.started_at = datetime.now(timezone.utc).isoformat()
            doc.status = DocumentStatus.PROCESSING
            await _update_job_stage(db, job, 1, "Reading PDF from storage")

            pdf_bytes = await storage_svc.get_file(doc.storage_path)

            await _update_job_stage(db, job, 2, "Extracting text, page renders, and OCR")
            pages = extract_text_from_pdf(pdf_bytes)
            page_renders, visual_assets = extract_visual_assets_from_pdf(pdf_bytes)
            doc.page_count = len(pages)

            page_id_by_num: Dict[int, str] = {}
            for p in pages:
                render_path: Optional[str] = None
                if p.page_number in page_renders:
                    render_path = f"pages/{doc.organization_id}/{doc.id}/p{p.page_number}.png"
                    await storage_svc.save_file(
                        page_renders[p.page_number],
                        render_path,
                        content_type="image/png",
                    )
                    # OCR fallback for scanned / low-text pages
                    if len(p.text.strip()) < 50:
                        ocr_text = ocr.extract_text(page_renders[p.page_number])
                        if ocr_text:
                            p.text = (p.text + "\n" + ocr_text).strip()

                page_id = generate_uuid()
                page_id_by_num[p.page_number] = page_id
                db.add(
                    DocumentPage(
                        id=page_id,
                        document_id=doc.id,
                        page_number=p.page_number,
                        width_pt=p.width_pt,
                        height_pt=p.height_pt,
                        rendered_storage_path=render_path,
                    )
                )

            await _update_job_stage(db, job, 3, "Extracting tables and visual assets")
            tables = extract_tables_from_pdf(pdf_bytes)

            # Pending items to embed and index: (chunk_id, page_number, chunk_index, modality, content, asset_id, bbox)
            index_items: List[Tuple[str, int, int, str, str, Optional[str], Optional[Dict[str, float]]]] = []
            next_chunk_idx = 0

            for tbl in tables:
                asset_id = generate_uuid()
                chunk_id = generate_uuid()
                db.add(
                    DocumentAsset(
                        id=asset_id,
                        document_id=doc.id,
                        page_id=page_id_by_num.get(tbl.page_number),
                        asset_type=AssetType.TABLE,
                        bounding_box=tbl.bounding_box,
                        extracted_content=tbl.markdown,
                        asset_metadata={"rows": tbl.rows, "table_index": tbl.table_index},
                    )
                )
                index_items.append(
                    (chunk_id, tbl.page_number, next_chunk_idx, "table", tbl.markdown, asset_id, tbl.bounding_box)
                )
                next_chunk_idx += 1

            await _update_job_stage(db, job, 4, "Describing figures and charts with VLM")
            for vis in visual_assets:
                asset_id = generate_uuid()
                chunk_id = generate_uuid()
                asset_path = f"assets/{doc.organization_id}/{doc.id}/p{vis.page_number}_{vis.asset_index}.png"
                await storage_svc.save_file(vis.image_bytes, asset_path, content_type="image/png")

                vlm_desc = await vlm.describe_image(
                    image_bytes=vis.image_bytes,
                    asset_type=vis.asset_type,
                    nearby_text=vis.nearby_text,
                    page_number=vis.page_number,
                )
                mapped_type = AssetType.CHART if vis.asset_type == "chart" else AssetType.FIGURE
                db.add(
                    DocumentAsset(
                        id=asset_id,
                        document_id=doc.id,
                        page_id=page_id_by_num.get(vis.page_number),
                        asset_type=mapped_type,
                        bounding_box=vis.bounding_box,
                        storage_path=asset_path,
                        extracted_content=vis.nearby_text or None,
                        visual_description=vlm_desc,
                    )
                )
                index_items.append(
                    (chunk_id, vis.page_number, next_chunk_idx, vis.asset_type, vlm_desc, asset_id, vis.bounding_box)
                )
                next_chunk_idx += 1

            await _update_job_stage(db, job, 5, "Chunking narrative text and generating embeddings")
            text_chunks = chunk_pages(pages, chunk_size_tokens=512, overlap_tokens=64)
            for tc in text_chunks:
                chunk_id = generate_uuid()
                index_items.append(
                    (chunk_id, tc.page_number, next_chunk_idx, "text", tc.content, None, None)
                )
                next_chunk_idx += 1

            vectors = await emb.embed_texts([item[4] for item in index_items]) if index_items else []

            await _update_job_stage(db, job, 6, "Indexing multimodal vectors in Qdrant")
            vector_nodes: List[VectorNode] = []
            for (chunk_id, page_num, c_idx, modality, content, asset_id, bbox), vec in zip(index_items, vectors):
                point_id = generate_uuid()
                db.add(
                    DocumentChunk(
                        id=chunk_id,
                        document_id=doc.id,
                        asset_id=asset_id,
                        page_number=page_num,
                        chunk_index=c_idx,
                        content=content,
                        token_count=len(content.split()),
                        qdrant_point_id=point_id,
                    )
                )
                vector_nodes.append(
                    VectorNode(
                        point_id=point_id,
                        vector=vec,
                        tenant_id=doc.organization_id,
                        document_id=doc.id,
                        document_name=doc.filename,
                        chunk_id=chunk_id,
                        page_number=page_num,
                        modality=modality,
                        content=content,
                        asset_id=asset_id,
                        bounding_box=bbox,
                    )
                )

            if vector_nodes:
                vec_store.upsert_nodes(vector_nodes, dimension=emb.dimension)

            doc.status = DocumentStatus.INDEXED
            job.completed_at = datetime.now(timezone.utc).isoformat()
            await _update_job_stage(db, job, 6, "Completed", status=JobStatus.COMPLETED)

        except Exception as exc:
            doc.status = DocumentStatus.FAILED
            doc.error_message = str(exc)
            job.status = JobStatus.FAILED
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc).isoformat()
            await db.commit()


# Backward-compatible alias for Phase 2 callers
run_text_ingestion_pipeline = run_multimodal_ingestion_pipeline
