import hashlib
import logging
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import magic
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    UploadFile,
)
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mars.core.db import AsyncSessionLocal, init_db
from mars.core.embeddings import LocalEmbeddingService
from mars.core.llm import LLMAgent
from mars.ingestion.orchestrator import IngestionOrchestrator
from mars.ingestion.models import Document, IngestionStatus
from mars.ingestion.parser import parse_pdf_elements

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

ALLOWED_MIME_TYPES = {"application/pdf"}
UPLOAD_DIR = Path("./storage/raw_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# 1. Local Embedding & Reranking Models
embedding_service = LocalEmbeddingService(
    model_name=os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5"),
    batch_size=32,
    cache_dir="./model_cache",
)

# 2. Generation LLM Clients (Text vs. Vision routing)
text_generator = LLMAgent(client_name="groq")
vision_generator = LLMAgent(client_name="groq")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="Multimodal RAG", lifespan=lifespan)


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session


async def run_ingestion_background(document_id: uuid.UUID, file_path: Path):
    """Background worker with its own isolated AsyncSession."""
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, document_id)
        if not doc:
            return
        try:
            raw_elements = await parse_pdf_elements(file_path)
            doc.page_count = max(
                (e.get("metadata", {}).get("page_number", 1) for e in raw_elements),
                default=1,
            )

            loader = IngestionOrchestrator(
                embed_fn=embedding_service.embed_documents,
                vision_client="groq",
            )
            stats = await loader.ingest_elements(
                session=session,
                document=doc,
                raw_elements=raw_elements,
            )
            logger.info(f"Completed ingestion for {document_id}: {stats}")
        except Exception:
            # Failure status & error_message already recorded inside ingest_elements
            pass


@app.post("/upload")
async def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    x_tenant_id: str = Header(
        default="00000000-0000-0000-0000-000000000001",
        description="Tenant UUID",
    ),
    session: AsyncSession = Depends(get_db),
):
    try:
        tenant_uuid = uuid.UUID(x_tenant_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid X-Tenant-ID UUID")

    # 1. Validate MIME magic bytes
    header_bytes = await file.read(2048)
    detected_mime = magic.from_buffer(header_bytes, mime=True)
    await file.seek(0)

    if detected_mime not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file content detected: {detected_mime}",
        )

    # 2. Stream file to disk while computing SHA-256 hash
    safe_filename = Path(file.filename or "upload.pdf").name
    temp_path = UPLOAD_DIR / f"tmp_{uuid.uuid4().hex}_{safe_filename}"
    sha256 = hashlib.sha256()

    with open(temp_path, "wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            sha256.update(chunk)
            buffer.write(chunk)

    file_hash = sha256.hexdigest()

    # 3. Tenant + file_hash deduplication check
    existing_stmt = select(Document).where(
        Document.tenant_id == tenant_uuid,
        Document.file_hash == file_hash,
    )
    existing_doc = (await session.execute(existing_stmt)).scalar_one_or_none()

    if existing_doc:
        temp_path.unlink(missing_ok=True)
        if existing_doc.status in (IngestionStatus.COMPLETED, IngestionStatus.PROCESSING):
            return {
                "document_id": str(existing_doc.id),
                "status": existing_doc.status.value,
                "filename": existing_doc.file_name,
                "deduplicated": True,
            }
        doc = existing_doc
        doc.status = IngestionStatus.PENDING
        doc.error_message = None
    else:
        doc_id = uuid.uuid4()
        final_rel_uri = f"{tenant_uuid}/{doc_id}/{safe_filename}"
        final_path = UPLOAD_DIR / final_rel_uri
        final_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(temp_path), str(final_path))

        doc = Document(
            id=doc_id,
            tenant_id=tenant_uuid,
            file_name=safe_filename,
            storage_uri=final_rel_uri,
            file_hash=file_hash,
            mime_type=detected_mime,
            status=IngestionStatus.PENDING,
        )
        session.add(doc)

    await session.commit()
    await session.refresh(doc)

    # 4. Schedule non-blocking background ingestion
    background_tasks.add_task(
        run_ingestion_background,
        document_id=doc.id,
        file_path=UPLOAD_DIR / doc.storage_uri,
    )

    return {
        "document_id": str(doc.id),
        "status": doc.status.value,
        "filename": doc.file_name,
        "deduplicated": False,
    }


@app.get("/documents/{document_id}")
async def get_document_status(
    document_id: uuid.UUID,
    x_tenant_id: str = Header(default="00000000-0000-0000-0000-000000000001"),
    session: AsyncSession = Depends(get_db),
):
    """Poll ingestion status (pending -> processing -> completed / failed)."""
    tenant_uuid = uuid.UUID(x_tenant_id)
    stmt = select(Document).where(
        Document.id == document_id,
        Document.tenant_id == tenant_uuid,
    )
    doc = (await session.execute(stmt)).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "document_id": str(doc.id),
        "file_name": doc.file_name,
        "status": doc.status.value,
        "page_count": doc.page_count,
        "error_message": doc.error_message,
    }