import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any, Callable, Awaitable

import tiktoken
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mars.ingestion.chunking import HierarchicalTextChunker
from mars.utility.utils import ImageUtil
from mars.ingestion.models import ChildChunk, Document, IngestionStatus, ModalityType, ParentNode
from mars.utility.visual_ingest import VisualIngest

logger = logging.getLogger(__name__)

ASSET_STORAGE_DIR = Path("./storage/assets")


class IngestionOrchestrator:
    def __init__(
        self,
        embed_fn: Callable[[list[str]], Awaitable[list[list[float]]]],
        vision_client: str = "groq",
    ):
        """
        `embed_fn`: async function taking `list[str]` and returning `list[list[float]]`
                    matching your `ChildChunk.embedding` vector dimension.
        """
        self.embed_fn = embed_fn
        self.text_chunker = HierarchicalTextChunker()
        self.visual_ingest = VisualIngest(vision_client=vision_client)
        self.encoding = tiktoken.get_encoding("o200k_base")

    @staticmethod
    def _annotate_reading_order_and_context(elements: list[dict]) -> list[dict]:
        """
        1. Assigns global `sequence_order` (0..N) across all modalities.
        2. Tracks active `section_path` from `Title` elements.
        3. Attaches preceding/succeeding text snippets to Images and Tables.
        """
        current_section: list[str] = []
        annotated: list[dict] = []

        for idx, el in enumerate(elements):
            el_copy = dict(el)
            el_copy["sequence_order"] = idx
            el_type = el_copy.get("type")
            raw_text = el_copy.get("text", "").strip()

            if el_type == "Title" and raw_text:
                current_section = [raw_text]

            el_copy["section_path"] = list(current_section)
            if el_type in ("Image", "Table"):
                el_copy["normalized_bbox"] = ImageUtil.extract_normalized_bbox(el_copy)

            annotated.append(el_copy)

        # Second pass: attach ~200 chars of surrounding text to visuals for context-aware VLM summaries
        for idx, el in enumerate(annotated):
            if el.get("type") not in ("Image", "Table"):
                continue

            prev_snippets: list[str] = []
            for back in range(idx - 1, max(-1, idx - 4), -1):
                if annotated[back].get("type") not in ("Image", "Table"):
                    txt = annotated[back].get("text", "").strip()
                    if txt:
                        prev_snippets.insert(0, txt)
                if sum(len(s) for s in prev_snippets) > 300:
                    break

            next_snippets: list[str] = []
            for fwd in range(idx + 1, min(len(annotated), idx + 3)):
                if annotated[fwd].get("type") not in ("Image", "Table"):
                    txt = annotated[fwd].get("text", "").strip()
                    if txt:
                        next_snippets.append(txt)
                if sum(len(s) for s in next_snippets) > 200:
                    break

            el["surrounding_context"] = "\n".join(prev_snippets + next_snippets)

        return annotated

    async def _load_existing_phash_cache(
        self, session: AsyncSession, tenant_id: uuid.UUID
    ) -> dict[str, str]:
        """Fetches already-summarized image pHashes for this tenant to skip redundant VLM calls."""
        stmt = (
            select(ParentNode.asset_phash, ChildChunk.search_text)
            .join(ChildChunk, ChildChunk.parent_id == ParentNode.id)
            .where(
                ParentNode.tenant_id == tenant_id,
                ParentNode.modality == ModalityType.IMAGE,
                ParentNode.asset_phash.is_not(None),
            )
        )
        rows = (await session.execute(stmt)).all()
        return {row.asset_phash: row.search_text for row in rows if row.asset_phash}

    async def ingest_elements(
        self,
        session: AsyncSession,
        document: Document,
        raw_elements: list[dict],
    ) -> dict[str, Any]:
        """Executes the full multimodal ingestion pipeline and commits atomically."""
        try:
            document.status = IngestionStatus.PROCESSING
            await session.flush()

            # 1. Global reading order & context enrichment
            elements = self._annotate_reading_order_and_context(raw_elements)

            text_elements = [
                e for e in elements if e.get("type") not in ("Image", "Table")
            ]
            table_elements = [e for e in elements if e.get("type") == "Table"]
            image_elements = [e for e in elements if e.get("type") == "Image"]

            # 2. Image deduplication, boilerplate filtering, & persistent storage
            image_elements = ImageUtil.remove_cropped_duplicates(image_elements)
            image_elements = ImageUtil.filter_boilerplate_and_hash(image_elements)
            image_elements = ImageUtil.save_base64_images(
                image_elements,
                base_storage_dir=ASSET_STORAGE_DIR,
                tenant_id=str(document.tenant_id),
                document_id=str(document.id),
                pop_base64=False,  # Keep base64 until VLM finishes
            )

            # Also persist table crops if Unstructured extracted table images
            table_elements = ImageUtil.save_base64_images(
                table_elements,
                base_storage_dir=ASSET_STORAGE_DIR,
                tenant_id=str(document.tenant_id),
                document_id=str(document.id),
                pop_base64=False,
            )

            # 3. Build Text Parents + Children synchronously (CPU-bound tiktoken)
            text_parents = self.text_chunker.build_text_parents(text_elements)

            # 4. Run Visual (Image + Table) VLM extractions concurrently
            phash_cache = await self._load_existing_phash_cache(session, document.tenant_id)
            image_tasks = [
                self.visual_ingest.process_image(img, phash_cache=phash_cache)
                for img in image_elements
            ]
            table_tasks = [
                self.visual_ingest.process_table(tbl) for tbl in table_elements
            ]

            visual_parents = await asyncio.gather(*(image_tasks + table_tasks))

            # Merge all parents back into global document reading order
            all_parents = sorted(
                text_parents + list(visual_parents),
                key=lambda p: p["sequence_order"],
            )

            # 5. Flatten all child texts for single-batch embedding
            flat_child_texts: list[str] = []
            for parent in all_parents:
                for child_text in parent["children"]:
                    flat_child_texts.append(child_text)

            embeddings = (
                await self.embed_fn(flat_child_texts) if flat_child_texts else []
            )
            emb_cursor = 0

            # 6. Construct ORM objects & persist atomically
            total_children = 0
            for p_data in all_parents:
                content_str = p_data.get("content") or ""
                token_count = p_data.get("token_count") or len(
                    self.encoding.encode(content_str)
                )

                parent_orm = ParentNode(
                    document_id=document.id,
                    tenant_id=document.tenant_id,
                    modality=ModalityType(p_data["modality"]),
                    sequence_order=p_data["sequence_order"],
                    page_start=p_data["page_start"],
                    page_end=p_data["page_end"],
                    section_path=p_data.get("section_path") or [],
                    bbox=p_data.get("bbox"),
                    content=p_data.get("content"),
                    asset_uri=p_data.get("asset_uri"),
                    asset_phash=p_data.get("asset_phash"),
                    token_count=token_count,
                    metadata_=p_data.get("metadata") or {},
                )
                session.add(parent_orm)
                await session.flush()  # Populate parent_orm.id

                for c_idx, child_text in enumerate(p_data["children"]):
                    child_orm = ChildChunk(
                        parent_id=parent_orm.id,
                        document_id=document.id,
                        tenant_id=document.tenant_id,
                        modality=ModalityType(p_data["modality"]),
                        chunk_index=c_idx,
                        search_text=child_text,
                        embedding=embeddings[emb_cursor],
                        metadata_={
                            "file_name": document.file_name,
                            "page_start": p_data["page_start"],
                            "page_end": p_data["page_end"],
                            "section_path": p_data.get("section_path") or [],
                        },
                    )
                    session.add(child_orm)
                    emb_cursor += 1
                    total_children += 1

            document.status = IngestionStatus.COMPLETED
            await session.commit()

            return {
                "document_id": str(document.id),
                "status": document.status.value,
                "parents_created": len(all_parents),
                "children_created": total_children,
            }

        except Exception as exc:
            await session.rollback()
            document.status = IngestionStatus.FAILED
            document.error_message = str(exc)[:2000]
            await session.commit()
            logger.exception(f"Ingestion failed for document {document.id}")
            raise