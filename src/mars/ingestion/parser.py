import asyncio
from pathlib import Path
from typing import Any, List

from unstructured.partition.pdf import partition_pdf


def _sync_partition_pdf(file_path: Path) -> List[dict[str, Any]]:
    elements = partition_pdf(
        filename=str(file_path),
        strategy="hi_res",
        extract_images_in_pdf=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_to_payload=True,  # Populates metadata.image_base64 & image_mime_type
        infer_table_structure=True,
    )
    return [el.to_dict() for el in elements]


async def parse_pdf_elements(file_path: Path) -> List[dict[str, Any]]:
    """Non-blocking wrapper around Unstructured hi_res PDF partitioning."""
    return await asyncio.to_thread(_sync_partition_pdf, file_path)