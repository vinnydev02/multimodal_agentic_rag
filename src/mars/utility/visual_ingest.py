import asyncio
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from mars.core.llm import LLMAgent


class ImageExtraction(BaseModel):
    summary: str = Field(
        description="A dense 3-6 sentence natural-language summary of the image's content, visible text, visual elements, and key insights for vector search."
    )


class TableExtraction(BaseModel):
    html: str = Field(
        description="Clean semantic HTML representation of the table using <table>, <thead>, <tbody>, <tr>, <th>, and <td>."
    )
    summary: str = Field(
        description="A dense 3-6 sentence natural-language summary of the table's topic, headers, units, and key trends for vector search."
    )


class VisualIngest:
    def __init__(self, vision_client: str = "groq", max_concurrency: int = 4):
        self.llm_agent = LLMAgent(client_name=vision_client)
        self.semaphore = asyncio.Semaphore(max_concurrency)

        self.image_system_prompt = """
You are an expert document visual analysis and indexing assistant. Analyze the provided image along with its document section context and extract its contents into a strict JSON object with a single key: `summary`.

### `summary` Rules (Optimized for Vector Search)
- Write a dense, factual, natural-language summary (3–6 sentences) describing what the image shows so a semantic search engine can retrieve it accurately.
- Incorporate relevant document context (section title, entities, time periods, or units mentioned in the surrounding text) so the summary is self-contained.
- Explicitly state:
  1. The image's main subject, type (e.g., chart, diagram, photograph, flowchart, screenshot), and overall purpose.
  2. All visible text, labels, titles, legends, axes, entities, time periods, and units of measurement.
  3. Key visual relationships, data trends, processes, or notable takeaways depicted in the image.
- Write in plain prose without HTML tags, Markdown formatting, or bullet points.
"""

        self.table_system_prompt = """
You are an expert document data extraction and indexing assistant. Analyze the provided image of a table along with its document section context and extract its contents into a strict JSON object with two keys: `html` and `summary`.

### 1. `html` Extraction Rules
- Transcribe the entire table accurately into clean, semantic HTML (`<table>`, `<thead>`, `<tbody>`, `<tr>`, `<th>`, `<td>`) with proper table layout.
- Preserve exact numbers, currency symbols, units, percentages, negative signs, and footnotes/markers verbatim. Do not round, calculate, or alter any values.
- Use `rowspan` and `colspan` attributes accurately whenever cells or headers are merged.
- Represent visually empty cells as `<td></td>`. Do not shift data across columns.
- Omit all inline CSS, `style`, `class`, or `width` attributes to keep the markup clean.

### 2. `summary` Rules (Optimized for Vector Search)
- Write a dense, factual, natural-language summary (3–6 sentences) describing what the table shows so a semantic search engine can retrieve it accurately.
- Incorporate relevant document context (section title, entities, fiscal periods, or units mentioned in surrounding text) so the summary is self-contained.
- Explicitly state:
  1. The table's main topic, title, or purpose.
  2. All column headers, row categories, entities, time periods, and units of measurement.
  3. Notable trends, totals, minimums/maximums, or key takeaways present in the data.
- Write in plain prose without HTML tags, Markdown tables, or bullet points.
"""

    @staticmethod
    def _build_context_header(item: dict) -> str:
        section_path = item.get("section_path") or []
        surrounding = item.get("surrounding_context", "").strip()
        parts = []
        if section_path:
            parts.append(f"Document Section Hierarchy: {' > '.join(section_path)}")
        if surrounding:
            parts.append(f"Surrounding Document Text:\n{surrounding}")
        return "\n".join(parts)

    async def process_image(
        self,
        item: dict,
        phash_cache: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        meta = item.get("metadata", {})
        phash = meta.get("asset_phash")

        # Reuse existing summary if this exact visual was already summarized in DB/batch
        if phash and phash_cache and phash in phash_cache:
            summary = phash_cache[phash]
        else:
            context_header = self._build_context_header(item)
            user_prompt = (
                f"{context_header}\n\nExtract the embedding summary from this image."
                if context_header
                else "Extract the embedding summary from this image."
            )
            messages = [
                SystemMessage(content=self.image_system_prompt),
                HumanMessage(
                    content=[
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{meta['image_mime_type']};base64,{meta['image_base64']}"
                            },
                        },
                    ]
                ),
            ]
            async with self.semaphore:
                result: ImageExtraction = await self.llm_agent.ainvoke(
                    messages, schema=ImageExtraction
                )
            summary = result.summary
            if phash and phash_cache is not None:
                phash_cache[phash] = summary

        return {
            "modality": "image",
            "sequence_order": item["sequence_order"],
            "page_start": meta.get("page_number", 1),
            "page_end": meta.get("page_number", 1),
            "section_path": item.get("section_path", []),
            "bbox": item.get("normalized_bbox"),
            "content": None,
            "asset_uri": meta.get("asset_uri"),
            "asset_phash": phash,
            "metadata": {
                "element_id": item.get("element_id"),
                "dimensions": meta.get("image_dimensions"),
            },
            "children": [summary],
        }

    async def process_table(self, item: dict) -> dict[str, Any]:
        meta = item.get("metadata", {})
        context_header = self._build_context_header(item)
        user_prompt = (
            f"{context_header}\n\nExtract the HTML and embedding summary from this table image."
            if context_header
            else "Extract the HTML and embedding summary from this table image."
        )

        # Fallback if table wasn't extracted as an image crop by Unstructured
        if meta.get("image_base64"):
            messages = [
                SystemMessage(content=self.table_system_prompt),
                HumanMessage(
                    content=[
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{meta['image_mime_type']};base64,{meta['image_base64']}"
                            },
                        },
                    ]
                ),
            ]
        else:
            raw_html_or_text = meta.get("text_as_html") or item.get("text", "")
            messages = [
                SystemMessage(content=self.table_system_prompt),
                HumanMessage(
                    content=f"{user_prompt}\n\nRaw Table Content:\n{raw_html_or_text}"
                ),
            ]

        async with self.semaphore:
            result: TableExtraction = await self.llm_agent.ainvoke(
                messages, schema=TableExtraction
            )

        return {
            "modality": "table",
            "sequence_order": item["sequence_order"],
            "page_start": meta.get("page_number", 1),
            "page_end": meta.get("page_number", 1),
            "section_path": item.get("section_path", []),
            "bbox": item.get("normalized_bbox"),
            "content": result.html,
            "asset_uri": meta.get("asset_uri"),
            "asset_phash": meta.get("asset_phash"),
            "metadata": {"element_id": item.get("element_id")},
            "children": [result.summary],
        }