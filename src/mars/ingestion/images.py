from mars.core.llm import LLMAgent
from langchain.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


class ImageExtraction(BaseModel):
    summary: str = Field(
        description="A dense 3-6 sentence natural-language summary of the image's content, visible text, visual elements, and key insights for vector search."
    )


class ImageIngest:
    def __init__(self):
        self.image_extraction_system_prompt = """
You are an expert document visual analysis and indexing assistant. Analyze the provided image and extract its contents into a strict JSON object with a single key: `summary`.

### `summary` Rules (Optimized for Vector Search)
- Write a dense, factual, natural-language summary (3–6 sentences) describing what the image shows so a semantic search engine can retrieve it accurately.
- Explicitly state:
  1. The image's main subject, type (e.g., chart, diagram, photograph, flowchart, screenshot), and overall purpose.
  2. All visible text, labels, titles, legends, axes, entities, time periods, and units of measurement.
  3. Key visual relationships, data trends, processes, or notable takeaways depicted in the image.
- Write in plain prose without HTML tags, Markdown formatting, or bullet points.

### Output Format
Return ONLY valid JSON matching this exact schema, with no surrounding markdown code blocks or commentary:
{
  "summary": "..."
}
"""
        self.llm_agent = LLMAgent()

    def extract_image_with_base64(self, items: list[dict], file_id: str) -> list[dict]:
        images = []
        for idx, item in enumerate(items):
            image_data = {}
            metadata = item.get("metadata", {})
            messages = [
                SystemMessage(content=self.image_extraction_system_prompt),
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Extract the embedding summary from this image."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{metadata['image_mime_type']};base64,{metadata['image_base64']}"
                            }
                        }
                    ]
                )
            ]

            result: ImageExtraction = self.llm_agent.invoke(messages, schema=ImageExtraction)

            image_data["file_id"] = file_id
            image_data["image_number_in_pdf"] = idx
            image_data["page_number"] = metadata.get("page_number")
            image_data["filename"] = metadata.get("filename")
            image_data["last_modified"] = metadata.get("last_modified")
            image_data["text"] = result.summary
            images.append(image_data)

        return images