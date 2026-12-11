from mars.core.llm import LLMAgent
from langchain.messages import HumanMessage, SystemMessage


from pydantic import BaseModel, Field

class TableExtraction(BaseModel):
    html: str = Field(
        description="Clean semantic HTML representation of the table using <table>, <thead>, <tbody>, <tr>, <th>, and <td>."
    )
    summary: str = Field(
        description="A dense 3-6 sentence natural-language summary of the table's topic, headers, units, and key trends for vector search."
    )



class TableIngest:
    def __init__(self):
        self.table_extraction_system_prompt = """
You are an expert document data extraction and indexing assistant. Analyze the provided image of a table and extract its contents into a strict JSON object with two keys: `html` and `summary`.

### 1. `html` Extraction Rules
- Transcribe the entire table accurately into clean, semantic HTML (`<table>`, `<thead>`, `<tbody>`, `<tr>`, `<th>`, `<td>`) with proper table layout.
- Preserve exact numbers, currency symbols, units, percentages, negative signs, and footnotes/markers verbatim. Do not round, calculate, or alter any values.
- Use `rowspan` and `colspan` attributes accurately whenever cells or headers are merged.
- Represent visually empty cells as `<td></td>`. Do not shift data across columns.
- Omit all inline CSS, `style`, `class`, or `width` attributes to keep the markup clean.

### 2. `summary` Rules (Optimized for Vector Search)
- Write a dense, factual, natural-language summary (3–6 sentences) describing what the table shows so a semantic search engine can retrieve it accurately.
- Explicitly state:
  1. The table's main topic, title, or purpose (inferring from headers/context if no explicit title is visible).
  2. All column headers, row categories, entities, time periods, and units of measurement (e.g., "in $ millions", "%").
  3. Notable trends, totals, minimums/maximums, or key takeaways present in the data.
- Write in plain prose without HTML tags, Markdown tables, or bullet points.

### Output Format
Return ONLY valid JSON matching this exact schema, with no surrounding markdown code blocks or commentary:
{
  "html": "<table>...</table>",
  "summary": "..."
}
"""
        self.llm_agent = LLMAgent()

    def extract_table_with_base64(self, items:list[dict], file_id:str):

        tables = []
        for idx, item in enumerate(items):
            table = {}
            metadata = item.get("metadata", {})
            messages = [
                SystemMessage(content=self.table_extraction_system_prompt),
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Extract the HTML and embedding summary from this table image."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{metadata["image_mime_type"]};base64,{metadata["image_base64"]}"
                            }
                        }
                    ]
                )
            ]

            result: TableExtraction = self.llm_agent.invoke(messages, schema=TableExtraction)

            table["file_id"] = file_id
            table["table_number_in_pdf"] = idx
            table["page_number"] = metadata.get("page_number")
            table["filename"] = metadata.get("filename")
            table["last_modified"] = metadata.get("last_modified")
            table["text"] = {"table_summary": result.summary, "table_html": result.html}
            tables.append(table)

        return tables

