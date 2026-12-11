import asyncio
import os
from typing import List

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# Registry of popular local models and their exact output dimensions
LOCAL_MODEL_DIMS = {
    "BAAI/bge-small-en-v1.5": 384,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "sentence-transformers/all-mpnet-base-v2": 768,
    "nomic-ai/nomic-embed-text-v1.5": 768,
    "nomic-ai/modernbert-embed-base": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "BAAI/bge-m3": 1024,
    "mixedbread-ai/mxbai-embed-large-v1": 1024,
    "Qwen/Qwen3-Embedding-0.6B": 1024,
}


class LocalEmbeddingService:
    """
    Downloads and runs Hugging Face / ONNX embedding models locally in Python.
    Supports `sentence-transformers` (PyTorch/CUDA) and `fastembed` (ONNX Runtime).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        batch_size: int = 32,
        device: str | None = None,  # e.g., "cuda", "cpu", or None for auto-detect
        cache_dir: str | None = "./model_cache",
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.expected_dim = LOCAL_MODEL_DIMS.get(model_name)

        self._model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=cache_dir,
            trust_remote_code=True,
        )
        self.expected_dim = self._model.get_embedding_dimension()

    def _encode_sync(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        if not texts:
            return []

        # Models like BGE/E5/Qwen benefit from query prompt instructions if supported
        prompt_name = "query" if (is_query and "query" in getattr(self._model, "prompts", {})) else None
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,  # Crucial for pgvector cosine_distance (<=>)
            prompt_name=prompt_name,
            show_progress_bar=False,
        )
        return vectors.tolist()

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Non-blocking batch embedding for ChildChunk ingestion."""
        return await asyncio.to_thread(self._encode_sync, texts, False)

    async def embed_query(self, query: str) -> List[float]:
        """Non-blocking single-query embedding for hybrid retrieval."""
        vectors = await asyncio.to_thread(self._encode_sync, [query], True)
        return vectors[0]