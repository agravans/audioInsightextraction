"""Embedding adapters — SentenceTransformersAdapter, OllamaEmbedAdapter."""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from app.adapters.base import BaseEmbedAdapter
from app.core.settings import get_settings

logger = logging.getLogger(__name__)


class SentenceTransformersAdapter(BaseEmbedAdapter):
    """Local sentence-transformers embeddings."""

    def __init__(self, model_name: Optional[str] = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def dims(self) -> int:
        model_dims = {
            "all-MiniLM-L6-v2": 384,
            "all-mpnet-base-v2": 768,
            "all-MiniLM-L12-v2": 384,
        }
        return model_dims.get(self._model_name, 384)

    @property
    def model_id(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "local"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = await asyncio.get_event_loop().run_in_executor(None, self._load_model)

        def _encode(texts_batch):
            embeddings = model.encode(texts_batch, show_progress_bar=False, batch_size=32)
            return embeddings.tolist()

        return await asyncio.get_event_loop().run_in_executor(None, _encode, texts)


class OllamaEmbedAdapter(BaseEmbedAdapter):
    """Ollama embeddings adapter."""

    def __init__(self, model: Optional[str] = None):
        settings = get_settings()
        self._model = model or settings.ollama_default_embed_model
        self._base_url = settings.ollama_base_url

    @property
    def dims(self) -> int:
        model_dims = {
            "nomic-embed-text": 768,
            "mxbai-embed-large": 1024,
            "all-minilm": 384,
        }
        return model_dims.get(self._model, 768)

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "ollama"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        import httpx

        embeddings = []
        async with httpx.AsyncClient(base_url=self._base_url, timeout=30) as client:
            for text in texts:
                resp = await client.post(
                    "/api/embed",
                    json={"model": self._model, "input": text},
                )
                resp.raise_for_status()
                data = resp.json()
                # Ollama returns {"embeddings": [[...]]}
                emb = data.get("embeddings", [[]])[0]
                embeddings.append(emb)

        return embeddings
