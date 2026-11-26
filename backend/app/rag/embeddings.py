"""Embedding provider with OpenAI-compatible API and genuine SentenceTransformers local embeddings."""
import logging
import math
from functools import lru_cache

import httpx

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _get_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    logger.info("Loading local SentenceTransformer model: %s", model_name)
    return SentenceTransformer(model_name)


def local_embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> list[list[float]]:
    if not texts:
        return []
    model = _get_sentence_transformer(model_name)
    vectors = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    return [v.tolist() for v in vectors]


def local_embed_text(text: str, model_name: str = "all-MiniLM-L6-v2", dim: int | None = None) -> list[float]:
    return local_embed_texts([text], model_name=model_name)[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class EmbeddingService:
    def __init__(
        self,
        provider: str = "local",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        local_model: str = "all-MiniLM-L6-v2",
        local_dim: int = 384,
    ):
        self.provider = provider
        self.api_key = api_key
        self.base_url = base_url or "https://api.openai.com/v1"
        self.model = model
        self.local_model = local_model
        self.local_dim = local_dim

    @property
    def use_remote(self) -> bool:
        return self.provider == "openai" and bool(self.api_key)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.use_remote:
            return local_embed_texts(texts, model_name=self.local_model)

        url = f"{self.base_url.rstrip('/')}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        results: list[list[float]] = []
        async with httpx.AsyncClient(timeout=60.0) as client:
            for i in range(0, len(texts), 64):
                batch = [t[:8000] for t in texts[i : i + 64]]
                resp = await client.post(url, headers=headers, json={"model": self.model, "input": batch})
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda d: d["index"])
                results.extend([d["embedding"] for d in data])
        return results

    async def embed_query(self, query: str) -> list[float]:
        vecs = await self.embed_texts([query])
        return vecs[0]
