"""Modular vector store abstraction with ChromaDB and in-memory implementations."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.rag.embeddings import cosine_similarity


@dataclass
class VectorRecord:
    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: dict[str, Any]


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, records: list[VectorRecord]) -> None: ...

    @abstractmethod
    def query(
        self,
        embedding: list[float],
        top_k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]: ...

    @abstractmethod
    def delete_where(self, where: dict[str, Any]) -> None: ...


def _matches_where(meta: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_matches_where(meta, sub) for sub in where["$and"])
    if "$or" in where:
        return any(_matches_where(meta, sub) for sub in where["$or"])
    for key, val in where.items():
        if isinstance(val, dict):
            if "$in" in val and meta.get(key) not in val["$in"]:
                return False
            if "$eq" in val and meta.get(key) != val["$eq"]:
                return False
        else:
            if meta.get(key) != val:
                return False
    return True


class MemoryVectorStore(VectorStore):
    """In-memory vector store for fast unit tests or ephemeral runs."""

    def __init__(self):
        self._records: dict[str, VectorRecord] = {}

    def upsert(self, records: list[VectorRecord]) -> None:
        for r in records:
            self._records[r.id] = r

    def query(
        self,
        embedding: list[float],
        top_k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for r in self._records.values():
            if not _matches_where(r.metadata, where):
                continue
            sim = cosine_similarity(embedding, r.embedding)
            scored.append(RetrievedChunk(id=r.id, text=r.text, score=max(0.0, sim), metadata=r.metadata))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def delete_where(self, where: dict[str, Any]) -> None:
        to_del = [k for k, v in self._records.items() if _matches_where(v.metadata, where)]
        for k in to_del:
            del self._records[k]


class ChromaVectorStore(VectorStore):
    """ChromaDB-backed persistent vector store with lazy client initialization."""

    def __init__(self, persist_dir: str | None = None, collection_name: str = "omniagent_st_chunks"):
        self._persist_dir = persist_dir
        self._collection_name = collection_name
        self._collection = None

    def _get_collection(self):
        if self._collection is None:
            import chromadb

            if self._persist_dir:
                Path(self._persist_dir).mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=self._persist_dir)
            else:
                client = chromadb.EphemeralClient()
            self._collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        clean_metas = []
        for r in records:
            m = {k: v for k, v in r.metadata.items() if v is not None and isinstance(v, (str, int, float, bool))}
            clean_metas.append(m)
        self._get_collection().upsert(
            ids=[r.id for r in records],
            documents=[r.text for r in records],
            embeddings=[r.embedding for r in records],
            metadatas=clean_metas,
        )

    def query(
        self,
        embedding: list[float],
        top_k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        col = self._get_collection()
        count = col.count()
        if count == 0:
            return []
        kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": min(top_k, count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        try:
            res = col.query(**kwargs)
        except Exception:
            return []

        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        out: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            score = max(0.0, 1.0 - float(dist))
            out.append(RetrievedChunk(id=cid, text=doc, score=score, metadata=meta or {}))
        return out

    def delete_where(self, where: dict[str, Any]) -> None:
        try:
            self._get_collection().delete(where=where)
        except Exception:
            pass
