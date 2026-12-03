"""
ChromaDB vector storage with per-session isolation.

Every browser session gets its OWN Chroma collection (named after a random
session id), so one visitor can never retrieve another visitor's documents.
Data lives in memory only (EphemeralClient): nothing is written to disk, which
also suits Streamlit Community Cloud. Collections that have been idle for
longer than config.SESSION_TTL_SECONDS are deleted automatically.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

import config
from src.errors import VectorStoreError
from src.text_chunker import Chunk

logger = logging.getLogger(__name__)

_client_lock = threading.Lock()
_client = None
_last_used: dict[str, float] = {}  # collection name -> last access time


def _get_client():
    """Create the shared in-memory Chroma client once per process."""
    global _client
    with _client_lock:
        if _client is None:
            _client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        return _client


@dataclass(eq=False)
class RetrievedChunk:
    """A chunk returned by similarity search."""

    text: str
    doc_name: str
    page_number: int
    chunk_index: int
    score: float  # cosine similarity, 0..1 (higher = more similar)
    cited: bool = False  # set by the RAG pipeline when the answer cites it


class SessionVectorStore:
    """Vector store for ONE user session."""

    def __init__(self, session_id: str, dimension: int = config.EMBEDDING_DIM):
        safe_id = re.sub(r"[^a-zA-Z0-9]", "", session_id or "")
        if len(safe_id) < 8:
            raise VectorStoreError("Invalid session id.", detail="session id too short")
        self.collection_name = f"session_{safe_id}"
        self.dimension = dimension
        self._cleanup_stale()
        self._collection = self._open_collection()

    # -- collection handling ----------------------------------------------------
    def _open_collection(self):
        try:
            collection = _get_client().get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},  # cosine distance
            )
            _last_used[self.collection_name] = time.time()
            return collection
        except Exception as exc:
            raise VectorStoreError(detail=f"{type(exc).__name__}: {exc}") from exc

    def _col(self):
        """Return the collection (re-created if it was cleaned up) and refresh its TTL."""
        self._collection = self._open_collection()
        return self._collection

    def _cleanup_stale(self) -> None:
        """Delete collections of sessions that have been idle for too long."""
        cutoff = time.time() - config.SESSION_TTL_SECONDS
        for name, last in list(_last_used.items()):
            if last < cutoff and name != self.collection_name:
                try:
                    _get_client().delete_collection(name)
                except Exception:
                    pass
                _last_used.pop(name, None)

    # -- write --------------------------------------------------------------------
    def has_document(self, doc_hash: str) -> bool:
        try:
            found = self._col().get(where={"doc_hash": doc_hash}, limit=1, include=[])
            return bool(found["ids"])
        except Exception as exc:
            raise VectorStoreError(detail=f"{type(exc).__name__}: {exc}") from exc

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Insert chunks with their embeddings and metadata (upsert = no duplicates)."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(detail="chunks/embeddings length mismatch")
        for vector in embeddings:
            if len(vector) != self.dimension:
                raise VectorStoreError(
                    f"Embedding size {len(vector)} does not match the database ({self.dimension}).",
                    detail="dimension mismatch",
                )
        try:
            col = self._col()
            step = 256
            for i in range(0, len(chunks), step):
                part = chunks[i : i + step]
                col.upsert(
                    ids=[c.chunk_id for c in part],
                    embeddings=embeddings[i : i + step],
                    documents=[c.text for c in part],
                    metadatas=[
                        {
                            "doc_name": c.doc_name,
                            "doc_hash": c.doc_hash,
                            "page_number": c.page_number,
                            "chunk_index": c.chunk_index,
                        }
                        for c in part
                    ],
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(detail=f"{type(exc).__name__}: {exc}") from exc

    def remove_document(self, doc_hash: str) -> None:
        try:
            self._col().delete(where={"doc_hash": doc_hash})
        except Exception as exc:
            raise VectorStoreError(detail=f"{type(exc).__name__}: {exc}") from exc

    def clear(self) -> None:
        """Remove every document of this session."""
        try:
            try:
                _get_client().delete_collection(self.collection_name)
            except Exception:
                pass
            self._collection = self._open_collection()
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(detail=f"{type(exc).__name__}: {exc}") from exc

    # -- read ---------------------------------------------------------------------
    def count(self) -> int:
        try:
            return int(self._col().count())
        except Exception as exc:
            raise VectorStoreError(detail=f"{type(exc).__name__}: {exc}") from exc

    def query(self, embedding: list[float], top_k: int = config.TOP_K) -> list[RetrievedChunk]:
        """Semantic similarity search; best matches first."""
        if len(embedding) != self.dimension:
            raise VectorStoreError(
                f"Query embedding size {len(embedding)} does not match the database ({self.dimension}).",
                detail="dimension mismatch",
            )
        try:
            col = self._col()
            total = int(col.count())
            if total == 0:
                return []
            result = col.query(
                query_embeddings=[embedding],
                n_results=max(1, min(top_k, total)),
                include=["documents", "metadatas", "distances"],
            )
            retrieved: list[RetrievedChunk] = []
            for text, meta, dist in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            ):
                retrieved.append(
                    RetrievedChunk(
                        text=text,
                        doc_name=str(meta.get("doc_name", "unknown")),
                        page_number=int(meta.get("page_number", 0)),
                        chunk_index=int(meta.get("chunk_index", 0)),
                        score=max(0.0, min(1.0, 1.0 - float(dist))),
                    )
                )
            return retrieved
        except Exception as exc:
            raise VectorStoreError(detail=f"{type(exc).__name__}: {exc}") from exc
