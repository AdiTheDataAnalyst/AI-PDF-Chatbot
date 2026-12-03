"""
Gemini embeddings (gemini-embedding-001 via the official google-genai SDK).

* Documents are embedded with task type RETRIEVAL_DOCUMENT, questions with
  RETRIEVAL_QUERY (Google recommends this pairing for search / RAG).
* Every vector has the same fixed size (config.EMBEDDING_DIM) and is
  L2-normalised, so documents and queries are always comparable.
* Identical texts are embedded only once (in-memory cache) and requests are
  sent in batches.
* Rate limits (429) and temporary outages (5xx) are retried with exponential
  backoff; everything else becomes a friendly error.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
from typing import Any, Callable

from google.genai import types

import config
from src.errors import (
    EmbeddingError,
    GeminiAPIError,
    QuotaExceededError,
    ServiceUnavailableError,
    translate_api_error,
)

logger = logging.getLogger(__name__)

DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"
_MAX_CACHE_ENTRIES = 5000


def call_with_retries(
    func: Callable[[], Any],
    *,
    error_cls: type[GeminiAPIError] = GeminiAPIError,
    max_retries: int = config.API_MAX_RETRIES,
    base_delay: float = config.API_RETRY_BASE_DELAY,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """
    Run `func()`; retry on quota / unavailable errors with exponential backoff.
    Any failure is raised as a friendly GeminiAPIError subclass.
    """
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as exc:
            err = translate_api_error(exc, error_cls)
            transient = isinstance(err, (QuotaExceededError, ServiceUnavailableError))
            if transient and attempt < max_retries:
                delay = base_delay * (2**attempt)
                logger.warning("Transient Gemini error (%s); retrying in %.1fs", type(err).__name__, delay)
                sleep(delay)
                continue
            logger.error("Gemini call failed: %s", err.detail or type(err).__name__)
            raise err from exc
    raise error_cls()  # pragma: no cover (loop always returns or raises)


def _normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit length (needed for sizes below the model's native 3072)."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        raise EmbeddingError("Gemini returned an empty (all-zero) embedding.")
    return [x / norm for x in vector]


class EmbeddingService:
    """Creates embeddings for document chunks and user questions."""

    def __init__(
        self,
        client: Any,
        model: str = config.EMBEDDING_MODEL,
        dimension: int = config.EMBEDDING_DIM,
        batch_size: int = config.EMBEDDING_BATCH_SIZE,
        max_retries: int = config.API_MAX_RETRIES,
        retry_base_delay: float = config.API_RETRY_BASE_DELAY,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client
        self.model = model
        self.dimension = dimension
        self.batch_size = max(1, min(batch_size, 100))
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._sleep = sleep
        self._cache: dict[str, list[float]] = {}

    # -- public API ---------------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks for storage (task type RETRIEVAL_DOCUMENT)."""
        return self._embed_many(texts, DOCUMENT_TASK)

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question for retrieval (task type RETRIEVAL_QUERY)."""
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty question.")
        return self._embed_many([text], QUERY_TASK)[0]

    # -- internals ----------------------------------------------------------------
    def _cache_key(self, text: str, task: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{task}:{self.model}:{self.dimension}:{digest}"

    def _embed_many(self, texts: list[str], task: str) -> list[list[float]]:
        if not texts:
            return []

        keys = [self._cache_key(t, task) for t in texts]

        # Only texts we have not embedded before (deduplicated, order preserved)
        pending: dict[str, str] = {}
        for key, text in zip(keys, texts):
            if key not in self._cache and key not in pending:
                pending[key] = text

        fresh: dict[str, list[float]] = {}
        pending_items = list(pending.items())
        for i in range(0, len(pending_items), self.batch_size):
            batch = pending_items[i : i + self.batch_size]
            vectors = self._embed_batch([text for _, text in batch], task)
            for (key, _), vector in zip(batch, vectors):
                fresh[key] = vector

        results = {k: self._cache[k] for k in keys if k in self._cache}
        results.update(fresh)
        if len(self._cache) + len(fresh) > _MAX_CACHE_ENTRIES:  # keep memory bounded
            self._cache.clear()
        self._cache.update(fresh)
        return [results[key] for key in keys]

    def _embed_batch(self, batch: list[str], task: str) -> list[list[float]]:
        """One API request with retries; validates count and dimension."""
        config_obj = types.EmbedContentConfig(task_type=task, output_dimensionality=self.dimension)

        response = call_with_retries(
            lambda: self.client.models.embed_content(model=self.model, contents=batch, config=config_obj),
            error_cls=EmbeddingError,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
            sleep=self._sleep,
        )

        embeddings = getattr(response, "embeddings", None)
        if not embeddings or len(embeddings) != len(batch):
            raise EmbeddingError("Gemini returned an unexpected number of embeddings.")

        vectors: list[list[float]] = []
        for item in embeddings:
            values = list(getattr(item, "values", None) or [])
            if len(values) != self.dimension:
                raise EmbeddingError(
                    f"Unexpected embedding size {len(values)} (expected {self.dimension}). "
                    "Check EMBEDDING_DIM and EMBEDDING_MODEL."
                )
            vectors.append(_normalize(values))
        return vectors
