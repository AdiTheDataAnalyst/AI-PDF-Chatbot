"""Shared test doubles. NOTE: these fakes stand in for Gemini so tests run offline;
they do not prove the real API works (see README for a live smoke test)."""
from __future__ import annotations

import hashlib
import math
import re
import uuid
from types import SimpleNamespace

import pytest

DIM = 64
_STOP = {"the", "a", "an", "is", "are", "of", "to", "and", "in", "for", "what", "how", "do", "i", "my", "does"}


def bow_vector(text: str, dim: int = DIM) -> list[float]:
    """Deterministic bag-of-words embedding: texts sharing words are similar."""
    vec = [0.0] * dim
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in _STOP:
            continue
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeEmbedder:
    def __init__(self):
        self.doc_calls = 0
        self.queries: list[str] = []

    def embed_documents(self, texts):
        self.doc_calls += len(texts)
        return [bow_vector(t) for t in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return bow_vector(text)


class FakeGeminiClient:
    """Minimal stand-in for genai.Client().models.generate_content."""

    def __init__(self, replies=None, error=None):
        self.replies = list(replies or ["Fake answer [1]"])
        self.error = error
        self.prompts: list[str] = []
        self.configs: list = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.prompts.append(contents)
        self.configs.append(config)
        if self.error:
            raise self.error
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(text=reply)


@pytest.fixture
def session_id():
    return uuid.uuid4().hex
