from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from src.embeddings import DOCUMENT_TASK, QUERY_TASK, EmbeddingService
from src.errors import (
    EmbeddingError,
    InvalidAPIKeyError,
    QuotaExceededError,
    ServiceUnavailableError,
)

DIM = 8


def api_error(cls, code, message, status):
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


class FakeModels:
    def __init__(self, failures=None, dim=DIM):
        self.failures = list(failures or [])
        self.calls = []
        self.dim = dim

    def embed_content(self, model, contents, config):
        self.calls.append((model, list(contents), config))
        if self.failures:
            raise self.failures.pop(0)
        vectors = [[float((len(c) + i) % 5 + 1) for i in range(self.dim)] for c in contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])


def make_service(models, **kw):
    client = SimpleNamespace(models=models)
    sleeps = []
    svc = EmbeddingService(client, dimension=DIM, sleep=sleeps.append, retry_base_delay=1.0, **kw)
    return svc, sleeps


def test_task_types_and_dimension_are_sent():
    models = FakeModels()
    svc, _ = make_service(models)
    svc.embed_documents(["doc text"])
    svc.embed_query("question")
    assert models.calls[0][2].task_type == DOCUMENT_TASK
    assert models.calls[1][2].task_type == QUERY_TASK
    assert all(call[2].output_dimensionality == DIM for call in models.calls)


def test_vectors_are_normalised_and_right_size():
    svc, _ = make_service(FakeModels())
    (vec,) = svc.embed_documents(["abc"])
    assert len(vec) == DIM
    assert sum(x * x for x in vec) == pytest.approx(1.0)


def test_duplicate_texts_are_embedded_once():
    models = FakeModels()
    svc, _ = make_service(models)
    svc.embed_documents(["same", "same", "other"])
    assert sum(len(c[1]) for c in models.calls) == 2  # "same" only once
    svc.embed_documents(["same", "other"])  # fully cached
    assert len(models.calls) == 1


def test_batching():
    models = FakeModels()
    svc, _ = make_service(models, batch_size=2)
    result = svc.embed_documents([f"t{i}" for i in range(5)])
    assert len(result) == 5
    assert [len(c[1]) for c in models.calls] == [2, 2, 1]


def test_retries_rate_limit_then_succeeds():
    err = api_error(genai_errors.ClientError, 429, "quota", "RESOURCE_EXHAUSTED")
    models = FakeModels(failures=[err, err])
    svc, sleeps = make_service(models)
    assert len(svc.embed_documents(["x"])) == 1
    assert sleeps == [1.0, 2.0]  # exponential backoff


def test_quota_error_after_retries_exhausted():
    err = api_error(genai_errors.ClientError, 429, "quota", "RESOURCE_EXHAUSTED")
    svc, sleeps = make_service(FakeModels(failures=[err] * 10), max_retries=2)
    with pytest.raises(QuotaExceededError):
        svc.embed_documents(["x"])
    assert len(sleeps) == 2


def test_invalid_key_is_not_retried():
    err = api_error(genai_errors.ClientError, 400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT")
    svc, sleeps = make_service(FakeModels(failures=[err]))
    with pytest.raises(InvalidAPIKeyError):
        svc.embed_documents(["x"])
    assert sleeps == []


def test_service_unavailable():
    err = api_error(genai_errors.ServerError, 503, "overloaded", "UNAVAILABLE")
    svc, _ = make_service(FakeModels(failures=[err] * 10), max_retries=1)
    with pytest.raises(ServiceUnavailableError):
        svc.embed_documents(["x"])


def test_wrong_dimension_from_api_is_rejected():
    svc, _ = make_service(FakeModels(dim=4))
    with pytest.raises(EmbeddingError):
        svc.embed_documents(["x"])


def test_empty_question_rejected():
    svc, _ = make_service(FakeModels())
    with pytest.raises(EmbeddingError):
        svc.embed_query("   ")
