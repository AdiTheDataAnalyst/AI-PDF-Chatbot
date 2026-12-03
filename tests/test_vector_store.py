import uuid

import pytest

from conftest import DIM, bow_vector
from src.errors import VectorStoreError
from src.text_chunker import Chunk
from src.vector_store import SessionVectorStore


def make_chunk(doc_hash, page, idx, text, name="doc.pdf"):
    return Chunk(f"{doc_hash}-p{page}-c{idx}", text, name, doc_hash, page, idx)


def fill(store, doc_hash="h1", name="doc.pdf"):
    chunks = [
        make_chunk(doc_hash, 1, 0, "vacation policy gives twenty days of paid leave", name),
        make_chunk(doc_hash, 2, 0, "remote work requires a stable internet connection", name),
        make_chunk(doc_hash, 3, 0, "passwords must be rotated every ninety days", name),
    ]
    store.add_chunks(chunks, [bow_vector(c.text) for c in chunks])
    return chunks


def test_insert_and_retrieve_most_similar_first(session_id):
    store = SessionVectorStore(session_id, dimension=DIM)
    fill(store)
    assert store.count() == 3
    hits = store.query(bow_vector("vacation leave days"), top_k=2)
    assert len(hits) == 2
    assert hits[0].page_number == 1 and hits[0].doc_name == "doc.pdf"
    assert hits[0].score > hits[1].score
    assert 0 <= hits[0].score <= 1


def test_sessions_are_isolated():
    a = SessionVectorStore(uuid.uuid4().hex, dimension=DIM)
    b = SessionVectorStore(uuid.uuid4().hex, dimension=DIM)
    fill(a)
    assert b.count() == 0
    assert b.query(bow_vector("vacation")) == []


def test_has_document_and_remove(session_id):
    store = SessionVectorStore(session_id, dimension=DIM)
    fill(store, "h1")
    fill(store, "h2", "other.pdf")
    assert store.has_document("h1") and store.has_document("h2")
    store.remove_document("h1")
    assert not store.has_document("h1")
    assert store.has_document("h2")
    assert store.count() == 3


def test_upsert_does_not_duplicate(session_id):
    store = SessionVectorStore(session_id, dimension=DIM)
    fill(store)
    fill(store)
    assert store.count() == 3


def test_clear(session_id):
    store = SessionVectorStore(session_id, dimension=DIM)
    fill(store)
    store.clear()
    assert store.count() == 0


def test_dimension_mismatch_is_rejected(session_id):
    store = SessionVectorStore(session_id, dimension=DIM)
    with pytest.raises(VectorStoreError):
        store.add_chunks([make_chunk("h", 1, 0, "x")], [[0.1, 0.2]])
    with pytest.raises(VectorStoreError):
        store.query([0.1, 0.2])


def test_invalid_session_id():
    with pytest.raises(VectorStoreError):
        SessionVectorStore("x")
