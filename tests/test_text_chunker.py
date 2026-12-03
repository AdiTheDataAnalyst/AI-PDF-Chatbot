import pytest

from src.pdf_processor import PageText, ProcessedDocument
from src.text_chunker import chunk_document, split_text


def test_short_text_is_single_chunk():
    assert split_text("hello world", 100, 10) == ["hello world"]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n ", 100, 10) == []


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_text(text, 200, 50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # the end of a chunk reappears at the start of the next one
    for first, second in zip(chunks, chunks[1:]):
        tail_word = first.split()[-1]
        assert tail_word in second


def test_all_content_is_covered():
    words = [f"w{i}" for i in range(300)]
    chunks = split_text(" ".join(words), 150, 30)
    seen = set(" ".join(chunks).split())
    assert seen == set(words)


def test_prefers_sentence_boundaries():
    text = ("This is sentence number one. " * 20).strip()
    chunks = split_text(text, 100, 0)
    assert all(c.endswith(".") for c in chunks)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        split_text("abc", 0, 0)
    with pytest.raises(ValueError):
        split_text("abc", 10, 10)
    with pytest.raises(ValueError):
        split_text("abc", 10, -1)


def test_large_overlap_still_terminates():
    chunks = split_text("x " * 500, 100, 90)
    assert len(chunks) > 1


def test_chunk_document_keeps_metadata_and_unique_ids():
    pages = [
        PageText("doc.pdf", 1, "alpha " * 100),
        PageText("doc.pdf", 3, "beta " * 100),
    ]
    doc = ProcessedDocument("doc.pdf", "f" * 64, 10, 3, pages, [2])
    chunks = chunk_document(doc, 200, 40)
    assert {c.page_number for c in chunks} == {1, 3}
    assert all(c.doc_name == "doc.pdf" and c.doc_hash == "f" * 64 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
