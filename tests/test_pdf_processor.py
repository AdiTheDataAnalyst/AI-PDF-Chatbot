import io

import pytest
from pypdf import PdfWriter

from pdf_factory import make_pdf_bytes
from src.errors import (
    CorruptedPDFError,
    EmptyPDFError,
    FileTooLargeError,
    NoExtractableTextError,
    UnsupportedFileTypeError,
)
from src.pdf_processor import extract_pdf, format_file_size


def test_extracts_text_with_page_numbers_and_name():
    data = make_pdf_bytes(["Alpha page one", "Beta page two"])
    doc = extract_pdf("report.pdf", data)
    assert doc.name == "report.pdf"
    assert doc.num_pages == 2
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert "Alpha" in doc.pages[0].text and "Beta" in doc.pages[1].text
    assert all(p.doc_name == "report.pdf" for p in doc.pages)
    assert doc.empty_pages == []


def test_hash_is_stable_and_content_based():
    data = make_pdf_bytes(["same"])
    assert extract_pdf("a.pdf", data).doc_hash == extract_pdf("b.pdf", data).doc_hash
    assert extract_pdf("a.pdf", data).doc_hash != extract_pdf("a.pdf", make_pdf_bytes(["different"])).doc_hash


def test_page_without_text_is_reported():
    doc = extract_pdf("mixed.pdf", make_pdf_bytes(["has text", ""]))
    assert doc.empty_pages == [2]
    assert len(doc.pages) == 1


def test_scanned_or_blank_pdf_has_no_extractable_text():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    with pytest.raises(NoExtractableTextError):
        extract_pdf("scan.pdf", buf.getvalue())


def test_unsupported_extension():
    with pytest.raises(UnsupportedFileTypeError):
        extract_pdf("notes.txt", b"hello")


def test_not_really_a_pdf():
    with pytest.raises(UnsupportedFileTypeError):
        extract_pdf("fake.pdf", b"just some text, not a pdf")


def test_empty_file():
    with pytest.raises(EmptyPDFError):
        extract_pdf("empty.pdf", b"")


def test_file_too_large():
    data = make_pdf_bytes(["x" * 2000])
    with pytest.raises(FileTooLargeError):
        extract_pdf("big.pdf", data, max_size_mb=0.0005)


def test_corrupted_pdf():
    with pytest.raises(CorruptedPDFError):
        extract_pdf("broken.pdf", b"%PDF-1.4\nthis is garbage and not a real structure")


def test_format_file_size():
    assert format_file_size(500) == "500 B"
    assert format_file_size(2048) == "2.0 KB"
    assert format_file_size(5 * 1024 * 1024) == "5.0 MB"
