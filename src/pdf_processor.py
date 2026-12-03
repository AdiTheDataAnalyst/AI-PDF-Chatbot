"""
PDF validation and text extraction (PyPDF).

`extract_pdf()` validates an uploaded file, extracts text page by page and keeps
the document name + page number with every piece of text, so answers can later
cite their sources.
"""
from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass, field

from pypdf import PdfReader

import config
from src.errors import (
    CorruptedPDFError,
    EmptyPDFError,
    FileTooLargeError,
    NoExtractableTextError,
    PasswordProtectedPDFError,
    PDFProcessingError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageText:
    """Text of one PDF page together with its origin."""

    doc_name: str
    page_number: int  # 1-based, as shown in a PDF viewer
    text: str


@dataclass
class ProcessedDocument:
    """Result of successfully processing one PDF."""

    name: str
    doc_hash: str  # SHA-256 of the file bytes; used to detect duplicates
    size_bytes: int
    num_pages: int
    pages: list[PageText] = field(default_factory=list)  # only pages that contain text
    empty_pages: list[int] = field(default_factory=list)  # page numbers without text

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def format_file_size(num_bytes: int) -> str:
    """Human readable file size, e.g. 1.4 MB."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def _clean_text(text: str) -> str:
    """Normalise whitespace produced by PDF extraction."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)  # collapse runs of spaces
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line
    return text.strip()


def extract_pdf(
    file_name: str,
    data: bytes,
    max_size_mb: float = config.MAX_FILE_SIZE_MB,
    max_pages: int = config.MAX_PAGES_PER_PDF,
) -> ProcessedDocument:
    """
    Validate a PDF and extract its text.

    Raises a PDFProcessingError subclass (unsupported type, too large, empty,
    corrupted, password protected, no extractable text) with a friendly message.
    """
    # 1) Basic validation: file name, emptiness, size, PDF signature
    if not file_name.lower().endswith(".pdf"):
        raise UnsupportedFileTypeError(f"“{file_name}” is not a PDF. Only .pdf files are supported.")
    if not data:
        raise EmptyPDFError(f"“{file_name}” is empty (0 bytes).")
    if len(data) > max_size_mb * 1024 * 1024:
        raise FileTooLargeError(
            f"“{file_name}” is {format_file_size(len(data))}; the limit is {max_size_mb:g} MB."
        )
    if b"%PDF-" not in data[:1024]:
        raise UnsupportedFileTypeError(f"“{file_name}” does not look like a valid PDF file.")

    # 2) Open the PDF
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")  # many PDFs are "encrypted" with an empty password
            except Exception:
                unlocked = 0
            if not unlocked:
                raise PasswordProtectedPDFError(
                    f"“{file_name}” is password-protected or encrypted and cannot be read."
                )
        num_pages = len(reader.pages)
    except PDFProcessingError:
        raise
    except Exception as exc:  # pypdf raises many different exception types
        logger.warning("Could not open %s: %s", file_name, type(exc).__name__)
        raise CorruptedPDFError(f"“{file_name}” appears to be corrupted and could not be opened.") from exc

    if num_pages == 0:
        raise EmptyPDFError(f"“{file_name}” has no pages.")
    if num_pages > max_pages:
        raise PDFProcessingError(f"“{file_name}” has {num_pages} pages; the limit is {max_pages} pages.")

    # 3) Extract text page by page, preserving page numbers
    pages: list[PageText] = []
    empty_pages: list[int] = []
    for index in range(num_pages):
        page_number = index + 1
        try:
            raw = reader.pages[index].extract_text() or ""
        except Exception as exc:  # one broken page should not kill the whole document
            logger.warning("Text extraction failed on %s page %d: %s", file_name, page_number, type(exc).__name__)
            raw = ""
        text = _clean_text(raw)
        if text:
            pages.append(PageText(doc_name=file_name, page_number=page_number, text=text))
        else:
            empty_pages.append(page_number)

    if not pages:
        raise NoExtractableTextError(
            f"“{file_name}” contains no extractable text. It is probably a scanned document "
            "(images only); OCR is not supported."
        )

    return ProcessedDocument(
        name=file_name,
        doc_hash=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        num_pages=num_pages,
        pages=pages,
        empty_pages=empty_pages,
    )
