"""
Text chunking.

Pages are split into overlapping chunks (default 1000 characters with 200
characters of overlap). Splits prefer natural boundaries (paragraph, line,
sentence, word) so chunks stay readable, and every chunk keeps the document
name and page number it came from.
"""
from __future__ import annotations

from dataclasses import dataclass

import config
from src.pdf_processor import ProcessedDocument

# Preferred places to cut a chunk, strongest boundary first.
_BREAKS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document."""

    chunk_id: str  # unique and stable: <doc hash>-p<page>-c<index>
    text: str
    doc_name: str
    doc_hash: str
    page_number: int
    chunk_index: int


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split `text` into chunks of at most `chunk_size` characters with `overlap`."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    n = len(text)
    start = 0
    min_cut = chunk_size // 2  # never cut before half a chunk (avoids tiny chunks)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:  # try to end on a natural boundary
            window = text[start:end]
            for sep in _BREAKS:
                idx = window.rfind(sep, min_cut)
                if idx != -1:
                    end = start + idx + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break

        next_start = max(end - overlap, start + 1)  # always move forward
        space = text.find(" ", next_start, end)  # start the overlap at a word boundary
        if space != -1:
            next_start = space + 1
        start = next_start

    return chunks


def chunk_document(
    doc: ProcessedDocument,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk every page of a document, preserving filename and page number."""
    chunks: list[Chunk] = []
    for page in doc.pages:
        for index, piece in enumerate(split_text(page.text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_hash[:16]}-p{page.page_number}-c{index}",
                    text=piece,
                    doc_name=doc.name,
                    doc_hash=doc.doc_hash,
                    page_number=page.page_number,
                    chunk_index=index,
                )
            )
    return chunks
