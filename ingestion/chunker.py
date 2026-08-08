"""Text chunking utilities for research reports."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any


@dataclass(frozen=True)
class TextChunk:
    """A chunk of source text plus retrieval metadata."""

    id: str
    text: str
    metadata: dict[str, Any]


class TextChunker:
    """Character-based chunker with overlap."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200, min_chars: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap cannot be negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chars = min_chars

    def split_text(self, text: str, metadata: dict[str, Any] | None = None) -> list[TextChunk]:
        """Split text into overlapping chunks."""
        clean_text = " ".join((text or "").split())
        if not clean_text:
            return []

        metadata = dict(metadata or {})
        chunks: list[TextChunk] = []
        step = self.chunk_size - self.overlap

        for start in range(0, len(clean_text), step):
            raw_chunk = clean_text[start : start + self.chunk_size].strip()
            if len(raw_chunk) < self.min_chars and chunks:
                continue
            chunk_metadata = {**metadata, "chunk_start": start, "chunk_index": len(chunks)}
            chunk_id = self._chunk_id(raw_chunk, chunk_metadata)
            chunks.append(TextChunk(id=chunk_id, text=raw_chunk, metadata=chunk_metadata))
            if start + self.chunk_size >= len(clean_text):
                break

        return chunks

    @staticmethod
    def _chunk_id(text: str, metadata: dict[str, Any]) -> str:
        source = metadata.get("source_file", "unknown")
        page = metadata.get("page_number", "na")
        index = metadata.get("chunk_index", "0")
        digest = sha256(f"{source}|{page}|{index}|{text}".encode("utf-8")).hexdigest()
        return digest

